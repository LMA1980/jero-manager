//! Role-gated `Model-Runner` telemetry and connection endpoints (`#74`–`#78`, `#126`–`#130`).
//!
//! Exposes read-only control-plane endpoints directly on [`crate::protocol::ProtocolServer`]:
//! - `GET /api/mr/v1/status` (`folio:mr:read`: `mr:models.read` + `mr:queue.read`, optional `mr:unredacted.read`)
//! - `GET /api/mr/v1/connection` (`folio:mr:connect`: `mr:openai_api.read` + `mr:wireguard_vpn.read`, optional `mr:unredacted.read`)
//!
//! Uses `mu-auth`'s framework-agnostic header-slice verifier ([`GithubEdgeAuthAdapter`]) and
//! either live `step-ca` mTLS session introspection + SSE invalidation against `mu-ci-controller`
//! or fail-closed static [`AuthAuthority::evaluate_session`] evaluation for standalone fixtures.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::io::{BufReader, Read, Write};
use std::net::{IpAddr, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use mu_auth::{
    AuthAuthority, EdgeAuthConfig, FolioCatalog, FolioError, GithubEdgeAuthAdapter, PolicyId,
    PolicySet, Principal, RoleCatalog, RoleFolioIndex, RoleId, RoleLeases, RoleSpec,
    SessionEvaluation, SessionIntrospectionResponse, SessionInvalidationEvent,
    resolve_secret_value,
};
pub use mu_auth::{POLICY_MR_UNREDACTED_READ, POLICY_SYSTEM_UNREDACTED_READ};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
use serde::{Deserialize, Serialize};

use crate::flight::BOUNDED_MEMLOCK_CEILING_BYTES;
use crate::protocol::types::{HttpRequest, HttpResponse};
use crate::runtime::ControlPlaneRuntime;
use crate::telemetry::{
    CollectorEndpoint, estimate_bounded_kv_memlock_kb, scrub_mr_diagnostic_secrets,
};

/// Canonical policy ID granting read access to resident models and memlock telemetry.
pub const POLICY_MR_MODELS_READ: &str = "mr:models.read";

/// Canonical policy ID granting read access to inference admission queue depths.
pub const POLICY_MR_QUEUE_READ: &str = "mr:queue.read";

/// Canonical policy ID granting read access to generic OpenAI-compatible API endpoint parameters.
pub const POLICY_MR_OPENAI_API_READ: &str = "mr:openai_api.read";

/// Canonical policy ID granting read access to sanitized WireGuard peer connection configuration.
pub const POLICY_MR_WIREGUARD_VPN_READ: &str = "mr:wireguard_vpn.read";

/// Canonical policy ID granting access to generative audio, image, SVG, video, and 3D routes (`#169`).
pub const POLICY_MR_MEDIA_GENERATE: &str = "mr:media.generate";

/// Canonical policy ID granting read access to QoE scoring and preference reranking (`#173`).
pub const POLICY_MR_QOE_READ: &str = "mr:qoe.read";

/// Canonical policy ID granting access to media enhancement, restoration, and narration (`#173`).
pub const POLICY_MR_QOE_ENHANCE: &str = "mr:qoe.enhance";

/// Canonical policy ID granting access to parametric CAD synthesis and nesting (`#176`).
pub const POLICY_MR_CAD_GENERATE: &str = "mr:cad.generate";

/// Canonical policy ID granting access to CAD DFM verification and revision diffing (`#176`).
pub const POLICY_MR_CAD_VERIFY: &str = "mr:cad.verify";

/// Canonical policy ID granting access to media provenance verification (`#177`).
pub const POLICY_MR_SECURITY_PROVENANCE: &str = "mr:security.provenance";

/// Canonical policy ID granting access to robotics SE(3) action endpoints (`#179`).
pub const POLICY_MR_ROBOTICS_ACT: &str = "mr:robotics.act";

/// Canonical policy ID granting access to zero-PHI clinical/biosignal analysis routes (`#180`).
pub const POLICY_MR_CLINICAL_ANALYZE: &str = "mr:clinical.analyze";

/// Canonical policy ID granting access to geospatial multi-spectral tile analysis (`#180`).
pub const POLICY_MR_GEOSPATIAL_ANALYZE: &str = "mr:geospatial.analyze";

/// Canonical policy ID granting access to combinatorial/conformal optimization routes (`#180`).
pub const POLICY_MR_OPTIMIZE_SOLVE: &str = "mr:optimize.solve";

/// Authorizes an M12 route against `required_policies`, failing closed with HTTP `401` or `403`.
///
/// # Errors
/// Returns a pre-formatted [`HttpResponse`] (`401` unauthenticated or `403` missing folio).
#[allow(clippy::result_large_err)]
pub(crate) fn authorize_m12_route(
    req: &HttpRequest,
    peer_ip: Option<IpAddr>,
    mr_config: &ModelRunnerEndpointConfig,
    required_policies: &[&str],
) -> Result<SessionEvaluation, HttpResponse> {
    mr_config
        .auth
        .authorize_request(req, peer_ip, required_policies)
}

/// Environment variable supplying shared proxy secret literal or secret file path.
pub const ENV_PROXY_SECRET: &str = "JERO_MANAGER_PROXY_SECRET";

/// Environment variable supplying path to shared proxy secret file.
pub const ENV_PROXY_SECRET_FILE: &str = "JERO_MANAGER_PROXY_SECRET_FILE";

/// Environment variable opting into trusted loopback without `X-Proxy-Secret` (`true`/`1`).
pub const ENV_ALLOW_LOOPBACK_NO_SECRET: &str = "JERO_MANAGER_ALLOW_LOOPBACK_WITHOUT_SECRET";

/// Environment variable pointing to a JSON-encoded [`ModelRunnerAuthBundle`] policy store.
pub const ENV_AUTH_POLICY_FILE: &str = "JERO_MANAGER_AUTH_POLICY_FILE";

/// Environment variable configuring the `mu-ci-controller` mTLS session introspection base URL.
pub const ENV_AUTH_INTROSPECTION_URL: &str = "JERO_MANAGER_AUTH_INTROSPECTION_URL";

/// Fallback shared environment variable configuring the `mu-ci-controller` introspection base URL.
pub const ENV_MU_AUTH_INTROSPECTION_URL: &str = "MU_AUTH_INTROSPECTION_URL";

/// Environment variable supplying the PEM client certificate path for `step-ca` mTLS introspection.
pub const ENV_MTLS_CERT: &str = "JERO_MANAGER_MTLS_CERT";

/// Fallback shared environment variable supplying the PEM client certificate path.
pub const ENV_MU_AUTH_MTLS_CERT: &str = "MU_AUTH_MTLS_CERT";

/// Environment variable supplying the PEM client private key path for `step-ca` mTLS introspection.
pub const ENV_MTLS_KEY: &str = "JERO_MANAGER_MTLS_KEY";

/// Fallback shared environment variable supplying the PEM client private key path.
pub const ENV_MU_AUTH_MTLS_KEY: &str = "MU_AUTH_MTLS_KEY";

/// Environment variable supplying the PEM root CA certificate path for `step-ca` mTLS verification.
pub const ENV_MTLS_CA: &str = "JERO_MANAGER_MTLS_CA";

/// Fallback shared environment variable supplying the PEM root CA certificate path.
pub const ENV_MU_AUTH_MTLS_CA: &str = "MU_AUTH_MTLS_CA";

/// Default synchronous mTLS introspection connect/read/write timeout (`2s`).
pub const DEFAULT_INTROSPECTION_TIMEOUT: Duration = Duration::from_secs(2);

/// Default in-memory session introspection cache TTL (`30s`, invalidated early via SSE).
pub const DEFAULT_SESSION_CACHE_TTL_MS: u64 = 30_000;

const MAX_INTROSPECTION_HEAD_BYTES: usize = 16 * 1024;
const MAX_INTROSPECTION_BODY_BYTES: usize = 1024 * 1024;
const SSE_SOCKET_POLL_TIMEOUT: Duration = Duration::from_millis(200);
const SSE_RECONNECT_BACKOFF_STEPS: usize = 5;
const SSE_RECONNECT_STEP_SLEEP: Duration = Duration::from_millis(50);

/// Environment variable overriding reported bounded `RLIMIT_MEMLOCK` ceiling in bytes.
pub const ENV_MEMLOCK_CEILING_BYTES: &str = "JERO_MANAGER_MEMLOCK_CEILING_BYTES";

/// Environment variable configuring advertised OpenAI-compatible base URL.
pub const ENV_OPENAI_BASE_URL: &str = "JERO_MANAGER_OPENAI_BASE_URL";

/// Environment variable supplying comma-separated OpenAI-compatible routes.
pub const ENV_OPENAI_ROUTES: &str = "JERO_MANAGER_OPENAI_ROUTES";

/// Environment variable supplying client auth header usage instructions.
pub const ENV_AUTH_HEADER_GUIDE: &str = "JERO_MANAGER_AUTH_HEADER_GUIDE";

/// Environment variable configuring generic WireGuard peer endpoint (`host:port`).
pub const ENV_WIREGUARD_ENDPOINT: &str = "JERO_MANAGER_WIREGUARD_ENDPOINT";

/// Environment variable configuring generic WireGuard tunnel interface CIDR.
pub const ENV_WIREGUARD_TUNNEL_CIDR: &str = "JERO_MANAGER_WIREGUARD_TUNNEL_CIDR";

/// Environment variable configuring fallback WireGuard interface state when no file is present.
pub const ENV_WIREGUARD_INTERFACE_STATE: &str = "JERO_MANAGER_WIREGUARD_INTERFACE_STATE";

/// Environment variable pointing to the rootless WireGuard status JSON file.
pub const ENV_WIREGUARD_STATUS_FILE: &str = "JERO_MANAGER_WIREGUARD_STATUS_FILE";

const PUBLIC_KEY_PREFIX_CHARS: usize = 8;

/// Resident model memory and queue status (`GET /api/mr/v1/status`, `mu-console-protocol` aligned).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentModelStatus {
    /// Logical model identifier.
    pub model_id: String,
    /// Placement cluster (`"x100"`, `"a100"`, or `"both"`).
    pub cluster: String,
    /// Whether the supervised worker is alive.
    pub is_alive: bool,
    /// Active context window limit in tokens.
    pub n_ctx: u32,
    /// Estimated or reported memory-locked bytes for this placement (`0` when offline).
    pub mlock_bytes: u64,
    /// Bounded memlock ceiling enforced per placement/host in bytes.
    pub memlock_ceiling_bytes: u64,
    /// Active queued request depth for this model.
    pub queue_depth: u32,
    /// Unredacted weights filesystem path (populated strictly when `mr:unredacted.read` is held).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_path: Option<String>,
    /// Supervised worker OS process ID (populated strictly when `mr:unredacted.read` is held).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    /// Scrubbed tuning/diagnostic advisory notice (populated strictly when `mr:unredacted.read` is held).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advisory_notice: Option<String>,
}

/// Aggregate Model-Runner runtime telemetry (`GET /api/mr/v1/status`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRunnerStatusResponse {
    /// Aggregate prompt queue depth across all registered model queues.
    pub total_queue_depth: u32,
    /// Whether any model queue is currently executing a forward pass.
    pub is_executing: bool,
    /// Worst-case estimated queue wait time across queues in milliseconds.
    pub estimated_wait_ms: u64,
    /// Sum of locked memory bytes across resident placements.
    pub mlock_used_bytes: u64,
    /// Bounded host `RLIMIT_MEMLOCK` ceiling in bytes (`28 GiB` default on 32 GiB target).
    pub memlock_ceiling_bytes: u64,
    /// Per-model status breakdown sorted deterministically by `model_id`.
    pub models: Vec<ResidentModelStatus>,
    /// Telemetry node identifier (populated strictly when `mr:unredacted.read` is held).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_id: Option<String>,
    /// Configured `MuObserve` collector endpoint (populated strictly when `mr:unredacted.read` is held).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collector_endpoint: Option<String>,
}

/// Redacted WireGuard peer status summary (`GET /api/mr/v1/connection`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireGuardPeerSummary {
    /// Truncated peer public key prefix (`<8 chars>...`, never full key or private material).
    pub public_key_prefix: String,
    /// Peer AllowedIPs CIDR list.
    pub allowed_ips: String,
    /// Latest handshake UNIX timestamp in milliseconds (`None` if no handshake recorded).
    pub latest_handshake_epoch_ms: Option<u64>,
    /// Received bytes reported by the rootless status exporter.
    pub rx_bytes: u64,
    /// Transmitted bytes reported by the rootless status exporter.
    pub tx_bytes: u64,
}

/// Generic OpenAI API & WireGuard connection response (`GET /api/mr/v1/connection`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRunnerConnectionResponse {
    /// Generic OpenAI-compatible API base URL configured for clients.
    pub openai_base_url: String,
    /// Available OpenAI-compatible HTTP routes.
    pub openai_routes: Vec<String>,
    /// Human-readable client authentication header guidance.
    pub auth_header_guide: String,
    /// WireGuard endpoint (`host:port`, configurable; empty/unconfigured if unset).
    pub wireguard_endpoint: String,
    /// Tunnel interface CIDR (configurable; empty if unset).
    pub tunnel_cidr: String,
    /// WireGuard interface state (`"up"`, `"down"`, `"unconfigured"`, or `"unavailable"`).
    pub interface_state: String,
    /// Sanitized peer summaries parsed from the rootless WireGuard JSON file.
    pub peers: Vec<WireGuardPeerSummary>,
    /// Unredacted WireGuard status file path (populated strictly when `mr:unredacted.read` is held).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wireguard_status_path: Option<String>,
    /// Scrubbed diagnostic status note when parsing the status file fails (populated strictly when `mr:unredacted.read` is held).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic_detail: Option<String>,
}

/// Server-side operator role bindings and active leases for a verified GitHub login.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RegisteredOperator {
    /// Enrolled WebAuthn Passkeys (`0` fails closed via mandatory Passkey gate).
    pub passkey_count: usize,
    /// Persistent role bindings assignable to this principal (in addition to canonical baseline).
    pub bound_roles: BTreeSet<RoleId>,
    /// Active server-managed `Elective` toggles and `Timed` leases.
    pub leases: RoleLeases,
}

impl RegisteredOperator {
    /// Creates an operator record with Passkey enrollment count, bound roles, and leases.
    #[must_use]
    pub const fn new(
        passkey_count: usize,
        bound_roles: BTreeSet<RoleId>,
        leases: RoleLeases,
    ) -> Self {
        Self {
            passkey_count,
            bound_roles,
            leases,
        }
    }
}

/// Serializable authorization snapshot combining `mu-auth` authority and bound operators.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRunnerAuthBundle {
    /// Validated folio, role, index, and subsystem suspension state.
    pub authority: AuthAuthority,
    /// Case-normalized (lowercase GitHub login) operator records.
    pub operators: BTreeMap<String, RegisteredOperator>,
}

impl ModelRunnerAuthBundle {
    /// Validates internal `mu-auth` invariants and normalizes operator keys to lowercase ASCII.
    ///
    /// # Errors
    /// Returns [`FolioError`] if `FolioCatalog`, `RoleCatalog`, or `RoleFolioIndex` invariants fail.
    pub fn into_validated(mut self) -> Result<Self, FolioError> {
        self.authority.folio_catalog.validate_graph()?;
        self.authority.role_catalog.validate()?;
        self.authority.role_folio_index.validate(
            &self.authority.folio_catalog,
            Some(&self.authority.role_catalog),
        )?;

        let mut normalized = BTreeMap::new();
        for (login, rec) in self.operators {
            normalized.insert(login.trim().to_ascii_lowercase(), rec);
        }
        self.operators = normalized;
        Ok(self)
    }

    /// Builds an empty catalog using canonical subsystem manifests and an arbitrary validated [`RoleCatalog`] / [`RoleFolioIndex`].
    ///
    /// # Errors
    /// Returns [`FolioError`] when canonical manifests or supplied catalogs fail validation.
    pub fn with_canonical_folios(
        role_catalog: RoleCatalog,
        role_folio_index: RoleFolioIndex,
    ) -> Result<Self, FolioError> {
        let folio_catalog = FolioCatalog::with_canonical_manifests();
        let authority = AuthAuthority::new(folio_catalog, role_catalog, role_folio_index)?;
        Ok(Self {
            authority,
            operators: BTreeMap::new(),
        })
    }
}

/// Deterministic wall-clock abstraction so unit/integration tests can test lease expiry without sleeps.
#[derive(Debug, Clone, Default)]
pub enum AuthClock {
    /// Uses system UNIX epoch time in milliseconds.
    #[default]
    System,
    /// Uses caller-controlled millisecond timestamp atomically.
    Fixed(Arc<AtomicU64>),
}

impl AuthClock {
    #[must_use]
    fn now_ms(&self) -> u64 {
        match self {
            Self::System => SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX)),
            Self::Fixed(clock) => clock.load(Ordering::SeqCst),
        }
    }
}

/// Cached `mu-auth` session introspection snapshot stored in memory and invalidated via SSE.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedSession {
    /// Deserialized introspection DTO returned by `mu-ci-controller`.
    pub response: SessionIntrospectionResponse,
    /// Clock timestamp (`epoch_ms`) when this entry was cached.
    pub fetched_at_ms: u64,
}

/// Configuration for the `step-ca` mTLS session introspection + SSE invalidation client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtlsIntrospectionConfig {
    /// Base `https://host:port` (plus optional path prefix) of `mu-ci-controller`.
    pub base_url: String,
    /// Path to PEM-encoded client certificate chain (`step-ca`).
    pub client_cert_path: PathBuf,
    /// Path to PEM-encoded client private key (`step-ca`).
    pub client_key_path: PathBuf,
    /// Path to PEM-encoded root CA certificate bundle (`step-ca`).
    pub ca_cert_path: PathBuf,
    /// Synchronous connect/read/write timeout for introspection calls (`2s` default).
    pub request_timeout: Duration,
    /// Maximum age in milliseconds before a cached entry re-introspects (`30s` default).
    pub cache_ttl_ms: u64,
    /// Enables the dedicated background OS thread subscribing to `GET /internal/auth/v1/events`.
    pub enable_sse_invalidation: bool,
}

impl MtlsIntrospectionConfig {
    /// Creates an mTLS introspection configuration with default `2s` timeouts, `30s` cache TTL,
    /// and background SSE invalidation enabled.
    #[must_use]
    pub fn new(
        base_url: impl Into<String>,
        client_cert_path: impl Into<PathBuf>,
        client_key_path: impl Into<PathBuf>,
        ca_cert_path: impl Into<PathBuf>,
    ) -> Self {
        Self {
            base_url: base_url.into(),
            client_cert_path: client_cert_path.into(),
            client_key_path: client_key_path.into(),
            ca_cert_path: ca_cert_path.into(),
            request_timeout: DEFAULT_INTROSPECTION_TIMEOUT,
            cache_ttl_ms: DEFAULT_SESSION_CACHE_TTL_MS,
            enable_sse_invalidation: true,
        }
    }

    /// Resolves configuration from `JERO_MANAGER_*` (or `MU_AUTH_*` fallback) environment variables.
    ///
    /// Returns `None` when no introspection URL is set; returns `Some(Err(..))` if a URL is set
    /// without complete mTLS certificate, private key, and CA paths.
    #[must_use]
    pub fn from_env() -> Option<Result<Self, String>> {
        let base_url =
            first_nonempty_env(&[ENV_AUTH_INTROSPECTION_URL, ENV_MU_AUTH_INTROSPECTION_URL])?;
        let Some(cert) = first_nonempty_env(&[ENV_MTLS_CERT, ENV_MU_AUTH_MTLS_CERT]) else {
            return Some(Err(format!(
                "missing mTLS client certificate path ({ENV_MTLS_CERT} / {ENV_MU_AUTH_MTLS_CERT})"
            )));
        };
        let Some(key) = first_nonempty_env(&[ENV_MTLS_KEY, ENV_MU_AUTH_MTLS_KEY]) else {
            return Some(Err(format!(
                "missing mTLS client key path ({ENV_MTLS_KEY} / {ENV_MU_AUTH_MTLS_KEY})"
            )));
        };
        let Some(ca) = first_nonempty_env(&[ENV_MTLS_CA, ENV_MU_AUTH_MTLS_CA]) else {
            return Some(Err(format!(
                "missing mTLS CA bundle path ({ENV_MTLS_CA} / {ENV_MU_AUTH_MTLS_CA})"
            )));
        };
        Some(Ok(Self::new(base_url, cert, key, ca)))
    }
}

fn first_nonempty_env(vars: &[&str]) -> Option<String> {
    vars.iter().find_map(|name| {
        std::env::var(name)
            .ok()
            .map(|val| val.trim().to_owned())
            .filter(|val| !val.is_empty())
    })
}

#[derive(Debug, Clone)]
struct ParsedIntrospectionEndpoint {
    host: String,
    port: u16,
    host_header: String,
    base_path: String,
    server_name: ServerName<'static>,
}

impl ParsedIntrospectionEndpoint {
    fn parse(raw_url: &str) -> Result<Self, String> {
        let trimmed = raw_url.trim();
        let rest = trimmed
            .strip_prefix("https://")
            .ok_or_else(|| format!("introspection URL must use https:// scheme: '{trimmed}'"))?;
        let (authority, raw_path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };
        if authority.is_empty()
            || authority.contains('@')
            || authority.contains(char::is_whitespace)
        {
            return Err(format!(
                "invalid authority in introspection URL: '{trimmed}'"
            ));
        }

        let (host, port) = parse_host_and_port(authority)?;
        let server_name = ServerName::try_from(host.clone())
            .map_err(|err| format!("invalid TLS server name '{host}': {err}"))?;
        let host_header = if host.contains(':') {
            format!("[{host}]:{port}")
        } else {
            format!("{host}:{port}")
        };
        let base_path = normalize_introspection_base_path(raw_path);

        Ok(Self {
            host,
            port,
            host_header,
            base_path,
            server_name,
        })
    }

    fn session_path(&self, login: &str) -> String {
        format!("{}/internal/auth/v1/sessions/{login}", self.base_path)
    }

    fn events_path(&self) -> String {
        format!("{}/internal/auth/v1/events", self.base_path)
    }
}

fn parse_host_and_port(authority: &str) -> Result<(String, u16), String> {
    if let Some(after_open) = authority.strip_prefix('[') {
        let Some((host, remainder)) = after_open.split_once(']') else {
            return Err(format!("unclosed IPv6 host in '{authority}'"));
        };
        if host.is_empty() {
            return Err("empty IPv6 host".to_owned());
        }
        let port = if remainder.is_empty() {
            443
        } else if let Some(port_str) = remainder.strip_prefix(':') {
            parse_nonzero_port(port_str)?
        } else {
            return Err(format!("unexpected trailing characters in '{authority}'"));
        };
        return Ok((host.to_owned(), port));
    }

    match authority.rsplit_once(':') {
        Some((host, port_str)) if !host.is_empty() => {
            let port = parse_nonzero_port(port_str)?;
            Ok((host.to_owned(), port))
        }
        _ if !authority.is_empty() => Ok((authority.to_owned(), 443)),
        _ => Err("empty introspection host".to_owned()),
    }
}

fn parse_nonzero_port(raw: &str) -> Result<u16, String> {
    raw.parse::<u16>()
        .ok()
        .filter(|&p| p > 0)
        .ok_or_else(|| format!("invalid TCP port '{raw}'"))
}

fn normalize_introspection_base_path(raw_path: &str) -> String {
    let mut trimmed = raw_path.trim_end_matches('/');
    for suffix in [
        "/internal/auth/v1/sessions",
        "/internal/auth/v1/events",
        "/internal/auth/v1",
    ] {
        if let Some(stripped) = trimmed.strip_suffix(suffix) {
            trimmed = stripped.trim_end_matches('/');
            break;
        }
    }
    if trimmed.is_empty() {
        String::new()
    } else if trimmed.starts_with('/') {
        trimmed.to_owned()
    } else {
        format!("/{trimmed}")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum IntrospectionError {
    Rejected(u16),
    ExpiredOrRevoked,
    Transport(String),
    Protocol(String),
}

impl fmt::Display for IntrospectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rejected(status) => write!(f, "introspection rejected with HTTP {status}"),
            Self::ExpiredOrRevoked => write!(f, "session is revoked or expired"),
            Self::Transport(msg) => write!(f, "mTLS introspection transport error: {msg}"),
            Self::Protocol(msg) => write!(f, "mTLS introspection protocol error: {msg}"),
        }
    }
}

struct MtlsIntrospectionInner {
    endpoint: ParsedIntrospectionEndpoint,
    tls_config: Arc<ClientConfig>,
    request_timeout: Duration,
    cache_ttl_ms: u64,
    cache: Arc<RwLock<HashMap<String, CachedSession>>>,
    invalidation_count: Arc<AtomicU64>,
    shutdown: Arc<AtomicBool>,
    sse_thread: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for MtlsIntrospectionInner {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(handle) = self
            .sse_thread
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            let _ = handle.join();
        }
    }
}

/// Synchronous `step-ca` mTLS introspection client backed by `std::net::TcpStream` +
/// `rustls::StreamOwned` and a background SSE invalidator thread.
#[derive(Clone)]
pub struct MtlsIntrospectionClient {
    inner: Arc<MtlsIntrospectionInner>,
}

impl fmt::Debug for MtlsIntrospectionClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cached_entries = self.inner.cache.read().map_or(0, |guard| guard.len());
        f.debug_struct("MtlsIntrospectionClient")
            .field("host", &self.inner.endpoint.host)
            .field("port", &self.inner.endpoint.port)
            .field("cached_entries", &cached_entries)
            .field(
                "invalidation_count",
                &self.inner.invalidation_count.load(Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl MtlsIntrospectionClient {
    /// Constructs a validated `step-ca` mTLS introspection client and optionally spawns the
    /// background SSE invalidation listener thread.
    ///
    /// # Errors
    /// Returns an error string if the URL is not `https://` or if PEM certificates/keys/CA fail to load.
    pub fn new(config: &MtlsIntrospectionConfig) -> Result<Self, String> {
        let endpoint = ParsedIntrospectionEndpoint::parse(&config.base_url)?;
        let tls_config = Arc::new(build_mtls_client_config(
            &config.client_cert_path,
            &config.client_key_path,
            &config.ca_cert_path,
        )?);
        let cache = Arc::new(RwLock::new(HashMap::new()));
        let invalidation_count = Arc::new(AtomicU64::new(0));
        let shutdown = Arc::new(AtomicBool::new(false));

        let sse_handle = if config.enable_sse_invalidation {
            let sse_endpoint = endpoint.clone();
            let sse_tls = Arc::clone(&tls_config);
            let sse_cache = Arc::clone(&cache);
            let sse_count = Arc::clone(&invalidation_count);
            let sse_shutdown = Arc::clone(&shutdown);
            let connect_timeout = config.request_timeout;
            let handle = std::thread::Builder::new()
                .name("mr-auth-sse".to_owned())
                .spawn(move || {
                    run_sse_invalidation_loop(
                        &sse_endpoint,
                        &sse_tls,
                        connect_timeout,
                        &sse_cache,
                        &sse_count,
                        &sse_shutdown,
                    );
                })
                .map_err(|err| format!("failed to spawn SSE invalidation thread: {err}"))?;
            Some(handle)
        } else {
            None
        };

        Ok(Self {
            inner: Arc::new(MtlsIntrospectionInner {
                endpoint,
                tls_config,
                request_timeout: config.request_timeout,
                cache_ttl_ms: config.cache_ttl_ms,
                cache,
                invalidation_count,
                shutdown,
                sse_thread: Mutex::new(sse_handle),
            }),
        })
    }

    /// Returns a shared handle to the in-memory [`CachedSession`] map.
    #[must_use]
    pub fn cache_handle(&self) -> Arc<RwLock<HashMap<String, CachedSession>>> {
        Arc::clone(&self.inner.cache)
    }

    /// Returns the total number of SSE invalidation events processed by the background listener.
    #[must_use]
    pub fn invalidation_count(&self) -> u64 {
        self.inner.invalidation_count.load(Ordering::Relaxed)
    }

    /// Evicts a single GitHub login from the introspection cache.
    pub fn invalidate_login(&self, login: &str) {
        apply_invalidation_to_cache(&self.inner.cache, login);
    }

    /// Clears all entries from the introspection cache.
    pub fn clear_cache(&self) {
        let mut guard = self
            .inner
            .cache
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        guard.clear();
    }

    fn lookup_or_fetch(
        &self,
        normalized_login: &str,
        now_ms: u64,
    ) -> Result<SessionIntrospectionResponse, IntrospectionError> {
        if !is_safe_login_segment(normalized_login) {
            return Err(IntrospectionError::Rejected(403));
        }

        if let Some(cached) = self
            .inner
            .cache
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(normalized_login)
            .cloned()
            && now_ms.saturating_sub(cached.fetched_at_ms) < self.inner.cache_ttl_ms
        {
            if !cached.response.is_valid_at(now_ms) {
                self.invalidate_login(normalized_login);
                return Err(IntrospectionError::ExpiredOrRevoked);
            }
            return Ok(cached.response);
        }

        match fetch_session_sync(
            &self.inner.endpoint,
            &self.inner.tls_config,
            self.inner.request_timeout,
            normalized_login,
        ) {
            Ok(resp) => {
                if !resp.is_valid_at(now_ms) {
                    self.invalidate_login(normalized_login);
                    return Err(IntrospectionError::ExpiredOrRevoked);
                }
                let mut guard = self
                    .inner
                    .cache
                    .write()
                    .unwrap_or_else(PoisonError::into_inner);
                guard.insert(
                    normalized_login.to_owned(),
                    CachedSession {
                        response: resp.clone(),
                        fetched_at_ms: now_ms,
                    },
                );
                Ok(resp)
            }
            Err(err) => {
                self.invalidate_login(normalized_login);
                Err(err)
            }
        }
    }
}

fn is_safe_login_segment(login: &str) -> bool {
    !login.is_empty()
        && login.len() <= 64
        && login
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn apply_invalidation_to_cache(cache: &RwLock<HashMap<String, CachedSession>>, raw_login: &str) {
    let normalized = raw_login.trim().to_ascii_lowercase();
    let mut guard = cache.write().unwrap_or_else(PoisonError::into_inner);
    if normalized.is_empty() || normalized == "*" || normalized == "@all" {
        guard.clear();
    } else {
        guard.remove(&normalized);
    }
}

fn build_mtls_client_config(
    cert_path: &Path,
    key_path: &Path,
    ca_path: &Path,
) -> Result<ClientConfig, String> {
    let certs = load_certs_from_pem(cert_path)?;
    let key = load_private_key_from_pem(key_path)?;
    let root_store = load_root_store_from_pem(ca_path)?;
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|err| format!("failed to configure TLS protocol versions: {err}"))?
        .with_root_certificates(root_store)
        .with_client_auth_cert(certs, key)
        .map_err(|err| format!("failed to configure client mTLS identity: {err}"))
}

fn load_certs_from_pem(path: &Path) -> Result<Vec<CertificateDer<'static>>, String> {
    let file = std::fs::File::open(path)
        .map_err(|err| format!("failed to open certificate '{}': {err}", path.display()))?;
    let mut reader = BufReader::new(file);
    let certs: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut reader)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|err| format!("failed to parse PEM certs '{}': {err}", path.display()))?;
    if certs.is_empty() {
        return Err(format!("no PEM certificates found in '{}'", path.display()));
    }
    Ok(certs)
}

fn load_private_key_from_pem(path: &Path) -> Result<PrivateKeyDer<'static>, String> {
    let file = std::fs::File::open(path)
        .map_err(|err| format!("failed to open private key '{}': {err}", path.display()))?;
    let mut reader = BufReader::new(file);
    rustls_pemfile::private_key(&mut reader)
        .map_err(|err| format!("failed to parse PEM key '{}': {err}", path.display()))?
        .ok_or_else(|| format!("no private key found in '{}'", path.display()))
}

fn load_root_store_from_pem(path: &Path) -> Result<RootCertStore, String> {
    let ca_certs = load_certs_from_pem(path)?;
    let mut root_store = RootCertStore::empty();
    for cert in ca_certs {
        root_store
            .add(cert)
            .map_err(|err| format!("failed to add CA cert '{}': {err}", path.display()))?;
    }
    Ok(root_store)
}

fn connect_tls_stream(
    endpoint: &ParsedIntrospectionEndpoint,
    tls_config: &Arc<ClientConfig>,
    connect_timeout: Duration,
    read_timeout: Duration,
) -> Result<StreamOwned<ClientConnection, TcpStream>, String> {
    let addrs: Vec<_> = (endpoint.host.as_str(), endpoint.port)
        .to_socket_addrs()
        .map_err(|err| {
            format!(
                "DNS resolution failed for '{}': {err}",
                endpoint.host_header
            )
        })?
        .collect();
    if addrs.is_empty() {
        return Err(format!(
            "no socket addresses resolved for '{}'",
            endpoint.host_header
        ));
    }

    let mut last_err = None;
    let mut tcp = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, connect_timeout) {
            Ok(stream) => {
                tcp = Some(stream);
                break;
            }
            Err(err) => last_err = Some(err),
        }
    }
    let tcp = tcp.ok_or_else(|| {
        format!(
            "TCP connect failed for '{}': {}",
            endpoint.host_header,
            last_err.map_or_else(|| "unknown error".to_owned(), |e| e.to_string())
        )
    })?;
    tcp.set_read_timeout(Some(read_timeout))
        .map_err(|err| format!("failed to set read timeout: {err}"))?;
    tcp.set_write_timeout(Some(connect_timeout))
        .map_err(|err| format!("failed to set write timeout: {err}"))?;

    let conn = ClientConnection::new(Arc::clone(tls_config), endpoint.server_name.clone())
        .map_err(|err| format!("failed to initialize rustls ClientConnection: {err}"))?;
    Ok(StreamOwned::new(conn, tcp))
}

fn fetch_session_sync(
    endpoint: &ParsedIntrospectionEndpoint,
    tls_config: &Arc<ClientConfig>,
    timeout: Duration,
    login: &str,
) -> Result<SessionIntrospectionResponse, IntrospectionError> {
    let mut stream = connect_tls_stream(endpoint, tls_config, timeout, timeout)
        .map_err(IntrospectionError::Transport)?;

    let req = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nAccept: application/json\r\nConnection: close\r\n\r\n",
        endpoint.session_path(login),
        endpoint.host_header
    );
    stream
        .write_all(req.as_bytes())
        .and_then(|()| stream.flush())
        .map_err(|err| IntrospectionError::Transport(err.to_string()))?;

    let head = read_http_head(&mut stream, MAX_INTROSPECTION_HEAD_BYTES)
        .map_err(IntrospectionError::Protocol)?;
    let body = read_http_body(
        &mut stream,
        &head.headers,
        head.initial_body,
        MAX_INTROSPECTION_BODY_BYTES,
    )
    .map_err(IntrospectionError::Protocol)?;

    match head.status {
        200 => serde_json::from_slice::<SessionIntrospectionResponse>(&body).map_err(|err| {
            IntrospectionError::Protocol(format!("invalid introspection JSON: {err}"))
        }),
        401 | 403 | 404 => Err(IntrospectionError::Rejected(head.status)),
        other => Err(IntrospectionError::Protocol(format!(
            "unexpected HTTP status {other} from introspection endpoint"
        ))),
    }
}

struct ParsedHttpHead {
    status: u16,
    headers: Vec<(String, String)>,
    initial_body: Vec<u8>,
}

fn read_http_head(stream: &mut impl Read, max_bytes: usize) -> Result<ParsedHttpHead, String> {
    let mut buf = Vec::with_capacity(1024);
    let mut tmp = [0_u8; 1024];
    let head_end = loop {
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        if buf.len() >= max_bytes {
            return Err("HTTP response headers exceeded maximum bound".to_owned());
        }
        match stream.read(&mut tmp) {
            Ok(0) => return Err("EOF before HTTP response headers completed".to_owned()),
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => return Err(format!("read HTTP headers failed: {err}")),
        }
    };

    parse_http_head_bytes(&buf[..head_end], buf[head_end + 4..].to_vec())
}

fn parse_http_head_bytes(
    head_bytes: &[u8],
    initial_body: Vec<u8>,
) -> Result<ParsedHttpHead, String> {
    let head_str = std::str::from_utf8(head_bytes)
        .map_err(|err| format!("non-UTF8 HTTP response headers: {err}"))?;
    let mut lines = head_str.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| "missing HTTP status line".to_owned())?;
    let status = parse_http_status_code(status_line)?;
    let headers = lines
        .filter_map(|line| {
            let (name, val) = line.split_once(':')?;
            Some((name.trim().to_ascii_lowercase(), val.trim().to_owned()))
        })
        .collect();
    Ok(ParsedHttpHead {
        status,
        headers,
        initial_body,
    })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn parse_http_status_code(status_line: &str) -> Result<u16, String> {
    let mut parts = status_line.split_whitespace();
    let version = parts
        .next()
        .ok_or_else(|| "empty HTTP status line".to_owned())?;
    if !version.starts_with("HTTP/1.") {
        return Err(format!("unsupported HTTP version '{version}'"));
    }
    let code_str = parts
        .next()
        .ok_or_else(|| format!("missing status code in '{status_line}'"))?;
    code_str
        .parse::<u16>()
        .map_err(|_| format!("invalid HTTP status code '{code_str}'"))
}

fn header_is_chunked(headers: &[(String, String)]) -> bool {
    headers.iter().any(|(name, val)| {
        name == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked")
    })
}

fn header_content_length(headers: &[(String, String)]) -> Option<usize> {
    headers
        .iter()
        .find(|(name, _)| name == "content-length")
        .and_then(|(_, val)| val.parse::<usize>().ok())
}

fn read_http_body(
    stream: &mut impl Read,
    headers: &[(String, String)],
    mut body: Vec<u8>,
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    if header_is_chunked(headers) {
        let mut decoder = ChunkedDecoder::default();
        let mut out_body = Vec::new();
        decoder.push(&body, &mut out_body, max_bytes)?;
        let mut tmp = [0_u8; 2048];
        while !decoder.is_done() {
            match stream.read(&mut tmp) {
                Ok(0) => return Err("unexpected EOF in chunked HTTP response".to_owned()),
                Ok(n) => decoder.push(&tmp[..n], &mut out_body, max_bytes)?,
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                Err(err) => return Err(format!("chunked read failed: {err}")),
            }
        }
        return Ok(out_body);
    }

    if let Some(content_len) = header_content_length(headers) {
        if content_len > max_bytes {
            return Err("HTTP Content-Length exceeds maximum bound".to_owned());
        }
        while body.len() < content_len {
            let mut tmp = [0_u8; 2048];
            match stream.read(&mut tmp) {
                Ok(0) => return Err("unexpected EOF before Content-Length satisfied".to_owned()),
                Ok(n) => {
                    let needed = content_len - body.len();
                    let take = n.min(needed);
                    body.extend_from_slice(&tmp[..take]);
                }
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                Err(err) => return Err(format!("body read failed: {err}")),
            }
        }
        body.truncate(content_len);
        return Ok(body);
    }

    let mut tmp = [0_u8; 2048];
    loop {
        if body.len() > max_bytes {
            return Err("HTTP response body exceeded maximum bound".to_owned());
        }
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                if body.len().saturating_add(n) > max_bytes {
                    return Err("HTTP response body exceeded maximum bound".to_owned());
                }
                body.extend_from_slice(&tmp[..n]);
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof && !body.is_empty() => {
                break;
            }
            Err(err) => return Err(format!("body read failed: {err}")),
        }
    }
    Ok(body)
}

#[derive(Debug, Default)]
enum ChunkState {
    #[default]
    SizeLine,
    Data(usize),
    DataCrLf,
    Done,
}

#[derive(Debug, Default)]
struct ChunkedDecoder {
    state: ChunkState,
    pending: Vec<u8>,
}

impl ChunkedDecoder {
    fn is_done(&self) -> bool {
        matches!(self.state, ChunkState::Done)
    }

    fn push(&mut self, input: &[u8], out: &mut Vec<u8>, max_out: usize) -> Result<(), String> {
        self.pending.extend_from_slice(input);
        loop {
            match self.state {
                ChunkState::SizeLine => {
                    let Some(line_end) = self.pending.windows(2).position(|w| w == b"\r\n") else {
                        return Ok(());
                    };
                    let size_str = std::str::from_utf8(&self.pending[..line_end])
                        .map_err(|_| "invalid UTF-8 in chunk size".to_owned())?
                        .split(';')
                        .next()
                        .unwrap_or("")
                        .trim();
                    let size = usize::from_str_radix(size_str, 16)
                        .map_err(|_| format!("invalid HTTP chunk size '{size_str}'"))?;
                    self.pending.drain(..line_end + 2);
                    if size == 0 {
                        self.state = ChunkState::Done;
                        return Ok(());
                    }
                    self.state = ChunkState::Data(size);
                }
                ChunkState::Data(remaining) => {
                    if self.pending.is_empty() {
                        return Ok(());
                    }
                    let take = remaining.min(self.pending.len());
                    if out.len().saturating_add(take) > max_out {
                        return Err("decoded chunked body exceeded maximum bound".to_owned());
                    }
                    out.extend_from_slice(&self.pending[..take]);
                    self.pending.drain(..take);
                    if take == remaining {
                        self.state = ChunkState::DataCrLf;
                    } else {
                        self.state = ChunkState::Data(remaining - take);
                        return Ok(());
                    }
                }
                ChunkState::DataCrLf => {
                    if self.pending.len() < 2 {
                        return Ok(());
                    }
                    if &self.pending[..2] != b"\r\n" {
                        return Err("missing CRLF after HTTP chunk payload".to_owned());
                    }
                    self.pending.drain(..2);
                    self.state = ChunkState::SizeLine;
                }
                ChunkState::Done => return Ok(()),
            }
        }
    }
}

#[derive(Debug, Default)]
struct SseEventAccumulator {
    line_buf: Vec<u8>,
    data_lines: Vec<String>,
}

impl SseEventAccumulator {
    fn push_bytes(&mut self, bytes: &[u8]) -> Vec<SessionInvalidationEvent> {
        let mut events = Vec::new();
        for &b in bytes {
            if b == b'\n' {
                if self.line_buf.last() == Some(&b'\r') {
                    self.line_buf.pop();
                }
                let line = String::from_utf8_lossy(&self.line_buf).into_owned();
                self.line_buf.clear();
                if let Some(ev) = self.process_line(&line) {
                    events.push(ev);
                }
            } else if self.line_buf.len() < 64 * 1024 {
                self.line_buf.push(b);
            }
        }
        events
    }

    fn process_line(&mut self, line: &str) -> Option<SessionInvalidationEvent> {
        if line.is_empty() {
            if self.data_lines.is_empty() {
                return None;
            }
            let payload = self.data_lines.join("\n");
            self.data_lines.clear();
            return serde_json::from_str::<SessionInvalidationEvent>(&payload).ok();
        }
        if line.starts_with(':') {
            return None;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            let trimmed = rest.strip_prefix(' ').unwrap_or(rest);
            self.data_lines.push(trimmed.to_owned());
        }
        None
    }
}

fn run_sse_invalidation_loop(
    endpoint: &ParsedIntrospectionEndpoint,
    tls_config: &Arc<ClientConfig>,
    connect_timeout: Duration,
    cache: &Arc<RwLock<HashMap<String, CachedSession>>>,
    invalidation_count: &Arc<AtomicU64>,
    shutdown: &Arc<AtomicBool>,
) {
    while !shutdown.load(Ordering::Relaxed) {
        if let Ok(mut stream) = connect_tls_stream(
            endpoint,
            tls_config,
            connect_timeout,
            SSE_SOCKET_POLL_TIMEOUT,
        ) {
            let req = format!(
                "GET {} HTTP/1.1\r\nHost: {}\r\nAccept: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\n\r\n",
                endpoint.events_path(),
                endpoint.host_header
            );
            if stream.write_all(req.as_bytes()).is_ok()
                && stream.flush().is_ok()
                && let Ok(head) = read_sse_head_with_shutdown(&mut stream, shutdown)
                && head.status == 200
            {
                consume_sse_stream(
                    &mut stream,
                    header_is_chunked(&head.headers),
                    &head.initial_body,
                    cache,
                    invalidation_count,
                    shutdown,
                );
            }
        }

        for _ in 0..SSE_RECONNECT_BACKOFF_STEPS {
            if shutdown.load(Ordering::Relaxed) {
                return;
            }
            std::thread::sleep(SSE_RECONNECT_STEP_SLEEP);
        }
    }
}

fn read_sse_head_with_shutdown(
    stream: &mut impl Read,
    shutdown: &AtomicBool,
) -> Result<ParsedHttpHead, String> {
    let mut buf = Vec::with_capacity(1024);
    let mut tmp = [0_u8; 1024];
    let head_end = loop {
        if shutdown.load(Ordering::Relaxed) {
            return Err("shutdown requested".to_owned());
        }
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        if buf.len() >= MAX_INTROSPECTION_HEAD_BYTES {
            return Err("SSE headers exceeded maximum bound".to_owned());
        }
        match stream.read(&mut tmp) {
            Ok(0) => return Err("EOF during SSE handshake".to_owned()),
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::Interrupted
                ) => {}
            Err(err) => return Err(format!("SSE header read error: {err}")),
        }
    };

    parse_http_head_bytes(&buf[..head_end], buf[head_end + 4..].to_vec())
}

fn consume_sse_stream(
    stream: &mut impl Read,
    is_chunked: bool,
    initial: &[u8],
    cache: &Arc<RwLock<HashMap<String, CachedSession>>>,
    invalidation_count: &Arc<AtomicU64>,
    shutdown: &AtomicBool,
) {
    let mut chunk_decoder = ChunkedDecoder::default();
    let mut sse = SseEventAccumulator::default();
    let mut decoded_scratch = Vec::new();

    if !initial.is_empty() {
        let events = if is_chunked {
            if chunk_decoder
                .push(initial, &mut decoded_scratch, MAX_INTROSPECTION_BODY_BYTES)
                .is_err()
            {
                return;
            }
            let out = sse.push_bytes(&decoded_scratch);
            decoded_scratch.clear();
            out
        } else {
            sse.push_bytes(initial)
        };
        for ev in events {
            apply_invalidation_to_cache(cache, &ev.login);
            invalidation_count.fetch_add(1, Ordering::SeqCst);
        }
    }

    let mut tmp = [0_u8; 2048];
    while !shutdown.load(Ordering::Relaxed) {
        if is_chunked && chunk_decoder.is_done() {
            return;
        }
        match stream.read(&mut tmp) {
            Ok(0) => return,
            Ok(n) => {
                let events = if is_chunked {
                    if chunk_decoder
                        .push(
                            &tmp[..n],
                            &mut decoded_scratch,
                            MAX_INTROSPECTION_BODY_BYTES,
                        )
                        .is_err()
                    {
                        return;
                    }
                    let out = sse.push_bytes(&decoded_scratch);
                    decoded_scratch.clear();
                    out
                } else {
                    sse.push_bytes(&tmp[..n])
                };
                for ev in events {
                    apply_invalidation_to_cache(cache, &ev.login);
                    invalidation_count.fetch_add(1, Ordering::SeqCst);
                }
            }
            Err(err)
                if matches!(
                    err.kind(),
                    std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::Interrupted
                ) => {}
            Err(_) => return,
        }
    }
}

fn introspection_to_session_evaluation(
    normalized_login: &str,
    resp: &SessionIntrospectionResponse,
) -> SessionEvaluation {
    let active_roles: BTreeSet<RoleId> = resp
        .active_roles
        .iter()
        .filter_map(|role| RoleId::new(role).ok())
        .collect();
    let mut policies = PolicySet::new();
    for policy in &resp.active_policies {
        if let Ok(pid) = PolicyId::new(policy) {
            policies.insert(pid);
        }
    }

    SessionEvaluation {
        is_anonymous: false,
        principal_login: Some(normalized_login.to_owned()),
        passkey_enrollment_required: false,
        active_roles,
        active_timed_leases: Vec::new(),
        expired_timed_roles: Vec::new(),
        active_folios: BTreeSet::new(),
        disabled_subsystems: BTreeSet::new(),
        policies,
    }
}

/// Edge + folio authorization policy enforced on `/api/mr/v1/*` routes.
#[derive(Clone)]
pub struct ModelRunnerAuthPolicy {
    edge_adapter: Option<GithubEdgeAuthAdapter>,
    bundle: Arc<RwLock<ModelRunnerAuthBundle>>,
    introspection: Option<MtlsIntrospectionClient>,
    clock: AuthClock,
}

impl fmt::Debug for ModelRunnerAuthPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelRunnerAuthPolicy")
            .field("configured", &self.edge_adapter.is_some())
            .field("introspection_enabled", &self.introspection.is_some())
            .field("clock", &self.clock)
            .finish_non_exhaustive()
    }
}

impl ModelRunnerAuthPolicy {
    /// Builds a fail-closed verifier that rejects all `/api/mr/v1/*` requests with `401 Unauthorized`.
    ///
    /// # Panics
    /// Never panics for validated static canonical baseline constants.
    #[must_use]
    pub fn fail_closed() -> Self {
        let folio_catalog = FolioCatalog::with_canonical_manifests();
        // Minimal baseline-only catalog with zero folios granted to baseline or anonymous.
        let baseline_id = RoleId::new("baseline").expect("valid canonical baseline role id");
        let baseline_role =
            RoleSpec::pinned_baseline(baseline_id, Some("Baseline"), "Minimal canonical baseline")
                .expect("valid canonical baseline spec");
        let role_catalog =
            RoleCatalog::from_roles([baseline_role]).expect("valid minimal baseline catalog");
        let role_folio_index = RoleFolioIndex::default();
        let authority = AuthAuthority::new(folio_catalog, role_catalog, role_folio_index)
            .expect("valid minimal authority");
        Self {
            edge_adapter: None,
            bundle: Arc::new(RwLock::new(ModelRunnerAuthBundle {
                authority,
                operators: BTreeMap::new(),
            })),
            introspection: None,
            clock: AuthClock::System,
        }
    }

    /// Creates an active verifier backed by [`EdgeAuthConfig`] and a validated [`ModelRunnerAuthBundle`].
    ///
    /// # Errors
    /// Returns [`FolioError`] if `bundle` fails fail-closed validation.
    pub fn new(
        edge_config: EdgeAuthConfig,
        bundle: ModelRunnerAuthBundle,
    ) -> Result<Self, FolioError> {
        let validated = bundle.into_validated()?;
        Ok(Self {
            edge_adapter: Some(GithubEdgeAuthAdapter::new(edge_config)),
            bundle: Arc::new(RwLock::new(validated)),
            introspection: None,
            clock: AuthClock::System,
        })
    }

    /// Creates an active verifier backed by [`EdgeAuthConfig`] and a live `step-ca`
    /// [`MtlsIntrospectionClient`].
    #[must_use]
    pub fn with_introspection(
        edge_config: EdgeAuthConfig,
        introspection: MtlsIntrospectionClient,
    ) -> Self {
        let mut policy = Self::fail_closed();
        policy.edge_adapter = Some(GithubEdgeAuthAdapter::new(edge_config));
        policy.introspection = Some(introspection);
        policy
    }

    /// Overrides the wall clock (for deterministic TTL / expiry verification).
    #[must_use]
    pub fn with_clock(mut self, clock: AuthClock) -> Self {
        self.clock = clock;
        self
    }

    /// Returns a shared handle to update operator role bindings or `AuthAuthority` state safely.
    #[must_use]
    pub fn bundle_handle(&self) -> Arc<RwLock<ModelRunnerAuthBundle>> {
        Arc::clone(&self.bundle)
    }

    /// Returns the live [`MtlsIntrospectionClient`] if mTLS introspection is configured.
    #[must_use]
    pub const fn introspection_client(&self) -> Option<&MtlsIntrospectionClient> {
        self.introspection.as_ref()
    }

    /// Registers or updates a server-side operator record (lowercase-normalized GitHub login).
    pub fn upsert_operator(&self, github_login: &str, record: RegisteredOperator) {
        let mut guard = self.bundle.write().unwrap_or_else(PoisonError::into_inner);
        guard
            .operators
            .insert(github_login.trim().to_ascii_lowercase(), record);
    }

    /// Authorizes `req` against all `required_policies` via `mu-auth` header-slice verification
    /// and either mTLS session introspection or fail-closed `evaluate_session`.
    ///
    /// # Errors
    /// Returns an HTTP `401 Unauthorized` response on proxy/authentication failures or `403 Forbidden`
    /// when policy evaluation, passkey enrollment, revocation, or required folio grants deny access.
    #[allow(clippy::result_large_err)]
    pub fn authorize_request(
        &self,
        req: &HttpRequest,
        peer_ip: Option<IpAddr>,
        required_policies: &[&str],
    ) -> Result<SessionEvaluation, HttpResponse> {
        let Some(adapter) = &self.edge_adapter else {
            return Err(json_auth_error(
                401,
                "auth_unconfigured",
                "Edge authentication is not configured; failing closed",
            ));
        };

        let header_slices: Vec<(&str, &str)> = req
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();

        let identity = adapter
            .authenticate_headers(&header_slices, peer_ip)
            .map_err(|err| json_auth_error(401, "unauthorized", &err.to_string()))?;

        let now_ms = self.clock.now_ms();
        let eval = if let Some(client) = &self.introspection {
            authorize_with_introspection(client, identity.as_ref(), now_ms)?
        } else {
            authorize_with_bundle(&self.bundle, identity.as_ref(), required_policies, now_ms)?
        };

        for policy in required_policies {
            if !eval.has_policy_str(policy) {
                return Err(json_auth_error(
                    403,
                    "insufficient_policy",
                    &format!("Missing required authorization policy '{policy}'"),
                ));
            }
        }

        Ok(eval)
    }
}

#[allow(clippy::result_large_err)]
fn authorize_with_introspection(
    client: &MtlsIntrospectionClient,
    identity: Option<&mu_auth::EdgeIdentity>,
    now_ms: u64,
) -> Result<SessionEvaluation, HttpResponse> {
    let Some(id) = identity else {
        return Err(json_auth_error(
            401,
            "authentication_required",
            "Authentication via trusted edge proxy is required",
        ));
    };
    let normalized_login = id.login.as_str().trim().to_ascii_lowercase();
    let resp = client
        .lookup_or_fetch(&normalized_login, now_ms)
        .map_err(|err| match err {
            IntrospectionError::Rejected(404) => json_auth_error(
                403,
                "forbidden",
                "Authenticated user is not bound to any platform role",
            ),
            IntrospectionError::ExpiredOrRevoked => json_auth_error(
                403,
                "session_revoked_or_expired",
                "Authenticated session is revoked or expired",
            ),
            other => json_auth_error(
                403,
                "introspection_failed",
                &format!("Session introspection failed closed: {other}"),
            ),
        })?;
    Ok(introspection_to_session_evaluation(
        &normalized_login,
        &resp,
    ))
}

#[allow(clippy::result_large_err)]
fn authorize_with_bundle(
    bundle: &RwLock<ModelRunnerAuthBundle>,
    identity: Option<&mu_auth::EdgeIdentity>,
    required_policies: &[&str],
    now_ms: u64,
) -> Result<SessionEvaluation, HttpResponse> {
    let guard = bundle.read().unwrap_or_else(PoisonError::into_inner);
    let (principal, leases) = match identity {
        None => (Principal::Anonymous, RoleLeases::default()),
        Some(id) => {
            let normalized_login = id.login.as_str().trim().to_ascii_lowercase();
            let Some(operator) = guard.operators.get(&normalized_login) else {
                return Err(json_auth_error(
                    403,
                    "forbidden",
                    "Authenticated user is not bound to any platform role",
                ));
            };
            (
                Principal::Authenticated {
                    login: normalized_login,
                    passkey_count: operator.passkey_count,
                    bound_roles: operator.bound_roles.clone(),
                },
                operator.leases.clone(),
            )
        }
    };

    let eval = guard
        .authority
        .evaluate_session(&principal, &leases, now_ms)
        .map_err(|err| json_auth_error(403, "policy_evaluation_failed", &err.to_string()))?;

    if identity.is_none()
        && !required_policies
            .iter()
            .all(|policy| eval.has_policy_str(policy))
    {
        return Err(json_auth_error(
            401,
            "authentication_required",
            "Authentication via trusted edge proxy is required",
        ));
    }

    if eval.passkey_enrollment_required {
        return Err(json_auth_error(
            403,
            "passkey_enrollment_required",
            "Passkey enrollment is required before Model-Runner policy folios become active",
        ));
    }

    Ok(eval)
}

/// Configuration for `/api/mr/v1/connection` OpenAI API hints and rootless WireGuard JSON reader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRunnerConnectionConfig {
    /// Generic OpenAI-compatible API base URL advertised to authorized operators.
    pub openai_base_url: String,
    /// OpenAI-compatible HTTP routes supported by [`crate::protocol::ProtocolServer`].
    pub openai_routes: Vec<String>,
    /// Human-readable authentication header guidance string.
    pub auth_header_guide: String,
    /// Generic WireGuard VPN endpoint (`host:port`, configurable; empty if unset).
    pub wireguard_endpoint: String,
    /// Generic WireGuard tunnel CIDR (configurable; empty if unset).
    pub tunnel_cidr: String,
    /// Fallback interface state reported when no status JSON file is configured.
    pub default_interface_state: String,
    /// Path to rootless WireGuard JSON status file (read without `CAP_NET_ADMIN`).
    pub wireguard_status_path: Option<PathBuf>,
}

impl Default for ModelRunnerConnectionConfig {
    fn default() -> Self {
        Self {
            openai_base_url: "http://127.0.0.1:8080/v1".to_owned(),
            openai_routes: vec![
                "/v1/models".to_owned(),
                "/v1/chat/completions".to_owned(),
                "/v1/messages".to_owned(),
            ],
            auth_header_guide:
                "Authorization: Bearer <token> or X-Proxy-Secret + X-Forwarded-User via trusted edge proxy"
                    .to_owned(),
            wireguard_endpoint: String::new(),
            tunnel_cidr: String::new(),
            default_interface_state: "unconfigured".to_owned(),
            wireguard_status_path: None,
        }
    }
}

/// Combined endpoint & authorization configuration for `/api/mr/v1/*` routes on `ProtocolServer`.
#[derive(Debug, Clone)]
pub struct ModelRunnerEndpointConfig {
    /// Authorization verifier policy (`fail_closed()` by default).
    pub auth: ModelRunnerAuthPolicy,
    /// Bounded host `RLIMIT_MEMLOCK` ceiling reported by `/api/mr/v1/status`.
    pub memlock_ceiling_bytes: u64,
    /// OpenAI API metadata and rootless WireGuard status file path.
    pub connection: ModelRunnerConnectionConfig,
}

impl Default for ModelRunnerEndpointConfig {
    fn default() -> Self {
        Self {
            auth: ModelRunnerAuthPolicy::fail_closed(),
            memlock_ceiling_bytes: BOUNDED_MEMLOCK_CEILING_BYTES,
            connection: ModelRunnerConnectionConfig::default(),
        }
    }
}

impl ModelRunnerEndpointConfig {
    /// Loads [`ModelRunnerEndpointConfig`] from standard `JERO_MANAGER_*` environment variables,
    /// failing closed on missing/invalid proxy secret or policy bundle files.
    #[must_use]
    pub fn from_env() -> Self {
        let mut cfg = Self::default();

        if let Some(parsed) = std::env::var(ENV_MEMLOCK_CEILING_BYTES)
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
        {
            cfg.memlock_ceiling_bytes = parsed;
        }

        if let Ok(base_url) = std::env::var(ENV_OPENAI_BASE_URL) {
            let trimmed = base_url.trim();
            if !trimmed.is_empty() {
                trimmed.clone_into(&mut cfg.connection.openai_base_url);
            }
        }

        if let Ok(routes) = std::env::var(ENV_OPENAI_ROUTES) {
            let parsed_routes: Vec<String> = routes
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .collect();
            if !parsed_routes.is_empty() {
                cfg.connection.openai_routes = parsed_routes;
            }
        }

        if let Ok(guide) = std::env::var(ENV_AUTH_HEADER_GUIDE) {
            let trimmed = guide.trim();
            if !trimmed.is_empty() {
                trimmed.clone_into(&mut cfg.connection.auth_header_guide);
            }
        }

        if let Ok(endpoint) = std::env::var(ENV_WIREGUARD_ENDPOINT) {
            endpoint
                .trim()
                .clone_into(&mut cfg.connection.wireguard_endpoint);
        }
        if let Ok(cidr) = std::env::var(ENV_WIREGUARD_TUNNEL_CIDR) {
            cidr.trim().clone_into(&mut cfg.connection.tunnel_cidr);
        }
        if let Ok(state) = std::env::var(ENV_WIREGUARD_INTERFACE_STATE) {
            let trimmed = state.trim();
            if !trimmed.is_empty() {
                trimmed.clone_into(&mut cfg.connection.default_interface_state);
            }
        }
        if let Ok(path) = std::env::var(ENV_WIREGUARD_STATUS_FILE) {
            let trimmed = path.trim();
            if !trimmed.is_empty() {
                cfg.connection.wireguard_status_path = Some(PathBuf::from(trimmed));
            }
        }

        let allow_loopback = std::env::var(ENV_ALLOW_LOOPBACK_NO_SECRET)
            .is_ok_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"));

        if let Some(policy) =
            EdgeAuthConfig::from_env(ENV_PROXY_SECRET, ENV_PROXY_SECRET_FILE, allow_loopback)
                .ok()
                .and_then(|edge_cfg| match MtlsIntrospectionConfig::from_env() {
                    Some(Ok(mtls_cfg)) => MtlsIntrospectionClient::new(&mtls_cfg)
                        .ok()
                        .map(|client| ModelRunnerAuthPolicy::with_introspection(edge_cfg, client)),
                    Some(Err(_)) => None,
                    None => load_auth_bundle_from_env()
                        .and_then(|bundle| ModelRunnerAuthPolicy::new(edge_cfg, bundle).ok()),
                })
        {
            cfg.auth = policy;
        }

        cfg
    }
}

fn load_auth_bundle_from_env() -> Option<ModelRunnerAuthBundle> {
    let raw_path = std::env::var(ENV_AUTH_POLICY_FILE).ok()?;
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return None;
    }
    let resolved_json = resolve_secret_value(trimmed)?;
    let parsed: ModelRunnerAuthBundle = serde_json::from_str(&resolved_json).ok()?;
    parsed.into_validated().ok()
}

/// Handles `GET /api/mr/v1/status` with `mu-auth` verification (`mr:models.read` + `mr:queue.read`),
/// gating runtime paths and diagnostic metadata on `mr:unredacted.read` / `system:unredacted.read`.
#[must_use]
pub fn handle_mr_status(
    req: &HttpRequest,
    peer_ip: Option<IpAddr>,
    runtime: &ControlPlaneRuntime,
    cfg: &ModelRunnerEndpointConfig,
) -> HttpResponse {
    let eval = match cfg.auth.authorize_request(
        req,
        peer_ip,
        &[POLICY_MR_MODELS_READ, POLICY_MR_QUEUE_READ],
    ) {
        Ok(eval) => eval,
        Err(resp) => return resp,
    };
    if req.method != "GET" {
        return method_not_allowed_get();
    }

    let unredacted = eval.policies.has_unredacted_read(POLICY_MR_UNREDACTED_READ);
    let snapshot =
        build_status_snapshot_with_redaction(runtime, cfg.memlock_ceiling_bytes, unredacted);
    serialize_json_ok(&snapshot)
}

/// Handles `GET /api/mr/v1/connection` with `mu-auth` verification (`mr:openai_api.read` + `mr:wireguard_vpn.read`),
/// gating runtime status file paths and diagnostic details on `mr:unredacted.read` / `system:unredacted.read`
/// while preserving unconditional WireGuard key redaction.
#[must_use]
pub fn handle_mr_connection(
    req: &HttpRequest,
    peer_ip: Option<IpAddr>,
    cfg: &ModelRunnerEndpointConfig,
) -> HttpResponse {
    let eval = match cfg.auth.authorize_request(
        req,
        peer_ip,
        &[POLICY_MR_OPENAI_API_READ, POLICY_MR_WIREGUARD_VPN_READ],
    ) {
        Ok(eval) => eval,
        Err(resp) => return resp,
    };
    if req.method != "GET" {
        return method_not_allowed_get();
    }

    let unredacted = eval.policies.has_unredacted_read(POLICY_MR_UNREDACTED_READ);
    let payload = build_connection_response_with_redaction(&cfg.connection, unredacted);
    serialize_json_ok(&payload)
}

/// Computes the deterministic redacted [`ModelRunnerStatusResponse`] snapshot from [`ControlPlaneRuntime`].
#[must_use]
pub fn build_status_snapshot(
    runtime: &ControlPlaneRuntime,
    memlock_ceiling_bytes: u64,
) -> ModelRunnerStatusResponse {
    build_status_snapshot_with_redaction(runtime, memlock_ceiling_bytes, false)
}

/// Computes [`ModelRunnerStatusResponse`] with optional `mr:unredacted.read` runtime paths and diagnostics.
#[must_use]
pub fn build_status_snapshot_with_redaction(
    runtime: &ControlPlaneRuntime,
    memlock_ceiling_bytes: u64,
    unredacted: bool,
) -> ModelRunnerStatusResponse {
    let placements = runtime.model_placement_snapshots();
    let queue_mgr = runtime.queue_mgr();
    let (total_depth, is_executing, estimated_wait_ms) = queue_mgr.aggregate_status();

    let mut models = Vec::with_capacity(placements.len());
    let mut mlock_used_bytes = 0_u64;

    for record in placements {
        let model_queue_depth =
            u32::try_from(queue_mgr.queue_depth(&record.model_id)).unwrap_or(u32::MAX);
        let mlock_bytes = if !record.is_alive {
            0
        } else if let Some(explicit) = runtime.model_mlock_bytes(&record.model_id) {
            explicit
        } else {
            let kv_bytes = estimate_bounded_kv_memlock_kb(record.n_ctx, 0).saturating_mul(1024);
            let weights_bytes = record
                .weights_path
                .as_ref()
                .and_then(|p| std::fs::metadata(p).ok())
                .filter(std::fs::Metadata::is_file)
                .map_or(0, |meta| meta.len());
            kv_bytes
                .saturating_add(weights_bytes)
                .min(memlock_ceiling_bytes)
        };

        mlock_used_bytes = mlock_used_bytes.saturating_add(mlock_bytes);
        let (weights_path, pid, advisory_notice) = if unredacted {
            (
                record
                    .weights_path
                    .as_ref()
                    .map(|p| scrub_mr_diagnostic_secrets(&p.to_string_lossy())),
                record.pid,
                record
                    .advisory_notice
                    .as_deref()
                    .map(scrub_mr_diagnostic_secrets),
            )
        } else {
            (None, None, None)
        };

        models.push(ResidentModelStatus {
            model_id: record.model_id,
            cluster: record.cluster,
            is_alive: record.is_alive,
            n_ctx: u32::try_from(record.n_ctx).unwrap_or(u32::MAX),
            mlock_bytes,
            memlock_ceiling_bytes,
            queue_depth: model_queue_depth,
            weights_path,
            pid,
            advisory_notice,
        });
    }

    let (node_id, collector_endpoint) = if unredacted {
        let telemetry = runtime.telemetry();
        let node = scrub_mr_diagnostic_secrets(telemetry.node_id());
        let collector = telemetry.collector_endpoint().map(|ep| {
            let formatted = match ep {
                CollectorEndpoint::Tcp(addr) => format!("tcp://{addr}"),
                CollectorEndpoint::Unix(path) => format!("unix://{}", path.display()),
            };
            scrub_mr_diagnostic_secrets(&formatted)
        });
        (Some(node), collector)
    } else {
        (None, None)
    };

    ModelRunnerStatusResponse {
        total_queue_depth: u32::try_from(total_depth).unwrap_or(u32::MAX),
        is_executing,
        estimated_wait_ms,
        mlock_used_bytes,
        memlock_ceiling_bytes,
        models,
        node_id,
        collector_endpoint,
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
struct RawWireGuardStatusFile {
    wireguard_endpoint: Option<String>,
    endpoint: Option<String>,
    tunnel_cidr: Option<String>,
    interface_state: Option<String>,
    state: Option<String>,
    peers: Vec<RawWireGuardPeer>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
struct RawWireGuardPeer {
    public_key_prefix: Option<String>,
    public_key: Option<String>,
    allowed_ips: String,
    latest_handshake_epoch_ms: Option<u64>,
    latest_handshake_secs: Option<u64>,
    rx_bytes: u64,
    tx_bytes: u64,
}

/// Redacts a WireGuard peer public key to at most 8 printable characters followed by `"..."`.
#[must_use]
pub fn redact_public_key_prefix(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_end_matches("...")
        .chars()
        .filter(|c| !c.is_control() && !c.is_whitespace())
        .take(PUBLIC_KEY_PREFIX_CHARS)
        .collect::<String>();
    if trimmed.is_empty() {
        "(none)".to_owned()
    } else {
        format!("{trimmed}...")
    }
}

/// Builds a sanitized [`ModelRunnerConnectionResponse`] from generic OpenAI config and optional
/// rootless WireGuard JSON status file without requiring `CAP_NET_ADMIN`.
#[must_use]
pub fn build_connection_response(
    cfg: &ModelRunnerConnectionConfig,
) -> ModelRunnerConnectionResponse {
    build_connection_response_with_redaction(cfg, false)
}

/// Builds a [`ModelRunnerConnectionResponse`] with optional `mr:unredacted.read` runtime status path
/// and diagnostic detail while unconditionally redacting WireGuard keys and secrets.
#[must_use]
pub fn build_connection_response_with_redaction(
    cfg: &ModelRunnerConnectionConfig,
    unredacted: bool,
) -> ModelRunnerConnectionResponse {
    let mut wireguard_endpoint = cfg.wireguard_endpoint.clone();
    let mut tunnel_cidr = cfg.tunnel_cidr.clone();
    let mut interface_state = cfg.default_interface_state.clone();
    let mut peers = Vec::new();
    let mut diagnostic_detail = None;

    if let Some(status_path) = &cfg.wireguard_status_path {
        apply_wireguard_status_file(
            status_path,
            unredacted,
            &mut wireguard_endpoint,
            &mut tunnel_cidr,
            &mut interface_state,
            &mut peers,
            &mut diagnostic_detail,
        );
    }

    let wireguard_status_path = if unredacted {
        cfg.wireguard_status_path
            .as_ref()
            .map(|p| scrub_mr_diagnostic_secrets(&p.to_string_lossy()))
    } else {
        None
    };

    ModelRunnerConnectionResponse {
        openai_base_url: scrub_mr_diagnostic_secrets(&cfg.openai_base_url),
        openai_routes: cfg
            .openai_routes
            .iter()
            .map(|route| scrub_mr_diagnostic_secrets(route))
            .collect(),
        auth_header_guide: scrub_mr_diagnostic_secrets(&cfg.auth_header_guide),
        wireguard_endpoint: scrub_mr_diagnostic_secrets(&wireguard_endpoint),
        tunnel_cidr: scrub_mr_diagnostic_secrets(&tunnel_cidr),
        interface_state: scrub_mr_diagnostic_secrets(&interface_state),
        peers,
        wireguard_status_path,
        diagnostic_detail,
    }
}

fn apply_wireguard_status_file(
    status_path: &Path,
    unredacted: bool,
    wireguard_endpoint: &mut String,
    tunnel_cidr: &mut String,
    interface_state: &mut String,
    peers: &mut Vec<WireGuardPeerSummary>,
    diagnostic_detail: &mut Option<String>,
) {
    let raw = match std::fs::read_to_string(status_path) {
        Ok(raw) => raw,
        Err(err) => {
            "unavailable".clone_into(interface_state);
            if unredacted {
                *diagnostic_detail = Some(scrub_mr_diagnostic_secrets(&format!(
                    "wireguard status read error: {err}"
                )));
            }
            return;
        }
    };

    let parsed = match serde_json::from_str::<RawWireGuardStatusFile>(&raw) {
        Ok(parsed) => parsed,
        Err(err) => {
            "unavailable".clone_into(interface_state);
            if unredacted {
                *diagnostic_detail = Some(scrub_mr_diagnostic_secrets(&format!(
                    "wireguard status parse error: {err}"
                )));
            }
            return;
        }
    };

    if let Some(ep) = parsed
        .wireguard_endpoint
        .as_deref()
        .or(parsed.endpoint.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        ep.clone_into(wireguard_endpoint);
    }
    if let Some(cidr) = parsed
        .tunnel_cidr
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        cidr.clone_into(tunnel_cidr);
    }
    *interface_state = parsed
        .interface_state
        .as_deref()
        .or(parsed.state.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| "up".to_owned(), ToOwned::to_owned);

    *peers = parsed.peers.iter().map(parse_wireguard_peer).collect();
}

fn parse_wireguard_peer(p: &RawWireGuardPeer) -> WireGuardPeerSummary {
    let key_src = p
        .public_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            p.public_key_prefix
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .unwrap_or("");
    let latest_handshake_epoch_ms = match p.latest_handshake_epoch_ms {
        Some(ms) if ms > 0 => Some(ms),
        _ => p
            .latest_handshake_secs
            .filter(|&s| s > 0)
            .map(|s| s.saturating_mul(1000)),
    };
    WireGuardPeerSummary {
        public_key_prefix: redact_public_key_prefix(key_src),
        allowed_ips: scrub_mr_diagnostic_secrets(p.allowed_ips.trim()),
        latest_handshake_epoch_ms,
        rx_bytes: p.rx_bytes,
        tx_bytes: p.tx_bytes,
    }
}

fn serialize_json_ok<T: Serialize>(value: &T) -> HttpResponse {
    match serde_json::to_string_pretty(value) {
        Ok(json) => HttpResponse::json(200, json),
        Err(err) => json_auth_error(
            500,
            "serialization_error",
            &format!("Failed to serialize Model-Runner endpoint response: {err}"),
        ),
    }
}

fn json_auth_error(status: u16, code: &str, message: &str) -> HttpResponse {
    let body = serde_json::json!({
        "error": {
            "code": code,
            "message": message,
        }
    })
    .to_string();
    HttpResponse::error(status, body, Vec::new())
}

fn method_not_allowed_get() -> HttpResponse {
    let body = serde_json::json!({
        "error": {
            "code": "method_not_allowed",
            "message": "Only GET is supported on this endpoint",
        }
    })
    .to_string();
    HttpResponse::error(405, body, vec![("Allow".to_owned(), "GET".to_owned())])
}

#[cfg(test)]
mod tests {
    use super::*;
    use mu_auth::{FolioId, StepUpRequirement};
    use std::net::Ipv4Addr;

    fn test_auth_bundle() -> ModelRunnerAuthBundle {
        let mut role_catalog_roles = vec![
            RoleSpec::pinned_baseline(
                RoleId::new("baseline").expect("baseline id"),
                Some("Baseline"),
                "Minimal baseline role",
            )
            .expect("baseline"),
            RoleSpec::elective(
                RoleId::new("mr-viewer").expect("role id"),
                Some("MR Viewer"),
                "Read-only Model-Runner telemetry",
                StepUpRequirement::None,
            )
            .expect("viewer role"),
            RoleSpec::timed(
                RoleId::new("mr-connect").expect("role id"),
                Some("MR Connect"),
                "Timed Passkey-stepped Model-Runner connection access",
                900,
                300,
            )
            .expect("connect role"),
        ];
        // Make baseline itself grant nothing by default (fail-closed)
        let role_catalog = RoleCatalog::from_roles(role_catalog_roles.drain(..)).expect("catalog");
        let folio_catalog = FolioCatalog::with_canonical_manifests();
        let mut index = RoleFolioIndex::default();
        index
            .set_role_folios(
                RoleId::new("mr-viewer").expect("id"),
                BTreeSet::from([FolioId::new("folio:mr:read").expect("folio")]),
                &folio_catalog,
                &role_catalog,
            )
            .expect("bind mr-viewer");
        index
            .set_role_folios(
                RoleId::new("mr-connect").expect("id"),
                BTreeSet::from([FolioId::new("folio:mr:connect").expect("folio")]),
                &folio_catalog,
                &role_catalog,
            )
            .expect("bind mr-connect");

        let mut bundle =
            ModelRunnerAuthBundle::with_canonical_folios(role_catalog, index).expect("bundle");
        bundle.operators.insert(
            "viewer".to_owned(),
            RegisteredOperator::new(
                1,
                BTreeSet::from([RoleId::new("mr-viewer").expect("id")]),
                RoleLeases {
                    elective_roles: BTreeSet::from([RoleId::new("mr-viewer").expect("id")]),
                    ..RoleLeases::default()
                },
            ),
        );
        bundle
    }

    #[test]
    fn key_redaction_never_exposes_full_wireguard_key() {
        let full = "aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789abcdef=";
        let redacted = redact_public_key_prefix(full);
        assert_eq!(redacted, "aBcDeFgH...");
        assert!(!redacted.contains("iJkLmNoP"));
        assert_eq!(redact_public_key_prefix("   "), "(none)");
    }

    #[test]
    fn policy_enforces_401_on_fail_closed_and_403_on_insufficient_folio() {
        let fail_closed = ModelRunnerAuthPolicy::fail_closed();
        let req = HttpRequest::new("GET", "/api/mr/v1/status", Vec::new());
        let err_resp = fail_closed
            .authorize_request(&req, None, &[POLICY_MR_MODELS_READ, POLICY_MR_QUEUE_READ])
            .expect_err("unconfigured policy must fail closed");
        assert_eq!(err_resp.status, 401);

        let edge_cfg = EdgeAuthConfig::with_proxy_secret("unit-secret-xyz").expect("edge cfg");
        let policy = ModelRunnerAuthPolicy::new(edge_cfg, test_auth_bundle()).expect("policy");

        let spoofed_req = HttpRequest::new("GET", "/api/mr/v1/status", Vec::new())
            .with_header("X-Forwarded-User", "viewer");
        assert_eq!(
            policy
                .authorize_request(
                    &spoofed_req,
                    Some(IpAddr::V4(Ipv4Addr::LOCALHOST)),
                    &[POLICY_MR_MODELS_READ, POLICY_MR_QUEUE_READ],
                )
                .expect_err("missing proxy secret must fail 401")
                .status,
            401
        );

        let ok_status_req = HttpRequest::new("GET", "/api/mr/v1/status", Vec::new())
            .with_header("X-Proxy-Secret", "unit-secret-xyz")
            .with_header("X-Forwarded-User", "viewer");
        assert!(
            policy
                .authorize_request(
                    &ok_status_req,
                    None,
                    &[POLICY_MR_MODELS_READ, POLICY_MR_QUEUE_READ],
                )
                .is_ok()
        );

        let forbidden_connect = HttpRequest::new("GET", "/api/mr/v1/connection", Vec::new())
            .with_header("X-Proxy-Secret", "unit-secret-xyz")
            .with_header("X-Forwarded-User", "viewer");
        assert_eq!(
            policy
                .authorize_request(
                    &forbidden_connect,
                    None,
                    &[POLICY_MR_OPENAI_API_READ, POLICY_MR_WIREGUARD_VPN_READ],
                )
                .expect_err("viewer lacks folio:mr:connect")
                .status,
            403
        );
    }

    #[test]
    fn canonical_super_operator_folios_compatibility_grants_mr_and_unredacted() {
        use mu_auth::canonical_super_operator_folios;

        let super_folios: [FolioId; 15] = canonical_super_operator_folios();
        let super_set: BTreeSet<FolioId> = BTreeSet::from(super_folios);
        assert_eq!(super_set.len(), 15);
        assert!(super_set.contains(&FolioId::new("folio:mr:connect").expect("mr connect folio")));
        assert!(
            super_set.contains(&FolioId::new("folio:mr:unredacted").expect("mr unredacted folio"))
        );
        assert!(
            super_set
                .contains(&FolioId::new("folio:system:unredacted").expect("sys unredacted folio"))
        );

        let folio_catalog = FolioCatalog::with_canonical_manifests();
        let baseline_id = RoleId::new("baseline").expect("baseline");
        let super_id = RoleId::new("super-operator").expect("super-operator");
        let role_catalog = RoleCatalog::from_roles([
            RoleSpec::pinned_baseline(baseline_id.clone(), Some("Baseline"), "baseline")
                .expect("baseline spec"),
            RoleSpec::timed(
                super_id.clone(),
                Some("Super Operator"),
                "super operator",
                1800,
                300,
            )
            .expect("super spec"),
        ])
        .expect("catalog");

        let mut index = RoleFolioIndex::default();
        index
            .set_role_folios(
                baseline_id,
                BTreeSet::from([
                    FolioId::new("folio:mr:read").expect("folio"),
                    FolioId::new("folio:mr:connect").expect("folio"),
                ]),
                &folio_catalog,
                &role_catalog,
            )
            .expect("baseline folios");
        index
            .set_role_folios(super_id.clone(), super_set, &folio_catalog, &role_catalog)
            .expect("super folios");

        let auth = AuthAuthority::new(folio_catalog, role_catalog, index).expect("authority");

        let baseline_principal = Principal::Authenticated {
            login: "baseline-op".to_owned(),
            passkey_count: 1,
            bound_roles: BTreeSet::new(),
        };
        let baseline_eval = auth
            .evaluate_session(&baseline_principal, &RoleLeases::default(), 1_000)
            .expect("baseline eval");
        assert!(baseline_eval.has_policy_str(POLICY_MR_MODELS_READ));
        assert!(baseline_eval.has_policy_str(POLICY_MR_WIREGUARD_VPN_READ));
        assert!(
            !baseline_eval
                .policies
                .has_unredacted_read(POLICY_MR_UNREDACTED_READ)
        );

        let super_principal = Principal::Authenticated {
            login: "super-op".to_owned(),
            passkey_count: 1,
            bound_roles: BTreeSet::from([super_id.clone()]),
        };
        let mut super_leases = RoleLeases::default();
        super_leases
            .activate_timed(&auth.role_catalog, &super_principal, &super_id, 1_000, true)
            .expect("activate super");
        let super_eval = auth
            .evaluate_session(&super_principal, &super_leases, 1_000)
            .expect("super eval");
        assert!(super_eval.has_policy_str(POLICY_MR_MODELS_READ));
        assert!(super_eval.has_policy_str(POLICY_MR_OPENAI_API_READ));
        assert!(super_eval.has_policy_str(POLICY_MR_UNREDACTED_READ));
        assert!(super_eval.has_policy_str(POLICY_SYSTEM_UNREDACTED_READ));
        assert!(
            super_eval
                .policies
                .has_unredacted_read(POLICY_MR_UNREDACTED_READ)
        );
    }

    #[test]
    fn parsed_introspection_endpoint_validates_https_and_paths() {
        let ep1 = ParsedIntrospectionEndpoint::parse("https://node-a.example.invalid:8443")
            .expect("valid https url");
        assert_eq!(ep1.host, "node-a.example.invalid");
        assert_eq!(ep1.port, 8443);
        assert_eq!(
            ep1.session_path("alice"),
            "/internal/auth/v1/sessions/alice"
        );
        assert_eq!(ep1.events_path(), "/internal/auth/v1/events");

        let ep2 = ParsedIntrospectionEndpoint::parse(
            "https://node-a.example.invalid:9443/proxy/internal/auth/v1/sessions/",
        )
        .expect("strip sessions suffix");
        assert_eq!(
            ep2.session_path("bob"),
            "/proxy/internal/auth/v1/sessions/bob"
        );
        assert_eq!(ep2.events_path(), "/proxy/internal/auth/v1/events");

        let ep3 = ParsedIntrospectionEndpoint::parse("https://[::1]:7443").expect("ipv6");
        assert_eq!(ep3.host, "::1");
        assert_eq!(ep3.port, 7443);
        assert_eq!(ep3.host_header, "[::1]:7443");

        assert!(ParsedIntrospectionEndpoint::parse("http://node-a.example.invalid:8443").is_err());
    }

    #[test]
    fn chunked_decoder_and_sse_invalidation_cache_roundtrip() {
        let mut decoder = ChunkedDecoder::default();
        let event_json = serde_json::json!({
            "login": "Alice-Viewer",
            "reason": "role_updated",
            "effective_at_ms": 5000
        })
        .to_string();
        let sse_frame = format!("event: session_invalidation\ndata: {event_json}\n\n");
        let chunk = format!("{:x}\r\n{}\r\n0\r\n\r\n", sse_frame.len(), sse_frame);

        let mut out_bytes = Vec::new();
        decoder
            .push(chunk.as_bytes(), &mut out_bytes, 64 * 1024)
            .expect("decode chunked sse");
        assert!(decoder.is_done());

        let mut acc = SseEventAccumulator::default();
        let events = acc.push_bytes(&out_bytes);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].login, "Alice-Viewer");
        assert_eq!(events[0].reason, "role_updated");

        let cache = RwLock::new(HashMap::from([
            (
                "alice-viewer".to_owned(),
                CachedSession {
                    response: SessionIntrospectionResponse {
                        principal: "alice-viewer".to_owned(),
                        active_roles: BTreeSet::new(),
                        active_policies: BTreeSet::new(),
                        issued_at_ms: 1000,
                        expires_at_ms: None,
                        revoked: false,
                    },
                    fetched_at_ms: 1000,
                },
            ),
            (
                "bob".to_owned(),
                CachedSession {
                    response: SessionIntrospectionResponse {
                        principal: "bob".to_owned(),
                        active_roles: BTreeSet::new(),
                        active_policies: BTreeSet::new(),
                        issued_at_ms: 1000,
                        expires_at_ms: None,
                        revoked: false,
                    },
                    fetched_at_ms: 1000,
                },
            ),
        ]));

        apply_invalidation_to_cache(&cache, &events[0].login);
        let guard = cache.read().expect("read cache");
        assert!(!guard.contains_key("alice-viewer"));
        assert!(guard.contains_key("bob"));
        drop(guard);

        apply_invalidation_to_cache(&cache, "*");
        assert!(cache.read().expect("read cache").is_empty());
    }

    #[test]
    fn unredacted_gating_on_connection_masks_paths_and_scrubs_wireguard_secrets() {
        let cfg = ModelRunnerConnectionConfig {
            openai_base_url: "https://api.example.invalid/v1".to_owned(),
            openai_routes: vec!["/v1/models".to_owned()],
            auth_header_guide: "Authorization: Bearer leak-token-abc".to_owned(),
            wireguard_endpoint: "node-a.example.invalid:51820".to_owned(),
            tunnel_cidr: "192.0.2.10/24".to_owned(),
            default_interface_state: "up".to_owned(),
            wireguard_status_path: Some(PathBuf::from(
                "/var/lib/jero-runner/nonexistent-wg-private_key=secret123.json",
            )),
        };

        let baseline = build_connection_response_with_redaction(&cfg, false);
        assert_eq!(baseline.wireguard_status_path, None);
        assert_eq!(baseline.diagnostic_detail, None);
        assert!(!baseline.auth_header_guide.contains("leak-token-abc"));

        let unredacted = build_connection_response_with_redaction(&cfg, true);
        assert!(unredacted.wireguard_status_path.is_some());
        assert!(
            !unredacted
                .wireguard_status_path
                .as_deref()
                .unwrap_or("")
                .contains("secret123")
        );
        assert!(unredacted.diagnostic_detail.is_some());
        assert!(!unredacted.auth_header_guide.contains("leak-token-abc"));
    }
}

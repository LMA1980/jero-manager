//! Task-aware multi-host model router with anti-thrashing residency control (`#202`, `#204`).
//!
//! Coordinates warm local inference (`jero-engine --standalone --serve-openai` on loopback),
//! optional remote OpenAI-compatible HTTP/mTLS endpoints or `jero-engine --rpc-listen` mTLS peers,
//! and optional distributed pipeline (`--distributed --layer-split`) execution.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::mcp::compress::{CompressOptions, compress_log, looks_like_log};
use crate::mcp::tokens::{TokenLedger, TokenStats};

const DEFAULT_MIN_SWAP_INTERVAL_SECS: u64 = 120;
const DEFAULT_MIN_FREE_RAM_MIB: u64 = 4096;
const DEFAULT_IDLE_UNLOAD_SECS: u64 = 600;
const DEFAULT_CONNECT_TIMEOUT_MS: u64 = 1500;
const DEFAULT_REQUEST_TIMEOUT_MS: u64 = 180_000;
const DEFAULT_WARM_STARTUP_TIMEOUT_MS: u64 = 20_000;
const DEFAULT_MAX_CHUNK_CHARS: usize = 6000;
const DEFAULT_MAX_TOKENS: usize = 256;
const MAX_HTTP_BODY_BYTES: usize = 8 * 1024 * 1024;

/// Residency policy governing model swaps on the local host to prevent RAM/swap thrashing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyPolicy {
    /// Keeps one warm local model pinned and offloads heavy reasoning tasks to the remote peer.
    #[default]
    DualHostSplit,
    /// Never swaps the pinned local model regardless of task kind.
    SinglePinned,
    /// Permits local swaps only after `min_swap_interval_secs` and when free RAM allows.
    BoundedLru,
}

impl ResidencyPolicy {
    /// Parses a residency policy string from env vars or CLI args.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "dual_host_split" | "dual-host-split" | "dual" => Some(Self::DualHostSplit),
            "single_pinned" | "single-pinned" | "single" => Some(Self::SinglePinned),
            "bounded_lru" | "bounded-lru" | "lru" => Some(Self::BoundedLru),
            _ => None,
        }
    }

    /// Canonical `snake_case` policy identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DualHostSplit => "dual_host_split",
            Self::SinglePinned => "single_pinned",
            Self::BoundedLru => "bounded_lru",
        }
    }
}

/// Anti-thrashing residency parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ResidencyConfig {
    /// Active residency enforcement policy.
    pub policy: ResidencyPolicy,
    /// Maximum local models kept resident simultaneously (`1` in current supervisor).
    pub max_local_resident_models: usize,
    /// Minimum elapsed seconds between local model swaps in `bounded_lru` mode.
    pub min_swap_interval_secs: u64,
    /// Minimum host available RAM (MiB) required before swapping local models.
    pub min_free_ram_mib: u64,
    /// Idle seconds after which an unused local worker may be unloaded (`0` disables).
    pub idle_unload_secs: u64,
}

impl Default for ResidencyConfig {
    fn default() -> Self {
        Self {
            policy: ResidencyPolicy::DualHostSplit,
            max_local_resident_models: 1,
            min_swap_interval_secs: DEFAULT_MIN_SWAP_INTERVAL_SECS,
            min_free_ram_mib: DEFAULT_MIN_FREE_RAM_MIB,
            idle_unload_secs: DEFAULT_IDLE_UNLOAD_SECS,
        }
    }
}

/// Logical task class used by `local_assist` to pick the best resident host and model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    /// Automatically classify from instruction and input contents.
    #[default]
    Auto,
    /// Build, clippy, test, or CI log triage.
    LogTriage,
    /// Fast summarization of prose, docs, or compressed logs.
    FastSummary,
    /// Code explanation and targeted file review.
    CodeExplain,
    /// Draft commit messages, changelogs, or PR descriptions.
    PrDraft,
    /// Hunk-aware code review identifying defects, edge cases, and minimal fixes.
    CodeReview,
    /// Conversational Q&A and interactive chat turns.
    Chat,
    /// Multi-step execution planning, architecture decomposition, and task sequencing.
    Planning,
    /// Deeper architectural reasoning, audit, or root-cause analysis.
    DeepReasoning,
    /// Explicit multi-host layer-split pipeline execution.
    DistributedPipeline,
}

impl TaskKind {
    /// Parses a task kind string from MCP tool parameters.
    #[must_use]
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("log_triage" | "log-triage" | "log" | "triage") => Self::LogTriage,
            Some("fast_summary" | "fast-summary" | "summary" | "summarize") => Self::FastSummary,
            Some("code_explain" | "code-explain" | "code" | "explain") => Self::CodeExplain,
            Some("code_review" | "code-review" | "review" | "diff_review") => Self::CodeReview,
            Some("chat" | "conversation") => Self::Chat,
            Some("planning" | "plan" | "architecture") => Self::Planning,
            Some("pr_draft" | "pr-draft" | "pr") => Self::PrDraft,
            Some(
                "deep_reasoning" | "deep-reasoning" | "reasoning" | "deep" | "audit" | "thinking"
                | "think",
            ) => Self::DeepReasoning,
            Some("distributed_pipeline" | "distributed-pipeline" | "distributed" | "pipeline") => {
                Self::DistributedPipeline
            }
            _ => Self::Auto,
        }
    }

    /// Canonical `snake_case` identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::LogTriage => "log_triage",
            Self::FastSummary => "fast_summary",
            Self::CodeExplain => "code_explain",
            Self::CodeReview => "code_review",
            Self::Chat => "chat",
            Self::Planning => "planning",
            Self::PrDraft => "pr_draft",
            Self::DeepReasoning => "deep_reasoning",
            Self::DistributedPipeline => "distributed_pipeline",
        }
    }

    /// Returns `true` for coding, diff, log, planning, or reasoning tasks where `\nUser:` / `\nTask:` must
    /// not truncate answers mid-output.
    #[must_use]
    pub const fn preserves_code_markers(self) -> bool {
        matches!(
            self,
            Self::CodeExplain
                | Self::CodeReview
                | Self::LogTriage
                | Self::Planning
                | Self::PrDraft
                | Self::DeepReasoning
        )
    }
}

/// Optional mutual-TLS client certificate settings.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TlsClientPaths {
    /// CA certificate bundle PEM path.
    pub ca_path: Option<PathBuf>,
    /// Client certificate chain PEM path.
    pub cert_path: Option<PathBuf>,
    /// Client private key PEM path.
    pub key_path: Option<PathBuf>,
    /// Optional TLS SNI / SAN override hostname.
    pub server_name: Option<String>,
}

/// Local model profile managed by the warm `jero-engine --standalone --serve-openai` supervisor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalModelProfile {
    /// Short alias (e.g. `"fast"`, `"coder"`).
    pub alias: String,
    /// Path to local GGUF model weights.
    pub model_path: PathBuf,
    /// Cluster label passed to `jero-engine --cluster`.
    #[serde(default = "default_cluster")]
    pub cluster: String,
    /// Optional explicit worker thread count.
    #[serde(default)]
    pub threads: Option<usize>,
    /// Context window capacity.
    #[serde(default = "default_n_ctx")]
    pub n_ctx: usize,
    /// Task roles preferred for this model profile.
    #[serde(default)]
    pub roles: Vec<TaskKind>,
    /// Marks this profile as the pinned default under `dual_host_split` / `single_pinned`.
    #[serde(default)]
    pub pinned_default: bool,
    /// Optional default thinking-mode preference for this profile (`None` = task-driven default).
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// Optional recurrent loop override (`1..=4`) passed via `--recurrent-loops`.
    #[serde(default)]
    pub recurrent_loops: Option<u32>,
    /// Optional recurrent KV mode (`per_loop` / `last_loop`) passed via `--recurrent-kv-mode`.
    #[serde(default)]
    pub recurrent_kv_mode: Option<String>,
}

fn default_cluster() -> String {
    "auto".to_owned()
}

const fn default_n_ctx() -> usize {
    2048
}

const fn default_connect_timeout_ms() -> u64 {
    DEFAULT_CONNECT_TIMEOUT_MS
}

const fn default_request_timeout_ms() -> u64 {
    DEFAULT_REQUEST_TIMEOUT_MS
}

const fn default_max_chunk_chars() -> usize {
    DEFAULT_MAX_CHUNK_CHARS
}

const fn default_warm_startup_timeout_ms() -> u64 {
    DEFAULT_WARM_STARTUP_TIMEOUT_MS
}

const fn default_max_tokens() -> usize {
    DEFAULT_MAX_TOKENS
}

fn default_remote_label() -> String {
    "remote-peer".to_owned()
}

fn default_openai_model() -> String {
    "jero".to_owned()
}

/// Transport protocol used to reach a remote compute peer.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RemoteTransport {
    /// OpenAI-compatible HTTP/1.1 or HTTPS (optionally mTLS) `/v1/chat/completions` endpoint.
    OpenAiHttp {
        /// Base URL (e.g. `https://worker-riscv64.example:8443/v1` or `http://127.0.0.1:8080/v1`).
        url: String,
        /// Model identifier sent in the JSON request body.
        #[serde(default = "default_openai_model")]
        model_id: String,
        /// Optional mTLS client PEM paths for `https://` endpoints.
        #[serde(default)]
        tls: TlsClientPaths,
    },
    /// Warm remote `jero-engine --rpc-listen` peer accessed via `--distributed --remote-full`.
    JeroRpc {
        /// Remote `host:port` RPC endpoint.
        peer_addr: String,
        /// Local model file matching the remote peer's architecture and vocabulary.
        local_model_path: PathBuf,
        /// Local coordinator cluster label.
        #[serde(default = "default_cluster")]
        cluster: String,
        /// Context window capacity passed to the coordinator.
        #[serde(default = "default_n_ctx")]
        n_ctx: usize,
        /// Mutual TLS client PEM paths (required for non-loopback peers).
        #[serde(default)]
        tls: TlsClientPaths,
        /// Permits plaintext RPC strictly on loopback addresses.
        #[serde(default)]
        insecure_loopback: bool,
    },
}

/// Remote inference peer configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemotePeerConfig {
    /// Transport configuration for the remote peer.
    pub transport: RemoteTransport,
    /// Human-readable hardware description reported in `fleet_status`.
    #[serde(default = "default_remote_label")]
    pub hardware_label: String,
    /// Task roles routed to the remote peer when reachable.
    #[serde(default)]
    pub roles: Vec<TaskKind>,
    /// TCP connect / probe timeout in milliseconds.
    #[serde(default = "default_connect_timeout_ms")]
    pub connect_timeout_ms: u64,
    /// Full inference request timeout in milliseconds.
    #[serde(default = "default_request_timeout_ms")]
    pub request_timeout_ms: u64,
}

/// Optional distributed layer-split pipeline configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistributedPipelineProfile {
    /// Remote `host:port` RPC endpoint hosting shard `layer_split..total_layers`.
    pub peer_addr: String,
    /// Shared model weights path on the local coordinator.
    pub model_path: PathBuf,
    /// Layer index where local shard ends and remote shard starts.
    pub layer_split: usize,
    /// Context window capacity.
    #[serde(default = "default_n_ctx")]
    pub n_ctx: usize,
    /// Local coordinator cluster label.
    #[serde(default = "default_cluster")]
    pub cluster: String,
    /// Mutual TLS client PEM paths (required for non-loopback peers).
    #[serde(default)]
    pub tls: TlsClientPaths,
    /// Permits plaintext RPC strictly on loopback addresses.
    #[serde(default)]
    pub insecure_loopback: bool,
}

/// Complete configuration for [`FleetRouter`], loaded from `JERO_MCP_CONFIG` plus env overrides.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct McpRouterConfig {
    /// Path to `jero-engine` executable.
    pub engine_bin: PathBuf,
    /// Anti-thrashing residency rules.
    pub residency: ResidencyConfig,
    /// Local model profiles supervised on demand.
    pub local_models: Vec<LocalModelProfile>,
    /// Optional pre-running local `OpenAI` base URL (useful for external daemons and tests).
    pub local_openai_url: Option<String>,
    /// Optional model identifier sent to `local_openai_url`.
    pub local_openai_model: Option<String>,
    /// Optional remote inference peer.
    pub remote_peer: Option<RemotePeerConfig>,
    /// Optional multi-host layer-split pipeline profile.
    pub distributed_pipeline: Option<DistributedPipelineProfile>,
    /// Maximum input characters per map-reduce chunk.
    #[serde(default = "default_max_chunk_chars")]
    pub max_chunk_chars: usize,
    /// Timeout waiting for a newly spawned warm local `jero-engine` to print its listen URL.
    #[serde(default = "default_warm_startup_timeout_ms")]
    pub warm_startup_timeout_ms: u64,
    /// Default completion token cap when omitted by the tool call.
    #[serde(default = "default_max_tokens")]
    pub default_max_tokens: usize,
}

impl Default for McpRouterConfig {
    fn default() -> Self {
        Self {
            engine_bin: default_engine_bin(),
            residency: ResidencyConfig::default(),
            local_models: Vec::new(),
            local_openai_url: None,
            local_openai_model: None,
            remote_peer: None,
            distributed_pipeline: None,
            max_chunk_chars: DEFAULT_MAX_CHUNK_CHARS,
            warm_startup_timeout_ms: DEFAULT_WARM_STARTUP_TIMEOUT_MS,
            default_max_tokens: DEFAULT_MAX_TOKENS,
        }
    }
}

fn resolve_user_home_dir() -> Option<PathBuf> {
    if let Some(home) = std::env::var_os("HOME").filter(|h| !h.is_empty()) {
        let p = PathBuf::from(home);
        if p.is_dir() {
            return Some(p);
        }
    }
    #[cfg(unix)]
    if let Some(user) = std::env::var("USER").ok().filter(|u| !u.trim().is_empty()) {
        let u = user.trim();
        for base in ["/Users", "/home"] {
            let p = Path::new(base).join(u);
            if p.is_dir() {
                return Some(p);
            }
        }
    }
    None
}

fn default_mcp_config_path() -> Option<PathBuf> {
    resolve_user_home_dir().map(|h| h.join(".config/jero-mcp/config.json"))
}

fn default_engine_bin() -> PathBuf {
    if let Some(home) = resolve_user_home_dir() {
        let candidate = home.join(".local/bin/jero-engine");
        if candidate.is_file() {
            return candidate;
        }
    }
    let sys_candidate = PathBuf::from("/usr/local/bin/jero-engine");
    if sys_candidate.is_file() {
        return sys_candidate;
    }
    PathBuf::from("jero-engine")
}

fn find_openscad_binary_exists() -> bool {
    for candidate in [
        "/opt/homebrew/bin/openscad",
        "/usr/local/bin/openscad",
        "/usr/bin/openscad",
    ] {
        if Path::new(candidate).is_file() {
            return true;
        }
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            if dir.join("openscad").is_file() {
                return true;
            }
        }
    }
    false
}

impl McpRouterConfig {
    /// Loads router config from `JERO_MCP_CONFIG` (JSON file) if set, otherwise auto-discovers
    /// `~/.config/jero-mcp/config.json` (unless `JERO_MCP_NO_DEFAULT_CONFIG` or `JERO_MCP_MODEL` is
    /// set), then applies env overrides.
    ///
    /// # Errors
    /// Returns a descriptive error string if the config file cannot be read or parsed, or if an
    /// environment override contains an invalid value.
    #[allow(clippy::too_many_lines)]
    pub fn from_env() -> Result<Self, String> {
        let explicit_cfg = std::env::var("JERO_MCP_CONFIG")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let has_model_override =
            std::env::var("JERO_MCP_MODEL").is_ok_and(|s| !s.trim().is_empty());
        let disable_default_cfg = std::env::var_os("JERO_MCP_NO_DEFAULT_CONFIG").is_some();

        let mut cfg = if let Some(path) = explicit_cfg {
            let content = std::fs::read_to_string(&path)
                .map_err(|e| format!("failed to read JERO_MCP_CONFIG `{path}`: {e}"))?;
            serde_json::from_str::<Self>(&content)
                .map_err(|e| format!("failed to parse JERO_MCP_CONFIG `{path}`: {e}"))?
        } else if !disable_default_cfg
            && !has_model_override
            && let Some(default_path) = default_mcp_config_path()
            && default_path.is_file()
        {
            let content = std::fs::read_to_string(&default_path).map_err(|e| {
                format!(
                    "failed to read default MCP config `{}`: {e}",
                    default_path.display()
                )
            })?;
            serde_json::from_str::<Self>(&content).map_err(|e| {
                format!(
                    "failed to parse default MCP config `{}`: {e}",
                    default_path.display()
                )
            })?
        } else {
            Self::default()
        };

        if let Ok(bin) = std::env::var("JERO_MCP_ENGINE_BIN")
            && !bin.trim().is_empty()
        {
            cfg.engine_bin = PathBuf::from(bin.trim());
        }
        if let Ok(pol) = std::env::var("JERO_MCP_RESIDENCY_POLICY")
            && !pol.trim().is_empty()
        {
            cfg.residency.policy = ResidencyPolicy::parse(&pol).ok_or_else(|| {
                format!(
                    "invalid JERO_MCP_RESIDENCY_POLICY `{pol}` (expected dual_host_split, single_pinned, or bounded_lru)"
                )
            })?;
        }
        if let Ok(model) = std::env::var("JERO_MCP_MODEL")
            && !model.trim().is_empty()
        {
            let cluster = std::env::var("JERO_MCP_CLUSTER")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(default_cluster);
            let n_ctx = std::env::var("JERO_MCP_N_CTX")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&v| v > 0)
                .unwrap_or_else(default_n_ctx);
            cfg.local_models.insert(
                0,
                LocalModelProfile {
                    alias: "env-default".to_owned(),
                    model_path: PathBuf::from(model.trim()),
                    cluster,
                    threads: None,
                    n_ctx,
                    roles: vec![
                        TaskKind::LogTriage,
                        TaskKind::FastSummary,
                        TaskKind::CodeExplain,
                    ],
                    pinned_default: true,
                    enable_thinking: None,
                    recurrent_loops: None,
                    recurrent_kv_mode: None,
                },
            );
        }
        if let Ok(remote_url) = std::env::var("JERO_MCP_REMOTE_URL")
            && !remote_url.trim().is_empty()
        {
            let tls = TlsClientPaths {
                ca_path: env_path("JERO_MCP_TLS_CA"),
                cert_path: env_path("JERO_MCP_TLS_CERT"),
                key_path: env_path("JERO_MCP_TLS_KEY"),
                server_name: env_string("JERO_MCP_TLS_SERVER_NAME"),
            };
            let model_id = env_string("JERO_MCP_REMOTE_MODEL").unwrap_or_else(default_openai_model);
            cfg.remote_peer = Some(RemotePeerConfig {
                transport: RemoteTransport::OpenAiHttp {
                    url: remote_url.trim().to_owned(),
                    model_id,
                    tls,
                },
                hardware_label: env_string("JERO_MCP_REMOTE_LABEL")
                    .unwrap_or_else(default_remote_label),
                roles: vec![TaskKind::DeepReasoning, TaskKind::PrDraft],
                connect_timeout_ms: DEFAULT_CONNECT_TIMEOUT_MS,
                request_timeout_ms: DEFAULT_REQUEST_TIMEOUT_MS,
            });
        }
        Ok(cfg)
    }
}

fn env_string(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn env_path(key: &str) -> Option<PathBuf> {
    env_string(key).map(PathBuf::from)
}

/// Request dispatched through [`FleetRouter::assist`].
#[derive(Debug, Clone)]
pub struct AssistRequest<'a> {
    /// Requested task kind (`Auto` classifies from `instruction` and `input`).
    pub task_kind: TaskKind,
    /// User/agent instruction guiding the response.
    pub instruction: &'a str,
    /// Input text (already loaded from `path` or inline `text`).
    pub input: &'a str,
    /// Optional host preference: `"auto"`, `"local"`, `"remote"`, or `"distributed"`.
    pub prefer_host: Option<&'a str>,
    /// Optional local model alias or filename stem override.
    pub model: Option<&'a str>,
    /// Optional thinking-mode override (`None` = profile preference, else `true` for `DeepReasoning`).
    pub enable_thinking: Option<bool>,
    /// Optional flag returning extracted reasoning blocks wrapped in `<thinking>...</thinking>`.
    pub include_thinking: Option<bool>,
    /// Optional deterministic repetition penalty override in milli-units (`1000` = disabled).
    pub repeat_penalty_millis: Option<u32>,
    /// Optional flag skipping family chat-template framing when `true`.
    pub raw_prompt: Option<bool>,
    /// Optional flag continuing past EOS/EOT stop tokens until `max_tokens`.
    pub ignore_eos: Option<bool>,
    /// Maximum tokens requested from the selected backend.
    pub max_tokens: usize,
}

impl<'a> AssistRequest<'a> {
    /// Convenience constructor with default generation overrides (`None`).
    #[must_use]
    pub const fn simple(
        task_kind: TaskKind,
        instruction: &'a str,
        input: &'a str,
        max_tokens: usize,
    ) -> Self {
        Self {
            task_kind,
            instruction,
            input,
            prefer_host: None,
            model: None,
            enable_thinking: None,
            include_thinking: None,
            repeat_penalty_millis: None,
            raw_prompt: None,
            ignore_eos: None,
            max_tokens,
        }
    }
}

/// Structured outcome from [`FleetRouter::assist`].
#[derive(Debug, Clone)]
pub struct AssistOutcome {
    /// Compact response text returned to the caller.
    pub text: String,
    /// Effective classified task kind.
    pub task_kind: TaskKind,
    /// Backend that produced the response (`local:<alias>`, `remote:<label>`, `distributed:<peer>`).
    pub backend: String,
    /// Whether `input` was deterministically log-compressed prior to inference.
    pub precompressed: bool,
    /// Number of map-reduce chunks evaluated (`1` when single-shot).
    pub chunks_processed: usize,
    /// Whether the request fell back from an unreachable remote peer to the local host.
    pub fell_back_to_local: bool,
    /// Elapsed wall-clock time in milliseconds.
    pub latency_ms: f64,
    /// Input/output byte and token-estimate savings relative to the raw input.
    pub stats: TokenStats,
}

/// Persistent counters exported by [`FleetRouter::fleet_status`].
#[derive(Debug, Clone, Default, Serialize)]
pub struct RouterCounters {
    /// Number of local model swaps performed.
    pub model_swaps: u64,
    /// Number of requested local swaps blocked by anti-thrashing policy.
    pub thrash_prevented: u64,
    /// Completed local inference calls.
    pub local_calls: u64,
    /// Completed remote inference calls.
    pub remote_calls: u64,
    /// Completed distributed layer-split pipeline calls.
    pub distributed_calls: u64,
    /// Count of remote failures that fell back cleanly to the resident local host.
    pub remote_fallbacks: u64,
    /// Cumulative local latency (ms).
    pub local_latency_ms_total: f64,
    /// Cumulative remote latency (ms).
    pub remote_latency_ms_total: f64,
}

struct ManagedLocalEngine {
    alias: String,
    model_path: PathBuf,
    base_url: String,
    model_id: String,
    child: Child,
    started_at: Instant,
    last_used: Instant,
}

impl ManagedLocalEngine {
    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn shutdown(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for ManagedLocalEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Stateful multi-host router supervising warm local `jero-engine` workers plus persistent remote
/// RPC and distributed pipeline `OpenAI` HTTP bridges.
pub struct FleetRouter {
    config: McpRouterConfig,
    active_locals: Vec<ManagedLocalEngine>,
    active_remote_bridge: Option<ManagedLocalEngine>,
    active_distributed_bridge: Option<ManagedLocalEngine>,
    factory: Option<crate::mcp::factory::FactoryDispatcher>,
    last_swap: Option<Instant>,
    ledger: TokenLedger,
    counters: RouterCounters,
}

impl std::fmt::Debug for FleetRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let aliases: Vec<&str> = self
            .active_locals
            .iter()
            .map(|e| e.alias.as_str())
            .collect();
        f.debug_struct("FleetRouter")
            .field("policy", &self.config.residency.policy)
            .field("active_locals", &aliases)
            .field("counters", &self.counters)
            .finish_non_exhaustive()
    }
}

impl FleetRouter {
    /// Constructs a new router without eagerly loading any model weights.
    #[must_use]
    pub fn new(config: McpRouterConfig) -> Self {
        Self {
            config,
            active_locals: Vec::new(),
            active_remote_bridge: None,
            active_distributed_bridge: None,
            factory: None,
            last_swap: None,
            ledger: TokenLedger::default(),
            counters: RouterCounters::default(),
        }
    }

    /// Returns a reference to the active router configuration.
    #[must_use]
    pub const fn config(&self) -> &McpRouterConfig {
        &self.config
    }

    /// Resolves a model alias, filename stem, or explicit path to a filesystem model path.
    ///
    /// # Errors
    /// Returns an error string when no matching local/remote model path is configured or found.
    pub fn resolve_model_path(&self, alias_or_path: Option<&str>) -> Result<PathBuf, String> {
        if let Some(raw) = alias_or_path.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(idx) = self.find_local_profile_index(raw) {
                return Ok(self.config.local_models[idx].model_path.clone());
            }
            let path = PathBuf::from(raw);
            if path.exists() {
                return Ok(path);
            }
            return Err(format!("unknown model alias or missing path `{raw}`"));
        }
        if let Some(idx) = self.default_local_profile_index() {
            return Ok(self.config.local_models[idx].model_path.clone());
        }
        if let Some(ref peer) = self.config.remote_peer
            && let RemoteTransport::JeroRpc {
                ref local_model_path,
                ..
            } = peer.transport
        {
            return Ok(local_model_path.clone());
        }
        if let Some(ref dist) = self.config.distributed_pipeline {
            return Ok(dist.model_path.clone());
        }
        Err("no default model path configured".to_owned())
    }

    /// Resolves the sibling `jero-diag` binary next to `engine_bin`, falling back to `PATH`.
    #[must_use]
    pub fn resolve_diag_bin(&self) -> PathBuf {
        if let Some(parent) = self.config.engine_bin.parent()
            && !parent.as_os_str().is_empty()
        {
            let sibling = parent.join("jero-diag");
            if sibling.exists() {
                return sibling;
            }
        }
        PathBuf::from("jero-diag")
    }

    /// Returns the default artifact output directory for a factory domain subdirectory.
    #[must_use]
    pub fn default_output_dir(&self, subdir: &str) -> PathBuf {
        let base = env_path("JERO_FACTORY_OUTPUT_DIR")
            .or_else(|| env_path("PLUGIN_DATA"))
            .unwrap_or_else(|| std::env::temp_dir().join("jero-factory"));
        base.join(subdir)
    }

    /// Lazily initializes and returns the in-process multimodal [`crate::mcp::factory::FactoryDispatcher`].
    ///
    /// # Errors
    /// Returns a descriptive error string if the local Tokio runtime or control-plane runtime fails.
    pub fn factory_mut(&mut self) -> Result<&mut crate::mcp::factory::FactoryDispatcher, String> {
        if self.factory.is_none() {
            self.factory = Some(crate::mcp::factory::FactoryDispatcher::new()?);
        }
        self.factory
            .as_mut()
            .ok_or_else(|| "factory dispatcher initialization failed".to_owned())
    }

    /// Returns a reference to the cumulative [`TokenLedger`].
    #[must_use]
    pub const fn ledger(&self) -> &TokenLedger {
        &self.ledger
    }

    /// Records a deterministic tool's accounting stats (`compress_log`, `grep_context`).
    pub fn record_tool_stats(&mut self, tool: &str, stats: TokenStats) {
        self.ledger.record(tool, stats);
    }

    /// Returns current anti-thrashing and routing counters.
    #[must_use]
    pub const fn counters(&self) -> &RouterCounters {
        &self.counters
    }

    /// Classifies `task_kind` when [`TaskKind::Auto`] is supplied.
    #[must_use]
    pub fn classify_task(task_kind: TaskKind, instruction: &str, input: &str) -> TaskKind {
        if task_kind != TaskKind::Auto {
            return task_kind;
        }
        let lower_inst = instruction.to_ascii_lowercase();
        if contains_any(
            &lower_inst,
            &["distributed", "layer-split", "layer split", "pipeline"],
        ) {
            return TaskKind::DistributedPipeline;
        }
        if contains_any(
            &lower_inst,
            &[
                "root cause",
                "architecture",
                "audit",
                "security",
                "tradeoff",
                "trade-off",
                "proof",
                "deep",
                "analyze why",
                "design",
            ],
        ) {
            return TaskKind::DeepReasoning;
        }
        if contains_any(
            &lower_inst,
            &["pull request", "pr description", "changelog", "commit msg"],
        ) {
            return TaskKind::PrDraft;
        }
        if contains_any(input, &["diff --git", "\n@@ ", "\n+++ ", "\n--- "])
            || contains_any(
                &lower_inst,
                &["code review", "review diff", "review patch", "review this"],
            )
        {
            return TaskKind::CodeReview;
        }
        if contains_any(
            &lower_inst,
            &["explain", "diff", "function", "rust", "refactor", "code"],
        ) {
            return TaskKind::CodeExplain;
        }
        if looks_like_log(input)
            || contains_any(
                &lower_inst,
                &["log", "error", "warning", "clippy", "test", "failure"],
            )
        {
            return TaskKind::LogTriage;
        }
        TaskKind::FastSummary
    }

    /// Routes an assistance or summarization request across local and remote hosts.
    ///
    /// # Errors
    /// Returns a descriptive error string when no configured host can fulfill the request.
    pub fn assist(
        &mut self,
        tool_name: &str,
        req: &AssistRequest<'_>,
    ) -> Result<AssistOutcome, String> {
        let start = Instant::now();
        self.reap_idle_local();

        let effective_kind = Self::classify_task(req.task_kind, req.instruction, req.input);
        let precompressed = looks_like_log(req.input);
        let digested_input = if precompressed {
            compress_log(req.input, CompressOptions::default()).text
        } else {
            req.input.to_owned()
        };
        let default_tokens = match effective_kind {
            TaskKind::Planning
            | TaskKind::DeepReasoning
            | TaskKind::CodeReview
            | TaskKind::CodeExplain
            | TaskKind::PrDraft => self.config.default_max_tokens.max(768),
            TaskKind::Chat | TaskKind::LogTriage => self.config.default_max_tokens.max(512),
            TaskKind::Auto | TaskKind::FastSummary | TaskKind::DistributedPipeline => {
                self.config.default_max_tokens
            }
        };
        let max_tokens = if req.max_tokens == 0 {
            default_tokens
        } else {
            req.max_tokens.min(2048)
        };
        let profile_thinking = req
            .model
            .and_then(|m| self.find_local_profile_index(m))
            .or_else(|| self.desired_local_profile_index(effective_kind))
            .and_then(|i| self.config.local_models[i].enable_thinking);
        let effective_thinking =
            resolve_effective_thinking(req.enable_thinking, profile_thinking, effective_kind);
        let gen_max_tokens = effective_generation_max_tokens(max_tokens, effective_thinking);
        let prefer = req
            .prefer_host
            .map(str::trim)
            .map_or_else(|| "auto".to_owned(), str::to_ascii_lowercase);

        let (raw_text, backend, chunks_processed, fell_back_to_local) = self.dispatch_with_policy(
            effective_kind,
            &prefer,
            req.model,
            effective_thinking,
            GenOverrides {
                repeat_penalty_millis: req.repeat_penalty_millis,
                raw_prompt: req.raw_prompt,
                ignore_eos: req.ignore_eos,
            },
            req.instruction,
            &digested_input,
            gen_max_tokens,
        )?;

        let latency_ms = start.elapsed().as_secs_f64() * 1000.0;
        let cleaned = format_model_response_for_task(
            &raw_text,
            effective_kind,
            req.include_thinking.unwrap_or(false),
        );
        let stats_source = if req.input.is_empty() {
            req.instruction
        } else {
            req.input
        };
        let stats = TokenStats::from_texts(stats_source, &cleaned);
        self.ledger.record(tool_name, stats);

        Ok(AssistOutcome {
            text: cleaned,
            task_kind: effective_kind,
            backend,
            precompressed,
            chunks_processed,
            fell_back_to_local,
            latency_ms,
            stats,
        })
    }

    /// Builds a JSON status snapshot including residency state, remote reachability, and token ledger.
    pub fn fleet_status(&mut self, probe_remote: bool) -> Value {
        self.fleet_status_with_warmup(probe_remote, false)
    }

    /// Builds a JSON status snapshot, optionally pre-warming the pinned default local model worker.
    pub fn fleet_status_with_warmup(&mut self, probe_remote: bool, warmup: bool) -> Value {
        self.reap_idle_local();
        let warmup_error = if warmup
            && self.config.local_openai_url.is_none()
            && !self.config.local_models.is_empty()
        {
            self.ensure_local_endpoint(TaskKind::FastSummary).err()
        } else {
            None
        };

        let active_locals_json: Vec<Value> = self
            .active_locals
            .iter_mut()
            .map(bridge_status_json)
            .collect();
        let active_local = active_locals_json.last().cloned();
        let active_remote_bridge = self.active_remote_bridge.as_mut().map(bridge_status_json);
        let active_distributed_bridge = self
            .active_distributed_bridge
            .as_mut()
            .map(bridge_status_json);

        let remote_status = self.config.remote_peer.as_ref().map(|peer| {
            let (reachable, probe_latency_ms, probe_error) = if probe_remote {
                match probe_remote_peer(peer) {
                    Ok(ms) => (Some(true), Some(ms), None),
                    Err(e) => (Some(false), None, Some(e)),
                }
            } else {
                (None, None, None)
            };
            let endpoint = match &peer.transport {
                RemoteTransport::OpenAiHttp { url, .. } => url.clone(),
                RemoteTransport::JeroRpc { peer_addr, .. } => format!("rpc://{peer_addr}"),
            };
            json!({
                "hardware_label": peer.hardware_label,
                "endpoint": endpoint,
                "roles": peer.roles.iter().map(|r| r.as_str()).collect::<Vec<_>>(),
                "reachable": reachable,
                "probe_latency_ms": probe_latency_ms,
                "probe_error": probe_error,
            })
        });

        #[expect(clippy::cast_precision_loss, reason = "call counts fit in f64")]
        let local_avg_latency_ms = if self.counters.local_calls > 0 {
            self.counters.local_latency_ms_total / (self.counters.local_calls as f64)
        } else {
            0.0
        };
        let remote_total_calls = self
            .counters
            .remote_calls
            .saturating_add(self.counters.distributed_calls);
        #[expect(clippy::cast_precision_loss, reason = "call counts fit in f64")]
        let remote_avg_latency_ms = if remote_total_calls > 0 {
            self.counters.remote_latency_ms_total / (remote_total_calls as f64)
        } else {
            0.0
        };

        let total = self.ledger.total();
        json!({
            "residency_policy": self.config.residency.policy.as_str(),
            "factory_tools_count": crate::mcp::server::TOOL_COUNT,
            "engine_bin_exists": self.config.engine_bin.exists(),
            "diag_bin_exists": self.resolve_diag_bin().exists(),
            "openscad_available": find_openscad_binary_exists(),
            "max_local_resident_models": self.config.residency.max_local_resident_models,
            "min_swap_interval_secs": self.config.residency.min_swap_interval_secs,
            "min_free_ram_mib": self.config.residency.min_free_ram_mib,
            "available_ram_mib": available_ram_mib(),
            "local_openai_url": self.config.local_openai_url,
            "local_models_configured": self.config.local_models.iter().map(|m| json!({
                "alias": m.alias,
                "cluster": m.cluster,
                "n_ctx": m.n_ctx,
                "pinned_default": m.pinned_default,
                "roles": m.roles.iter().map(|r| r.as_str()).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
            "active_local": active_local,
            "active_locals": active_locals_json,
            "active_remote_bridge": active_remote_bridge,
            "active_distributed_bridge": active_distributed_bridge,
            "warmup_error": warmup_error,
            "remote_peer": remote_status,
            "distributed_pipeline_configured": self.config.distributed_pipeline.is_some(),
            "local_avg_latency_ms": local_avg_latency_ms,
            "remote_avg_latency_ms": remote_avg_latency_ms,
            "counters": self.counters,
            "token_ledger": {
                "calls": total.calls,
                "input_bytes": total.input_bytes,
                "output_bytes": total.output_bytes,
                "est_input_tokens": total.est_input_tokens,
                "est_output_tokens": total.est_output_tokens,
                "est_saved_tokens": total.est_input_tokens.saturating_sub(total.est_output_tokens),
                "report": self.ledger.render(),
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_with_policy(
        &mut self,
        task_kind: TaskKind,
        prefer_host: &str,
        model_override: Option<&str>,
        enable_thinking: bool,
        overrides: GenOverrides,
        instruction: &str,
        input: &str,
        max_tokens: usize,
    ) -> Result<(String, String, usize, bool), String> {
        let local_ctx = self.target_local_n_ctx(task_kind, model_override);
        let local_chunks =
            adaptive_chunks(input, local_ctx, max_tokens, self.config.max_chunk_chars);

        // Explicit distributed pipeline route (warm persistent HTTP bridge).
        if model_override.is_none()
            && (prefer_host == "distributed" || task_kind == TaskKind::DistributedPipeline)
            && let Some(dist) = self.config.distributed_pipeline.clone()
        {
            let t0 = Instant::now();
            let dist_chunks =
                adaptive_chunks(input, dist.n_ctx, max_tokens, self.config.max_chunk_chars);
            match self.invoke_distributed_bridge(
                &dist,
                task_kind,
                enable_thinking,
                overrides,
                instruction,
                &dist_chunks,
                max_tokens,
            ) {
                Ok((text, n_chunks)) => {
                    self.counters.distributed_calls =
                        self.counters.distributed_calls.saturating_add(1);
                    self.counters.remote_latency_ms_total += t0.elapsed().as_secs_f64() * 1000.0;
                    return Ok((
                        text,
                        format!("distributed:{}", dist.peer_addr),
                        n_chunks,
                        false,
                    ));
                }
                Err(e) => {
                    self.counters.remote_fallbacks =
                        self.counters.remote_fallbacks.saturating_add(1);
                    eprintln!(
                        "[jero-mcp] distributed pipeline unavailable, falling back locally: {e}"
                    );
                }
            }
        }

        let want_remote = (model_override.is_none() || prefer_host == "remote")
            && self.should_try_remote(task_kind, prefer_host);
        if want_remote && let Some(peer) = self.config.remote_peer.clone() {
            let t0 = Instant::now();
            let remote_ctx = match &peer.transport {
                RemoteTransport::JeroRpc { n_ctx, .. } => *n_ctx,
                RemoteTransport::OpenAiHttp { .. } => 4096,
            };
            let remote_chunks =
                adaptive_chunks(input, remote_ctx, max_tokens, self.config.max_chunk_chars);
            match self.invoke_remote_map_reduce(
                &peer,
                task_kind,
                enable_thinking,
                overrides,
                instruction,
                &remote_chunks,
                max_tokens,
            ) {
                Ok((text, n_chunks)) => {
                    self.counters.remote_calls = self.counters.remote_calls.saturating_add(1);
                    self.counters.remote_latency_ms_total += t0.elapsed().as_secs_f64() * 1000.0;
                    return Ok((
                        text,
                        format!("remote:{}", peer.hardware_label),
                        n_chunks,
                        false,
                    ));
                }
                Err(e) => {
                    self.counters.remote_fallbacks =
                        self.counters.remote_fallbacks.saturating_add(1);
                    eprintln!(
                        "[jero-mcp] remote peer `{}` unavailable, falling back to local: {e}",
                        peer.hardware_label
                    );
                    let (text, backend, n_chunks) = self.invoke_local_map_reduce(
                        task_kind,
                        model_override,
                        enable_thinking,
                        overrides,
                        instruction,
                        &local_chunks,
                        max_tokens,
                    )?;
                    return Ok((text, backend, n_chunks, true));
                }
            }
        }

        let (text, backend, n_chunks) = self.invoke_local_map_reduce(
            task_kind,
            model_override,
            enable_thinking,
            overrides,
            instruction,
            &local_chunks,
            max_tokens,
        )?;
        Ok((text, backend, n_chunks, false))
    }

    fn find_local_profile_index(&self, selector: &str) -> Option<usize> {
        let sel = selector.trim().to_ascii_lowercase();
        if sel.is_empty() {
            return None;
        }
        self.config
            .local_models
            .iter()
            .position(|m| m.alias.to_ascii_lowercase() == sel)
            .or_else(|| {
                self.config.local_models.iter().position(|m| {
                    m.model_path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .is_some_and(|stem| stem.to_ascii_lowercase().contains(&sel))
                })
            })
    }

    fn target_local_n_ctx(&self, task_kind: TaskKind, model_override: Option<&str>) -> usize {
        if let Some(m) = model_override
            && let Some(idx) = self.find_local_profile_index(m)
        {
            return self.config.local_models[idx].n_ctx;
        }
        if self.config.local_openai_url.is_some() {
            return self
                .desired_local_profile_index(task_kind)
                .map_or(4096, |idx| self.config.local_models[idx].n_ctx);
        }
        let idx = match self.config.residency.policy {
            ResidencyPolicy::DualHostSplit | ResidencyPolicy::SinglePinned => {
                self.default_local_profile_index()
            }
            ResidencyPolicy::BoundedLru => self.desired_local_profile_index(task_kind),
        };
        idx.map_or(2048, |i| self.config.local_models[i].n_ctx)
    }

    fn should_try_remote(&self, task_kind: TaskKind, prefer_host: &str) -> bool {
        if self.config.remote_peer.is_none() || prefer_host == "local" {
            return false;
        }
        if prefer_host == "remote" {
            return true;
        }
        let Some(peer) = &self.config.remote_peer else {
            return false;
        };
        if peer.roles.is_empty() {
            matches!(task_kind, TaskKind::DeepReasoning | TaskKind::PrDraft)
        } else {
            peer.roles.contains(&task_kind)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_distributed_bridge(
        &mut self,
        dist: &DistributedPipelineProfile,
        task_kind: TaskKind,
        enable_thinking: bool,
        overrides: GenOverrides,
        instruction: &str,
        chunks: &[String],
        max_tokens: usize,
    ) -> Result<(String, usize), String> {
        let timeout = Duration::from_millis(DEFAULT_REQUEST_TIMEOUT_MS);
        let connect_timeout = Duration::from_millis(DEFAULT_CONNECT_TIMEOUT_MS);
        let startup_timeout = Duration::from_millis(self.config.warm_startup_timeout_ms);
        let engine_bin = self.config.engine_bin.clone();

        for attempt in 0..2 {
            let needs_spawn = self
                .active_distributed_bridge
                .as_mut()
                .is_none_or(|b| !b.is_alive());
            if needs_spawn {
                let bridge = spawn_warm_distributed_bridge(
                    &engine_bin,
                    &dist.peer_addr,
                    &dist.model_path,
                    &dist.cluster,
                    dist.n_ctx,
                    Some(dist.layer_split),
                    &dist.tls,
                    dist.insecure_loopback,
                    startup_timeout,
                    "distributed-bridge",
                )?;
                self.active_distributed_bridge = Some(bridge);
            }
            let (base_url, model_id) = match self.active_distributed_bridge.as_ref() {
                Some(b) => (b.base_url.clone(), b.model_id.clone()),
                None => return Err("distributed bridge unavailable".to_owned()),
            };
            match invoke_openai_map_reduce(
                &base_url,
                &model_id,
                task_kind,
                enable_thinking,
                overrides,
                instruction,
                chunks,
                max_tokens,
                None,
                connect_timeout,
                timeout,
            ) {
                Ok(res) => {
                    if let Some(b) = self.active_distributed_bridge.as_mut() {
                        b.last_used = Instant::now();
                    }
                    return Ok(res);
                }
                Err(e) => {
                    let _ = self.active_distributed_bridge.take();
                    if attempt == 1 {
                        return Err(e);
                    }
                }
            }
        }
        Err("distributed bridge retry exhausted".to_owned())
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_remote_map_reduce(
        &mut self,
        peer: &RemotePeerConfig,
        task_kind: TaskKind,
        enable_thinking: bool,
        overrides: GenOverrides,
        instruction: &str,
        chunks: &[String],
        max_tokens: usize,
    ) -> Result<(String, usize), String> {
        let connect_timeout = Duration::from_millis(peer.connect_timeout_ms.max(100));
        let request_timeout = Duration::from_millis(peer.request_timeout_ms.max(500));
        match &peer.transport {
            RemoteTransport::OpenAiHttp { url, model_id, tls } => {
                let tls_opt = if url.starts_with("https://") {
                    Some(tls)
                } else {
                    None
                };
                invoke_openai_map_reduce(
                    url,
                    model_id,
                    task_kind,
                    enable_thinking,
                    overrides,
                    instruction,
                    chunks,
                    max_tokens,
                    tls_opt,
                    connect_timeout,
                    request_timeout,
                )
            }
            RemoteTransport::JeroRpc {
                peer_addr,
                local_model_path,
                cluster,
                n_ctx,
                tls,
                insecure_loopback,
            } => {
                let startup_timeout = Duration::from_millis(self.config.warm_startup_timeout_ms);
                let engine_bin = self.config.engine_bin.clone();
                for attempt in 0..2 {
                    let needs_spawn = self
                        .active_remote_bridge
                        .as_mut()
                        .is_none_or(|b| !b.is_alive());
                    if needs_spawn {
                        let bridge = spawn_warm_distributed_bridge(
                            &engine_bin,
                            peer_addr,
                            local_model_path,
                            cluster,
                            *n_ctx,
                            None,
                            tls,
                            *insecure_loopback,
                            startup_timeout,
                            "remote-rpc-bridge",
                        )?;
                        self.active_remote_bridge = Some(bridge);
                    }
                    let (base_url, model_id) = match self.active_remote_bridge.as_ref() {
                        Some(b) => (b.base_url.clone(), b.model_id.clone()),
                        None => return Err("remote RPC bridge unavailable".to_owned()),
                    };
                    match invoke_openai_map_reduce(
                        &base_url,
                        &model_id,
                        task_kind,
                        enable_thinking,
                        overrides,
                        instruction,
                        chunks,
                        max_tokens,
                        None,
                        connect_timeout,
                        request_timeout,
                    ) {
                        Ok(res) => {
                            if let Some(b) = self.active_remote_bridge.as_mut() {
                                b.last_used = Instant::now();
                            }
                            return Ok(res);
                        }
                        Err(e) => {
                            let _ = self.active_remote_bridge.take();
                            if attempt == 1 {
                                return Err(e);
                            }
                        }
                    }
                }
                Err("remote RPC bridge retry exhausted".to_owned())
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_local_map_reduce(
        &mut self,
        task_kind: TaskKind,
        model_override: Option<&str>,
        enable_thinking: bool,
        overrides: GenOverrides,
        instruction: &str,
        chunks: &[String],
        max_tokens: usize,
    ) -> Result<(String, String, usize), String> {
        let t0 = Instant::now();
        let (base_url, model_id, backend_label) =
            self.ensure_local_endpoint_for(task_kind, model_override)?;
        let timeout = Duration::from_millis(DEFAULT_REQUEST_TIMEOUT_MS);
        let connect_timeout = Duration::from_millis(DEFAULT_CONNECT_TIMEOUT_MS);

        let (reply, n_chunks) = invoke_openai_map_reduce(
            &base_url,
            &model_id,
            task_kind,
            enable_thinking,
            overrides,
            instruction,
            chunks,
            max_tokens,
            None,
            connect_timeout,
            timeout,
        )?;
        self.counters.local_calls = self.counters.local_calls.saturating_add(1);
        self.counters.local_latency_ms_total += t0.elapsed().as_secs_f64() * 1000.0;
        Ok((reply, backend_label, n_chunks))
    }

    fn ensure_local_endpoint(
        &mut self,
        task_kind: TaskKind,
    ) -> Result<(String, String, String), String> {
        self.ensure_local_endpoint_for(task_kind, None)
    }

    #[allow(clippy::too_many_lines)]
    fn ensure_local_endpoint_for(
        &mut self,
        task_kind: TaskKind,
        model_override: Option<&str>,
    ) -> Result<(String, String, String), String> {
        if let Some(url) = self.config.local_openai_url.clone() {
            let model_id = self
                .config
                .local_openai_model
                .clone()
                .unwrap_or_else(default_openai_model);
            let desired = self.desired_local_profile_index(task_kind);
            if let Some(idx) = desired {
                let alias = &self.config.local_models[idx].alias;
                let default_idx = self.default_local_profile_index().unwrap_or(0);
                if idx != default_idx {
                    self.counters.thrash_prevented =
                        self.counters.thrash_prevented.saturating_add(1);
                }
                return Ok((url, model_id, format!("local:{alias}")));
            }
            return Ok((url, model_id, "local:external".to_owned()));
        }

        if self.config.local_models.is_empty() {
            return Err("no local model or local_openai_url configured".to_owned());
        }

        self.active_locals.retain_mut(ManagedLocalEngine::is_alive);

        let explicit_idx = model_override.and_then(|m| self.find_local_profile_index(m));
        if let Some(sel) = model_override
            && explicit_idx.is_none()
        {
            return Err(format!("unknown local model alias or stem `{sel}`"));
        }
        let desired_idx = explicit_idx
            .or_else(|| self.desired_local_profile_index(task_kind))
            .unwrap_or(0);
        let default_idx = self.default_local_profile_index().unwrap_or(0);
        let max_slots = self.config.residency.max_local_resident_models.max(1);
        let desired_alias = self.config.local_models[desired_idx].alias.clone();

        if let Some(pos) = self
            .active_locals
            .iter()
            .position(|e| e.alias == desired_alias)
        {
            let mut eng = self.active_locals.remove(pos);
            eng.last_used = Instant::now();
            let out = (
                eng.base_url.clone(),
                eng.model_id.clone(),
                format!("local:{}", eng.alias),
            );
            self.active_locals.push(eng);
            return Ok(out);
        }

        if !self.active_locals.is_empty() {
            let can_add_slot = self.active_locals.len() < max_slots
                && available_ram_mib()
                    .is_none_or(|mib| mib >= self.config.residency.min_free_ram_mib);
            if can_add_slot && self.config.residency.policy != ResidencyPolicy::SinglePinned {
                let profile = self.config.local_models[desired_idx].clone();
                let engine = spawn_warm_local_engine(
                    &self.config.engine_bin,
                    &profile,
                    Duration::from_millis(self.config.warm_startup_timeout_ms),
                )?;
                let out = (
                    engine.base_url.clone(),
                    engine.model_id.clone(),
                    format!("local:{}", engine.alias),
                );
                self.active_locals.push(engine);
                return Ok(out);
            }

            match self.config.residency.policy {
                ResidencyPolicy::DualHostSplit | ResidencyPolicy::SinglePinned => {
                    self.counters.thrash_prevented =
                        self.counters.thrash_prevented.saturating_add(1);
                    let mru = self
                        .active_locals
                        .last_mut()
                        .ok_or_else(|| "resident pool unexpectedly empty".to_owned())?;
                    mru.last_used = Instant::now();
                    return Ok((
                        mru.base_url.clone(),
                        mru.model_id.clone(),
                        format!("local:{}", mru.alias),
                    ));
                }
                ResidencyPolicy::BoundedLru => {
                    let cooldown_ok = self.last_swap.is_none_or(|t| {
                        t.elapsed().as_secs() >= self.config.residency.min_swap_interval_secs
                    });
                    let ram_ok = available_ram_mib()
                        .is_none_or(|mib| mib >= self.config.residency.min_free_ram_mib);
                    if !cooldown_ok || !ram_ok {
                        self.counters.thrash_prevented =
                            self.counters.thrash_prevented.saturating_add(1);
                        let mru = self
                            .active_locals
                            .last_mut()
                            .ok_or_else(|| "resident pool unexpectedly empty".to_owned())?;
                        mru.last_used = Instant::now();
                        return Ok((
                            mru.base_url.clone(),
                            mru.model_id.clone(),
                            format!("local:{}", mru.alias),
                        ));
                    }
                    if !self.active_locals.is_empty() {
                        let old = self.active_locals.remove(0);
                        drop(old);
                        self.counters.model_swaps = self.counters.model_swaps.saturating_add(1);
                    }
                }
            }
        }

        let spawn_idx = select_cold_start_spawn_idx(
            self.config.residency.policy,
            default_idx,
            desired_idx,
            explicit_idx.is_some(),
        );
        let profile = self.config.local_models[spawn_idx].clone();
        let engine = spawn_warm_local_engine(
            &self.config.engine_bin,
            &profile,
            Duration::from_millis(self.config.warm_startup_timeout_ms),
        )?;
        self.last_swap = Some(Instant::now());
        let out = (
            engine.base_url.clone(),
            engine.model_id.clone(),
            format!("local:{}", engine.alias),
        );
        self.active_locals.push(engine);
        Ok(out)
    }

    fn default_local_profile_index(&self) -> Option<usize> {
        if self.config.local_models.is_empty() {
            return None;
        }
        self.config
            .local_models
            .iter()
            .position(|m| m.pinned_default)
            .or(Some(0))
    }

    fn desired_local_profile_index(&self, task_kind: TaskKind) -> Option<usize> {
        if self.config.local_models.is_empty() {
            return None;
        }
        self.config
            .local_models
            .iter()
            .position(|m| m.roles.contains(&task_kind))
            .or_else(|| self.default_local_profile_index())
    }

    fn reap_idle_local(&mut self) {
        let idle_limit = self.config.residency.idle_unload_secs;
        if idle_limit == 0 {
            return;
        }
        self.active_locals
            .retain(|eng| eng.last_used.elapsed().as_secs() < idle_limit);
        if let Some(b) = self.active_remote_bridge.as_ref()
            && b.last_used.elapsed().as_secs() >= idle_limit
        {
            let _ = self.active_remote_bridge.take();
        }
        if let Some(b) = self.active_distributed_bridge.as_ref()
            && b.last_used.elapsed().as_secs() >= idle_limit
        {
            let _ = self.active_distributed_bridge.take();
        }
    }
}

fn bridge_status_json(eng: &mut ManagedLocalEngine) -> Value {
    json!({
        "alias": eng.alias,
        "model_path": eng.model_path,
        "pid": eng.child.id(),
        "alive": eng.is_alive(),
        "uptime_secs": eng.started_at.elapsed().as_secs(),
        "idle_secs": eng.last_used.elapsed().as_secs(),
        "base_url": eng.base_url,
    })
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

fn role_system_prompt(task_kind: TaskKind) -> &'static str {
    match task_kind {
        TaskKind::LogTriage => {
            "Identify root causes, exact file:line spans, and minimal fixes concisely. Do not repeat yourself."
        }
        TaskKind::FastSummary => {
            "Provide a concise, factual summary preserving key identifiers and numbers. Do not repeat headings or boilerplate."
        }
        TaskKind::CodeExplain => {
            "Explain the behavior and key invariants concisely in objective peer-engineering tone."
        }
        TaskKind::CodeReview => {
            "Review the diff hunk by hunk. Cite exact file:line or hunk locations, concrete bugs, edge cases, and minimal fixes in objective peer-engineering tone."
        }
        TaskKind::Chat => "Respond concisely, accurately, and directly.",
        TaskKind::Planning => {
            "Produce a structured execution plan with clear milestones, dependencies, verification gates, and risk tradeoffs."
        }
        TaskKind::PrDraft => {
            "Draft a concise, objective PR summary noting changes and verification."
        }
        TaskKind::DeepReasoning => {
            "Analyze carefully, state invariants and tradeoffs, and give a concise actionable conclusion."
        }
        TaskKind::DistributedPipeline => "Analyze and answer concisely.",
        TaskKind::Auto => "Answer concisely and accurately.",
    }
}

fn build_user_prompt(instruction: &str, input: &str) -> String {
    if input.trim().is_empty() {
        instruction.to_owned()
    } else {
        format!("{instruction}\n\nContext:\n{input}")
    }
}

/// Computes the backend completion cap, reserving extra reasoning token headroom when
/// chain-of-thought (`enable_thinking`) is active.
const fn effective_generation_max_tokens(max_tokens: usize, enable_thinking: bool) -> usize {
    let raw = if enable_thinking {
        max_tokens.saturating_add(768)
    } else {
        max_tokens
    };
    if raw > 2048 { 2048 } else { raw }
}

/// Computes single-shot vs map-reduce chunks calibrated to the target route's `n_ctx`.
#[must_use]
pub fn adaptive_chunks(
    input: &str,
    target_n_ctx: usize,
    max_tokens: usize,
    configured_max_chunk_chars: usize,
) -> Vec<String> {
    let overhead_tokens = max_tokens.saturating_add(192);
    let single_shot_char_budget = target_n_ctx
        .saturating_sub(overhead_tokens)
        .saturating_mul(3)
        .max(512);
    if input.chars().count() <= single_shot_char_budget {
        return vec![input.to_owned()];
    }
    let chunk_size = configured_max_chunk_chars
        .max(512)
        .min(single_shot_char_budget);
    split_chunks(input, chunk_size)
}

/// Strips `<think>...</think>`, Gemma 4 `<|think|>...<|/think|>` / `<|channel>thought...<channel|>`,
/// and trailing chat stop markers from model output.
#[must_use]
pub fn clean_model_response(raw: &str) -> String {
    clean_model_response_for_task(raw, TaskKind::Auto)
}

const fn resolve_effective_thinking(
    req_override: Option<bool>,
    profile_override: Option<bool>,
    effective_kind: TaskKind,
) -> bool {
    if let Some(v) = req_override {
        return v;
    }
    if let Some(v) = profile_override {
        return v;
    }
    matches!(effective_kind, TaskKind::DeepReasoning)
}

/// Extracts optional chain-of-thought reasoning blocks and the cleaned visible answer from raw
/// model output, handling unclosed thought tags safely when generation stops at `max_tokens`.
#[must_use]
pub fn extract_thinking_and_answer(raw: &str, task_kind: TaskKind) -> (Option<String>, String) {
    let mut text = raw.to_owned();
    let mut thoughts = Vec::new();
    for (open, close) in [
        ("<think>", "</think>"),
        ("<|think|>", "<|/think|>"),
        ("<|channel>thought", "<channel|>"),
    ] {
        while let Some(start) = text.find(open) {
            let inner_start = start + open.len();
            if let Some(end_rel) = text[inner_start..].find(close) {
                let inner = text[inner_start..inner_start + end_rel].trim();
                if !inner.is_empty() {
                    thoughts.push(inner.to_owned());
                }
                let end = inner_start + end_rel + close.len();
                text.replace_range(start..end, "");
            } else {
                let inner = text[inner_start..].trim();
                if !inner.is_empty() {
                    thoughts.push(inner.to_owned());
                }
                text.replace_range(start..text.len(), "");
            }
        }
        if let Some(pos) = text.find(close) {
            text = text[pos + close.len()..].to_owned();
        }
    }
    let markers: &[&str] = if task_kind.preserves_code_markers() {
        &[
            "<|im_end|>",
            "<|eot_id|>",
            "<|end|>",
            "<end_of_turn>",
            "<turn|>",
            "<|endoftext|>",
            "<|end_of_text|>",
            "</s>",
        ]
    } else {
        &[
            "<|im_end|>",
            "<|eot_id|>",
            "<|end|>",
            "<end_of_turn>",
            "<turn|>",
            "<|endoftext|>",
            "<|end_of_text|>",
            "</s>",
            "\nTask:",
            "\nUser:",
        ]
    };
    for marker in markers {
        if let Some(pos) = text.find(marker) {
            text.truncate(pos);
        }
    }
    let thought = if thoughts.is_empty() {
        None
    } else {
        Some(thoughts.join("\n\n"))
    };
    let mut answer = text.trim().to_owned();
    if answer.is_empty()
        && let Some(t) = thought.as_deref()
    {
        t.clone_into(&mut answer);
    }
    (thought, answer)
}

fn format_model_response_for_task(
    raw: &str,
    task_kind: TaskKind,
    include_thinking: bool,
) -> String {
    let (thought, answer) = extract_thinking_and_answer(raw, task_kind);
    if include_thinking
        && let Some(t) = thought.as_deref().filter(|s| !s.is_empty())
        && answer != t
    {
        return format!("<thinking>\n{t}\n</thinking>\n\n{answer}");
    }
    answer
}

/// Task-aware variant of [`clean_model_response`] that preserves `\nUser:` and `\nTask:` inside
/// coding, review, log-triage, PR-draft, and reasoning outputs.
#[must_use]
pub fn clean_model_response_for_task(raw: &str, task_kind: TaskKind) -> String {
    extract_thinking_and_answer(raw, task_kind).1
}

struct StderrTail(Arc<std::sync::Mutex<Vec<u8>>>);

impl StderrTail {
    fn spawn(stderr: Option<std::process::ChildStderr>) -> Self {
        let buf = Arc::new(std::sync::Mutex::new(Vec::new()));
        if let Some(mut se) = stderr {
            let shared = Arc::clone(&buf);
            std::thread::spawn(move || {
                let mut chunk = [0_u8; 1024];
                loop {
                    match se.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            if let Ok(mut guard) = shared.lock() {
                                guard.extend_from_slice(&chunk[..n]);
                                if guard.len() > 8192 {
                                    let drop_n = guard.len() - 8192;
                                    guard.drain(..drop_n);
                                }
                            }
                        }
                    }
                }
            });
        }
        Self(buf)
    }

    fn suffix(&self) -> String {
        let Ok(guard) = self.0.lock() else {
            return String::new();
        };
        let text = String::from_utf8_lossy(&guard);
        let trimmed = text.trim();
        if trimmed.is_empty() {
            String::new()
        } else {
            format!(" | stderr: {trimmed}")
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct GenOverrides {
    repeat_penalty_millis: Option<u32>,
    raw_prompt: Option<bool>,
    ignore_eos: Option<bool>,
}

const fn select_cold_start_spawn_idx(
    policy: ResidencyPolicy,
    default_idx: usize,
    desired_idx: usize,
    has_explicit_override: bool,
) -> usize {
    if has_explicit_override {
        return desired_idx;
    }
    match policy {
        ResidencyPolicy::DualHostSplit | ResidencyPolicy::SinglePinned => default_idx,
        ResidencyPolicy::BoundedLru => desired_idx,
    }
}

#[allow(clippy::too_many_arguments)]
fn invoke_openai_map_reduce(
    base_url: &str,
    model_id: &str,
    task_kind: TaskKind,
    enable_thinking: bool,
    overrides: GenOverrides,
    instruction: &str,
    chunks: &[String],
    max_tokens: usize,
    tls: Option<&TlsClientPaths>,
    connect_timeout: Duration,
    request_timeout: Duration,
) -> Result<(String, usize), String> {
    let sys_prompt = role_system_prompt(task_kind);
    if chunks.len() <= 1 {
        let user_prompt = build_user_prompt(instruction, chunks.first().map_or("", String::as_str));
        let reply = call_openai_http(
            base_url,
            model_id,
            task_kind,
            enable_thinking,
            overrides,
            sys_prompt,
            &user_prompt,
            max_tokens,
            tls,
            connect_timeout,
            request_timeout,
        )?;
        return Ok((reply, 1));
    }
    let mut partials = Vec::with_capacity(chunks.len());
    for (idx, chunk) in chunks.iter().enumerate() {
        let user_prompt = format!(
            "Part {}/{}. Extract only key facts relevant to: {instruction}\n\n{chunk}",
            idx + 1,
            chunks.len()
        );
        partials.push(call_openai_http(
            base_url,
            model_id,
            task_kind,
            false,
            overrides,
            sys_prompt,
            &user_prompt,
            max_tokens.min(192),
            tls,
            connect_timeout,
            request_timeout,
        )?);
    }
    let combined = partials.join("\n---\n");
    let final_user = build_user_prompt(instruction, &combined);
    let reply = call_openai_http(
        base_url,
        model_id,
        task_kind,
        enable_thinking,
        overrides,
        sys_prompt,
        &final_user,
        max_tokens,
        tls,
        connect_timeout,
        request_timeout,
    )?;
    Ok((reply, chunks.len()))
}

fn split_chunks(input: &str, max_chars: usize) -> Vec<String> {
    if input.chars().count() <= max_chars {
        return vec![input.to_owned()];
    }
    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut cur_len = 0_usize;
    for line in input.lines() {
        let line_len = line.chars().count() + 1;
        if !cur.is_empty() && cur_len + line_len > max_chars {
            chunks.push(std::mem::take(&mut cur));
            cur_len = 0;
        }
        if line_len > max_chars {
            let mut rem = line;
            while !rem.is_empty() {
                let mut split_at = rem.len();
                for (count, (byte_idx, _)) in rem.char_indices().enumerate() {
                    if count == max_chars {
                        split_at = byte_idx;
                        break;
                    }
                }
                chunks.push(rem[..split_at].to_owned());
                rem = &rem[split_at..];
            }
            continue;
        }
        cur.push_str(line);
        cur.push('\n');
        cur_len += line_len;
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

fn pick_free_loopback_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("failed to allocate loopback port: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("failed to query loopback port: {e}"))?
        .port();
    drop(listener);
    Ok(port)
}

fn spawn_warm_local_engine(
    engine_bin: &Path,
    profile: &LocalModelProfile,
    startup_timeout: Duration,
) -> Result<ManagedLocalEngine, String> {
    let port = pick_free_loopback_port()?;
    let bind_addr = format!("127.0.0.1:{port}");
    let mut cmd = Command::new(engine_bin);
    cmd.arg("--standalone")
        .arg("--serve-openai")
        .arg(&bind_addr)
        .arg("--model")
        .arg(&profile.model_path)
        .arg("--cluster")
        .arg(&profile.cluster)
        .arg("--n-ctx")
        .arg(profile.n_ctx.to_string())
        .arg("--no-mlock")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(threads) = profile.threads {
        cmd.arg("--threads").arg(threads.to_string());
    }
    if let Some(loops) = profile.recurrent_loops {
        cmd.arg("--recurrent-loops").arg(loops.to_string());
    }
    if let Some(ref mode) = profile.recurrent_kv_mode {
        cmd.arg("--recurrent-kv-mode").arg(mode);
    }
    let mut child = cmd.spawn().map_err(|e| {
        format!(
            "failed to spawn `{}` for model `{}`: {e}",
            engine_bin.display(),
            profile.alias
        )
    })?;
    let stderr_tail = StderrTail::spawn(child.stderr.take());
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "failed to capture jero-engine stdout".to_owned())?;
    let (tx, rx) = std::sync::mpsc::channel::<Result<String, String>>();
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(n) if n > 0 => {
                if let Some(url) = line.trim().strip_prefix("JERO_OPENAI_LISTEN_URL=") {
                    let _ = tx.send(Ok(url.to_owned()));
                } else {
                    let _ = tx.send(Err(format!(
                        "unexpected jero-engine startup line: {line:?}"
                    )));
                }
            }
            Ok(_) => {
                let _ = tx.send(Err(
                    "jero-engine exited before printing listen URL".to_owned()
                ));
            }
            Err(e) => {
                let _ = tx.send(Err(format!("failed reading jero-engine stdout: {e}")));
            }
        }
    });
    let base_url = match rx.recv_timeout(startup_timeout) {
        Ok(Ok(url)) => url,
        Ok(Err(e)) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("{e}{}", stderr_tail.suffix()));
        }
        Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "timed out waiting for jero-engine `{}` to listen on {bind_addr}{}",
                profile.alias,
                stderr_tail.suffix()
            ));
        }
    };
    let model_id = profile
        .model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("jero-local-model")
        .to_owned();
    let now = Instant::now();
    Ok(ManagedLocalEngine {
        alias: profile.alias.clone(),
        model_path: profile.model_path.clone(),
        base_url,
        model_id,
        child,
        started_at: now,
        last_used: now,
    })
}

#[allow(clippy::too_many_arguments)]
fn spawn_warm_distributed_bridge(
    engine_bin: &Path,
    peer_addr: &str,
    model_path: &Path,
    cluster: &str,
    n_ctx: usize,
    layer_split: Option<usize>,
    tls: &TlsClientPaths,
    insecure_loopback: bool,
    startup_timeout: Duration,
    alias: &str,
) -> Result<ManagedLocalEngine, String> {
    let port = pick_free_loopback_port()?;
    let bind_addr = format!("127.0.0.1:{port}");
    let mut cmd = Command::new(engine_bin);
    cmd.arg("--distributed")
        .arg("--serve-openai")
        .arg(&bind_addr)
        .arg("--peer")
        .arg(peer_addr)
        .arg("--model")
        .arg(model_path)
        .arg("--cluster")
        .arg(cluster)
        .arg("--n-ctx")
        .arg(n_ctx.to_string())
        .arg("--no-mlock")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(k) = layer_split {
        cmd.arg("--layer-split").arg(k.to_string());
    } else {
        cmd.arg("--remote-full").arg("--threads").arg("1");
    }
    append_tls_cli_args(&mut cmd, tls, insecure_loopback);
    let mut child = cmd.spawn().map_err(|e| {
        format!(
            "failed to spawn `{}` for {alias} (`{peer_addr}`): {e}",
            engine_bin.display()
        )
    })?;
    let stderr_tail = StderrTail::spawn(child.stderr.take());
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "failed to capture jero-engine bridge stdout".to_owned())?;
    let (tx, rx) = std::sync::mpsc::channel::<Result<String, String>>();
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(n) if n > 0 => {
                if let Some(url) = line.trim().strip_prefix("JERO_OPENAI_LISTEN_URL=") {
                    let _ = tx.send(Ok(url.to_owned()));
                } else {
                    let _ = tx.send(Err(format!(
                        "unexpected jero-engine bridge startup line: {line:?}"
                    )));
                }
            }
            Ok(_) => {
                let _ = tx.send(Err(
                    "jero-engine bridge exited before printing listen URL".to_owned()
                ));
            }
            Err(e) => {
                let _ = tx.send(Err(format!(
                    "failed reading jero-engine bridge stdout: {e}"
                )));
            }
        }
    });
    let base_url = match rx.recv_timeout(startup_timeout) {
        Ok(Ok(url)) => url,
        Ok(Err(e)) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("{e}{}", stderr_tail.suffix()));
        }
        Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!(
                "timed out waiting for {alias} (`{peer_addr}`) to listen on {bind_addr}{}",
                stderr_tail.suffix()
            ));
        }
    };
    let model_id = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("jero-distributed-model")
        .to_owned();
    let now = Instant::now();
    Ok(ManagedLocalEngine {
        alias: alias.to_owned(),
        model_path: model_path.to_path_buf(),
        base_url,
        model_id,
        child,
        started_at: now,
        last_used: now,
    })
}

fn append_tls_cli_args(cmd: &mut Command, tls: &TlsClientPaths, insecure_loopback: bool) {
    if insecure_loopback {
        cmd.arg("--insecure-loopback");
        return;
    }
    if let Some(ca) = &tls.ca_path {
        cmd.arg("--tls-ca").arg(ca);
    }
    if let Some(cert) = &tls.cert_path {
        cmd.arg("--tls-cert").arg(cert);
    }
    if let Some(key) = &tls.key_path {
        cmd.arg("--tls-key").arg(key);
    }
    if let Some(sni) = &tls.server_name {
        cmd.arg("--tls-server-name").arg(sni);
    }
}

fn probe_remote_peer(peer: &RemotePeerConfig) -> Result<f64, String> {
    let connect_timeout = Duration::from_millis(peer.connect_timeout_ms.max(100));
    let t0 = Instant::now();
    let (host, port) = match &peer.transport {
        RemoteTransport::OpenAiHttp { url, .. } => {
            let parsed = parse_http_url(url)?;
            (parsed.host, parsed.port)
        }
        RemoteTransport::JeroRpc { peer_addr, .. } => split_host_port(peer_addr)?,
    };
    let addr = resolve_first_addr(&host, port)?;
    let _stream = TcpStream::connect_timeout(&addr, connect_timeout)
        .map_err(|e| format!("connect {host}:{port} failed: {e}"))?;
    Ok(t0.elapsed().as_secs_f64() * 1000.0)
}

#[derive(Debug)]
struct ParsedUrl {
    https: bool,
    host: String,
    port: u16,
    base_path: String,
}

fn parse_http_url(raw: &str) -> Result<ParsedUrl, String> {
    let (https, rest) = if let Some(s) = raw.strip_prefix("https://") {
        (true, s)
    } else if let Some(s) = raw.strip_prefix("http://") {
        (false, s)
    } else {
        return Err(format!(
            "unsupported URL scheme in `{raw}` (expected http:// or https://)"
        ));
    };
    let (authority, path_part) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    let (host, port) = if authority.contains(':') {
        split_host_port(authority)?
    } else {
        (authority.to_owned(), if https { 443 } else { 80 })
    };
    Ok(ParsedUrl {
        https,
        host,
        port,
        base_path: path_part.trim_end_matches('/').to_owned(),
    })
}

fn split_host_port(raw: &str) -> Result<(String, u16), String> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix('[') {
        let (ip, after) = rest
            .split_once("]:")
            .ok_or_else(|| format!("invalid IPv6 host:port `{raw}`"))?;
        let port = after
            .parse::<u16>()
            .map_err(|e| format!("invalid port in `{raw}`: {e}"))?;
        return Ok((ip.to_owned(), port));
    }
    let (host, port_s) = trimmed
        .rsplit_once(':')
        .ok_or_else(|| format!("expected host:port, got `{raw}`"))?;
    let port = port_s
        .parse::<u16>()
        .map_err(|e| format!("invalid port in `{raw}`: {e}"))?;
    Ok((host.to_owned(), port))
}

fn resolve_first_addr(host: &str, port: u16) -> Result<SocketAddr, String> {
    (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("failed to resolve `{host}:{port}`: {e}"))?
        .next()
        .ok_or_else(|| format!("no socket address found for `{host}:{port}`"))
}

fn load_certs(path: &Path) -> Result<Vec<CertificateDer<'static>>, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open TLS cert `{}`: {e}", path.display()))?;
    let mut reader = BufReader::new(file);
    let certs: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut reader)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("failed to parse TLS cert `{}`: {e}", path.display()))?;
    if certs.is_empty() {
        return Err(format!("no PEM certificates found in `{}`", path.display()));
    }
    Ok(certs)
}

fn load_private_key(path: &Path) -> Result<PrivateKeyDer<'static>, String> {
    let file = File::open(path)
        .map_err(|e| format!("failed to open TLS key `{}`: {e}", path.display()))?;
    let mut reader = BufReader::new(file);
    rustls_pemfile::private_key(&mut reader)
        .map_err(|e| format!("failed to parse TLS key `{}`: {e}", path.display()))?
        .ok_or_else(|| format!("no PEM private key found in `{}`", path.display()))
}

fn build_tls_client_config(tls: &TlsClientPaths) -> Result<Arc<ClientConfig>, String> {
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut roots = RootCertStore::empty();
    let ca_path = tls
        .ca_path
        .as_deref()
        .ok_or_else(|| "HTTPS remote peer requires tls.ca_path".to_owned())?;
    for cert in load_certs(ca_path)? {
        roots
            .add(cert)
            .map_err(|e| format!("invalid CA cert `{}`: {e}", ca_path.display()))?;
    }
    let builder = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("failed to set TLS protocol versions: {e}"))?
        .with_root_certificates(roots);
    let config =
        if let (Some(cert_p), Some(key_p)) = (tls.cert_path.as_deref(), tls.key_path.as_deref()) {
            let certs = load_certs(cert_p)?;
            let key = load_private_key(key_p)?;
            builder
                .with_client_auth_cert(certs, key)
                .map_err(|e| format!("invalid client cert/key pair: {e}"))?
        } else {
            builder.with_no_client_auth()
        };
    Ok(Arc::new(config))
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn call_openai_http(
    base_url: &str,
    model_id: &str,
    task_kind: TaskKind,
    enable_thinking: bool,
    overrides: GenOverrides,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: usize,
    tls: Option<&TlsClientPaths>,
    connect_timeout: Duration,
    request_timeout: Duration,
) -> Result<String, String> {
    let parsed = parse_http_url(base_url)?;
    let addr = resolve_first_addr(&parsed.host, parsed.port)?;
    let tcp = TcpStream::connect_timeout(&addr, connect_timeout)
        .map_err(|e| format!("HTTP connect `{}:{}` failed: {e}", parsed.host, parsed.port))?;
    let _ = tcp.set_read_timeout(Some(request_timeout));
    let _ = tcp.set_write_timeout(Some(request_timeout));
    let _ = tcp.set_nodelay(true);

    let path = if parsed.base_path.ends_with("/chat/completions") {
        parsed.base_path.clone()
    } else if parsed.base_path.ends_with("/v1") {
        format!("{}/chat/completions", parsed.base_path)
    } else {
        format!("{}/v1/chat/completions", parsed.base_path)
    };
    let stops: &[&str] = if task_kind.preserves_code_markers() {
        &[
            "<|im_end|>",
            "<|eot_id|>",
            "<|end|>",
            "<end_of_turn>",
            "<turn|>",
        ]
    } else {
        &[
            "\nTask:",
            "\nUser:",
            "<|im_end|>",
            "<|eot_id|>",
            "<|end|>",
            "<end_of_turn>",
            "<turn|>",
        ]
    };
    let repeat_penalty = overrides
        .repeat_penalty_millis
        .map_or(1.1_f64, |ms| f64::from(ms) / 1000.0);
    let mut payload = json!({
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "max_tokens": max_tokens,
        "repeat_penalty": repeat_penalty,
        "stop": stops,
        "chat_template_kwargs": { "enable_thinking": enable_thinking },
        "stream": false,
    });
    if let Some(obj) = payload.as_object_mut() {
        if let Some(raw) = overrides.raw_prompt {
            obj.insert("raw_prompt".to_owned(), json!(raw));
        }
        if let Some(ignore) = overrides.ignore_eos {
            obj.insert("ignore_eos".to_owned(), json!(ignore));
        }
    }
    let body = payload.to_string();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        parsed.host,
        parsed.port,
        body.len()
    );

    let raw_resp = if parsed.https {
        let tls_paths = tls.ok_or_else(|| "missing TLS settings for HTTPS endpoint".to_owned())?;
        let client_cfg = build_tls_client_config(tls_paths)?;
        let sni = tls_paths
            .server_name
            .as_deref()
            .unwrap_or(&parsed.host)
            .to_owned();
        let server_name =
            ServerName::try_from(sni).map_err(|e| format!("invalid TLS server name: {e}"))?;
        let conn = ClientConnection::new(client_cfg, server_name)
            .map_err(|e| format!("TLS client init failed: {e}"))?;
        let mut stream = StreamOwned::new(conn, tcp);
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("HTTPS write failed: {e}"))?;
        stream
            .flush()
            .map_err(|e| format!("HTTPS flush failed: {e}"))?;
        read_http_response(&mut stream)?
    } else {
        let mut tcp = tcp;
        tcp.write_all(req.as_bytes())
            .map_err(|e| format!("HTTP write failed: {e}"))?;
        tcp.flush().map_err(|e| format!("HTTP flush failed: {e}"))?;
        read_http_response(&mut tcp)?
    };

    let (status_code, resp_body) = raw_resp;
    if !(200..300).contains(&status_code) {
        return Err(format!(
            "HTTP {status_code} from `{base_url}`: {}",
            String::from_utf8_lossy(&resp_body).trim()
        ));
    }
    let val: Value = serde_json::from_slice(&resp_body)
        .map_err(|e| format!("invalid JSON response from `{base_url}`: {e}"))?;
    let content = val
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .or_else(|| val.pointer("/choices/0/text").and_then(Value::as_str))
        .ok_or_else(|| format!("OpenAI response missing choices[0].message.content: {val}"))?;
    let reasoning = val
        .pointer("/choices/0/message/reasoning_content")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let has_inline_thought = content.contains("<think>")
        || content.contains("<|think|>")
        || content.contains("<|channel>thought");
    if let Some(r) = reasoning
        && !has_inline_thought
    {
        return Ok(format!("<think>\n{r}\n</think>\n{content}"));
    }
    Ok(content.to_owned())
}

fn read_http_response<R: Read>(stream: &mut R) -> Result<(u16, Vec<u8>), String> {
    let mut buf = Vec::new();
    let mut chunk = [0_u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    let max_total = MAX_HTTP_BODY_BYTES + 65_536;

    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if header_end.is_none()
                    && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let end = pos + 4;
                    let hdr_str = std::str::from_utf8(&buf[..pos])
                        .map_err(|_| "non-UTF-8 HTTP response headers".to_owned())?;
                    for line in hdr_str.split("\r\n").skip(1) {
                        if let Some((k, v)) = line.split_once(':') {
                            if k.trim().eq_ignore_ascii_case("content-length") {
                                content_length = v.trim().parse::<usize>().ok();
                            } else if k.trim().eq_ignore_ascii_case("transfer-encoding")
                                && v.to_ascii_lowercase().contains("chunked")
                            {
                                chunked = true;
                            }
                        }
                    }
                    header_end = Some(end);
                }
                if let Some(end) = header_end {
                    if let Some(cl) = content_length
                        && buf.len() >= end + cl
                    {
                        break;
                    }
                    if chunked && buf[end..].windows(5).any(|w| w == b"0\r\n\r\n") {
                        break;
                    }
                }
                if buf.len() >= max_total {
                    break;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                if let Some(end) = header_end
                    && content_length.is_none_or(|cl| buf.len() >= end + cl)
                {
                    break;
                }
                return Err(format!("failed reading HTTP response: {e}"));
            }
            Err(e) => return Err(format!("failed reading HTTP response: {e}")),
        }
    }

    let end = header_end
        .ok_or_else(|| "malformed HTTP response (missing header terminator)".to_owned())?;
    let header_str = std::str::from_utf8(&buf[..end - 4])
        .map_err(|_| "non-UTF-8 HTTP response headers".to_owned())?;
    let status_line = header_str
        .split("\r\n")
        .next()
        .ok_or_else(|| "empty HTTP status line".to_owned())?;
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("invalid HTTP status line `{status_line}`"))?;
    let raw_body = &buf[end..];
    let body = if chunked {
        decode_chunked(raw_body)?
    } else if let Some(cl) = content_length {
        raw_body[..raw_body.len().min(cl)].to_vec()
    } else {
        raw_body.to_vec()
    };
    Ok((status_code, body))
}

fn decode_chunked(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut idx = 0_usize;
    while idx < raw.len() {
        let Some(end_rel) = raw[idx..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let len_str = std::str::from_utf8(&raw[idx..idx + end_rel])
            .map_err(|_| "invalid chunk size encoding".to_owned())?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let len = usize::from_str_radix(len_str, 16)
            .map_err(|_| format!("invalid hex chunk size `{len_str}`"))?;
        idx += end_rel + 2;
        if len == 0 {
            break;
        }
        if idx + len > raw.len() {
            return Err("truncated HTTP chunk body".to_owned());
        }
        out.extend_from_slice(&raw[idx..idx + len]);
        idx += len;
        if raw[idx..].starts_with(b"\r\n") {
            idx += 2;
        }
    }
    Ok(out)
}

#[cfg(all(target_os = "linux", not(miri)))]
fn available_ram_mib() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

#[cfg(all(target_os = "macos", not(miri)))]
fn available_ram_mib() -> Option<u64> {
    // Query Mach `host_statistics64(HOST_VM_INFO64)` directly to avoid forking `vm_stat`.
    unsafe extern "C" {
        fn mach_host_self() -> libc::mach_port_t;
        fn host_statistics64(
            host_priv: libc::mach_port_t,
            flavor: libc::c_int,
            host_info_out: *mut libc::integer_t,
            host_info_out_cnt: *mut libc::mach_msg_type_number_t,
        ) -> libc::kern_return_t;
        fn host_page_size(
            host: libc::mach_port_t,
            page_size: *mut libc::vm_size_t,
        ) -> libc::kern_return_t;
    }
    const HOST_VM_INFO64: libc::c_int = 4;
    #[repr(C)]
    #[derive(Default)]
    struct VmStatistics64 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }
    let mut stats = VmStatistics64::default();
    let mut count =
        u32::try_from(size_of::<VmStatistics64>() / size_of::<libc::integer_t>()).unwrap_or(0);
    let mut page_size: libc::vm_size_t = 16_384;
    // SAFETY: Standard Mach VM statistics query writing into properly sized stack structs.
    let (kr_stats, kr_page) = unsafe {
        let host = mach_host_self();
        let kp = host_page_size(host, &raw mut page_size);
        let ks = host_statistics64(
            host,
            HOST_VM_INFO64,
            (&raw mut stats).cast::<libc::integer_t>(),
            &raw mut count,
        );
        (ks, kp)
    };
    if kr_stats == 0 {
        let ps = if kr_page == 0 && page_size > 0 {
            page_size as u64
        } else {
            16_384
        };
        let avail_pages = u64::from(stats.free_count)
            .saturating_add(u64::from(stats.inactive_count))
            .saturating_add(u64::from(stats.speculative_count))
            .saturating_add(u64::from(stats.purgeable_count));
        return Some(avail_pages.saturating_mul(ps) / (1024 * 1024));
    }
    None
}

#[cfg(any(miri, not(any(target_os = "linux", target_os = "macos"))))]
const fn available_ram_mib() -> Option<u64> {
    None
}

/// Returns the set of supported task kind names (for schema generation and tests).
#[must_use]
pub fn known_task_kinds() -> HashSet<&'static str> {
    [
        "auto",
        "log_triage",
        "fast_summary",
        "code_explain",
        "code_review",
        "pr_draft",
        "deep_reasoning",
        "distributed_pipeline",
    ]
    .into_iter()
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write as _;

    #[test]
    fn classifies_tasks_deterministically() {
        assert_eq!(
            FleetRouter::classify_task(
                TaskKind::Auto,
                "Find the root cause of this race",
                "fn x(){}"
            ),
            TaskKind::DeepReasoning
        );
        assert_eq!(
            FleetRouter::classify_task(TaskKind::Auto, "Draft a pull request description", "diff"),
            TaskKind::PrDraft
        );
        assert_eq!(
            FleetRouter::classify_task(TaskKind::Auto, "Explain this function", "pub fn foo(){}"),
            TaskKind::CodeExplain
        );
        assert_eq!(
            FleetRouter::classify_task(
                TaskKind::Auto,
                "What broke?",
                "   Compiling a v0.1.0\nerror[E0308]: mismatch\n  --> src/lib.rs:1:1\n"
            ),
            TaskKind::LogTriage
        );
        assert_eq!(
            FleetRouter::classify_task(TaskKind::Auto, "Run via distributed layer-split", "hi"),
            TaskKind::DistributedPipeline
        );
    }

    #[test]
    fn splits_long_inputs_cleanly() {
        let input = (0..100).fold(String::new(), |mut acc, i| {
            let _ = writeln!(acc, "line-{i:04}-payload");
            acc
        });
        let chunks = split_chunks(&input, 200);
        assert!(chunks.len() > 4);
        for c in &chunks {
            assert!(c.chars().count() <= 200);
        }
    }

    #[test]
    fn residency_policy_parser_and_url_helpers() {
        assert_eq!(
            ResidencyPolicy::parse("dual_host_split"),
            Some(ResidencyPolicy::DualHostSplit)
        );
        assert_eq!(
            ResidencyPolicy::parse("single-pinned"),
            Some(ResidencyPolicy::SinglePinned)
        );
        assert_eq!(
            ResidencyPolicy::parse("bounded_lru"),
            Some(ResidencyPolicy::BoundedLru)
        );
        assert_eq!(ResidencyPolicy::parse("invalid"), None);
        let u = parse_http_url("https://192.0.2.10:8443/v1").expect("parse url");
        assert!(u.https && u.host == "192.0.2.10" && u.port == 8443 && u.base_path == "/v1");
    }

    #[test]
    fn adaptive_chunking_and_response_hygiene() {
        let doc = "a".repeat(4200);
        // n_ctx=4096 easily fits 4200 chars in one single-shot pass.
        assert_eq!(adaptive_chunks(&doc, 4096, 256, 3000).len(), 1);
        // n_ctx=1024 splits into bounded chunks so prompts never overflow context.
        assert!(adaptive_chunks(&doc, 1024, 256, 3000).len() >= 2);
        assert_eq!(
            clean_model_response("<think>internal reasoning</think>\nSummary ok.<|im_end|>"),
            "Summary ok."
        );
        assert_eq!(
            clean_model_response("Answer: ok.\nTask: repeat"),
            "Answer: ok."
        );
        assert_eq!(
            clean_model_response_for_task(
                "<|channel>thought\nplan<channel|>fn main() {\nTask: keep\n}<turn|>",
                TaskKind::CodeReview
            ),
            "fn main() {\nTask: keep\n}"
        );
        assert_eq!(
            clean_model_response_for_task("<|think|>hmm<|/think|>ok<turn|>", TaskKind::CodeExplain),
            "ok"
        );
    }

    #[test]
    fn thinking_mode_reserves_reasoning_token_headroom() {
        assert_eq!(effective_generation_max_tokens(256, false), 256);
        assert_eq!(effective_generation_max_tokens(512, false), 512);
        assert_eq!(effective_generation_max_tokens(512, true), 1280);
        assert_eq!(effective_generation_max_tokens(1500, true), 2048);
        assert_eq!(effective_generation_max_tokens(2048, true), 2048);
    }

    #[test]
    fn chat_planning_kinds_and_cold_start_explicit_override() {
        assert_eq!(TaskKind::parse(Some("chat")), TaskKind::Chat);
        assert_eq!(TaskKind::parse(Some("planning")), TaskKind::Planning);
        assert_eq!(TaskKind::parse(Some("thinking")), TaskKind::DeepReasoning);
        assert_eq!(TaskKind::parse(Some("think")), TaskKind::DeepReasoning);
        assert!(TaskKind::Planning.preserves_code_markers());
        assert_eq!(
            select_cold_start_spawn_idx(ResidencyPolicy::DualHostSplit, 0, 1, true),
            1
        );
        assert_eq!(
            select_cold_start_spawn_idx(ResidencyPolicy::DualHostSplit, 0, 1, false),
            0
        );
        assert_eq!(
            select_cold_start_spawn_idx(ResidencyPolicy::BoundedLru, 0, 1, false),
            1
        );
    }

    #[test]
    fn thinking_precedence_and_trace_extraction() {
        assert!(!resolve_effective_thinking(
            None,
            Some(false),
            TaskKind::DeepReasoning
        ));
        assert!(resolve_effective_thinking(
            Some(true),
            Some(false),
            TaskKind::DeepReasoning
        ));
        assert!(resolve_effective_thinking(
            None,
            None,
            TaskKind::DeepReasoning
        ));
        assert!(!resolve_effective_thinking(None, None, TaskKind::Chat));

        let raw = "<think>Check modulo arithmetic: (6-3) mod 8 = 3.</think>\nOccupancy is 3.";
        assert_eq!(
            format_model_response_for_task(raw, TaskKind::DeepReasoning, false),
            "Occupancy is 3."
        );
        assert_eq!(
            format_model_response_for_task(raw, TaskKind::DeepReasoning, true),
            "<thinking>\nCheck modulo arithmetic: (6-3) mod 8 = 3.\n</thinking>\n\nOccupancy is 3."
        );

        let truncated = "<think>Step 1: verify bounds.";
        let (thought, answer) = extract_thinking_and_answer(truncated, TaskKind::DeepReasoning);
        assert_eq!(thought.as_deref(), Some("Step 1: verify bounds."));
        assert_eq!(answer, "Step 1: verify bounds.");
        assert!(!answer.contains("<think>"));
    }
}

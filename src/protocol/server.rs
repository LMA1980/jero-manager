//! Lightweight, robust HTTP server and router for external protocols (US-23, US-24, Feature 28).
//!
//! Provides bounded request size limits (10MB default) to prevent memory exhaustion,
//! socket read/write timeouts to mitigate Slowloris attacks, and automatic dispatching
//! to OpenAI and Claude adapters.
#![allow(
    clippy::pedantic,
    clippy::doc_markdown,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::too_many_lines
)]

use std::future::Future;
use std::io::BufReader;
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use rustls::RootCertStore;
use rustls::server::WebPkiClientVerifier;
use rustls_pki_types::{CertificateDer, PrivateKeyDer};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_rustls::TlsAcceptor;

use crate::error::ManagerError;
use crate::protocol::claude::ClaudeAdapter;
use crate::protocol::mr_endpoints::{
    ModelRunnerAuthPolicy, ModelRunnerEndpointConfig, handle_mr_connection, handle_mr_status,
};
use crate::protocol::openai::OpenAiAdapter;
use crate::protocol::types::{
    DEFAULT_MAX_REQUEST_BODY_BYTES, DEFAULT_SOCKET_TIMEOUT_SECS, GuardrailEvaluateRequest,
    HttpRequest, HttpResponse, HttpResponseBody, MachineInferRequest,
};
use crate::runtime::ControlPlaneRuntime;

/// Maximum allowed header section length (64 KB) to prevent header-bomb DoS attacks.
pub const MAX_REQUEST_HEADERS_BYTES: usize = 64 * 1024;

/// Environment variable configuring the optional inbound `step-ca` mTLS listen address
/// (e.g. `0.0.0.0:8443`).
pub const ENV_MANAGER_MTLS_BIND: &str = "JERO_MANAGER_MTLS_BIND";

/// Environment variable specifying the `step-ca` root/intermediate CA bundle PEM path
/// for verifying inbound mTLS client certificates.
pub const ENV_MANAGER_TLS_CA: &str = "JERO_MANAGER_TLS_CA";

/// Environment variable specifying the server certificate chain PEM path for inbound mTLS.
pub const ENV_MANAGER_TLS_CERT: &str = "JERO_MANAGER_TLS_CERT";

/// Environment variable specifying the server private key PEM path for inbound mTLS.
pub const ENV_MANAGER_TLS_KEY: &str = "JERO_MANAGER_TLS_KEY";

/// Configuration for the optional inbound `tokio-rustls` `step-ca` mTLS listener.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtlsListenerConfig {
    /// Socket address on which the mTLS HTTPS listener binds.
    pub bind_addr: SocketAddr,
    /// Path to PEM-encoded CA certificate bundle used by `WebPkiClientVerifier`.
    pub ca_cert_path: PathBuf,
    /// Path to PEM-encoded server certificate chain.
    pub server_cert_path: PathBuf,
    /// Path to PEM-encoded server private key.
    pub server_key_path: PathBuf,
}

impl MtlsListenerConfig {
    /// Resolves inbound mTLS listener configuration from process environment variables.
    ///
    /// Returns `Ok(None)` when `JERO_MANAGER_MTLS_BIND` is unset or empty.
    /// Fails closed with `Err(ServerError::TlsConfig)` if `JERO_MANAGER_MTLS_BIND` is set
    /// but invalid or if any of `JERO_MANAGER_TLS_{CA,CERT,KEY}` are missing.
    pub fn from_env() -> Result<Option<Self>, ServerError> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Resolves inbound mTLS listener configuration from a custom environment lookup function.
    pub fn from_lookup<F>(lookup: F) -> Result<Option<Self>, ServerError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let Some(raw_bind) = lookup(ENV_MANAGER_MTLS_BIND) else {
            return Ok(None);
        };
        let trimmed_bind = raw_bind.trim();
        if trimmed_bind.is_empty() {
            return Ok(None);
        }

        let bind_addr = if let Ok(addr) = trimmed_bind.parse::<SocketAddr>() {
            addr
        } else if let Ok(port) = trimmed_bind.parse::<u16>() {
            SocketAddr::from(([0, 0, 0, 0], port))
        } else {
            return Err(ServerError::TlsConfig(format!(
                "invalid {ENV_MANAGER_MTLS_BIND} value '{trimmed_bind}': expected SocketAddr or port"
            )));
        };

        let require_path = |var_name: &str| -> Result<PathBuf, ServerError> {
            let val = lookup(var_name).unwrap_or_default();
            let trimmed = val.trim();
            if trimmed.is_empty() {
                return Err(ServerError::TlsConfig(format!(
                    "{ENV_MANAGER_MTLS_BIND} is enabled ({bind_addr}), but required {var_name} is unset or empty (fail-closed)"
                )));
            }
            Ok(PathBuf::from(trimmed))
        };

        Ok(Some(Self {
            bind_addr,
            ca_cert_path: require_path(ENV_MANAGER_TLS_CA)?,
            server_cert_path: require_path(ENV_MANAGER_TLS_CERT)?,
            server_key_path: require_path(ENV_MANAGER_TLS_KEY)?,
        }))
    }
}

/// Loads PEM certificates and private key and builds a fail-closed `tokio_rustls::TlsAcceptor`
/// enforcing `step-ca` client certificate verification via `WebPkiClientVerifier`.
pub fn build_mtls_acceptor(config: &MtlsListenerConfig) -> Result<TlsAcceptor, ServerError> {
    let ca_pem = std::fs::read(&config.ca_cert_path).map_err(|e| {
        ServerError::TlsConfig(format!(
            "failed to read CA cert '{}': {e}",
            config.ca_cert_path.display()
        ))
    })?;
    let cert_pem = std::fs::read(&config.server_cert_path).map_err(|e| {
        ServerError::TlsConfig(format!(
            "failed to read server cert '{}': {e}",
            config.server_cert_path.display()
        ))
    })?;
    let key_pem = std::fs::read(&config.server_key_path).map_err(|e| {
        ServerError::TlsConfig(format!(
            "failed to read server key '{}': {e}",
            config.server_key_path.display()
        ))
    })?;

    build_mtls_acceptor_from_pem(&ca_pem, &cert_pem, &key_pem)
}

/// Builds a fail-closed `tokio_rustls::TlsAcceptor` from PEM-encoded CA, server cert chain, and key bytes.
pub fn build_mtls_acceptor_from_pem(
    ca_pem: &[u8],
    cert_pem: &[u8],
    key_pem: &[u8],
) -> Result<TlsAcceptor, ServerError> {
    let mut ca_reader = BufReader::new(ca_pem);
    let ca_certs: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut ca_reader)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| ServerError::TlsConfig(format!("failed to parse CA PEM: {e}")))?;
    if ca_certs.is_empty() {
        return Err(ServerError::TlsConfig(
            "no CA certificates found in PEM bundle".to_owned(),
        ));
    }

    let mut root_store = RootCertStore::empty();
    for cert in ca_certs {
        root_store
            .add(cert)
            .map_err(|e| ServerError::TlsConfig(format!("failed to add CA cert to store: {e}")))?;
    }

    let mut cert_reader = BufReader::new(cert_pem);
    let server_certs: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut cert_reader)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| ServerError::TlsConfig(format!("failed to parse server cert PEM: {e}")))?;
    if server_certs.is_empty() {
        return Err(ServerError::TlsConfig(
            "no server certificates found in PEM".to_owned(),
        ));
    }

    let mut key_reader = BufReader::new(key_pem);
    let server_key: PrivateKeyDer<'static> = rustls_pemfile::private_key(&mut key_reader)
        .map_err(|e| {
            ServerError::TlsConfig(format!("failed to parse server private key PEM: {e}"))
        })?
        .ok_or_else(|| ServerError::TlsConfig("no private key found in PEM".to_owned()))?;

    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let client_verifier =
        WebPkiClientVerifier::builder_with_provider(Arc::new(root_store), Arc::clone(&provider))
            .build()
            .map_err(|e| {
                ServerError::TlsConfig(format!("failed to construct WebPkiClientVerifier: {e}"))
            })?;

    let server_config = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| ServerError::TlsConfig(format!("failed to set TLS protocol versions: {e}")))?
        .with_client_cert_verifier(client_verifier)
        .with_single_cert(server_certs, server_key)
        .map_err(|e| ServerError::TlsConfig(format!("failed to configure server cert/key: {e}")))?;

    Ok(TlsAcceptor::from(Arc::new(server_config)))
}

/// Configuration parameters for the HTTP protocol server.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtocolServerConfig {
    /// Maximum allowed request body size in bytes (default 10 MB).
    pub max_request_body_bytes: usize,
    /// Maximum allowed header section size in bytes (default 64 KB).
    pub max_headers_bytes: usize,
    /// Socket read and write timeout.
    pub socket_timeout: Duration,
    /// Optional TCP socket listen address.
    pub listen_addr: Option<SocketAddr>,
}

impl Default for ProtocolServerConfig {
    fn default() -> Self {
        Self {
            max_request_body_bytes: DEFAULT_MAX_REQUEST_BODY_BYTES,
            max_headers_bytes: MAX_REQUEST_HEADERS_BYTES,
            socket_timeout: Duration::from_secs(DEFAULT_SOCKET_TIMEOUT_SECS),
            listen_addr: None,
        }
    }
}

/// Errors occurring during HTTP parsing and socket serving.
#[derive(Debug)]
pub enum ServerError {
    /// Socket I/O error.
    Io(std::io::Error),
    /// Socket read or write operation timed out.
    Timeout,
    /// Request headers exceeded maximum size bound.
    HeadersTooLarge,
    /// Request body payload exceeded maximum size bound.
    PayloadTooLarge,
    /// Malformed HTTP request line or headers.
    BadRequest(String),
    /// Invalid or missing mTLS configuration or certificate material.
    TlsConfig(String),
}

impl std::fmt::Display for ServerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Timeout => write!(f, "Socket operation timed out"),
            Self::HeadersTooLarge => write!(f, "HTTP headers exceed maximum limit"),
            Self::PayloadTooLarge => write!(f, "HTTP request payload exceeds maximum limit"),
            Self::BadRequest(msg) => write!(f, "Bad HTTP request: {msg}"),
            Self::TlsConfig(msg) => write!(f, "TLS configuration error: {msg}"),
        }
    }
}

impl std::error::Error for ServerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ServerError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// Protocol router and server dispatching requests to OpenAI, Claude, and role-gated Model-Runner endpoints.
#[derive(Debug, Clone)]
pub struct ProtocolServer {
    config: ProtocolServerConfig,
    runtime: Arc<ControlPlaneRuntime>,
    mr_config: ModelRunnerEndpointConfig,
    media_jobs: Arc<super::media::MediaJobStore>,
}

impl ProtocolServer {
    /// Creates a new protocol server with default fail-closed `Model-Runner` endpoint auth.
    #[must_use]
    pub fn new(config: ProtocolServerConfig, runtime: Arc<ControlPlaneRuntime>) -> Self {
        Self {
            config,
            runtime,
            mr_config: ModelRunnerEndpointConfig::default(),
            media_jobs: Arc::new(
                super::media::MediaJobStore::open_in_memory()
                    .expect("in-memory media job duckdb initializes"),
            ),
        }
    }

    /// Creates a new protocol server with explicit [`ModelRunnerEndpointConfig`].
    #[must_use]
    pub fn with_model_runner(
        config: ProtocolServerConfig,
        runtime: Arc<ControlPlaneRuntime>,
        mr_config: ModelRunnerEndpointConfig,
    ) -> Self {
        Self {
            config,
            runtime,
            mr_config,
            media_jobs: Arc::new(
                super::media::MediaJobStore::open_in_memory()
                    .expect("in-memory media job duckdb initializes"),
            ),
        }
    }

    /// Accesses the shared DuckDB-backed async media job store.
    #[must_use]
    pub fn media_jobs(&self) -> &Arc<super::media::MediaJobStore> {
        &self.media_jobs
    }

    /// Replaces the active `Model-Runner` endpoint configuration.
    pub fn set_model_runner_config(&mut self, mr_config: ModelRunnerEndpointConfig) {
        self.mr_config = mr_config;
    }

    /// Replaces only the `Model-Runner` authorization policy.
    pub fn set_mr_auth_policy(&mut self, auth: ModelRunnerAuthPolicy) {
        self.mr_config.auth = auth;
    }

    /// Accesses the active `Model-Runner` endpoint configuration.
    #[must_use]
    pub const fn mr_config(&self) -> &ModelRunnerEndpointConfig {
        &self.mr_config
    }

    /// Accesses the server configuration.
    #[must_use]
    pub const fn config(&self) -> &ProtocolServerConfig {
        &self.config
    }

    /// Accesses the control plane runtime.
    #[must_use]
    pub fn runtime(&self) -> &Arc<ControlPlaneRuntime> {
        &self.runtime
    }

    /// Routes an HTTP request frame without an associated peer IP address (`None`).
    pub async fn route_request(&self, req: HttpRequest) -> HttpResponse {
        self.route_request_with_peer(req, None).await
    }

    /// Routes an HTTP request frame to the appropriate protocol adapter, passing verified socket `peer_ip`
    /// to `mu-auth`'s edge proxy verifier for `/api/mr/v1/*` routes.
    pub async fn route_request_with_peer(
        &self,
        req: HttpRequest,
        peer_ip: Option<IpAddr>,
    ) -> HttpResponse {
        // Enforce maximum body size check
        if req.body.len() > self.config.max_request_body_bytes {
            let json = serde_json::json!({
                "error": {
                    "message": format!(
                        "Request payload size ({} bytes) exceeds maximum allowed limit of {} bytes",
                        req.body.len(),
                        self.config.max_request_body_bytes
                    ),
                    "type": "invalid_request_error",
                    "code": "payload_too_large"
                }
            })
            .to_string();
            return HttpResponse::error(413, json, Vec::new());
        }

        let path = req.path.split('?').next().unwrap_or(&req.path).to_owned();
        let mut req = req;
        req.path = path.clone();

        if req.method == "GET" && (path == "/v1/models" || path == "/models") {
            OpenAiAdapter::handle_models(&self.runtime)
        } else if path == "/v1/chat/completions"
            || path == "/chat/completions"
            || path == "/v1/completions"
            || path == "/completions"
        {
            OpenAiAdapter::handle_http(req, Arc::clone(&self.runtime)).await
        } else if path == "/v1/messages" || path == "/messages" {
            ClaudeAdapter::handle_http(req, Arc::clone(&self.runtime)).await
        } else if path == "/v1/embeddings" || path == "/embeddings" {
            super::embeddings::handle_embeddings(req, Arc::clone(&self.runtime)).await
        } else if path == "/v1/rerank" || path == "/rerank" {
            super::embeddings::handle_rerank(req, Arc::clone(&self.runtime)).await
        } else if path == "/v1/audio/transcriptions" || path == "/audio/transcriptions" {
            super::audio::handle_audio_transcriptions(req, Arc::clone(&self.runtime)).await
        } else if path == "/v1/audio/speech" {
            super::audio_gen::handle_audio_speech(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/audio/generations" {
            super::audio_gen::handle_audio_generations(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/audio/translations" {
            super::audio_gen::handle_audio_translations(req, Arc::clone(&self.runtime)).await
        } else if path == "/v1/audio/diarizations" {
            super::audio_gen::handle_audio_diarizations(req).await
        } else if path == "/v1/audio/separations" {
            super::audio_gen::handle_audio_separations(req).await
        } else if path == "/v1/audio/speech-to-speech" {
            super::audio_gen::handle_speech_to_speech(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/images/generations" {
            super::media::handle_image_generations(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
                Arc::clone(&self.media_jobs),
            )
            .await
        } else if path == "/v1/images/edits" {
            super::media::handle_image_edits(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
                Arc::clone(&self.media_jobs),
            )
            .await
        } else if path == "/v1/images/upscale" {
            super::media::handle_image_upscale(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
                Arc::clone(&self.media_jobs),
            )
            .await
        } else if path == "/v1/graphics/svg" {
            super::media::handle_graphics_svg(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/videos/generations" {
            super::media::handle_video_generations(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
                Arc::clone(&self.media_jobs),
            )
            .await
        } else if let Some(rest) = path.strip_prefix("/v1/videos/") {
            let (id, dl) = match rest.strip_suffix("/artifact") {
                Some(id) => (id, true),
                None => (rest, false),
            };
            super::media::handle_media_job_lookup(
                req,
                peer_ip,
                &self.mr_config,
                Arc::clone(&self.media_jobs),
                id,
                dl,
            )
            .await
        } else if path == "/v1/3d/generations" {
            super::media::handle_3d_generations(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
                Arc::clone(&self.media_jobs),
            )
            .await
        } else if let Some(rest) = path.strip_prefix("/v1/3d/") {
            let (id, dl) = match rest.strip_suffix("/artifact") {
                Some(id) => (id, true),
                None => (rest, false),
            };
            super::media::handle_media_job_lookup(
                req,
                peer_ip,
                &self.mr_config,
                Arc::clone(&self.media_jobs),
                id,
                dl,
            )
            .await
        } else if let Some(digest) = path.strip_prefix("/v1/media/blobs/") {
            super::media::handle_media_blob_download(
                req,
                peer_ip,
                &self.mr_config,
                Arc::clone(&self.media_jobs),
                digest,
            )
            .await
        } else if path == "/v1/vision/detections" {
            super::spatial_vision::handle_vision_detections(req).await
        } else if path == "/v1/vision/segmentations" {
            super::spatial_vision::handle_vision_segmentations(req).await
        } else if path == "/v1/vision/depth" {
            super::spatial_vision::handle_vision_depth(req).await
        } else if path == "/v1/vision/ocr" {
            super::spatial_vision::handle_vision_ocr(req).await
        } else if path == "/v1/nlp/tokens" {
            super::nlp_science::handle_nlp_tokens(req).await
        } else if path == "/v1/nlp/extractive-qa" {
            super::nlp_science::handle_nlp_extractive_qa(req).await
        } else if path == "/v1/nlp/zero-shot" {
            super::nlp_science::handle_nlp_zero_shot(req).await
        } else if path == "/v1/qoe/evaluate" {
            super::qoe::handle_qoe_evaluate(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/video/enhance" {
            super::qoe::handle_video_enhance(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/audio/enhance" {
            super::qoe::handle_audio_enhance(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/literature/narrate" {
            super::qoe::handle_literature_narrate(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/ui/audit" {
            super::qoe::handle_ui_audit(req, peer_ip, Arc::clone(&self.runtime), &self.mr_config)
                .await
        } else if path == "/v1/code/next-edit" {
            super::qoe::handle_code_next_edit(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/recommendations/rerank" {
            super::qoe::handle_recommendations_rerank(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/cad/synthesize" {
            super::cad::handle_cad_synthesize(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
                Arc::clone(&self.media_jobs),
            )
            .await
        } else if path == "/v1/cad/verify-dfm" {
            super::cad::handle_cad_verify_dfm(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/cad/diff" {
            super::cad::handle_cad_diff(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
                Arc::clone(&self.media_jobs),
            )
            .await
        } else if path == "/v1/cad/nest" {
            super::cad::handle_cad_nest(req, peer_ip, Arc::clone(&self.runtime), &self.mr_config)
                .await
        } else if path == "/v1/security/provenance/verify" {
            super::provenance::handle_provenance_verify(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/robotics/act" {
            super::verticals::handle_robotics_act(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/avatars/animate" {
            super::verticals::handle_avatars_animate(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/photography/develop" {
            super::verticals::handle_photography_develop(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/clinical/segment-3d" {
            super::verticals::handle_clinical_segment_3d(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/clinical/biosignals" {
            super::verticals::handle_clinical_biosignals(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/assistive/sign-translate" {
            super::verticals::handle_assistive_sign_translate(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/pedagogy/tutor" {
            super::verticals::handle_pedagogy_tutor(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/geospatial/analyze-tile" {
            super::verticals::handle_geospatial_analyze_tile(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/optimize/solve" {
            super::verticals::handle_optimize_solve(
                req,
                peer_ip,
                Arc::clone(&self.runtime),
                &self.mr_config,
            )
            .await
        } else if path == "/v1/guardrail/evaluate" || path == "/guardrail/evaluate" {
            handle_guardrail_evaluate(req, Arc::clone(&self.runtime)).await
        } else if path == "/v1/machine/infer" || path == "/machine/infer" {
            handle_machine_infer(req, Arc::clone(&self.runtime)).await
        } else if path == "/api/mr/v1/status" {
            handle_mr_status(&req, peer_ip, &self.runtime, &self.mr_config)
        } else if path == "/api/mr/v1/connection" {
            handle_mr_connection(&req, peer_ip, &self.mr_config)
        } else {
            let json = serde_json::json!({
                "error": {
                    "message": format!("Route not found: {} {}", req.method, req.path),
                    "type": "invalid_request_error",
                    "code": "not_found"
                }
            })
            .to_string();
            HttpResponse::error(404, json, Vec::new())
        }
    }

    /// Handles a single incoming TCP stream or async I/O connection.
    ///
    /// Reads HTTP request line, headers (up to 64KB bound), and body (up to 10MB bound),
    /// routes to the appropriate handler, and writes back the serialized response.
    ///
    /// Handles a single incoming async stream using an optional verified peer IP (`None` fails closed
    /// on loopback-only fallback unless a valid `X-Proxy-Secret` is supplied).
    ///
    /// # Errors
    /// Returns [`ServerError`] on socket I/O, timeout, or boundary violations.
    pub async fn handle_connection<S>(&self, stream: S) -> Result<(), ServerError>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        self.handle_connection_with_peer(stream, None).await
    }

    /// Handles a single incoming async stream with explicit `peer_ip` attribution.
    ///
    /// # Errors
    /// Returns [`ServerError`] on socket I/O, timeout, or boundary violations.
    pub async fn handle_connection_with_peer<S>(
        &self,
        mut stream: S,
        peer_ip: Option<IpAddr>,
    ) -> Result<(), ServerError>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        // 1. Read HTTP request line and headers with timeout
        let read_future = async {
            let mut header_buf = Vec::new();
            let mut temp_buf = [0u8; 1024];
            let mut header_end_idx = None;

            loop {
                let n = stream.read(&mut temp_buf).await?;
                if n == 0 {
                    break;
                }
                header_buf.extend_from_slice(&temp_buf[..n]);
                if header_buf.len() > self.config.max_headers_bytes {
                    return Err(ServerError::HeadersTooLarge);
                }

                if let Some(pos) = header_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    header_end_idx = Some(pos);
                    break;
                }
            }

            let Some(end_idx) = header_end_idx else {
                return Err(ServerError::BadRequest(
                    "Incomplete HTTP headers".to_owned(),
                ));
            };

            let header_bytes = &header_buf[..end_idx];
            let remaining_body = header_buf[end_idx + 4..].to_vec();

            // Parse request line and headers
            let header_str = std::str::from_utf8(header_bytes)
                .map_err(|e| ServerError::BadRequest(format!("Non-UTF8 headers: {e}")))?;

            let mut lines = header_str.split("\r\n");
            let req_line = lines
                .next()
                .ok_or_else(|| ServerError::BadRequest("Missing request line".to_owned()))?;

            let mut req_line_parts = req_line.split_whitespace();
            let method = req_line_parts
                .next()
                .ok_or_else(|| ServerError::BadRequest("Missing HTTP method".to_owned()))?
                .to_owned();
            let path = req_line_parts
                .next()
                .ok_or_else(|| ServerError::BadRequest("Missing HTTP path".to_owned()))?
                .to_owned();

            let mut headers = Vec::new();
            let mut content_length: usize = 0;

            for line in lines {
                if let Some((name, val)) = line.split_once(':') {
                    let h_name = name.trim().to_owned();
                    let h_val = val.trim().to_owned();
                    if h_name.eq_ignore_ascii_case("content-length")
                        && let Ok(cl) = h_val.parse::<usize>()
                    {
                        content_length = cl;
                    }
                    headers.push((h_name, h_val));
                }
            }

            // Check Content-Length against maximum body size
            if content_length > self.config.max_request_body_bytes {
                return Err(ServerError::PayloadTooLarge);
            }

            // Read remaining body bytes if needed
            let mut body = remaining_body;
            while body.len() < content_length {
                let to_read = (content_length - body.len()).min(temp_buf.len());
                let n = stream.read(&mut temp_buf[..to_read]).await?;
                if n == 0 {
                    break;
                }
                body.extend_from_slice(&temp_buf[..n]);
                if body.len() > self.config.max_request_body_bytes {
                    return Err(ServerError::PayloadTooLarge);
                }
            }

            let mut req = HttpRequest::new(method, path, body);
            req.headers = headers;
            Ok(req)
        };

        let req_result = Self::run_with_timeout(self.config.socket_timeout, read_future).await;

        let req = match req_result {
            Ok(r) => r,
            Err(ServerError::PayloadTooLarge) => {
                let resp_body = serde_json::json!({
                    "error": {
                        "message": format!(
                            "Request payload exceeds maximum allowed limit of {} bytes",
                            self.config.max_request_body_bytes
                        ),
                        "type": "invalid_request_error",
                        "code": "payload_too_large"
                    }
                })
                .to_string();
                let resp = HttpResponse::error(413, resp_body, Vec::new());
                self.write_http_response(&mut stream, resp).await?;
                return Err(ServerError::PayloadTooLarge);
            }
            Err(e) => return Err(e),
        };

        // 2. Route request and write response
        let resp = self.route_request_with_peer(req, peer_ip).await;
        self.write_http_response(&mut stream, resp).await?;
        Ok(())
    }

    /// Serializes and writes an HTTP response frame to an async stream.
    async fn write_http_response<S>(
        &self,
        stream: &mut S,
        resp: HttpResponse,
    ) -> Result<(), ServerError>
    where
        S: AsyncWrite + Unpin,
    {
        let status_reason = match resp.status {
            200 => "OK",
            202 => "Accepted",
            400 => "Bad Request",
            401 => "Unauthorized",
            403 => "Forbidden",
            404 => "Not Found",
            405 => "Method Not Allowed",
            410 => "Gone",
            413 => "Payload Too Large",
            415 => "Unsupported Media Type",
            422 => "Unprocessable Entity",
            429 => "Too Many Requests",
            499 => "Client Closed Request",
            500 => "Internal Server Error",
            503 => "Service Unavailable",
            529 => "Overloaded",
            _ => "Response",
        };

        let mut head = format!("HTTP/1.1 {} {}\r\n", resp.status, status_reason);
        for (k, v) in &resp.headers {
            head.push_str(k);
            head.push_str(": ");
            head.push_str(v);
            head.push_str("\r\n");
        }

        match resp.body {
            HttpResponseBody::Bytes(bytes) => {
                head.push_str("\r\n");
                stream.write_all(head.as_bytes()).await?;
                if !bytes.is_empty() {
                    stream.write_all(&bytes).await?;
                }
                stream.flush().await?;
            }
            HttpResponseBody::Stream(mut rx) => {
                // Chunked transfer encoding for streaming SSE
                head.push_str("Transfer-Encoding: chunked\r\n\r\n");
                stream.write_all(head.as_bytes()).await?;
                stream.flush().await?;

                while let Some(frame) = rx.recv().await {
                    let chunk_len = frame.len();
                    if chunk_len == 0 {
                        continue;
                    }
                    let chunk_header = format!("{chunk_len:X}\r\n");
                    stream.write_all(chunk_header.as_bytes()).await?;
                    stream.write_all(frame.as_bytes()).await?;
                    stream.write_all(b"\r\n").await?;
                    stream.flush().await?;
                }

                // Final terminating chunk (0\r\n\r\n)
                stream.write_all(b"0\r\n\r\n").await?;
                stream.flush().await?;
            }
            HttpResponseBody::BinaryStream(mut rx) => {
                head.push_str("Transfer-Encoding: chunked\r\n\r\n");
                stream.write_all(head.as_bytes()).await?;
                stream.flush().await?;

                while let Some(chunk) = rx.recv().await {
                    let chunk_len = chunk.len();
                    if chunk_len == 0 {
                        continue;
                    }
                    let chunk_header = format!("{chunk_len:X}\r\n");
                    stream.write_all(chunk_header.as_bytes()).await?;
                    stream.write_all(&chunk).await?;
                    stream.write_all(b"\r\n").await?;
                    stream.flush().await?;
                }

                stream.write_all(b"0\r\n\r\n").await?;
                stream.flush().await?;
            }
        }

        Ok(())
    }

    /// Handles a single incoming TCP connection upgraded over `tokio_rustls::TlsAcceptor`
    /// with verified client certificate authentication.
    ///
    /// # Errors
    /// Returns [`ServerError`] on TLS handshake failure, timeout, I/O, or HTTP error.
    pub async fn handle_mtls_stream(
        &self,
        stream: TcpStream,
        peer_addr: SocketAddr,
        acceptor: &TlsAcceptor,
    ) -> Result<(), ServerError> {
        let tls_stream = Self::run_with_timeout(self.config.socket_timeout, async {
            acceptor.accept(stream).await.map_err(ServerError::Io)
        })
        .await?;

        self.handle_connection_with_peer(tls_stream, Some(peer_addr.ip()))
            .await
    }

    /// Binds to configured `listen_addr` and serves connections continuously.
    ///
    /// # Errors
    /// Returns [`std::io::Error`] if binding fails or `listen_addr` was not specified.
    pub async fn bind_and_serve(&self) -> Result<(), std::io::Error> {
        let addr = self.config.listen_addr.ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::AddrNotAvailable,
                "listen_addr was not configured",
            )
        })?;

        let listener = TcpListener::bind(addr).await?;
        loop {
            let (socket, peer_addr) = listener.accept().await?;
            let server_clone = self.clone();
            tokio::spawn(async move {
                let _ = server_clone
                    .handle_connection_with_peer(socket, Some(peer_addr.ip()))
                    .await;
            });
        }
    }

    /// Executes an async future with a bounded timeout using `tokio::time::timeout`.
    async fn run_with_timeout<F, T>(timeout: Duration, future: F) -> Result<T, ServerError>
    where
        F: Future<Output = Result<T, ServerError>>,
    {
        if timeout.is_zero() {
            return future.await;
        }

        tokio::time::timeout(timeout, future)
            .await
            .map_err(|_| ServerError::Timeout)?
    }
}

pub(crate) fn method_not_allowed_response(method: &str, route: &str) -> HttpResponse {
    let json = serde_json::json!({
        "error": {
            "message": format!("Method '{method}' not allowed for {route}; use POST"),
            "type": "invalid_request_error",
            "code": "method_not_allowed"
        }
    })
    .to_string();
    HttpResponse::error(405, json, vec![("Allow".to_owned(), "POST".to_owned())])
}

pub(crate) fn malformed_json_response(err: &serde_json::Error) -> HttpResponse {
    let json = serde_json::json!({
        "error": {
            "message": format!("Malformed JSON request body: {err}"),
            "type": "invalid_request_error",
            "code": "invalid_json"
        }
    })
    .to_string();
    HttpResponse::error(400, json, Vec::new())
}

pub(crate) fn map_manager_error_to_http(
    service_label: &str,
    unavailable_code: &str,
    err: ManagerError,
) -> HttpResponse {
    match err {
        ManagerError::ModelNotFound(model_id) => {
            let json = serde_json::json!({
                "error": {
                    "message": format!("{service_label} model '{model_id}' not loaded or does not exist"),
                    "type": "not_found_error",
                    "code": "model_not_found"
                }
            })
            .to_string();
            HttpResponse::error(404, json, Vec::new())
        }
        ManagerError::PayloadTooLarge(msg) => {
            let json = serde_json::json!({
                "error": {
                    "message": msg,
                    "type": "invalid_request_error",
                    "code": "payload_too_large"
                }
            })
            .to_string();
            HttpResponse::error(413, json, Vec::new())
        }
        ManagerError::UnprocessableEntity(msg) => {
            let json = serde_json::json!({
                "error": {
                    "message": msg,
                    "type": "invalid_request_error",
                    "code": "unprocessable_entity"
                }
            })
            .to_string();
            HttpResponse::error(422, json, Vec::new())
        }
        ManagerError::Protocol(msg) => {
            let json = serde_json::json!({
                "error": {
                    "message": msg,
                    "type": "invalid_request_error",
                    "code": "invalid_request_error"
                }
            })
            .to_string();
            HttpResponse::error(400, json, Vec::new())
        }
        ManagerError::TensorBounds(k3_err) => {
            let json = serde_json::json!({
                "error": {
                    "message": k3_err.to_string(),
                    "type": "invalid_request_error",
                    "code": "invalid_tensor_bounds"
                }
            })
            .to_string();
            HttpResponse::error(400, json, Vec::new())
        }
        err @ (ManagerError::WorkerCrashed { .. } | ManagerError::WorkerUnresponsive { .. }) => {
            let json = serde_json::json!({
                "error": {
                    "message": format!("{service_label} worker unavailable (fail-closed): {err}"),
                    "type": unavailable_code,
                    "code": unavailable_code
                }
            })
            .to_string();
            HttpResponse::error(503, json, Vec::new())
        }
        err => {
            let json = serde_json::json!({
                "error": {
                    "message": format!("{service_label} evaluation failed (fail-closed): {err}"),
                    "type": "internal_server_error",
                    "code": "internal_server_error"
                }
            })
            .to_string();
            HttpResponse::error(500, json, Vec::new())
        }
    }
}

/// Handles `POST /v1/guardrail/evaluate` requests (`#39`, `#40`), failing closed on
/// malformed requests (`400`), missing models (`404`), non-POST methods (`405`),
/// or crashed/unresponsive guardrail workers (`503`).
pub async fn handle_guardrail_evaluate(
    req: HttpRequest,
    runtime: Arc<ControlPlaneRuntime>,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/guardrail/evaluate");
    }

    let eval_req: GuardrailEvaluateRequest = match serde_json::from_slice(&req.body) {
        Ok(parsed) => parsed,
        Err(e) => return malformed_json_response(&e),
    };

    match runtime.evaluate_guardrail(&eval_req) {
        Ok(verdict) => {
            let json = serde_json::to_string_pretty(&verdict).unwrap_or_else(|_| "{}".to_owned());
            HttpResponse::json(200, json)
        }
        Err(err) => map_manager_error_to_http("Guardrail", "guardrail_unavailable", err),
    }
}

/// Handles `POST /v1/machine/infer` requests (`#44`, `#46`), failing closed on
/// malformed/non-finite payloads (`400`), missing models (`404`), non-POST methods (`405`),
/// or crashed/unresponsive machine-model workers (`503`).
pub async fn handle_machine_infer(
    req: HttpRequest,
    runtime: Arc<ControlPlaneRuntime>,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/machine/infer");
    }

    let infer_req: MachineInferRequest = match serde_json::from_slice(&req.body) {
        Ok(parsed) => parsed,
        Err(e) => return malformed_json_response(&e),
    };

    // Validate optional M12 scientific payload extensions (CSR graph, ESM-2, FNO grid).
    if let Some(graph) = &infer_req.csr_graph {
        if let Err(err) = super::nlp_science::validate_csr_graph(graph) {
            return map_manager_error_to_http("Machine", "machine_worker_unavailable", err);
        }
        return HttpResponse::json(
            200,
            serde_json::json!({
                "model": infer_req.model,
                "modality": "csr_graph",
                "num_nodes": graph.num_nodes,
                "num_edges": graph.col_indices.len(),
                "status": "validated",
                "outputs": vec![0.0_f32; graph.num_nodes.min(16)],
            })
            .to_string(),
        );
    }
    if let Some(seq) = &infer_req.protein_sequence {
        let tokens = match super::nlp_science::validate_and_encode_protein_sequence(seq) {
            Ok(t) => t,
            Err(err) => {
                return map_manager_error_to_http("Machine", "machine_worker_unavailable", err);
            }
        };
        return HttpResponse::json(
            200,
            serde_json::json!({
                "model": infer_req.model,
                "modality": "esm2_protein",
                "token_count": tokens.len(),
                "status": "validated",
                "outputs": vec![0.0_f32; tokens.len().min(16)],
            })
            .to_string(),
        );
    }
    if let Some(grid) = &infer_req.pde_grid {
        let total = match super::nlp_science::validate_pde_grid(grid) {
            Ok(t) => t,
            Err(err) => {
                return map_manager_error_to_http("Machine", "machine_worker_unavailable", err);
            }
        };
        return HttpResponse::json(
            200,
            serde_json::json!({
                "model": infer_req.model,
                "modality": "fno_pde_grid",
                "element_count": total,
                "status": "validated",
                "outputs": vec![0.0_f32; total.min(16)],
            })
            .to_string(),
        );
    }

    match runtime.evaluate_machine_infer(&infer_req) {
        Ok(verdict) => {
            let json = serde_json::to_string_pretty(&verdict).unwrap_or_else(|_| "{}".to_owned());
            HttpResponse::json(200, json)
        }
        Err(err) => map_manager_error_to_http("Machine", "machine_worker_unavailable", err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jero_core::affinity::ControlPlaneCapacityConfig;
    use rcgen::{
        BasicConstraints, CertificateParams, CertifiedIssuer, ExtendedKeyUsagePurpose, IsCa,
        KeyPair,
    };
    use rustls::ClientConfig;
    use rustls_pki_types::ServerName;
    use std::collections::HashMap;
    use tokio::net::TcpStream;
    use tokio_rustls::TlsConnector;

    #[test]
    fn test_mtls_listener_config_from_lookup_fail_closed() {
        // 1. Unset bind -> Ok(None)
        let empty: HashMap<&str, &str> = HashMap::new();
        assert_eq!(
            MtlsListenerConfig::from_lookup(|k| empty.get(k).map(|v| (*v).to_owned())).unwrap(),
            None
        );

        // 2. Bind set without TLS paths -> Err (fail-closed)
        let partial = HashMap::from([(ENV_MANAGER_MTLS_BIND, "0.0.0.0:8443")]);
        assert!(matches!(
            MtlsListenerConfig::from_lookup(|k| partial.get(k).map(|v| (*v).to_owned())),
            Err(ServerError::TlsConfig(_))
        ));

        // 3. Full valid config -> Ok(Some(...))
        let full = HashMap::from([
            (ENV_MANAGER_MTLS_BIND, "127.0.0.1:8443"),
            (ENV_MANAGER_TLS_CA, "/etc/jero-runner/tls/ca.crt"),
            (ENV_MANAGER_TLS_CERT, "/etc/jero-runner/tls/server.crt"),
            (ENV_MANAGER_TLS_KEY, "/etc/jero-runner/tls/server.key"),
        ]);
        let cfg = MtlsListenerConfig::from_lookup(|k| full.get(k).map(|v| (*v).to_owned()))
            .unwrap()
            .expect("config");
        assert_eq!(
            cfg.bind_addr,
            "127.0.0.1:8443".parse::<SocketAddr>().unwrap()
        );
        assert_eq!(
            cfg.ca_cert_path,
            PathBuf::from("/etc/jero-runner/tls/ca.crt")
        );
    }

    #[cfg_attr(miri, ignore)]
    #[tokio::test]
    async fn test_mtls_listener_accepts_valid_client_and_rejects_unauthenticated() {
        let mut ca_params = CertificateParams::default();
        ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        let ca_key = KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).expect("ca key");
        let ca = CertifiedIssuer::self_signed(ca_params, ca_key).expect("ca issuer");

        let mut srv_params =
            CertificateParams::new(vec!["127.0.0.1".to_owned(), "localhost".to_owned()])
                .expect("srv params");
        srv_params.is_ca = IsCa::NoCa;
        srv_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
        let srv_key = KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).expect("srv key");
        let srv_cert = srv_params.signed_by(&srv_key, &ca).expect("srv cert");

        let mut cli_params =
            CertificateParams::new(vec!["client.example.internal".to_owned()]).expect("cli params");
        cli_params.is_ca = IsCa::NoCa;
        cli_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ClientAuth];
        let cli_key = KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).expect("cli key");
        let cli_cert = cli_params.signed_by(&cli_key, &ca).expect("cli cert");

        // Rogue CA + untrusted client cert
        let mut rogue_ca_params = CertificateParams::default();
        rogue_ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        let rogue_ca_key =
            KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).expect("rogue ca key");
        let rogue_ca =
            CertifiedIssuer::self_signed(rogue_ca_params, rogue_ca_key).expect("rogue ca");
        let mut rogue_cli_params =
            CertificateParams::new(vec!["rogue.example.internal".to_owned()]).expect("rogue cli");
        rogue_cli_params.is_ca = IsCa::NoCa;
        rogue_cli_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ClientAuth];
        let rogue_cli_key =
            KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).expect("rogue cli key");
        let rogue_cli_cert = rogue_cli_params
            .signed_by(&rogue_cli_key, &rogue_ca)
            .expect("rogue cli cert");

        let tmp_dir = std::env::temp_dir().join(format!("jero_mgr_mtls_{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).expect("create temp tls dir");
        let ca_path = tmp_dir.join("ca.crt");
        let srv_cert_path = tmp_dir.join("server.crt");
        let srv_key_path = tmp_dir.join("server.key");
        std::fs::write(&ca_path, ca.pem()).expect("write ca");
        std::fs::write(&srv_cert_path, srv_cert.pem()).expect("write server cert");
        std::fs::write(&srv_key_path, srv_key.serialize_pem()).expect("write server key");

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");

        let mtls_cfg = MtlsListenerConfig {
            bind_addr: addr,
            ca_cert_path: ca_path,
            server_cert_path: srv_cert_path,
            server_key_path: srv_key_path,
        };
        let acceptor = build_mtls_acceptor(&mtls_cfg).expect("build mtls acceptor");

        let cap = ControlPlaneCapacityConfig::default()
            .resolve_default()
            .expect("capacity");
        let mock_aff = Arc::new(crate::domain::MockOsAffinityBackend::default());
        let runtime =
            Arc::new(ControlPlaneRuntime::with_affinity_backend(cap, mock_aff).expect("runtime"));
        let server = ProtocolServer::new(ProtocolServerConfig::default(), runtime);

        let srv_handle = tokio::spawn(async move {
            for _ in 0..4 {
                let (stream, peer) = listener.accept().await.expect("accept");
                let srv = server.clone();
                let acc = acceptor.clone();
                tokio::spawn(async move {
                    let _ = srv.handle_mtls_stream(stream, peer, &acc).await;
                });
            }
        });

        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let mut root_store = RootCertStore::empty();
        root_store
            .add(CertificateDer::from(ca.der().to_vec()))
            .expect("add root ca");
        let root_store = Arc::new(root_store);

        // 1. Valid mTLS client succeeds and gets HTTP 200 OK
        let valid_client_cfg = ClientConfig::builder_with_provider(Arc::clone(&provider))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(Arc::clone(&root_store))
            .with_client_auth_cert(
                vec![CertificateDer::from(cli_cert.der().to_vec())],
                PrivateKeyDer::try_from(cli_key.serialize_der()).unwrap(),
            )
            .expect("valid client cfg");
        let connector = TlsConnector::from(Arc::new(valid_client_cfg));
        let tcp = TcpStream::connect(addr).await.expect("connect valid");
        let server_name = ServerName::try_from("localhost").unwrap();
        let mut tls = connector
            .connect(server_name.clone(), tcp)
            .await
            .expect("mTLS handshake must succeed with valid step-ca client cert");
        tls.write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .await
            .expect("write request");
        tls.flush().await.expect("flush");
        let mut resp_buf = vec![0u8; 4096];
        let n = tls.read(&mut resp_buf).await.expect("read response");
        let resp_str = String::from_utf8_lossy(&resp_buf[..n]);
        assert!(
            resp_str.starts_with("HTTP/1.1 200 OK"),
            "expected 200 OK over mTLS, got: {resp_str}"
        );

        // 2. TLS client with NO client certificate is rejected
        let no_auth_cfg = ClientConfig::builder_with_provider(Arc::clone(&provider))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(Arc::clone(&root_store))
            .with_no_client_auth();
        let no_auth_conn = TlsConnector::from(Arc::new(no_auth_cfg));
        let tcp_no_auth = TcpStream::connect(addr).await.expect("connect no auth");
        let no_auth_res = match no_auth_conn.connect(server_name.clone(), tcp_no_auth).await {
            Err(e) => Err(e),
            Ok(mut tls_no_auth) => {
                let _ = tls_no_auth
                    .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
                    .await;
                let mut probe_buf = [0u8; 64];
                tls_no_auth
                    .read(&mut probe_buf)
                    .await
                    .map(|n| assert_eq!(n, 0))
            }
        };
        assert!(
            no_auth_res.is_err() || matches!(no_auth_res, Ok(())),
            "unauthenticated TLS client must be rejected, got {no_auth_res:?}"
        );

        // 3. TLS client with untrusted rogue CA client certificate is rejected
        let rogue_cfg = ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(root_store)
            .with_client_auth_cert(
                vec![CertificateDer::from(rogue_cli_cert.der().to_vec())],
                PrivateKeyDer::try_from(rogue_cli_key.serialize_der()).unwrap(),
            )
            .expect("rogue client cfg");
        let rogue_conn = TlsConnector::from(Arc::new(rogue_cfg));
        let tcp_rogue = TcpStream::connect(addr).await.expect("connect rogue");
        let rogue_res = match rogue_conn.connect(server_name, tcp_rogue).await {
            Err(e) => Err(e),
            Ok(mut s) => {
                let _ = s
                    .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
                    .await;
                let mut buf = [0u8; 64];
                s.read(&mut buf).await.map(|n| assert_eq!(n, 0))
            }
        };
        assert!(
            rogue_res.is_err() || matches!(rogue_res, Ok(())),
            "rogue CA client cert must be rejected"
        );

        // 4. Raw plaintext TCP HTTP request on mTLS port is rejected
        let mut raw_tcp = TcpStream::connect(addr).await.expect("connect raw tcp");
        raw_tcp
            .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .await
            .expect("write plaintext");
        let mut raw_buf = [0u8; 256];
        let raw_n = raw_tcp.read(&mut raw_buf).await.unwrap_or(0);
        assert!(
            !String::from_utf8_lossy(&raw_buf[..raw_n]).starts_with("HTTP/1.1 200"),
            "plaintext HTTP must never succeed on mTLS listener"
        );

        srv_handle.abort();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}

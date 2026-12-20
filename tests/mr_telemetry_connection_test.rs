//! HTTP integration tests for role-gated `/api/mr/v1/status` and `/api/mr/v1/connection` (`#74`–`#78`).

#![allow(clippy::pedantic)]

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, TcpListener as StdTcpListener};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use jero_core::affinity::ControlPlaneCapacityConfig;
use jero_manager::domain::{MockOsAffinityBackend, OsAffinityBackend};
use jero_manager::flight::BOUNDED_MEMLOCK_CEILING_BYTES;
use jero_manager::protocol::{
    AuthClock, HttpRequest, HttpResponse, HttpResponseBody, ModelRunnerAuthBundle,
    ModelRunnerAuthPolicy, ModelRunnerConnectionConfig, ModelRunnerConnectionResponse,
    ModelRunnerEndpointConfig, ModelRunnerStatusResponse, MtlsIntrospectionClient,
    MtlsIntrospectionConfig, POLICY_MR_UNREDACTED_READ, ProtocolServer, ProtocolServerConfig,
    RegisteredOperator,
};
use jero_manager::queue::{AdmissionQueueConfig, AdmissionQueueManager};
use jero_manager::runtime::{AdminCommand, ControlPlaneRuntime};
use jero_manager::telemetry::MuObserveTelemetryStreamer;
use mu_auth::{
    EdgeAuthConfig, FolioCatalog, FolioId, Principal, RoleCatalog, RoleFolioIndex, RoleId,
    RoleLeases, RoleSpec, SessionIntrospectionResponse, SessionInvalidationEvent,
    StepUpRequirement, SubsystemId, canonical_super_operator_folios,
};
use rcgen::{
    BasicConstraints, CertificateParams, CertifiedIssuer, ExtendedKeyUsagePurpose, IsCa, KeyPair,
};
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::server::WebPkiClientVerifier;
use rustls::{RootCertStore, ServerConfig, ServerConnection, StreamOwned};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

static SEQ: AtomicU64 = AtomicU64::new(1);

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn new(tag: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::SeqCst);
        let dir =
            std::env::temp_dir().join(format!("mr_ep_test_{tag}_{}_{id}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn build_test_runtime() -> Arc<ControlPlaneRuntime> {
    let capacity = ControlPlaneCapacityConfig::default()
        .resolve_default()
        .expect("capacity resolves");
    let backend: Arc<dyn OsAffinityBackend> = Arc::new(MockOsAffinityBackend::default());
    let mut rt =
        ControlPlaneRuntime::with_affinity_backend(capacity, backend).expect("runtime initializes");
    let q_mgr = Arc::new(AdmissionQueueManager::new(AdmissionQueueConfig {
        max_depth: 8,
        estimated_pass_latency_ms: 25.0,
        estimated_passes_per_request: 2,
        ..AdmissionQueueConfig::default()
    }));
    rt.set_queue_mgr(q_mgr);
    Arc::new(rt)
}

fn extract_json_bytes(resp: HttpResponse) -> (u16, String) {
    let status = resp.status;
    let body = match resp.body {
        HttpResponseBody::Bytes(bytes) => String::from_utf8(bytes).expect("utf8 json"),
        HttpResponseBody::Stream(_) | HttpResponseBody::BinaryStream(_) => {
            panic!("unexpected streaming response")
        }
    };
    (status, body)
}

fn make_auth_fixture(
    edge_cfg: EdgeAuthConfig,
    clock_ms: Arc<AtomicU64>,
) -> (ModelRunnerAuthPolicy, RoleCatalog) {
    let roles = vec![
        RoleSpec::pinned_baseline(
            RoleId::new("baseline").expect("baseline id"),
            Some("Baseline Reader"),
            "Baseline read-only operator",
        )
        .expect("baseline"),
        RoleSpec::timed(
            RoleId::new("mr-connect-timed").expect("id"),
            Some("Model Runner Connect"),
            "Temporary WireGuard & OpenAI connection visibility",
            600,
            120,
        )
        .expect("timed role"),
    ];
    let role_catalog = RoleCatalog::from_roles(roles).expect("role catalog");
    let folio_catalog = FolioCatalog::with_canonical_manifests();

    let mut index = RoleFolioIndex::default();
    index
        .set_role_folios(
            RoleId::new("baseline").expect("id"),
            BTreeSet::from([FolioId::new("folio:mr:read").expect("folio")]),
            &folio_catalog,
            &role_catalog,
        )
        .expect("baseline folio binding");
    index
        .set_role_folios(
            RoleId::new("mr-connect-timed").expect("id"),
            BTreeSet::from([FolioId::new("folio:mr:connect").expect("folio")]),
            &folio_catalog,
            &role_catalog,
        )
        .expect("timed folio binding");

    let mut bundle =
        ModelRunnerAuthBundle::with_canonical_folios(role_catalog.clone(), index).expect("bundle");

    // Viewer with Passkey enrolled: holds canonical baseline (folio:mr:read only)
    bundle.operators.insert(
        "alice-viewer".to_owned(),
        RegisteredOperator::new(1, BTreeSet::new(), RoleLeases::default()),
    );

    // Operator with 0 Passkeys enrolled: mandatory Passkey gate denies even baseline folios
    bundle.operators.insert(
        "zero-passkey".to_owned(),
        RegisteredOperator::new(0, BTreeSet::new(), RoleLeases::default()),
    );

    // Operator holding active timed `mr-connect-timed` lease anchored at `now_ms`
    let now_ms = clock_ms.load(Ordering::SeqCst);
    let timed_role_id = RoleId::new("mr-connect-timed").expect("id");
    let bound_roles = BTreeSet::from([timed_role_id.clone()]);
    let bob_principal = Principal::Authenticated {
        login: "bob-connector".to_owned(),
        passkey_count: 1,
        bound_roles: bound_roles.clone(),
    };
    let mut connect_leases = RoleLeases::default();
    connect_leases
        .activate_timed(&role_catalog, &bob_principal, &timed_role_id, now_ms, true)
        .expect("activate timed lease");
    bundle.operators.insert(
        "bob-connector".to_owned(),
        RegisteredOperator::new(1, bound_roles, connect_leases),
    );

    let policy = ModelRunnerAuthPolicy::new(edge_cfg, bundle)
        .expect("valid auth policy")
        .with_clock(AuthClock::Fixed(clock_ms));
    (policy, role_catalog)
}

#[tokio::test]
async fn mr_status_reports_empty_queue_queued_prompts_and_mlock_accounting() {
    let runtime = build_test_runtime();
    runtime.record_model_placement("qwen2.5-7b".to_owned(), "x100".to_owned(), Some(1001));
    runtime.record_model_placement("deepseek-r1".to_owned(), "a100".to_owned(), Some(1002));
    runtime.record_model_mlock_bytes("deepseek-r1", 512 * 1024 * 1024);

    // Mark third model dead -> mlock_bytes must be 0 even if recorded offline
    runtime.record_model_placement("phi3-mini".to_owned(), "x100".to_owned(), None);
    runtime.update_worker_health("phi3-mini", false, 3);

    let clock = Arc::new(AtomicU64::new(1_700_000_000_000));
    let edge = EdgeAuthConfig::with_proxy_secret("proxy-secret-test").expect("edge config");
    let (auth, _) = make_auth_fixture(edge, clock);
    let mr_cfg = ModelRunnerEndpointConfig {
        auth,
        ..ModelRunnerEndpointConfig::default()
    };

    let server = ProtocolServer::with_model_runner(
        ProtocolServerConfig::default(),
        Arc::clone(&runtime),
        mr_cfg,
    );

    // 1. Empty queue state
    let req_empty = HttpRequest::new("GET", "/api/mr/v1/status", Vec::new())
        .with_header("X-Proxy-Secret", "proxy-secret-test")
        .with_header("X-Forwarded-User", "alice-viewer");
    let (status, json_body) = extract_json_bytes(server.route_request(req_empty).await);
    assert_eq!(status, 200);
    let parsed: ModelRunnerStatusResponse =
        serde_json::from_str(&json_body).expect("deserialize status dto");
    assert_eq!(parsed.total_queue_depth, 0);
    assert!(!parsed.is_executing);
    assert_eq!(parsed.estimated_wait_ms, 0);
    assert_eq!(parsed.memlock_ceiling_bytes, BOUNDED_MEMLOCK_CEILING_BYTES);
    assert_eq!(parsed.models.len(), 3);

    let ds = parsed
        .models
        .iter()
        .find(|m| m.model_id == "deepseek-r1")
        .expect("deepseek model present");
    assert!(ds.is_alive);
    assert_eq!(ds.mlock_bytes, 512 * 1024 * 1024);

    let qwen = parsed
        .models
        .iter()
        .find(|m| m.model_id == "qwen2.5-7b")
        .expect("qwen model present");
    assert!(qwen.is_alive);
    assert_eq!(qwen.mlock_bytes, u64::from(qwen.n_ctx) * 1024);

    let phi = parsed
        .models
        .iter()
        .find(|m| m.model_id == "phi3-mini")
        .expect("phi3 model present");
    assert!(!phi.is_alive);
    assert_eq!(phi.mlock_bytes, 0);
    assert_eq!(parsed.mlock_used_bytes, ds.mlock_bytes + qwen.mlock_bytes);

    // 2. Pop 1 request into active execution + leave 2 queued prompts on qwen2.5-7b
    runtime
        .queue_mgr()
        .admit_to_model(
            "qwen2.5-7b",
            "req-exec".to_owned(),
            false,
            None,
            None,
            Arc::new(AtomicBool::new(false)),
            None,
            None,
        )
        .expect("admit exec");
    let _permit = runtime
        .queue_mgr()
        .pop_next_for_model("qwen2.5-7b")
        .expect("dispatched");
    for idx in 1..=2 {
        runtime
            .queue_mgr()
            .admit_to_model(
                "qwen2.5-7b",
                format!("req-wait-{idx}"),
                false,
                None,
                None,
                Arc::new(AtomicBool::new(false)),
                None,
                None,
            )
            .expect("admit queued");
    }

    let req_busy = HttpRequest::new("GET", "/api/mr/v1/status?detail=full", Vec::new())
        .with_header("X-Proxy-Secret", "proxy-secret-test")
        .with_header("X-Forwarded-User", "Alice-Viewer");
    let (status_busy, body_busy) = extract_json_bytes(server.route_request(req_busy).await);
    assert_eq!(status_busy, 200);
    let busy: ModelRunnerStatusResponse = serde_json::from_str(&body_busy).expect("parse busy");
    assert_eq!(busy.total_queue_depth, 2);
    assert!(busy.is_executing);
    assert!(busy.estimated_wait_ms > 0);
    let qwen_busy = busy
        .models
        .iter()
        .find(|m| m.model_id == "qwen2.5-7b")
        .unwrap();
    assert_eq!(qwen_busy.queue_depth, 2);
}

#[tokio::test]
async fn mr_connection_parses_rootless_wireguard_json_redacts_keys_and_handles_missing_file() {
    let dir = TempWorkspace::new("wg");
    let wg_path = dir.path().join("wg-status.json");
    let full_peer_pub = "xYzAbCdEfGhIjKlMnOpQrStUvWxYz0123456789abcde=";
    let status_json = serde_json::json!({
        "wireguard_endpoint": "vpn.example.net:51820",
        "tunnel_cidr": "192.0.2.10/24",
        "interface_state": "up",
        "private_key": "DO_NOT_EXFILTRATE_WG_PRIV_KEY",
        "peers": [{
            "public_key": full_peer_pub,
            "preshared_key": "DO_NOT_EXFILTRATE_PSK",
            "allowed_ips": "192.0.2.11/32",
            "latest_handshake_secs": 1700000123_u64,
            "rx_bytes": 1048576_u64,
            "tx_bytes": 2097152_u64
        }]
    });
    fs::write(&wg_path, status_json.to_string()).expect("write wg status json");

    let clock = Arc::new(AtomicU64::new(1_700_000_000_000));
    let edge = EdgeAuthConfig::with_proxy_secret("proxy-secret-test").expect("edge config");
    let (auth, _) = make_auth_fixture(edge, Arc::clone(&clock));

    let mr_cfg = ModelRunnerEndpointConfig {
        auth,
        connection: ModelRunnerConnectionConfig {
            openai_base_url: "https://api.example.org/v1".to_owned(),
            openai_routes: vec!["/v1/models".to_owned(), "/v1/chat/completions".to_owned()],
            auth_header_guide: "Authorization: Bearer <token>".to_owned(),
            wireguard_endpoint: "fallback.example.net:51820".to_owned(),
            tunnel_cidr: "192.0.2.1/24".to_owned(),
            default_interface_state: "down".to_owned(),
            wireguard_status_path: Some(wg_path.clone()),
        },
        ..ModelRunnerEndpointConfig::default()
    };

    let server = ProtocolServer::with_model_runner(
        ProtocolServerConfig::default(),
        build_test_runtime(),
        mr_cfg,
    );

    let req = HttpRequest::new("GET", "/api/mr/v1/connection", Vec::new())
        .with_header("X-Proxy-Secret", "proxy-secret-test")
        .with_header("X-Forwarded-User", "bob-connector");
    let (status, raw_body) = extract_json_bytes(server.route_request(req.clone()).await);
    assert_eq!(status, 200);
    assert!(!raw_body.contains(full_peer_pub));
    assert!(!raw_body.contains("DO_NOT_EXFILTRATE_WG_PRIV_KEY"));
    assert!(!raw_body.contains("DO_NOT_EXFILTRATE_PSK"));

    let parsed: ModelRunnerConnectionResponse =
        serde_json::from_str(&raw_body).expect("connection dto");
    assert_eq!(parsed.openai_base_url, "https://api.example.org/v1");
    assert_eq!(parsed.wireguard_endpoint, "vpn.example.net:51820");
    assert_eq!(parsed.tunnel_cidr, "192.0.2.10/24");
    assert_eq!(parsed.interface_state, "up");
    assert_eq!(parsed.peers.len(), 1);
    assert_eq!(parsed.peers[0].public_key_prefix, "xYzAbCdE...");
    assert_eq!(parsed.peers[0].allowed_ips, "192.0.2.11/32");
    assert_eq!(
        parsed.peers[0].latest_handshake_epoch_ms,
        Some(1_700_000_123_000)
    );
    assert_eq!(parsed.peers[0].rx_bytes, 1_048_576);
    assert_eq!(parsed.peers[0].tx_bytes, 2_097_152);

    // Remove status file -> reports unavailable safely without leaking filesystem paths
    fs::remove_file(&wg_path).expect("remove wg json");
    let (status_missing, body_missing) = extract_json_bytes(server.route_request(req).await);
    assert_eq!(status_missing, 200);
    assert!(!body_missing.contains(&wg_path.to_string_lossy().to_string()));
    let missing_dto: ModelRunnerConnectionResponse =
        serde_json::from_str(&body_missing).expect("missing connection dto");
    assert_eq!(missing_dto.interface_state, "unavailable");
    assert!(missing_dto.peers.is_empty());
    assert_eq!(missing_dto.wireguard_endpoint, "fallback.example.net:51820");
}

#[tokio::test]
async fn mr_endpoints_fail_closed_with_401_and_403_across_auth_and_lease_boundaries() {
    let runtime = build_test_runtime();

    // 1. ProtocolServer::new fails closed on /api/mr/v1/* (401), keeping OpenAI /v1/models untouched
    let default_srv = ProtocolServer::new(ProtocolServerConfig::default(), Arc::clone(&runtime));
    assert_eq!(
        default_srv
            .route_request(HttpRequest::new("GET", "/v1/models", Vec::new()))
            .await
            .status,
        200
    );
    assert_eq!(
        default_srv
            .route_request(HttpRequest::new("GET", "/api/mr/v1/status", Vec::new()))
            .await
            .status,
        401
    );
    assert_eq!(
        default_srv
            .route_request(HttpRequest::new("GET", "/api/mr/v1/connection", Vec::new()))
            .await
            .status,
        401
    );

    // 2. Configured auth policy checks
    let clock = Arc::new(AtomicU64::new(1_700_000_000_000));
    let edge = EdgeAuthConfig::with_secret_and_loopback(None, true).expect("loopback trust");
    let (auth, _) = make_auth_fixture(edge, Arc::clone(&clock));
    let bundle_handle = auth.bundle_handle();
    let srv = ProtocolServer::with_model_runner(
        ProtocolServerConfig::default(),
        Arc::clone(&runtime),
        ModelRunnerEndpointConfig {
            auth,
            ..ModelRunnerEndpointConfig::default()
        },
    );

    let loopback_ip = Some(IpAddr::V4(Ipv4Addr::LOCALHOST));
    let remote_ip = Some(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 42)));

    // No X-Forwarded-User -> 401
    let anon_req = HttpRequest::new("GET", "/api/mr/v1/status", Vec::new());
    assert_eq!(
        srv.route_request_with_peer(anon_req, loopback_ip)
            .await
            .status,
        401
    );

    // Non-loopback source spoofing X-Forwarded-User without secret -> 401
    let remote_spoof = HttpRequest::new("GET", "/api/mr/v1/status", Vec::new())
        .with_header("X-Forwarded-User", "bob-connector");
    assert_eq!(
        srv.route_request_with_peer(remote_spoof, remote_ip)
            .await
            .status,
        401
    );

    // Unbound authenticated GitHub login -> 403
    let unbound = HttpRequest::new("GET", "/api/mr/v1/status", Vec::new())
        .with_header("X-Forwarded-User", "stranger");
    assert_eq!(
        srv.route_request_with_peer(unbound, loopback_ip)
            .await
            .status,
        403
    );

    // Zero enrolled Passkeys -> 403
    let zero_pk = HttpRequest::new("GET", "/api/mr/v1/status", Vec::new())
        .with_header("X-Forwarded-User", "zero-passkey");
    assert_eq!(
        srv.route_request_with_peer(zero_pk, loopback_ip)
            .await
            .status,
        403
    );

    // alice-viewer holds folio:mr:read ONLY -> 200 on /status, 403 on /connection
    let alice_status = HttpRequest::new("GET", "/api/mr/v1/status", Vec::new())
        .with_header("X-Forwarded-User", "alice-viewer");
    assert_eq!(
        srv.route_request_with_peer(alice_status, loopback_ip)
            .await
            .status,
        200
    );
    let alice_conn = HttpRequest::new("GET", "/api/mr/v1/connection", Vec::new())
        .with_header("X-Forwarded-User", "alice-viewer");
    assert_eq!(
        srv.route_request_with_peer(alice_conn, loopback_ip)
            .await
            .status,
        403
    );

    // bob-connector holds active Timed lease -> 200 before expiry, 403 after idle expiry
    let bob_conn = HttpRequest::new("GET", "/api/mr/v1/connection", Vec::new())
        .with_header("X-Forwarded-User", "bob-connector");
    assert_eq!(
        srv.route_request_with_peer(bob_conn.clone(), loopback_ip)
            .await
            .status,
        200
    );
    clock.store(1_700_000_000_000 + 121_000, Ordering::SeqCst);
    assert_eq!(
        srv.route_request_with_peer(bob_conn, loopback_ip)
            .await
            .status,
        403
    );

    // Disabling ModelRunner subsystem suppresses alice-viewer's baseline /status grant -> 403
    {
        let mut guard = bundle_handle.write().expect("lock bundle");
        guard.authority.disable_subsystem(SubsystemId::ModelRunner);
    }
    let alice_disabled = HttpRequest::new("GET", "/api/mr/v1/status", Vec::new())
        .with_header("X-Forwarded-User", "alice-viewer");
    assert_eq!(
        srv.route_request_with_peer(alice_disabled, loopback_ip)
            .await
            .status,
        403
    );
}

#[tokio::test]
async fn tcp_wire_http_serves_401_403_and_200_over_real_socket() {
    let runtime = build_test_runtime();
    runtime.record_model_placement("qwen2.5-7b".to_owned(), "x100".to_owned(), Some(2001));

    let clock = Arc::new(AtomicU64::new(1_700_000_000_000));
    let edge = EdgeAuthConfig::with_proxy_secret("wire-secret").expect("edge");
    let (auth, _) = make_auth_fixture(edge, clock);
    let server = ProtocolServer::with_model_runner(
        ProtocolServerConfig::default(),
        runtime,
        ModelRunnerEndpointConfig {
            auth,
            ..ModelRunnerEndpointConfig::default()
        },
    );

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");

    let srv_task = tokio::spawn(async move {
        for _ in 0..3 {
            let (sock, peer) = listener.accept().await.expect("accept");
            let s = server.clone();
            tokio::spawn(async move {
                let _ = s.handle_connection_with_peer(sock, Some(peer.ip())).await;
            });
        }
    });

    async fn send_raw(addr: std::net::SocketAddr, raw_req: &str) -> String {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream.write_all(raw_req.as_bytes()).await.expect("write");
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.expect("read");
        String::from_utf8(buf).expect("utf8")
    }

    let r401 = send_raw(
        addr,
        "GET /api/mr/v1/status HTTP/1.1\r\nHost: localhost\r\nX-Forwarded-User: alice-viewer\r\n\r\n",
    )
    .await;
    assert!(r401.starts_with("HTTP/1.1 401 Unauthorized\r\n"), "{r401}");

    let r403 = send_raw(
        addr,
        "GET /api/mr/v1/connection HTTP/1.1\r\nHost: localhost\r\nX-Proxy-Secret: wire-secret\r\nX-Forwarded-User: alice-viewer\r\n\r\n",
    )
    .await;
    assert!(r403.starts_with("HTTP/1.1 403 Forbidden\r\n"), "{r403}");

    let r200 = send_raw(
        addr,
        "GET /api/mr/v1/connection HTTP/1.1\r\nHost: localhost\r\nX-Proxy-Secret: wire-secret\r\nX-Forwarded-User: bob-connector\r\n\r\n",
    )
    .await;
    assert!(r200.starts_with("HTTP/1.1 200 OK\r\n"), "{r200}");
    assert!(r200.contains("\"openai_base_url\""), "{r200}");

    srv_task.await.expect("server tasks complete");
}

struct MockIntrospectionServer {
    base_url: String,
    client_cert_path: PathBuf,
    client_key_path: PathBuf,
    ca_cert_path: PathBuf,
    sessions: Arc<RwLock<HashMap<String, SessionIntrospectionResponse>>>,
    sse_tx: Sender<SessionInvalidationEvent>,
    shutdown: Arc<AtomicBool>,
    join_handle: Option<std::thread::JoinHandle<()>>,
}

impl MockIntrospectionServer {
    fn start(dir: &Path) -> Self {
        let mut ca_params = CertificateParams::default();
        ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        let ca_key = KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).expect("ca key");
        let ca = CertifiedIssuer::self_signed(ca_params, ca_key).expect("ca issuer");

        let mut srv_params = CertificateParams::new(vec![
            "127.0.0.1".to_owned(),
            "localhost".to_owned(),
            "node-a.example.invalid".to_owned(),
        ])
        .expect("srv params");
        srv_params.is_ca = IsCa::NoCa;
        srv_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
        let srv_key = KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).expect("srv key");
        let srv_cert = srv_params.signed_by(&srv_key, &ca).expect("srv cert");

        let mut cli_params =
            CertificateParams::new(vec!["node-a.example.invalid".to_owned()]).expect("cli params");
        cli_params.is_ca = IsCa::NoCa;
        cli_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ClientAuth];
        let cli_key = KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).expect("cli key");
        let cli_cert = cli_params.signed_by(&cli_key, &ca).expect("cli cert");

        let ca_cert_path = dir.join("step-ca.crt");
        let client_cert_path = dir.join("jero-manager.crt");
        let client_key_path = dir.join("jero-manager.key");
        fs::write(&ca_cert_path, ca.pem()).expect("write ca pem");
        fs::write(&client_cert_path, cli_cert.pem()).expect("write client cert");
        fs::write(&client_key_path, cli_key.serialize_pem()).expect("write client key");

        let mut root_store = RootCertStore::empty();
        root_store
            .add(CertificateDer::from(ca.der().to_vec()))
            .expect("add ca");
        let client_verifier = WebPkiClientVerifier::builder(Arc::new(root_store))
            .build()
            .expect("client verifier");
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let srv_tls = Arc::new(
            ServerConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .expect("tls versions")
                .with_client_cert_verifier(client_verifier)
                .with_single_cert(
                    vec![CertificateDer::from(srv_cert.der().to_vec())],
                    PrivateKeyDer::try_from(srv_key.serialize_der()).expect("srv key der"),
                )
                .expect("server config"),
        );

        let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind mock introspection");
        listener
            .set_nonblocking(true)
            .expect("set nonblocking listener");
        let addr = listener.local_addr().expect("mock addr");

        let sessions: Arc<RwLock<HashMap<String, SessionIntrospectionResponse>>> =
            Arc::new(RwLock::new(HashMap::new()));
        let (sse_tx, sse_rx) = mpsc::channel::<SessionInvalidationEvent>();
        let sse_subscribers: Arc<RwLock<Vec<Sender<SessionInvalidationEvent>>>> =
            Arc::new(RwLock::new(Vec::new()));
        let shutdown = Arc::new(AtomicBool::new(false));

        let subs_dispatch = Arc::clone(&sse_subscribers);
        let shutdown_dispatch = Arc::clone(&shutdown);
        std::thread::spawn(move || {
            while !shutdown_dispatch.load(Ordering::Relaxed) {
                match sse_rx.recv_timeout(Duration::from_millis(50)) {
                    Ok(ev) => {
                        let mut subs = subs_dispatch.write().expect("lock subs");
                        subs.retain(|tx| tx.send(ev.clone()).is_ok());
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        });

        let srv_sessions = Arc::clone(&sessions);
        let srv_subs = Arc::clone(&sse_subscribers);
        let srv_shutdown = Arc::clone(&shutdown);
        let join_handle = std::thread::spawn(move || {
            while !srv_shutdown.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((tcp, _)) => {
                        let _ = tcp.set_nonblocking(false);
                        let _ = tcp.set_read_timeout(Some(Duration::from_millis(200)));
                        let tls = Arc::clone(&srv_tls);
                        let sess = Arc::clone(&srv_sessions);
                        let subs = Arc::clone(&srv_subs);
                        let stop = Arc::clone(&srv_shutdown);
                        std::thread::spawn(move || {
                            let Ok(conn) = ServerConnection::new(tls) else {
                                return;
                            };
                            let mut stream = StreamOwned::new(conn, tcp);
                            let mut req_buf = Vec::new();
                            let mut tmp = [0_u8; 1024];
                            loop {
                                if let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n")
                                {
                                    let head = String::from_utf8_lossy(&req_buf[..pos]);
                                    let path = head
                                        .lines()
                                        .next()
                                        .and_then(|l| l.split_whitespace().nth(1))
                                        .unwrap_or("");
                                    if path == "/internal/auth/v1/events" {
                                        let (tx, rx) = mpsc::channel();
                                        subs.write().expect("lock subs").push(tx);
                                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nCache-Control: no-cache\r\n\r\n";
                                        if stream.write_all(hdr.as_bytes()).is_err()
                                            || stream.flush().is_err()
                                        {
                                            return;
                                        }
                                        while !stop.load(Ordering::Relaxed) {
                                            match rx.recv_timeout(Duration::from_millis(50)) {
                                                Ok(ev) => {
                                                    let payload = format!(
                                                        "event: session_invalidation\ndata: {}\n\n",
                                                        serde_json::to_string(&ev)
                                                            .expect("ev json")
                                                    );
                                                    let chunk = format!(
                                                        "{:x}\r\n{}\r\n",
                                                        payload.len(),
                                                        payload
                                                    );
                                                    if stream.write_all(chunk.as_bytes()).is_err()
                                                        || stream.flush().is_err()
                                                    {
                                                        return;
                                                    }
                                                }
                                                Err(mpsc::RecvTimeoutError::Timeout) => {}
                                                Err(mpsc::RecvTimeoutError::Disconnected) => return,
                                            }
                                        }
                                        return;
                                    } else if let Some(login) =
                                        path.strip_prefix("/internal/auth/v1/sessions/")
                                    {
                                        let maybe_session =
                                            sess.read().expect("lock sessions").get(login).cloned();
                                        let (status_line, body) = match maybe_session {
                                            Some(dto) => (
                                                "HTTP/1.1 200 OK",
                                                serde_json::to_string(&dto).expect("dto json"),
                                            ),
                                            None => (
                                                "HTTP/1.1 404 Not Found",
                                                r#"{"error":"not_found"}"#.to_owned(),
                                            ),
                                        };
                                        let resp = format!(
                                            "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                                            body.len()
                                        );
                                        let _ = stream.write_all(resp.as_bytes());
                                        let _ = stream.flush();
                                        return;
                                    }
                                    return;
                                }
                                match stream.read(&mut tmp) {
                                    Ok(0) => return,
                                    Ok(n) => req_buf.extend_from_slice(&tmp[..n]),
                                    Err(err)
                                        if matches!(
                                            err.kind(),
                                            std::io::ErrorKind::WouldBlock
                                                | std::io::ErrorKind::TimedOut
                                        ) =>
                                    {
                                        if stop.load(Ordering::Relaxed) {
                                            return;
                                        }
                                    }
                                    Err(_) => return,
                                }
                            }
                        });
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(20));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            base_url: format!("https://{addr}"),
            client_cert_path,
            client_key_path,
            ca_cert_path,
            sessions,
            sse_tx,
            shutdown,
            join_handle: Some(join_handle),
        }
    }

    fn set_session(&self, login: &str, session: SessionIntrospectionResponse) {
        self.sessions
            .write()
            .expect("lock sessions")
            .insert(login.to_owned(), session);
    }

    fn emit_invalidation(&self, login: &str, reason: &str, effective_at_ms: u64) {
        self.sse_tx
            .send(SessionInvalidationEvent {
                login: login.to_owned(),
                reason: reason.to_owned(),
                effective_at_ms,
            })
            .expect("send sse invalidation");
    }
}

impl Drop for MockIntrospectionServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mr_endpoints_live_mtls_introspection_role_propagation_sse_invalidation_and_revocation() {
    let dir = TempWorkspace::new("mtls_introspect");
    let wg_path = dir.path().join("wg-status.json");
    let full_peer_pub = "xYzAbCdEfGhIjKlMnOpQrStUvWxYz0123456789abcde=";
    fs::write(
        &wg_path,
        serde_json::json!({
            "wireguard_endpoint": "node-a.example.invalid:51820",
            "tunnel_cidr": "192.0.2.10/24",
            "interface_state": "up",
            "private_key": "WG_PRIV_MUST_NEVER_LEAK",
            "peers": [{
                "public_key": full_peer_pub,
                "preshared_key": "WG_PSK_MUST_NEVER_LEAK",
                "allowed_ips": "192.0.2.11/32",
                "rx_bytes": 100,
                "tx_bytes": 200
            }]
        })
        .to_string(),
    )
    .expect("write wg json");

    let mut runtime = ControlPlaneRuntime::with_affinity_backend(
        ControlPlaneCapacityConfig::default()
            .resolve_default()
            .expect("capacity"),
        Arc::new(MockOsAffinityBackend::default()),
    )
    .expect("runtime");
    let telemetry = Arc::new(MuObserveTelemetryStreamer::with_tcp_collector(
        "worker-riscv64",
        "192.0.2.50:4317".parse().expect("addr"),
    ));
    runtime.set_telemetry(telemetry);
    runtime
        .execute_admin(AdminCommand::RegisterModel {
            model_id: "qwen2.5-7b".to_owned(),
            weights_path: PathBuf::from(
                "/var/lib/jero-runner/models/qwen2.5-7b-token=leak-me-not.gguf",
            ),
            cluster: "x100".to_owned(),
        })
        .expect("register model");
    runtime.update_worker_health_with_pid("qwen2.5-7b", Some(4242), true, 1);
    let runtime = Arc::new(runtime);

    let mock = MockIntrospectionServer::start(dir.path());
    mock.set_session(
        "alice",
        SessionIntrospectionResponse {
            principal: "alice".to_owned(),
            active_roles: BTreeSet::from(["baseline".to_owned()]),
            active_policies: BTreeSet::from([
                "mr:models.read".to_owned(),
                "mr:queue.read".to_owned(),
            ]),
            issued_at_ms: 1_700_000_000_000,
            expires_at_ms: Some(1_700_000_600_000),
            revoked: false,
        },
    );

    let mtls_cfg = MtlsIntrospectionConfig::new(
        &mock.base_url,
        &mock.client_cert_path,
        &mock.client_key_path,
        &mock.ca_cert_path,
    );
    let client = MtlsIntrospectionClient::new(&mtls_cfg).expect("init mtls client");
    let clock = Arc::new(AtomicU64::new(1_700_000_001_000));
    let edge = EdgeAuthConfig::with_proxy_secret("mtls-edge-secret").expect("edge");
    let auth = ModelRunnerAuthPolicy::with_introspection(edge, client.clone())
        .with_clock(AuthClock::Fixed(Arc::clone(&clock)));

    let server = ProtocolServer::with_model_runner(
        ProtocolServerConfig::default(),
        runtime,
        ModelRunnerEndpointConfig {
            auth,
            connection: ModelRunnerConnectionConfig {
                openai_base_url: "https://node-a.example.invalid/v1".to_owned(),
                wireguard_status_path: Some(wg_path.clone()),
                ..ModelRunnerConnectionConfig::default()
            },
            ..ModelRunnerEndpointConfig::default()
        },
    );

    // 1. Anonymous and unbound callers fail closed (401 / 403)
    assert_eq!(
        server
            .route_request(HttpRequest::new("GET", "/api/mr/v1/status", Vec::new()))
            .await
            .status,
        401
    );
    let unbound_req = HttpRequest::new("GET", "/api/mr/v1/status", Vec::new())
        .with_header("X-Proxy-Secret", "mtls-edge-secret")
        .with_header("X-Forwarded-User", "stranger");
    assert_eq!(server.route_request(unbound_req).await.status, 403);

    // 2. Baseline alice: 200 on /status with redacted paths/diagnostics, 403 on /connection
    let alice_status_req = HttpRequest::new("GET", "/api/mr/v1/status", Vec::new())
        .with_header("X-Proxy-Secret", "mtls-edge-secret")
        .with_header("X-Forwarded-User", "alice");
    let (status1, body1) = extract_json_bytes(server.route_request(alice_status_req.clone()).await);
    assert_eq!(status1, 200);
    assert!(!body1.contains("/var/lib/jero-runner/models/"));
    assert!(!body1.contains("4242"));
    assert!(!body1.contains("192.0.2.50:4317"));
    let dto1: ModelRunnerStatusResponse = serde_json::from_str(&body1).expect("status dto");
    assert_eq!(dto1.node_id, None);
    assert_eq!(dto1.collector_endpoint, None);
    assert_eq!(dto1.models[0].weights_path, None);
    assert_eq!(dto1.models[0].pid, None);

    let alice_conn_req = HttpRequest::new("GET", "/api/mr/v1/connection", Vec::new())
        .with_header("X-Proxy-Secret", "mtls-edge-secret")
        .with_header("X-Forwarded-User", "alice");
    assert_eq!(
        server.route_request(alice_conn_req.clone()).await.status,
        403
    );

    // 3. Live role elevation + SSE invalidation propagates immediately without restart
    mock.set_session(
        "alice",
        SessionIntrospectionResponse {
            principal: "alice".to_owned(),
            active_roles: BTreeSet::from(["baseline".to_owned(), "super-operator".to_owned()]),
            active_policies: BTreeSet::from([
                "mr:models.read".to_owned(),
                "mr:queue.read".to_owned(),
                "mr:openai_api.read".to_owned(),
                "mr:wireguard_vpn.read".to_owned(),
                POLICY_MR_UNREDACTED_READ.to_owned(),
            ]),
            issued_at_ms: 1_700_000_000_000,
            expires_at_ms: Some(1_700_000_600_000),
            revoked: false,
        },
    );
    mock.emit_invalidation("alice", "role_updated", 1_700_000_002_000);
    let deadline = Instant::now() + Duration::from_secs(3);
    while client.invalidation_count() < 1 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        client.invalidation_count() >= 1,
        "expected SSE invalidation event to be processed"
    );

    let (status2, body2) = extract_json_bytes(server.route_request(alice_status_req.clone()).await);
    assert_eq!(status2, 200);
    assert!(!body2.contains("leak-me-not"));
    let dto2: ModelRunnerStatusResponse = serde_json::from_str(&body2).expect("status dto2");
    assert_eq!(dto2.node_id.as_deref(), Some("worker-riscv64"));
    assert_eq!(
        dto2.collector_endpoint.as_deref(),
        Some("tcp://192.0.2.50:4317")
    );
    assert_eq!(
        dto2.models[0].weights_path.as_deref(),
        Some("/var/lib/jero-runner/models/qwen2.5-7b-token=[REDACTED:MUOBSERVE]")
    );
    assert_eq!(dto2.models[0].pid, Some(4242));

    let (conn_status, conn_body) =
        extract_json_bytes(server.route_request(alice_conn_req.clone()).await);
    assert_eq!(conn_status, 200);
    assert!(!conn_body.contains(full_peer_pub));
    assert!(!conn_body.contains("WG_PRIV_MUST_NEVER_LEAK"));
    assert!(!conn_body.contains("WG_PSK_MUST_NEVER_LEAK"));
    let conn_dto: ModelRunnerConnectionResponse =
        serde_json::from_str(&conn_body).expect("conn dto");
    assert_eq!(conn_dto.peers[0].public_key_prefix, "xYzAbCdE...");
    assert_eq!(
        conn_dto.wireguard_status_path.as_deref(),
        Some(wg_path.to_string_lossy().as_ref())
    );

    // 4. Fail-closed revocation via SSE invalidation
    mock.set_session(
        "alice",
        SessionIntrospectionResponse {
            principal: "alice".to_owned(),
            active_roles: BTreeSet::from(["baseline".to_owned()]),
            active_policies: BTreeSet::from([
                "mr:models.read".to_owned(),
                "mr:queue.read".to_owned(),
            ]),
            issued_at_ms: 1_700_000_000_000,
            expires_at_ms: Some(1_700_000_600_000),
            revoked: true,
        },
    );
    mock.emit_invalidation("alice", "revoked", 1_700_000_003_000);
    let deadline = Instant::now() + Duration::from_secs(3);
    while client.invalidation_count() < 2 && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(client.invalidation_count() >= 2);
    assert_eq!(server.route_request(alice_status_req).await.status, 403);
    assert_eq!(server.route_request(alice_conn_req).await.status, 403);
}

#[tokio::test]
async fn mr_endpoints_gate_unredacted_paths_between_baseline_and_mr_unredacted_principals() {
    let dir = TempWorkspace::new("unredacted_gate");
    let wg_path = dir.path().join("wg-status.json");
    let full_peer_pub = "zZaAbBcCdDeEfFgGhHiIjJkKlLmMnNoOpPqQrRsStTuV=";
    fs::write(
        &wg_path,
        serde_json::json!({
            "wireguard_endpoint": "node-a.example.invalid:51820",
            "tunnel_cidr": "192.0.2.20/24",
            "interface_state": "up",
            "private_key": "SECRET_WG_PRIVATE",
            "peers": [{
                "public_key": full_peer_pub,
                "preshared_key": "SECRET_WG_PSK",
                "allowed_ips": "192.0.2.21/32"
            }]
        })
        .to_string(),
    )
    .expect("write wg json");

    let folio_catalog = FolioCatalog::with_canonical_manifests();
    let baseline_id = RoleId::new("baseline").expect("baseline");
    let unredacted_id = RoleId::new("mr-unredacted").expect("mr-unredacted");
    let super_id = RoleId::new("super-op").expect("super-op");

    let role_catalog = RoleCatalog::from_roles([
        RoleSpec::pinned_baseline(baseline_id.clone(), Some("Baseline"), "Baseline MR access")
            .expect("baseline"),
        RoleSpec::elective(
            unredacted_id.clone(),
            Some("MR Unredacted"),
            "Unredacted Model-Runner diagnostic paths",
            StepUpRequirement::None,
        )
        .expect("unredacted"),
        RoleSpec::timed(
            super_id.clone(),
            Some("Super Operator"),
            "Super operator via canonical_super_operator_folios",
            1800,
            300,
        )
        .expect("super"),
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
        .set_role_folios(
            unredacted_id.clone(),
            BTreeSet::from([FolioId::new("folio:mr:unredacted").expect("folio")]),
            &folio_catalog,
            &role_catalog,
        )
        .expect("unredacted folios");
    index
        .set_role_folios(
            super_id.clone(),
            BTreeSet::from(canonical_super_operator_folios()),
            &folio_catalog,
            &role_catalog,
        )
        .expect("super folios");

    let mut bundle =
        ModelRunnerAuthBundle::with_canonical_folios(role_catalog.clone(), index).expect("bundle");
    bundle.operators.insert(
        "baseline-user".to_owned(),
        RegisteredOperator::new(1, BTreeSet::new(), RoleLeases::default()),
    );
    bundle.operators.insert(
        "diag-user".to_owned(),
        RegisteredOperator::new(
            1,
            BTreeSet::from([unredacted_id.clone()]),
            RoleLeases {
                elective_roles: BTreeSet::from([unredacted_id]),
                ..RoleLeases::default()
            },
        ),
    );
    let now_ms = 1_700_000_000_000_u64;
    let super_principal = Principal::Authenticated {
        login: "super-user".to_owned(),
        passkey_count: 1,
        bound_roles: BTreeSet::from([super_id.clone()]),
    };
    let mut super_leases = RoleLeases::default();
    super_leases
        .activate_timed(&role_catalog, &super_principal, &super_id, now_ms, true)
        .expect("activate super");
    bundle.operators.insert(
        "super-user".to_owned(),
        RegisteredOperator::new(1, BTreeSet::from([super_id]), super_leases),
    );

    let clock = Arc::new(AtomicU64::new(now_ms + 1_000));
    let auth = ModelRunnerAuthPolicy::new(
        EdgeAuthConfig::with_proxy_secret("unit-secret").expect("edge"),
        bundle,
    )
    .expect("policy")
    .with_clock(AuthClock::Fixed(clock));

    let runtime = build_test_runtime();
    runtime
        .execute_admin(AdminCommand::RegisterModel {
            model_id: "gemma4-26b".to_owned(),
            weights_path: PathBuf::from("/var/lib/jero-runner/models/gemma4-26b.gguf"),
            cluster: "a100".to_owned(),
        })
        .expect("register gemma4");
    runtime.update_worker_health_with_pid("gemma4-26b", Some(9001), true, 1);

    let server = ProtocolServer::with_model_runner(
        ProtocolServerConfig::default(),
        runtime,
        ModelRunnerEndpointConfig {
            auth,
            connection: ModelRunnerConnectionConfig {
                wireguard_status_path: Some(wg_path.clone()),
                ..ModelRunnerConnectionConfig::default()
            },
            ..ModelRunnerEndpointConfig::default()
        },
    );

    // Baseline user receives redacted DTOs
    let (st_base, body_base) = extract_json_bytes(
        server
            .route_request(
                HttpRequest::new("GET", "/api/mr/v1/status", Vec::new())
                    .with_header("X-Proxy-Secret", "unit-secret")
                    .with_header("X-Forwarded-User", "baseline-user"),
            )
            .await,
    );
    assert_eq!(st_base, 200);
    assert!(!body_base.contains("/var/lib/jero-runner/models/gemma4-26b.gguf"));
    assert!(!body_base.contains("9001"));

    let (conn_base, conn_base_body) = extract_json_bytes(
        server
            .route_request(
                HttpRequest::new("GET", "/api/mr/v1/connection", Vec::new())
                    .with_header("X-Proxy-Secret", "unit-secret")
                    .with_header("X-Forwarded-User", "baseline-user"),
            )
            .await,
    );
    assert_eq!(conn_base, 200);
    assert!(!conn_base_body.contains(&wg_path.to_string_lossy().to_string()));
    assert!(!conn_base_body.contains(full_peer_pub));
    assert!(!conn_base_body.contains("SECRET_WG_PRIVATE"));
    assert!(!conn_base_body.contains("SECRET_WG_PSK"));

    // Both `mr:unredacted.read` (`diag-user`) and `system:unredacted.read` (`super-user`) see paths
    for user in ["diag-user", "super-user"] {
        let (st_diag, body_diag) = extract_json_bytes(
            server
                .route_request(
                    HttpRequest::new("GET", "/api/mr/v1/status", Vec::new())
                        .with_header("X-Proxy-Secret", "unit-secret")
                        .with_header("X-Forwarded-User", user),
                )
                .await,
        );
        assert_eq!(st_diag, 200);
        let parsed_st: ModelRunnerStatusResponse =
            serde_json::from_str(&body_diag).expect("parsed status");
        assert_eq!(
            parsed_st.models[0].weights_path.as_deref(),
            Some("/var/lib/jero-runner/models/gemma4-26b.gguf")
        );
        assert_eq!(parsed_st.models[0].pid, Some(9001));

        let (conn_diag, conn_diag_body) = extract_json_bytes(
            server
                .route_request(
                    HttpRequest::new("GET", "/api/mr/v1/connection", Vec::new())
                        .with_header("X-Proxy-Secret", "unit-secret")
                        .with_header("X-Forwarded-User", user),
                )
                .await,
        );
        assert_eq!(conn_diag, 200);
        assert!(!conn_diag_body.contains(full_peer_pub));
        assert!(!conn_diag_body.contains("SECRET_WG_PRIVATE"));
        assert!(!conn_diag_body.contains("SECRET_WG_PSK"));
        let parsed_conn: ModelRunnerConnectionResponse =
            serde_json::from_str(&conn_diag_body).expect("parsed conn");
        assert_eq!(parsed_conn.peers[0].public_key_prefix, "zZaAbBcC...");
        assert_eq!(
            parsed_conn.wireguard_status_path.as_deref(),
            Some(wg_path.to_string_lossy().as_ref())
        );
    }
}

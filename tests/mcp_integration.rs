//! End-to-end stdio integration tests for `jero-mcp` (`#203`, `#204`).
//!
//! Spawns the real `jero-mcp` binary against mock local HTTP and remote `rustls` mTLS HTTPS
//! OpenAI-compatible servers to verify protocol handshake, deterministic log compression,
//! `dual_host_split` routing, anti-thrashing guards, offline fallback, and token ledger accounting.

#![cfg(not(miri))]

use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use rcgen::{
    BasicConstraints, CertificateParams, DistinguishedName, DnType, IsCa, Issuer, KeyPair, SanType,
};
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::server::WebPkiClientVerifier;
use rustls::{RootCertStore, ServerConfig, ServerConnection, StreamOwned};
use serde_json::{Value, json};

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "jero_mcp_it_{label}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("mkdir");
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct MtlsMaterial {
    ca_path: PathBuf,
    client_cert: PathBuf,
    client_key: PathBuf,
    server_config: Arc<ServerConfig>,
}

fn generate_mtls(dir: &Path) -> MtlsMaterial {
    let mut ca_params = CertificateParams::default();
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    let mut ca_dn = DistinguishedName::new();
    ca_dn.push(DnType::CommonName, "Jero MCP Test CA");
    ca_params.distinguished_name = ca_dn;
    let ca_key = KeyPair::generate().expect("ca key");
    let ca_cert = ca_params.clone().self_signed(&ca_key).expect("ca cert");
    let ca_issuer = Issuer::new(ca_params, ca_key);

    let mut srv_params = CertificateParams::new(vec!["localhost".to_owned()]).expect("srv");
    srv_params
        .subject_alt_names
        .push(SanType::IpAddress("127.0.0.1".parse().expect("ip")));
    let srv_key = KeyPair::generate().expect("srv key");
    let srv_cert = srv_params
        .signed_by(&srv_key, &ca_issuer)
        .expect("srv sign");

    let cli_params = CertificateParams::new(vec!["mcp-client.local".to_owned()]).expect("cli");
    let cli_key = KeyPair::generate().expect("cli key");
    let cli_cert = cli_params
        .signed_by(&cli_key, &ca_issuer)
        .expect("cli sign");

    let ca_path = dir.join("ca.pem");
    let srv_cert_p = dir.join("server.pem");
    let srv_key_p = dir.join("server.key");
    let cli_cert_p = dir.join("client.pem");
    let cli_key_p = dir.join("client.key");

    std::fs::write(&ca_path, ca_cert.pem()).expect("write ca");
    std::fs::write(&srv_cert_p, srv_cert.pem()).expect("write srv cert");
    std::fs::write(&srv_key_p, srv_key.serialize_pem()).expect("write srv key");
    std::fs::write(&cli_cert_p, cli_cert.pem()).expect("write cli cert");
    std::fs::write(&cli_key_p, cli_key.serialize_pem()).expect("write cli key");

    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut roots = RootCertStore::empty();
    let ca_ders: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut BufReader::new(
        std::fs::File::open(&ca_path).expect("ca"),
    ))
    .collect::<Result<Vec<_>, _>>()
    .expect("parse ca");
    for c in ca_ders {
        roots.add(c).expect("add ca");
    }
    let verifier =
        WebPkiClientVerifier::builder_with_provider(Arc::new(roots), Arc::clone(&provider))
            .build()
            .expect("verifier");
    let srv_ders: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut BufReader::new(
        std::fs::File::open(&srv_cert_p).expect("srv cert"),
    ))
    .collect::<Result<Vec<_>, _>>()
    .expect("parse srv cert");
    let srv_key_der: PrivateKeyDer<'static> = rustls_pemfile::private_key(&mut BufReader::new(
        std::fs::File::open(&srv_key_p).expect("srv key"),
    ))
    .expect("parse srv key")
    .expect("key present");
    let server_config = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .expect("versions")
        .with_client_cert_verifier(verifier)
        .with_single_cert(srv_ders, srv_key_der)
        .expect("server cfg");

    MtlsMaterial {
        ca_path,
        client_cert: cli_cert_p,
        client_key: cli_key_p,
        server_config: Arc::new(server_config),
    }
}

fn handle_mock_openai<S: Read + Write>(mut stream: S, reply: &str) {
    let mut buf = [0_u8; 4096];
    let mut acc = Vec::new();
    let mut header_end = None;
    let mut content_len = 0_usize;
    loop {
        let Ok(n) = stream.read(&mut buf) else {
            return;
        };
        if n == 0 {
            break;
        }
        acc.extend_from_slice(&buf[..n]);
        if header_end.is_none()
            && let Some(pos) = acc.windows(4).position(|w| w == b"\r\n\r\n")
        {
            header_end = Some(pos + 4);
            let hdr = String::from_utf8_lossy(&acc[..pos]);
            for line in hdr.lines() {
                if let Some((k, v)) = line.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    content_len = v.trim().parse::<usize>().unwrap_or(0);
                }
            }
        }
        if let Some(end) = header_end
            && acc.len() >= end + content_len
        {
            break;
        }
    }
    let body = json!({
        "id": "mock-1",
        "object": "chat.completion",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": reply },
            "finish_reason": "stop"
        }]
    })
    .to_string();
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn spawn_mock_http(
    reply: &'static str,
) -> (
    String,
    Arc<AtomicUsize>,
    Arc<AtomicBool>,
    thread::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock http");
    listener.set_nonblocking(true).expect("nonblocking");
    let addr = listener.local_addr().expect("addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let hits_c = Arc::clone(&hits);
    let stop_c = Arc::clone(&stop);
    let handle = thread::spawn(move || {
        while !stop_c.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    hits_c.fetch_add(1, Ordering::Relaxed);
                    handle_mock_openai(stream, reply);
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });
    (format!("http://{addr}/v1"), hits, stop, handle)
}

fn spawn_mock_mtls_https(
    server_cfg: Arc<ServerConfig>,
    reply: &'static str,
) -> (
    String,
    Arc<AtomicUsize>,
    Arc<AtomicBool>,
    thread::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock https");
    listener.set_nonblocking(true).expect("nonblocking");
    let addr = listener.local_addr().expect("addr");
    let hits = Arc::new(AtomicUsize::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let hits_c = Arc::clone(&hits);
    let stop_c = Arc::clone(&stop);
    let handle = thread::spawn(move || {
        while !stop_c.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((tcp, _)) => {
                    let _ = tcp.set_nonblocking(false);
                    if let Ok(conn) = ServerConnection::new(Arc::clone(&server_cfg)) {
                        let stream = StreamOwned::new(conn, tcp);
                        hits_c.fetch_add(1, Ordering::Relaxed);
                        handle_mock_openai(stream, reply);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });
    (format!("https://{addr}/v1"), hits, stop, handle)
}

fn send_rpc(stdin: &mut impl Write, stdout: &mut BufReader<impl Read>, msg: &Value) -> Value {
    let line = format!("{msg}\n");
    stdin.write_all(line.as_bytes()).expect("write rpc");
    stdin.flush().expect("flush rpc");
    let mut resp = String::new();
    let n = stdout.read_line(&mut resp).expect("read rpc");
    assert!(n > 0, "jero-mcp closed stdout unexpectedly");
    serde_json::from_str(&resp).expect("valid rpc json")
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_jero_mcp_protocol_compression_dual_host_mtls_and_fallback() {
    let tmp = TempDir::new("dual");
    let mtls = generate_mtls(&tmp.0);
    let (local_url, local_hits, local_stop, local_srv) = spawn_mock_http("LOCAL_OK");
    let (remote_url, remote_hits, remote_stop, remote_srv) =
        spawn_mock_mtls_https(mtls.server_config, "REMOTE_MTLS_OK");

    let cfg = json!({
        "residency": {
            "policy": "dual_host_split",
            "max_local_resident_models": 1,
            "min_swap_interval_secs": 120,
            "min_free_ram_mib": 128,
            "idle_unload_secs": 600
        },
        "local_openai_url": local_url,
        "local_openai_model": "fast-local",
        "local_models": [
            {
                "alias": "fast",
                "model_path": "/nonexistent/fast.gguf",
                "pinned_default": true,
                "roles": ["log_triage", "fast_summary"]
            },
            {
                "alias": "coder",
                "model_path": "/nonexistent/coder.gguf",
                "pinned_default": false,
                "roles": ["code_explain"]
            }
        ],
        "remote_peer": {
            "hardware_label": "worker-riscv64",
            "roles": ["deep_reasoning", "pr_draft"],
            "connect_timeout_ms": 1000,
            "request_timeout_ms": 5000,
            "transport": {
                "kind": "open_ai_http",
                "url": remote_url,
                "model_id": "reasoner",
                "tls": {
                    "ca_path": mtls.ca_path,
                    "cert_path": mtls.client_cert,
                    "key_path": mtls.client_key,
                    "server_name": "localhost"
                }
            }
        }
    });
    let cfg_path = tmp.0.join("mcp.json");
    std::fs::write(&cfg_path, cfg.to_string()).expect("write cfg");

    let mut child = Command::new(env!("CARGO_BIN_EXE_jero-mcp"))
        .env("JERO_MCP_CONFIG", &cfg_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn jero-mcp");
    let mut stdin = child.stdin.take().expect("stdin");
    let mut stdout = BufReader::new(child.stdout.take().expect("stdout"));

    // 1. Handshake + tools/list + ping
    let init = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}),
    );
    assert_eq!(init["result"]["serverInfo"]["name"], "jero-mcp");
    stdin
        .write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n")
        .expect("notify");
    stdin.flush().expect("flush");
    let ping = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
    );
    assert!(ping["result"].is_object());
    let tools = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
    );
    let tool_list = tools["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tool_list.len(), 12);

    // 2. compress_log >= 75% reduction preserving errors & failing test
    let mut log = String::new();
    for i in 0..150 {
        let _ = writeln!(log, "   Compiling dep-{i} v0.1.0 (/workspace/dep-{i})");
    }
    for i in 0..150 {
        let _ = writeln!(log, "test suite::case_{i} ... ok");
    }
    log.push_str("error[E0308]: mismatched types\n  --> src/lib.rs:42:9\n");
    log.push_str("test suite::broken ... FAILED\n");
    log.push_str("test result: FAILED. 150 passed; 1 failed; 0 ignored\n");
    let comp = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": { "name": "compress_log", "arguments": { "text": log } }
        }),
    );
    let comp_text = comp["result"]["content"][0]["text"].as_str().expect("text");
    assert!(comp_text.contains("error[E0308]"));
    assert!(comp_text.contains("src/lib.rs:42:9"));
    assert!(comp_text.contains("suite::broken ... FAILED"));
    let pct_str = comp_text
        .split("reduction=")
        .nth(1)
        .and_then(|s| s.split('%').next())
        .expect("reduction pct");
    let pct: f64 = pct_str.parse().expect("f64 pct");
    assert!(pct >= 75.0, "expected >= 75% reduction, got {pct}%");

    // 3. grep_context
    let grep = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "grep_context",
                "arguments": { "text": "alpha\nbeta\ntarget_line\ndelta\nepsilon\n", "pattern": "target_line", "context_lines": 1 }
            }
        }),
    );
    let grep_text = grep["result"]["content"][0]["text"]
        .as_str()
        .expect("grep text");
    assert!(
        grep_text.contains("2- beta")
            && grep_text.contains("3: target_line")
            && grep_text.contains("4- delta")
    );

    // 4. dual_host_split routing: log_triage -> local, code_explain -> pinned local (thrash_prevented++), deep_reasoning -> mTLS remote
    let r_local = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": { "name": "local_assist", "arguments": { "task_kind": "log_triage", "instruction": "Triage", "text": log } }
        }),
    );
    assert!(
        r_local["result"]["content"][0]["text"]
            .as_str()
            .expect("t")
            .contains("LOCAL_OK")
    );
    assert_eq!(local_hits.load(Ordering::Relaxed), 1);

    let r_code = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": { "name": "local_assist", "arguments": { "task_kind": "code_explain", "instruction": "Explain", "text": "fn a(){}" } }
        }),
    );
    assert!(
        r_code["result"]["content"][0]["text"]
            .as_str()
            .expect("t")
            .contains("LOCAL_OK")
    );

    let r_remote = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": { "name": "local_assist", "arguments": { "task_kind": "deep_reasoning", "instruction": "Audit architecture", "text": "design notes" } }
        }),
    );
    let r_remote_txt = r_remote["result"]["content"][0]["text"]
        .as_str()
        .expect("t");
    assert!(
        r_remote_txt.contains("REMOTE_MTLS_OK"),
        "got: {r_remote_txt}"
    );
    assert_eq!(remote_hits.load(Ordering::Relaxed), 1);

    // 5. Graceful fallback when remote peer stops
    remote_stop.store(true, Ordering::Relaxed);
    let _ = remote_srv.join();
    let r_fb = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": { "name": "local_assist", "arguments": { "task_kind": "deep_reasoning", "instruction": "Audit again", "text": "design notes" } }
        }),
    );
    let fb_txt = r_fb["result"]["content"][0]["text"].as_str().expect("t");
    assert!(
        fb_txt.contains("LOCAL_OK") && fb_txt.contains("fallback=true"),
        "got: {fb_txt}"
    );

    // 6. fleet_status reports zero swaps, thrash_prevented >= 1, and est_saved_tokens > 0
    let status = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": { "name": "fleet_status", "arguments": { "probe_remote": false } }
        }),
    );
    let snap: Value = serde_json::from_str(
        status["result"]["content"][0]["text"]
            .as_str()
            .expect("json"),
    )
    .expect("status json");
    assert_eq!(snap["counters"]["model_swaps"], 0);
    assert!(snap["counters"]["thrash_prevented"].as_u64().unwrap_or(0) >= 1);
    assert_eq!(snap["counters"]["remote_fallbacks"], 1);
    assert!(
        snap["token_ledger"]["est_saved_tokens"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );
    assert!(snap.get("active_locals").is_some());
    assert!(snap.get("local_avg_latency_ms").is_some());
    assert!(snap.get("remote_avg_latency_ms").is_some());

    // 7. Instruction-only local_assist records non-zero input_bytes
    let inst_only = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": { "name": "local_assist", "arguments": { "task_kind": "fast_summary", "instruction": "Summarize platform invariants concisely." } }
        }),
    );
    let inst_txt = inst_only["result"]["content"][0]["text"]
        .as_str()
        .expect("inst txt");
    assert!(
        !inst_txt.contains("input_bytes=0"),
        "expected non-zero input_bytes for instruction-only call: {inst_txt}"
    );

    // 8. Directory grep_context with file_ext filter
    let grep_dir = tmp.0.join("src_tree");
    std::fs::create_dir_all(&grep_dir).expect("mkdir src_tree");
    std::fs::write(grep_dir.join("keep.rs"), "pub fn unique_mcp_marker() {}\n").expect("write rs");
    std::fs::write(grep_dir.join("skip.md"), "unique_mcp_marker in md\n").expect("write md");
    let gd = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "grep_context",
                "arguments": { "path": grep_dir, "pattern": "unique_mcp_marker", "file_ext": "rs", "context_lines": 0 }
            }
        }),
    );
    let gd_txt = gd["result"]["content"][0]["text"].as_str().expect("gd txt");
    assert!(gd_txt.contains("keep.rs:1: pub fn unique_mcp_marker() {}"));
    assert!(!gd_txt.contains("skip.md"));

    // 9. nextest + Miri + compiler help hint compression
    let nx_log = "    PASS [   0.01s] demo::ok_1\n    FAIL [   0.02s] demo::bad_1\nerror[E0308]: mismatched types\n  --> src/lib.rs:9:5\n  = help: convert to `usize`\n  Summary [   0.10s] 2 tests run: 1 passed, 1 failed\n";
    let nx_res = send_rpc(
        &mut stdin,
        &mut stdout,
        &json!({
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": { "name": "compress_log", "arguments": { "text": nx_log } }
        }),
    );
    let nx_txt = nx_res["result"]["content"][0]["text"]
        .as_str()
        .expect("nx txt");
    assert!(nx_txt.contains("demo::bad_1"));
    assert!(nx_txt.contains("convert to `usize`"));

    drop(stdin);
    let st = child.wait().expect("wait jero-mcp");
    assert!(st.success(), "jero-mcp exited {st}");
    local_stop.store(true, Ordering::Relaxed);
    let _ = local_srv.join();
}

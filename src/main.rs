// SPDX-License-Identifier: AGPL-3.0-only
//! `jero-manager` daemon binary.
//!
//! Control plane and IPC daemon for the `SpacemiT` K3 AI platform, hosting
//! OpenAI-compatible and Claude-compatible HTTP endpoints (/v1/chat/completions, /v1/models, /v1/messages).

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::net::TcpListener;

use jero_core::affinity::{ControlPlaneCapacityConfig, ResolvedControlCapacity};
use jero_manager::domain::{CgroupV2DomainController, DomainEnforcementMode};
use jero_manager::protocol::{
    ENV_MANAGER_TLS_CA, ENV_MANAGER_TLS_CERT, ENV_MANAGER_TLS_KEY, ENV_MTLS_CA, ENV_MTLS_CERT,
    ENV_MTLS_KEY, ModelRunnerEndpointConfig, MtlsListenerConfig, ProtocolServer,
    ProtocolServerConfig, build_mtls_acceptor,
};
use jero_manager::runtime::{AdminCommand, ControlPlaneRuntime};
use mu_ci_isolation::{DaemonSandboxSpec, MAX_K3_MEMLOCK_KB, apply_daemon_self_sandbox};

const ENV_ENFORCE_LANDLOCK: &str = "JERO_MANAGER_ENFORCE_LANDLOCK";

fn resolve_enforce_landlock() -> bool {
    match std::env::var(ENV_ENFORCE_LANDLOCK) {
        Ok(val) => !matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        Err(_) => cfg!(target_os = "linux"),
    }
}

fn bounded_memlock_limit_kb(ceiling_kb: u64) -> u64 {
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        let mut rlim = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: `getrlimit` writes to a valid stack-allocated `libc::rlimit`.
        let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &raw mut rlim) };
        if rc == 0 && rlim.rlim_max != libc::RLIM_INFINITY {
            let hard_kb = rlim.rlim_max / 1024;
            if hard_kb > 0 {
                return ceiling_kb.min(hard_kb);
            }
        }
    }
    ceiling_kb
}

fn push_normalized_parent(paths: &mut Vec<PathBuf>, candidate: &Path) {
    let abs = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(candidate)
    } else {
        return;
    };
    if let Some(parent) = abs.parent()
        && !parent.as_os_str().is_empty()
        && !paths.iter().any(|p| p == parent)
    {
        paths.push(parent.to_path_buf());
    }
}

fn build_daemon_sandbox_spec(
    delegated_cgroup_path: &Path,
    mtls_cfg: Option<&MtlsListenerConfig>,
) -> DaemonSandboxSpec {
    let mut read_paths = vec![
        PathBuf::from("/usr"),
        PathBuf::from("/bin"),
        PathBuf::from("/lib"),
        PathBuf::from("/lib64"),
        PathBuf::from("/etc"),
        PathBuf::from("/proc"),
        PathBuf::from("/sys/devices/system/cpu"),
        PathBuf::from("/dev/null"),
        PathBuf::from("/dev/urandom"),
        PathBuf::from("/models"),
        PathBuf::from("/var/lib/k3-store"),
        PathBuf::from("/var/lib/jero-runner"),
        PathBuf::from("/etc/jero-runner/tls"),
    ];

    if let Some(cfg) = mtls_cfg {
        push_normalized_parent(&mut read_paths, &cfg.ca_cert_path);
        push_normalized_parent(&mut read_paths, &cfg.server_cert_path);
        push_normalized_parent(&mut read_paths, &cfg.server_key_path);
    }
    for env_key in [
        ENV_MANAGER_TLS_CA,
        ENV_MANAGER_TLS_CERT,
        ENV_MANAGER_TLS_KEY,
        ENV_MTLS_CA,
        ENV_MTLS_CERT,
        ENV_MTLS_KEY,
    ] {
        if let Ok(val) = std::env::var(env_key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                push_normalized_parent(&mut read_paths, Path::new(trimmed));
            }
        }
    }

    let mut write_paths = vec![
        PathBuf::from("/run/jero-runner"),
        PathBuf::from("/run/k3"),
        PathBuf::from("/tmp"),
        PathBuf::from("/proc/set_ai_thread"),
    ];
    let tmp = std::env::temp_dir();
    if tmp.is_absolute() && !write_paths.iter().any(|p| p == &tmp) {
        write_paths.push(tmp);
    }
    if delegated_cgroup_path.is_absolute() {
        write_paths.push(delegated_cgroup_path.to_path_buf());
    } else {
        write_paths.push(PathBuf::from("/sys/fs/cgroup"));
    }

    let mut exec_paths = vec![
        PathBuf::from("/usr/local/bin"),
        PathBuf::from("/usr/bin"),
        PathBuf::from("/bin"),
        PathBuf::from("/lib"),
        PathBuf::from("/lib64"),
    ];
    for bin_env in ["JERO_ENGINE_BIN", "JERO_WORKER_BIN", "K3_WORKER_BIN"] {
        if let Ok(val) = std::env::var(bin_env) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                push_normalized_parent(&mut exec_paths, Path::new(trimmed));
            }
        }
    }

    DaemonSandboxSpec {
        service_name: "jero-manager".to_owned(),
        memlock_limit_kb: bounded_memlock_limit_kb(MAX_K3_MEMLOCK_KB),
        enforce_landlock: resolve_enforce_landlock(),
        set_no_new_privs: true,
        require_selinux: false,
        require_apparmor: false,
        read_paths,
        write_paths,
        exec_paths,
        bind_tcp_ports: Vec::new(),
        connect_tcp_ports: Vec::new(),
        scope_abstract_unix: false,
        scope_signal: false,
    }
}

fn resolve_bind_addr() -> SocketAddr {
    // 1. Check JERO_MANAGER_BIND (e.g. "127.0.0.1:8080" or "8080")
    if let Ok(bind) = std::env::var("JERO_MANAGER_BIND") {
        if let Ok(addr) = bind.parse::<SocketAddr>() {
            return addr;
        }
        if let Ok(port) = bind.parse::<u16>() {
            return SocketAddr::from(([127, 0, 0, 1], port));
        }
    }
    // 2. Check PORT (e.g. "8080")
    if let Ok(port_str) = std::env::var("PORT")
        && let Ok(port) = port_str.parse::<u16>()
    {
        return SocketAddr::from(([127, 0, 0, 1], port));
    }
    // 3. Default to 127.0.0.1:8080
    SocketAddr::from(([127, 0, 0, 1], 8080))
}

async fn accept_mtls_or_pending(
    listener: Option<&TcpListener>,
) -> std::io::Result<(tokio::net::TcpStream, SocketAddr)> {
    match listener {
        Some(l) => l.accept().await,
        None => std::future::pending().await,
    }
}

fn place_control_plane_domain(
    controller: &CgroupV2DomainController,
    capacity: &ResolvedControlCapacity,
) -> Result<(), jero_manager::error::ManagerError> {
    match controller.place_control_plane(0, capacity) {
        Ok(outcome) => {
            eprintln!("jero-manager control domain placement: {:?}", outcome.mode);
            Ok(())
        }
        Err(err) if controller.enforcement_mode().is_strict() => {
            eprintln!("jero-manager strict control domain placement failed: {err}");
            Err(err)
        }
        Err(err) => {
            eprintln!("jero-manager control domain placement warning: {err}");
            Ok(())
        }
    }
}

fn print_usage() {
    println!(
        "Usage: jero-manager [OPTIONS]\n\n\
         Control plane and IPC daemon for the SpacemiT K3 AI platform.\n\n\
         Options:\n  \
           -h, --help      Display this help message\n  \
           -V, --version   Display version information"
    );
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "-V" | "--version" => {
                println!("jero-manager {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            _ => {}
        }
    }
    let bind_addr = resolve_bind_addr();

    // Initialize control plane capacity and runtime
    let capacity = ControlPlaneCapacityConfig::default().resolve_default()?;
    let enforcement_mode = DomainEnforcementMode::from_env_or(DomainEnforcementMode::Strict);
    let domain_controller =
        CgroupV2DomainController::default_slice().with_enforcement_mode(enforcement_mode);
    place_control_plane_domain(&domain_controller, &capacity)?;

    let runtime = Arc::new(ControlPlaneRuntime::new(capacity)?);

    // Register canonical default model ("jero") for OpenAI adapter resolution
    let _ = runtime.execute_admin(AdminCommand::RegisterModel {
        model_id: "jero".to_owned(),
        weights_path: PathBuf::from("/models/jero.gguf"),
        cluster: "x100".to_owned(),
    });

    if let Ok(extra_model) = std::env::var("JERO_MODEL_NAME") {
        let trimmed = extra_model.trim();
        if !trimmed.is_empty() && trimmed != "jero" {
            let _ = runtime.execute_admin(AdminCommand::RegisterModel {
                model_id: trimmed.to_owned(),
                weights_path: PathBuf::from("/models/custom.gguf"),
                cluster: "x100".to_owned(),
            });
        }
    }

    let config = ProtocolServerConfig {
        listen_addr: Some(bind_addr),
        ..Default::default()
    };

    let server =
        ProtocolServer::with_model_runner(config, runtime, ModelRunnerEndpointConfig::from_env());
    let listener = TcpListener::bind(bind_addr).await?;
    eprintln!("jero-manager daemon listening on http://{bind_addr}");

    let mtls_cfg = MtlsListenerConfig::from_env()?;
    let mtls_listener_and_acceptor = if let Some(ref cfg) = mtls_cfg {
        let acceptor = build_mtls_acceptor(cfg)?;
        let mtls_listener = TcpListener::bind(cfg.bind_addr).await?;
        eprintln!(
            "jero-manager daemon mTLS listening on https://{}",
            cfg.bind_addr
        );
        Some((mtls_listener, acceptor))
    } else {
        None
    };

    // Apply startup Landlock self-sandbox & bounded RLIMIT_MEMLOCK after runtime init and listener bind
    let sandbox_spec = build_daemon_sandbox_spec(domain_controller.base_path(), mtls_cfg.as_ref());
    let sandbox_report = apply_daemon_self_sandbox(&sandbox_spec)?;
    eprintln!(
        "jero-manager self-sandbox active: memlock_bytes={}, no_new_privs={}, landlock={:?}",
        sandbox_report.memlock_bytes, sandbox_report.no_new_privs, sandbox_report.landlock
    );

    let (mtls_listener, mtls_acceptor) = match mtls_listener_and_acceptor {
        Some((l, a)) => (Some(l), Some(a)),
        None => (None, None),
    };

    loop {
        tokio::select! {
            accept_res = listener.accept() => {
                let (stream, peer_addr) = accept_res?;
                let srv = server.clone();
                tokio::spawn(async move {
                    let _ = srv
                        .handle_connection_with_peer(stream, Some(peer_addr.ip()))
                        .await;
                });
            }
            mtls_res = accept_mtls_or_pending(mtls_listener.as_ref()) => {
                let (stream, peer_addr) = mtls_res?;
                if let Some(ref acc) = mtls_acceptor {
                    let srv = server.clone();
                    let acceptor = acc.clone();
                    tokio::spawn(async move {
                        let _ = srv.handle_mtls_stream(stream, peer_addr, &acceptor).await;
                    });
                }
            }
            _ = tokio::signal::ctrl_c() => {
                eprintln!("jero-manager received shutdown signal, terminating.");
                break;
            }
        }
    }

    Ok(())
}

//! `jero-mcp`: stdio Model Context Protocol (MCP) server for local log compression and
//! anti-thrashing multi-host inference routing across heterogeneous Jero nodes.

use std::io;
use std::process::ExitCode;

use jero_manager::mcp::{FleetRouter, McpRouterConfig, run_stdio_server};

fn main() -> ExitCode {
    if let Some(arg) = std::env::args().nth(1) {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "jero-mcp {}\nStdio MCP server exposing compress_log, grep_context, summarize, local_assist, and fleet_status.\n\nEnvironment variables:\n  JERO_MCP_CONFIG            JSON configuration path\n  JERO_MCP_ENGINE_BIN        Path to jero-engine executable\n  JERO_MCP_MODEL             Local GGUF model path shortcut\n  JERO_MCP_CLUSTER           Local cluster label (default: auto)\n  JERO_MCP_REMOTE_URL        Remote OpenAI-compatible HTTP/HTTPS base URL\n  JERO_MCP_RESIDENCY_POLICY  dual_host_split | single_pinned | bounded_lru",
                    env!("CARGO_PKG_VERSION")
                );
                return ExitCode::SUCCESS;
            }
            "-V" | "--version" => {
                println!("jero-mcp {}", env!("CARGO_PKG_VERSION"));
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("[jero-mcp error] unknown argument `{other}` (use --help)");
                return ExitCode::from(2);
            }
        }
    }

    let config = match McpRouterConfig::from_env() {
        Ok(cfg) => cfg,
        Err(e) => {
            eprintln!("[jero-mcp error] {e}");
            return ExitCode::from(2);
        }
    };
    let mut router = FleetRouter::new(config);
    let stdin = io::stdin();
    let stdout = io::stdout();
    if let Err(e) = run_stdio_server(&mut router, stdin.lock(), stdout.lock()) {
        eprintln!("[jero-mcp error] stdio loop failed: {e}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}

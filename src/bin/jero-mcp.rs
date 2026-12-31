//! `jero-mcp`: stdio Model Context Protocol (MCP) server and Antigravity lifecycle hook CLI for
//! local log compression, multimodal/CAD/speech/research/decision factory tools, and
//! anti-thrashing multi-host inference routing across heterogeneous Jero nodes.

use std::io;
use std::process::ExitCode;

use jero_manager::mcp::{FleetRouter, McpRouterConfig, run_hook_cli, run_stdio_server};

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    if let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "jero-mcp {}\nStdio MCP server exposing 8 verified factory tools:\n  compress_log, grep_context, summarize, local_assist,\n  plan_tasks, cad_openscad, engine_run, fleet_status\n\nSubcommands:\n  hook <session-start|pre-invocation|pre-tool-use|post-tool-use|stop>\n\nEnvironment variables:\n  JERO_MCP_CONFIG            JSON configuration path (auto-discovers ~/.config/jero-mcp/config.json)\n  JERO_MCP_NO_DEFAULT_CONFIG Disable default config auto-discovery when set\n  JERO_MCP_ENGINE_BIN        Path to jero-engine executable\n  JERO_MCP_MODEL             Local GGUF model path shortcut\n  JERO_MCP_CLUSTER           Local cluster label (default: auto)\n  JERO_MCP_REMOTE_URL        Remote OpenAI-compatible HTTP/HTTPS base URL\n  JERO_MCP_RESIDENCY_POLICY  dual_host_split | single_pinned | bounded_lru\n  JERO_FACTORY_OUTPUT_DIR    Artifact output directory override (falls back to PLUGIN_DATA)",
                    env!("CARGO_PKG_VERSION")
                );
                return ExitCode::SUCCESS;
            }
            "-V" | "--version" => {
                println!("jero-mcp {}", env!("CARGO_PKG_VERSION"));
                return ExitCode::SUCCESS;
            }
            "hook" => {
                let event = args.next().unwrap_or_default();
                let stdin = io::stdin();
                let stdout = io::stdout();
                let code = run_hook_cli(&event, stdin.lock(), stdout.lock());
                return ExitCode::from(u8::try_from(code.max(0)).unwrap_or(0));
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

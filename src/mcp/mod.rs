//! Deterministic text-digestion primitives and multi-host task router backing the `jero-mcp`
//! Model Context Protocol server (`#200`–`#204`).
//!
//! [`compress::compress_log`] and [`grep::grep_context`] never invoke a model. [`router::FleetRouter`]
//! coordinates warm local `jero-engine` execution and optional remote OpenAI/RPC peers under
//! anti-thrashing residency policies. Every result carries a [`TokenStats`] estimate so callers can
//! track context-window token savings.

pub mod compress;
pub mod grep;
pub mod input;
pub mod router;
pub mod server;
pub mod tokens;

pub use compress::{CompressOptions, CompressedLog, LogHint, compress_log, looks_like_log};
pub use grep::{GrepOptions, GrepResult, grep_context, grep_directory};
pub use input::{InputError, MAX_INPUT_BYTES, load_input};
pub use router::{
    AssistOutcome, AssistRequest, DistributedPipelineProfile, FleetRouter, LocalModelProfile,
    McpRouterConfig, RemotePeerConfig, RemoteTransport, ResidencyConfig, ResidencyPolicy,
    RouterCounters, TaskKind, TlsClientPaths, known_task_kinds,
};
pub use server::{handle_jsonrpc, run_stdio_server};
pub use tokens::{TokenLedger, TokenStats, estimate_tokens};

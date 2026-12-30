//! Stdio JSON-RPC 2.0 Model Context Protocol (MCP) server for `jero-mcp` (`#200`).
//!
//! Supports both newline-delimited JSON-RPC (default MCP stdio framing) and `Content-Length:`
//! header framing, auto-detected per incoming message.

use std::io::{BufRead, Write};

use serde_json::{Value, json};

use crate::mcp::compress::{CompressOptions, LogHint, compress_log};
use crate::mcp::grep::{GrepOptions, grep_context, grep_directory};
use crate::mcp::input::{load_input, load_input_with_range};
use crate::mcp::router::{AssistRequest, FleetRouter, TaskKind};

const DEFAULT_PROTOCOL_VERSION: &str = "2025-03-26";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Framing {
    Newline,
    ContentLength,
}

/// Runs the blocking stdio JSON-RPC loop until EOF on `reader`.
///
/// # Errors
/// Returns an `std::io::Error` only if writing a response frame to `writer` fails.
pub fn run_stdio_server<R: BufRead, W: Write>(
    router: &mut FleetRouter,
    mut reader: R,
    mut writer: W,
) -> std::io::Result<()> {
    let mut detected_framing: Option<Framing> = None;
    while let Some((raw, framing)) = read_message(&mut reader, detected_framing)? {
        detected_framing.get_or_insert(framing);
        if raw.trim().is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("parse error: {e}") }
                });
                write_message(&mut writer, &err, framing)?;
                continue;
            }
        };
        if let Some(reply) = handle_jsonrpc(router, &msg) {
            write_message(&mut writer, &reply, framing)?;
        }
    }
    Ok(())
}

/// Dispatches a single parsed JSON-RPC 2.0 request or notification.
#[must_use]
pub fn handle_jsonrpc(router: &mut FleetRouter, msg: &Value) -> Option<Value> {
    let id = msg.get("id").cloned();
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let params = msg.get("params").unwrap_or(&Value::Null);

    // Notifications carry no `id` and never emit a response frame.
    let id = id?;

    let result = match method {
        "initialize" => Ok(handle_initialize(params)),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tool_definitions() })),
        "tools/call" => Ok(handle_tool_call(router, params)),
        other => Err((-32601_i64, format!("method not found: {other}"))),
    };

    Some(match result {
        Ok(res) => json!({ "jsonrpc": "2.0", "id": id, "result": res }),
        Err((code, message)) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": code, "message": message }
        }),
    })
}

fn handle_initialize(params: &Value) -> Value {
    let client_ver = params.get("protocolVersion").and_then(Value::as_str);
    let negotiated = match client_ver {
        Some("2024-11-05" | "2025-03-26") => client_ver.unwrap_or(DEFAULT_PROTOCOL_VERSION),
        _ => DEFAULT_PROTOCOL_VERSION,
    };
    json!({
        "protocolVersion": negotiated,
        "capabilities": {
            "tools": { "listChanged": false }
        },
        "serverInfo": {
            "name": "jero-mcp",
            "version": env!("CARGO_PKG_VERSION")
        }
    })
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "compress_log",
            "description": "Deterministically compress cargo build, clippy, test, or CI logs (0 ms, no model call), preserving error codes, file:line spans, failing tests, and summary lines while reducing token consumption by 75-95%.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Path to log file (mutually exclusive with text)." },
                    "text": { "type": "string", "description": "Inline log text (mutually exclusive with path)." },
                    "hint": { "type": "string", "enum": ["auto", "cargo", "test", "clippy", "ci", "generic"], "description": "Optional log format hint." },
                    "max_lines": { "type": "integer", "minimum": 16, "maximum": 1000, "description": "Maximum lines emitted." }
                }
            }
        },
        {
            "name": "grep_context",
            "description": "Extract bounded context windows matching a literal or `|`-alternated pattern (supports `^`/`$` anchors) from a large file, directory tree, or inline text without loading the whole file into cloud context.",
            "inputSchema": {
                "type": "object",
                "required": ["pattern"],
                "properties": {
                    "path": { "type": "string", "description": "Path to file or directory (mutually exclusive with text)." },
                    "text": { "type": "string", "description": "Inline text (mutually exclusive with path)." },
                    "pattern": { "type": "string", "description": "Literal substring or `|`-separated alternatives." },
                    "file_ext": { "type": "string", "description": "Optional comma-separated file extension filter when path is a directory (e.g. `rs,toml`)." },
                    "context_lines": { "type": "integer", "minimum": 0, "maximum": 10, "description": "Context lines before and after each match." },
                    "max_matches": { "type": "integer", "minimum": 1, "maximum": 200, "description": "Maximum matched lines expanded." },
                    "case_insensitive": { "type": "boolean", "description": "ASCII case-insensitive matching." }
                }
            }
        },
        {
            "name": "summarize",
            "description": "Summarize logs, docs, or code locally using the active Jero fleet (automatically log-compressing build/CI inputs and map-reducing long inputs).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Path to input file (may be combined with text)." },
                    "text": { "type": "string", "description": "Inline input text (may be combined with path)." },
                    "start_line": { "type": "integer", "minimum": 1, "description": "Optional 1-indexed inclusive start line when reading path/text." },
                    "end_line": { "type": "integer", "minimum": 1, "description": "Optional 1-indexed inclusive end line when reading path/text." },
                    "model": { "type": "string", "description": "Optional local model alias or filename stem override." },
                    "enable_thinking": { "type": "boolean", "description": "Optional thinking-mode override for supported templates." },
                    "focus": { "type": "string", "description": "Optional focus question or summary goal." },
                    "max_tokens": { "type": "integer", "minimum": 16, "maximum": 2048, "description": "Maximum summary tokens." }
                }
            }
        },
        {
            "name": "local_assist",
            "description": "Route a scoped coding, triage, drafting, or reasoning subtask to the best resident model across the local Apple Silicon and remote riscv64 Jero hosts under anti-thrashing residency rules.",
            "inputSchema": {
                "type": "object",
                "required": ["instruction"],
                "properties": {
                    "task_kind": {
                        "type": "string",
                        "enum": ["auto", "log_triage", "fast_summary", "code_explain", "code_review", "pr_draft", "deep_reasoning", "distributed_pipeline"],
                        "description": "Task class guiding host/model selection."
                    },
                    "instruction": { "type": "string", "description": "Concise task instruction." },
                    "path": { "type": "string", "description": "Optional file path providing context (may be combined with text)." },
                    "text": { "type": "string", "description": "Optional inline text providing context (may be combined with path)." },
                    "start_line": { "type": "integer", "minimum": 1, "description": "Optional 1-indexed inclusive start line when reading path/text." },
                    "end_line": { "type": "integer", "minimum": 1, "description": "Optional 1-indexed inclusive end line when reading path/text." },
                    "model": { "type": "string", "description": "Optional local model alias or filename stem override." },
                    "enable_thinking": { "type": "boolean", "description": "Optional thinking-mode override (defaults true for deep_reasoning, false otherwise)." },
                    "prefer_host": { "type": "string", "enum": ["auto", "local", "remote", "distributed"], "description": "Optional host override." },
                    "max_tokens": { "type": "integer", "minimum": 16, "maximum": 2048, "description": "Maximum generated tokens." }
                }
            }
        },
        {
            "name": "fleet_status",
            "description": "Inspect active residency policy, resident local model PID/uptime, available RAM, remote peer reachability, warm bridge status, swap/anti-thrash counters, and cumulative token savings.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "probe_remote": { "type": "boolean", "description": "Actively probe remote TCP reachability when true." },
                    "warmup": { "type": "boolean", "description": "Pre-warm the pinned default local model worker when true." }
                }
            }
        }
    ])
}

fn handle_tool_call(router: &mut FleetRouter, params: &Value) -> Value {
    let name = params.get("name").and_then(Value::as_str).unwrap_or("");
    let args = params.get("arguments").unwrap_or(&Value::Null);

    match name {
        "compress_log" => call_compress_log(router, args),
        "grep_context" => call_grep_context(router, args),
        "summarize" => call_summarize(router, args),
        "local_assist" => call_local_assist(router, args),
        "fleet_status" => {
            let probe = args
                .get("probe_remote")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let warmup = args.get("warmup").and_then(Value::as_bool).unwrap_or(false);
            let snapshot = router.fleet_status_with_warmup(probe, warmup);
            tool_ok(
                &serde_json::to_string_pretty(&snapshot).unwrap_or_else(|_| snapshot.to_string()),
            )
        }
        other => tool_err(&format!("unknown tool `{other}`")),
    }
}

fn call_compress_log(router: &mut FleetRouter, args: &Value) -> Value {
    let input = match resolve_arg_input(args) {
        Ok(s) => s,
        Err(e) => return tool_err(&e),
    };
    let hint = LogHint::parse(args.get("hint").and_then(Value::as_str));
    let max_lines = args
        .get("max_lines")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(120);
    let res = compress_log(&input, CompressOptions { hint, max_lines });
    router.record_tool_stats("compress_log", res.stats);
    let text = format!(
        "{}\n\ngroups={} failed_tests={}\n{}",
        res.text.trim_end(),
        res.diagnostic_groups,
        res.failed_tests,
        res.stats
    );
    tool_ok(&text)
}

fn call_grep_context(router: &mut FleetRouter, args: &Value) -> Value {
    let pattern = args
        .get("pattern")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let context_lines = args
        .get("context_lines")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(2);
    let max_matches = args
        .get("max_matches")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(30);
    let case_insensitive = args
        .get("case_insensitive")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let file_ext = args.get("file_ext").and_then(Value::as_str);
    let opts = GrepOptions {
        pattern,
        context_lines,
        max_matches,
        case_insensitive,
    };

    let path_arg = args
        .get("path")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty());
    let has_text = args.get("text").is_some();
    let res = if let Some(p) = path_arg
        && !has_text
        && std::path::Path::new(p).is_dir()
    {
        match grep_directory(std::path::Path::new(p), &opts, file_ext) {
            Ok(r) => r,
            Err(e) => return tool_err(&e.to_string()),
        }
    } else {
        let input = match resolve_arg_input(args) {
            Ok(s) => s,
            Err(e) => return tool_err(&e),
        };
        grep_context(&input, &opts)
    };
    router.record_tool_stats("grep_context", res.stats);
    let text = format!(
        "{}\n\nmatches={}\n{}",
        res.text.trim_end(),
        res.matches,
        res.stats
    );
    tool_ok(&text)
}

fn call_summarize(router: &mut FleetRouter, args: &Value) -> Value {
    let input = match resolve_arg_input_with_range(args) {
        Ok(s) => s,
        Err(e) => return tool_err(&e),
    };
    let focus = args
        .get("focus")
        .and_then(Value::as_str)
        .unwrap_or("Summarize the key points, errors, and actionable details.");
    let model = args.get("model").and_then(Value::as_str);
    let enable_thinking = args.get("enable_thinking").and_then(Value::as_bool);
    let max_tokens = args
        .get("max_tokens")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(256);
    match router.assist(
        "summarize",
        &AssistRequest {
            task_kind: TaskKind::FastSummary,
            instruction: focus,
            input: &input,
            prefer_host: None,
            model,
            enable_thinking,
            max_tokens,
        },
    ) {
        Ok(out) => tool_ok(&format!(
            "{}\n\nbackend={} task_kind={} precompressed={} chunks={} fallback={} latency_ms={:.1}\n{}",
            out.text.trim(),
            out.backend,
            out.task_kind.as_str(),
            out.precompressed,
            out.chunks_processed,
            out.fell_back_to_local,
            out.latency_ms,
            out.stats
        )),
        Err(e) => tool_err(&e),
    }
}

fn call_local_assist(router: &mut FleetRouter, args: &Value) -> Value {
    let Some(instruction) = args
        .get("instruction")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    else {
        return tool_err("`instruction` is required and cannot be empty");
    };
    let has_source = args.get("path").is_some() || args.get("text").is_some();
    let input = if has_source {
        match resolve_arg_input_with_range(args) {
            Ok(s) => s,
            Err(e) => return tool_err(&e),
        }
    } else {
        String::new()
    };
    let task_kind = TaskKind::parse(args.get("task_kind").and_then(Value::as_str));
    let prefer_host = args.get("prefer_host").and_then(Value::as_str);
    let model = args.get("model").and_then(Value::as_str);
    let enable_thinking = args.get("enable_thinking").and_then(Value::as_bool);
    let max_tokens = args
        .get("max_tokens")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(0);
    match router.assist(
        "local_assist",
        &AssistRequest {
            task_kind,
            instruction,
            input: &input,
            prefer_host,
            model,
            enable_thinking,
            max_tokens,
        },
    ) {
        Ok(out) => tool_ok(&format!(
            "{}\n\nbackend={} task_kind={} precompressed={} chunks={} fallback={} latency_ms={:.1}\n{}",
            out.text.trim(),
            out.backend,
            out.task_kind.as_str(),
            out.precompressed,
            out.chunks_processed,
            out.fell_back_to_local,
            out.latency_ms,
            out.stats
        )),
        Err(e) => tool_err(&e),
    }
}

fn resolve_arg_input(args: &Value) -> Result<String, String> {
    let path = args.get("path").and_then(Value::as_str);
    let text = args.get("text").and_then(Value::as_str);
    load_input(path, text).map_err(|e| e.to_string())
}

fn resolve_arg_input_with_range(args: &Value) -> Result<String, String> {
    let path = args.get("path").and_then(Value::as_str);
    let text = args.get("text").and_then(Value::as_str);
    let start_line = args
        .get("start_line")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    let end_line = args
        .get("end_line")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    load_input_with_range(path, text, start_line, end_line).map_err(|e| e.to_string())
}

fn tool_ok(text: &str) -> Value {
    json!({
        "content": [{ "type": "text", "text": text }],
        "isError": false
    })
}

fn tool_err(message: &str) -> Value {
    json!({
        "content": [{ "type": "text", "text": message }],
        "isError": true
    })
}

fn read_message<R: BufRead>(
    reader: &mut R,
    hint: Option<Framing>,
) -> std::io::Result<Option<(String, Framing)>> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        if !line.trim().is_empty() {
            break;
        }
    }
    let trimmed = line.trim_start();
    let is_header = trimmed
        .split_once(':')
        .is_some_and(|(k, _)| k.trim().eq_ignore_ascii_case("content-length"));
    if is_header || hint == Some(Framing::ContentLength) && !trimmed.starts_with('{') {
        let mut content_len = parse_content_length(&line).unwrap_or(0);
        loop {
            let mut hdr = String::new();
            let n = reader.read_line(&mut hdr)?;
            if n == 0 || hdr.trim().is_empty() {
                break;
            }
            if let Some(len) = parse_content_length(&hdr) {
                content_len = len;
            }
        }
        let mut buf = vec![0_u8; content_len];
        if content_len > 0 {
            reader.read_exact(&mut buf)?;
        }
        let text = String::from_utf8_lossy(&buf).into_owned();
        Ok(Some((text, Framing::ContentLength)))
    } else {
        Ok(Some((line, Framing::Newline)))
    }
}

fn parse_content_length(line: &str) -> Option<usize> {
    let (k, v) = line.split_once(':')?;
    if k.trim().eq_ignore_ascii_case("content-length") {
        v.trim().parse::<usize>().ok()
    } else {
        None
    }
}

fn write_message<W: Write>(
    writer: &mut W,
    payload: &Value,
    framing: Framing,
) -> std::io::Result<()> {
    let body = serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_owned());
    match framing {
        Framing::Newline => {
            writer.write_all(body.as_bytes())?;
            writer.write_all(b"\n")?;
        }
        Framing::ContentLength => {
            write!(writer, "Content-Length: {}\r\n\r\n{}", body.len(), body)?;
        }
    }
    writer.flush()
}

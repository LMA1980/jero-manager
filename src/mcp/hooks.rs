//! Pure-Rust Antigravity lifecycle hook CLI handler for `jero-mcp hook <event>` (`#224`).
//!
//! Honors the native camelCase protojson stdin/stdout contract, exits `0` fail-open on malformed
//! payloads so broken hook state never blocks agent execution, and records lightweight invocation
//! counters under `$PLUGIN_DATA/hook_stats.json` when `PLUGIN_DATA` is configured.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const MAX_HOOK_STDIN_BYTES: usize = 256 * 1024;
const HOOK_STATS_FILENAME: &str = "hook_stats.json";

#[derive(Debug, Default, Serialize, Deserialize)]
struct HookStats {
    total_invocations: u64,
    by_event: BTreeMap<String, u64>,
}

/// Evaluates a single Antigravity lifecycle hook event payload into a strict protojson response.
///
/// Always returns a valid JSON object matching the target event contract and never fails closed on
/// unexpected or malformed input.
#[must_use]
pub fn evaluate_hook_event(event: &str, raw_stdin: &str) -> Value {
    let norm = normalize_event_name(event);
    let _parsed: Option<Value> = serde_json::from_str(raw_stdin).ok();
    match norm {
        "pre-tool-use" => json!({ "decision": "allow" }),
        "session-start" | "pre-invocation" | "post-invocation" | "post-tool-use" | "stop" => {
            json!({})
        }
        _ => json!({}),
    }
}

/// Normalizes CLI event names (`PreToolUse`, `pre_tool_use`, `pre-tool-use`) to canonical kebab-case.
#[must_use]
pub fn normalize_event_name(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
        "session-start" | "sessionstart" => "session-start",
        "pre-invocation" | "preinvocation" => "pre-invocation",
        "post-invocation" | "postinvocation" => "post-invocation",
        "pre-tool-use" | "pretooluse" => "pre-tool-use",
        "post-tool-use" | "posttooluse" => "post-tool-use",
        "stop" => "stop",
        _ => "unknown",
    }
}

/// Runs `jero-mcp hook <event>`, reading bounded JSON from `reader` and emitting a valid protojson
/// response object to `writer`. Returns exit code `0` (fail-open).
pub fn run_hook_cli<R: Read, W: Write>(event: &str, mut reader: R, mut writer: W) -> i32 {
    let mut buf = Vec::new();
    let _ = reader
        .by_ref()
        .take(MAX_HOOK_STDIN_BYTES as u64)
        .read_to_end(&mut buf);
    let raw = String::from_utf8_lossy(&buf);

    if let Ok(data_dir) = std::env::var("PLUGIN_DATA")
        && !data_dir.trim().is_empty()
    {
        record_hook_invocation(Path::new(data_dir.trim()), normalize_event_name(event));
    }

    let response = evaluate_hook_event(event, &raw);
    let line = serde_json::to_string(&response).unwrap_or_else(|_| "{}".to_owned());
    let _ = writeln!(writer, "{line}");
    let _ = writer.flush();
    0
}

fn record_hook_invocation(data_dir: &Path, event_key: &str) {
    if std::fs::create_dir_all(data_dir).is_err() {
        return;
    }
    let stats_path = data_dir.join(HOOK_STATS_FILENAME);
    let mut stats = std::fs::read_to_string(&stats_path)
        .ok()
        .and_then(|s| serde_json::from_str::<HookStats>(&s).ok())
        .unwrap_or_default();
    stats.total_invocations = stats.total_invocations.saturating_add(1);
    let entry = stats.by_event.entry(event_key.to_owned()).or_insert(0);
    *entry = entry.saturating_add(1);
    if let Ok(serialized) = serde_json::to_string_pretty(&stats) {
        let _ = std::fs::write(&stats_path, serialized);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hook_events_emit_strict_protojson_contracts() {
        let pre = evaluate_hook_event("pre-tool-use", r#"{"toolCall":{"name":"run_command"}}"#);
        assert_eq!(pre, json!({ "decision": "allow" }));

        for evt in [
            "session-start",
            "SessionStart",
            "pre-invocation",
            "post-invocation",
            "post-tool-use",
            "stop",
            "unknown-event",
        ] {
            let out = evaluate_hook_event(evt, "not valid json");
            assert_eq!(out, json!({}));
        }
    }

    #[test]
    fn run_hook_cli_exits_zero_and_writes_json_line() {
        let mut out = Vec::new();
        let rc = run_hook_cli("pre-tool-use", std::io::Cursor::new("{}"), &mut out);
        assert_eq!(rc, 0);
        let parsed: Value = serde_json::from_slice(&out).expect("valid hook json");
        assert_eq!(parsed["decision"], "allow");
    }
}

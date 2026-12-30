//! Validation tests for the bundled `plugins/jero-factory/` Antigravity plugin and 12-tool MCP
//! surface (`#226`, `#227`).

use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;

use jero_manager::mcp::{FleetRouter, McpRouterConfig, handle_jsonrpc};
use serde_json::{Value, json};

const ALLOWED_PLUGIN_KEYS: &[&str] = &[
    "$schema",
    "name",
    "displayName",
    "description",
    "version",
    "disabled",
    "logo",
    "suggestedPrompts",
    "skills",
    "author",
    "homepage",
    "repository",
    "license",
    "keywords",
    "extensions",
];

// Generic private-network / internal-DNS indicators only (no lab hostnames in public repo).
const FORBIDDEN_TOPOLOGY_TOKENS: &[&str] = &[
    concat!("192", ".168."),
    concat!("10", ".0."),
    concat!(".inter", "nal"),
    concat!("http://127", ".0.0.1:"),
];

#[test]
fn jero_factory_plugin_manifest_components_and_privacy_are_valid() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("plugins/jero-factory");
    let manifest_raw = fs::read_to_string(root.join("plugin.json")).expect("read plugin.json");
    let manifest: Value = serde_json::from_str(&manifest_raw).expect("parse plugin.json");
    let obj = manifest.as_object().expect("manifest object");

    assert_eq!(
        obj.get("name").and_then(Value::as_str),
        Some("jero-factory")
    );
    assert!(obj.contains_key("version"));
    assert!(obj.contains_key("description"));
    for key in obj.keys() {
        assert!(
            ALLOWED_PLUGIN_KEYS.contains(&key.as_str()),
            "unexpected plugin.json top-level key: {key}"
        );
    }
    let prompts = obj
        .get("suggestedPrompts")
        .and_then(Value::as_array)
        .expect("suggestedPrompts array");
    assert_eq!(prompts.len(), 3);
    assert!(root.join("assets/logo.svg").is_file());

    let launcher = root.join("scripts/run-jero-mcp.sh");
    let mode = fs::metadata(&launcher)
        .expect("stat launcher")
        .permissions()
        .mode();
    assert_ne!(mode & 0o111, 0, "run-jero-mcp.sh must be executable");

    let mcp_cfg: Value =
        serde_json::from_str(&fs::read_to_string(root.join("mcp_config.json")).expect("mcp cfg"))
            .expect("parse mcp_config.json");
    assert!(mcp_cfg.pointer("/mcpServers/mcp/command").is_some());
    assert!(mcp_cfg.pointer("/mcpServers/mcp/env").is_none());

    let hooks_cfg: Value =
        serde_json::from_str(&fs::read_to_string(root.join("hooks.json")).expect("hooks cfg"))
            .expect("parse hooks.json");
    let hook_group = hooks_cfg
        .get("jero-factory-telemetry")
        .expect("named hook group");
    assert!(
        hook_group
            .get("SessionStart")
            .and_then(Value::as_array)
            .is_some()
    );
    assert!(
        hook_group
            .get("PreToolUse")
            .and_then(Value::as_array)
            .is_some()
    );
    assert!(hook_group.get("Stop").and_then(Value::as_array).is_some());

    // Verify skills match directory names.
    for skill in ["jero-factory", "jero-openscad"] {
        let content = fs::read_to_string(root.join("skills").join(skill).join("SKILL.md"))
            .expect("read skill");
        assert!(
            content.contains(&format!("name: {skill}\n")),
            "skill frontmatter name mismatch for {skill}"
        );
    }

    // Verify 8 specialist agents.
    let expected_agents: BTreeSet<&str> = [
        "jero-factory-director",
        "jero-chat-thinking",
        "jero-coding-engineer",
        "jero-deep-researcher",
        "jero-openscad-cad",
        "jero-media-speech",
        "jero-decision-planner",
        "jero-k3-profiler",
    ]
    .into_iter()
    .collect();
    let mut found_agents = BTreeSet::new();
    for entry in fs::read_dir(root.join("agents")).expect("read agents dir") {
        let path = entry.expect("dir entry").path();
        if path.extension().and_then(|e| e.to_str()) == Some("md") {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap()
                .to_owned();
            let text = fs::read_to_string(&path).expect("read agent md");
            assert!(
                text.starts_with("---\n"),
                "agent missing frontmatter: {stem}"
            );
            assert!(
                text.contains(&format!("name: {stem}\n")),
                "agent frontmatter name mismatch for {stem}"
            );
            found_agents.insert(stem);
        }
    }
    let found_refs: BTreeSet<&str> = found_agents.iter().map(String::as_str).collect();
    assert_eq!(found_refs, expected_agents);

    // Privacy scan across all files under plugins/jero-factory/.
    scan_dir_for_topology_leaks(&root);
}

fn scan_dir_for_topology_leaks(dir: &Path) {
    for entry in fs::read_dir(dir).expect("read dir") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            scan_dir_for_topology_leaks(&path);
        } else if let Ok(text) = fs::read_to_string(&path) {
            let lower = text.to_ascii_lowercase();
            for token in FORBIDDEN_TOPOLOGY_TOKENS {
                assert!(
                    !lower.contains(token),
                    "forbidden topology token `{token}` found in {}",
                    path.display()
                );
            }
        }
    }
}

#[test]
fn mcp_server_lists_all_twelve_composite_factory_tools() {
    let mut router = FleetRouter::new(McpRouterConfig::default());
    let resp = handle_jsonrpc(
        &mut router,
        &json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }),
    )
    .expect("tools/list response");
    let tools = resp
        .pointer("/result/tools")
        .and_then(Value::as_array)
        .expect("tools array");
    let names: BTreeSet<&str> = tools
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .collect();
    let expected: BTreeSet<&str> = [
        "compress_log",
        "grep_context",
        "summarize",
        "local_assist",
        "fleet_status",
        "engine_run",
        "engine_bench",
        "deep_research",
        "cad_openscad",
        "media_studio",
        "speech_audio",
        "decision_plan",
    ]
    .into_iter()
    .collect();
    assert_eq!(names, expected);
}

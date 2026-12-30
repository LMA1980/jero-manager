# Jero Composite Factory Plugin

Native Antigravity plugin packaging the focused 8-tool `jero-mcp` server, lifecycle hooks, token-conservation rules, 2 skills, and 6 specialist agents for **chat, plan, thinking, coding, and OpenSCAD** across local Apple Silicon and distributed `worker-riscv64` nodes.

## Contents

- **MCP Server (`mcp_config.json`)**: `jero-factory_mcp` launched via `scripts/run-jero-mcp.sh` (resolves `JERO_MCP_BIN`, `~/.local/bin/jero-mcp`, `/usr/local/bin/jero-mcp`, or `PATH`; `jero-mcp` also auto-discovers `~/.config/jero-mcp/config.json`).
- **Tools (8)**: `compress_log`, `grep_context`, `summarize`, `local_assist`, `plan_tasks`, `cad_openscad`, `engine_run`, `fleet_status`.
- **Lifecycle Hooks (`hooks.json`)**: Fail-open `SessionStart`, `PreToolUse` (`run_command`), and `Stop` hooks calling `jero-mcp hook <event>` with optional invocation counters in `$PLUGIN_DATA/hook_stats.json`.
- **Rules (`rules/AGENTS.md`)**: Always-on token-offload and remote-peer privacy guardrails.
- **Skills (`skills/`)**: `jero-factory`, `jero-openscad`.
- **Agents (`agents/`)**: `jero-factory-director`, `jero-chat`, `jero-planner`, `jero-thinking`, `jero-coding-engineer`, `jero-openscad-cad`.

## Configuration

Configure local model aliases (`coder`, `reasoner`) and optional remote `worker-riscv64` mTLS endpoints in `~/.config/jero-mcp/config.json`. Override artifact output directory with `JERO_FACTORY_OUTPUT_DIR` (defaults to `$PLUGIN_DATA` or `/tmp/jero-factory`).

If a standalone global `jero-mcp` MCP entry was previously enabled, disable it after enabling `jero-factory` so host memory only loads a single `FleetRouter`.

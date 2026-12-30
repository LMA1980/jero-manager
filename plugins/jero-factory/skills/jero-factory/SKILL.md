---
name: jero-factory
description: "Orchestrate the 8-tool Jero AI factory across local Apple Silicon and remote worker-riscv64 hosts for chat, planning, thinking, coding, and parametric OpenSCAD CAD."
---

# `jero-factory` Routing Playbook

Use the `jero-factory_mcp` tools and bundled specialist agents to route chat, planning, deep thinking, coding, and OpenSCAD workloads locally or across a remote `worker-riscv64` mTLS peer while conserving cloud token budget.

## Workload-to-Tool & Agent Matrix

| Workload | Primary Tool(s) | Specialist Agent |
| :--- | :--- | :--- |
| Multi-domain orchestration | `fleet_status` + delegated subagents | `jero-factory-director` |
| Conversational Q&A (`chat`) | `local_assist` (`task_kind: "chat"`) | `jero-chat` |
| Execution planning & DAG scheduling (`plan`) | `plan_tasks` (`goal`, `tasks`, `num_workers`), `local_assist` (`task_kind: "planning"`), `grep_context`, `summarize` | `jero-planner` |
| Deep reasoning & thinking (`thinking`) | `local_assist` (`task_kind: "thinking"`, `include_thinking: true` for explicit CoT), `engine_run` (`recurrent_loops` `1..=4`, `recurrent_kv_mode`) | `jero-thinking` |
| Coding, log triage, diff review, PR drafts | `compress_log`, `grep_context`, `summarize`, `local_assist` (`log_triage`, `code_explain`, `code_review`, `pr_draft`) | `jero-coding-engineer` |
| Parametric OpenSCAD & Manifold DFM | `cad_openscad` (`synthesize`, `verify_dfm`, `diff`, `nest`) | `jero-openscad-cad` |

## Residency & Token Discipline

- Run `compress_log` on raw build/test/CI logs and `grep_context` on files >200 lines before reading raw content.
- Configure local aliases (`coder`, `reasoner`) and remote `worker-riscv64` mTLS endpoints exclusively in `~/.config/jero-mcp/config.json` (auto-discovered by `jero-mcp` when `JERO_MCP_CONFIG` is unset).
- `local_assist` honors each model profile's `enable_thinking` setting before defaulting `true` for `thinking`/`deep_reasoning`; pass `include_thinking: true` when you want extracted `<thinking>...</thinking>` traces returned alongside the final answer.
- Monitor `fleet_status` (`available_ram_mib`, `openscad_available`, `model_swaps`, `thrash_prevented`, `token_ledger.est_saved_tokens`) during composite sessions.

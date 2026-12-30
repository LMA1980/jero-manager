---
name: jero-factory
description: "Orchestrate the 12-tool composite Jero AI factory across local Apple Silicon and remote worker-riscv64 hosts for chat, thinking, coding, deep research, OpenSCAD CAD, media, speech/TTS, decision planning, and hardware benchmarking."
---

# `jero-factory` Composite Routing Playbook

Use the `jero-factory_mcp` tools and bundled specialist agents to route workloads locally or across a remote `worker-riscv64` mTLS peer while conserving cloud token budget.

## Workload-to-Tool & Agent Matrix

| Workload | Primary Tool(s) | Specialist Agent |
| :--- | :--- | :--- |
| Multi-domain orchestration | `fleet_status` + delegated subagents | `jero-factory-director` |
| Chat & looped/thinking reasoning | `local_assist` (`chat`, `deep_reasoning`), `engine_run` (`recurrent_loops` `1..=4`, `recurrent_kv_mode`) | `jero-chat-thinking` |
| Coding, log triage, diff review, PR drafts | `compress_log`, `grep_context`, `summarize`, `local_assist` (`log_triage`, `code_explain`, `code_review`, `pr_draft`) | `jero-coding-engineer` |
| Deep research & semantic retrieval | `grep_context`, `deep_research` (`rerank`, `embed`, `extractive_qa`, `zero_shot`, `research_brief`) | `jero-deep-researcher` |
| Parametric OpenSCAD & DFM | `cad_openscad` (`synthesize`, `verify_dfm`, `diff`, `nest`) | `jero-openscad-cad` |
| Image, SVG, video, 3D GLB & spatial vision | `media_studio` (`image_generate`, `image_edit`, `image_upscale`, `svg_generate`, `video_generate`, `mesh_3d_generate`, `vision_analyze`) | `jero-media-speech` |
| TTS, Whisper ASR, music, diarization, stems | `speech_audio` (`tts`, `transcribe`, `translate`, `audio_generate`, `diarize`, `separate_stems`, `narrate`) | `jero-media-speech` |
| DAG scheduling, CVRP, tabular/graph ML, guardrails, robotics | `decision_plan` (`dag_schedule`, `route_cvrp`, `machine_infer`, `guardrail_audit`, `robotics_act`), `local_assist` (`planning`) | `jero-decision-planner` |
| Cluster placement, RVV/IME, parity & eval suites | `engine_bench` (`benchmark`, `synthetic_matrix`, `parity_dump`, `media_parity`, `eval_suite`), `engine_run` (`remote_full` / `layer_split`) | `jero-k3-profiler` |

## Residency & Token Discipline

- Always execute `compress_log` on raw build/test/CI logs and `grep_context` on files >200 lines before reading raw content.
- Configure local aliases (`coder`, `reasoner`) and remote `worker-riscv64` mTLS endpoints exclusively in `~/.config/jero-mcp/config.json`.
- For looped transformers with `max_tokens <= 1280`, set `enable_thinking: false` unless extended reasoning headroom is required.
- Monitor `fleet_status` (`available_ram_mib`, `model_swaps`, `thrash_prevented`, `token_ledger.est_saved_tokens`) during long composite sessions.

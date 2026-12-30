# Jero Composite Factory Routing Rules

- Run deterministic `compress_log` before ingesting raw `cargo`, `clippy`, `cargo test`, or CI logs into cloud context.
- Run deterministic `grep_context` before reading source files longer than 200 lines when targeting specific symbols, lines, or patterns.
- Route scoped local/distributed tasks through the `jero-factory_mcp` tools (`summarize`, `local_assist`, `engine_run`, `engine_bench`, `deep_research`, `cad_openscad`, `media_studio`, `speech_audio`, `decision_plan`) or delegate to the matching bundled `jero-*` specialist agent (`jero-factory-director`, `jero-chat-thinking`, `jero-coding-engineer`, `jero-deep-researcher`, `jero-openscad-cad`, `jero-media-speech`, `jero-decision-planner`, `jero-k3-profiler`).
- Check `fleet_status` periodically to verify resident local aliases, remote `worker-riscv64` mTLS reachability, available RAM headroom, and cumulative `TokenLedger` token savings.
- Never place internal lab hostnames, private LAN IPs, or private DNS domains in public repositories or issues; configure remote peers strictly in `~/.config/jero-mcp/config.json`.

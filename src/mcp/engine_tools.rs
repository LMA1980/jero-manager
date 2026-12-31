//! Subprocess MCP wrappers exposing full `jero-engine` and `jero-diag` CLI controls (`#222`).

use std::path::PathBuf;
use std::process::Command;

use serde_json::{Value, json};

use crate::mcp::router::{FleetRouter, RemoteTransport, TlsClientPaths};
use crate::mcp::tokens::TokenStats;

/// Invokes `jero-engine --standalone` with full placement, memory, recurrent loop, sampling,
/// and distributed mTLS (`--remote-full` / `--layer-split`) controls.
///
/// # Errors
/// Returns a descriptive error message when required fields are missing or `jero-engine` fails.
#[allow(clippy::too_many_lines)]
pub fn run_engine_cli(router: &mut FleetRouter, args: &Value) -> Result<String, String> {
    let prompt = args
        .get("prompt")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| "`prompt` is required and cannot be empty".to_owned())?;
    let model_path = router.resolve_model_path(args.get("model").and_then(Value::as_str))?;

    let mut cmd = Command::new(&router.config().engine_bin);
    cmd.arg("--standalone")
        .arg("--model")
        .arg(&model_path)
        .arg("--prompt")
        .arg(prompt)
        .arg("--json");

    if let Some(cluster) = args
        .get("cluster")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        cmd.arg("--cluster").arg(cluster.trim());
    }
    if let Some(threads) = args
        .get("threads")
        .and_then(Value::as_u64)
        .filter(|&v| v > 0)
    {
        cmd.arg("--threads").arg(threads.to_string());
    }
    if let Some(affinity) = args
        .get("affinity")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        cmd.arg("--affinity").arg(affinity.trim());
    }
    if let Some(coord) = args
        .get("coord")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        cmd.arg("--coord").arg(coord.trim());
    }
    if let Some(mode) = args
        .get("memory_mode")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        cmd.arg("--memory-mode").arg(mode.trim());
    } else if args
        .get("no_mlock")
        .and_then(Value::as_bool)
        .unwrap_or(cfg!(target_os = "macos"))
    {
        cmd.arg("--no-mlock");
    }
    if let Some(limit) = args
        .get("memlock_limit")
        .and_then(Value::as_u64)
        .filter(|&v| v > 0)
    {
        cmd.arg("--memlock-limit").arg(limit.to_string());
    }
    if let Some(loops) = args
        .get("recurrent_loops")
        .and_then(Value::as_u64)
        .filter(|&v| (1..=4).contains(&v))
    {
        cmd.arg("--recurrent-loops").arg(loops.to_string());
    }
    if let Some(kv_mode) = args
        .get("recurrent_kv_mode")
        .and_then(Value::as_str)
        .filter(|s| matches!(s.trim(), "per_loop" | "last_loop"))
    {
        cmd.arg("--recurrent-kv-mode").arg(kv_mode.trim());
    }
    if let Some(n_ctx) = args.get("n_ctx").and_then(Value::as_u64).filter(|&v| v > 0) {
        cmd.arg("--n-ctx").arg(n_ctx.to_string());
    }
    if let Some(max_tokens) = args
        .get("max_tokens")
        .and_then(Value::as_u64)
        .filter(|&v| v > 0)
    {
        cmd.arg("--max-tokens").arg(max_tokens.to_string());
    }
    if let Some(rp) = args.get("repeat_penalty_millis").and_then(Value::as_u64) {
        cmd.arg("--repeat-penalty").arg(rp.to_string());
    }
    if args
        .get("raw_prompt")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        cmd.arg("--raw-prompt");
    }
    if args
        .get("ignore_eos")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        cmd.arg("--ignore-eos");
    }

    let dist_mode = args
        .get("distributed_mode")
        .and_then(Value::as_str)
        .map_or("none", str::trim);
    if matches!(dist_mode, "remote_full" | "layer_split") {
        let (cfg_peer, cfg_tls, cfg_insecure, cfg_split) = resolve_distributed_defaults(router);
        let peer_addr = args
            .get("peer_addr")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or(cfg_peer)
            .ok_or_else(|| {
                format!(
                    "`distributed_mode={dist_mode}` requires `peer_addr` or configured remote_peer/distributed_pipeline"
                )
            })?;
        cmd.arg("--distributed").arg("--peer").arg(peer_addr);
        if dist_mode == "remote_full" {
            cmd.arg("--remote-full");
        } else {
            let split = args
                .get("layer_split")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .or(cfg_split)
                .ok_or_else(|| {
                    "`distributed_mode=layer_split` requires `layer_split` or configured distributed_pipeline"
                        .to_owned()
                })?;
            cmd.arg("--layer-split").arg(split.to_string());
        }
        if let Some(local_layers) = args
            .get("local_layers")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            cmd.arg("--local-layers").arg(local_layers.trim());
        }
        if cfg_insecure {
            cmd.arg("--insecure-loopback");
        } else if let Some(tls) = cfg_tls {
            append_tls_cli_args(&mut cmd, &tls);
        }
    }

    let output = cmd.output().map_err(|e| {
        format!(
            "failed to invoke `{}`: {e}",
            router.config().engine_bin.display()
        )
    })?;
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
    if !output.status.success() {
        return Err(format!(
            "jero-engine exited with {}: {stderr}{}",
            output.status,
            if stdout.is_empty() {
                String::new()
            } else {
                format!(" | stdout: {stdout}")
            }
        ));
    }
    let reply = if stdout.is_empty() { stderr } else { stdout };
    let stats = TokenStats::from_texts(prompt, &reply);
    router.record_tool_stats("engine_run", stats);
    Ok(format!("{reply}\n\n{stats}"))
}

/// Invokes `jero-diag` for hardware benchmarking, synthetic calibration, parity dumps,
/// media parity checks, and open-source evaluation suites, emitting a compact digest.
///
/// # Errors
/// Returns a descriptive error string when `jero-diag` fails or required arguments are missing.
#[allow(clippy::too_many_lines)]
pub fn run_engine_bench(router: &mut FleetRouter, args: &Value) -> Result<String, String> {
    let mode = args
        .get("mode")
        .and_then(Value::as_str)
        .map_or("benchmark", str::trim);
    let diag_bin = router.resolve_diag_bin();
    let out_dir = args
        .get("output_dir")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| router.default_output_dir("bench"), PathBuf::from);
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("failed to create output dir `{}`: {e}", out_dir.display()))?;

    let mut cmd = Command::new(&diag_bin);
    cmd.arg("--json");

    let mut exported_path: Option<PathBuf> = None;
    match mode {
        "benchmark" => {
            let model = router.resolve_model_path(args.get("model").and_then(Value::as_str))?;
            cmd.arg("--model").arg(model);
            let repeat = args.get("repeat").and_then(Value::as_u64).unwrap_or(3);
            cmd.arg("--repeat").arg(repeat.to_string());
        }
        "synthetic_matrix" => {
            cmd.arg("--synthetic-matrix");
        }
        "parity_dump" => {
            let model = router.resolve_model_path(args.get("model").and_then(Value::as_str))?;
            let path = out_dir.join("parity_dump.json");
            cmd.arg("--model")
                .arg(model)
                .arg("--dump-parity")
                .arg(&path);
            exported_path = Some(path);
        }
        "media_parity" => {
            let media_kind = args
                .get("media_kind")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("image");
            let seed = args.get("seed").and_then(Value::as_u64).unwrap_or(42);
            let report_path = out_dir.join(format!("media_parity_{media_kind}.json"));
            cmd.arg("--dump-media-parity")
                .arg(&report_path)
                .arg("--media-kind")
                .arg(media_kind)
                .arg("--seed")
                .arg(seed.to_string())
                .arg("--export-media-dir")
                .arg(&out_dir);
            exported_path = Some(report_path);
        }
        "eval_suite" => {
            let model = router.resolve_model_path(args.get("model").and_then(Value::as_str))?;
            let suite = args
                .get("eval_suite")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("gsm8k");
            let report_path = out_dir.join(format!("eval_{suite}.json"));
            cmd.arg("--model")
                .arg(model)
                .arg("--eval-suite")
                .arg(suite)
                .arg("--export-eval")
                .arg(&report_path);
            if let Some(ds) = args
                .get("eval_dataset")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                cmd.arg("--eval-dataset").arg(ds.trim());
            }
            if let Some(ref_base) = args
                .get("reference_baseline")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                cmd.arg("--reference-baseline").arg(ref_base.trim());
            }
            exported_path = Some(report_path);
        }
        other => {
            return Err(format!(
                "unsupported engine_bench mode `{other}` (expected benchmark, synthetic_matrix, parity_dump, media_parity, or eval_suite)"
            ));
        }
    }

    if args
        .get("no_mlock")
        .and_then(Value::as_bool)
        .unwrap_or(true)
    {
        cmd.arg("--no-mlock");
    }
    if let Some(prompt) = args
        .get("prompt")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        cmd.arg("--prompt").arg(prompt);
    }
    if let Some(cluster) = args
        .get("cluster")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        cmd.arg("--cluster").arg(cluster.trim());
    }
    if let Some(policy) = args
        .get("phase_policy")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        cmd.arg("--phase-policy").arg(policy.trim());
    }
    if let Some(split) = args
        .get("split")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        cmd.arg("--split").arg(split.trim());
    }
    if let Some(ime) = args.get("ime").and_then(Value::as_bool) {
        cmd.arg("--ime").arg(if ime { "on" } else { "off" });
    }
    if let Some(threads) = args
        .get("threads")
        .and_then(Value::as_u64)
        .filter(|&v| v > 0)
    {
        cmd.arg("--threads").arg(threads.to_string());
    }
    if let Some(cores) = args
        .get("cores")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        cmd.arg("--cores").arg(cores.trim());
    }
    if let Some(coord) = args
        .get("coord")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        cmd.arg("--coord").arg(coord.trim());
    }
    if let Some(loops) = args
        .get("recurrent_loops")
        .and_then(Value::as_u64)
        .filter(|&v| (1..=4).contains(&v))
    {
        cmd.arg("--recurrent-loops").arg(loops.to_string());
    }
    if let Some(kv_mode) = args
        .get("recurrent_kv_mode")
        .and_then(Value::as_str)
        .filter(|s| matches!(s.trim(), "per_loop" | "last_loop"))
    {
        cmd.arg("--recurrent-kv-mode").arg(kv_mode.trim());
    }
    if let Some(n_ctx) = args.get("n_ctx").and_then(Value::as_u64).filter(|&v| v > 0) {
        cmd.arg("--n-ctx").arg(n_ctx.to_string());
    }
    if let Some(max_tokens) = args
        .get("max_tokens")
        .and_then(Value::as_u64)
        .filter(|&v| v > 0)
    {
        cmd.arg("--max-tokens").arg(max_tokens.to_string());
    }

    let output = cmd
        .output()
        .map_err(|e| format!("failed to invoke `{}`: {e}", diag_bin.display()))?;
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
    if !output.status.success() {
        return Err(format!("jero-diag exited with {}: {stderr}", output.status));
    }

    let digest = format_diag_digest(mode, &stdout, exported_path.as_deref(), &out_dir);
    let stats = TokenStats::from_texts(&stdout, &digest);
    router.record_tool_stats("engine_bench", stats);
    Ok(format!("{digest}\n\n{stats}"))
}

fn format_diag_digest(
    mode: &str,
    raw_json: &str,
    exported_path: Option<&std::path::Path>,
    out_dir: &std::path::Path,
) -> String {
    let Ok(val) = serde_json::from_str::<Value>(raw_json) else {
        return format!("mode={mode}\noutput_dir={}\n{raw_json}", out_dir.display());
    };
    let summary = json!({
        "mode": mode,
        "output_dir": out_dir.display().to_string(),
        "exported_report": exported_path.map(|p| p.display().to_string()),
        "architecture": val.get("architecture"),
        "cluster": val.get("cluster"),
        "threads": val.get("threads"),
        "effective_core_mask": val.get("effective_core_mask"),
        "ime": val.get("ime"),
        "kernel_path": val.get("kernel_path"),
        "prefill_tps": val.pointer("/statistics/prefill_tokens_per_sec/mean").or_else(|| val.get("prefill_tps")),
        "decode_tps": val.pointer("/statistics/decode_tokens_per_sec/mean").or_else(|| val.get("decode_tps")),
        "decode_stddev": val.pointer("/statistics/decode_tokens_per_sec/stddev"),
        "load_ms": val.get("load_ms"),
        "determinism_verified": val.pointer("/determinism/verified").or_else(|| val.get("determinism_verified")),
        "token_digest": val.pointer("/determinism/token_digest"),
        "stop_reason": val.get("stop_reason"),
        "kv_bytes": val.pointer("/cost_profile/kv_bytes"),
        "tuning_advisory": val.pointer("/cost_profile/tuning_advisory"),
        "media_kind": val.get("media_kind"),
        "sha256": val.get("sha256"),
        "snr_db": val.get("snr_db"),
        "psnr_db": val.get("psnr_db"),
        "byte_len": val.get("byte_len"),
        "synthesis_ms": val.get("synthesis_ms"),
        "overall_score": val.get("overall_score"),
    });
    serde_json::to_string_pretty(&summary).unwrap_or_else(|_| raw_json.to_owned())
}

fn resolve_distributed_defaults(
    router: &FleetRouter,
) -> (Option<String>, Option<TlsClientPaths>, bool, Option<usize>) {
    if let Some(ref dist) = router.config().distributed_pipeline {
        return (
            Some(dist.peer_addr.clone()),
            Some(dist.tls.clone()),
            dist.insecure_loopback,
            Some(dist.layer_split),
        );
    }
    if let Some(ref peer) = router.config().remote_peer
        && let RemoteTransport::JeroRpc {
            ref peer_addr,
            ref tls,
            insecure_loopback,
            ..
        } = peer.transport
    {
        return (
            Some(peer_addr.clone()),
            Some(tls.clone()),
            insecure_loopback,
            None,
        );
    }
    (None, None, false, None)
}

fn append_tls_cli_args(cmd: &mut Command, tls: &TlsClientPaths) {
    if let Some(ref ca) = tls.ca_path {
        cmd.arg("--tls-ca").arg(ca);
    }
    if let Some(ref cert) = tls.cert_path {
        cmd.arg("--tls-cert").arg(cert);
    }
    if let Some(ref key) = tls.key_path {
        cmd.arg("--tls-key").arg(key);
    }
    if let Some(ref sni) = tls.server_name {
        cmd.arg("--tls-server-name").arg(sni);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diag_digest_compacts_benchmark_json() {
        let raw = r#"{
            "architecture": "dory2",
            "cluster": "auto",
            "threads": 6,
            "load_ms": 2472.4,
            "statistics": {
                "prefill_tokens_per_sec": {"mean": 0.96},
                "decode_tokens_per_sec": {"mean": 0.82, "stddev": 0.0}
            },
            "determinism": {"verified": true, "token_digest": "436385200cb864da"},
            "cost_profile": {"kv_bytes": 31047680}
        }"#;
        let out = format_diag_digest("benchmark", raw, None, std::path::Path::new("/tmp/out"));
        let parsed: Value = serde_json::from_str(&out).expect("valid summary json");
        assert_eq!(parsed["architecture"], "dory2");
        assert_eq!(parsed["token_digest"], "436385200cb864da");
        assert_eq!(parsed["kv_bytes"], 31_047_680);
    }
}

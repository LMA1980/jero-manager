//! Lazy in-process composite factory dispatcher bridging `jero-mcp` tools directly to
//! `ProtocolServer::route_request_with_peer` for deep research, `OpenSCAD` CAD/DFM, media/vision,
//! speech/TTS/audio, and decision/planning routes (`#223`).

use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, Ipv4Addr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use jero_core::affinity::ControlPlaneCapacityConfig;
use mu_auth::{
    AuthAuthority, EdgeAuthConfig, FolioCatalog, FolioId, Policy, PolicyFolio, PolicyId, Principal,
    RoleActivation, RoleCatalog, RoleFolioIndex, RoleId, RoleLeases, RoleSpec, StepUpRequirement,
    SubsystemId, SubsystemSecurityManifest,
};
use serde_json::{Value, json};
use tokio::runtime::{Builder as TokioBuilder, Runtime as TokioRuntime};

use crate::domain::MockOsAffinityBackend;
use crate::mcp::grep::{GrepOptions, grep_context, grep_directory};
use crate::mcp::router::{AssistRequest, FleetRouter, TaskKind};
use crate::mcp::tokens::TokenStats;
use crate::protocol::mr_endpoints::{
    ModelRunnerAuthBundle, ModelRunnerAuthPolicy, ModelRunnerEndpointConfig,
    POLICY_MR_CAD_GENERATE, POLICY_MR_CAD_VERIFY, POLICY_MR_CLINICAL_ANALYZE,
    POLICY_MR_GEOSPATIAL_ANALYZE, POLICY_MR_MEDIA_GENERATE, POLICY_MR_OPTIMIZE_SOLVE,
    POLICY_MR_QOE_ENHANCE, POLICY_MR_QOE_READ, POLICY_MR_ROBOTICS_ACT,
    POLICY_MR_SECURITY_PROVENANCE, RegisteredOperator,
};
use crate::protocol::{
    HttpRequest, HttpResponse, HttpResponseBody, ProtocolServer, ProtocolServerConfig,
};
use crate::runtime::ControlPlaneRuntime;

const LOCAL_FACTORY_USER: &str = "jero-factory-local";
const DEFAULT_BASELINE_MODELS: &[&str] = &[
    "modernbert",
    "bge-reranker",
    "whisper-tiny",
    "kokoro-tts",
    "stable-audio",
    "sana-dit",
    "wan2.1",
    "triposr",
    "decision-transformer",
    "tabpfn-v2",
    "ft-transformer",
    "ttm",
    "shieldgemma",
];

/// Lazy in-process dispatcher hosting an isolated [`ProtocolServer`] and single-threaded Tokio
/// runtime for zero-daemon multimodal, CAD, speech, research, and optimization MCP tool calls.
pub struct FactoryDispatcher {
    rt: TokioRuntime,
    server: ProtocolServer,
    proxy_secret: String,
}

impl std::fmt::Debug for FactoryDispatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FactoryDispatcher")
            .field("local_user", &LOCAL_FACTORY_USER)
            .finish_non_exhaustive()
    }
}

impl FactoryDispatcher {
    /// Constructs a new lazy in-process dispatcher with all local model-runner policy folios
    /// granted strictly to the ephemeral loopback principal.
    ///
    /// # Errors
    /// Returns a descriptive error string if the Tokio runtime or control-plane runtime fails.
    pub fn new() -> Result<Self, String> {
        let rt = TokioBuilder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("failed to build factory tokio runtime: {e}"))?;
        let capacity = ControlPlaneCapacityConfig::default()
            .resolve_default()
            .map_err(|e| format!("failed to resolve factory capacity: {e}"))?;
        let runtime = Arc::new(
            ControlPlaneRuntime::with_affinity_backend(
                capacity,
                Arc::new(MockOsAffinityBackend::default()),
            )
            .map_err(|e| format!("failed to init control plane runtime: {e}"))?,
        );
        let self_pid = Some(std::process::id());
        for model_id in DEFAULT_BASELINE_MODELS {
            runtime.record_model_placement((*model_id).to_owned(), "auto".to_owned(), self_pid);
        }

        let proxy_secret = format!(
            "jero-factory-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        );
        let auth = build_local_auth_policy(&proxy_secret)?;
        let mr_config = ModelRunnerEndpointConfig {
            auth,
            ..ModelRunnerEndpointConfig::default()
        };
        let server =
            ProtocolServer::with_model_runner(ProtocolServerConfig::default(), runtime, mr_config);
        Ok(Self {
            rt,
            server,
            proxy_secret,
        })
    }

    fn dispatch_json(
        &self,
        method: &str,
        path: &str,
        payload: Option<&Value>,
    ) -> (u16, Vec<(String, String)>, Vec<u8>) {
        let body = payload
            .map(|v| serde_json::to_vec(v).unwrap_or_default())
            .unwrap_or_default();
        let req = HttpRequest::new(method, path, body)
            .with_header("Content-Type", "application/json")
            .with_header("X-Proxy-Secret", &self.proxy_secret)
            .with_header("X-Forwarded-User", LOCAL_FACTORY_USER);
        let resp = self.rt.block_on(
            self.server
                .route_request_with_peer(req, Some(IpAddr::V4(Ipv4Addr::LOCALHOST))),
        );
        let status = resp.status;
        let headers = resp.headers.clone();
        let bytes = self.rt.block_on(collect_response_bytes(resp));
        (status, headers, bytes)
    }

    fn dispatch_expect_json(
        &self,
        method: &str,
        path: &str,
        payload: Option<&Value>,
    ) -> Result<(Value, Vec<(String, String)>), String> {
        let (status, headers, bytes) = self.dispatch_json(method, path, payload);
        if !(200..300).contains(&status) {
            return Err(format!(
                "{method} {path} returned HTTP {status}: {}",
                String::from_utf8_lossy(&bytes).trim()
            ));
        }
        let val = serde_json::from_slice::<Value>(&bytes)
            .map_err(|e| format!("{method} {path} returned non-JSON payload: {e}"))?;
        Ok((val, headers))
    }

    fn fetch_blob(&self, path: &str) -> Result<Vec<u8>, String> {
        let (status, _, bytes) = self.dispatch_json("GET", path, None);
        if !(200..300).contains(&status) {
            return Err(format!(
                "GET {path} returned HTTP {status}: {}",
                String::from_utf8_lossy(&bytes).trim()
            ));
        }
        Ok(bytes)
    }
}

async fn collect_response_bytes(resp: HttpResponse) -> Vec<u8> {
    match resp.body {
        HttpResponseBody::Bytes(b) => b,
        HttpResponseBody::BinaryStream(mut rx) => {
            let mut out = Vec::new();
            while let Some(chunk) = rx.recv().await {
                out.extend_from_slice(&chunk);
            }
            out
        }
        HttpResponseBody::Stream(mut rx) => {
            let mut out = Vec::new();
            while let Some(chunk) = rx.recv().await {
                out.extend_from_slice(chunk.as_bytes());
            }
            out
        }
    }
}

fn build_local_auth_policy(proxy_secret: &str) -> Result<ModelRunnerAuthPolicy, String> {
    let mut folio_catalog = FolioCatalog::with_canonical_manifests();
    let baseline_id =
        RoleId::new("baseline").map_err(|e| format!("invalid baseline role id: {e}"))?;
    let baseline_role = RoleSpec::pinned_baseline(baseline_id, Some("Baseline"), "Minimal")
        .map_err(|e| format!("invalid baseline role spec: {e}"))?;

    let all_policies = [
        POLICY_MR_MEDIA_GENERATE,
        POLICY_MR_QOE_READ,
        POLICY_MR_QOE_ENHANCE,
        POLICY_MR_CAD_GENERATE,
        POLICY_MR_CAD_VERIFY,
        POLICY_MR_SECURITY_PROVENANCE,
        POLICY_MR_ROBOTICS_ACT,
        POLICY_MR_CLINICAL_ANALYZE,
        POLICY_MR_GEOSPATIAL_ANALYZE,
        POLICY_MR_OPTIMIZE_SOLVE,
    ];
    let mut policies = Vec::with_capacity(all_policies.len());
    let mut pol_ids = BTreeSet::new();
    for p in all_policies {
        let pid = PolicyId::new(p).map_err(|e| format!("invalid policy id {p}: {e}"))?;
        pol_ids.insert(pid.clone());
        policies.push(
            Policy::new(pid, SubsystemId::ModelRunner, "Local factory policy")
                .map_err(|e| format!("invalid policy {p}: {e}"))?,
        );
    }
    let fid =
        FolioId::new("folio:mr:local-factory").map_err(|e| format!("invalid folio id: {e}"))?;
    let folio = PolicyFolio::subsystem(
        fid.clone(),
        SubsystemId::ModelRunner,
        "Local Factory",
        "Loopback in-process MCP factory folio",
        BTreeSet::new(),
        pol_ids,
    )
    .map_err(|e| format!("invalid folio: {e}"))?;
    folio_catalog
        .register_manifest(SubsystemSecurityManifest {
            subsystem: SubsystemId::ModelRunner,
            policies,
            folios: vec![folio],
        })
        .map_err(|e| format!("failed to register factory manifest: {e}"))?;

    let rid = RoleId::new("role_local_factory").map_err(|e| format!("invalid role id: {e}"))?;
    let role_spec = RoleSpec::new(
        rid.clone(),
        Some("Local Factory"),
        "Loopback in-process MCP factory role",
        RoleActivation::Elective,
        StepUpRequirement::None,
    )
    .map_err(|e| format!("invalid role spec: {e}"))?;
    let role_catalog = RoleCatalog::from_roles([baseline_role, role_spec])
        .map_err(|e| format!("invalid role catalog: {e}"))?;
    let mut index = RoleFolioIndex::default();
    index
        .set_role_folios(
            rid.clone(),
            BTreeSet::from([fid]),
            &folio_catalog,
            &role_catalog,
        )
        .map_err(|e| format!("failed to bind role folios: {e}"))?;

    let authority = AuthAuthority::new(folio_catalog, role_catalog.clone(), index)
        .map_err(|e| format!("failed to build auth authority: {e}"))?;
    let bound_roles = BTreeSet::from([rid.clone()]);
    let principal = Principal::Authenticated {
        login: LOCAL_FACTORY_USER.to_owned(),
        passkey_count: 1,
        bound_roles: bound_roles.clone(),
    };
    let mut leases = RoleLeases::default();
    leases
        .enable_elective(&role_catalog, &principal, &rid, false)
        .map_err(|e| format!("failed to enable factory role: {e}"))?;

    let mut operators = BTreeMap::new();
    operators.insert(
        LOCAL_FACTORY_USER.to_owned(),
        RegisteredOperator::new(1, bound_roles, leases),
    );
    let edge =
        EdgeAuthConfig::with_proxy_secret(proxy_secret).map_err(|e| format!("edge auth: {e}"))?;
    ModelRunnerAuthPolicy::new(
        edge,
        ModelRunnerAuthBundle {
            authority,
            operators,
        },
    )
    .map_err(|e| format!("model-runner auth policy: {e}"))
}

/// Runs `deep_research` (`rerank`, `embed`, `extractive_qa`, `zero_shot`, `research_brief`).
///
/// # Errors
/// Returns a descriptive error string on missing inputs or route failures.
#[allow(clippy::too_many_lines)]
pub fn call_deep_research(router: &mut FleetRouter, args: &Value) -> Result<String, String> {
    let op = args
        .get("operation")
        .and_then(Value::as_str)
        .map_or("rerank", str::trim);
    let raw_input_hint = args.to_string();

    let out = match op {
        "rerank" => {
            let query = req_str(args, "query")?;
            let docs = resolve_research_docs(args, query)?;
            let top_n = args
                .get("top_n")
                .and_then(Value::as_u64)
                .unwrap_or(5)
                .max(1);
            let payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("bge-reranker"),
                "query": query,
                "documents": docs,
                "top_n": top_n,
                "return_documents": true,
            });
            let (resp, _) =
                router
                    .factory_mut()?
                    .dispatch_expect_json("POST", "/v1/rerank", Some(&payload))?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        "embed" => {
            let inputs: Vec<String> = args
                .get("inputs")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(ToOwned::to_owned)
                        .collect()
                })
                .filter(|v: &Vec<String>| !v.is_empty())
                .ok_or_else(|| "`inputs` must be a non-empty string array".to_owned())?;
            let include_vectors = args
                .get("include_vectors")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let mut payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("modernbert"),
                "input": inputs,
            });
            if let Some(dim) = args.get("dimensions").and_then(Value::as_u64)
                && let Some(obj) = payload.as_object_mut()
            {
                obj.insert("dimensions".to_owned(), json!(dim));
            }
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/embeddings",
                Some(&payload),
            )?;
            if include_vectors {
                serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
            } else {
                compact_embedding_summary(&resp)
            }
        }
        "extractive_qa" => {
            let query = req_str(args, "query")?;
            let context = resolve_inline_or_path(args, "context")?;
            let payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("modernbert"),
                "question": query,
                "context": context,
            });
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/nlp/extractive-qa",
                Some(&payload),
            )?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        "zero_shot" => {
            let text = resolve_inline_or_path(args, "text")?;
            let labels: Vec<String> = args
                .get("candidate_labels")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(ToOwned::to_owned)
                        .collect()
                })
                .filter(|v: &Vec<String>| !v.is_empty())
                .ok_or_else(|| "`candidate_labels` must be a non-empty string array".to_owned())?;
            let payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("modernbert"),
                "text": text,
                "candidate_labels": labels,
            });
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/nlp/zero-shot",
                Some(&payload),
            )?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        "research_brief" => {
            let query = req_str(args, "query")?;
            let docs = resolve_research_docs(args, query)?;
            let top_n = args
                .get("top_n")
                .and_then(Value::as_u64)
                .unwrap_or(5)
                .max(1);
            let payload = json!({
                "model": "bge-reranker",
                "query": query,
                "documents": docs,
                "top_n": top_n,
                "return_documents": true,
            });
            let (reranked, _) =
                router
                    .factory_mut()?
                    .dispatch_expect_json("POST", "/v1/rerank", Some(&payload))?;
            let evidence = serde_json::to_string_pretty(&reranked).unwrap_or_default();
            let req = AssistRequest::simple(TaskKind::DeepReasoning, query, &evidence, 512);
            match router.assist("deep_research", &req) {
                Ok(assisted) => format!(
                    "{}\n\nbackend={} latency_ms={:.1}\n\nreranked_evidence:\n{evidence}",
                    assisted.text.trim(),
                    assisted.backend,
                    assisted.latency_ms
                ),
                Err(_) => format!("synthesis_backend=deterministic_rerank_only\n{evidence}"),
            }
        }
        other => {
            return Err(format!(
                "unsupported deep_research operation `{other}` (expected rerank, embed, extractive_qa, zero_shot, or research_brief)"
            ));
        }
    };

    let stats = TokenStats::from_texts(&raw_input_hint, &out);
    router.record_tool_stats("deep_research", stats);
    Ok(format!("{out}\n\n{stats}"))
}

/// Runs `cad_openscad` (`synthesize`, `verify_dfm`, `diff`, `nest`).
///
/// # Errors
/// Returns a descriptive error string on missing inputs, `OpenSCAD` error/warning diagnostics, or I/O failures.
#[allow(clippy::too_many_lines)]
pub fn call_cad_openscad(router: &mut FleetRouter, args: &Value) -> Result<String, String> {
    let op = args
        .get("operation")
        .and_then(Value::as_str)
        .map_or("synthesize", str::trim);
    let out_dir = args
        .get("output_dir")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| router.default_output_dir("cad"), PathBuf::from);
    std::fs::create_dir_all(&out_dir).map_err(|e| {
        format!(
            "failed to create CAD output dir `{}`: {e}",
            out_dir.display()
        )
    })?;

    let summary = match op {
        "synthesize" => {
            let revision = args
                .get("revision_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("v01");
            let (mut scad_source, is_prompt_generated) = resolve_scad_source(router, args)?;
            let mut repair_attempts = 0_u32;
            let resp = loop {
                let mut payload = json!({
                    "revision_id": revision,
                    "scad_source": scad_source,
                });
                if let Some(obj) = payload.as_object_mut() {
                    if let Some(parent) = args.get("parent_revision_id").and_then(Value::as_str) {
                        obj.insert("parent_revision_id".to_owned(), json!(parent));
                    }
                    if let Some(sha) = args.get("parent_source_sha256").and_then(Value::as_str) {
                        obj.insert("parent_source_sha256".to_owned(), json!(sha));
                    }
                    if let Some(mat) = args.get("material").and_then(Value::as_str) {
                        obj.insert("material".to_owned(), json!(mat));
                    }
                }
                match router.factory_mut()?.dispatch_expect_json(
                    "POST",
                    "/v1/cad/synthesize",
                    Some(&payload),
                ) {
                    Ok((ok_resp, _)) => break ok_resp,
                    Err(err_msg) if is_prompt_generated && repair_attempts == 0 => {
                        let repair_input = format!(
                            "Original failing OpenSCAD source:\n{scad_source}\n\nCompiler diagnostic:\n{err_msg}"
                        );
                        let req = AssistRequest {
                            task_kind: TaskKind::CodeExplain,
                            instruction: "Repair the OpenSCAD source so it compiles cleanly under OpenSCAD 2026.x with zero errors and zero warnings. Emit valid OpenSCAD code only (no markdown fences, no prose, no include/use/import/surface). Keep top-level parameters and ensure every module is invoked.",
                            input: &repair_input,
                            prefer_host: None,
                            model: None,
                            enable_thinking: Some(false),
                            include_thinking: None,
                            repeat_penalty_millis: None,
                            raw_prompt: None,
                            ignore_eos: None,
                            max_tokens: 1024,
                        };
                        match router.assist("cad_openscad", &req) {
                            Ok(repaired) => {
                                let candidate = sanitize_llm_scad_source(&repaired.text);
                                if candidate.contains('(') && candidate.contains(';') {
                                    scad_source = candidate;
                                    repair_attempts = 1;
                                    continue;
                                }
                                return Err(err_msg);
                            }
                            Err(_) => return Err(err_msg),
                        }
                    }
                    Err(err_msg) => return Err(err_msg),
                }
            };
            let mut saved_files = Vec::new();
            for key in ["artifacts", "ortho_previews"] {
                if let Some(items) = resp.get(key).and_then(Value::as_array) {
                    for item in items {
                        if let (Some(fname), Some(url)) = (
                            item.get("filename").and_then(Value::as_str),
                            item.get("url").and_then(Value::as_str),
                        ) && let Ok(bytes) = router.factory_mut()?.fetch_blob(url)
                        {
                            let dest = out_dir.join(fname);
                            std::fs::write(&dest, &bytes).map_err(|e| {
                                format!("failed to write CAD artifact `{}`: {e}", dest.display())
                            })?;
                            saved_files.push(dest.display().to_string());
                        }
                    }
                }
            }
            let result = json!({
                "operation": "synthesize",
                "revision": resp.get("revision"),
                "rendered_live": resp.get("rendered_live"),
                "openscad_version": resp.get("openscad_version"),
                "sandbox_verified": resp.get("sandbox_verified"),
                "step_topology": resp.get("step_topology"),
                "repair_attempts": repair_attempts,
                "scad_source": scad_source,
                "saved_files": saved_files,
            });
            serde_json::to_string_pretty(&result).unwrap_or_else(|_| result.to_string())
        }
        "verify_dfm" => {
            let mut payload = args.get("payload").cloned().unwrap_or_else(|| json!({}));
            if let Some(obj) = payload.as_object_mut() {
                let material = args
                    .get("material")
                    .and_then(Value::as_str)
                    .unwrap_or("petg");
                let nozzle_mm = args.get("nozzle_mm").and_then(Value::as_f64).unwrap_or(0.4);
                let layer_height_mm = args
                    .get("layer_height_mm")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.2);
                let min_wall_mm = args
                    .get("min_wall_thickness_mm")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.2);
                let min_clearance_mm = args
                    .get("min_clearance_mm")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.4);
                obj.entry("material").or_insert_with(|| json!(material));
                obj.entry("nozzle_mm").or_insert_with(|| json!(nozzle_mm));
                obj.entry("layer_height_mm")
                    .or_insert_with(|| json!(layer_height_mm));
                obj.entry("min_wall_thickness_mm")
                    .or_insert_with(|| json!(min_wall_mm));
                obj.entry("min_clearance_mm")
                    .or_insert_with(|| json!(min_clearance_mm));
                if let Ok(scad) = resolve_optional_scad_source(args)
                    && let Some(s) = scad
                {
                    obj.insert("scad_source".to_owned(), json!(s));
                }
                if let Some(tris) = args.get("triangles") {
                    obj.insert("triangles".to_owned(), tris.clone());
                }
                if let Some(log) = args.get("compiler_log").and_then(Value::as_str) {
                    obj.insert("compiler_log".to_owned(), json!(log));
                }
            }
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/cad/verify-dfm",
                Some(&payload),
            )?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        "diff" => {
            let payload = args
                .get("payload")
                .cloned()
                .ok_or_else(|| "`payload` JSON matching CadDiffRequest is required".to_owned())?;
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/cad/diff",
                Some(&payload),
            )?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        "nest" => {
            let payload = args
                .get("payload")
                .cloned()
                .ok_or_else(|| "`payload` JSON matching CadNestRequest is required".to_owned())?;
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/cad/nest",
                Some(&payload),
            )?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        other => {
            return Err(format!(
                "unsupported cad_openscad operation `{other}` (expected synthesize, verify_dfm, diff, or nest)"
            ));
        }
    };

    let stats = TokenStats::from_texts(&args.to_string(), &summary);
    router.record_tool_stats("cad_openscad", stats);
    Ok(format!("{summary}\n\n{stats}"))
}

/// Runs `media_studio` (`image_generate`, `image_edit`, `image_upscale`, `svg_generate`,
/// `video_generate`, `mesh_3d_generate`, `vision_analyze`).
///
/// # Errors
/// Returns a descriptive error string on missing inputs or route failures.
#[allow(clippy::too_many_lines)]
pub fn call_media_studio(router: &mut FleetRouter, args: &Value) -> Result<String, String> {
    let modality = args
        .get("modality")
        .and_then(Value::as_str)
        .map_or("image_generate", str::trim);
    let out_dir = router.default_output_dir("media");
    std::fs::create_dir_all(&out_dir).map_err(|e| {
        format!(
            "failed to create media output dir `{}`: {e}",
            out_dir.display()
        )
    })?;
    let explicit_out = args
        .get("output_path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let summary = match modality {
        "image_generate" => {
            let prompt = req_str(args, "prompt")?;
            let format = args.get("format").and_then(Value::as_str).unwrap_or("png");
            let payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("sana-dit"),
                "prompt": prompt,
                "n": 1,
                "size": args.get("size").and_then(Value::as_str).unwrap_or("512x512"),
                "format": format,
                "response_format": "b64_json",
                "seed": args.get("seed").and_then(Value::as_u64).unwrap_or(42),
                "steps": args.get("steps").and_then(Value::as_u64).unwrap_or(4),
            });
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/images/generations",
                Some(&payload),
            )?;
            let dest = explicit_out.unwrap_or_else(|| out_dir.join(format!("image.{format}")));
            save_image_response(&dest, &resp)?
        }
        "image_edit" => {
            let prompt = req_str(args, "prompt")?;
            let image_uri = load_image_data_uri(args)?;
            let format = args.get("format").and_then(Value::as_str).unwrap_or("png");
            let payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("sana-dit"),
                "prompt": prompt,
                "image": image_uri,
                "format": format,
                "response_format": "b64_json",
            });
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/images/edits",
                Some(&payload),
            )?;
            let dest = explicit_out.unwrap_or_else(|| out_dir.join(format!("image_edit.{format}")));
            save_image_response(&dest, &resp)?
        }
        "image_upscale" => {
            let image_uri = load_image_data_uri(args)?;
            let scale = args.get("scale").and_then(Value::as_u64).unwrap_or(2);
            let format = args.get("format").and_then(Value::as_str).unwrap_or("png");
            let payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("sana-dit"),
                "image": image_uri,
                "scale": scale,
                "format": format,
                "response_format": "b64_json",
            });
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/images/upscale",
                Some(&payload),
            )?;
            let dest =
                explicit_out.unwrap_or_else(|| out_dir.join(format!("image_upscaled.{format}")));
            save_image_response(&dest, &resp)?
        }
        "svg_generate" => {
            let prompt = req_str(args, "prompt")?;
            let mut payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("sana-dit"),
                "prompt": prompt,
                "width": args.get("width").and_then(Value::as_u64).unwrap_or(256),
                "height": args.get("height").and_then(Value::as_u64).unwrap_or(256),
            });
            if let Some(svg) = args.get("candidate_svg").and_then(Value::as_str)
                && let Some(obj) = payload.as_object_mut()
            {
                obj.insert("candidate_svg".to_owned(), json!(svg));
            }
            let (status, _, bytes) =
                router
                    .factory_mut()?
                    .dispatch_json("POST", "/v1/graphics/svg", Some(&payload));
            if !(200..300).contains(&status) {
                return Err(format!(
                    "POST /v1/graphics/svg returned HTTP {status}: {}",
                    String::from_utf8_lossy(&bytes).trim()
                ));
            }
            let dest = explicit_out.unwrap_or_else(|| out_dir.join("graphic.svg"));
            std::fs::write(&dest, &bytes)
                .map_err(|e| format!("failed to write SVG `{}`: {e}", dest.display()))?;
            json!({
                "modality": "svg_generate",
                "output_path": dest.display().to_string(),
                "bytes": bytes.len(),
            })
            .to_string()
        }
        "video_generate" => {
            let prompt = req_str(args, "prompt")?;
            let format = args.get("format").and_then(Value::as_str).unwrap_or("mp4");
            let payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("wan2.1"),
                "prompt": prompt,
                "width": args.get("width").and_then(Value::as_u64).unwrap_or(128),
                "height": args.get("height").and_then(Value::as_u64).unwrap_or(128),
                "num_frames": args.get("num_frames").and_then(Value::as_u64).unwrap_or(8),
                "fps": args.get("fps").and_then(Value::as_u64).unwrap_or(8),
                "format": format,
                "steps": args.get("steps").and_then(Value::as_u64).unwrap_or(4),
                "stream": false,
            });
            let (job, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/videos/generations",
                Some(&payload),
            )?;
            let dest = explicit_out.unwrap_or_else(|| out_dir.join(format!("video.{format}")));
            save_async_media_artifact(router, "video_generate", &job, &dest)?
        }
        "mesh_3d_generate" => {
            let prompt = req_str(args, "prompt")?;
            let format = args.get("format").and_then(Value::as_str).unwrap_or("glb");
            let payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("triposr"),
                "prompt": prompt,
                "format": format,
                "steps": args.get("steps").and_then(Value::as_u64).unwrap_or(4),
                "stream": false,
            });
            let (job, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/3d/generations",
                Some(&payload),
            )?;
            let dest = explicit_out.unwrap_or_else(|| out_dir.join(format!("mesh.{format}")));
            save_async_media_artifact(router, "mesh_3d_generate", &job, &dest)?
        }
        "vision_analyze" => {
            let image_uri = load_image_data_uri(args)?;
            let task = args
                .get("vision_task")
                .and_then(Value::as_str)
                .unwrap_or("detections");
            let route = match task {
                "detections" => "/v1/vision/detections",
                "segmentations" => "/v1/vision/segmentations",
                "depth" => "/v1/vision/depth",
                "ocr" => "/v1/vision/ocr",
                other => {
                    return Err(format!(
                        "unsupported vision_task `{other}` (expected detections, segmentations, depth, or ocr)"
                    ));
                }
            };
            let payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("sana-dit"),
                "image": image_uri,
            });
            let (resp, _) =
                router
                    .factory_mut()?
                    .dispatch_expect_json("POST", route, Some(&payload))?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        other => {
            return Err(format!("unsupported media_studio modality `{other}`"));
        }
    };

    let stats = TokenStats::from_texts(&args.to_string(), &summary);
    router.record_tool_stats("media_studio", stats);
    Ok(format!("{summary}\n\n{stats}"))
}

/// Runs `speech_audio` (`tts`, `transcribe`, `translate`, `audio_generate`, `diarize`,
/// `separate_stems`, `narrate`).
///
/// # Errors
/// Returns a descriptive error string on missing inputs or route failures.
#[allow(clippy::too_many_lines)]
pub fn call_speech_audio(router: &mut FleetRouter, args: &Value) -> Result<String, String> {
    let op = args
        .get("operation")
        .and_then(Value::as_str)
        .map_or("tts", str::trim);
    let out_dir = router.default_output_dir("audio");
    std::fs::create_dir_all(&out_dir).map_err(|e| {
        format!(
            "failed to create audio output dir `{}`: {e}",
            out_dir.display()
        )
    })?;
    let explicit_out = args
        .get("output_path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let summary = match op {
        "tts" => {
            let text = resolve_inline_or_path(args, "text")?;
            let voice = args.get("voice").and_then(Value::as_str).unwrap_or("alloy");
            let format = args
                .get("response_format")
                .and_then(Value::as_str)
                .unwrap_or("wav");
            let speed = args.get("speed").and_then(Value::as_f64).unwrap_or(1.0);
            let payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("kokoro-tts"),
                "input": text,
                "voice": voice,
                "response_format": format,
                "speed": speed,
                "stream": false,
            });
            let (status, headers, bytes) =
                router
                    .factory_mut()?
                    .dispatch_json("POST", "/v1/audio/speech", Some(&payload));
            if !(200..300).contains(&status) {
                return Err(format!(
                    "POST /v1/audio/speech returned HTTP {status}: {}",
                    String::from_utf8_lossy(&bytes).trim()
                ));
            }
            let dest = explicit_out.unwrap_or_else(|| out_dir.join(format!("speech.{format}")));
            std::fs::write(&dest, &bytes)
                .map_err(|e| format!("failed to write TTS audio `{}`: {e}", dest.display()))?;
            let c2pa = headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("x-c2pa-manifest-sha256"))
                .map(|(_, v)| v.as_str());
            serde_json::to_string_pretty(&json!({
                "operation": "tts",
                "voice": voice,
                "format": format,
                "bytes": bytes.len(),
                "output_path": dest.display().to_string(),
                "c2pa_manifest_sha256": c2pa,
            }))
            .unwrap_or_default()
        }
        "audio_generate" => {
            let prompt = req_str(args, "prompt")?;
            let format = args
                .get("response_format")
                .and_then(Value::as_str)
                .unwrap_or("wav");
            let payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("stable-audio"),
                "prompt": prompt,
                "duration_seconds": args.get("duration_seconds").and_then(Value::as_f64).unwrap_or(2.0),
                "seed": args.get("seed").and_then(Value::as_u64).unwrap_or(42),
                "steps": args.get("steps").and_then(Value::as_u64).unwrap_or(4),
                "response_format": format,
                "stream": false,
            });
            let (status, _, bytes) = router.factory_mut()?.dispatch_json(
                "POST",
                "/v1/audio/generations",
                Some(&payload),
            );
            if !(200..300).contains(&status) {
                return Err(format!(
                    "POST /v1/audio/generations returned HTTP {status}: {}",
                    String::from_utf8_lossy(&bytes).trim()
                ));
            }
            let dest = explicit_out.unwrap_or_else(|| out_dir.join(format!("generated.{format}")));
            std::fs::write(&dest, &bytes)
                .map_err(|e| format!("failed to write audio `{}`: {e}", dest.display()))?;
            json!({
                "operation": "audio_generate",
                "format": format,
                "bytes": bytes.len(),
                "output_path": dest.display().to_string(),
            })
            .to_string()
        }
        "transcribe" => {
            let b64 = load_audio_base64(args)?;
            let payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("whisper-tiny"),
                "audio_base64": b64,
            });
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/audio/transcriptions",
                Some(&payload),
            )?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        "translate" => {
            let b64 = load_audio_base64(args)?;
            let payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("whisper-tiny"),
                "audio_base64": b64,
            });
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/audio/translations",
                Some(&payload),
            )?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        "diarize" => {
            let b64 = load_audio_base64(args)?;
            let payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("whisper-tiny"),
                "audio_base64": b64,
            });
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/audio/diarizations",
                Some(&payload),
            )?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        "separate_stems" => {
            let b64 = load_audio_base64(args)?;
            let payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("stable-audio"),
                "audio_base64": b64,
            });
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/audio/separations",
                Some(&payload),
            )?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        "narrate" => {
            let work_id = args
                .get("work_id")
                .and_then(Value::as_str)
                .unwrap_or("doc-1");
            let max_chapter = args
                .get("max_chapter")
                .and_then(Value::as_u64)
                .unwrap_or(10);
            let segments = if let Some(arr) = args.get("segments").and_then(Value::as_array) {
                Value::Array(arr.clone())
            } else {
                let text = resolve_inline_or_path(args, "text")?;
                json!([{ "chapter": 1, "paragraph": 0, "text": text }])
            };
            let payload = json!({
                "work_id": work_id,
                "spoiler_boundary": {
                    "work_id": work_id,
                    "max_chapter": max_chapter,
                    "max_paragraph": args.get("max_paragraph").and_then(Value::as_u64).unwrap_or(100),
                    "max_media_timestamp_ms": Value::Null,
                },
                "segments": segments,
            });
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/literature/narrate",
                Some(&payload),
            )?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        other => {
            return Err(format!(
                "unsupported speech_audio operation `{other}` (expected tts, transcribe, translate, audio_generate, diarize, separate_stems, or narrate)"
            ));
        }
    };

    let stats = TokenStats::from_texts(&args.to_string(), &summary);
    router.record_tool_stats("speech_audio", stats);
    Ok(format!("{summary}\n\n{stats}"))
}

/// Runs `plan_tasks`: deterministic critical-path DAG scheduling (`/v1/optimize/solve`) and/or
/// structured LLM execution-plan synthesis via `TaskKind::Planning`.
///
/// # Errors
/// Returns a descriptive error string when neither `tasks` nor `goal`/`instruction` is provided or
/// when scheduling fails.
#[allow(clippy::too_many_lines)]
pub fn call_plan_tasks(router: &mut FleetRouter, args: &Value) -> Result<String, String> {
    let goal = args
        .get("goal")
        .or_else(|| args.get("instruction"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let tasks_arr = args
        .get("tasks")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty());

    if goal.is_none() && tasks_arr.is_none() {
        return Err("provide at least one of `tasks` (non-empty array) or `goal`".to_owned());
    }

    let num_workers = args
        .get("num_workers")
        .and_then(Value::as_u64)
        .unwrap_or(2)
        .max(1);
    let mut result = json!({});

    if let Some(tasks) = tasks_arr {
        let mut dag_tasks = Vec::with_capacity(tasks.len());
        let mut edge_count = 0_usize;
        let mut labels = Vec::with_capacity(tasks.len());
        for (idx, t) in tasks.iter().enumerate() {
            if let Some(name) = t.as_str() {
                let preds = if idx > 0 {
                    vec![(idx - 1) as u64]
                } else {
                    Vec::new()
                };
                edge_count = edge_count.saturating_add(preds.len());
                labels.push(json!({ "task_id": idx as u64, "name": name }));
                dag_tasks.push(json!({
                    "task_id": idx as u64,
                    "duration_by_worker": vec![1.0_f64; usize::try_from(num_workers).unwrap_or(2)],
                    "predecessors": preds,
                    "priority_weight": 1.0,
                }));
            } else {
                let id = t
                    .get("task_id")
                    .or_else(|| t.get("id"))
                    .and_then(Value::as_u64)
                    .unwrap_or(idx as u64);
                let preds: Vec<u64> = t
                    .get("predecessors")
                    .or_else(|| t.get("dependencies"))
                    .and_then(Value::as_array)
                    .map(|arr| arr.iter().filter_map(Value::as_u64).collect())
                    .unwrap_or_default();
                edge_count = edge_count.saturating_add(preds.len());
                let durations =
                    if let Some(durs) = t.get("duration_by_worker").and_then(Value::as_array) {
                        Value::Array(durs.clone())
                    } else {
                        let dur = t.get("duration").and_then(Value::as_f64).unwrap_or(1.0);
                        Value::Array(vec![json!(dur); usize::try_from(num_workers).unwrap_or(2)])
                    };
                if let Some(name) = t.get("name").and_then(Value::as_str) {
                    labels.push(json!({ "task_id": id, "name": name }));
                }
                dag_tasks.push(json!({
                    "task_id": id,
                    "duration_by_worker": durations,
                    "predecessors": preds,
                    "priority_weight": t.get("priority_weight").and_then(Value::as_f64).unwrap_or(1.0),
                }));
            }
        }
        let payload = json!({
            "spec": {
                "kind": "dag_scheduling",
                "node_count": dag_tasks.len(),
                "edge_count": edge_count,
                "objective_weights": [1.0],
                "time_budget_ms": args.get("time_budget_ms").and_then(Value::as_u64).unwrap_or(500),
            },
            "dag_tasks": dag_tasks,
            "num_workers": num_workers,
        });
        let (resp, _) = router.factory_mut()?.dispatch_expect_json(
            "POST",
            "/v1/optimize/solve",
            Some(&payload),
        )?;
        if let Some(obj) = result.as_object_mut() {
            obj.insert("schedule".to_owned(), resp);
            if !labels.is_empty() {
                obj.insert("task_labels".to_owned(), Value::Array(labels));
            }
        }
    }

    if let Some(goal_text) = goal {
        let context = if let Some(sched) = result.get("schedule") {
            format!(
                "Deterministic DAG schedule:\n{}",
                serde_json::to_string_pretty(sched).unwrap_or_default()
            )
        } else {
            String::new()
        };
        let req = AssistRequest {
            task_kind: TaskKind::Planning,
            instruction: goal_text,
            input: &context,
            prefer_host: args.get("prefer_host").and_then(Value::as_str),
            model: args.get("model").and_then(Value::as_str),
            enable_thinking: Some(false),
            include_thinking: None,
            repeat_penalty_millis: None,
            raw_prompt: None,
            ignore_eos: None,
            max_tokens: args
                .get("max_tokens")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(768),
        };
        match router.assist("plan_tasks", &req) {
            Ok(out) => {
                if let Some(obj) = result.as_object_mut() {
                    obj.insert("plan".to_owned(), json!(out.text.trim()));
                    obj.insert("plan_backend".to_owned(), json!(out.backend));
                    obj.insert("plan_latency_ms".to_owned(), json!(out.latency_ms));
                }
            }
            Err(e) => {
                if tasks_arr.is_none() {
                    return Err(e);
                }
                if let Some(obj) = result.as_object_mut() {
                    obj.insert("plan_error".to_owned(), json!(e));
                }
            }
        }
    }

    let summary = serde_json::to_string_pretty(&result).unwrap_or_else(|_| result.to_string());
    let stats = TokenStats::from_texts(&args.to_string(), &summary);
    router.record_tool_stats("plan_tasks", stats);
    Ok(format!("{summary}\n\n{stats}"))
}

/// Runs `decision_plan` (`dag_schedule`, `route_cvrp`, `machine_infer`, `guardrail_audit`,
/// `robotics_act`).
///
/// # Errors
/// Returns a descriptive error string on missing inputs or validation/policy rejections.
#[allow(clippy::too_many_lines)]
pub fn call_decision_plan(router: &mut FleetRouter, args: &Value) -> Result<String, String> {
    let op = args
        .get("operation")
        .and_then(Value::as_str)
        .map_or("dag_schedule", str::trim);

    let summary = match op {
        "dag_schedule" => {
            let tasks = args
                .get("tasks")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty())
                .ok_or_else(|| "`tasks` must be a non-empty array".to_owned())?;
            let num_workers = args
                .get("num_workers")
                .and_then(Value::as_u64)
                .unwrap_or(2)
                .max(1);
            let mut dag_tasks = Vec::with_capacity(tasks.len());
            let mut edge_count = 0_usize;
            for (idx, t) in tasks.iter().enumerate() {
                let id = t
                    .get("task_id")
                    .and_then(Value::as_u64)
                    .unwrap_or(idx as u64);
                let preds: Vec<u64> = t
                    .get("predecessors")
                    .or_else(|| t.get("dependencies"))
                    .and_then(Value::as_array)
                    .map(|arr| arr.iter().filter_map(Value::as_u64).collect())
                    .unwrap_or_default();
                edge_count = edge_count.saturating_add(preds.len());
                let durations =
                    if let Some(durs) = t.get("duration_by_worker").and_then(Value::as_array) {
                        Value::Array(durs.clone())
                    } else {
                        let dur = t.get("duration").and_then(Value::as_f64).unwrap_or(1.0);
                        Value::Array(vec![json!(dur); usize::try_from(num_workers).unwrap_or(2)])
                    };
                dag_tasks.push(json!({
                    "task_id": id,
                    "duration_by_worker": durations,
                    "predecessors": preds,
                    "priority_weight": t.get("priority_weight").and_then(Value::as_f64).unwrap_or(1.0),
                }));
            }
            let payload = json!({
                "spec": {
                    "kind": "dag_scheduling",
                    "node_count": dag_tasks.len(),
                    "edge_count": edge_count,
                    "objective_weights": [1.0],
                    "time_budget_ms": args.get("time_budget_ms").and_then(Value::as_u64).unwrap_or(500),
                },
                "dag_tasks": dag_tasks,
                "num_workers": num_workers,
            });
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/optimize/solve",
                Some(&payload),
            )?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        "route_cvrp" => {
            let vrp = args.get("vrp").cloned().ok_or_else(|| {
                "`vrp` object (coords, demands, vehicle_capacity, depot_index) is required"
                    .to_owned()
            })?;
            let n_nodes = vrp
                .get("coords")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            let payload = json!({
                "spec": {
                    "kind": "vrp",
                    "node_count": n_nodes,
                    "edge_count": n_nodes.saturating_mul(n_nodes.saturating_sub(1)),
                    "objective_weights": [1.0],
                    "time_budget_ms": args.get("time_budget_ms").and_then(Value::as_u64).unwrap_or(500),
                },
                "vrp": vrp,
            });
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/optimize/solve",
                Some(&payload),
            )?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        "machine_infer" => {
            let model = args
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("decision-transformer");
            let mut payload = args
                .get("payload")
                .cloned()
                .unwrap_or_else(|| json!({ "model": model }));
            if let Some(obj) = payload.as_object_mut() {
                obj.entry("model").or_insert_with(|| json!(model));
            }
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/machine/infer",
                Some(&payload),
            )?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        "guardrail_audit" => {
            let input = resolve_inline_or_path(args, "text")?;
            let mut payload = json!({
                "model": args.get("model").and_then(Value::as_str).unwrap_or("shieldgemma"),
                "input": input,
            });
            if let Some(obj) = payload.as_object_mut() {
                if let Some(tc) = args.get("tool_calls_json").and_then(Value::as_str) {
                    obj.insert("tool_calls_json".to_owned(), json!(tc));
                }
                if let Some(th) = args.get("threshold").and_then(Value::as_f64) {
                    obj.insert("threshold".to_owned(), json!(th));
                }
            }
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/guardrail/evaluate",
                Some(&payload),
            )?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        "robotics_act" => {
            let payload = args.get("payload").cloned().ok_or_else(|| {
                "`payload` JSON matching Se3TrajectoryChunk is required".to_owned()
            })?;
            let (resp, _) = router.factory_mut()?.dispatch_expect_json(
                "POST",
                "/v1/robotics/act",
                Some(&payload),
            )?;
            serde_json::to_string_pretty(&resp).unwrap_or_else(|_| resp.to_string())
        }
        other => {
            return Err(format!(
                "unsupported decision_plan operation `{other}` (expected dag_schedule, route_cvrp, machine_infer, guardrail_audit, or robotics_act)"
            ));
        }
    };

    let stats = TokenStats::from_texts(&args.to_string(), &summary);
    router.record_tool_stats("decision_plan", stats);
    Ok(format!("{summary}\n\n{stats}"))
}

fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("`{key}` is required and cannot be empty"))
}

fn resolve_inline_or_path(args: &Value, key: &str) -> Result<String, String> {
    if let Some(val) = args
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        return Ok(val.to_owned());
    }
    if let Some(p) = args
        .get("path")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        return std::fs::read_to_string(p).map_err(|e| format!("failed to read `{p}`: {e}"));
    }
    Err(format!("either `{key}` or `path` is required"))
}

fn resolve_research_docs(args: &Value, query: &str) -> Result<Vec<String>, String> {
    if let Some(arr) = args.get("documents").and_then(Value::as_array) {
        let docs: Vec<String> = arr
            .iter()
            .filter_map(Value::as_str)
            .map(ToOwned::to_owned)
            .collect();
        if !docs.is_empty() {
            return Ok(docs);
        }
    }
    if let Some(p) = args
        .get("path")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        let pattern = args
            .get("pattern")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(query);
        let opts = GrepOptions {
            pattern: pattern.to_owned(),
            context_lines: 3,
            max_matches: 20,
            case_insensitive: true,
        };
        let path = Path::new(p);
        let res = if path.is_dir() {
            grep_directory(path, &opts, args.get("file_ext").and_then(Value::as_str))
                .map_err(|e| e.to_string())?
        } else {
            let text =
                std::fs::read_to_string(path).map_err(|e| format!("failed to read `{p}`: {e}"))?;
            grep_context(&text, &opts)
        };
        let chunks: Vec<String> = res
            .text
            .split("\n--\n")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        if !chunks.is_empty() {
            return Ok(chunks);
        }
    }
    Err("provide non-empty `documents` array or a `path` containing matching context".to_owned())
}

fn resolve_optional_scad_source(args: &Value) -> Result<Option<String>, String> {
    if let Some(src) = args
        .get("scad_source")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        return Ok(Some(src.to_owned()));
    }
    if let Some(p) = args
        .get("scad_path")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        return std::fs::read_to_string(p)
            .map(Some)
            .map_err(|e| format!("failed to read scad_path `{p}`: {e}"));
    }
    Ok(None)
}

/// Extracts fenced OpenSCAD/code blocks when present, strips stray markdown fences, and drops
/// unsafe host-path `include`/`use`/`import`/`surface` directive lines.
#[must_use]
pub fn sanitize_llm_scad_source(raw: &str) -> String {
    let extracted = if let Some(fence_start) = raw.find("```") {
        let after_open = &raw[fence_start + 3..];
        let body_start = after_open.find('\n').map_or(0, |idx| idx + 1);
        let body = &after_open[body_start..];
        body.find("```").map_or(body, |end| &body[..end])
    } else {
        raw
    };
    let mut cleaned_lines = Vec::new();
    for line in extracted.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("include <")
            || lower.starts_with("include<")
            || lower.starts_with("use <")
            || lower.starts_with("use<")
            || lower.starts_with("import(")
            || lower.starts_with("surface(")
        {
            continue;
        }
        cleaned_lines.push(line);
    }
    cleaned_lines.join("\n").trim().to_owned()
}

fn resolve_scad_source(router: &mut FleetRouter, args: &Value) -> Result<(String, bool), String> {
    if let Some(src) = resolve_optional_scad_source(args)? {
        return Ok((src, false));
    }
    let prompt = req_str(args, "prompt")?;
    let req = AssistRequest {
        task_kind: TaskKind::CodeExplain,
        instruction: "Emit valid parametric OpenSCAD 2026.x code only (no markdown fences, no prose, no include/use/import/surface). Define top-level Customizer variables, balance all braces/parentheses/semicolons, and invoke the top-level module at the end.",
        input: prompt,
        prefer_host: None,
        model: None,
        enable_thinking: Some(false),
        include_thinking: None,
        repeat_penalty_millis: None,
        raw_prompt: None,
        ignore_eos: None,
        max_tokens: 1024,
    };
    if let Ok(out) = router.assist("cad_openscad", &req) {
        let sanitized = sanitize_llm_scad_source(&out.text);
        if sanitized.contains('(') && sanitized.contains(';') {
            return Ok((sanitized, true));
        }
    }
    Ok((
        format!(
            "// Parametric fallback generated for: {}\nwidth = 40; // [10:200]\ndepth = 30; // [10:200]\nheight = 12; // [4:100]\nwall = 2.4; // [1.2:6.0]\ndifference() {{\n  cube([width, depth, height]);\n  translate([wall, wall, wall]) cube([width - 2*wall, depth - 2*wall, height]);\n}}\n",
            prompt.replace('\n', " ")
        ),
        false,
    ))
}

fn load_image_data_uri(args: &Value) -> Result<String, String> {
    if let Some(uri) = args
        .get("image_data_uri")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        return Ok(uri.to_owned());
    }
    let path_str = req_str(args, "input_image_path")?;
    let bytes = std::fs::read(path_str).map_err(|e| format!("failed to read `{path_str}`: {e}"))?;
    let ext = Path::new(path_str)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("png")
        .to_ascii_lowercase();
    let mime = match ext.as_str() {
        "webp" => "image/webp",
        "bmp" => "image/bmp",
        "ppm" => "image/x-portable-pixmap",
        _ => "image/png",
    };
    Ok(format!(
        "data:{mime};base64,{}",
        BASE64_STANDARD.encode(bytes)
    ))
}

fn load_audio_base64(args: &Value) -> Result<String, String> {
    if let Some(b64) = args
        .get("audio_base64")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        return Ok(b64.to_owned());
    }
    let path_str = req_str(args, "input_audio_path")?;
    let bytes = std::fs::read(path_str).map_err(|e| format!("failed to read `{path_str}`: {e}"))?;
    Ok(BASE64_STANDARD.encode(bytes))
}

fn save_image_response(dest: &Path, resp: &Value) -> Result<String, String> {
    let b64 = resp
        .pointer("/data/0/b64_json")
        .and_then(Value::as_str)
        .ok_or_else(|| "image response missing data[0].b64_json".to_owned())?;
    let bytes = BASE64_STANDARD
        .decode(b64)
        .map_err(|e| format!("invalid base64 image payload: {e}"))?;
    std::fs::write(dest, &bytes)
        .map_err(|e| format!("failed to write image `{}`: {e}", dest.display()))?;
    Ok(serde_json::to_string_pretty(&json!({
        "output_path": dest.display().to_string(),
        "bytes": bytes.len(),
        "c2pa_manifest_sha256": resp.pointer("/c2pa_manifest/manifest_sha256"),
    }))
    .unwrap_or_default())
}

fn save_async_media_artifact(
    router: &mut FleetRouter,
    modality: &str,
    job: &Value,
    dest: &Path,
) -> Result<String, String> {
    let artifact_url = job
        .get("artifact_url")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{modality} job missing artifact_url: {job}"))?;
    let bytes = router.factory_mut()?.fetch_blob(artifact_url)?;
    std::fs::write(dest, &bytes).map_err(|e| {
        format!(
            "failed to write {modality} artifact `{}`: {e}",
            dest.display()
        )
    })?;
    Ok(serde_json::to_string_pretty(&json!({
        "modality": modality,
        "job_id": job.get("id"),
        "status": job.get("status"),
        "artifact_sha256": job.get("artifact_sha256"),
        "bytes": bytes.len(),
        "output_path": dest.display().to_string(),
    }))
    .unwrap_or_default())
}

fn compact_embedding_summary(resp: &Value) -> String {
    #[allow(clippy::cast_possible_truncation)]
    let items: Vec<Vec<f32>> = resp
        .get("data")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .map(|entry| {
                    entry
                        .get("embedding")
                        .and_then(Value::as_array)
                        .map(|v| {
                            v.iter()
                                .filter_map(|x| x.as_f64().map(|f| f as f32))
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect()
        })
        .unwrap_or_default();
    let dims = items.first().map_or(0, Vec::len);
    let mut sims = Vec::new();
    if items.len() >= 2 {
        let base = &items[0];
        for (idx, vec) in items.iter().enumerate().skip(1) {
            sims.push(json!({ "pair": format!("0-{idx}"), "cosine": cosine_sim(base, vec) }));
        }
    }
    serde_json::to_string_pretty(&json!({
        "model": resp.get("model"),
        "count": items.len(),
        "dimensions": dims,
        "usage": resp.get("usage"),
        "pairwise_cosine_vs_0": sims,
    }))
    .unwrap_or_default()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0_f32;
    let mut na = 0.0_f32;
    let mut nb = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-12 { dot / denom } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::router::McpRouterConfig;

    #[cfg_attr(miri, ignore)]
    #[test]
    fn factory_dispatcher_executes_research_cad_media_speech_and_decision_tools() {
        let mut router = FleetRouter::new(McpRouterConfig::default());
        let tmp = std::env::temp_dir().join(format!("jero-factory-unit-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);

        let rerank = call_deep_research(
            &mut router,
            &json!({
                "operation": "rerank",
                "query": "bounded memlock",
                "documents": ["unrelated text", "RLIMIT_MEMLOCK caps locked memory"],
                "top_n": 2
            }),
        )
        .expect("rerank ok");
        assert!(rerank.contains("results"));

        let cad = call_cad_openscad(
            &mut router,
            &json!({
                "operation": "synthesize",
                "revision_id": "v01",
                "scad_source": "cube([12, 12, 12]);",
                "output_dir": tmp.join("cad").display().to_string()
            }),
        )
        .expect("cad ok");
        assert!(cad.contains("step_topology"));

        let img = call_media_studio(
            &mut router,
            &json!({
                "modality": "image_generate",
                "prompt": "minimal circuit badge",
                "size": "64x64",
                "steps": 2,
                "output_path": tmp.join("out.png").display().to_string()
            }),
        )
        .expect("img ok");
        assert!(img.contains("out.png"));

        let tts = call_speech_audio(
            &mut router,
            &json!({
                "operation": "tts",
                "text": "Factory ready.",
                "voice": "alloy",
                "output_path": tmp.join("tts.wav").display().to_string()
            }),
        )
        .expect("tts ok");
        assert!(tts.contains("tts.wav"));

        let plan = call_decision_plan(
            &mut router,
            &json!({
                "operation": "dag_schedule",
                "num_workers": 2,
                "tasks": [
                    {"task_id": 0, "duration": 2.0, "predecessors": []},
                    {"task_id": 1, "duration": 3.0, "predecessors": [0]}
                ]
            }),
        )
        .expect("dag ok");
        assert!(plan.contains("makespan"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn sanitize_llm_scad_strips_fences_prose_and_unsafe_directives() {
        let raw = "Here is your part:\n```openscad\ninclude <evil.scad>\nuse <lib.scad>\nimport(\"a.stl\");\nsurface(\"b.png\");\nwidth = 40;\ncube([width, 20, 10]);\n```\nHope this helps.";
        let cleaned = sanitize_llm_scad_source(raw);
        assert_eq!(cleaned, "width = 40;\ncube([width, 20, 10]);");
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn plan_tasks_schedules_string_and_object_dags_without_llm() {
        let mut router = FleetRouter::new(McpRouterConfig::default());
        let str_plan = call_plan_tasks(
            &mut router,
            &json!({
                "tasks": ["fmt", "clippy", "test"],
                "num_workers": 2
            }),
        )
        .expect("string dag ok");
        assert!(str_plan.contains("makespan"));
        assert!(str_plan.contains("task_labels"));

        let obj_plan = call_plan_tasks(
            &mut router,
            &json!({
                "goal": "Run CI checks",
                "tasks": [
                    {"task_id": 0, "name": "fmt", "duration": 1.0, "predecessors": []},
                    {"task_id": 1, "name": "test", "duration": 2.0, "predecessors": [0]}
                ],
                "num_workers": 2
            }),
        )
        .expect("object dag graceful fallback ok");
        assert!(obj_plan.contains("makespan"));
        assert!(obj_plan.contains("plan_error"));
    }
}

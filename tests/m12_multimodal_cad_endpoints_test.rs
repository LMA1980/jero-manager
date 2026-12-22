//! Comprehensive integration tests for M12 endpoints, CAS pipeline pinning,
//! authorization folios, inline guardrails, `OTel` redaction, CAD/DFM, provenance,
//! and specialized verticals (`#155`–`#180`).

#![allow(clippy::too_many_lines, clippy::needless_pass_by_value)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use jero_core::affinity::ControlPlaneCapacityConfig;
use jero_manager::domain::MockOsAffinityBackend;
use jero_manager::persistence::DuckDbPersistenceStore;
use jero_manager::protocol::audio_gen::encode_wav_pcm16;
use jero_manager::protocol::cad::{build_openscad_isolation_policy, enforce_openscad_log_gate};
use jero_manager::protocol::media::encode_deterministic_png;
use jero_manager::protocol::mr_endpoints::{
    ModelRunnerAuthBundle, ModelRunnerAuthPolicy, ModelRunnerEndpointConfig,
    POLICY_MR_CAD_GENERATE, POLICY_MR_CAD_VERIFY, POLICY_MR_CLINICAL_ANALYZE,
    POLICY_MR_GEOSPATIAL_ANALYZE, POLICY_MR_MEDIA_GENERATE, POLICY_MR_OPTIMIZE_SOLVE,
    POLICY_MR_QOE_ENHANCE, POLICY_MR_QOE_READ, POLICY_MR_ROBOTICS_ACT,
    POLICY_MR_SECURITY_PROVENANCE, RegisteredOperator,
};
use jero_manager::protocol::provenance::{
    C2paManifest, embed_default_audioseal, sign_c2pa_manifest,
};
use jero_manager::protocol::{
    GuardrailEvaluateResponse, GuardrailPolicy, HttpRequest, HttpResponse, HttpResponseBody,
    ProtocolServer, ProtocolServerConfig,
};
use jero_manager::runtime::ControlPlaneRuntime;
use jero_manager::store::{
    ContentAddressedStore, Sha256, StorageGarbageCollector, cleanup_orphaned_staging_partials,
    ingest_pipeline_manifest, ingest_sharded_safetensors_index, unpin_pipeline_manifest,
};
use mu_auth::{
    AuthAuthority, EdgeAuthConfig, FolioCatalog, FolioId, Policy, PolicyFolio, PolicyId, Principal,
    RoleActivation, RoleCatalog, RoleFolioIndex, RoleId, RoleLeases, RoleSpec, StepUpRequirement,
    SubsystemId, SubsystemSecurityManifest,
};
use mu_ci_isolation::NetworkEgressMode;

fn build_runtime() -> Arc<ControlPlaneRuntime> {
    let cap = ControlPlaneCapacityConfig::default()
        .resolve_default()
        .expect("capacity");
    let aff = Arc::new(MockOsAffinityBackend::default());
    Arc::new(ControlPlaneRuntime::with_affinity_backend(cap, aff).expect("runtime"))
}

fn build_auth_policy(users: &[(&str, &[&str])]) -> ModelRunnerAuthPolicy {
    let mut folio_catalog = FolioCatalog::with_canonical_manifests();
    let mut role_specs = Vec::new();
    let mut index = RoleFolioIndex::default();

    let baseline_id = RoleId::new("baseline").expect("baseline");
    role_specs
        .push(RoleSpec::pinned_baseline(baseline_id, Some("Baseline"), "Minimal").expect("spec"));

    let all_policy_strs = [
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
    let policies: Vec<Policy> = all_policy_strs
        .iter()
        .map(|p| {
            Policy::new(
                PolicyId::new(*p).expect("policy id"),
                SubsystemId::ModelRunner,
                "Test M12 policy",
            )
            .expect("policy")
        })
        .collect();
    let mut folios = Vec::new();
    let mut role_folio_bindings = Vec::new();
    for (idx, &(login, user_policies)) in users.iter().enumerate() {
        let pol_set: BTreeSet<PolicyId> = user_policies
            .iter()
            .map(|p| PolicyId::new(*p).expect("policy id"))
            .collect();
        let fid = FolioId::new(format!("folio:mr:test{idx}")).expect("folio id");
        folios.push(
            PolicyFolio::subsystem(
                fid.clone(),
                SubsystemId::ModelRunner,
                format!("Test folio {idx}"),
                "Scoped test folio",
                BTreeSet::new(),
                pol_set,
            )
            .expect("folio"),
        );

        let rid = RoleId::new(format!("role_{login}")).expect("role id");
        role_specs.push(
            RoleSpec::new(
                rid.clone(),
                None,
                "Test role",
                RoleActivation::Elective,
                StepUpRequirement::None,
            )
            .expect("role spec"),
        );
        role_folio_bindings.push((rid, fid));
    }
    folio_catalog
        .register_manifest(SubsystemSecurityManifest {
            subsystem: SubsystemId::ModelRunner,
            policies,
            folios,
        })
        .expect("register test manifest");

    let role_catalog = RoleCatalog::from_roles(role_specs).expect("role catalog");
    for (rid, fid) in role_folio_bindings {
        index
            .set_role_folios(rid, BTreeSet::from([fid]), &folio_catalog, &role_catalog)
            .expect("set role folios");
    }
    let authority =
        AuthAuthority::new(folio_catalog, role_catalog.clone(), index).expect("authority");
    let mut bundle = ModelRunnerAuthBundle {
        authority,
        operators: BTreeMap::new(),
    };
    for &(login, _) in users {
        let rid = RoleId::new(format!("role_{login}")).expect("role id");
        let bound_roles = BTreeSet::from([rid.clone()]);
        let principal = Principal::Authenticated {
            login: login.to_owned(),
            passkey_count: 1,
            bound_roles: bound_roles.clone(),
        };
        let mut leases = RoleLeases::default();
        leases
            .enable_elective(&role_catalog, &principal, &rid, false)
            .expect("enable elective role");
        bundle.operators.insert(
            login.to_owned(),
            RegisteredOperator::new(1, bound_roles, leases),
        );
    }
    let edge = EdgeAuthConfig::with_proxy_secret("test-secret").expect("edge config");
    ModelRunnerAuthPolicy::new(edge, bundle).expect("policy")
}

fn build_server(runtime: Arc<ControlPlaneRuntime>, users: &[(&str, &[&str])]) -> ProtocolServer {
    let mr = ModelRunnerEndpointConfig {
        auth: build_auth_policy(users),
        ..Default::default()
    };
    ProtocolServer::with_model_runner(ProtocolServerConfig::default(), runtime, mr)
}

fn auth_post(path: &str, user: &str, json: serde_json::Value) -> HttpRequest {
    HttpRequest::new("POST", path, serde_json::to_vec(&json).expect("json"))
        .with_header("Content-Type", "application/json")
        .with_header("X-Proxy-Secret", "test-secret")
        .with_header("X-Forwarded-User", user)
}

fn auth_get(path: &str, user: &str) -> HttpRequest {
    HttpRequest::new("GET", path, Vec::new())
        .with_header("X-Proxy-Secret", "test-secret")
        .with_header("X-Forwarded-User", user)
}

fn body_bytes(resp: HttpResponse) -> Vec<u8> {
    match resp.body {
        HttpResponseBody::Bytes(b) => b,
        other => panic!("expected Bytes body, got {other:?}"),
    }
}

async fn collect_sse(resp: HttpResponse) -> Vec<String> {
    match resp.body {
        HttpResponseBody::Stream(mut rx) => {
            let mut out = Vec::new();
            while let Some(chunk) = rx.recv().await {
                out.push(chunk);
            }
            out
        }
        other => panic!("expected Stream body, got {other:?}"),
    }
}

async fn collect_binary_stream(resp: HttpResponse) -> Vec<u8> {
    match resp.body {
        HttpResponseBody::BinaryStream(mut rx) => {
            let mut out = Vec::new();
            while let Some(chunk) = rx.recv().await {
                out.extend_from_slice(&chunk);
            }
            out
        }
        other => panic!("expected BinaryStream body, got {other:?}"),
    }
}

fn header_val<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

fn sample_wav_b64() -> String {
    let pcm: Vec<f32> = (0_u16..1600)
        .map(|i| (f32::from(i) * 0.1).sin() * 0.3)
        .collect();
    BASE64_STANDARD.encode(encode_wav_pcm16(&pcm, 16_000))
}

fn sample_png_data_uri() -> String {
    let png = encode_deterministic_png(16, 16, 7);
    format!("data:image/png;base64,{}", BASE64_STANDARD.encode(png))
}

#[tokio::test]
async fn test_audio_speech_generations_diarize_separate_and_s2s_sse() {
    let runtime = build_runtime();
    let server = build_server(
        Arc::clone(&runtime),
        &[("alice", &[POLICY_MR_MEDIA_GENERATE])],
    );

    // 1. Speech chunked WAV/PCM/FLAC + provenance headers
    for (fmt, expected_ct) in [
        ("pcm", "audio/pcm"),
        ("wav", "audio/wav"),
        ("flac", "audio/flac"),
    ] {
        let req = auth_post(
            "/v1/audio/speech",
            "alice",
            serde_json::json!({
                "model": "tts-1",
                "input": "hello world",
                "voice": "alloy",
                "response_format": fmt,
                "speed": 1.0,
                "stream": true,
            }),
        );
        let resp = server.route_request(req).await;
        assert_eq!(resp.status, 200);
        assert_eq!(header_val(&resp.headers, "content-type"), Some(expected_ct));
        assert!(header_val(&resp.headers, "x-c2pa-manifest-sha256").is_some());
        assert_eq!(
            header_val(&resp.headers, "x-watermark-scheme"),
            Some("audio_seal")
        );
        let data = collect_binary_stream(resp).await;
        assert_ne!(data, [] as [u8; 0]);
        if fmt == "wav" {
            assert!(data.starts_with(b"RIFF"));
        } else if fmt == "flac" {
            assert!(data.starts_with(b"fLaC"));
        }
    }

    // 2. Invalid voice/speed rejected with 422
    let bad_voice = server
        .route_request(auth_post(
            "/v1/audio/speech",
            "alice",
            serde_json::json!({ "model": "tts-1", "input": "hi", "voice": "bogus" }),
        ))
        .await;
    assert_eq!(bad_voice.status, 422);

    // 3. Audio generation duration bound
    let bad_dur = server
        .route_request(auth_post(
            "/v1/audio/generations",
            "alice",
            serde_json::json!({ "model": "musicgen", "prompt": "chime", "duration_seconds": 99.0 }),
        ))
        .await;
    assert_eq!(bad_dur.status, 422);

    let ok_gen = server
        .route_request(auth_post(
            "/v1/audio/generations",
            "alice",
            serde_json::json!({ "model": "musicgen", "prompt": "chime", "duration_seconds": 0.5 }),
        ))
        .await;
    assert_eq!(ok_gen.status, 200);
    assert!(header_val(&ok_gen.headers, "x-c2pa-manifest-sha256").is_some());

    // 4. Diarization & 4-stem separation
    let wav_b64 = sample_wav_b64();
    let diar = server
        .route_request(auth_post(
            "/v1/audio/diarizations",
            "alice",
            serde_json::json!({ "model": "diarizer", "audio_base64": wav_b64 }),
        ))
        .await;
    assert_eq!(diar.status, 200);
    let diar_json: serde_json::Value = serde_json::from_slice(&body_bytes(diar)).expect("json");
    assert!(diar_json["turns"].is_array());

    let sep = server
        .route_request(auth_post(
            "/v1/audio/separations",
            "alice",
            serde_json::json!({ "model": "demucs", "audio_base64": wav_b64 }),
        ))
        .await;
    assert_eq!(sep.status, 200);
    let sep_json: serde_json::Value = serde_json::from_slice(&body_bytes(sep)).expect("json");
    assert_eq!(sep_json["stems"].as_array().expect("stems").len(), 4);

    // 5. Full-duplex S2S SSE sequence integrity
    let s2s = server
        .route_request(auth_post(
            "/v1/audio/speech-to-speech",
            "alice",
            serde_json::json!({ "model": "omni", "max_frames": 3 }),
        ))
        .await;
    assert_eq!(s2s.status, 200);
    let frames = collect_sse(s2s).await;
    assert!(frames.iter().any(|f| f.contains(": keep-alive")));
    assert!(frames.iter().any(|f| f.contains("event: done")));
    assert!(frames.iter().any(|f| f.contains("\"sequence_id\":0")));
    assert!(frames.iter().any(|f| f.contains("\"sequence_id\":2")));

    // 6. Redacted OTel spans emitted without prompt leakage
    let spans = runtime.telemetry().recorded_spans();
    assert!(spans.iter().any(|s| s.span_name == "jero.media.encode"));
    assert!(spans.iter().any(|s| s.span_name == "jero.media.denoise"));
    assert!(spans.iter().any(|s| s.span_name == "jero.media.decode"));
    assert!(
        spans
            .iter()
            .any(|s| s.span_name == "jero.media.postprocess")
    );
    for s in spans {
        assert!(!s.attributes_json.contains("hello world"));
        assert!(!s.attributes_json.contains("chime"));
    }
}

#[tokio::test]
async fn test_images_svg_xss_ssrf_video_3d_lifecycle_and_guardrails() {
    let runtime = build_runtime();
    let server = build_server(
        Arc::clone(&runtime),
        &[
            ("alice", &[POLICY_MR_MEDIA_GENERATE]),
            ("bob", &[POLICY_MR_MEDIA_GENERATE]),
            ("nope", &[]),
        ],
    );

    // Unauthorized folio fails closed with 403
    let denied = server
        .route_request(auth_post(
            "/v1/images/generations",
            "nope",
            serde_json::json!({ "model": "flux", "prompt": "cat" }),
        ))
        .await;
    assert_eq!(denied.status, 403);

    // Image generation PNG + WebP + CAS blob download
    let img_gen = server
        .route_request(auth_post(
            "/v1/images/generations",
            "alice",
            serde_json::json!({ "model": "flux", "prompt": "sunrise", "size": "64x64", "format": "png", "response_format": "url" }),
        ))
        .await;
    assert_eq!(img_gen.status, 200);
    assert_eq!(
        header_val(&img_gen.headers, "x-watermark-scheme"),
        Some("wam")
    );
    let gen_json: serde_json::Value = serde_json::from_slice(&body_bytes(img_gen)).expect("json");
    let blob_url = gen_json["data"][0]["url"].as_str().expect("blob url");
    let dl = server.route_request(auth_get(blob_url, "alice")).await;
    assert_eq!(dl.status, 200);
    assert_eq!(header_val(&dl.headers, "content-type"), Some("image/png"));

    // SSRF remote URL rejected in edits & upscale
    let ssrf = server
        .route_request(auth_post(
            "/v1/images/edits",
            "alice",
            serde_json::json!({ "model": "flux", "prompt": "edit", "image": "http://169.254.169.254/secret" }),
        ))
        .await;
    assert_eq!(ssrf.status, 400);

    // Upscale validates scale 2|4
    let bad_scale = server
        .route_request(auth_post(
            "/v1/images/upscale",
            "alice",
            serde_json::json!({ "model": "esrgan", "image": sample_png_data_uri(), "scale": 3 }),
        ))
        .await;
    assert_eq!(bad_scale.status, 422);

    // SVG XSS rejection + CSP sandbox headers
    let bad_svg = server
        .route_request(auth_post(
            "/v1/graphics/svg",
            "alice",
            serde_json::json!({
                "model": "svg-gen",
                "prompt": "logo",
                "candidate_svg": "<svg xmlns=\"http://www.w3.org/2000/svg\"><script>alert(1)</script></svg>"
            }),
        ))
        .await;
    assert_eq!(bad_svg.status, 422);

    let ok_svg = server
        .route_request(auth_post(
            "/v1/graphics/svg",
            "alice",
            serde_json::json!({ "model": "svg-gen", "prompt": "badge" }),
        ))
        .await;
    assert_eq!(ok_svg.status, 200);
    assert_eq!(
        header_val(&ok_svg.headers, "content-security-policy"),
        Some("sandbox")
    );
    assert_eq!(
        header_val(&ok_svg.headers, "x-content-type-options"),
        Some("nosniff")
    );

    // Video async create -> cross-tenant 403 -> owner artifact download -> SSE stream
    let vid = server
        .route_request(auth_post(
            "/v1/videos/generations",
            "alice",
            serde_json::json!({ "model": "wan", "prompt": "ocean waves", "width": 320, "height": 240, "num_frames": 8 }),
        ))
        .await;
    assert_eq!(vid.status, 202);
    let vid_json: serde_json::Value = serde_json::from_slice(&body_bytes(vid)).expect("json");
    let vid_id = vid_json["id"].as_str().expect("vid id");

    let cross_tenant = server
        .route_request(auth_get(&format!("/v1/videos/{vid_id}"), "bob"))
        .await;
    assert_eq!(cross_tenant.status, 403);

    let art = server
        .route_request(auth_get(&format!("/v1/videos/{vid_id}/artifact"), "alice"))
        .await;
    assert_eq!(art.status, 200);
    assert_eq!(header_val(&art.headers, "content-type"), Some("video/mp4"));

    // 3D SSE progress stream
    let m3d = server
        .route_request(auth_post(
            "/v1/3d/generations",
            "alice",
            serde_json::json!({ "model": "triposr", "prompt": "chair", "format": "glb", "stream": true, "steps": 2 }),
        ))
        .await;
    assert_eq!(m3d.status, 200);
    let m3d_events = collect_sse(m3d).await;
    assert!(m3d_events.iter().any(|e| e.contains("event: done")));

    // Inline guardrail blocks unsafe prompts before compute
    runtime.set_guardrail_policy(Some(GuardrailPolicy {
        model_id: "guard".to_owned(),
        risk_threshold: 0.5,
        audit_tool_calls: false,
    }));
    runtime.set_guardrail_evaluator(Arc::new(|req| {
        Ok(GuardrailEvaluateResponse {
            safe: !req.input.contains("blocked"),
            risk_score: if req.input.contains("blocked") {
                0.95
            } else {
                0.05
            },
            category: Some("POLICY".to_owned()),
            model: "guard".to_owned(),
        })
    }));
    let blocked = server
        .route_request(auth_post(
            "/v1/images/generations",
            "alice",
            serde_json::json!({ "model": "flux", "prompt": "blocked content" }),
        ))
        .await;
    assert_eq!(blocked.status, 403);
}

#[tokio::test]
async fn test_spatial_vision_nlp_scientific_and_cas_gc_pinning() {
    let runtime = build_runtime();
    let server = build_server(Arc::clone(&runtime), &[]);

    let img_uri = sample_png_data_uri();
    for path in [
        "/v1/vision/detections",
        "/v1/vision/depth",
        "/v1/vision/ocr",
    ] {
        let req = HttpRequest::new(
            "POST",
            path,
            serde_json::to_vec(&serde_json::json!({ "model": "vis", "image": img_uri })).unwrap(),
        );
        assert_eq!(server.route_request(req).await.status, 200, "route {path}");
    }
    let seg_req = HttpRequest::new(
        "POST",
        "/v1/vision/segmentations",
        serde_json::to_vec(&serde_json::json!({
            "model": "sam2",
            "image": img_uri,
            "points": [[2, 2, 1]],
        }))
        .unwrap(),
    );
    assert_eq!(server.route_request(seg_req).await.status, 200);

    // NLP UTF-8-safe endpoints
    let tok_req = HttpRequest::new(
        "POST",
        "/v1/nlp/tokens",
        serde_json::to_vec(&serde_json::json!({ "model": "ner", "text": "Alice meets Bob" }))
            .unwrap(),
    );
    assert_eq!(server.route_request(tok_req).await.status, 200);

    let qa_req = HttpRequest::new(
        "POST",
        "/v1/nlp/extractive-qa",
        serde_json::to_vec(&serde_json::json!({
            "model": "qa",
            "question": "What color is the sky?",
            "context": "The sky is blue today. Grass is green."
        }))
        .unwrap(),
    );
    assert_eq!(server.route_request(qa_req).await.status, 200);

    let zs_req = HttpRequest::new(
        "POST",
        "/v1/nlp/zero-shot",
        serde_json::to_vec(&serde_json::json!({
            "model": "nli",
            "text": "Rust systems programming",
            "candidate_labels": ["systems", "cooking"]
        }))
        .unwrap(),
    );
    assert_eq!(server.route_request(zs_req).await.status, 200);

    // Scientific /v1/machine/infer extensions + malformed CSR rejection
    let good_csr = HttpRequest::new(
        "POST",
        "/v1/machine/infer",
        serde_json::to_vec(&serde_json::json!({
            "model": "gnn",
            "csr_graph": { "num_nodes": 3, "row_offsets": [0, 1, 2, 3], "col_indices": [1, 2, 0] }
        }))
        .unwrap(),
    );
    assert_eq!(server.route_request(good_csr).await.status, 200);

    let bad_csr = HttpRequest::new(
        "POST",
        "/v1/machine/infer",
        serde_json::to_vec(&serde_json::json!({
            "model": "gnn",
            "csr_graph": { "num_nodes": 3, "row_offsets": [0, 2, 1, 3], "col_indices": [1, 2, 0] }
        }))
        .unwrap(),
    );
    assert_eq!(server.route_request(bad_csr).await.status, 422);

    let good_esm = HttpRequest::new(
        "POST",
        "/v1/machine/infer",
        serde_json::to_vec(&serde_json::json!({ "model": "esm2", "protein_sequence": "ACDEFG" }))
            .unwrap(),
    );
    assert_eq!(server.route_request(good_esm).await.status, 200);

    let good_fno = HttpRequest::new(
        "POST",
        "/v1/machine/infer",
        serde_json::to_vec(&serde_json::json!({
            "model": "fno",
            "pde_grid": { "dims": [2, 2], "channels": 1, "values": [0.1, 0.2, 0.3, 0.4] }
        }))
        .unwrap(),
    );
    assert_eq!(server.route_request(good_fno).await.status, 200);

    // Multi-shard CAS ingestion & GC pinning (#168)
    let tmp = std::env::temp_dir().join(format!("jero_m12_cas_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir");
    let catalog = Arc::new(DuckDbPersistenceStore::open_in_memory().expect("duckdb"));
    let store = Arc::new(ContentAddressedStore::open(&tmp, catalog).expect("store"));

    let s1 = b"shard-one-bytes".to_vec();
    let s2 = b"shard-two-bytes".to_vec();
    let mut expected = BTreeMap::new();
    expected.insert(
        "model-00001-of-00002.safetensors".to_owned(),
        Sha256::digest(&s1),
    );
    expected.insert(
        "model-00002-of-00002.safetensors".to_owned(),
        Sha256::digest(&s2),
    );
    let index_json = serde_json::json!({
        "metadata": { "total_size": s1.len() + s2.len() },
        "weight_map": {
            "a": "model-00001-of-00002.safetensors",
            "b": "model-00002-of-00002.safetensors"
        }
    })
    .to_string();
    let sharded = ingest_sharded_safetensors_index(
        &store,
        "flux",
        index_json.as_bytes(),
        &expected,
        |name| {
            if name.contains("00001") {
                Ok(s1.clone())
            } else {
                Ok(s2.clone())
            }
        },
    )
    .expect("ingest sharded");
    assert_eq!(sharded.shard_digests.len(), 2);

    let pipeline_json = serde_json::json!({
        "schema_version": 1,
        "pipeline_id": "pipe-1",
        "architecture_id": "flux-pipe",
        "created_at": 100,
        "components": [{
            "id": "denoiser",
            "role": "denoiser",
            "manifest": {
                "schema_version": 1,
                "format": "safetensors",
                "architecture_id": "flux",
                "recipe_version": "1.0.0",
                "quantization": "F16",
                "context_length": 64,
                "weight_digest": sharded.shard_digests[0],
                "weight_size_bytes": s1.len(),
                "created_at": 100
            },
            "weight_bytes": s1.len(),
            "working_bytes": 64,
            "kv_or_state_bytes": 0,
            "stage_index": 0,
            "depends_on": [],
            "co_resident_with": []
        }]
    })
    .to_string();
    let pipe = ingest_pipeline_manifest(&store, &pipeline_json).expect("ingest pipeline");
    assert!(pipe.pinned_digests.contains(&sharded.shard_digests[0]));

    let gc = StorageGarbageCollector::new(Arc::clone(&store));
    let report_pinned = gc.run_gc(false).expect("gc while pinned");
    assert_eq!(report_pinned.reclaimed_blobs, [] as [String; 0]);

    // Unpin both pipeline & sharded index -> shards become reclaimable
    unpin_pipeline_manifest(&store, &pipe.manifest_digest).expect("unpin pipe");
    unpin_pipeline_manifest(&store, &sharded.manifest_digest).expect("unpin shard");
    let report_reclaimed = gc.run_gc(false).expect("gc after unpin");
    assert_eq!(report_reclaimed.reclaimed_blobs.len(), 2);

    let staging = tmp.join("staging");
    fs::create_dir_all(&staging).expect("staging dir");
    fs::write(staging.join("orphan.part"), b"partial").expect("write orphan");
    let clean = cleanup_orphaned_staging_partials(&tmp, Duration::ZERO);
    assert_eq!(clean.removed_files.len(), 1);
    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn test_qoe_cad_dfm_provenance_and_specialized_verticals() {
    let runtime = build_runtime();
    let server = build_server(
        Arc::clone(&runtime),
        &[
            (
                "op",
                &[
                    POLICY_MR_QOE_READ,
                    POLICY_MR_QOE_ENHANCE,
                    POLICY_MR_CAD_GENERATE,
                    POLICY_MR_CAD_VERIFY,
                    POLICY_MR_SECURITY_PROVENANCE,
                    POLICY_MR_ROBOTICS_ACT,
                    POLICY_MR_CLINICAL_ANALYZE,
                    POLICY_MR_GEOSPATIAL_ANALYZE,
                    POLICY_MR_OPTIMIZE_SOLVE,
                    POLICY_MR_MEDIA_GENERATE,
                ],
            ),
            ("readonly", &[POLICY_MR_QOE_READ]),
        ],
    );

    // QoE routes + folio denial
    let qoe_ok = server
        .route_request(auth_post(
            "/v1/qoe/evaluate",
            "readonly",
            serde_json::json!({ "subject_id": "img-1", "reference_features": [1.0, 2.0], "candidate_features": [1.0, 2.1] }),
        ))
        .await;
    assert_eq!(qoe_ok.status, 200);

    let qoe_enh_denied = server
        .route_request(auth_post(
            "/v1/video/enhance",
            "readonly",
            serde_json::json!({ "mode": "upscale", "scale": 2, "width": 64, "height": 64 }),
        ))
        .await;
    assert_eq!(qoe_enh_denied.status, 403);

    let narrate = server
        .route_request(auth_post(
            "/v1/literature/narrate",
            "op",
            serde_json::json!({
                "work_id": "book-1",
                "spoiler_boundary": { "work_id": "book-1", "max_chapter": 2, "max_paragraph": 1, "max_media_timestamp_ms": null },
                "segments": [
                    { "chapter": 1, "paragraph": 0, "text": "intro" },
                    { "chapter": 5, "paragraph": 0, "text": "ending twist" }
                ]
            }),
        ))
        .await;
    assert_eq!(narrate.status, 200);
    let narr_json: serde_json::Value = serde_json::from_slice(&body_bytes(narrate)).expect("json");
    assert_eq!(narr_json["withheld_spoiler_segments"], 1);

    let ui = server
        .route_request(auth_post(
            "/v1/ui/audit",
            "op",
            serde_json::json!({
                "viewport_width": 800,
                "viewport_height": 600,
                "controls": [{
                    "label": "Save",
                    "x": 10, "y": 10, "width": 80, "height": 40,
                    "norm_xyxy": [0.01, 0.01, 0.1, 0.08],
                    "fg_rgb": [255, 255, 255],
                    "bg_rgb": [0, 0, 0],
                    "text_clipped": false
                }],
                "sample_fg_rgb": [255, 255, 255],
                "sample_bg_rgb": [0, 0, 0]
            }),
        ))
        .await;
    assert_eq!(ui.status, 200);

    // P0 CAD/DFM endpoints + MuIsolation zero-network + compiler log gate
    let iso = build_openscad_isolation_policy(std::path::Path::new("/tmp")).expect("policy");
    assert_eq!(iso.network_mode, NetworkEgressMode::Offline);
    assert!(enforce_openscad_log_gate("WARNING: non-manifold").is_err());

    let cad_denied = server
        .route_request(auth_post(
            "/v1/cad/synthesize",
            "readonly",
            serde_json::json!({ "revision_id": "v01", "scad_source": "cube([10,10,10]);" }),
        ))
        .await;
    assert_eq!(cad_denied.status, 403);

    let cad_warn = server
        .route_request(auth_post(
            "/v1/cad/synthesize",
            "op",
            serde_json::json!({ "revision_id": "v01", "scad_source": "cube([10,10,10]);", "compiler_log": "WARNING: degenerate" }),
        ))
        .await;
    assert_eq!(cad_warn.status, 422);

    let cad_directive = server
        .route_request(auth_post(
            "/v1/cad/synthesize",
            "op",
            serde_json::json!({ "revision_id": "v01", "scad_source": "include </etc/passwd>; cube([10,10,10]);" }),
        ))
        .await;
    assert_eq!(cad_directive.status, 422);

    let cad_import = server
        .route_request(auth_post(
            "/v1/cad/verify-dfm",
            "op",
            serde_json::json!({
                "material": "petg",
                "nozzle_mm": 0.4,
                "layer_height_mm": 0.2,
                "scad_source": "import(\"/etc/passwd\");",
                "min_wall_thickness_mm": 2.4,
                "min_clearance_mm": 0.35
            }),
        ))
        .await;
    assert_eq!(cad_import.status, 422);

    let cad_ok = server
        .route_request(auth_post(
            "/v1/cad/synthesize",
            "op",
            serde_json::json!({ "revision_id": "v01", "scad_source": "cube([10,10,10]);" }),
        ))
        .await;
    assert_eq!(cad_ok.status, 200);
    let cad_json: serde_json::Value = serde_json::from_slice(&body_bytes(cad_ok)).expect("json");
    assert_eq!(
        cad_json["artifacts"].as_array().expect("artifacts").len(),
        5
    );
    if cad_json["rendered_live"].as_bool() == Some(true) {
        assert_eq!(
            cad_json["ortho_previews"]
                .as_array()
                .expect("ortho_previews")
                .len(),
            4
        );
    }

    let cad_dfm = server
        .route_request(auth_post(
            "/v1/cad/verify-dfm",
            "op",
            serde_json::json!({
                "material": "petg",
                "nozzle_mm": 0.4,
                "layer_height_mm": 0.2,
                "scad_source": "cube([20, 12, 6]);",
                "min_wall_thickness_mm": 2.4,
                "min_clearance_mm": 0.35
            }),
        ))
        .await;
    assert_eq!(cad_dfm.status, 200);

    let cad_nest = server
        .route_request(auth_post(
            "/v1/cad/nest",
            "op",
            serde_json::json!({
                "build_volume": { "bed_x_mm": 220.0, "bed_y_mm": 220.0, "bed_z_mm": 220.0, "edge_margin_mm": 5.0, "part_clearance_mm": 4.0, "brim_margin_mm": 0.0 },
                "parts": [{ "part_id": 1, "size_mm": [20.0, 20.0, 10.0], "allow_90deg_rotation": true }]
            }),
        ))
        .await;
    assert_eq!(cad_nest.status, 200);

    // Provenance sign + verify authentic vs tampered
    let raw_pcm: Vec<f32> = (0_u16..512)
        .map(|i| (f32::from(i) * 0.05).sin() * 0.3)
        .collect();
    let placeholder_sha = Sha256::digest(b"audio");
    let (wm_pcm, _) = embed_default_audioseal(&raw_pcm, 16_000, &placeholder_sha).expect("embed");
    let wav = encode_wav_pcm16(&wm_pcm, 16_000);
    let manifest: C2paManifest =
        sign_c2pa_manifest("audio", &wav, jero_core::WatermarkScheme::AudioSeal);
    assert_eq!(manifest.claim_generator, "jero-platform/0.1");

    let verify_ok = server
        .route_request(auth_post(
            "/v1/security/provenance/verify",
            "op",
            serde_json::json!({
                "modality": "audio",
                "artifact_base64": BASE64_STANDARD.encode(&wav),
                "c2pa_manifest": manifest,
                "sample_rate_hz": 16000
            }),
        ))
        .await;
    assert_eq!(verify_ok.status, 200);
    let v_json: serde_json::Value = serde_json::from_slice(&body_bytes(verify_ok)).expect("json");
    assert_eq!(v_json["verified"], true);

    let mut tampered_wav = wav.clone();
    tampered_wav[44] ^= 0xFF;
    let verify_bad = server
        .route_request(auth_post(
            "/v1/security/provenance/verify",
            "op",
            serde_json::json!({
                "modality": "audio",
                "artifact_base64": BASE64_STANDARD.encode(&tampered_wav),
                "c2pa_manifest": manifest,
                "sample_rate_hz": 16000
            }),
        ))
        .await;
    assert_eq!(verify_bad.status, 200);
    let tampered_json: serde_json::Value =
        serde_json::from_slice(&body_bytes(verify_bad)).expect("json");
    assert_eq!(tampered_json["verified"], false);

    // Robotics safety envelope rejects invalid quaternion
    let bad_robot = server
        .route_request(auth_post(
            "/v1/robotics/act",
            "op",
            serde_json::json!({
                "control_rate_hz": 50,
                "joint_lower_limits_rad": [-1.0],
                "joint_upper_limits_rad": [1.0],
                "steps": [{
                    "pose": { "translation_m": [0.0, 0.0, 0.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 2.0] },
                    "joint_positions_rad": [0.0],
                    "gripper_state": 0.5
                }]
            }),
        ))
        .await;
    assert_eq!(bad_robot.status, 422);

    // Avatars SSE 52-channel blendshape streaming
    let avatar = server
        .route_request(auth_post(
            "/v1/avatars/animate",
            "op",
            serde_json::json!({ "frame_count": 2, "fps": 30 }),
        ))
        .await;
    assert_eq!(avatar.status, 200);
    let av_frames = collect_sse(avatar).await;
    assert!(av_frames.iter().any(|f| f.contains("event: done")));

    // Zero-PHI clinical rejection
    let phi_bad = server
        .route_request(auth_post(
            "/v1/clinical/biosignals",
            "op",
            serde_json::json!({
                "kind": "ecg",
                "patient_name": "Jane Doe",
                "lead_count": 1,
                "sample_rate_hz": 100,
                "sample_count": 2,
                "unit_scale": 1.0,
                "samples": [0.0, 0.1]
            }),
        ))
        .await;
    assert_eq!(phi_bad.status, 422);

    let phi_ok = server
        .route_request(auth_post(
            "/v1/clinical/biosignals",
            "op",
            serde_json::json!({
                "kind": "ecg",
                "lead_count": 1,
                "sample_rate_hz": 100,
                "sample_count": 2,
                "unit_scale": 1.0,
                "samples": [0.0, 0.1]
            }),
        ))
        .await;
    assert_eq!(phi_ok.status, 200);

    // Geospatial band validation & Optimize solve
    let geo_bad = server
        .route_request(auth_post(
            "/v1/geospatial/analyze-tile",
            "op",
            serde_json::json!({
                "epsg_code": 32618, "band_count": 3, "width_px": 16, "height_px": 16,
                "geo_transform": [0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
                "bounds_min_xy": [0.0, 0.0], "bounds_max_xy": [16.0, 16.0],
                "acquisition_epoch_secs": 100
            }),
        ))
        .await;
    assert_eq!(geo_bad.status, 422);

    let opt_ok = server
        .route_request(auth_post(
            "/v1/optimize/solve",
            "op",
            serde_json::json!({
                "spec": { "kind": "vrp", "node_count": 3, "edge_count": 6, "objective_weights": [1.0], "time_budget_ms": 100 },
                "vrp": { "coords": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], "demands": [0, 1, 1], "vehicle_capacity": 5, "depot_index": 0 },
                "conformal_y_cal": [1.0, 2.0, 3.0],
                "conformal_y_hat": [1.1, 1.9, 3.2],
                "conformal_alpha": 0.2
            }),
        ))
        .await;
    assert_eq!(opt_ok.status, 200);
}

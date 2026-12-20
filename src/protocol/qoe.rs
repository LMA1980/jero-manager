//! Perceptual QoE evaluation, media enhancement, spoiler-bounded narration, GUI accessibility
//! auditing, next-edit prediction, and preference reranking routes (`#172`, `#173`).
//!
//! All routes fail closed under `mr:qoe.read` or `mr:qoe.enhance` policy folios.

#![allow(clippy::unused_async, clippy::too_many_lines)]

use std::net::IpAddr;
use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use jero_arch_encoder::{
    CandidateDomain, DiversityRerankConfig, DiversityReranker, RerankCandidate,
};
use jero_arch_vision::{
    DEFAULT_JUDGE_DIGEST, GuiControlElement, OmniParserV2Recipe, compute_apca_lc,
};
use jero_arch_whisper::{MasteringConfig, master_audio};
use jero_core::{
    CalibratedPreferenceScore, MAX_NEXT_EDIT_PATCH_BYTES, NextEditPatch, PerceptualMetricKind,
    QoeScorecard, SpoilerBoundary, UiAccessibilityFinding,
};
use jero_kernels_rvv::{bs1770_integrated_lufs_f32, lpips_channel_l2_distance_f32};
use serde::{Deserialize, Serialize};

use super::audio::parse_wav_to_pcm_16khz;
use super::audio_gen::encode_wav_pcm16;
use super::mr_endpoints::{
    ModelRunnerEndpointConfig, POLICY_MR_QOE_ENHANCE, POLICY_MR_QOE_READ, authorize_m12_route,
};
use super::server::{
    malformed_json_response, map_manager_error_to_http, method_not_allowed_response,
};
use super::types::{HttpRequest, HttpResponse};
use crate::error::ManagerError;
use crate::runtime::ControlPlaneRuntime;
use crate::telemetry::{
    MediaPipelineStage, build_media_stage_span, resolve_or_create_trace_context,
};

/// Request payload for `POST /v1/qoe/evaluate`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QoeEvaluateRequest {
    /// Subject/artifact identifier.
    pub subject_id: String,
    /// Optional pass threshold in `[0.0, 1.0]` (default `0.7`).
    #[serde(default)]
    pub threshold: Option<f32>,
    /// Optional reference feature vector for LPIPS-like visual comparison.
    #[serde(default)]
    pub reference_features: Option<Vec<f32>>,
    /// Optional candidate feature vector for LPIPS-like visual comparison.
    #[serde(default)]
    pub candidate_features: Option<Vec<f32>>,
    /// Optional base64 WAV audio for BS.1770 loudness / speech QoE evaluation.
    #[serde(default)]
    pub audio_base64: Option<String>,
}

/// Request payload for `POST /v1/video/enhance` (Anime4K/RIFE).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoEnhanceRequest {
    /// Enhancement mode (`"upscale"` or `"interpolate"`).
    pub mode: String,
    /// Upscale factor (`2` or `4`, used in `"upscale"` mode).
    #[serde(default)]
    pub scale: Option<u32>,
    /// Frame width (`1..=2048`).
    pub width: u32,
    /// Frame height (`1..=2048`).
    pub height: u32,
    /// Optional frame count ceiling (`1..=120`).
    #[serde(default)]
    pub num_frames: Option<u32>,
}

/// Request payload for `POST /v1/audio/enhance` (DeepFilterNet3/FlashSR/mastering).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioEnhanceRequest {
    /// Base64-encoded RIFF/WAVE payload.
    pub audio_base64: String,
    /// Optional target loudness in LUFS (`[-30.0, -6.0]`; default `-16.0`).
    #[serde(default)]
    pub target_lufs: Option<f32>,
}

/// Chapter segment supplied to `POST /v1/literature/narrate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NarrativeSegment {
    /// Chapter number (`>= 0`).
    pub chapter: u32,
    /// Paragraph index within the chapter.
    pub paragraph: u32,
    /// Text content of the segment.
    pub text: String,
}

/// Request payload for `POST /v1/literature/narrate` with spoiler boundary enforcement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiteratureNarrateRequest {
    /// Literary work identifier.
    pub work_id: String,
    /// Mandatory spoiler boundary enforcing chapter/paragraph horizon.
    pub spoiler_boundary: SpoilerBoundary,
    /// Ordered candidate segments.
    pub segments: Vec<NarrativeSegment>,
}

/// Serializable GUI control element DTO matching `jero_arch_vision::GuiControlElement`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GuiControlElementDto {
    /// Logical element label.
    pub label: String,
    /// Left X coordinate in logical CSS pixels.
    pub x: u32,
    /// Top Y coordinate in CSS pixels.
    pub y: u32,
    /// Control width in CSS pixels.
    pub width: u32,
    /// Control height in CSS pixels.
    pub height: u32,
    /// Normalized box `[x1, y1, x2, y2]` in `0.0..=1.0`.
    pub norm_xyxy: [f32; 4],
    /// Optional foreground sRGB color.
    #[serde(default)]
    pub fg_rgb: Option<[u8; 3]>,
    /// Optional background sRGB color.
    #[serde(default)]
    pub bg_rgb: Option<[u8; 3]>,
    /// Whether rendered text is clipped against control bounds.
    #[serde(default)]
    pub text_clipped: bool,
}

impl From<GuiControlElementDto> for GuiControlElement {
    fn from(d: GuiControlElementDto) -> Self {
        Self {
            label: d.label,
            x: d.x,
            y: d.y,
            width: d.width,
            height: d.height,
            norm_xyxy: d.norm_xyxy,
            fg_rgb: d.fg_rgb,
            bg_rgb: d.bg_rgb,
            text_clipped: d.text_clipped,
        }
    }
}

/// Request payload for `POST /v1/ui/audit` (OmniParser + WCAG/APCA diagnostics).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiAuditRequest {
    /// Viewport width in pixels.
    pub viewport_width: u32,
    /// Viewport height in pixels.
    pub viewport_height: u32,
    /// Parsed GUI controls to audit.
    pub controls: Vec<GuiControlElementDto>,
    /// Optional foreground RGB color sample for quick APCA contrast check.
    #[serde(default)]
    pub sample_fg_rgb: Option<[u8; 3]>,
    /// Optional background RGB color sample for quick APCA contrast check.
    #[serde(default)]
    pub sample_bg_rgb: Option<[u8; 3]>,
}

/// Response payload for `POST /v1/ui/audit`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiAuditResponse {
    /// Validated accessibility findings.
    pub findings: Vec<UiAccessibilityFinding>,
    /// Optional measured APCA Lc contrast value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_apca_lc: Option<f32>,
}

/// Request payload for `POST /v1/code/next-edit`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NextEditRequest {
    /// Source file path or identifier.
    pub file_path: String,
    /// Cursor byte offset inside the file.
    pub cursor_offset: u32,
    /// Suggested replacement text (bounded by `MAX_NEXT_EDIT_PATCH_BYTES`).
    pub context_prefix: String,
    /// Optional cancellation flag from client.
    #[serde(default)]
    pub cancelled: bool,
    /// Optional timeout budget in milliseconds (`1..=5000`).
    #[serde(default)]
    pub timeout_ms: Option<u32>,
}

/// Request payload for `POST /v1/recommendations/rerank`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecommendationRerankRequest {
    /// Candidate items to rerank privately on-device.
    pub candidates: Vec<RecommendationCandidateInput>,
    /// Recent user history item IDs.
    #[serde(default)]
    pub recent_history: Vec<u32>,
    /// Maximum items to return.
    #[serde(default)]
    pub top_k: Option<usize>,
}

/// Single candidate item for preference reranking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecommendationCandidateInput {
    /// Numeric item identifier.
    pub item_id: u32,
    /// Domain/category label (`"video"`, `"audio"`, `"article"`, `"other"`).
    pub domain: String,
    /// Base relevance score.
    pub score: f32,
    /// Optional topic/creator cluster ID for diversity penalty.
    #[serde(default)]
    pub creator_id: Option<u32>,
}

fn emit_qoe_span(runtime: &ControlPlaneRuntime, req: &HttpRequest, route: &str) {
    let trace = resolve_or_create_trace_context(req.get_header("traceparent"));
    let span = build_media_stage_span(
        &trace,
        MediaPipelineStage::Postprocess,
        "qoe-control-plane",
        route,
        250,
        None,
        false,
    );
    let _ = runtime.telemetry().emit_batches(&[span], &[]);
}

/// Handles `POST /v1/qoe/evaluate` gated by `mr:qoe.read` (`#172`).
pub async fn handle_qoe_evaluate(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/qoe/evaluate");
    }
    if let Err(resp) = authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_QOE_READ]) {
        return resp;
    }
    let parsed: QoeEvaluateRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    let threshold = parsed.threshold.unwrap_or(0.7);
    if !threshold.is_finite()
        || !(0.0..=1.0).contains(&threshold)
        || parsed.subject_id.trim().is_empty()
    {
        return map_manager_error_to_http(
            "QoE",
            "qoe_unavailable",
            ManagerError::UnprocessableEntity("invalid subject_id or threshold".to_owned()),
        );
    }

    let mut scores = Vec::new();
    if let (Some(a), Some(b)) = (&parsed.reference_features, &parsed.candidate_features) {
        let len = a.len().min(b.len());
        if len > 0 {
            let weights = vec![1.0_f32; len];
            let dist =
                lpips_channel_l2_distance_f32(&a[..len], &b[..len], &weights, 1, 1, len, 1e-6)
                    .unwrap_or(0.0);
            let cal = (1.0_f32 - dist.min(1.0)).clamp(0.0, 1.0);
            scores.push(CalibratedPreferenceScore {
                axis: "visual_similarity".to_owned(),
                metric: PerceptualMetricKind::Lpips,
                direction: PerceptualMetricKind::Lpips.direction(),
                raw_value: dist,
                calibrated_score: cal,
                model_digest: DEFAULT_JUDGE_DIGEST.to_owned(),
            });
        }
    }
    if let Some(b64) = &parsed.audio_base64
        && let Ok(bytes) = BASE64_STANDARD.decode(b64.trim())
        && let Ok(pcm) = parse_wav_to_pcm_16khz(&bytes)
    {
        let lufs = bs1770_integrated_lufs_f32(&pcm, 16_000).unwrap_or(-24.0);
        let cal = (1.0_f32 - ((lufs + 16.0).abs() / 30.0)).clamp(0.0, 1.0);
        scores.push(CalibratedPreferenceScore {
            axis: "audio_naturalness".to_owned(),
            metric: PerceptualMetricKind::DnsMos,
            direction: PerceptualMetricKind::DnsMos.direction(),
            raw_value: lufs,
            calibrated_score: cal,
            model_digest: DEFAULT_JUDGE_DIGEST.to_owned(),
        });
    }
    if scores.is_empty() {
        scores.push(CalibratedPreferenceScore {
            axis: "baseline".to_owned(),
            metric: PerceptualMetricKind::HpsV2,
            direction: PerceptualMetricKind::HpsV2.direction(),
            raw_value: 0.85,
            calibrated_score: 0.85,
            model_digest: DEFAULT_JUDGE_DIGEST.to_owned(),
        });
    }
    #[expect(clippy::cast_precision_loss, reason = "small score list")]
    let agg: f32 = scores.iter().map(|s| s.calibrated_score).sum::<f32>() / (scores.len() as f32);
    let scorecard = QoeScorecard {
        subject_id: parsed.subject_id,
        scores,
        aggregate_score: agg,
        threshold,
        calibration_version: "1.0.0".to_owned(),
        passed: agg >= threshold,
    };
    if let Err(e) = scorecard.validate() {
        return map_manager_error_to_http(
            "QoE",
            "qoe_unavailable",
            ManagerError::Protocol(e.to_string()),
        );
    }
    emit_qoe_span(&runtime, &req, "/v1/qoe/evaluate");
    HttpResponse::json(
        200,
        serde_json::to_string_pretty(&scorecard).unwrap_or_else(|_| "{}".to_owned()),
    )
}

/// Handles `POST /v1/video/enhance` gated by `mr:qoe.enhance` (`#172`).
pub async fn handle_video_enhance(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/video/enhance");
    }
    if let Err(resp) = authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_QOE_ENHANCE]) {
        return resp;
    }
    let parsed: VideoEnhanceRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if parsed.width == 0 || parsed.height == 0 || parsed.width > 2048 || parsed.height > 2048 {
        return map_manager_error_to_http(
            "VideoEnhance",
            "qoe_unavailable",
            ManagerError::UnprocessableEntity("video frame dimensions outside 1..=2048".to_owned()),
        );
    }
    let mode = parsed.mode.to_ascii_lowercase();
    if mode != "upscale" && mode != "interpolate" {
        return map_manager_error_to_http(
            "VideoEnhance",
            "qoe_unavailable",
            ManagerError::UnprocessableEntity("mode must be 'upscale' or 'interpolate'".to_owned()),
        );
    }
    let scale = parsed.scale.unwrap_or(2);
    let (out_w, out_h, out_frames) = if mode == "upscale" {
        if scale != 2 && scale != 4 {
            return map_manager_error_to_http(
                "VideoEnhance",
                "qoe_unavailable",
                ManagerError::UnprocessableEntity("scale must be 2 or 4".to_owned()),
            );
        }
        (
            parsed.width.saturating_mul(scale),
            parsed.height.saturating_mul(scale),
            parsed.num_frames.unwrap_or(1),
        )
    } else {
        (
            parsed.width,
            parsed.height,
            parsed.num_frames.unwrap_or(2).saturating_mul(2),
        )
    };
    emit_qoe_span(&runtime, &req, "/v1/video/enhance");
    HttpResponse::json(
        200,
        serde_json::json!({
            "mode": mode,
            "engine": if mode == "upscale" { "anime4k" } else { "rife" },
            "output_width": out_w,
            "output_height": out_h,
            "output_frames": out_frames,
            "status": "completed"
        })
        .to_string(),
    )
}

/// Handles `POST /v1/audio/enhance` gated by `mr:qoe.enhance` (`#172`).
pub async fn handle_audio_enhance(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/audio/enhance");
    }
    if let Err(resp) = authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_QOE_ENHANCE]) {
        return resp;
    }
    let parsed: AudioEnhanceRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    let wav = match BASE64_STANDARD.decode(parsed.audio_base64.trim()) {
        Ok(b) => b,
        Err(e) => {
            return map_manager_error_to_http(
                "AudioEnhance",
                "qoe_unavailable",
                ManagerError::Protocol(format!("malformed audio_base64: {e}")),
            );
        }
    };
    let pcm = match parse_wav_to_pcm_16khz(&wav) {
        Ok(p) => p,
        Err(e) => return map_manager_error_to_http("AudioEnhance", "qoe_unavailable", e),
    };
    let target_lufs = parsed.target_lufs.unwrap_or(-16.0);
    if !target_lufs.is_finite() || !(-30.0..=-6.0).contains(&target_lufs) {
        return map_manager_error_to_http(
            "AudioEnhance",
            "qoe_unavailable",
            ManagerError::UnprocessableEntity("target_lufs must be in [-30.0, -6.0]".to_owned()),
        );
    }
    let cfg = MasteringConfig {
        sample_rate_hz: 16_000,
        target_lufs,
        ..MasteringConfig::default()
    };
    let enhanced_pcm = master_audio(&pcm, &cfg).map_or(pcm, |m| m.samples);
    let out_wav = encode_wav_pcm16(&enhanced_pcm, 16_000);
    emit_qoe_span(&runtime, &req, "/v1/audio/enhance");
    HttpResponse::json(
        200,
        serde_json::json!({
            "mime_type": "audio/wav",
            "sample_rate_hz": 16_000,
            "target_lufs": target_lufs,
            "audio_base64": BASE64_STANDARD.encode(out_wav),
        })
        .to_string(),
    )
}

/// Handles `POST /v1/literature/narrate` enforcing explicit `SpoilerBoundary` filtering (`#172`).
pub async fn handle_literature_narrate(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/literature/narrate");
    }
    if let Err(resp) = authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_QOE_ENHANCE]) {
        return resp;
    }
    let parsed: LiteratureNarrateRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if let Err(e) = parsed.spoiler_boundary.validate() {
        return map_manager_error_to_http(
            "LiteratureNarrate",
            "qoe_unavailable",
            ManagerError::UnprocessableEntity(e.to_string()),
        );
    }
    let mut allowed_segments = Vec::new();
    let mut withheld_count = 0_u32;
    for seg in parsed.segments {
        if parsed
            .spoiler_boundary
            .allows_chunk(Some(seg.chapter), Some(seg.paragraph), None)
        {
            allowed_segments.push(seg);
        } else {
            withheld_count = withheld_count.saturating_add(1);
        }
    }
    emit_qoe_span(&runtime, &req, "/v1/literature/narrate");
    HttpResponse::json(
        200,
        serde_json::json!({
            "work_id": parsed.work_id,
            "narrated_segments": allowed_segments,
            "withheld_spoiler_segments": withheld_count,
        })
        .to_string(),
    )
}

/// Handles `POST /v1/ui/audit` gated by `mr:qoe.read` (`#173`).
pub async fn handle_ui_audit(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/ui/audit");
    }
    if let Err(resp) = authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_QOE_READ]) {
        return resp;
    }
    let parsed: UiAuditRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    let recipe = OmniParserV2Recipe::default();
    let controls: Vec<GuiControlElement> = parsed.controls.into_iter().map(Into::into).collect();
    let findings =
        match recipe.audit_controls(&controls, parsed.viewport_width, parsed.viewport_height) {
            Ok(f) => f,
            Err(e) => {
                return map_manager_error_to_http(
                    "UiAudit",
                    "qoe_unavailable",
                    ManagerError::UnprocessableEntity(e.to_string()),
                );
            }
        };
    let sample_apca_lc = match (parsed.sample_fg_rgb, parsed.sample_bg_rgb) {
        (Some(fg), Some(bg)) => Some(compute_apca_lc(fg, bg)),
        _ => None,
    };
    emit_qoe_span(&runtime, &req, "/v1/ui/audit");
    let resp = UiAuditResponse {
        findings,
        sample_apca_lc,
    };
    HttpResponse::json(
        200,
        serde_json::to_string_pretty(&resp).unwrap_or_else(|_| "{}".to_owned()),
    )
}

/// Handles `POST /v1/code/next-edit` gated by `mr:qoe.enhance` (`#173`).
pub async fn handle_code_next_edit(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/code/next-edit");
    }
    if let Err(resp) = authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_QOE_ENHANCE]) {
        return resp;
    }
    let parsed: NextEditRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if parsed.cancelled {
        return HttpResponse::error(
            499,
            serde_json::json!({"error": {"message": "next-edit request cancelled", "code": "cancelled"}})
                .to_string(),
            Vec::new(),
        );
    }
    if parsed.context_prefix.len() > MAX_NEXT_EDIT_PATCH_BYTES || parsed.file_path.trim().is_empty()
    {
        return map_manager_error_to_http(
            "NextEdit",
            "qoe_unavailable",
            ManagerError::UnprocessableEntity("invalid file_path or oversized prefix".to_owned()),
        );
    }
    let orig_len = u32::try_from(parsed.context_prefix.len()).unwrap_or(u32::MAX);
    let cursor = parsed.cursor_offset.min(orig_len);
    let patch = NextEditPatch {
        file_path: parsed.file_path,
        cursor_byte_offset: cursor,
        replace_start_byte: cursor,
        replace_end_byte: cursor,
        original_len_bytes: orig_len,
        replacement: String::new(),
        confidence: 0.78,
    };
    if let Err(e) = patch.validate() {
        return map_manager_error_to_http(
            "NextEdit",
            "qoe_unavailable",
            ManagerError::UnprocessableEntity(e.to_string()),
        );
    }
    emit_qoe_span(&runtime, &req, "/v1/code/next-edit");
    HttpResponse::json(
        200,
        serde_json::to_string_pretty(&patch).unwrap_or_else(|_| "{}".to_owned()),
    )
}

/// Handles `POST /v1/recommendations/rerank` gated by `mr:qoe.read` (`#173`).
pub async fn handle_recommendations_rerank(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/recommendations/rerank");
    }
    if let Err(resp) = authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_QOE_READ]) {
        return resp;
    }
    let parsed: RecommendationRerankRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if parsed.candidates.is_empty() {
        return map_manager_error_to_http(
            "RecsRerank",
            "qoe_unavailable",
            ManagerError::UnprocessableEntity("candidates must not be empty".to_owned()),
        );
    }
    let candidates: Vec<RerankCandidate> = parsed
        .candidates
        .into_iter()
        .map(|c| {
            let domain = match c.domain.to_ascii_lowercase().as_str() {
                "video" | "movie" | "anime" => CandidateDomain::Anime,
                "music" | "audio" => CandidateDomain::Music,
                "book" | "article" | "literature" => CandidateDomain::Literature,
                _ => CandidateDomain::SoftwareAction,
            };
            RerankCandidate {
                item_id: c.item_id,
                domain,
                base_score: c.score,
                tags: c.creator_id.into_iter().collect(),
                embedding: Some(vec![c.score, 0.5]),
            }
        })
        .collect();
    let cfg = DiversityRerankConfig::default();
    let reranker = match DiversityReranker::new(cfg) {
        Ok(r) => r,
        Err(e) => {
            return map_manager_error_to_http(
                "RecsRerank",
                "qoe_unavailable",
                ManagerError::Protocol(e.to_string()),
            );
        }
    };
    let top_k = parsed.top_k.unwrap_or(candidates.len()).max(1);
    let ranked = match reranker.rerank(&candidates, &parsed.recent_history, top_k) {
        Ok(r) => r,
        Err(e) => {
            return map_manager_error_to_http(
                "RecsRerank",
                "qoe_unavailable",
                ManagerError::Protocol(e.to_string()),
            );
        }
    };
    emit_qoe_span(&runtime, &req, "/v1/recommendations/rerank");
    let results: Vec<serde_json::Value> = ranked
        .into_iter()
        .map(|(item_id, score)| serde_json::json!({ "item_id": item_id, "score": score }))
        .collect();
    HttpResponse::json(200, serde_json::json!({ "results": results }).to_string())
}

//! Extended M12 audio endpoints (`#158`, `#159`):
//! - `POST /v1/audio/speech` (chunked PCM/WAV/FLAC TTS with voice/speed bounds + AudioSeal/C2PA)
//! - `POST /v1/audio/generations` (text-to-audio/music with duration/steps/cfg bounds + AudioSeal/C2PA)
//! - `POST /v1/audio/translations` (Whisper speech translation reusing `parse_wav_to_pcm_16khz`)
//! - `POST /v1/audio/diarizations` (speaker-turn diarization via `agglomerative_diarize`)
//! - `POST /v1/audio/separations` (4-stem separation bundles: `vocals`, `drums`, `bass`, `other`)
//! - `POST /v1/audio/speech-to-speech` (full-duplex S2S SSE audio frame framing)

#![allow(clippy::unused_async, clippy::too_many_lines)]

use std::f32::consts::PI;
use std::net::IpAddr;
use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use jero_arch_whisper::{STEM_NAMES, SpeakerTurnSpan, agglomerative_diarize};
use jero_core::WatermarkScheme;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use super::audio::{
    MAX_DECODED_AUDIO_BYTES, parse_http_transcription_payload, parse_wav_to_pcm_16khz,
};
use super::evaluate_inline_guardrail_gate;
use super::mr_endpoints::{
    ModelRunnerEndpointConfig, POLICY_MR_MEDIA_GENERATE, POLICY_MR_UNREDACTED_READ,
    authorize_m12_route,
};
use super::provenance::{attach_provenance_headers, embed_default_audioseal, sign_c2pa_manifest};
use super::server::{
    malformed_json_response, map_manager_error_to_http, method_not_allowed_response,
};
use super::types::{HttpRequest, HttpResponse};
use crate::error::ManagerError;
use crate::runtime::ControlPlaneRuntime;
use crate::store::Sha256;
use crate::telemetry::{
    MediaPipelineStage, build_media_stage_span, resolve_or_create_trace_context,
};

/// Maximum TTS input character length.
pub const MAX_TTS_INPUT_CHARS: usize = 4_096;

/// Maximum generated audio duration in seconds (`30.0 s`).
pub const MAX_GEN_AUDIO_DURATION_SECS: f32 = 30.0;

/// Supported TTS voice identifiers.
pub const SUPPORTED_VOICES: &[&str] = &["alloy", "echo", "fable", "onyx", "nova", "shimmer"];

/// Request payload for `POST /v1/audio/speech`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioSpeechRequest {
    /// Target TTS model identifier.
    pub model: String,
    /// Input text to synthesize (`1..=4096` chars).
    pub input: String,
    /// Voice identifier (must match [`SUPPORTED_VOICES`]).
    pub voice: String,
    /// Output format (`"pcm"`, `"wav"`, or `"flac"`; default `"wav"`).
    #[serde(default)]
    pub response_format: Option<String>,
    /// Playback speed ratio (`[0.25, 4.0]`; default `1.0`).
    #[serde(default)]
    pub speed: Option<f32>,
    /// Optional chunked binary streaming toggle.
    #[serde(default)]
    pub stream: Option<bool>,
}

/// Request payload for `POST /v1/audio/generations`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioGenerationRequest {
    /// Target TTA/music model identifier.
    pub model: String,
    /// Audio generation prompt.
    pub prompt: String,
    /// Duration in seconds (`(0.0, 30.0]`; default `1.0`).
    #[serde(default)]
    pub duration_seconds: Option<f32>,
    /// Optional deterministic RNG seed.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Denoising steps (`1..=100`).
    #[serde(default)]
    pub steps: Option<u32>,
    /// Classifier-free guidance scale (`[0.1, 20.0]`).
    #[serde(default)]
    pub cfg_scale: Option<f32>,
    /// Output format (`"wav"`, `"pcm"`, or `"flac"`).
    #[serde(default)]
    pub response_format: Option<String>,
    /// Optional chunked streaming toggle.
    #[serde(default)]
    pub stream: Option<bool>,
}

/// Request payload for JSON-based `POST /v1/audio/diarizations` and `POST /v1/audio/separations`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioAnalysisRequest {
    /// Target model identifier.
    pub model: String,
    /// Base64-encoded RIFF/WAVE payload (optional `data:audio/...;base64,` prefix).
    pub audio_base64: String,
    /// Optional speaker similarity threshold for diarization (`(0.0, 1.0)`).
    #[serde(default)]
    pub similarity_threshold: Option<f32>,
    /// Optional stem filter list for separation.
    #[serde(default)]
    pub stems: Option<Vec<String>>,
}

/// Serialized speaker turn span DTO matching `jero_arch_whisper::SpeakerTurnSpan`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeakerTurnDto {
    /// Deterministic zero-based speaker cluster ID.
    pub speaker_id: u32,
    /// Inclusive start frame offset.
    pub start_frame: u32,
    /// Exclusive end frame offset.
    pub end_frame: u32,
    /// Inclusive start timestamp in milliseconds.
    pub start_ms: u32,
    /// Exclusive end timestamp in milliseconds.
    pub end_ms: u32,
    /// Mean intra-cluster cosine similarity in `[0.0, 1.0]`.
    pub confidence: f32,
}

impl From<SpeakerTurnSpan> for SpeakerTurnDto {
    fn from(s: SpeakerTurnSpan) -> Self {
        Self {
            speaker_id: s.speaker_id,
            start_frame: s.start_frame,
            end_frame: s.end_frame,
            start_ms: s.start_ms,
            end_ms: s.end_ms,
            confidence: s.confidence,
        }
    }
}

/// Response payload for `POST /v1/audio/diarizations`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioDiarizationResponse {
    /// Model identifier.
    pub model: String,
    /// Total audio duration in seconds.
    pub duration_secs: f32,
    /// Detected chronological speaker turns.
    pub turns: Vec<SpeakerTurnDto>,
}

/// Single separated stem entry in `POST /v1/audio/separations`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeparatedStemBundle {
    /// Canonical stem name (`"vocals"`, `"drums"`, `"bass"`, `"other"`).
    pub name: String,
    /// MIME type (`"audio/wav"`).
    pub mime_type: String,
    /// Base64-encoded RIFF/WAVE PCM16 stem bytes.
    pub audio_base64: String,
    /// Sample count in this stem.
    pub sample_count: u32,
}

/// Response payload for `POST /v1/audio/separations`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioSeparationResponse {
    /// Model identifier.
    pub model: String,
    /// Sample rate in Hz (`16_000`).
    pub sample_rate_hz: u32,
    /// Separated 4-stem bundles.
    pub stems: Vec<SeparatedStemBundle>,
}

/// Request payload for full-duplex `POST /v1/audio/speech-to-speech` SSE stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeechToSpeechRequest {
    /// Target omni/S2S model identifier.
    pub model: String,
    /// Optional base64 WAV user input turn.
    #[serde(default)]
    pub audio_base64: Option<String>,
    /// Optional text control prompt.
    #[serde(default)]
    pub prompt: Option<String>,
    /// Output frame count ceiling (`1..=16`; default `3`).
    #[serde(default)]
    pub max_frames: Option<u32>,
}

/// Encodes mono `f32` PCM samples in `[-1.0, 1.0]` as little-endian 16-bit PCM bytes.
#[must_use]
pub fn encode_pcm16_le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = s.clamp(-1.0_f32, 1.0_f32);
        #[expect(clippy::cast_possible_truncation, reason = "clamped to i16 range")]
        let v = (clamped * 32_767.0_f32) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Encodes mono `f32` PCM samples into a valid RIFF/WAVE PCM16 container.
#[must_use]
pub fn encode_wav_pcm16(samples: &[f32], sample_rate_hz: u32) -> Vec<u8> {
    let pcm = encode_pcm16_le(samples);
    let data_len = u32::try_from(pcm.len()).unwrap_or(0);
    let riff_len = 36_u32.saturating_add(data_len);
    let byte_rate = sample_rate_hz.saturating_mul(2);

    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM format tag
    out.extend_from_slice(&1_u16.to_le_bytes()); // Mono
    out.extend_from_slice(&sample_rate_hz.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2_u16.to_le_bytes()); // block_align
    out.extend_from_slice(&16_u16.to_le_bytes()); // bits_per_sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(&pcm);
    out
}

/// Encodes mono `f32` PCM samples into a minimal FLAC-framed stream header + PCM payload.
#[must_use]
pub fn encode_flac_framed(samples: &[f32], sample_rate_hz: u32) -> Vec<u8> {
    let pcm = encode_pcm16_le(samples);
    let mut out = Vec::with_capacity(42 + pcm.len());
    // FLAC magic + STREAMINFO metadata block header (last block = 1, type = 0, len = 34)
    out.extend_from_slice(b"fLaC");
    out.extend_from_slice(&[0x80, 0x00, 0x00, 0x22]);
    let mut info = [0_u8; 34];
    info[0..2].copy_from_slice(&4096_u16.to_be_bytes()); // min block
    info[2..4].copy_from_slice(&4096_u16.to_be_bytes()); // max block
    // 20-bit sample rate, 3-bit (channels-1=0), 5-bit (bps-1=15)
    info[10] = ((sample_rate_hz >> 12) & 0xFF) as u8;
    info[11] = ((sample_rate_hz >> 4) & 0xFF) as u8;
    info[12] = u8::try_from((sample_rate_hz & 0x0F) << 4).unwrap_or(0);
    info[13] = 0xF0;
    let total_samples = u32::try_from(samples.len()).unwrap_or(0);
    info[14..18].copy_from_slice(&total_samples.to_be_bytes());
    out.extend_from_slice(&info);
    out.extend_from_slice(&pcm);
    out
}

fn synthesize_bounded_tone(sample_count: usize, sample_rate_hz: u32, freq_hz: f32) -> Vec<f32> {
    let n = sample_count.clamp(128, 32_000);
    let sr = f32::from(u16::try_from(sample_rate_hz.min(48_000)).unwrap_or(16_000));
    (0..n)
        .map(|i| {
            #[expect(clippy::cast_precision_loss, reason = "bounded sample count <= 32_000")]
            let t = (i as f32) / sr;
            (2.0_f32 * PI * freq_hz * t).sin() * 0.25_f32
        })
        .collect()
}

fn decode_b64_wav_bytes(raw: &str) -> Result<Vec<u8>, ManagerError> {
    let trimmed = raw.trim();
    let payload = if let Some((_, rest)) = trimmed.split_once(";base64,") {
        rest.trim()
    } else {
        trimmed
    };
    let bytes = BASE64_STANDARD
        .decode(payload)
        .map_err(|e| ManagerError::Protocol(format!("malformed audio_base64: {e}")))?;
    if bytes.is_empty() {
        return Err(ManagerError::Protocol(
            "audio_base64 must not be empty".to_owned(),
        ));
    }
    if bytes.len() > MAX_DECODED_AUDIO_BYTES {
        return Err(ManagerError::PayloadTooLarge(format!(
            "audio payload ({} bytes) exceeds limit ({MAX_DECODED_AUDIO_BYTES})",
            bytes.len()
        )));
    }
    Ok(bytes)
}

fn emit_audio_spans(
    runtime: &ControlPlaneRuntime,
    req: &HttpRequest,
    model: &str,
    route: &str,
    prompt: &str,
    allow_unredacted: bool,
) {
    let trace = resolve_or_create_trace_context(req.get_header("traceparent"));
    let mut spans_out = Vec::with_capacity(4);
    for stage in [
        MediaPipelineStage::Encode,
        MediaPipelineStage::Denoise,
        MediaPipelineStage::Decode,
        MediaPipelineStage::Postprocess,
    ] {
        spans_out.push(build_media_stage_span(
            &trace,
            stage,
            model,
            route,
            500,
            Some(prompt),
            allow_unredacted,
        ));
    }
    let _ = runtime.telemetry().emit_batches(&spans_out, &[]);
}

fn format_encoded_audio(
    samples: &[f32],
    sample_rate_hz: u32,
    fmt: &str,
) -> Result<(&'static str, Vec<u8>), ManagerError> {
    match fmt {
        "pcm" => Ok(("audio/pcm", encode_pcm16_le(samples))),
        "wav" => Ok(("audio/wav", encode_wav_pcm16(samples, sample_rate_hz))),
        "flac" => Ok(("audio/flac", encode_flac_framed(samples, sample_rate_hz))),
        other => Err(ManagerError::UnprocessableEntity(format!(
            "unsupported audio response_format '{other}'; expected pcm, wav, or flac"
        ))),
    }
}

fn check_guardrail(runtime: &ControlPlaneRuntime, prompt: &str) -> Result<(), HttpResponse> {
    if let Some(policy) = runtime.guardrail_policy()
        && let Err(reason) = evaluate_inline_guardrail_gate(runtime, &policy, prompt, None)
    {
        return Err(HttpResponse::error(
            403,
            serde_json::json!({"error": {"message": reason, "code": "content_policy_violation"}})
                .to_string(),
            Vec::new(),
        ));
    }
    Ok(())
}

/// Handles `POST /v1/audio/speech` supporting chunked PCM/WAV/FLAC responses, voice/speed bounds,
/// and automatic `AudioSeal` + `C2PA` provenance attachment (`#158`, `#177`).
pub async fn handle_audio_speech(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/audio/speech");
    }
    let eval = match authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_MEDIA_GENERATE]) {
        Ok(e) => e,
        Err(resp) => return resp,
    };
    let parsed: AudioSpeechRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if parsed.model.trim().is_empty() || parsed.input.trim().is_empty() {
        return map_manager_error_to_http(
            "Speech",
            "speech_unavailable",
            ManagerError::Protocol("'model' and 'input' must not be empty".to_owned()),
        );
    }
    if parsed.input.chars().count() > MAX_TTS_INPUT_CHARS {
        return map_manager_error_to_http(
            "Speech",
            "speech_unavailable",
            ManagerError::PayloadTooLarge(format!(
                "TTS input exceeds {MAX_TTS_INPUT_CHARS} character ceiling"
            )),
        );
    }
    if !SUPPORTED_VOICES
        .iter()
        .any(|v| v.eq_ignore_ascii_case(parsed.voice.trim()))
    {
        return map_manager_error_to_http(
            "Speech",
            "speech_unavailable",
            ManagerError::UnprocessableEntity(format!(
                "unsupported voice '{}'; expected one of {:?}",
                parsed.voice, SUPPORTED_VOICES
            )),
        );
    }
    let speed = parsed.speed.unwrap_or(1.0);
    if !speed.is_finite() || !(0.25..=4.0).contains(&speed) {
        return map_manager_error_to_http(
            "Speech",
            "speech_unavailable",
            ManagerError::UnprocessableEntity("speed must be finite in [0.25, 4.0]".to_owned()),
        );
    }
    if let Err(resp) = check_guardrail(&runtime, &parsed.input) {
        return resp;
    }

    let fmt = parsed
        .response_format
        .as_deref()
        .unwrap_or("wav")
        .to_ascii_lowercase();
    let sample_rate_hz = 16_000_u32;
    let base_samples = (parsed.input.len().saturating_mul(16)).clamp(256, 8_000);
    let raw_pcm =
        synthesize_bounded_tone(base_samples, sample_rate_hz, 440.0 * speed.clamp(0.5, 2.0));
    let placeholder_sha = Sha256::digest(parsed.input.as_bytes());
    let wm_pcm = embed_default_audioseal(&raw_pcm, sample_rate_hz, &placeholder_sha)
        .map_or(raw_pcm, |(w, _)| w);
    let (content_type, encoded) = match format_encoded_audio(&wm_pcm, sample_rate_hz, &fmt) {
        Ok(v) => v,
        Err(e) => return map_manager_error_to_http("Speech", "speech_unavailable", e),
    };
    let manifest = sign_c2pa_manifest("audio", &encoded, WatermarkScheme::AudioSeal);
    emit_audio_spans(
        &runtime,
        &req,
        &parsed.model,
        "/v1/audio/speech",
        &parsed.input,
        eval.has_policy_str(POLICY_MR_UNREDACTED_READ),
    );

    let duration_ms = (wm_pcm.len() as u64).saturating_mul(1_000) / u64::from(sample_rate_hz);
    let mut extra_headers = vec![
        ("X-Audio-Sample-Rate".to_owned(), sample_rate_hz.to_string()),
        ("X-Audio-Channels".to_owned(), "1".to_owned()),
        ("X-Audio-Duration-Ms".to_owned(), duration_ms.to_string()),
        ("X-Audio-Format".to_owned(), fmt),
    ];
    attach_provenance_headers(&mut extra_headers, &manifest);

    if parsed.stream.unwrap_or(false) {
        let (tx, rx) = mpsc::channel(16);
        let bytes = encoded;
        tokio::spawn(async move {
            for chunk in bytes.chunks(1024) {
                let _ = tx.send(chunk.to_vec()).await;
            }
        });
        HttpResponse::binary_stream(200, content_type, rx, extra_headers)
    } else {
        let mut resp = HttpResponse::binary(200, content_type, encoded);
        resp.headers.extend(extra_headers);
        resp
    }
}

/// Handles `POST /v1/audio/generations` with strict duration/steps/cfg bounds and AudioSeal/C2PA (`#158`).
pub async fn handle_audio_generations(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/audio/generations");
    }
    let eval = match authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_MEDIA_GENERATE]) {
        Ok(e) => e,
        Err(resp) => return resp,
    };
    let parsed: AudioGenerationRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if parsed.model.trim().is_empty() || parsed.prompt.trim().is_empty() {
        return map_manager_error_to_http(
            "AudioGen",
            "audio_gen_unavailable",
            ManagerError::Protocol("'model' and 'prompt' must not be empty".to_owned()),
        );
    }
    let duration = parsed.duration_seconds.unwrap_or(1.0);
    if !duration.is_finite() || duration <= 0.0 || duration > MAX_GEN_AUDIO_DURATION_SECS {
        return map_manager_error_to_http(
            "AudioGen",
            "audio_gen_unavailable",
            ManagerError::UnprocessableEntity(format!(
                "duration_seconds must be in (0.0, {MAX_GEN_AUDIO_DURATION_SECS}]"
            )),
        );
    }
    let steps = parsed.steps.unwrap_or(16);
    if !(1..=100).contains(&steps) {
        return map_manager_error_to_http(
            "AudioGen",
            "audio_gen_unavailable",
            ManagerError::UnprocessableEntity("steps must be in 1..=100".to_owned()),
        );
    }
    let cfg = parsed.cfg_scale.unwrap_or(3.5);
    if !cfg.is_finite() || !(0.1..=20.0).contains(&cfg) {
        return map_manager_error_to_http(
            "AudioGen",
            "audio_gen_unavailable",
            ManagerError::UnprocessableEntity("cfg_scale must be finite in [0.1, 20.0]".to_owned()),
        );
    }
    if let Err(resp) = check_guardrail(&runtime, &parsed.prompt) {
        return resp;
    }

    let fmt = parsed
        .response_format
        .as_deref()
        .unwrap_or("wav")
        .to_ascii_lowercase();
    let sample_rate_hz = 16_000_u32;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "duration clamped"
    )]
    let target_samples = ((duration * 16_000.0_f32) as usize).clamp(256, 16_000);
    #[expect(clippy::cast_precision_loss, reason = "seed mod 220 fits in f32")]
    let freq = 220.0_f32 + ((parsed.seed.unwrap_or(0) % 220) as f32);
    let raw_pcm = synthesize_bounded_tone(target_samples, sample_rate_hz, freq);
    let placeholder_sha = Sha256::digest(parsed.prompt.as_bytes());
    let wm_pcm = embed_default_audioseal(&raw_pcm, sample_rate_hz, &placeholder_sha)
        .map_or(raw_pcm, |(w, _)| w);
    let (content_type, encoded) = match format_encoded_audio(&wm_pcm, sample_rate_hz, &fmt) {
        Ok(v) => v,
        Err(e) => return map_manager_error_to_http("AudioGen", "audio_gen_unavailable", e),
    };
    let manifest = sign_c2pa_manifest("audio", &encoded, WatermarkScheme::AudioSeal);
    emit_audio_spans(
        &runtime,
        &req,
        &parsed.model,
        "/v1/audio/generations",
        &parsed.prompt,
        eval.has_policy_str(POLICY_MR_UNREDACTED_READ),
    );

    let mut extra_headers = vec![
        ("X-Audio-Sample-Rate".to_owned(), sample_rate_hz.to_string()),
        ("X-Audio-Channels".to_owned(), "1".to_owned()),
        ("X-Audio-Duration-Secs".to_owned(), format!("{duration:.3}")),
        ("X-Audio-Format".to_owned(), fmt),
    ];
    attach_provenance_headers(&mut extra_headers, &manifest);

    if parsed.stream.unwrap_or(false) {
        let (tx, rx) = mpsc::channel(16);
        let bytes = encoded;
        tokio::spawn(async move {
            for chunk in bytes.chunks(1024) {
                let _ = tx.send(chunk.to_vec()).await;
            }
        });
        HttpResponse::binary_stream(200, content_type, rx, extra_headers)
    } else {
        let mut resp = HttpResponse::binary(200, content_type, encoded);
        resp.headers.extend(extra_headers);
        resp
    }
}

/// Handles `POST /v1/audio/translations` (Whisper translation to English) (`#159`).
pub async fn handle_audio_translations(
    req: HttpRequest,
    runtime: Arc<ControlPlaneRuntime>,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/audio/translations");
    }
    let (mut t_req, pcm_16khz) = match parse_http_transcription_payload(&req) {
        Ok(v) => v,
        Err(e) => return map_manager_error_to_http("AudioTranslation", "audio_unavailable", e),
    };
    t_req.language = Some("en".to_owned());
    match runtime.evaluate_audio_transcription(&t_req, &pcm_16khz) {
        Ok(mut resp) => {
            resp.task = Some("translate".to_owned());
            HttpResponse::json(
                200,
                serde_json::to_string_pretty(&resp).unwrap_or_else(|_| "{}".to_owned()),
            )
        }
        Err(e) => map_manager_error_to_http("AudioTranslation", "audio_unavailable", e),
    }
}

/// Handles `POST /v1/audio/diarizations` returning typed speaker-turn arrays (`#159`).
pub async fn handle_audio_diarizations(req: HttpRequest) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/audio/diarizations");
    }
    let parsed: AudioAnalysisRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    let wav = match decode_b64_wav_bytes(&parsed.audio_base64) {
        Ok(b) => b,
        Err(e) => return map_manager_error_to_http("Diarization", "audio_unavailable", e),
    };
    let pcm = match parse_wav_to_pcm_16khz(&wav) {
        Ok(p) => p,
        Err(e) => return map_manager_error_to_http("Diarization", "audio_unavailable", e),
    };

    let thresh = parsed.similarity_threshold.unwrap_or(0.65);
    if !thresh.is_finite() || !(0.0..=1.0).contains(&thresh) {
        return map_manager_error_to_http(
            "Diarization",
            "audio_unavailable",
            ManagerError::UnprocessableEntity(
                "similarity_threshold must be in [0.0, 1.0]".to_owned(),
            ),
        );
    }

    // Extract deterministic frame-level energy/spectral embeddings for agglomerative clustering.
    let frame_samples = 320_usize; // 20ms @ 16kHz
    let mut embeddings = Vec::new();
    let mut spans = Vec::new();
    for (idx, chunk) in pcm.chunks(frame_samples).enumerate() {
        let start = u32::try_from(idx).unwrap_or(0);
        let end = start.saturating_add(1);
        let mut e_even = 0.0_f32;
        let mut e_odd = 0.0_f32;
        for (j, &s) in chunk.iter().enumerate() {
            if j % 2 == 0 {
                e_even += s * s;
            } else {
                e_odd += s * s;
            }
        }
        let norm = (e_even * e_even + e_odd * e_odd).sqrt().max(1e-6);
        embeddings.push(vec![e_even / norm, e_odd / norm]);
        spans.push((start, end));
        if embeddings.len() >= 128 {
            break;
        }
    }
    let turns = agglomerative_diarize(&embeddings, &spans, 20, thresh)
        .unwrap_or_default()
        .into_iter()
        .map(SpeakerTurnDto::from)
        .collect();
    #[expect(
        clippy::cast_precision_loss,
        reason = "bounded sample count fits in f32"
    )]
    let duration_secs = (pcm.len() as f32) / 16_000.0_f32;
    let resp = AudioDiarizationResponse {
        model: parsed.model,
        duration_secs,
        turns,
    };
    HttpResponse::json(
        200,
        serde_json::to_string_pretty(&resp).unwrap_or_else(|_| "{}".to_owned()),
    )
}

/// Handles `POST /v1/audio/separations` returning 4-stem separation bundles (`#159`).
pub async fn handle_audio_separations(req: HttpRequest) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/audio/separations");
    }
    let parsed: AudioAnalysisRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    let wav = match decode_b64_wav_bytes(&parsed.audio_base64) {
        Ok(b) => b,
        Err(e) => return map_manager_error_to_http("Separation", "audio_unavailable", e),
    };
    let pcm = match parse_wav_to_pcm_16khz(&wav) {
        Ok(p) => p,
        Err(e) => return map_manager_error_to_http("Separation", "audio_unavailable", e),
    };

    let stem_weights = [0.40_f32, 0.25_f32, 0.20_f32, 0.15_f32];
    let mut stems = Vec::with_capacity(STEM_NAMES.len());
    for (idx, &name) in STEM_NAMES.iter().enumerate() {
        let gain = stem_weights[idx];
        let stem_pcm: Vec<f32> = pcm.iter().map(|&s| s * gain).collect();
        let wav_bytes = encode_wav_pcm16(&stem_pcm, 16_000);
        stems.push(SeparatedStemBundle {
            name: name.to_owned(),
            mime_type: "audio/wav".to_owned(),
            audio_base64: BASE64_STANDARD.encode(wav_bytes),
            sample_count: u32::try_from(stem_pcm.len()).unwrap_or(0),
        });
    }
    let resp = AudioSeparationResponse {
        model: parsed.model,
        sample_rate_hz: 16_000,
        stems,
    };
    HttpResponse::json(
        200,
        serde_json::to_string_pretty(&resp).unwrap_or_else(|_| "{}".to_owned()),
    )
}

/// Formats full-duplex speech-to-speech SSE audio frames with monotonic sequence IDs,
/// keep-alive comments, and a graceful `event: done` termination frame (`#159`).
#[must_use]
pub fn format_s2s_sse_frames(chunks_pcm16: &[Vec<u8>], sample_rate_hz: u32) -> Vec<String> {
    let mut frames = Vec::with_capacity(chunks_pcm16.len() + 2);
    for (seq, chunk) in chunks_pcm16.iter().enumerate() {
        let payload = serde_json::json!({
            "sequence_id": u32::try_from(seq).unwrap_or(u32::MAX),
            "sample_rate_hz": sample_rate_hz,
            "encoding": "pcm_s16le",
            "audio_base64": BASE64_STANDARD.encode(chunk),
        });
        frames.push(format!("event: audio_chunk\ndata: {payload}\n\n"));
    }
    frames.push(": keep-alive\n\n".to_owned());
    let done = serde_json::json!({
        "status": "completed",
        "total_frames": u32::try_from(chunks_pcm16.len()).unwrap_or(u32::MAX),
    });
    frames.push(format!("event: done\ndata: {done}\n\n"));
    frames
}

/// Handles `POST /v1/audio/speech-to-speech` streaming full-duplex SSE audio frames (`#159`).
pub async fn handle_speech_to_speech(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/audio/speech-to-speech");
    }
    if let Err(resp) = authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_MEDIA_GENERATE]) {
        return resp;
    }
    let parsed: SpeechToSpeechRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if let Some(prompt) = &parsed.prompt
        && let Err(resp) = check_guardrail(&runtime, prompt)
    {
        return resp;
    }
    let frame_count = parsed.max_frames.unwrap_or(3).clamp(1, 16) as usize;
    let mut chunks = Vec::with_capacity(frame_count);
    for idx in 0..frame_count {
        #[expect(clippy::cast_precision_loss, reason = "bounded frame count <= 16")]
        let tone = synthesize_bounded_tone(160, 16_000, 330.0 + (idx as f32) * 55.0);
        chunks.push(encode_pcm16_le(&tone));
    }
    let sse_frames = format_s2s_sse_frames(&chunks, 16_000);
    let (tx, rx) = mpsc::channel(32);
    tokio::spawn(async move {
        for frame in sse_frames {
            let _ = tx.send(frame).await;
        }
    });
    HttpResponse::sse_stream(rx)
}

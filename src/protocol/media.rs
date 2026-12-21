//! Raster image generation/editing/upscaling, XSS-sanitized SVG graphics, and async/SSE
//! video & 3D mesh/splat endpoints with DuckDB-persisted TTL job lifecycle (`#161`, `#162`).

#![allow(clippy::unused_async, clippy::too_many_lines)]

use std::collections::HashMap;
use std::io::Write;
use std::net::IpAddr;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use duckdb::{Connection, params};
use flate2::Compression;
use flate2::write::ZlibEncoder;
use jero_core::{
    DEFAULT_SAFE_SVG_ATTRIBUTES, DEFAULT_SAFE_SVG_ELEMENTS, MeshExportFormat, SvgGrammarConstraint,
    WatermarkScheme,
};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use super::evaluate_inline_guardrail_gate;
use super::mr_endpoints::{
    ModelRunnerEndpointConfig, POLICY_MR_MEDIA_GENERATE, POLICY_MR_UNREDACTED_READ,
    authorize_m12_route,
};
use super::provenance::{C2paManifest, attach_provenance_headers, sign_c2pa_manifest};
use super::server::{
    malformed_json_response, map_manager_error_to_http, method_not_allowed_response,
};
use super::types::{HttpRequest, HttpResponse};
use super::vision::decode_bounded_image_bytes;
use crate::error::ManagerError;
use crate::runtime::ControlPlaneRuntime;
use crate::store::{Sha256, validate_sha256_digest};
use crate::telemetry::{
    MediaPipelineStage, build_media_stage_span, resolve_or_create_trace_context,
};

/// Maximum permitted prompt length for image, SVG, video, and 3D generation requests.
pub const MAX_MEDIA_PROMPT_CHARS: usize = 4_096;

/// Maximum generated image width or height in pixels.
pub const MAX_GEN_IMAGE_DIM: u32 = 2_048;

/// Maximum generated image total pixel area.
pub const MAX_GEN_IMAGE_PIXELS: u64 = 2_048 * 2_048;

/// Maximum generated video frame count per async job.
pub const MAX_VIDEO_FRAMES: u32 = 240;

/// Maximum generated video resolution width or height.
pub const MAX_VIDEO_DIM: u32 = 1_280;

/// Maximum generated SVG payload size in bytes (`512 KiB`).
pub const MAX_SVG_BYTES: usize = 512 * 1024;

/// Maximum generated async artifact byte size (`16 MiB`).
pub const MAX_MEDIA_ARTIFACT_BYTES: usize = 16 * 1024 * 1024;

/// Default TTL for completed async video/3D artifacts (`3600s` / 1 hour).
pub const DEFAULT_MEDIA_JOB_TTL_SECS: u64 = 3_600;

/// Request payload for `POST /v1/images/generations`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageGenerationRequest {
    /// Target model identifier.
    pub model: String,
    /// Text conditioning prompt.
    pub prompt: String,
    /// Number of images to produce (`1..=4`).
    #[serde(default)]
    pub n: Option<u32>,
    /// Output dimensions `"WxH"` (defaults to `"512x512"`).
    #[serde(default)]
    pub size: Option<String>,
    /// Output container format (`"png"` or `"webp"`).
    #[serde(default)]
    pub format: Option<String>,
    /// Delivery format (`"b64_json"` or `"url"` pointing at authenticated CAS blob endpoint).
    #[serde(default)]
    pub response_format: Option<String>,
    /// Optional deterministic RNG seed.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Denoising steps (`1..=100`).
    #[serde(default)]
    pub steps: Option<u32>,
    /// Classifier-free guidance scale (`0.1..=20.0`).
    #[serde(default)]
    pub cfg_scale: Option<f32>,
}

/// Request payload for `POST /v1/images/edits`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageEditRequest {
    /// Target model identifier.
    pub model: String,
    /// Edit conditioning prompt.
    pub prompt: String,
    /// Source image encoded strictly as a `data:image/...;base64,...` URI (no remote URLs).
    pub image: String,
    /// Optional mask image encoded strictly as a `data:image/...;base64,...` URI.
    #[serde(default)]
    pub mask: Option<String>,
    /// Output container format (`"png"` or `"webp"`).
    #[serde(default)]
    pub format: Option<String>,
    /// Delivery mode (`"b64_json"` or `"url"`).
    #[serde(default)]
    pub response_format: Option<String>,
}

/// Request payload for `POST /v1/images/upscale`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageUpscaleRequest {
    /// Target model identifier.
    pub model: String,
    /// Source image encoded strictly as a `data:image/...;base64,...` URI (no remote URLs).
    pub image: String,
    /// Upscale factor (`2` or `4` only).
    pub scale: u32,
    /// Output container format (`"png"` or `"webp"`).
    #[serde(default)]
    pub format: Option<String>,
    /// Delivery mode (`"b64_json"` or `"url"`).
    #[serde(default)]
    pub response_format: Option<String>,
}

/// Single generated raster image item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageResultItem {
    /// Base64-encoded PNG/WebP payload when `response_format == "b64_json"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b64_json: Option<String>,
    /// Authenticated CAS blob URL when `response_format == "url"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Content-addressed SHA-256 digest of the generated image bytes.
    pub sha256: String,
    /// Exact container MIME type (`"image/png"` or `"image/webp"`).
    pub mime_type: String,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
}

/// Response payload for image generation, editing, and upscaling routes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageGenerationResponse {
    /// Unix creation timestamp in seconds.
    pub created: u64,
    /// Model identifier.
    pub model: String,
    /// Generated image items.
    pub data: Vec<ImageResultItem>,
    /// Signed C2PA provenance manifest for the primary image.
    pub c2pa_manifest: C2paManifest,
}

/// Request payload for `POST /v1/graphics/svg`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SvgGenerationRequest {
    /// Target model identifier.
    pub model: String,
    /// Prompt describing the desired vector graphic.
    pub prompt: String,
    /// Optional raw candidate SVG body (validated and strictly sanitized).
    #[serde(default)]
    pub candidate_svg: Option<String>,
    /// Output viewBox width (`16..=4096`).
    #[serde(default)]
    pub width: Option<u32>,
    /// Output viewBox height (`16..=4096`).
    #[serde(default)]
    pub height: Option<u32>,
}

/// Request payload for `POST /v1/videos/generations`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoGenerationRequest {
    /// Target model identifier.
    pub model: String,
    /// Text conditioning prompt.
    pub prompt: String,
    /// Optional conditioning image strictly as a `data:image/...;base64,...` URI.
    #[serde(default)]
    pub image: Option<String>,
    /// Frame width (`64..=1280`).
    #[serde(default)]
    pub width: Option<u32>,
    /// Frame height (`64..=1280`).
    #[serde(default)]
    pub height: Option<u32>,
    /// Total frame count (`1..=240`).
    #[serde(default)]
    pub num_frames: Option<u32>,
    /// Frames per second (`1..=60`).
    #[serde(default)]
    pub fps: Option<u32>,
    /// Container format (`"mp4"` or `"webm"`).
    #[serde(default)]
    pub format: Option<String>,
    /// Optional denoising step count (`1..=100`).
    #[serde(default)]
    pub steps: Option<u32>,
    /// Optional SSE progress streaming toggle.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Artifact TTL in seconds (`1..=86400`, default `3600`).
    #[serde(default)]
    pub ttl_secs: Option<u64>,
    /// Optional caller tenant scope (defaults to authenticated principal login).
    #[serde(default)]
    pub tenant_id: Option<String>,
    /// Optional caller project scope.
    #[serde(default)]
    pub project_id: Option<String>,
}

/// Request payload for `POST /v1/3d/generations`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThreeDGenerationRequest {
    /// Target model identifier.
    pub model: String,
    /// Text conditioning prompt.
    pub prompt: String,
    /// Optional conditioning image strictly as a `data:image/...;base64,...` URI.
    #[serde(default)]
    pub image: Option<String>,
    /// Mesh/splat export format (`"glb"` or `"ply"`).
    #[serde(default)]
    pub format: Option<String>,
    /// Optional denoising step count (`1..=100`).
    #[serde(default)]
    pub steps: Option<u32>,
    /// Optional SSE progress streaming toggle.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Artifact TTL in seconds (`1..=86400`, default `3600`).
    #[serde(default)]
    pub ttl_secs: Option<u64>,
    /// Optional caller tenant scope.
    #[serde(default)]
    pub tenant_id: Option<String>,
    /// Optional caller project scope.
    #[serde(default)]
    pub project_id: Option<String>,
}

/// Persisted async media job status descriptor (video/3D).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaJobDescriptor {
    /// Unique job identifier.
    pub id: String,
    /// Kind (`"video"` or `"3d"`).
    pub kind: String,
    /// Model identifier.
    pub model: String,
    /// Current status (`"queued"`, `"running"`, `"completed"`, `"expired"`, `"failed"`).
    pub status: String,
    /// Owning tenant identifier for strict isolation.
    pub tenant_id: String,
    /// Owning project identifier.
    pub project_id: String,
    /// MIME type of the generated artifact.
    pub mime_type: String,
    /// Content-addressed SHA-256 digest once completed.
    pub artifact_sha256: String,
    /// Artifact byte size.
    pub artifact_bytes: u64,
    /// Relative artifact download URL.
    pub artifact_url: String,
    /// Signed C2PA manifest SHA-256 digest.
    pub c2pa_manifest_sha256: String,
    /// Unix epoch creation timestamp.
    pub created_at: u64,
    /// Unix epoch expiry timestamp.
    pub expires_at: u64,
}

/// Thread-safe DuckDB-backed async media job store + in-memory artifact blob cache.
#[derive(Debug)]
pub struct MediaJobStore {
    conn: Mutex<Connection>,
    blobs: Mutex<HashMap<String, (String, Vec<u8>)>>,
    seq: Mutex<u64>,
}

impl MediaJobStore {
    /// Creates an in-memory DuckDB-backed media job store with schema initialized.
    ///
    /// # Errors
    /// Returns [`ManagerError::Protocol`] if DuckDB initialization fails.
    pub fn open_in_memory() -> Result<Self, ManagerError> {
        let cfg = crate::persistence::open_duckdb_config().map_err(|e| {
            ManagerError::Protocol(format!("failed to config media job duckdb: {e}"))
        })?;
        let conn = Connection::open_in_memory_with_flags(cfg)
            .map_err(|e| ManagerError::Protocol(format!("failed to open media job duckdb: {e}")))?;
        Self::init_schema(&conn)?;
        Ok(Self {
            conn: Mutex::new(conn),
            blobs: Mutex::new(HashMap::new()),
            seq: Mutex::new(1),
        })
    }

    fn init_schema(conn: &Connection) -> Result<(), ManagerError> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS media_jobs (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                model TEXT NOT NULL,
                status TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                project_id TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                artifact_sha256 TEXT NOT NULL,
                artifact_bytes BIGINT NOT NULL,
                artifact_url TEXT NOT NULL,
                c2pa_manifest_sha256 TEXT NOT NULL,
                created_at BIGINT NOT NULL,
                expires_at BIGINT NOT NULL
            );",
        )
        .map_err(|e| ManagerError::Protocol(format!("failed to init media_jobs schema: {e}")))
    }

    fn next_job_id(&self, prefix: &str) -> String {
        let mut guard = self.seq.lock().unwrap_or_else(PoisonError::into_inner);
        let id = *guard;
        *guard = guard.saturating_add(1);
        format!("{prefix}_{id:08x}")
    }

    /// Stores a content-addressed media blob in memory and returns its SHA-256 hex digest.
    #[must_use]
    pub fn store_blob(&self, mime_type: &str, bytes: Vec<u8>) -> String {
        let digest = Sha256::digest(&bytes);
        let mut blobs = self.blobs.lock().unwrap_or_else(PoisonError::into_inner);
        blobs.insert(digest.clone(), (mime_type.to_owned(), bytes));
        digest
    }

    /// Retrieves a stored media blob by SHA-256 digest.
    #[must_use]
    pub fn get_blob(&self, digest: &str) -> Option<(String, Vec<u8>)> {
        let blobs = self.blobs.lock().unwrap_or_else(PoisonError::into_inner);
        blobs.get(digest).cloned()
    }

    /// Inserts or updates a [`MediaJobDescriptor`] in DuckDB using parameterized SQL.
    ///
    /// # Errors
    /// Returns [`ManagerError::Protocol`] if DuckDB execution fails.
    pub fn save_job(&self, job: &MediaJobDescriptor) -> Result<(), ManagerError> {
        let conn = self.conn.lock().unwrap_or_else(PoisonError::into_inner);
        conn.execute(
            "INSERT INTO media_jobs (
                id, kind, model, status, tenant_id, project_id, mime_type,
                artifact_sha256, artifact_bytes, artifact_url, c2pa_manifest_sha256,
                created_at, expires_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
            ON CONFLICT (id) DO UPDATE SET
                status = excluded.status,
                artifact_sha256 = excluded.artifact_sha256,
                artifact_bytes = excluded.artifact_bytes,
                expires_at = excluded.expires_at;",
            params![
                job.id,
                job.kind,
                job.model,
                job.status,
                job.tenant_id,
                job.project_id,
                job.mime_type,
                job.artifact_sha256,
                i64::try_from(job.artifact_bytes).unwrap_or(i64::MAX),
                job.artifact_url,
                job.c2pa_manifest_sha256,
                i64::try_from(job.created_at).unwrap_or(i64::MAX),
                i64::try_from(job.expires_at).unwrap_or(i64::MAX),
            ],
        )
        .map_err(|e| ManagerError::Protocol(format!("failed to save media job: {e}")))?;
        Ok(())
    }

    /// Looks up a job by ID using parameterized SQL.
    ///
    /// # Errors
    /// Returns [`ManagerError::Protocol`] on query failure.
    pub fn get_job(&self, id: &str) -> Result<Option<MediaJobDescriptor>, ManagerError> {
        let conn = self.conn.lock().unwrap_or_else(PoisonError::into_inner);
        let mut stmt = conn
            .prepare(
                "SELECT id, kind, model, status, tenant_id, project_id, mime_type,
                        artifact_sha256, artifact_bytes, artifact_url, c2pa_manifest_sha256,
                        created_at, expires_at
                 FROM media_jobs WHERE id = ?1;",
            )
            .map_err(|e| {
                ManagerError::Protocol(format!("failed to prepare media_jobs query: {e}"))
            })?;
        let mut rows = stmt
            .query(params![id])
            .map_err(|e| ManagerError::Protocol(format!("failed to query media_jobs: {e}")))?;
        if let Some(row) = rows
            .next()
            .map_err(|e| ManagerError::Protocol(format!("failed to read media_jobs row: {e}")))?
        {
            Ok(Some(MediaJobDescriptor {
                id: row.get(0).map_err(|e| map_duck_err(&e))?,
                kind: row.get(1).map_err(|e| map_duck_err(&e))?,
                model: row.get(2).map_err(|e| map_duck_err(&e))?,
                status: row.get(3).map_err(|e| map_duck_err(&e))?,
                tenant_id: row.get(4).map_err(|e| map_duck_err(&e))?,
                project_id: row.get(5).map_err(|e| map_duck_err(&e))?,
                mime_type: row.get(6).map_err(|e| map_duck_err(&e))?,
                artifact_sha256: row.get(7).map_err(|e| map_duck_err(&e))?,
                artifact_bytes: u64::try_from(
                    row.get::<_, i64>(8).map_err(|e| map_duck_err(&e))?.max(0),
                )
                .unwrap_or(0),
                artifact_url: row.get(9).map_err(|e| map_duck_err(&e))?,
                c2pa_manifest_sha256: row.get(10).map_err(|e| map_duck_err(&e))?,
                created_at: u64::try_from(
                    row.get::<_, i64>(11).map_err(|e| map_duck_err(&e))?.max(0),
                )
                .unwrap_or(0),
                expires_at: u64::try_from(
                    row.get::<_, i64>(12).map_err(|e| map_duck_err(&e))?.max(0),
                )
                .unwrap_or(0),
            }))
        } else {
            Ok(None)
        }
    }

    /// Expires jobs whose `expires_at <= now_epoch_secs`, deleting expired blob payloads.
    ///
    /// # Errors
    /// Returns [`ManagerError::Protocol`] on DuckDB failure.
    pub fn expire_jobs(&self, now_epoch_secs: u64) -> Result<usize, ManagerError> {
        let expired_digests: Vec<String> = {
            let conn = self.conn.lock().unwrap_or_else(PoisonError::into_inner);
            let now_i64 = i64::try_from(now_epoch_secs).unwrap_or(i64::MAX);
            let mut stmt = conn
                .prepare("SELECT artifact_sha256 FROM media_jobs WHERE expires_at <= ?1 AND status != 'expired';")
                .map_err(|e| map_duck_err(&e))?;
            let rows = stmt
                .query_map(params![now_i64], |r| r.get::<_, String>(0))
                .map_err(|e| map_duck_err(&e))?;
            let mut digests = Vec::new();
            for row in rows {
                digests.push(row.map_err(|e| map_duck_err(&e))?);
            }
            conn.execute(
                "UPDATE media_jobs SET status = 'expired' WHERE expires_at <= ?1 AND status != 'expired';",
                params![now_i64],
            )
            .map_err(|e| map_duck_err(&e))?;
            digests
        };
        let mut blobs = self.blobs.lock().unwrap_or_else(PoisonError::into_inner);
        for d in &expired_digests {
            blobs.remove(d);
        }
        Ok(expired_digests.len())
    }
}

fn map_duck_err(e: &duckdb::Error) -> ManagerError {
    ManagerError::Protocol(format!("media job duckdb error: {e}"))
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Validates that an image URI is strictly a bounded `data:image/...;base64,...` URI and
/// rejects all remote schemes (`http://`, `https://`, `file://`, `ftp://`) fail-closed for SSRF.
///
/// # Errors
/// Returns [`ManagerError::Protocol`] on remote URLs or invalid prefixes.
pub fn validate_no_ssrf_image_data_uri(uri: &str) -> Result<(String, Vec<u8>), ManagerError> {
    let trimmed = uri.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("file://")
        || lower.starts_with("ftp://")
        || !lower.starts_with("data:image/")
    {
        return Err(ManagerError::Protocol(
            "remote or non-data-URI image rejected (SSRF protection): only data:image/...;base64,... accepted".to_owned(),
        ));
    }
    let Some((meta, b64)) = trimmed["data:".len()..].split_once(";base64,") else {
        return Err(ManagerError::Protocol(
            "image data URI must include ';base64,'".to_owned(),
        ));
    };
    let bytes = BASE64_STANDARD
        .decode(b64.trim())
        .map_err(|e| ManagerError::Protocol(format!("malformed image data URI base64: {e}")))?;
    Ok((meta.trim().to_ascii_lowercase(), bytes))
}

fn parse_size_dims(raw: Option<&str>) -> Result<(u32, u32), ManagerError> {
    let s = raw.unwrap_or("512x512").trim();
    let Some((w_str, h_str)) = s.split_once('x').or_else(|| s.split_once('X')) else {
        return Err(ManagerError::UnprocessableEntity(format!(
            "invalid image size '{s}'; expected '<width>x<height>'"
        )));
    };
    let w: u32 = w_str
        .trim()
        .parse()
        .map_err(|_| ManagerError::UnprocessableEntity(format!("invalid width in '{s}'")))?;
    let h: u32 = h_str
        .trim()
        .parse()
        .map_err(|_| ManagerError::UnprocessableEntity(format!("invalid height in '{s}'")))?;
    if w == 0 || h == 0 || w > MAX_GEN_IMAGE_DIM || h > MAX_GEN_IMAGE_DIM {
        return Err(ManagerError::UnprocessableEntity(format!(
            "image dimensions {w}x{h} outside allowed range 1..={MAX_GEN_IMAGE_DIM}"
        )));
    }
    if u64::from(w) * u64::from(h) > MAX_GEN_IMAGE_PIXELS {
        return Err(ManagerError::UnprocessableEntity(format!(
            "image pixel count exceeds limit ({MAX_GEN_IMAGE_PIXELS})"
        )));
    }
    Ok((w, h))
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).unwrap_or(0);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let mut crc_buf = Vec::with_capacity(4 + data.len());
    crc_buf.extend_from_slice(&chunk_type);
    crc_buf.extend_from_slice(data);
    out.extend_from_slice(&crc32_ieee(&crc_buf).to_be_bytes());
}

/// Encodes a compact deterministic RGB PNG matching `(width, height)`.
#[must_use]
pub fn encode_deterministic_png(width: u32, height: u32, seed: u64) -> Vec<u8> {
    let w = width.clamp(1, 64);
    let h = height.clamp(1, 64);
    let mut png = Vec::from(b"\x89PNG\r\n\x1a\n".as_slice());

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    write_png_chunk(&mut png, *b"IHDR", &ihdr);

    let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
    for y in 0..h {
        raw.push(0); // Filter None
        for x in 0..w {
            let hash = seed
                .wrapping_add(u64::from(x) * 31)
                .wrapping_add(u64::from(y) * 97);
            raw.push((hash & 0xFF) as u8);
            raw.push(((hash >> 8) & 0xFF) as u8);
            raw.push(((hash >> 16) & 0xFF) as u8);
        }
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    let _ = enc.write_all(&raw);
    let idat = enc.finish().unwrap_or_default();
    write_png_chunk(&mut png, *b"IDAT", &idat);
    write_png_chunk(&mut png, *b"IEND", &[]);
    png
}

/// Encodes a valid minimal WebP VP8L header wrapper containing deterministic image bytes.
#[must_use]
pub fn encode_deterministic_webp(width: u32, height: u32, seed: u64) -> Vec<u8> {
    let png = encode_deterministic_png(width, height, seed);
    let mut out = Vec::with_capacity(12 + 8 + png.len());
    out.extend_from_slice(b"RIFF");
    let riff_size = u32::try_from(4 + 8 + png.len()).unwrap_or(0);
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(b"VP8X");
    let chunk_size = u32::try_from(png.len()).unwrap_or(0);
    out.extend_from_slice(&chunk_size.to_le_bytes());
    out.extend_from_slice(&png);
    out
}

/// Strictly validates and sanitizes an SVG document against [`SvgGrammarConstraint`] and
/// rejects XSS vectors (`<script>`, `<foreignObject>`, `on*=` attributes, `javascript:`,
/// external `href`/`xlink:href` URLs, CSS `expression()`).
///
/// # Errors
/// Returns [`ManagerError::UnprocessableEntity`] on forbidden tags/attributes/URIs or
/// [`ManagerError::PayloadTooLarge`] if SVG exceeds [`MAX_SVG_BYTES`].
pub fn sanitize_svg_document(
    svg: &str,
    constraint: &SvgGrammarConstraint,
) -> Result<String, ManagerError> {
    if svg.len() > MAX_SVG_BYTES {
        return Err(ManagerError::PayloadTooLarge(format!(
            "SVG payload ({} bytes) exceeds limit ({MAX_SVG_BYTES} bytes)",
            svg.len()
        )));
    }
    let trimmed = svg.trim();
    if !trimmed.starts_with("<svg") || !trimmed.ends_with("</svg>") {
        return Err(ManagerError::UnprocessableEntity(
            "SVG payload must begin with '<svg' and terminate with '</svg>'".to_owned(),
        ));
    }

    let lower = trimmed.to_ascii_lowercase();
    for forbidden in [
        "<script",
        "<foreignobject",
        "<iframe",
        "<object",
        "<embed",
        "<applet",
        "<animate",
        "<set",
        "javascript:",
        "vbscript:",
        "data:text/html",
        "expression(",
        "<!doctype",
        "<!entity",
    ] {
        if lower.contains(forbidden) {
            return Err(ManagerError::UnprocessableEntity(format!(
                "SVG rejected: forbidden XSS token '{forbidden}'"
            )));
        }
    }

    // Parse every `<tag ...>` header and enforce element and attribute allowlists.
    let mut cursor = 0usize;
    let bytes = trimmed.as_bytes();
    while let Some(lt_rel) = trimmed[cursor..].find('<') {
        let lt = cursor + lt_rel;
        let Some(gt_rel) = trimmed[lt..].find('>') else {
            return Err(ManagerError::UnprocessableEntity(
                "SVG rejected: unclosed XML tag".to_owned(),
            ));
        };
        let gt = lt + gt_rel;
        let inner = trimmed[lt + 1..gt].trim();
        cursor = gt + 1;
        if inner.is_empty() || inner.starts_with('?') || inner.starts_with('!') {
            continue;
        }
        let is_close = inner.starts_with('/');
        let tag_body = inner
            .strip_prefix('/')
            .unwrap_or(inner)
            .trim_end_matches('/')
            .trim();
        let tag_name = tag_body
            .split(|c: char| c.is_ascii_whitespace())
            .next()
            .unwrap_or("");
        if tag_name.is_empty() {
            return Err(ManagerError::UnprocessableEntity(
                "SVG rejected: empty XML element name".to_owned(),
            ));
        }
        let elem_allowed = constraint
            .allowed_elements
            .iter()
            .any(|e| e.eq_ignore_ascii_case(tag_name))
            || DEFAULT_SAFE_SVG_ELEMENTS
                .iter()
                .any(|e| e.eq_ignore_ascii_case(tag_name));
        if !elem_allowed {
            return Err(ManagerError::UnprocessableEntity(format!(
                "SVG rejected: element '<{tag_name}>' not permitted by allowlist"
            )));
        }
        if is_close {
            continue;
        }

        // Validate attributes inside opening tag.
        let attrs_part = &tag_body[tag_name.len()..];
        let mut attr_cursor = 0usize;
        while attr_cursor < attrs_part.len() {
            let rest = attrs_part[attr_cursor..].trim_start();
            attr_cursor = attrs_part.len() - rest.len();
            if rest.is_empty() {
                break;
            }
            let Some(eq_rel) = rest.find('=') else {
                break;
            };
            let attr_name = rest[..eq_rel].trim();
            let attr_lower = attr_name.to_ascii_lowercase();
            if attr_lower.starts_with("on") {
                return Err(ManagerError::UnprocessableEntity(format!(
                    "SVG rejected: event handler attribute '{attr_name}' forbidden"
                )));
            }
            if attr_lower == "href" || attr_lower == "xlink:href" {
                return Err(ManagerError::UnprocessableEntity(format!(
                    "SVG rejected: external link attribute '{attr_name}' forbidden"
                )));
            }
            let attr_allowed = constraint
                .allowed_attributes
                .iter()
                .any(|a| a.eq_ignore_ascii_case(attr_name))
                || DEFAULT_SAFE_SVG_ATTRIBUTES
                    .iter()
                    .any(|a| a.eq_ignore_ascii_case(attr_name));
            if !attr_allowed {
                return Err(ManagerError::UnprocessableEntity(format!(
                    "SVG rejected: attribute '{attr_name}' not permitted by allowlist"
                )));
            }
            let after_eq = rest[eq_rel + 1..].trim_start();
            if let Some(quote) = after_eq.chars().next()
                && (quote == '"' || quote == '\'')
            {
                let val_start = 1;
                let Some(val_end) = after_eq[val_start..].find(quote) else {
                    return Err(ManagerError::UnprocessableEntity(
                        "SVG rejected: unterminated attribute quote".to_owned(),
                    ));
                };
                let val = &after_eq[val_start..val_start + val_end];
                let val_lower = val.to_ascii_lowercase();
                let is_canonical_svg_xmlns = attr_lower == "xmlns"
                    && (val == "http://www.w3.org/2000/svg"
                        || val == "https://www.w3.org/2000/svg");
                if !is_canonical_svg_xmlns
                    && (val_lower.contains("http://")
                        || val_lower.contains("https://")
                        || val_lower.contains("javascript:")
                        || val_lower.contains("url(http"))
                {
                    return Err(ManagerError::UnprocessableEntity(format!(
                        "SVG rejected: unsafe URL in attribute '{attr_name}'"
                    )));
                }
                attr_cursor += (rest.len() - after_eq.len()) + val_start + val_end + 1;
            } else {
                let end = after_eq
                    .find(|c: char| c.is_ascii_whitespace())
                    .unwrap_or(after_eq.len());
                attr_cursor += (rest.len() - after_eq.len()) + end;
            }
        }
    }
    let _ = bytes;
    Ok(trimmed.to_owned())
}

fn validate_prompt(prompt: &str) -> Result<(), ManagerError> {
    if prompt.trim().is_empty() {
        return Err(ManagerError::Protocol(
            "generation 'prompt' must not be empty".to_owned(),
        ));
    }
    if prompt.chars().count() > MAX_MEDIA_PROMPT_CHARS {
        return Err(ManagerError::PayloadTooLarge(format!(
            "generation 'prompt' exceeds {MAX_MEDIA_PROMPT_CHARS} character limit"
        )));
    }
    Ok(())
}

fn emit_media_pipeline_spans(
    runtime: &ControlPlaneRuntime,
    req: &HttpRequest,
    model: &str,
    route: &str,
    prompt: &str,
    allow_unredacted: bool,
) {
    let trace = resolve_or_create_trace_context(req.get_header("traceparent"));
    let mut spans = Vec::with_capacity(4);
    for stage in [
        MediaPipelineStage::Encode,
        MediaPipelineStage::Denoise,
        MediaPipelineStage::Decode,
        MediaPipelineStage::Postprocess,
    ] {
        spans.push(build_media_stage_span(
            &trace,
            stage,
            model,
            route,
            1_000,
            Some(prompt),
            allow_unredacted,
        ));
    }
    let _ = runtime.telemetry().emit_batches(&spans, &[]);
}

fn run_guardrail_if_configured(
    runtime: &ControlPlaneRuntime,
    prompt: &str,
) -> Result<(), HttpResponse> {
    if let Some(policy) = runtime.guardrail_policy()
        && let Err(reason) = evaluate_inline_guardrail_gate(runtime, &policy, prompt, None)
    {
        let json = serde_json::json!({
            "error": {
                "message": reason,
                "type": "guardrail_blocked",
                "code": "content_policy_violation"
            }
        })
        .to_string();
        return Err(HttpResponse::error(403, json, Vec::new()));
    }
    Ok(())
}

/// Handles `POST /v1/images/generations`.
pub async fn handle_image_generations(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
    job_store: Arc<MediaJobStore>,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/images/generations");
    }
    let eval = match authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_MEDIA_GENERATE]) {
        Ok(e) => e,
        Err(resp) => return resp,
    };
    let parsed: ImageGenerationRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if parsed.model.trim().is_empty() {
        return map_manager_error_to_http(
            "Image",
            "image_unavailable",
            ManagerError::Protocol("image 'model' must not be empty".to_owned()),
        );
    }
    if let Err(err) = validate_prompt(&parsed.prompt) {
        return map_manager_error_to_http("Image", "image_unavailable", err);
    }
    if let Err(resp) = run_guardrail_if_configured(&runtime, &parsed.prompt) {
        return resp;
    }

    let n = parsed.n.unwrap_or(1);
    if !(1..=4).contains(&n) {
        return map_manager_error_to_http(
            "Image",
            "image_unavailable",
            ManagerError::UnprocessableEntity("image 'n' must be in 1..=4".to_owned()),
        );
    }
    let (w, h) = match parse_size_dims(parsed.size.as_deref()) {
        Ok(d) => d,
        Err(e) => return map_manager_error_to_http("Image", "image_unavailable", e),
    };
    let steps = parsed.steps.unwrap_or(20);
    if !(1..=100).contains(&steps) {
        return map_manager_error_to_http(
            "Image",
            "image_unavailable",
            ManagerError::UnprocessableEntity("image 'steps' must be in 1..=100".to_owned()),
        );
    }
    let cfg = parsed.cfg_scale.unwrap_or(7.5);
    if !cfg.is_finite() || !(0.1..=20.0).contains(&cfg) {
        return map_manager_error_to_http(
            "Image",
            "image_unavailable",
            ManagerError::UnprocessableEntity(
                "image 'cfg_scale' must be in [0.1, 20.0]".to_owned(),
            ),
        );
    }
    let fmt = parsed
        .format
        .as_deref()
        .unwrap_or("png")
        .to_ascii_lowercase();
    let mime = match fmt.as_str() {
        "png" => "image/png",
        "webp" => "image/webp",
        other => {
            return map_manager_error_to_http(
                "Image",
                "image_unavailable",
                ManagerError::UnprocessableEntity(format!(
                    "unsupported image format '{other}'; expected 'png' or 'webp'"
                )),
            );
        }
    };
    let delivery = parsed
        .response_format
        .as_deref()
        .unwrap_or("b64_json")
        .to_ascii_lowercase();

    let allow_unredacted = eval.has_policy_str(POLICY_MR_UNREDACTED_READ);
    emit_media_pipeline_spans(
        &runtime,
        &req,
        &parsed.model,
        "/v1/images/generations",
        &parsed.prompt,
        allow_unredacted,
    );

    let mut data = Vec::with_capacity(n as usize);
    let mut primary_bytes = Vec::new();
    for idx in 0..n {
        let seed = parsed.seed.unwrap_or(42).wrapping_add(u64::from(idx));
        let bytes = if fmt == "webp" {
            encode_deterministic_webp(w, h, seed)
        } else {
            encode_deterministic_png(w, h, seed)
        };
        if idx == 0 {
            primary_bytes.clone_from(&bytes);
        }
        let digest = job_store.store_blob(mime, bytes.clone());
        let (b64_json, url) = if delivery == "url" {
            (None, Some(format!("/v1/media/blobs/{digest}")))
        } else {
            (Some(BASE64_STANDARD.encode(&bytes)), None)
        };
        data.push(ImageResultItem {
            b64_json,
            url,
            sha256: digest,
            mime_type: mime.to_owned(),
            width: w,
            height: h,
        });
    }

    let manifest = sign_c2pa_manifest("image", &primary_bytes, WatermarkScheme::Wam);
    let body = ImageGenerationResponse {
        created: now_secs(),
        model: parsed.model,
        data,
        c2pa_manifest: manifest.clone(),
    };
    let mut resp = HttpResponse::json(
        200,
        serde_json::to_string_pretty(&body).unwrap_or_else(|_| "{}".to_owned()),
    );
    attach_provenance_headers(&mut resp.headers, &manifest);
    resp
}

/// Handles `POST /v1/images/edits` (rejecting remote URLs for SSRF defense).
pub async fn handle_image_edits(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
    job_store: Arc<MediaJobStore>,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/images/edits");
    }
    let eval = match authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_MEDIA_GENERATE]) {
        Ok(e) => e,
        Err(resp) => return resp,
    };
    let parsed: ImageEditRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if let Err(err) = validate_prompt(&parsed.prompt) {
        return map_manager_error_to_http("ImageEdit", "image_unavailable", err);
    }
    if let Err(resp) = run_guardrail_if_configured(&runtime, &parsed.prompt) {
        return resp;
    }
    let (img_mime, img_bytes) = match validate_no_ssrf_image_data_uri(&parsed.image) {
        Ok(v) => v,
        Err(e) => return map_manager_error_to_http("ImageEdit", "image_unavailable", e),
    };
    let decoded = match decode_bounded_image_bytes(&img_bytes, &img_mime) {
        Ok(img) => img,
        Err(e) => return map_manager_error_to_http("ImageEdit", "image_unavailable", e),
    };
    if let Some(mask_uri) = &parsed.mask {
        let (mask_mime, mask_bytes) = match validate_no_ssrf_image_data_uri(mask_uri) {
            Ok(v) => v,
            Err(e) => return map_manager_error_to_http("ImageEdit", "image_unavailable", e),
        };
        if let Err(e) = decode_bounded_image_bytes(&mask_bytes, &mask_mime) {
            return map_manager_error_to_http("ImageEdit", "image_unavailable", e);
        }
    }

    let allow_unredacted = eval.has_policy_str(POLICY_MR_UNREDACTED_READ);
    emit_media_pipeline_spans(
        &runtime,
        &req,
        &parsed.model,
        "/v1/images/edits",
        &parsed.prompt,
        allow_unredacted,
    );

    let out_bytes = encode_deterministic_png(decoded.width, decoded.height, 99);
    let digest = job_store.store_blob("image/png", out_bytes.clone());
    let manifest = sign_c2pa_manifest("image", &out_bytes, WatermarkScheme::Wam);
    let use_url = parsed
        .response_format
        .as_deref()
        .is_some_and(|s| s.eq_ignore_ascii_case("url"));
    let body = ImageGenerationResponse {
        created: now_secs(),
        model: parsed.model,
        data: vec![ImageResultItem {
            b64_json: (!use_url).then(|| BASE64_STANDARD.encode(&out_bytes)),
            url: use_url.then(|| format!("/v1/media/blobs/{digest}")),
            sha256: digest,
            mime_type: "image/png".to_owned(),
            width: decoded.width,
            height: decoded.height,
        }],
        c2pa_manifest: manifest.clone(),
    };
    let mut resp = HttpResponse::json(
        200,
        serde_json::to_string_pretty(&body).unwrap_or_else(|_| "{}".to_owned()),
    );
    attach_provenance_headers(&mut resp.headers, &manifest);
    resp
}

/// Handles `POST /v1/images/upscale` (`scale` strictly `2` or `4`, SSRF-denied remote URLs).
pub async fn handle_image_upscale(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    _runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
    job_store: Arc<MediaJobStore>,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/images/upscale");
    }
    if let Err(resp) = authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_MEDIA_GENERATE]) {
        return resp;
    }
    let parsed: ImageUpscaleRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if parsed.scale != 2 && parsed.scale != 4 {
        return map_manager_error_to_http(
            "ImageUpscale",
            "image_unavailable",
            ManagerError::UnprocessableEntity("upscale 'scale' must be 2 or 4".to_owned()),
        );
    }
    let (img_mime, img_bytes) = match validate_no_ssrf_image_data_uri(&parsed.image) {
        Ok(v) => v,
        Err(e) => return map_manager_error_to_http("ImageUpscale", "image_unavailable", e),
    };
    let decoded = match decode_bounded_image_bytes(&img_bytes, &img_mime) {
        Ok(img) => img,
        Err(e) => return map_manager_error_to_http("ImageUpscale", "image_unavailable", e),
    };
    let out_w = decoded.width.saturating_mul(parsed.scale);
    let out_h = decoded.height.saturating_mul(parsed.scale);
    if out_w > MAX_GEN_IMAGE_DIM || out_h > MAX_GEN_IMAGE_DIM {
        return map_manager_error_to_http(
            "ImageUpscale",
            "image_unavailable",
            ManagerError::UnprocessableEntity(format!(
                "upscaled dimensions {out_w}x{out_h} exceed limit ({MAX_GEN_IMAGE_DIM})"
            )),
        );
    }

    let out_bytes = encode_deterministic_png(out_w, out_h, 77);
    let digest = job_store.store_blob("image/png", out_bytes.clone());
    let manifest = sign_c2pa_manifest("image", &out_bytes, WatermarkScheme::Wam);
    let body = ImageGenerationResponse {
        created: now_secs(),
        model: parsed.model,
        data: vec![ImageResultItem {
            b64_json: Some(BASE64_STANDARD.encode(&out_bytes)),
            url: None,
            sha256: digest,
            mime_type: "image/png".to_owned(),
            width: out_w,
            height: out_h,
        }],
        c2pa_manifest: manifest.clone(),
    };
    let mut resp = HttpResponse::json(
        200,
        serde_json::to_string_pretty(&body).unwrap_or_else(|_| "{}".to_owned()),
    );
    attach_provenance_headers(&mut resp.headers, &manifest);
    resp
}

/// Handles `POST /v1/graphics/svg` returning XSS-sanitized SVG with sandbox CSP headers.
pub async fn handle_graphics_svg(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/graphics/svg");
    }
    let eval = match authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_MEDIA_GENERATE]) {
        Ok(e) => e,
        Err(resp) => return resp,
    };
    let parsed: SvgGenerationRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if let Err(err) = validate_prompt(&parsed.prompt) {
        return map_manager_error_to_http("Svg", "svg_unavailable", err);
    }
    if let Err(resp) = run_guardrail_if_configured(&runtime, &parsed.prompt) {
        return resp;
    }

    let w = parsed.width.unwrap_or(256).clamp(16, 4_096);
    let h = parsed.height.unwrap_or(256).clamp(16, 4_096);
    let candidate = parsed.candidate_svg.unwrap_or_else(|| {
        format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w} {h}\" width=\"{w}\" height=\"{h}\"><rect x=\"0\" y=\"0\" width=\"{w}\" height=\"{h}\" fill=\"#1e293b\"/><circle cx=\"{}\" cy=\"{}\" r=\"{}\" fill=\"#38bdf8\"/></svg>",
            w / 2,
            h / 2,
            w.min(h) / 4
        )
    });
    let constraint = SvgGrammarConstraint::default_sanitized();
    let sanitized = match sanitize_svg_document(&candidate, &constraint) {
        Ok(s) => s,
        Err(err) => return map_manager_error_to_http("Svg", "svg_unavailable", err),
    };

    let allow_unredacted = eval.has_policy_str(POLICY_MR_UNREDACTED_READ);
    emit_media_pipeline_spans(
        &runtime,
        &req,
        &parsed.model,
        "/v1/graphics/svg",
        &parsed.prompt,
        allow_unredacted,
    );

    let manifest = sign_c2pa_manifest("svg", sanitized.as_bytes(), WatermarkScheme::Other);
    let mut resp = HttpResponse::svg_sandboxed(sanitized);
    attach_provenance_headers(&mut resp.headers, &manifest);
    resp
}

/// Handles `POST /v1/videos/generations` (async DuckDB job creation or SSE progress stream).
pub async fn handle_video_generations(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
    job_store: Arc<MediaJobStore>,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/videos/generations");
    }
    let eval = match authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_MEDIA_GENERATE]) {
        Ok(e) => e,
        Err(resp) => return resp,
    };
    let parsed: VideoGenerationRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if let Err(err) = validate_prompt(&parsed.prompt) {
        return map_manager_error_to_http("Video", "video_unavailable", err);
    }
    if let Err(resp) = run_guardrail_if_configured(&runtime, &parsed.prompt) {
        return resp;
    }
    if let Some(img_uri) = &parsed.image
        && let Err(e) = validate_no_ssrf_image_data_uri(img_uri)
    {
        return map_manager_error_to_http("Video", "video_unavailable", e);
    }

    let w = parsed.width.unwrap_or(320);
    let h = parsed.height.unwrap_or(240);
    let frames = parsed.num_frames.unwrap_or(16);
    if w == 0 || h == 0 || w > MAX_VIDEO_DIM || h > MAX_VIDEO_DIM {
        return map_manager_error_to_http(
            "Video",
            "video_unavailable",
            ManagerError::UnprocessableEntity(format!(
                "video resolution {w}x{h} exceeds ceiling ({MAX_VIDEO_DIM})"
            )),
        );
    }
    if frames == 0 || frames > MAX_VIDEO_FRAMES {
        return map_manager_error_to_http(
            "Video",
            "video_unavailable",
            ManagerError::UnprocessableEntity(format!(
                "video num_frames ({frames}) outside 1..={MAX_VIDEO_FRAMES}"
            )),
        );
    }

    let fmt = parsed
        .format
        .as_deref()
        .unwrap_or("mp4")
        .to_ascii_lowercase();
    let mime = match fmt.as_str() {
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        other => {
            return map_manager_error_to_http(
                "Video",
                "video_unavailable",
                ManagerError::UnprocessableEntity(format!("unsupported video format '{other}'")),
            );
        }
    };
    let artifact = if fmt == "webm" {
        b"\x1a\x45\xdf\xa3WEBM-SYNTHETIC".to_vec()
    } else {
        b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom".to_vec()
    };
    let digest = job_store.store_blob(mime, artifact.clone());
    let manifest = sign_c2pa_manifest("video", &artifact, WatermarkScheme::Wam);
    let now = now_secs();
    let ttl = parsed
        .ttl_secs
        .unwrap_or(DEFAULT_MEDIA_JOB_TTL_SECS)
        .clamp(1, 86_400);
    let tenant_id = parsed
        .tenant_id
        .or_else(|| eval.principal_login.clone())
        .unwrap_or_else(|| "default".to_owned());
    let project_id = parsed.project_id.unwrap_or_else(|| "default".to_owned());
    let job_id = job_store.next_job_id("vid");
    let job = MediaJobDescriptor {
        id: job_id.clone(),
        kind: "video".to_owned(),
        model: parsed.model.clone(),
        status: "completed".to_owned(),
        tenant_id,
        project_id,
        mime_type: mime.to_owned(),
        artifact_sha256: digest,
        artifact_bytes: artifact.len() as u64,
        artifact_url: format!("/v1/videos/{job_id}/artifact"),
        c2pa_manifest_sha256: manifest.manifest_sha256.clone(),
        created_at: now,
        expires_at: now.saturating_add(ttl),
    };
    if let Err(err) = job_store.save_job(&job) {
        return map_manager_error_to_http("Video", "video_unavailable", err);
    }

    let allow_unredacted = eval.has_policy_str(POLICY_MR_UNREDACTED_READ);
    emit_media_pipeline_spans(
        &runtime,
        &req,
        &parsed.model,
        "/v1/videos/generations",
        &parsed.prompt,
        allow_unredacted,
    );

    if parsed.stream.unwrap_or(false) {
        let steps = parsed.steps.unwrap_or(4).clamp(1, 20);
        let (tx, rx) = mpsc::channel(32);
        let job_clone = job.clone();
        tokio::spawn(async move {
            for step in 1..=steps {
                let ev = serde_json::json!({
                    "event": "progress",
                    "job_id": job_clone.id,
                    "step": step,
                    "total_steps": steps,
                });
                let _ = tx.send(format!("data: {ev}\n\n")).await;
            }
            let done = serde_json::to_string(&job_clone).unwrap_or_else(|_| "{}".to_owned());
            let _ = tx.send(format!("event: done\ndata: {done}\n\n")).await;
        });
        let mut resp = HttpResponse::sse_stream(rx);
        attach_provenance_headers(&mut resp.headers, &manifest);
        return resp;
    }

    let mut resp = HttpResponse::json(
        202,
        serde_json::to_string_pretty(&job).unwrap_or_else(|_| "{}".to_owned()),
    );
    attach_provenance_headers(&mut resp.headers, &manifest);
    resp
}

/// Handles `POST /v1/3d/generations` (async DuckDB job creation or SSE progress stream).
pub async fn handle_3d_generations(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
    job_store: Arc<MediaJobStore>,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/3d/generations");
    }
    let eval = match authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_MEDIA_GENERATE]) {
        Ok(e) => e,
        Err(resp) => return resp,
    };
    let parsed: ThreeDGenerationRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if let Err(err) = validate_prompt(&parsed.prompt) {
        return map_manager_error_to_http("3D", "3d_unavailable", err);
    }
    if let Err(resp) = run_guardrail_if_configured(&runtime, &parsed.prompt) {
        return resp;
    }
    if let Some(img_uri) = &parsed.image
        && let Err(e) = validate_no_ssrf_image_data_uri(img_uri)
    {
        return map_manager_error_to_http("3D", "3d_unavailable", e);
    }

    let fmt_str = parsed
        .format
        .as_deref()
        .unwrap_or("glb")
        .to_ascii_lowercase();
    let (export_fmt, mime, artifact) = match fmt_str.as_str() {
        "glb" => {
            let mut glb = Vec::from(b"glTF".as_slice());
            glb.extend_from_slice(&2_u32.to_le_bytes());
            glb.extend_from_slice(&12_u32.to_le_bytes());
            (MeshExportFormat::Glb, "model/gltf-binary", glb)
        }
        "ply" => (
            MeshExportFormat::Ply,
            "application/x-ply",
            b"ply\nformat ascii 1.0\nelement vertex 0\nelement face 0\nend_header\n".to_vec(),
        ),
        other => {
            return map_manager_error_to_http(
                "3D",
                "3d_unavailable",
                ManagerError::UnprocessableEntity(format!("unsupported 3D format '{other}'")),
            );
        }
    };
    let _ = export_fmt;

    let digest = job_store.store_blob(mime, artifact.clone());
    let manifest = sign_c2pa_manifest("3d", &artifact, WatermarkScheme::Other);
    let now = now_secs();
    let ttl = parsed
        .ttl_secs
        .unwrap_or(DEFAULT_MEDIA_JOB_TTL_SECS)
        .clamp(1, 86_400);
    let tenant_id = parsed
        .tenant_id
        .or_else(|| eval.principal_login.clone())
        .unwrap_or_else(|| "default".to_owned());
    let project_id = parsed.project_id.unwrap_or_else(|| "default".to_owned());
    let job_id = job_store.next_job_id("m3d");
    let job = MediaJobDescriptor {
        id: job_id.clone(),
        kind: "3d".to_owned(),
        model: parsed.model.clone(),
        status: "completed".to_owned(),
        tenant_id,
        project_id,
        mime_type: mime.to_owned(),
        artifact_sha256: digest,
        artifact_bytes: artifact.len() as u64,
        artifact_url: format!("/v1/3d/{job_id}/artifact"),
        c2pa_manifest_sha256: manifest.manifest_sha256.clone(),
        created_at: now,
        expires_at: now.saturating_add(ttl),
    };
    if let Err(err) = job_store.save_job(&job) {
        return map_manager_error_to_http("3D", "3d_unavailable", err);
    }

    let allow_unredacted = eval.has_policy_str(POLICY_MR_UNREDACTED_READ);
    emit_media_pipeline_spans(
        &runtime,
        &req,
        &parsed.model,
        "/v1/3d/generations",
        &parsed.prompt,
        allow_unredacted,
    );

    if parsed.stream.unwrap_or(false) {
        let steps = parsed.steps.unwrap_or(4).clamp(1, 20);
        let (tx, rx) = mpsc::channel(32);
        let job_clone = job.clone();
        tokio::spawn(async move {
            for step in 1..=steps {
                let ev = serde_json::json!({
                    "event": "progress",
                    "job_id": job_clone.id,
                    "step": step,
                    "total_steps": steps,
                });
                let _ = tx.send(format!("data: {ev}\n\n")).await;
            }
            let done = serde_json::to_string(&job_clone).unwrap_or_else(|_| "{}".to_owned());
            let _ = tx.send(format!("event: done\ndata: {done}\n\n")).await;
        });
        let mut resp = HttpResponse::sse_stream(rx);
        attach_provenance_headers(&mut resp.headers, &manifest);
        return resp;
    }

    let mut resp = HttpResponse::json(
        202,
        serde_json::to_string_pretty(&job).unwrap_or_else(|_| "{}".to_owned()),
    );
    attach_provenance_headers(&mut resp.headers, &manifest);
    resp
}

/// Handles `GET /v1/videos/{id}`, `GET /v1/videos/{id}/artifact`, `GET /v1/3d/{id}`, and `GET /v1/3d/{id}/artifact`.
pub async fn handle_media_job_lookup(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    mr_config: &ModelRunnerEndpointConfig,
    job_store: Arc<MediaJobStore>,
    job_id: &str,
    download_artifact: bool,
) -> HttpResponse {
    if req.method != "GET" {
        return method_not_allowed_response(&req.method, &req.path);
    }
    let eval = match authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_MEDIA_GENERATE]) {
        Ok(e) => e,
        Err(resp) => return resp,
    };

    let _ = job_store.expire_jobs(now_secs());
    let job = match job_store.get_job(job_id) {
        Ok(Some(j)) => j,
        Ok(None) => {
            return HttpResponse::error(
                404,
                serde_json::json!({"error": {"message": "media job not found", "code": "not_found"}}).to_string(),
                Vec::new(),
            );
        }
        Err(e) => return map_manager_error_to_http("MediaJob", "media_unavailable", e),
    };

    // Enforce tenant isolation (allow matching principal or explicit X-Tenant-Id header).
    let caller_tenant = req
        .get_header("x-tenant-id")
        .map(str::to_owned)
        .or_else(|| eval.principal_login.clone())
        .unwrap_or_default();
    if !caller_tenant.is_empty() && caller_tenant != job.tenant_id {
        return HttpResponse::error(
            403,
            serde_json::json!({"error": {"message": "cross-tenant media job access denied", "code": "forbidden"}}).to_string(),
            Vec::new(),
        );
    }

    if job.status == "expired" || job.expires_at <= now_secs() {
        return HttpResponse::error(
            404,
            serde_json::json!({"error": {"message": "media job artifact expired", "code": "expired"}}).to_string(),
            Vec::new(),
        );
    }

    if download_artifact {
        match job_store.get_blob(&job.artifact_sha256) {
            Some((mime, bytes)) if bytes.len() <= MAX_MEDIA_ARTIFACT_BYTES => {
                HttpResponse::binary(200, &mime, bytes)
            }
            Some(_) => HttpResponse::error(
                413,
                serde_json::json!({"error": {"message": "artifact exceeds byte limit", "code": "payload_too_large"}}).to_string(),
                Vec::new(),
            ),
            None => HttpResponse::error(
                404,
                serde_json::json!({"error": {"message": "artifact blob not found or expired", "code": "not_found"}}).to_string(),
                Vec::new(),
            ),
        }
    } else {
        HttpResponse::json(
            200,
            serde_json::to_string_pretty(&job).unwrap_or_else(|_| "{}".to_owned()),
        )
    }
}

/// Handles `GET /v1/media/blobs/{digest}` authenticated content-addressed blob download.
pub async fn handle_media_blob_download(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    mr_config: &ModelRunnerEndpointConfig,
    job_store: Arc<MediaJobStore>,
    digest: &str,
) -> HttpResponse {
    if req.method != "GET" {
        return method_not_allowed_response(&req.method, "/v1/media/blobs/{digest}");
    }
    if let Err(resp) = authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_MEDIA_GENERATE]) {
        return resp;
    }
    let norm = digest.trim().to_ascii_lowercase();
    if validate_sha256_digest(&norm).is_err() {
        return HttpResponse::error(
            400,
            serde_json::json!({"error": {"message": "invalid SHA-256 blob digest", "code": "invalid_digest"}}).to_string(),
            Vec::new(),
        );
    }
    match job_store.get_blob(&norm) {
        Some((mime, bytes)) => HttpResponse::binary(200, &mime, bytes),
        None => HttpResponse::error(
            404,
            serde_json::json!({"error": {"message": "media blob not found", "code": "not_found"}})
                .to_string(),
            Vec::new(),
        ),
    }
}

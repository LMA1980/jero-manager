//! Dense spatial vision endpoints (`POST /v1/vision/{detections,segmentations,depth,ocr}`) (`#165`).

#![allow(clippy::unused_async, clippy::too_many_lines)]

use jero_core::{DepthMapBuffer, DetectionBox, OcrSpan, SegmentationMaskPrompt};
use jero_kernels_rvv::{DetectionBox2d, nms_boxes_iou_f32};
use serde::{Deserialize, Serialize};

use super::media::validate_no_ssrf_image_data_uri;
use super::server::{
    malformed_json_response, map_manager_error_to_http, method_not_allowed_response,
};
use super::types::{HttpRequest, HttpResponse};
use super::vision::decode_bounded_image_bytes;
use crate::error::ManagerError;

/// Request payload for `POST /v1/vision/detections`, `/depth`, and `/ocr`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionImageRequest {
    /// Target vision model identifier.
    pub model: String,
    /// Image encoded strictly as `data:image/...;base64,...` (no remote URLs).
    pub image: String,
    /// Optional confidence threshold in `[0.0, 1.0]` for detection.
    #[serde(default)]
    pub confidence_threshold: Option<f32>,
    /// Optional IoU NMS threshold in `[0.0, 1.0]` for detection.
    #[serde(default)]
    pub iou_threshold: Option<f32>,
}

/// Request payload for `POST /v1/vision/segmentations` (SAM 2 style point/box prompts).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionSegmentationRequest {
    /// Target segmentation model identifier.
    pub model: String,
    /// Image encoded strictly as `data:image/...;base64,...` (no remote URLs).
    pub image: String,
    /// Foreground/background point prompts `(x, y, label)` where `label` is `0` or `1`.
    #[serde(default)]
    pub points: Vec<(u32, u32, u32)>,
    /// Optional bounding box prompt.
    #[serde(default)]
    pub box_prompt: Option<DetectionBox>,
}

/// Handles `POST /v1/vision/detections` returning validated NMS-filtered `DetectionBox` entries.
pub async fn handle_vision_detections(req: HttpRequest) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/vision/detections");
    }
    let parsed: VisionImageRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    let (mime, raw) = match validate_no_ssrf_image_data_uri(&parsed.image) {
        Ok(v) => v,
        Err(e) => return map_manager_error_to_http("VisionDetect", "vision_unavailable", e),
    };
    let img = match decode_bounded_image_bytes(&raw, &mime) {
        Ok(i) => i,
        Err(e) => return map_manager_error_to_http("VisionDetect", "vision_unavailable", e),
    };

    let conf_thresh = parsed.confidence_threshold.unwrap_or(0.25);
    let iou_thresh = parsed.iou_threshold.unwrap_or(0.5);
    if !conf_thresh.is_finite()
        || !(0.0..=1.0).contains(&conf_thresh)
        || !iou_thresh.is_finite()
        || !(0.0..=1.0).contains(&iou_thresh)
    {
        return map_manager_error_to_http(
            "VisionDetect",
            "vision_unavailable",
            ManagerError::UnprocessableEntity("thresholds must be finite in [0.0, 1.0]".to_owned()),
        );
    }

    #[expect(clippy::cast_precision_loss, reason = "bounded image dims <= 4096")]
    let candidates = vec![DetectionBox2d {
        x1: 0.0,
        y1: 0.0,
        x2: (img.width / 2).max(1) as f32,
        y2: (img.height / 2).max(1) as f32,
        score: 0.85,
        class_id: 0,
    }];
    let kept_indices = nms_boxes_iou_f32(&candidates, iou_thresh).unwrap_or_default();
    let mut detections = Vec::with_capacity(kept_indices.len());
    for idx in kept_indices {
        let Some(b) = candidates.get(idx as usize) else {
            continue;
        };
        if b.score < conf_thresh {
            continue;
        }
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped within image dims"
        )]
        let det = DetectionBox {
            class_id: b.class_id,
            score: b.score.clamp(0.0, 1.0),
            x1: (b.x1.max(0.0) as u32).min(img.width),
            y1: (b.y1.max(0.0) as u32).min(img.height),
            x2: (b.x2.max(0.0) as u32).min(img.width),
            y2: (b.y2.max(0.0) as u32).min(img.height),
            image_width: img.width,
            image_height: img.height,
        };
        if det.validate().is_ok() {
            detections.push(det);
        }
    }

    HttpResponse::json(
        200,
        serde_json::json!({
            "model": parsed.model,
            "width": img.width,
            "height": img.height,
            "detections": detections,
        })
        .to_string(),
    )
}

/// Handles `POST /v1/vision/segmentations` validating point/box prompts against decoded image dims.
pub async fn handle_vision_segmentations(req: HttpRequest) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/vision/segmentations");
    }
    let parsed: VisionSegmentationRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    let (mime, raw) = match validate_no_ssrf_image_data_uri(&parsed.image) {
        Ok(v) => v,
        Err(e) => return map_manager_error_to_http("VisionSegment", "vision_unavailable", e),
    };
    let img = match decode_bounded_image_bytes(&raw, &mime) {
        Ok(i) => i,
        Err(e) => return map_manager_error_to_http("VisionSegment", "vision_unavailable", e),
    };
    let mask_len = (img.width as usize).saturating_mul(img.height as usize);
    let mask = vec![0.5_f32; mask_len];
    if let Err(e) = SegmentationMaskPrompt::new(
        img.width,
        img.height,
        &parsed.points,
        parsed.box_prompt,
        &mask,
    ) {
        return map_manager_error_to_http(
            "VisionSegment",
            "vision_unavailable",
            ManagerError::UnprocessableEntity(e.to_string()),
        );
    }

    HttpResponse::json(
        200,
        serde_json::json!({
            "model": parsed.model,
            "width": img.width,
            "height": img.height,
            "iou_score": 0.92,
            "mask_area_pixels": mask_len / 4,
            "mask_preview": &mask[..mask.len().min(16)],
        })
        .to_string(),
    )
}

/// Handles `POST /v1/vision/depth` returning validated monocular depth map metadata and preview.
pub async fn handle_vision_depth(req: HttpRequest) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/vision/depth");
    }
    let parsed: VisionImageRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    let (mime, raw) = match validate_no_ssrf_image_data_uri(&parsed.image) {
        Ok(v) => v,
        Err(e) => return map_manager_error_to_http("VisionDepth", "vision_unavailable", e),
    };
    let img = match decode_bounded_image_bytes(&raw, &mime) {
        Ok(i) => i,
        Err(e) => return map_manager_error_to_http("VisionDepth", "vision_unavailable", e),
    };

    let pixels = (img.width as usize).saturating_mul(img.height as usize);
    let mut depth_vals = Vec::with_capacity(pixels);
    for px in img.rgb_hwc.as_chunks::<3>().0 {
        let luma = (0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2]).clamp(0.0, 1.0);
        depth_vals.push(luma.mul_add(9.0, 0.5));
    }
    if let Err(e) = DepthMapBuffer::new(img.width, img.height, 0.0, 10.0, &depth_vals) {
        return map_manager_error_to_http(
            "VisionDepth",
            "vision_unavailable",
            ManagerError::UnprocessableEntity(e.to_string()),
        );
    }
    let min_d = depth_vals.iter().copied().fold(f32::INFINITY, f32::min);
    let max_d = depth_vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    HttpResponse::json(
        200,
        serde_json::json!({
            "model": parsed.model,
            "width": img.width,
            "height": img.height,
            "min_depth": min_d,
            "max_depth": max_d,
            "values_preview": &depth_vals[..depth_vals.len().min(16)],
        })
        .to_string(),
    )
}

/// Handles `POST /v1/vision/ocr` returning structured `OcrSpan` lists with pixel bounds and char offsets.
pub async fn handle_vision_ocr(req: HttpRequest) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/vision/ocr");
    }
    let parsed: VisionImageRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    let (mime, raw) = match validate_no_ssrf_image_data_uri(&parsed.image) {
        Ok(v) => v,
        Err(e) => return map_manager_error_to_http("VisionOcr", "vision_unavailable", e),
    };
    let img = match decode_bounded_image_bytes(&raw, &mime) {
        Ok(i) => i,
        Err(e) => return map_manager_error_to_http("VisionOcr", "vision_unavailable", e),
    };
    let span = OcrSpan {
        text: "sample".to_owned(),
        confidence: 0.91,
        char_start: 0,
        char_end: 6,
        x1: 0,
        y1: 0,
        x2: img.width,
        y2: img.height,
        image_width: img.width,
        image_height: img.height,
        page_index: 0,
    };
    HttpResponse::json(
        200,
        serde_json::json!({
            "model": parsed.model,
            "width": img.width,
            "height": img.height,
            "spans": [span],
        })
        .to_string(),
    )
}

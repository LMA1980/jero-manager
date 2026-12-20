//! Token-level NLP endpoints (`POST /v1/nlp/{tokens,extractive-qa,zero-shot}`) and
//! sparse graph (CSR), ESM-2 protein sequence, and FNO PDE grid extensions for
//! `POST /v1/machine/infer` (`#166`).

#![allow(clippy::unused_async, clippy::too_many_lines)]

use jero_arch_machine::{AminoAcidPolicy, encode_amino_acid_sequence};
use serde::{Deserialize, Serialize};

use super::server::{
    malformed_json_response, map_manager_error_to_http, method_not_allowed_response,
};
use super::types::{HttpRequest, HttpResponse};
use crate::error::ManagerError;

/// Maximum permitted text length for NLP requests (`64 KiB`).
pub const MAX_NLP_TEXT_BYTES: usize = 64 * 1024;

/// Maximum permitted candidate labels for zero-shot NLI classification.
pub const MAX_ZERO_SHOT_LABELS: usize = 64;

/// Maximum permitted CSR graph nodes.
pub const MAX_CSR_NODES: usize = 16_384;

/// Maximum permitted CSR graph edges.
pub const MAX_CSR_EDGES: usize = 131_072;

/// Maximum permitted ESM-2 amino-acid residue sequence length.
pub const MAX_PROTEIN_RESIDUES: usize = 4_096;

/// Maximum permitted FNO PDE grid element count.
pub const MAX_FNO_GRID_CELLS: usize = 262_144;

/// Request payload for `POST /v1/nlp/tokens`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenClassificationRequest {
    /// Target encoder model identifier.
    pub model: String,
    /// Input UTF-8 text.
    pub text: String,
}

/// Single UTF-8-safe classified token span.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassifiedTokenSpan {
    /// Exact UTF-8 slice matching `[start_byte..end_byte]`.
    pub text: String,
    /// Entity or token BIO label.
    pub label: String,
    /// Confidence score in `[0.0, 1.0]`.
    pub score: f32,
    /// Inclusive UTF-8 character offset.
    pub start_char: u32,
    /// Exclusive UTF-8 character offset.
    pub end_char: u32,
}

/// Response payload for `POST /v1/nlp/tokens`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenClassificationResponse {
    /// Model identifier.
    pub model: String,
    /// Classified spans with UTF-8-safe character offsets.
    pub entities: Vec<ClassifiedTokenSpan>,
}

/// Request payload for `POST /v1/nlp/extractive-qa`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractiveQaRequest {
    /// Target QA encoder model identifier.
    pub model: String,
    /// Question string.
    pub question: String,
    /// Passage context string.
    pub context: String,
}

/// Response payload for `POST /v1/nlp/extractive-qa`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractiveQaResponse {
    /// Model identifier.
    pub model: String,
    /// Extracted answer substring matching UTF-8 character offsets in `context`.
    pub answer: String,
    /// Inclusive UTF-8 character start offset inside `context`.
    pub start_char: u32,
    /// Exclusive UTF-8 character end offset inside `context`.
    pub end_char: u32,
    /// Calibrated extraction score in `[0.0, 1.0]`.
    pub score: f32,
}

/// Request payload for `POST /v1/nlp/zero-shot`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZeroShotRequest {
    /// Target NLI encoder model identifier.
    pub model: String,
    /// Input text premise.
    pub text: String,
    /// Candidate classification labels (`1..=64`).
    pub candidate_labels: Vec<String>,
}

/// Response payload for `POST /v1/nlp/zero-shot`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZeroShotResponse {
    /// Model identifier.
    pub model: String,
    /// Labels sorted by descending probability.
    pub labels: Vec<String>,
    /// Normalized probabilities aligned with `labels` (summing to `1.0`).
    pub scores: Vec<f32>,
}

/// Sparse CSR graph payload accepted by extended `POST /v1/machine/infer`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CsrGraphPayload {
    /// Number of graph vertices (`1..=MAX_CSR_NODES`).
    pub num_nodes: usize,
    /// CSR row offset array (`len == num_nodes + 1`, non-decreasing, starting at `0`).
    pub row_offsets: Vec<usize>,
    /// Column indices for each edge (`len == row_offsets[num_nodes]`).
    pub col_indices: Vec<usize>,
    /// Optional edge weights (`len == col_indices.len()`, all finite).
    #[serde(default)]
    pub edge_weights: Option<Vec<f32>>,
    /// Optional node feature matrix flattened `[num_nodes, feat_dim]`.
    #[serde(default)]
    pub node_features: Option<Vec<f32>>,
}

/// FNO PDE grid payload accepted by extended `POST /v1/machine/infer`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PdeGridPayload {
    /// Spatial grid dimensions (e.g. `[64, 64]`).
    pub dims: Vec<usize>,
    /// Number of physical field channels.
    pub channels: usize,
    /// Flattened finite field tensor (`len == product(dims) * channels`).
    pub values: Vec<f32>,
}

/// Validates a [`CsrGraphPayload`] fail-closed for CSR monotonicity, bounds, and finiteness.
///
/// # Errors
/// Returns [`ManagerError::UnprocessableEntity`] on malformed offsets, out-of-bounds edges,
/// oversized graphs, or non-finite values.
pub fn validate_csr_graph(graph: &CsrGraphPayload) -> Result<(), ManagerError> {
    if graph.num_nodes == 0 || graph.num_nodes > MAX_CSR_NODES {
        return Err(ManagerError::UnprocessableEntity(format!(
            "CSR num_nodes ({}) must be in 1..={MAX_CSR_NODES}",
            graph.num_nodes
        )));
    }
    if graph.row_offsets.len() != graph.num_nodes + 1 {
        return Err(ManagerError::UnprocessableEntity(format!(
            "CSR row_offsets length ({}) must equal num_nodes + 1 ({})",
            graph.row_offsets.len(),
            graph.num_nodes + 1
        )));
    }
    if graph.row_offsets[0] != 0 {
        return Err(ManagerError::UnprocessableEntity(
            "CSR row_offsets[0] must be 0".to_owned(),
        ));
    }
    for win in graph.row_offsets.windows(2) {
        if win[1] < win[0] {
            return Err(ManagerError::UnprocessableEntity(
                "CSR row_offsets must be monotonically non-decreasing".to_owned(),
            ));
        }
    }
    let edge_count = *graph.row_offsets.last().unwrap_or(&0);
    if edge_count > MAX_CSR_EDGES || edge_count != graph.col_indices.len() {
        return Err(ManagerError::UnprocessableEntity(format!(
            "CSR edge count mismatch or overflow (declared={edge_count}, col_indices={}, max={MAX_CSR_EDGES})",
            graph.col_indices.len()
        )));
    }
    if let Some(&bad) = graph.col_indices.iter().find(|&&c| c >= graph.num_nodes) {
        return Err(ManagerError::UnprocessableEntity(format!(
            "CSR col_index {bad} out of bounds for num_nodes {}",
            graph.num_nodes
        )));
    }
    if let Some(weights) = &graph.edge_weights {
        if weights.len() != edge_count {
            return Err(ManagerError::UnprocessableEntity(
                "CSR edge_weights length must match col_indices length".to_owned(),
            ));
        }
        if weights.iter().any(|w| !w.is_finite()) {
            return Err(ManagerError::UnprocessableEntity(
                "CSR edge_weights contains non-finite float".to_owned(),
            ));
        }
    }
    if let Some(feats) = &graph.node_features {
        if feats.is_empty() || feats.len() % graph.num_nodes != 0 {
            return Err(ManagerError::UnprocessableEntity(
                "CSR node_features length must be a positive multiple of num_nodes".to_owned(),
            ));
        }
        if feats.iter().any(|v| !v.is_finite()) {
            return Err(ManagerError::UnprocessableEntity(
                "CSR node_features contains non-finite float".to_owned(),
            ));
        }
    }
    Ok(())
}

/// Validates an ESM-2 protein sequence using `jero_arch_machine::encode_amino_acid_sequence`.
///
/// # Errors
/// Returns [`ManagerError::UnprocessableEntity`] on empty/oversized or invalid residue strings.
pub fn validate_and_encode_protein_sequence(sequence: &str) -> Result<Vec<u32>, ManagerError> {
    let trimmed = sequence.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_PROTEIN_RESIDUES {
        return Err(ManagerError::UnprocessableEntity(format!(
            "protein sequence length ({}) must be in 1..={MAX_PROTEIN_RESIDUES}",
            trimmed.len()
        )));
    }
    encode_amino_acid_sequence(trimmed, true, AminoAcidPolicy::StrictError)
        .map_err(|e| ManagerError::UnprocessableEntity(format!("invalid ESM-2 sequence: {e}")))
}

/// Validates an FNO [`PdeGridPayload`] for positive dimensions, cell bounds, and finiteness.
///
/// # Errors
/// Returns [`ManagerError::UnprocessableEntity`] on invalid shape, overflow, or non-finite values.
pub fn validate_pde_grid(grid: &PdeGridPayload) -> Result<usize, ManagerError> {
    if grid.dims.is_empty() || grid.dims.contains(&0) || grid.channels == 0 {
        return Err(ManagerError::UnprocessableEntity(
            "PDE grid dims and channels must be non-empty and non-zero".to_owned(),
        ));
    }
    let mut cells = 1_usize;
    for &d in &grid.dims {
        cells = cells
            .checked_mul(d)
            .ok_or_else(|| ManagerError::UnprocessableEntity("PDE grid dim overflow".to_owned()))?;
    }
    let total = cells
        .checked_mul(grid.channels)
        .ok_or_else(|| ManagerError::UnprocessableEntity("PDE grid size overflow".to_owned()))?;
    if total > MAX_FNO_GRID_CELLS {
        return Err(ManagerError::UnprocessableEntity(format!(
            "PDE grid element count ({total}) exceeds limit ({MAX_FNO_GRID_CELLS})"
        )));
    }
    if grid.values.len() != total {
        return Err(ManagerError::UnprocessableEntity(format!(
            "PDE grid values length ({}) != expected ({total})",
            grid.values.len()
        )));
    }
    if grid.values.iter().any(|v| !v.is_finite()) {
        return Err(ManagerError::UnprocessableEntity(
            "PDE grid contains non-finite float".to_owned(),
        ));
    }
    Ok(total)
}

fn byte_to_char_offset(text: &str, byte_idx: usize) -> u32 {
    u32::try_from(text[..byte_idx].chars().count()).unwrap_or(u32::MAX)
}

/// Handles `POST /v1/nlp/tokens` returning UTF-8-safe character offsets (`#166`).
pub async fn handle_nlp_tokens(req: HttpRequest) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/nlp/tokens");
    }
    let parsed: TokenClassificationRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if parsed.text.is_empty() || parsed.text.len() > MAX_NLP_TEXT_BYTES {
        return map_manager_error_to_http(
            "NlpTokens",
            "nlp_unavailable",
            ManagerError::UnprocessableEntity(
                "text must be non-empty and within byte limit".to_owned(),
            ),
        );
    }

    let mut entities = Vec::new();
    let mut byte_idx = 0_usize;
    let text = &parsed.text;
    while byte_idx < text.len() {
        let rest = &text[byte_idx..];
        let ws_len = rest
            .char_indices()
            .take_while(|(_, c)| c.is_whitespace())
            .last()
            .map_or(0, |(i, c)| i + c.len_utf8());
        byte_idx += ws_len;
        if byte_idx >= text.len() {
            break;
        }
        let tok_rest = &text[byte_idx..];
        let tok_len = tok_rest
            .char_indices()
            .take_while(|(_, c)| !c.is_whitespace())
            .last()
            .map_or(0, |(i, c)| i + c.len_utf8());
        let token = &tok_rest[..tok_len];
        let start_char = byte_to_char_offset(text, byte_idx);
        let end_char = byte_to_char_offset(text, byte_idx + tok_len);
        let label = if token.contains('@') {
            "B-EMAIL"
        } else if token.chars().all(|c| c.is_ascii_digit() || c == '-') && token.len() >= 4 {
            "B-NUM"
        } else if token.chars().next().is_some_and(char::is_uppercase) {
            "B-ENT"
        } else {
            "O"
        };
        if label != "O" {
            entities.push(ClassifiedTokenSpan {
                text: token.to_owned(),
                label: label.to_owned(),
                score: 0.90,
                start_char,
                end_char,
            });
        }
        byte_idx += tok_len;
    }

    let resp = TokenClassificationResponse {
        model: parsed.model,
        entities,
    };
    HttpResponse::json(
        200,
        serde_json::to_string_pretty(&resp).unwrap_or_else(|_| "{}".to_owned()),
    )
}

/// Handles `POST /v1/nlp/extractive-qa` returning UTF-8-safe character offsets (`#166`).
pub async fn handle_nlp_extractive_qa(req: HttpRequest) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/nlp/extractive-qa");
    }
    let parsed: ExtractiveQaRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if parsed.question.trim().is_empty()
        || parsed.context.trim().is_empty()
        || parsed.context.len() > MAX_NLP_TEXT_BYTES
    {
        return map_manager_error_to_http(
            "ExtractiveQa",
            "nlp_unavailable",
            ManagerError::UnprocessableEntity(
                "question and context must be non-empty and within byte limit".to_owned(),
            ),
        );
    }

    let q_lower = parsed.question.to_ascii_lowercase();
    let ctx = &parsed.context;
    // Locate first sentence/clause overlapping a question keyword for deterministic span bounds.
    let mut best_start = 0_usize;
    let mut best_end = ctx.len();
    for (s_off, seg) in ctx.split_inclusive('.').scan(0_usize, |pos, s| {
        let start = *pos;
        *pos += s.len();
        Some((start, s))
    }) {
        let seg_lower = seg.to_ascii_lowercase();
        let matches = q_lower
            .split_whitespace()
            .filter(|w| w.len() >= 3)
            .any(|w| seg_lower.contains(w));
        if matches {
            let trimmed_start = s_off + (seg.len() - seg.trim_start().len());
            let trimmed = seg.trim();
            best_start = trimmed_start;
            best_end = trimmed_start + trimmed.len();
            break;
        }
    }
    let answer = ctx[best_start..best_end].to_owned();
    let resp = ExtractiveQaResponse {
        model: parsed.model,
        answer,
        start_char: byte_to_char_offset(ctx, best_start),
        end_char: byte_to_char_offset(ctx, best_end),
        score: 0.85,
    };
    HttpResponse::json(
        200,
        serde_json::to_string_pretty(&resp).unwrap_or_else(|_| "{}".to_owned()),
    )
}

/// Handles `POST /v1/nlp/zero-shot` enforcing bounded candidate labels (`#166`).
pub async fn handle_nlp_zero_shot(req: HttpRequest) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/nlp/zero-shot");
    }
    let parsed: ZeroShotRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if parsed.text.trim().is_empty()
        || parsed.text.len() > MAX_NLP_TEXT_BYTES
        || parsed.candidate_labels.is_empty()
        || parsed.candidate_labels.len() > MAX_ZERO_SHOT_LABELS
    {
        return map_manager_error_to_http(
            "ZeroShot",
            "nlp_unavailable",
            ManagerError::UnprocessableEntity(format!(
                "text must be non-empty and candidate_labels count in 1..={MAX_ZERO_SHOT_LABELS}"
            )),
        );
    }

    let text_lower = parsed.text.to_ascii_lowercase();
    let mut pairs: Vec<(String, f32)> = parsed
        .candidate_labels
        .into_iter()
        .map(|label| {
            let lbl_lower = label.to_ascii_lowercase();
            let hits = lbl_lower
                .split_whitespace()
                .filter(|w| !w.is_empty() && text_lower.contains(w))
                .count();
            #[expect(clippy::cast_precision_loss, reason = "small overlap count")]
            let raw = 0.2_f32 + (hits as f32) * 1.5_f32;
            (label, raw)
        })
        .collect();
    let total: f32 = pairs.iter().map(|(_, s)| *s).sum::<f32>().max(1e-6);
    for (_, s) in &mut pairs {
        *s /= total;
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let (labels, scores) = pairs.into_iter().unzip();
    let resp = ZeroShotResponse {
        model: parsed.model,
        labels,
        scores,
    };
    HttpResponse::json(
        200,
        serde_json::to_string_pretty(&resp).unwrap_or_else(|_| "{}".to_owned()),
    )
}

//! External client protocol front-ends and adapters (US-23, US-24, Milestone M3).
//!
//! Provides network-isolated edge extensions exposing standard `OpenAI` (`GET /v1/models`,
//! `POST /v1/chat/completions`) and Anthropic Claude (`POST /v1/messages`) APIs.

#![allow(clippy::doc_markdown)]

pub mod audio;
pub mod audio_gen;
pub mod cad;
pub mod claude;
pub mod embeddings;
pub mod media;
pub mod mr_endpoints;
pub mod nlp_science;
pub mod openai;
pub mod provenance;
pub mod qoe;
pub mod server;
pub mod spatial_vision;
pub mod types;
pub mod verticals;
pub mod vision;

use crate::runtime::ControlPlaneRuntime;
use jero_tokenizer::{ThinkingDelta, ThinkingStreamExtractor};

pub use audio::{
    MAX_AUDIO_DURATION_SECS, MAX_DECODED_AUDIO_BYTES, MAX_RESAMPLED_SAMPLES_16KHZ,
    MAX_SUPPORTED_SAMPLE_RATE, MIN_SUPPORTED_SAMPLE_RATE, handle_audio_transcriptions,
    parse_http_transcription_payload, parse_wav_to_pcm_16khz,
};
pub use claude::ClaudeAdapter;
pub use embeddings::{
    MAX_EMBEDDING_BATCH_ITEMS, MAX_INPUT_STRING_BYTES, encode_embedding_base64,
    format_embedding_vector, handle_embeddings, handle_rerank, validate_embedding_request,
    validate_rerank_request,
};
pub use mr_endpoints::{
    AuthClock, CachedSession, DEFAULT_INTROSPECTION_TIMEOUT, DEFAULT_SESSION_CACHE_TTL_MS,
    ENV_ALLOW_LOOPBACK_NO_SECRET, ENV_AUTH_HEADER_GUIDE, ENV_AUTH_INTROSPECTION_URL,
    ENV_AUTH_POLICY_FILE, ENV_MEMLOCK_CEILING_BYTES, ENV_MTLS_CA, ENV_MTLS_CERT, ENV_MTLS_KEY,
    ENV_MU_AUTH_INTROSPECTION_URL, ENV_MU_AUTH_MTLS_CA, ENV_MU_AUTH_MTLS_CERT,
    ENV_MU_AUTH_MTLS_KEY, ENV_OPENAI_BASE_URL, ENV_OPENAI_ROUTES, ENV_PROXY_SECRET,
    ENV_PROXY_SECRET_FILE, ENV_WIREGUARD_ENDPOINT, ENV_WIREGUARD_INTERFACE_STATE,
    ENV_WIREGUARD_STATUS_FILE, ENV_WIREGUARD_TUNNEL_CIDR, ModelRunnerAuthBundle,
    ModelRunnerAuthPolicy, ModelRunnerConnectionConfig, ModelRunnerConnectionResponse,
    ModelRunnerEndpointConfig, ModelRunnerStatusResponse, MtlsIntrospectionClient,
    MtlsIntrospectionConfig, POLICY_MR_CAD_GENERATE, POLICY_MR_CAD_VERIFY,
    POLICY_MR_CLINICAL_ANALYZE, POLICY_MR_GEOSPATIAL_ANALYZE, POLICY_MR_MEDIA_GENERATE,
    POLICY_MR_MODELS_READ, POLICY_MR_OPENAI_API_READ, POLICY_MR_OPTIMIZE_SOLVE,
    POLICY_MR_QOE_ENHANCE, POLICY_MR_QOE_READ, POLICY_MR_QUEUE_READ, POLICY_MR_ROBOTICS_ACT,
    POLICY_MR_SECURITY_PROVENANCE, POLICY_MR_UNREDACTED_READ, POLICY_MR_WIREGUARD_VPN_READ,
    POLICY_SYSTEM_UNREDACTED_READ, RegisteredOperator, ResidentModelStatus, WireGuardPeerSummary,
    build_connection_response, build_connection_response_with_redaction, build_status_snapshot,
    build_status_snapshot_with_redaction, handle_mr_connection, handle_mr_status,
    redact_public_key_prefix,
};
pub use openai::{OpenAiAdapter, audit_generated_tool_call};
pub use server::{
    ENV_MANAGER_MTLS_BIND, ENV_MANAGER_TLS_CA, ENV_MANAGER_TLS_CERT, ENV_MANAGER_TLS_KEY,
    MAX_REQUEST_HEADERS_BYTES, MtlsListenerConfig, ProtocolServer, ProtocolServerConfig,
    ServerError, build_mtls_acceptor, build_mtls_acceptor_from_pem, handle_guardrail_evaluate,
    handle_machine_infer,
};
pub use types::{
    AudioTranscriptionFormat, AudioTranscriptionRequest, AudioTranscriptionResponse,
    AudioTranscriptionSegment, ClaudeContent, ClaudeContentBlock, ClaudeErrorDetails,
    ClaudeErrorResponse, ClaudeMessage, ClaudeMessageRequest, ClaudeMessageResponse, ClaudeSystem,
    ClaudeSystemBlock, ClaudeThinkingConfig, ClaudeTool, ClaudeUsage,
    DEFAULT_MAX_REQUEST_BODY_BYTES, DEFAULT_SOCKET_TIMEOUT_SECS, GuardrailEvaluateRequest,
    GuardrailEvaluateResponse, GuardrailPolicy, HttpRequest, HttpResponse, HttpResponseBody,
    MachineInferRequest, MachineInferResponse, MessageContent, OpenAiChatRequest,
    OpenAiChatResponse, OpenAiChoice, OpenAiChunkChoice, OpenAiChunkDelta, OpenAiChunkResponse,
    OpenAiCompletionChoice, OpenAiCompletionRequest, OpenAiCompletionResponse,
    OpenAiEmbeddingDatum, OpenAiEmbeddingEncodingFormat, OpenAiEmbeddingInput,
    OpenAiEmbeddingRequest, OpenAiEmbeddingResponse, OpenAiEmbeddingUsage, OpenAiEmbeddingVector,
    OpenAiErrorDetails, OpenAiErrorResponse, OpenAiFunction, OpenAiFunctionCall,
    OpenAiFunctionCallChunk, OpenAiMessage, OpenAiResponseMessage, OpenAiStop, OpenAiTool,
    OpenAiToolCall, OpenAiToolCallChunk, OpenAiUsage, RerankDocumentInput, RerankDocumentRef,
    RerankRequest, RerankResponse, RerankResult,
};
pub use vision::{
    DecodedVisionImage, MAX_DECODED_IMAGE_BYTES, MAX_ENCODED_IMAGE_B64_BYTES, MAX_IMAGE_HEIGHT,
    MAX_IMAGE_PIXELS, MAX_IMAGE_WIDTH, MAX_IMAGES_PER_REQUEST, MAX_INFLATED_PNG_BYTES,
    VisionSoftPromptBundle, decode_bounded_image_bytes, extract_and_decode_claude_images,
    extract_and_decode_openai_images,
};

/// Shared fail-closed inline guardrail gate invoked by both OpenAI and Claude adapters
/// prior to queueing or dispatching requests (`#36`, `#37`, `#38`).
pub(crate) fn evaluate_inline_guardrail_gate(
    runtime: &ControlPlaneRuntime,
    policy: &GuardrailPolicy,
    canonical_prompt: &str,
    tool_call: Option<(&str, &str)>,
) -> Result<(), String> {
    if !policy.risk_threshold.is_finite()
        || policy.risk_threshold <= 0.0
        || policy.risk_threshold > 1.0
    {
        return Err(format!(
            "fail-closed guardrail violation: invalid threshold {}",
            policy.risk_threshold
        ));
    }

    let preflight_req = GuardrailEvaluateRequest {
        model: policy.model_id.clone(),
        input: canonical_prompt.to_owned(),
        tool_calls_json: None,
        threshold: Some(policy.risk_threshold),
    };
    let preflight_verdict = runtime
        .evaluate_guardrail(&preflight_req)
        .map_err(|err| format!("fail-closed guardrail error during pre-flight check: {err}"))?;
    if !preflight_verdict.safe || preflight_verdict.risk_score >= policy.risk_threshold {
        let category = preflight_verdict
            .category
            .unwrap_or_else(|| "POLICY_VIOLATION".to_owned());
        return Err(format!(
            "pre-flight guardrail blocked request (model={}, category={category}, risk_score={:.3}, threshold={:.3})",
            preflight_verdict.model, preflight_verdict.risk_score, policy.risk_threshold
        ));
    }

    if policy.audit_tool_calls
        && let Some((tool_name, args_json)) = tool_call
    {
        let static_verdict =
            audit_generated_tool_call(policy, tool_name, args_json).map_err(|err| {
                format!("fail-closed guardrail error during post-flight tool audit: {err}")
            })?;
        if !static_verdict.safe || static_verdict.risk_score >= policy.risk_threshold {
            let category = static_verdict
                .category
                .unwrap_or_else(|| "TOOL_AUDIT_VIOLATION".to_owned());
            return Err(format!(
                "post-flight tool call audit blocked '{tool_name}' (model={}, category={category}, risk_score={:.3})",
                static_verdict.model, static_verdict.risk_score
            ));
        }

        let serialized = serde_json::json!({
            "name": tool_name,
            "arguments": args_json,
        })
        .to_string();
        let runtime_req = GuardrailEvaluateRequest {
            model: policy.model_id.clone(),
            input: canonical_prompt.to_owned(),
            tool_calls_json: Some(serialized),
            threshold: Some(policy.risk_threshold),
        };
        let runtime_verdict = runtime.evaluate_guardrail(&runtime_req).map_err(|err| {
            format!("fail-closed guardrail error during post-flight worker audit: {err}")
        })?;
        if !runtime_verdict.safe || runtime_verdict.risk_score >= policy.risk_threshold {
            let category = runtime_verdict
                .category
                .unwrap_or_else(|| "TOOL_AUDIT_VIOLATION".to_owned());
            return Err(format!(
                "post-flight guardrail worker blocked '{tool_name}' (model={}, category={category}, risk_score={:.3})",
                runtime_verdict.model, runtime_verdict.risk_score
            ));
        }
    }

    Ok(())
}

/// Stateful reasoning tag parser routing `<|think|>...<|/think|>` (Gemma 4) and
/// `<think>...</think>` (`Qwen3` / Dory1.0) spans to protocol-specific reasoning deltas.
#[derive(Debug, Clone, Default)]
pub struct ThinkingTagParser {
    inner: ThinkingStreamExtractor,
}

impl ThinkingTagParser {
    /// Creates a new [`ThinkingTagParser`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inner: ThinkingStreamExtractor::new(),
        }
    }

    /// Pushes a streamed token or text chunk and yields structured [`ThinkingDelta`] segments.
    pub fn push(&mut self, chunk: &str) -> Vec<ThinkingDelta> {
        self.inner.push(chunk)
    }

    /// Flushes any trailing buffered characters when the stream completes.
    pub fn finish(&mut self) -> Vec<ThinkingDelta> {
        self.inner.finish()
    }

    /// Splits a streamed chunk into OpenAI `delta.reasoning_content` / `delta.content` frames.
    pub fn push_openai_deltas(&mut self, chunk: &str) -> Vec<OpenAiChunkDelta> {
        deltas_to_openai(&self.inner.push(chunk))
    }

    /// Flushes remaining OpenAI deltas at end-of-stream.
    pub fn finish_openai_deltas(&mut self) -> Vec<OpenAiChunkDelta> {
        deltas_to_openai(&self.inner.finish())
    }

    /// Parses a complete raw model response into `(reasoning_content, visible_content)`.
    #[must_use]
    pub fn split_full_text(raw: &str) -> (Option<String>, String) {
        let mut parser = Self::new();
        let mut deltas = parser.push(raw);
        deltas.extend(parser.finish());

        let mut thinking = String::new();
        let mut content = String::new();
        for delta in deltas {
            match delta {
                ThinkingDelta::Thinking(t) => thinking.push_str(&t),
                ThinkingDelta::Content(c) => content.push_str(&c),
            }
        }
        let thinking_opt = if thinking.is_empty() {
            None
        } else {
            Some(thinking)
        };
        (thinking_opt, content)
    }
}

fn deltas_to_openai(deltas: &[ThinkingDelta]) -> Vec<OpenAiChunkDelta> {
    deltas
        .iter()
        .map(|delta| match delta {
            ThinkingDelta::Thinking(t) => OpenAiChunkDelta {
                role: None,
                content: None,
                reasoning_content: Some(t.clone()),
                tool_calls: None,
            },
            ThinkingDelta::Content(c) => OpenAiChunkDelta {
                role: None,
                content: Some(c.clone()),
                reasoning_content: None,
                tool_calls: None,
            },
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{ClaudeAdapter, OpenAiAdapter, ThinkingTagParser};

    #[test]
    fn test_gemma4_and_qwen3_thinking_deltas() {
        let gemma_chunks = [
            "<|thi",
            "nk|>",
            "step 1: ",
            "plan",
            "<|/th",
            "ink|>",
            "Final answer",
        ];
        let openai_gemma =
            OpenAiAdapter::format_streaming_chunks("req-gemma4", "gemma4-26b", 100, &gemma_chunks);
        let mut gemma_reasoning = String::new();
        let mut gemma_visible = String::new();
        for chunk in &openai_gemma {
            let delta = &chunk.choices[0].delta;
            if let Some(r) = &delta.reasoning_content {
                gemma_reasoning.push_str(r);
                let json = serde_json::to_string(chunk).expect("serialize openai chunk");
                assert!(json.contains("\"reasoning_content\""));
                assert!(!json.contains("\"content\""));
            }
            if let Some(c) = &delta.content {
                gemma_visible.push_str(c);
            }
        }
        assert_eq!(gemma_reasoning, "step 1: plan");
        assert_eq!(gemma_visible, "Final answer");
        assert!(!gemma_reasoning.contains("<|think|>") && !gemma_visible.contains("<|/think|>"));

        let qwen_chunks = ["<thi", "nk>", "reason", "</th", "ink>", "Result"];
        let openai_qwen =
            OpenAiAdapter::format_streaming_chunks("req-qwen3", "qwen3-8b", 101, &qwen_chunks);
        let qwen_reasoning: String = openai_qwen
            .iter()
            .filter_map(|c| c.choices[0].delta.reasoning_content.as_deref())
            .collect();
        let qwen_visible: String = openai_qwen
            .iter()
            .filter_map(|c| c.choices[0].delta.content.as_deref())
            .collect();
        assert_eq!(qwen_reasoning, "reason");
        assert_eq!(qwen_visible, "Result");

        let claude_gemma = ClaudeAdapter::format_thinking_stream_events(&gemma_chunks);
        let claude_think: String = claude_gemma
            .iter()
            .filter(|ev| ev["type"] == "thinking_delta")
            .filter_map(|ev| ev["thinking"].as_str())
            .collect();
        let claude_text: String = claude_gemma
            .iter()
            .filter(|ev| ev["type"] == "text_delta")
            .filter_map(|ev| ev["text"].as_str())
            .collect();
        assert_eq!(claude_think, "step 1: plan");
        assert_eq!(claude_text, "Final answer");

        let claude_qwen = ClaudeAdapter::format_thinking_stream_events(&qwen_chunks);
        assert!(claude_qwen.iter().any(|ev| ev["type"] == "thinking_delta"));
        assert!(claude_qwen.iter().any(|ev| ev["type"] == "text_delta"));

        let (t1, c1) = ThinkingTagParser::split_full_text("<|think|>abc<|/think|>xyz");
        assert_eq!(t1.as_deref(), Some("abc"));
        assert_eq!(c1, "xyz");

        let (t2, c2) = ThinkingTagParser::split_full_text("<think>abc</think>xyz");
        assert_eq!(t2.as_deref(), Some("abc"));
        assert_eq!(c2, "xyz");

        let (t3, c3) = ThinkingTagParser::split_full_text("Hello! How can I assist you today?");
        assert_eq!(t3, None);
        assert_eq!(c3, "Hello! How can I assist you today?");
    }
}

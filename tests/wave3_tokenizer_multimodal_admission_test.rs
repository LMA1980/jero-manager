//! Wave 3 Integration & Contract Tests (`jero-manager`):
//! - `jero_tokenizer::{ChatTemplate, ChatTemplateKind, ChatTemplateOptions, HfTokenizer, GgufTokenizer}`
//!   across `Granite`, `Phi4`, `Qwen3` thinking toggle, `Gemma` 2/3/4, `Llama3`, `Mistral`,
//!   `DeepSeekR1`, `BitNet`, and `Dory` with single-BOS deduplication (`encode_formatted`).
//! - `POST /v1/completions` (raw prompt completion, SSE & JSON, context bounds, guardrails).
//! - `POST /v1/chat/completions` (`Qwen3` `enable_thinking`, `Dory` `reasoning_effort`, multi-turn).
//! - SafeTensors sibling `tokenizer.json` (`HfTokenizer`) auto-loading for `/v1/embeddings`,
//!   `/v1/rerank` (`encode_pair_ids` / `token_type_ids`), and `/v1/audio/transcriptions`
//!   (`WhisperRecipe::default_sot_prompt` + `HfTokenizer`).
//! - Checkpoint admission (`CapabilityFilter`) for `granite`, `granite3`, `granitehybrid`, `lfm2`,
//!   `mamba`, `rwkv7`, `dory`, `bitnet` (`I2_S` / `TQ2_0`), `phi4`, `encoder`, `vision`, `whisper`,
//!   and `machine`.

#![allow(
    clippy::pedantic,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::similar_names
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use jero_arch_whisper::{
    WHISPER_EN_TOKEN, WHISPER_NO_TIMESTAMPS_TOKEN_V2, WHISPER_NO_TIMESTAMPS_TOKEN_V3,
    WHISPER_SOT_TOKEN, WHISPER_TRANSCRIBE_TOKEN_V2, WHISPER_TRANSCRIBE_TOKEN_V3, WhisperRecipe,
};
use jero_core::affinity::ControlPlaneCapacityConfig;
use jero_manager::domain::{MockOsAffinityBackend, OsAffinityBackend};
use jero_manager::prompt::{ChatTemplateKind, HfTokenizer};
use jero_manager::protocol::{
    AudioTranscriptionResponse, HttpRequest, HttpResponseBody, OpenAiChatResponse,
    OpenAiCompletionResponse, OpenAiEmbeddingResponse, ProtocolServer, ProtocolServerConfig,
    RerankResponse,
};
use jero_manager::runtime::{AdminCommand, ControlPlaneRuntime};
use jero_manager::store::{CapabilityFilter, ModelManifest};
use serde_json::json;

static WAVE3_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempCheckpointDir {
    path: PathBuf,
}

impl TempCheckpointDir {
    fn new(prefix: &str) -> Self {
        let seq = WAVE3_DIR_SEQ.fetch_add(1, Ordering::SeqCst);
        let dir =
            std::env::temp_dir().join(format!("jero_w3_{prefix}_{}_{seq}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp checkpoint dir");
        Self { path: dir }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempCheckpointDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn build_test_runtime() -> Arc<ControlPlaneRuntime> {
    let capacity = ControlPlaneCapacityConfig::default()
        .resolve_default()
        .expect("valid topology");
    let mock_affinity: Arc<dyn OsAffinityBackend> = Arc::new(MockOsAffinityBackend::default());
    Arc::new(
        ControlPlaneRuntime::with_affinity_backend(capacity, mock_affinity)
            .expect("create runtime"),
    )
}

fn read_bytes_response(resp: jero_manager::protocol::HttpResponse) -> (u16, Vec<u8>) {
    let status = resp.status;
    let body = match resp.body {
        HttpResponseBody::Bytes(b) => b,
        HttpResponseBody::Stream(_) | HttpResponseBody::BinaryStream(_) => {
            panic!("unexpected streaming body")
        }
    };
    (status, body)
}

fn build_wordpiece_tokenizer_json() -> String {
    json!({
        "version": "1.0",
        "added_tokens": [
            { "id": 0, "content": "[PAD]", "special": true },
            { "id": 100, "content": "[UNK]", "special": true },
            { "id": 101, "content": "[CLS]", "special": true },
            { "id": 102, "content": "[SEP]", "special": true }
        ],
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": true,
            "handle_chinese_chars": true,
            "strip_accents": true,
            "lowercase": true
        },
        "pre_tokenizer": { "type": "BertPreTokenizer" },
        "post_processor": {
            "type": "BertProcessing",
            "cls": ["[CLS]", 101],
            "sep": ["[SEP]", 102]
        },
        "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": {
                "[PAD]": 0,
                "[UNK]": 100,
                "[CLS]": 101,
                "[SEP]": 102,
                "spacemit": 200,
                "riscv": 201,
                "vector": 202,
                "kernel": 203,
                "bread": 204,
                "baking": 205,
                "query": 206,
                "document": 207
            }
        }
    })
    .to_string()
}

fn build_qwen3_bpe_tokenizer_json() -> String {
    json!({
        "version": "1.0",
        "added_tokens": [
            { "id": 0, "content": "<|endoftext|>", "special": true },
            { "id": 1, "content": "<|im_start|>", "special": true },
            { "id": 2, "content": "<|im_end|>", "special": true },
            { "id": 3, "content": "<think>", "special": true },
            { "id": 4, "content": "</think>", "special": true }
        ],
        "normalizer": null,
        "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false, "use_regex": false },
        "post_processor": null,
        "decoder": { "type": "ByteLevel" },
        "model": {
            "type": "BPE",
            "vocab": {
                "<|endoftext|>": 0,
                "<|im_start|>": 1,
                "<|im_end|>": 2,
                "<think>": 3,
                "</think>": 4,
                "u": 5,
                "s": 6,
                "e": 7,
                "r": 8,
                "a": 9,
                "i": 10,
                "t": 11,
                "n": 12,
                "y": 13,
                "m": 14,
                "h": 15,
                "l": 16,
                "o": 17,
                "k": 18,
                "3": 19,
                "Ċ": 20,
                "hello": 21,
                "he": 22,
                "hel": 23,
                "hell": 24
            },
            "merges": ["h e", "he l", "hel l", "hell o"]
        }
    })
    .to_string()
}

#[test]
fn test_wave3_checkpoint_admission_and_aligned_templates() {
    let checkpoint_cases: &[(&str, &str, &str, ChatTemplateKind)] = &[
        (
            "gguf",
            "granite",
            "Q8_0",
            ChatTemplateKind::PlaceholderPrompt,
        ),
        ("gguf", "granite3", "Q4_K_M", ChatTemplateKind::Granite),
        ("gguf", "granitehybrid", "Q8_0", ChatTemplateKind::Granite),
        ("gguf", "lfm2", "Q8_0", ChatTemplateKind::ChatMl),
        ("gguf", "lfm2moe", "Q4_K_M", ChatTemplateKind::ChatMl),
        ("gguf", "mamba", "Q8_0", ChatTemplateKind::ChatMl),
        ("gguf", "mamba2", "Q8_0", ChatTemplateKind::ChatMl),
        ("gguf", "rwkv7", "Q8_0", ChatTemplateKind::PlaceholderPrompt),
        ("gguf", "dory", "Q5_K", ChatTemplateKind::ChatMl),
        ("gguf", "bitnet", "I2_S", ChatTemplateKind::BitNet),
        ("gguf", "bitnet", "TQ2_0", ChatTemplateKind::BitNet),
        ("gguf", "bitnet-b1.58", "I2_S", ChatTemplateKind::BitNet),
        ("gguf", "bitnet-25", "TQ2_0", ChatTemplateKind::BitNet),
        ("gguf", "phi4", "Q4_K_M", ChatTemplateKind::Phi4),
        ("gguf", "phi3", "Q8_0", ChatTemplateKind::Phi3),
        ("gguf", "gemma2", "Q4_K_M", ChatTemplateKind::Gemma),
        ("gguf", "gemma3", "Q4_K_M", ChatTemplateKind::Gemma),
        ("gguf", "gemma4", "Q4_K_M", ChatTemplateKind::Gemma),
        ("gguf", "llama", "Q8_0", ChatTemplateKind::Llama3),
        ("gguf", "mistral", "Q8_0", ChatTemplateKind::Mistral),
        ("gguf", "deepseek2", "Q4_K_M", ChatTemplateKind::DeepSeekR1),
        ("gguf", "qwen3", "Q8_0", ChatTemplateKind::ChatMl),
    ];

    for &(fmt, arch, quant, expected_kind) in checkpoint_cases {
        let manifest = ModelManifest::new(
            fmt,
            arch,
            "1.0.0",
            quant,
            4096,
            "sha256:wave3_checkpoint",
            1_000_000_000,
        );
        let suit = CapabilityFilter::evaluate_candidate(&manifest);
        assert!(
            suit.executable,
            "{arch}/{quant} should be executable: {:?}",
            suit.reason
        );
        assert!(CapabilityFilter::validate_model_manifest(&manifest).is_ok());

        let env = CapabilityFilter::align_prompt_environment(arch, "1.0.0")
            .unwrap_or_else(|e| panic!("align_prompt_environment failed for {arch}: {e}"));
        assert_eq!(
            env.chat_template.kind(),
            expected_kind,
            "template kind mismatch for {arch}"
        );
    }

    // Non-LLM / multimodal / machine checkpoints
    for &(fmt, arch, quant) in &[
        ("safetensors", "nomic-bert", "F32"),
        ("safetensors", "modernbert", "BF16"),
        ("safetensors", "bge", "F32"),
        ("safetensors", "cross-encoder", "F32"),
        ("safetensors", "modernbert-reranker", "BF16"),
        ("safetensors", "clip", "F32"),
        ("safetensors", "siglip", "F32"),
        ("safetensors", "whisper", "F32"),
        ("gguf", "qwen3-embedding", "Q8_0"),
        ("gguf", "ttm", "F32"),
        ("gguf", "ft-transformer", "F32"),
        ("gguf", "tabpfn-v2", "F32"),
        ("gguf", "decision-transformer", "F32"),
    ] {
        let manifest = ModelManifest::new(
            fmt,
            arch,
            "1.0.0",
            quant,
            2048,
            "sha256:wave3_non_llm",
            128_000_000,
        );
        let suit = CapabilityFilter::evaluate_candidate(&manifest);
        assert!(
            suit.executable,
            "{fmt}/{arch}/{quant} should be admitted: {:?}",
            suit.reason
        );
    }
}

#[tokio::test]
async fn test_wave3_completions_and_qwen3_thinking_toggle_endpoints() {
    let runtime = build_test_runtime();
    runtime
        .execute_admin(AdminCommand::RegisterModel {
            model_id: "qwen3-8b".to_owned(),
            weights_path: PathBuf::from("/models/qwen3-8b.gguf"),
            cluster: "x100".to_owned(),
        })
        .expect("register qwen3");

    let tok = Arc::new(
        HfTokenizer::from_json_with_config(
            &build_qwen3_bpe_tokenizer_json(),
            Some(
                &json!({
                    "eos_token": "<|im_end|>",
                    "chat_template": "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n{% if enable_thinking is defined %}{% endif %}"
                })
                .to_string(),
            ),
        )
        .expect("build qwen3 tokenizer"),
    );
    runtime.register_hf_tokenizer("qwen3-8b", tok);

    let server = ProtocolServer::new(ProtocolServerConfig::default(), Arc::clone(&runtime));

    // 1. /v1/chat/completions with enable_thinking: false suppresses <think> reasoning_content
    let no_think_req = HttpRequest::new(
        "POST",
        "/v1/chat/completions",
        serde_json::to_vec(&json!({
            "model": "qwen3-8b",
            "messages": [
                { "role": "system", "content": "system" },
                { "role": "user", "content": "hello" }
            ],
            "enable_thinking": false,
            "stream": false
        }))
        .unwrap(),
    );
    let (st_no_think, body_no_think) =
        read_bytes_response(server.route_request(no_think_req).await);
    assert_eq!(st_no_think, 200);
    let resp_no_think: OpenAiChatResponse = serde_json::from_slice(&body_no_think).unwrap();
    assert!(resp_no_think.choices[0].message.reasoning_content.is_none());
    assert!(resp_no_think.usage.prompt_tokens > 0);

    // 2. /v1/chat/completions with enable_thinking: true emits reasoning_content
    let think_req = HttpRequest::new(
        "POST",
        "/v1/chat/completions",
        serde_json::to_vec(&json!({
            "model": "qwen3-8b",
            "messages": [{ "role": "user", "content": "hello" }],
            "enable_thinking": true,
            "stream": false
        }))
        .unwrap(),
    );
    let (st_think, body_think) = read_bytes_response(server.route_request(think_req).await);
    assert_eq!(st_think, 200);
    let resp_think: OpenAiChatResponse = serde_json::from_slice(&body_think).unwrap();
    assert!(resp_think.choices[0].message.reasoning_content.is_some());

    // 3. POST /v1/completions uses raw prompt tokenization (no chat template wrapping) + echo
    let cmpl_req = HttpRequest::new(
        "POST",
        "/v1/completions",
        serde_json::to_vec(&json!({
            "model": "qwen3-8b",
            "prompt": "hello",
            "echo": true,
            "stream": false
        }))
        .unwrap(),
    );
    let (st_cmpl, body_cmpl) = read_bytes_response(server.route_request(cmpl_req).await);
    assert_eq!(st_cmpl, 200, "{}", String::from_utf8_lossy(&body_cmpl));
    let cmpl_resp: OpenAiCompletionResponse = serde_json::from_slice(&body_cmpl).unwrap();
    assert_eq!(cmpl_resp.object, "text_completion");
    assert!(cmpl_resp.choices[0].text.starts_with("hello"));
    assert_eq!(cmpl_resp.usage.unwrap().prompt_tokens, 1);

    // 4. Streaming /completions alias
    let stream_req = HttpRequest::new(
        "POST",
        "/completions",
        serde_json::to_vec(&json!({
            "model": "qwen3-8b",
            "prompt": "k3",
            "stream": true
        }))
        .unwrap(),
    );
    let stream_resp = server.route_request(stream_req).await;
    assert_eq!(stream_resp.status, 200);
    let mut rx = match stream_resp.body {
        HttpResponseBody::Stream(rx) => rx,
        HttpResponseBody::Bytes(_) | HttpResponseBody::BinaryStream(_) => {
            panic!("expected SSE stream")
        }
    };
    let mut frames = String::new();
    while let Some(frame) = rx.recv().await {
        frames.push_str(&frame);
    }
    assert!(frames.contains("text_completion"));
    assert!(frames.contains("data: [DONE]"));
}

#[tokio::test]
async fn test_wave3_safetensors_hf_tokenizer_autoload_for_embeddings_rerank_and_whisper() {
    let dir = TempCheckpointDir::new("hf_autoload");
    let tok_path = dir.path().join("tokenizer.json");
    fs::write(&tok_path, build_wordpiece_tokenizer_json()).expect("write tokenizer.json");

    let emb_weights = dir.path().join("model.safetensors");

    let runtime = build_test_runtime();
    runtime
        .execute_admin(AdminCommand::RegisterModel {
            model_id: "bge-reranker-hf".to_owned(),
            weights_path: emb_weights.clone(),
            cluster: "x100".to_owned(),
        })
        .expect("register hf model");

    let server = ProtocolServer::new(ProtocolServerConfig::default(), Arc::clone(&runtime));

    // Sibling tokenizer.json should be auto-loaded for /v1/embeddings -> exact WordPiece token counts
    // ("spacemit riscv" -> [CLS, spacemit, riscv, SEP] = 4 tokens)
    let emb_req = HttpRequest::new(
        "POST",
        "/v1/embeddings",
        serde_json::to_vec(&json!({
            "model": "bge-reranker-hf",
            "input": "spacemit riscv"
        }))
        .unwrap(),
    );
    let (st_emb, body_emb) = read_bytes_response(server.route_request(emb_req).await);
    assert_eq!(st_emb, 200, "{}", String::from_utf8_lossy(&body_emb));
    let emb_resp: OpenAiEmbeddingResponse = serde_json::from_slice(&body_emb).unwrap();
    assert_eq!(emb_resp.usage.prompt_tokens, 4);

    // Sibling tokenizer.json should drive encode_pair_ids for /v1/rerank
    // Pair: [CLS] spacemit riscv [SEP] vector kernel [SEP] -> 7 tokens
    let rerank_req = HttpRequest::new(
        "POST",
        "/v1/rerank",
        serde_json::to_vec(&json!({
            "model": "bge-reranker-hf",
            "query": "spacemit riscv",
            "documents": ["vector kernel", "baking bread"]
        }))
        .unwrap(),
    );
    let (st_rr, body_rr) = read_bytes_response(server.route_request(rerank_req).await);
    assert_eq!(st_rr, 200, "{}", String::from_utf8_lossy(&body_rr));
    let rr_resp: RerankResponse = serde_json::from_slice(&body_rr).unwrap();
    assert_eq!(rr_resp.usage.prompt_tokens, 14);
    assert_eq!(rr_resp.results.len(), 2);

    // WhisperRecipe::default_sot_prompt() verification for v2 and v3 vocabs
    let tiny = WhisperRecipe::tiny();
    assert_eq!(
        tiny.default_sot_prompt(),
        [
            WHISPER_SOT_TOKEN,
            WHISPER_EN_TOKEN,
            WHISPER_TRANSCRIBE_TOKEN_V2,
            WHISPER_NO_TIMESTAMPS_TOKEN_V2,
        ]
    );
    let turbo = WhisperRecipe::large_v3_turbo();
    assert_eq!(
        turbo.default_sot_prompt(),
        [
            WHISPER_SOT_TOKEN,
            WHISPER_EN_TOKEN,
            WHISPER_TRANSCRIBE_TOKEN_V3,
            WHISPER_NO_TIMESTAMPS_TOKEN_V3,
        ]
    );

    // Whisper transcription endpoint routes cleanly with verbose_json
    runtime
        .execute_admin(AdminCommand::RegisterModel {
            model_id: "whisper-tiny-hf".to_owned(),
            weights_path: dir.path().join("whisper.safetensors"),
            cluster: "x100".to_owned(),
        })
        .expect("register whisper");
    let pcm: Vec<f32> = (0..3200)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16_000.0).sin() * 0.25)
        .collect();
    let audio_req = HttpRequest::new(
        "POST",
        "/v1/audio/transcriptions",
        serde_json::to_vec(&json!({
            "model": "whisper-tiny-hf",
            "pcm_f32": pcm,
            "sample_rate": 16_000,
            "response_format": "verbose_json"
        }))
        .unwrap(),
    );
    let (st_aud, body_aud) = read_bytes_response(server.route_request(audio_req).await);
    assert_eq!(st_aud, 200, "{}", String::from_utf8_lossy(&body_aud));
    let aud_resp: AudioTranscriptionResponse = serde_json::from_slice(&body_aud).unwrap();
    let segs = aud_resp.segments.expect("segments");
    assert_eq!(segs[0].tokens[0], WHISPER_SOT_TOKEN);
    assert_eq!(segs[0].tokens[1], WHISPER_EN_TOKEN);
}

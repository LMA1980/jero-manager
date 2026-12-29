//! `k3-manager`: Control plane and IPC daemon for the `SpacemiT` K3 AI platform.
//!
//! Supervises isolated `k3-worker` execution domains (ADR-018, ADR-041),
//! communicates with `k3-kv` context memory holder (ADR-042),
//! and orchestrates zero-copy forward pass dispatch and crash recovery (US-05).

pub mod capacity;
pub mod client;
pub mod dispatch;
pub mod domain;
pub mod error;
pub mod flight;
pub mod health;
pub mod ingestion;
pub mod mcp;
pub mod persistence;
pub mod prefix;
pub mod prompt;
pub mod protocol;
pub mod queue;
pub mod residency;
pub mod router;
pub mod runtime;
pub mod scheduler;
pub mod session;
pub mod store;
pub mod supervisor;
pub mod telemetry;

pub use flight::{
    BOUNDED_MEMLOCK_CEILING_BYTES, ExtractedFeatureMatrix, FlightError, FlightReceiver,
    FlightStream, FlightSummary, FlightTensorBatchStreamer, IME_TILE_ELEMENTS, MemfdArena,
    TYPE_ID_FLIGHT_ARENA, extract_feature_matrix_from_record_batch, flight_tensor_schema,
};
pub use ingestion::{
    AuthStatus, GgufHeaderPrefix, HuggingFaceAdapter, IngestionError, LocalFileAdapter,
    ModelFormat, ModelRevision, ModelVersionListing, OllamaAdapter, PullArtifactSummary,
    PullProgress, PullRequest, RemoteModelSummary, SafeTensorsHeaderPrefix, SearchFilter,
    SourceAdapter, SourceAdapterRegistry, SourceCredentials, StagingDownload, StagingPipeline,
};

pub use store::{
    AlignedPromptEnvironment, BlobUsageInfo, CandidateSuitability, CapabilityFilter,
    ContentAddressedStore, DEFAULT_STORE_ROOT, DerivedBlobManager, DerivedResolution,
    ENV_CATALOG_PATH, ENV_STORE_ROOT, GcReport, HighWaterMarkWarning, LEGACY_DEFAULT_STORE_ROOT,
    LEGACY_ENV_CATALOG_PATH, LEGACY_ENV_STORE_ROOT, MAX_PATH_COMPONENT_LEN,
    MAX_SHARD_INDEX_JSON_BYTES, MachineEventRule, MachineFeatureSchema, MachineModelManifest,
    MockProcMapsScanner, ModelManifest, PipelineIngestionSummary, ProcessMappingInfo,
    ProcessMapsScanner, RealProcMapsScanner, RecipeDescriptor, ResolvedAlias, RetentionPolicy,
    Sha256, ShardedIngestionSummary, StagingCleanupReport, StaleRecipeOutcome,
    StorageGarbageCollector, WeightInspectionReport, check_derived_memory_admission,
    check_derived_memory_admission_with_residency, cleanup_orphaned_staging_partials, hex_encode,
    ingest_pipeline_manifest, ingest_sharded_safetensors_files, ingest_sharded_safetensors_index,
    ingest_split_gguf_shards, inspect_gguf_bytes, inspect_safetensors_bytes, inspect_weight_file,
    parse_alias_id, parse_llamaguard_hazard, repack_phi3_fused_tensor_ime_8x16,
    resolve_catalog_path, resolve_default_store_root, unpin_pipeline_manifest,
    validate_path_component,
};

pub use protocol::{
    AudioTranscriptionFormat, AudioTranscriptionRequest, AudioTranscriptionResponse,
    AudioTranscriptionSegment, AuthClock, CachedSession, ClaudeAdapter, ClaudeContent,
    ClaudeContentBlock, ClaudeErrorDetails, ClaudeErrorResponse, ClaudeMessage,
    ClaudeMessageRequest, ClaudeMessageResponse, ClaudeSystem, ClaudeThinkingConfig, ClaudeTool,
    ClaudeUsage, DEFAULT_INTROSPECTION_TIMEOUT, DEFAULT_SESSION_CACHE_TTL_MS, DecodedVisionImage,
    ENV_AUTH_INTROSPECTION_URL, ENV_MTLS_CA, ENV_MTLS_CERT, ENV_MTLS_KEY,
    ENV_MU_AUTH_INTROSPECTION_URL, ENV_MU_AUTH_MTLS_CA, ENV_MU_AUTH_MTLS_CERT,
    ENV_MU_AUTH_MTLS_KEY, GuardrailEvaluateRequest, GuardrailEvaluateResponse, GuardrailPolicy,
    MachineInferRequest, MachineInferResponse, ModelRunnerAuthBundle, ModelRunnerAuthPolicy,
    ModelRunnerConnectionConfig, ModelRunnerConnectionResponse, ModelRunnerEndpointConfig,
    ModelRunnerStatusResponse, MtlsIntrospectionClient, MtlsIntrospectionConfig, OpenAiAdapter,
    OpenAiChatRequest, OpenAiChatResponse, OpenAiChoice, OpenAiChunkChoice, OpenAiChunkDelta,
    OpenAiChunkResponse, OpenAiCompletionChoice, OpenAiCompletionRequest, OpenAiCompletionResponse,
    OpenAiEmbeddingDatum, OpenAiEmbeddingEncodingFormat, OpenAiEmbeddingInput,
    OpenAiEmbeddingRequest, OpenAiEmbeddingResponse, OpenAiEmbeddingUsage, OpenAiEmbeddingVector,
    OpenAiErrorDetails, OpenAiErrorResponse, OpenAiFunction, OpenAiFunctionCall, OpenAiMessage,
    OpenAiResponseMessage, OpenAiStop, OpenAiTool, OpenAiToolCall, OpenAiUsage,
    POLICY_MR_CAD_GENERATE, POLICY_MR_CAD_VERIFY, POLICY_MR_CLINICAL_ANALYZE,
    POLICY_MR_GEOSPATIAL_ANALYZE, POLICY_MR_MEDIA_GENERATE, POLICY_MR_MODELS_READ,
    POLICY_MR_OPENAI_API_READ, POLICY_MR_OPTIMIZE_SOLVE, POLICY_MR_QOE_ENHANCE, POLICY_MR_QOE_READ,
    POLICY_MR_QUEUE_READ, POLICY_MR_ROBOTICS_ACT, POLICY_MR_SECURITY_PROVENANCE,
    POLICY_MR_UNREDACTED_READ, POLICY_MR_WIREGUARD_VPN_READ, POLICY_SYSTEM_UNREDACTED_READ,
    ProtocolServer, ProtocolServerConfig, RegisteredOperator, RerankDocumentInput,
    RerankDocumentRef, RerankRequest, RerankResponse, RerankResult, ResidentModelStatus,
    ThinkingTagParser, VisionSoftPromptBundle, WireGuardPeerSummary, audit_generated_tool_call,
    build_connection_response, build_connection_response_with_redaction, build_status_snapshot,
    build_status_snapshot_with_redaction, decode_bounded_image_bytes,
    extract_and_decode_claude_images, extract_and_decode_openai_images,
    handle_audio_transcriptions, handle_embeddings, handle_guardrail_evaluate,
    handle_machine_infer, handle_mr_connection, handle_mr_status, handle_rerank,
    redact_public_key_prefix,
};

pub use capacity::{
    A100_CLUSTER_MASK, A100_DEFAULT_MAX_COMPUTE_THREADS, ActiveControlRotator,
    ControlPlaneCapacityConfig, ControlPlaneScheduler, DEFAULT_A100_MAX_COMPUTE_CORES,
    DEFAULT_ACTIVE_CONTROL_MASK, DEFAULT_MAX_A100_COMPUTE_CORES, DEFAULT_MAX_X100_COMPUTE_CORES,
    DEFAULT_SPARE_RECOVERY_MASK, DEFAULT_X100_COMPUTE_CAP_MASK, DEFAULT_X100_MAX_COMPUTE_CORES,
    ResolvedControlCapacity, ResolvedControlCapacityExt, SOC_CLUSTER_MASK, X100_CLUSTER_MASK,
    X100_DEFAULT_MAX_COMPUTE_THREADS,
};
pub use client::{
    DEFAULT_KV_SOCKET_PATH, ENV_KV_SOCKET, KvClient, LEGACY_KV_SOCKET_PATH, resolve_kv_socket_path,
};
pub use dispatch::{
    DEFAULT_TOP_CAUSAL_FEATURES, ForwardPassRequest, ForwardPassResult, HysteresisEventTranslator,
    SOFT_PROMPT_SCHEMA_HASH, SystemEventPayload, VALID_EVENT_TARGET_SUBSYSTEMS,
    dispatch_forward_pass, stage_soft_prompt_feature_slot, validate_target_subsystem,
    wrap_input_tokens_as_arrow, wrap_logits_as_float32_array,
};
pub use domain::{
    CANONICAL_SLICE_CGROUP_PATH, CGROUP_OPTIONAL_CONTROLLERS, CGROUP_REQUIRED_CONTROLLERS,
    CgroupFs, CgroupV2DomainController, DomainEnforcementMode, DomainPlacementMode,
    ENV_DOMAIN_ENFORCEMENT_MODE, IsolationDomainController, LEGACY_SLICE_CGROUP_PATH, MockCgroupFs,
    MockOsAffinityBackend, OsAffinityBackend, PlacementOutcome, RealCgroupFs,
    RealOsAffinityBackend, format_cpuset_list, parse_cpuset_list, resolve_worker_compute_mask,
    validate_model_id, validate_tuning_profile_dory_overrides,
};
pub use error::ManagerError;
pub use health::{
    HealthSupervisor, HealthSupervisorConfig, RecoveryAction, RecoveryAuditEvent, RecoveryTarget,
};
pub use jero_core::profile::{
    CONSERVATIVE_DEFAULT_A100_CORES, CONSERVATIVE_DEFAULT_N_CTX, CONSERVATIVE_DEFAULT_X100_CORES,
    CONSERVATIVE_TUNING_ADVISORY, CONSTRAINED_TEST_N_CTX, ComputePool, CostProfile, ModelEntry,
    ModelListResponse, ModelLoadAuditEvent, ModelProfile, PriorityClass, ProfileStatus,
    TuningProfile,
};
pub use persistence::{
    BlobReferenceRecord, CasCatalog, DerivedBlobRecord, DiagnosticReplayResult,
    DuckDbPersistenceStore, ModelAliasRecord, ModelBlobRecord, ModelManifestRecord, OptionalExt,
    OptionalExtension, PersistenceError, PersistenceStore, Project, SessionLastTurn,
    SqlitePersistenceStore, Tenant,
};
pub use prefix::{
    BLOCK_SIZE_TOKENS, BlockTokens, ModelBuildScope, PrefixCacheStats, PrefixKey,
    PrefixMatchResult, PrefixRadixIndex,
};
pub use prompt::{
    ChatMessage, ChatTemplate, ChatTemplateKind, ChatTemplateOptions, DORY_BOS_TOKEN,
    DORY_EOS_TOKEN, DORY_MEDIUM_REASONING_SUFFIX, DetokenizeStep, FUNCTION_GEMMA_CALL_END,
    FUNCTION_GEMMA_CALL_START, GgufTokenizer, HfEncoding, HfTokenizer, IncrementalStopDetector,
    OCTOPUS_NEXA_END_TOKEN, PreparedPrompt, PromptOrchestrator, PromptPreparationRequest,
    SimpleTokenizer, SpecialTokens, StreamingDetokenizer, TokenType, Tokenizer,
    XLAM_TOOL_CALL_TOKEN, evaluate_stop_token, format_chat_prompt, format_dory_chatml_prompt,
    format_functiongemma_prompt, format_octopus_prompt, format_qwen3_messages,
    format_symbolic_machine_state, format_xlam_prompt, is_functional_action_token,
    normalize_guardrail_input, resolve_dory_loop_budget, validate_and_tokenize,
};
pub use queue::{
    AdmissionQueueConfig, AdmissionQueueManager, DEFAULT_ESTIMATED_PASS_LATENCY_MS,
    DEFAULT_KEEP_ALIVE_INTERVAL, DEFAULT_MAX_QUEUE_DEPTH, DEFAULT_MIN_RETRY_AFTER_SECS,
    DEFAULT_PASSES_PER_REQUEST, ModelAdmissionQueue, QueueMetrics, QueuePermit, QueueSseFrame,
    QueuedRequest,
};
pub use residency::{
    ENV_JERO_ENGINE_MEMORY_MODE, ENV_JERO_RESIDENCY_MODE, MemoryResidencyMode,
    ResidencyAdmissionReport, evaluate_residency_memlock_admission, resolve_effective_residency,
};
pub use router::{
    DecisionRouter, ExecutionAssessment, FunctionalTokenMap, ModelCapability, ModelTarget,
    RouterConfig, RoutingDecision, RoutingRequest, StructuralConstraint,
    resolve_functional_token_action,
};
pub use runtime::{
    ActiveTaskRecord, AdminCommand, AdminResponse, ControlPlaneRuntime, DEFAULT_CONTROL_TASK_LEASE,
    GuardrailEvaluatorFn, MachineInferEvaluatorFn, ModelAuditEvent, ModelAuditEventType,
    ModelPlacementRecord, TaskLeaseSnapshot, WorkerHealthSnapshot,
};
pub use scheduler::{
    DEFAULT_MAX_ACTIVE_MODELS, ModelExecutionMetrics, ModelSchedulerEntry, ModelSchedulingState,
    MultiModelScheduler, ScheduledPass,
};
pub use session::{
    DEFAULT_BROADCAST_CAPACITY, DEFAULT_RETENTION_WINDOW, SessionError, SessionRegistry,
    SessionState,
};
pub use supervisor::{
    DEFAULT_HEARTBEAT_TIMEOUT, DEFAULT_PASS_TIMEOUT, ENV_JERO_ENGINE_BIN, ENV_JERO_WORKER_BIN,
    ENV_K3_WORKER_BIN, ManagedWorker, ResumptionSnapshot, WorkerPlacement, WorkerSupervisor,
    find_worker_binary,
};
pub use telemetry::{
    A100_VLEN_BITS, BOUNDED_MEMLOCK_CEILING_KB, CollectorEndpoint, DEFAULT_COLLECTOR_TIMEOUT,
    DEFAULT_MAX_BUFFERED_BATCHES, DEFAULT_TELEMETRY_ARCH, DEFAULT_TELEMETRY_NODE_ID,
    FramedMuobBatch, InferenceSpanStage, InferenceTelemetryRecord, K3ClusterTarget,
    MSG_TYPE_ARROW_OTEL_METRICS, MSG_TYPE_ARROW_OTEL_SPANS, MSG_TYPE_WAL_ACK, MediaPipelineStage,
    MuObserveTelemetryStreamer, OtelMetricEntry, OtelSpanEntry, REDACTED_PLACEHOLDER,
    SERVICE_NAME_K3_MANAGER, SecretRedactor, TelemetryIpcError, TraceContext, WalBatchAck,
    X100_VLEN_BITS, build_media_stage_span, decode_metric_batch, decode_span_batch,
    encode_metric_batch, encode_span_batch, estimate_bounded_kv_memlock_kb,
    resolve_or_create_trace_context, scrub_mr_diagnostic_secrets,
};

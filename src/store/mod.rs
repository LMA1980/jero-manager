//! Content-Addressed Store, Lifecycle Management, and Safe Garbage Collection (US-18, US-20, US-21, US-22).

pub mod cas;
pub mod derived;
pub mod filter;
pub mod gc;
pub mod pipeline;
pub mod sha256;

pub use cas::{
    ContentAddressedStore, DEFAULT_STORE_ROOT, ENV_CATALOG_PATH, ENV_STORE_ROOT,
    LEGACY_DEFAULT_STORE_ROOT, LEGACY_ENV_CATALOG_PATH, LEGACY_ENV_STORE_ROOT,
    MAX_PATH_COMPONENT_LEN, MAX_WEIGHT_INSPECTION_BYTES, MachineEventRule, MachineFeatureSchema,
    MachineModelManifest, ModelManifest, ResolvedAlias, WeightInspectionReport, inspect_gguf_bytes,
    inspect_safetensors_bytes, inspect_weight_file, parse_alias_id, resolve_catalog_path,
    resolve_default_store_root, validate_path_component, validate_sha256_digest,
};
pub use derived::{
    DerivedBlobManager, DerivedResolution, RetentionPolicy, StaleRecipeOutcome,
    check_derived_memory_admission, check_derived_memory_admission_with_residency,
    repack_phi3_fused_tensor_ime_8x16, repack_stacked_moe_experts_ime_8x16,
};
pub use filter::{
    AlignedPromptEnvironment, CandidateSuitability, CapabilityFilter, RecipeDescriptor,
    parse_llamaguard_hazard,
};
pub use gc::{
    BlobUsageInfo, GcReport, HighWaterMarkWarning, MockProcMapsScanner, ProcessMappingInfo,
    ProcessMapsScanner, RealProcMapsScanner, StorageGarbageCollector,
};
pub use pipeline::{
    MAX_SHARD_INDEX_JSON_BYTES, PipelineIngestionSummary, ShardedIngestionSummary,
    StagingCleanupReport, cleanup_orphaned_staging_partials, ingest_pipeline_manifest,
    ingest_sharded_safetensors_files, ingest_sharded_safetensors_index, ingest_split_gguf_shards,
    unpin_pipeline_manifest,
};
pub use sha256::{Sha256, hex_encode};

//! Multi-shard `SafeTensors` index and composite [`PipelineManifest`] CAS ingestion,
//! atomic digest pinning for `jero-manager-gc`, and orphaned staging partial cleanup (`#168`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use jero_core::{K3Error, PipelineFootprint, PipelineManifest, ShardedSafeTensorsIndex};
use serde::{Deserialize, Serialize};

use super::cas::{ContentAddressedStore, validate_path_component, validate_sha256_digest};
use super::sha256::Sha256;
use crate::persistence::{BlobReferenceRecord, ModelBlobRecord, ModelManifestRecord};

/// Maximum permitted serialized size for a sharded `SafeTensors` index JSON document (`16 MiB`).
pub const MAX_SHARD_INDEX_JSON_BYTES: usize = 16 * 1024 * 1024;

/// Chunk size (`64 KiB`) used when streaming shard files through staging and SHA-256 hashing.
const STREAM_COPY_BUF_BYTES: usize = 64 * 1024;

/// Summary of an ingested multi-shard `SafeTensors` index and its pinned shard blobs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardedIngestionSummary {
    /// Content-addressed SHA-256 digest of the canonical index manifest record.
    pub manifest_digest: String,
    /// Ordered SHA-256 digests of every verified and pinned shard blob.
    pub shard_digests: Vec<String>,
    /// Total verified byte size across all shard blobs.
    pub total_shard_bytes: u64,
    /// Number of distinct tensors mapped in the shard index.
    pub tensor_count: usize,
}

/// Summary of an ingested composite [`PipelineManifest`] and its transitive GC pins.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineIngestionSummary {
    /// Content-addressed SHA-256 digest of the canonical pipeline manifest JSON.
    pub manifest_digest: String,
    /// Logical pipeline identifier.
    pub pipeline_id: String,
    /// Validated DAG footprint (co-resident, peak staged, execution order).
    pub footprint: PipelineFootprint,
    /// All blob digests transitively pinned against `jero-manager-gc` sweeps.
    pub pinned_digests: Vec<String>,
}

/// Summary of an orphaned partial staging cleanup pass.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StagingCleanupReport {
    /// Number of `.part` staging files examined.
    pub examined: usize,
    /// Paths removed because they exceeded `max_age`.
    pub removed_files: Vec<PathBuf>,
    /// Aggregate bytes reclaimed from staging.
    pub reclaimed_bytes: u64,
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn cap_err(arch: &str, reason: impl Into<String>) -> K3Error {
    K3Error::CapabilityMismatch {
        architecture: arch.to_owned(),
        reason: reason.into(),
    }
}

fn make_pin_ref_id(scope: &str, manifest_digest: &str, blob_digest: &str) -> String {
    format!("{scope}:{manifest_digest}:{blob_digest}")
}

fn write_blob_if_absent(
    store: &ContentAddressedStore,
    digest: &str,
    bytes: &[u8],
) -> Result<(), K3Error> {
    validate_sha256_digest(digest)?;
    let blobs_dir = store.blobs_dir();
    fs::create_dir_all(&blobs_dir).map_err(|e| {
        cap_err(
            "cas_pipeline",
            format!("failed to create blobs dir '{}': {e}", blobs_dir.display()),
        )
    })?;
    let dest = blobs_dir.join(digest);
    if dest.exists() {
        return Ok(());
    }
    let staging_dir = store.root().join("staging");
    fs::create_dir_all(&staging_dir).map_err(|e| {
        cap_err(
            "cas_pipeline",
            format!(
                "failed to create staging dir '{}': {e}",
                staging_dir.display()
            ),
        )
    })?;
    let tmp = staging_dir.join(format!("{digest}.part"));
    if let Err(e) = fs::write(&tmp, bytes) {
        let _ = fs::remove_file(&tmp);
        return Err(cap_err(
            "cas_pipeline",
            format!("failed to stage shard blob '{digest}': {e}"),
        ));
    }
    if let Err(e) = fs::rename(&tmp, &dest) {
        let _ = fs::remove_file(&tmp);
        return Err(cap_err(
            "cas_pipeline",
            format!("failed to promote shard blob '{digest}': {e}"),
        ));
    }
    Ok(())
}

/// Validates and ingests a multi-shard `SafeTensors` index together with its shard payloads.
///
/// Each shard's SHA-256 digest is verified before the root manifest record and transitive
/// `jero-manager-gc` pin references are recorded. On any failure, newly staged partial files are
/// removed and no active manifest is modified.
///
/// # Errors
/// Returns [`K3Error`] on oversized/malformed index JSON, missing shards, digest mismatch, or
/// catalog/filesystem errors.
#[allow(clippy::too_many_lines)]
pub fn ingest_sharded_safetensors_index<F>(
    store: &ContentAddressedStore,
    architecture_id: &str,
    index_bytes: &[u8],
    expected_shard_digests: &BTreeMap<String, String>,
    mut load_shard: F,
) -> Result<ShardedIngestionSummary, K3Error>
where
    F: FnMut(&str) -> Result<Vec<u8>, K3Error>,
{
    if index_bytes.len() > MAX_SHARD_INDEX_JSON_BYTES {
        return Err(cap_err(
            "cas_sharded_index",
            format!(
                "shard index JSON ({} bytes) exceeds limit ({MAX_SHARD_INDEX_JSON_BYTES})",
                index_bytes.len()
            ),
        ));
    }

    let index = ShardedSafeTensorsIndex::from_json_bytes(index_bytes)?;
    let shard_names = index.shards().to_vec();
    if shard_names.is_empty() {
        return Err(cap_err(
            "cas_sharded_index",
            "sharded SafeTensors index lists zero shard files",
        ));
    }

    let mut verified_shards: Vec<(String, String, Vec<u8>)> = Vec::with_capacity(shard_names.len());
    let mut total_shard_bytes = 0_u64;
    let mut staging_partials: Vec<PathBuf> = Vec::new();
    let staging_dir = store.root().join("staging");

    for shard_name in &shard_names {
        let shard_bytes = match load_shard(shard_name) {
            Ok(b) => b,
            Err(err) => {
                cleanup_paths(&staging_partials);
                return Err(err);
            }
        };
        if shard_bytes.is_empty() {
            cleanup_paths(&staging_partials);
            return Err(cap_err(
                "cas_sharded_index",
                format!("shard '{shard_name}' payload must not be empty"),
            ));
        }

        let computed = Sha256::digest(&shard_bytes);
        if let Some(expected) = expected_shard_digests.get(shard_name.as_str()) {
            let expected_norm = expected.trim().to_ascii_lowercase();
            validate_sha256_digest(&expected_norm)?;
            if computed != expected_norm {
                cleanup_paths(&staging_partials);
                return Err(cap_err(
                    "cas_sharded_index",
                    format!(
                        "shard '{shard_name}' SHA-256 mismatch: expected {expected_norm}, got {computed}"
                    ),
                ));
            }
        }

        let partial = staging_dir.join(format!("{computed}.shard.part"));
        let _ = fs::create_dir_all(&staging_dir);
        if fs::write(&partial, &shard_bytes).is_ok() {
            staging_partials.push(partial);
        }
        total_shard_bytes = total_shard_bytes.saturating_add(shard_bytes.len() as u64);
        verified_shards.push((shard_name.clone(), computed, shard_bytes));
    }

    let manifest_digest = Sha256::digest(index_bytes);
    let now = now_epoch_secs();
    let catalog = store.catalog();

    let mut shard_digests = Vec::with_capacity(verified_shards.len());
    for (_name, digest, bytes) in &verified_shards {
        if let Err(err) = write_blob_if_absent(store, digest, bytes) {
            cleanup_paths(&staging_partials);
            return Err(err);
        }
        let blob_record = ModelBlobRecord {
            digest: digest.clone(),
            size_bytes: bytes.len() as u64,
            blob_type: "raw_weights".to_owned(),
            created_at: now,
            last_accessed_at: now,
            ref_count: 1,
        };
        catalog
            .save_blob(&blob_record)
            .map_err(|e| cap_err("cas_sharded_index", format!("save_blob failed: {e}")))?;
        shard_digests.push(digest.clone());
    }

    // Store canonical index manifest record linked to the first shard blob.
    let index_json = String::from_utf8_lossy(index_bytes).into_owned();
    let manifest_record = ModelManifestRecord {
        manifest_digest: manifest_digest.clone(),
        weight_digest: shard_digests[0].clone(),
        format: "safetensors_sharded".to_owned(),
        architecture_id: architecture_id.to_owned(),
        recipe_version: "1.0.0".to_owned(),
        quantization: "mixed".to_owned(),
        context_length: 0,
        license: None,
        origin: None,
        manifest_json: index_json,
        created_at: now,
    };
    catalog
        .save_manifest(&manifest_record)
        .map_err(|e| cap_err("cas_sharded_index", format!("save_manifest failed: {e}")))?;

    // Pin every shard digest atomically against jero-manager-gc sweeps.
    let mut created_refs: Vec<String> = Vec::with_capacity(shard_digests.len());
    for digest in &shard_digests {
        let ref_id = make_pin_ref_id("shard", &manifest_digest, digest);
        let rec = BlobReferenceRecord {
            ref_id: ref_id.clone(),
            blob_digest: digest.clone(),
            ref_type: "shard".to_owned(),
            ref_source: manifest_digest.clone(),
            created_at: now,
        };
        if let Err(e) = catalog.add_blob_reference(&rec) {
            for rollback_id in &created_refs {
                let _ = catalog.remove_blob_reference(rollback_id);
            }
            let _ = catalog.delete_manifest(&manifest_digest);
            cleanup_paths(&staging_partials);
            return Err(cap_err(
                "cas_sharded_index",
                format!("failed to pin shard '{digest}': {e}"),
            ));
        }
        created_refs.push(ref_id);
    }

    let _ = catalog.recalculate_ref_counts();
    cleanup_paths(&staging_partials);

    Ok(ShardedIngestionSummary {
        manifest_digest,
        shard_digests,
        total_shard_bytes,
        tensor_count: index.weight_map().len(),
    })
}

/// Validates a composite [`PipelineManifest`] JSON document and pins every component blob
/// (plus transitive shard references) in the CAS catalog so `jero-manager-gc` never sweeps them.
///
/// # Errors
/// Returns [`K3Error`] on invalid manifest JSON, cyclic DAGs, missing referenced blobs, or
/// catalog errors.
pub fn ingest_pipeline_manifest(
    store: &ContentAddressedStore,
    manifest_json: &str,
) -> Result<PipelineIngestionSummary, K3Error> {
    let (manifest, footprint) = PipelineManifest::from_json_str(manifest_json)?;
    let catalog = store.catalog();
    let now = now_epoch_secs();

    let mut target_digests = BTreeSet::new();
    for component in &manifest.components {
        let digest = component.manifest.weight_digest.trim().to_ascii_lowercase();
        validate_sha256_digest(&digest)?;
        let blob_exists = catalog
            .get_blob(&digest)
            .map_err(|e| cap_err("cas_pipeline", format!("get_blob failed: {e}")))?
            .is_some();
        if !blob_exists {
            return Err(cap_err(
                "cas_pipeline",
                format!(
                    "pipeline '{}' component '{}' references missing CAS blob '{digest}'",
                    manifest.pipeline_id, component.id
                ),
            ));
        }
        target_digests.insert(digest.clone());

        // Follow transitive shard references if this component digest is a manifest root.
        if let Ok(Some(sub_manifest)) = catalog.get_manifest(&digest) {
            if sub_manifest.format == "safetensors_sharded" {
                let refs = catalog
                    .list_blob_references(&sub_manifest.weight_digest)
                    .unwrap_or_default();
                for r in refs {
                    if r.ref_source == sub_manifest.manifest_digest {
                        target_digests.insert(r.blob_digest);
                    }
                }
            }
            target_digests.insert(sub_manifest.weight_digest);
        }
    }

    let manifest_digest = Sha256::digest(manifest_json.as_bytes());
    let primary_digest = manifest
        .components
        .first()
        .map(|c| c.manifest.weight_digest.trim().to_ascii_lowercase())
        .unwrap_or_default();

    let manifest_record = ModelManifestRecord {
        manifest_digest: manifest_digest.clone(),
        weight_digest: primary_digest,
        format: "pipeline_manifest".to_owned(),
        architecture_id: manifest.architecture_id.clone(),
        recipe_version: format!("v{}", manifest.schema_version),
        quantization: "composite".to_owned(),
        context_length: 0,
        license: None,
        origin: None,
        manifest_json: manifest_json.to_owned(),
        created_at: now,
    };
    catalog
        .save_manifest(&manifest_record)
        .map_err(|e| cap_err("cas_pipeline", format!("save_manifest failed: {e}")))?;

    let mut pinned_digests = Vec::with_capacity(target_digests.len());
    let mut created_refs: Vec<String> = Vec::with_capacity(target_digests.len());
    for digest in target_digests {
        let ref_id = make_pin_ref_id("pipeline", &manifest_digest, &digest);
        let rec = BlobReferenceRecord {
            ref_id: ref_id.clone(),
            blob_digest: digest.clone(),
            ref_type: "pipeline".to_owned(),
            ref_source: manifest_digest.clone(),
            created_at: now,
        };
        if let Err(e) = catalog.add_blob_reference(&rec) {
            for rollback_id in &created_refs {
                let _ = catalog.remove_blob_reference(rollback_id);
            }
            let _ = catalog.delete_manifest(&manifest_digest);
            return Err(cap_err(
                "cas_pipeline",
                format!("failed to pin pipeline blob '{digest}': {e}"),
            ));
        }
        created_refs.push(ref_id);
        pinned_digests.push(digest);
    }

    let _ = catalog.recalculate_ref_counts();

    Ok(PipelineIngestionSummary {
        manifest_digest,
        pipeline_id: manifest.pipeline_id,
        footprint,
        pinned_digests,
    })
}

/// Releases all `pipeline` or `shard` GC pin references associated with `manifest_digest` and
/// deletes the manifest record so unreferenced shards can be reclaimed by `jero-manager-gc`.
///
/// # Errors
/// Returns [`K3Error`] if `manifest_digest` is invalid or catalog operations fail.
pub fn unpin_pipeline_manifest(
    store: &ContentAddressedStore,
    manifest_digest: &str,
) -> Result<usize, K3Error> {
    let norm = manifest_digest.trim().to_ascii_lowercase();
    validate_sha256_digest(&norm)?;
    let catalog = store.catalog();
    let mut removed = 0usize;

    let blobs = catalog
        .list_blobs()
        .map_err(|e| cap_err("cas_pipeline", format!("list_blobs failed: {e}")))?;
    for blob in blobs {
        let refs = catalog
            .list_blob_references(&blob.digest)
            .unwrap_or_default();
        for r in refs {
            if r.ref_source == norm
                && (r.ref_type == "pipeline" || r.ref_type == "shard")
                && catalog.remove_blob_reference(&r.ref_id).unwrap_or(false)
            {
                removed += 1;
            }
        }
    }
    let _ = catalog.delete_manifest(&norm);
    let _ = catalog.recalculate_ref_counts();
    Ok(removed)
}

/// Safely removes orphaned `.part` files from `<store_root>/staging` older than `max_age` without
/// touching any promoted blobs or active manifests.
#[must_use]
pub fn cleanup_orphaned_staging_partials(
    store_root: &Path,
    max_age: Duration,
) -> StagingCleanupReport {
    let mut report = StagingCleanupReport::default();
    let staging_dir = store_root.join("staging");
    let Ok(entries) = fs::read_dir(&staging_dir) else {
        return report;
    };
    let now = SystemTime::now();

    for entry in entries.flatten() {
        let path = entry.path();
        let is_part = path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("part"));
        if !is_part || !path.is_file() {
            continue;
        }
        report.examined += 1;
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        let modified = meta.modified().unwrap_or(now);
        let age = now.duration_since(modified).unwrap_or(Duration::ZERO);
        if age >= max_age && fs::remove_file(&path).is_ok() {
            report.reclaimed_bytes = report.reclaimed_bytes.saturating_add(meta.len());
            report.removed_files.push(path);
        }
    }
    report
}

fn cleanup_paths(paths: &[PathBuf]) {
    for p in paths {
        let _ = fs::remove_file(p);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct SplitGgufManifestShard {
    index: u32,
    filename: String,
    digest: String,
    size_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
struct SplitGgufManifest {
    stem: String,
    shard_count: u32,
    total_shard_bytes: u64,
    shards: Vec<SplitGgufManifestShard>,
}

struct StagedShard {
    digest: String,
    size_bytes: u64,
    staging_path: PathBuf,
}

fn parse_split_gguf_filename(filename: &str) -> Result<(String, u32, u32), K3Error> {
    validate_path_component(filename)?;
    let base = filename.strip_suffix(".gguf").ok_or_else(|| {
        cap_err(
            "cas_gguf_split",
            format!("split GGUF shard '{filename}' must end with '.gguf'"),
        )
    })?;
    let (prefix, total_str) = base.rsplit_once("-of-").ok_or_else(|| {
        cap_err(
            "cas_gguf_split",
            format!("split GGUF shard '{filename}' must match '<stem>-00001-of-000NN.gguf'"),
        )
    })?;
    if total_str.len() != 5 || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(cap_err(
            "cas_gguf_split",
            format!(
                "split GGUF shard '{filename}' total count '{total_str}' must be 5 ASCII digits"
            ),
        ));
    }
    let total = total_str.parse::<u32>().map_err(|e| {
        cap_err(
            "cas_gguf_split",
            format!("invalid split GGUF total count '{total_str}': {e}"),
        )
    })?;
    if total == 0 {
        return Err(cap_err(
            "cas_gguf_split",
            format!("split GGUF shard '{filename}' total count must be >= 1"),
        ));
    }

    let (stem, idx_str) = prefix.rsplit_once('-').ok_or_else(|| {
        cap_err(
            "cas_gguf_split",
            format!("split GGUF shard '{filename}' must match '<stem>-00001-of-000NN.gguf'"),
        )
    })?;
    validate_path_component(stem)?;
    if idx_str.len() != 5 || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(cap_err(
            "cas_gguf_split",
            format!("split GGUF shard '{filename}' index '{idx_str}' must be 5 ASCII digits"),
        ));
    }
    let index = idx_str.parse::<u32>().map_err(|e| {
        cap_err(
            "cas_gguf_split",
            format!("invalid split GGUF shard index '{idx_str}': {e}"),
        )
    })?;
    if index == 0 || index > total {
        return Err(cap_err(
            "cas_gguf_split",
            format!("split GGUF shard '{filename}' index {index} out of bounds for total {total}"),
        ));
    }

    Ok((stem.to_owned(), index, total))
}

struct OrderedGgufShard {
    index: u32,
    filename: String,
    path: PathBuf,
}

struct ValidatedGgufShardSet {
    stem: String,
    total_shards: u32,
    shards: Vec<OrderedGgufShard>,
}

fn validate_and_order_split_gguf_paths<P: AsRef<Path>>(
    shard_paths: &[P],
) -> Result<ValidatedGgufShardSet, K3Error> {
    if shard_paths.is_empty() {
        return Err(cap_err(
            "cas_gguf_split",
            "split GGUF shard list must not be empty",
        ));
    }

    let mut expected_stem: Option<String> = None;
    let mut expected_total: Option<u32> = None;
    let mut ordered: BTreeMap<u32, (String, PathBuf)> = BTreeMap::new();

    for path_ref in shard_paths {
        let path = path_ref.as_ref();
        let file_name = path.file_name().and_then(|s| s.to_str()).ok_or_else(|| {
            cap_err(
                "cas_gguf_split",
                format!(
                    "split GGUF shard path '{}' has invalid UTF-8 filename",
                    path.display()
                ),
            )
        })?;
        let (stem, index, total) = parse_split_gguf_filename(file_name)?;

        match &expected_stem {
            None => expected_stem = Some(stem),
            Some(prev) if prev != &stem => {
                return Err(cap_err(
                    "cas_gguf_split",
                    format!(
                        "split GGUF shard stem mismatch: expected '{prev}', found '{stem}' in '{file_name}'"
                    ),
                ));
            }
            Some(_) => {}
        }

        match expected_total {
            None => expected_total = Some(total),
            Some(prev) if prev != total => {
                return Err(cap_err(
                    "cas_gguf_split",
                    format!(
                        "split GGUF shard total mismatch: expected {prev}, found {total} in '{file_name}'"
                    ),
                ));
            }
            Some(_) => {}
        }

        if ordered
            .insert(index, (file_name.to_owned(), path.to_path_buf()))
            .is_some()
        {
            return Err(cap_err(
                "cas_gguf_split",
                format!("duplicate split GGUF shard index {index} ('{file_name}')"),
            ));
        }
    }

    let stem = expected_stem.unwrap_or_default();
    let total = expected_total.unwrap_or(0);
    for idx in 1..=total {
        if !ordered.contains_key(&idx) {
            return Err(cap_err(
                "cas_gguf_split",
                format!("missing split GGUF shard {idx:05}-of-{total:05} for stem '{stem}'"),
            ));
        }
    }
    if ordered.len() != total as usize {
        return Err(cap_err(
            "cas_gguf_split",
            format!(
                "split GGUF shard count mismatch for stem '{stem}': expected {total}, got {}",
                ordered.len()
            ),
        ));
    }

    let shards = ordered
        .into_iter()
        .map(|(index, (filename, path))| OrderedGgufShard {
            index,
            filename,
            path,
        })
        .collect();
    Ok(ValidatedGgufShardSet {
        stem,
        total_shards: total,
        shards,
    })
}

fn stream_stage_and_verify_shard(
    store: &ContentAddressedStore,
    scope: &str,
    shard_name: &str,
    source_path: &Path,
    expected_shard_digests: &BTreeMap<String, String>,
) -> Result<StagedShard, K3Error> {
    let mut src = File::open(source_path).map_err(|e| {
        cap_err(
            scope,
            format!(
                "failed to open shard '{shard_name}' at '{}': {e}",
                source_path.display()
            ),
        )
    })?;
    let (staging_path, mut staging_file) = store.create_staging_file()?;

    let mut buf = vec![0_u8; STREAM_COPY_BUF_BYTES];
    let mut hasher = Sha256::new();
    let mut size_bytes = 0_u64;

    loop {
        let read_len = match src.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) => {
                drop(staging_file);
                let _ = fs::remove_file(&staging_path);
                return Err(cap_err(
                    scope,
                    format!(
                        "failed to read shard '{shard_name}' at '{}': {e}",
                        source_path.display()
                    ),
                ));
            }
        };
        hasher.update(&buf[..read_len]);
        if let Err(e) = staging_file.write_all(&buf[..read_len]) {
            drop(staging_file);
            let _ = fs::remove_file(&staging_path);
            return Err(cap_err(
                scope,
                format!("failed to write staging file for shard '{shard_name}': {e}"),
            ));
        }
        size_bytes = size_bytes.saturating_add(read_len as u64);
    }

    if let Err(e) = staging_file.flush() {
        drop(staging_file);
        let _ = fs::remove_file(&staging_path);
        return Err(cap_err(
            scope,
            format!("failed to flush staging file for shard '{shard_name}': {e}"),
        ));
    }
    drop(staging_file);

    if size_bytes == 0 {
        let _ = fs::remove_file(&staging_path);
        return Err(cap_err(
            scope,
            format!("shard '{shard_name}' payload must not be empty"),
        ));
    }

    let computed = hasher.finalize_hex();
    if let Some(expected) = expected_shard_digests.get(shard_name) {
        let expected_norm = expected.trim().to_ascii_lowercase();
        if let Err(err) = validate_sha256_digest(&expected_norm) {
            let _ = fs::remove_file(&staging_path);
            return Err(err);
        }
        if computed != expected_norm {
            let _ = fs::remove_file(&staging_path);
            return Err(cap_err(
                scope,
                format!(
                    "shard '{shard_name}' SHA-256 mismatch: expected {expected_norm}, got {computed}"
                ),
            ));
        }
    }

    Ok(StagedShard {
        digest: computed,
        size_bytes,
        staging_path,
    })
}

fn rollback_promoted_ingestion(
    store: &ContentAddressedStore,
    manifest_digest: &str,
    manifest_saved: bool,
    created_refs: &[String],
    newly_promoted_digests: &[String],
    remaining_staging_paths: &[PathBuf],
) {
    let catalog = store.catalog();
    for ref_id in created_refs {
        let _ = catalog.remove_blob_reference(ref_id);
    }
    if manifest_saved {
        let _ = catalog.delete_manifest(manifest_digest);
    }
    let blobs_dir = store.blobs_dir();
    for digest in newly_promoted_digests {
        let _ = catalog.delete_blob(digest);
        let _ = fs::remove_file(blobs_dir.join(digest));
    }
    cleanup_paths(remaining_staging_paths);
    let _ = catalog.recalculate_ref_counts();
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn promote_staged_shards_and_pin(
    store: &ContentAddressedStore,
    scope: &str,
    architecture_id: &str,
    manifest_format: &str,
    manifest_digest: String,
    manifest_json: String,
    staged_shards: &[StagedShard],
    tensor_count: usize,
) -> Result<ShardedIngestionSummary, K3Error> {
    let blobs_dir = store.blobs_dir();
    let staging_paths: Vec<PathBuf> = staged_shards
        .iter()
        .map(|s| s.staging_path.clone())
        .collect();
    if let Err(e) = fs::create_dir_all(&blobs_dir) {
        cleanup_paths(&staging_paths);
        return Err(cap_err(
            scope,
            format!("failed to create blobs dir '{}': {e}", blobs_dir.display()),
        ));
    }

    let now = now_epoch_secs();
    let catalog = store.catalog();
    let mut newly_promoted_digests: Vec<String> = Vec::new();
    let mut promoted_set: BTreeSet<String> = BTreeSet::new();
    let mut unique_digests: BTreeMap<String, u64> = BTreeMap::new();
    let mut shard_digests = Vec::with_capacity(staged_shards.len());
    let mut total_shard_bytes = 0_u64;

    for shard in staged_shards {
        if let Err(err) = validate_sha256_digest(&shard.digest) {
            rollback_promoted_ingestion(
                store,
                &manifest_digest,
                false,
                &[],
                &newly_promoted_digests,
                &staging_paths,
            );
            return Err(err);
        }

        let dest = blobs_dir.join(&shard.digest);
        if dest.exists() {
            let _ = fs::remove_file(&shard.staging_path);
        } else {
            if let Err(e) = fs::rename(&shard.staging_path, &dest) {
                rollback_promoted_ingestion(
                    store,
                    &manifest_digest,
                    false,
                    &[],
                    &newly_promoted_digests,
                    &staging_paths,
                );
                return Err(cap_err(
                    scope,
                    format!("failed to promote shard blob '{}': {e}", shard.digest),
                ));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&dest, fs::Permissions::from_mode(0o444));
            }
            if promoted_set.insert(shard.digest.clone()) {
                newly_promoted_digests.push(shard.digest.clone());
            }
        }

        unique_digests
            .entry(shard.digest.clone())
            .or_insert(shard.size_bytes);
        shard_digests.push(shard.digest.clone());
        total_shard_bytes = total_shard_bytes.saturating_add(shard.size_bytes);
    }

    for (digest, size_bytes) in &unique_digests {
        let blob_record = ModelBlobRecord {
            digest: digest.clone(),
            size_bytes: *size_bytes,
            blob_type: "raw_weights".to_owned(),
            created_at: now,
            last_accessed_at: now,
            ref_count: 1,
        };
        if let Err(e) = catalog.save_blob(&blob_record) {
            rollback_promoted_ingestion(
                store,
                &manifest_digest,
                false,
                &[],
                &newly_promoted_digests,
                &staging_paths,
            );
            return Err(cap_err(scope, format!("save_blob failed: {e}")));
        }
    }

    let manifest_record = ModelManifestRecord {
        manifest_digest: manifest_digest.clone(),
        weight_digest: shard_digests[0].clone(),
        format: manifest_format.to_owned(),
        architecture_id: architecture_id.to_owned(),
        recipe_version: "1.0.0".to_owned(),
        quantization: "mixed".to_owned(),
        context_length: 0,
        license: None,
        origin: None,
        manifest_json,
        created_at: now,
    };
    if let Err(e) = catalog.save_manifest(&manifest_record) {
        rollback_promoted_ingestion(
            store,
            &manifest_digest,
            false,
            &[],
            &newly_promoted_digests,
            &staging_paths,
        );
        return Err(cap_err(scope, format!("save_manifest failed: {e}")));
    }

    let mut created_refs: Vec<String> = Vec::with_capacity(unique_digests.len());
    for digest in unique_digests.keys() {
        let ref_id = make_pin_ref_id("shard", &manifest_digest, digest);
        let rec = BlobReferenceRecord {
            ref_id: ref_id.clone(),
            blob_digest: digest.clone(),
            ref_type: "shard".to_owned(),
            ref_source: manifest_digest.clone(),
            created_at: now,
        };
        if let Err(e) = catalog.add_blob_reference(&rec) {
            rollback_promoted_ingestion(
                store,
                &manifest_digest,
                true,
                &created_refs,
                &newly_promoted_digests,
                &staging_paths,
            );
            return Err(cap_err(
                scope,
                format!("failed to pin shard '{digest}': {e}"),
            ));
        }
        created_refs.push(ref_id);
    }

    let _ = catalog.recalculate_ref_counts();
    cleanup_paths(&staging_paths);

    Ok(ShardedIngestionSummary {
        manifest_digest,
        shard_digests,
        total_shard_bytes,
        tensor_count,
    })
}

/// Validates and ingests a contiguous set of split `GGUF` shard files
/// (`<stem>-00001-of-000NN.gguf` .. `<stem>-000NN-of-000NN.gguf`) using streaming SHA-256
/// verification without buffering whole shards in memory.
///
/// All shards are streamed into staging and verified before any blob is promoted or pinned.
/// On any failure, newly staged files and any partially promoted artifacts are rolled back.
///
/// # Errors
/// Returns [`K3Error`] on invalid shard filenames, stem/total mismatches, gaps or duplicates,
/// empty or missing files, SHA-256 mismatches, or catalog/filesystem errors.
pub fn ingest_split_gguf_shards<P: AsRef<Path>>(
    store: &ContentAddressedStore,
    architecture_id: &str,
    shard_paths: &[P],
    expected_shard_digests: &BTreeMap<String, String>,
) -> Result<ShardedIngestionSummary, K3Error> {
    let shard_set = validate_and_order_split_gguf_paths(shard_paths)?;

    let mut staged_shards = Vec::with_capacity(shard_set.shards.len());
    let mut staged_paths = Vec::with_capacity(shard_set.shards.len());
    let mut manifest_shards = Vec::with_capacity(shard_set.shards.len());
    let mut total_shard_bytes = 0_u64;

    for shard in &shard_set.shards {
        match stream_stage_and_verify_shard(
            store,
            "cas_gguf_split",
            &shard.filename,
            &shard.path,
            expected_shard_digests,
        ) {
            Ok(staged) => {
                total_shard_bytes = total_shard_bytes.saturating_add(staged.size_bytes);
                manifest_shards.push(SplitGgufManifestShard {
                    index: shard.index,
                    filename: shard.filename.clone(),
                    digest: staged.digest.clone(),
                    size_bytes: staged.size_bytes,
                });
                staged_paths.push(staged.staging_path.clone());
                staged_shards.push(staged);
            }
            Err(err) => {
                cleanup_paths(&staged_paths);
                return Err(err);
            }
        }
    }

    let manifest = SplitGgufManifest {
        stem: shard_set.stem,
        shard_count: shard_set.total_shards,
        total_shard_bytes,
        shards: manifest_shards,
    };
    let manifest_json = serde_json::to_string(&manifest).map_err(|e| {
        cleanup_paths(&staged_paths);
        cap_err(
            "cas_gguf_split",
            format!("failed to serialize split GGUF manifest: {e}"),
        )
    })?;
    let manifest_digest = Sha256::digest(manifest_json.as_bytes());

    promote_staged_shards_and_pin(
        store,
        "cas_gguf_split",
        architecture_id,
        "gguf_split",
        manifest_digest,
        manifest_json,
        &staged_shards,
        0,
    )
}

/// Validates and ingests a multi-shard `SafeTensors` index by streaming each shard from disk
/// through staging and SHA-256 verification without whole-shard `Vec<u8>` allocations.
///
/// Reuses [`ShardedSafeTensorsIndex`] parsing and validation, atomically promotes verified
/// blobs, records transitive `shard` GC pin references, and rolls back on failure.
///
/// # Errors
/// Returns [`K3Error`] on oversized/malformed index JSON, invalid shard filenames, missing
/// shards, empty files, SHA-256 mismatches, or catalog/filesystem errors.
pub fn ingest_sharded_safetensors_files<F>(
    store: &ContentAddressedStore,
    architecture_id: &str,
    index_bytes: &[u8],
    expected_shard_digests: &BTreeMap<String, String>,
    mut resolve_shard_path: F,
) -> Result<ShardedIngestionSummary, K3Error>
where
    F: FnMut(&str) -> Result<PathBuf, K3Error>,
{
    if index_bytes.len() > MAX_SHARD_INDEX_JSON_BYTES {
        return Err(cap_err(
            "cas_sharded_index",
            format!(
                "shard index JSON ({} bytes) exceeds limit ({MAX_SHARD_INDEX_JSON_BYTES})",
                index_bytes.len()
            ),
        ));
    }

    let index = ShardedSafeTensorsIndex::from_json_bytes(index_bytes)?;
    let shard_names = index.shards().to_vec();
    if shard_names.is_empty() {
        return Err(cap_err(
            "cas_sharded_index",
            "sharded SafeTensors index lists zero shard files",
        ));
    }

    let mut staged_shards = Vec::with_capacity(shard_names.len());
    let mut staged_paths = Vec::with_capacity(shard_names.len());

    for shard_name in &shard_names {
        if let Err(err) = validate_path_component(shard_name) {
            cleanup_paths(&staged_paths);
            return Err(err);
        }
        let shard_path = match resolve_shard_path(shard_name) {
            Ok(p) => p,
            Err(err) => {
                cleanup_paths(&staged_paths);
                return Err(err);
            }
        };
        match stream_stage_and_verify_shard(
            store,
            "cas_sharded_index",
            shard_name,
            &shard_path,
            expected_shard_digests,
        ) {
            Ok(staged) => {
                staged_paths.push(staged.staging_path.clone());
                staged_shards.push(staged);
            }
            Err(err) => {
                cleanup_paths(&staged_paths);
                return Err(err);
            }
        }
    }

    let manifest_digest = Sha256::digest(index_bytes);
    let manifest_json = String::from_utf8_lossy(index_bytes).into_owned();

    promote_staged_shards_and_pin(
        store,
        "cas_sharded_index",
        architecture_id,
        "safetensors_sharded",
        manifest_digest,
        manifest_json,
        &staged_shards,
        index.weight_map().len(),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::persistence::DuckDbPersistenceStore;
    use crate::store::StorageGarbageCollector;

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    fn make_temp_dir(prefix: &str) -> PathBuf {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "jero_pipeline_{prefix}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn open_test_store(root: &Path) -> Arc<ContentAddressedStore> {
        let catalog = Arc::new(DuckDbPersistenceStore::open_in_memory().expect("duckdb"));
        Arc::new(ContentAddressedStore::open(root, catalog).expect("open store"))
    }

    #[test]
    fn test_parse_split_gguf_filename_validation() {
        assert_eq!(
            parse_split_gguf_filename("model-q4-00001-of-00003.gguf").unwrap(),
            ("model-q4".to_owned(), 1, 3)
        );
        assert_eq!(
            parse_split_gguf_filename("alpha-00012-of-00012.gguf").unwrap(),
            ("alpha".to_owned(), 12, 12)
        );

        for invalid in [
            "model.gguf",
            "model-0001-of-00002.gguf",
            "model-00001-of-0002.gguf",
            "model-00000-of-00002.gguf",
            "model-00003-of-00002.gguf",
            "model-00001-of-00000.gguf",
            "model-00001-of-00002.safetensors",
            "../model-00001-of-00002.gguf",
            "-lead-00001-of-00002.gguf",
            "-00001-of-00002.gguf",
        ] {
            assert!(
                parse_split_gguf_filename(invalid).is_err(),
                "expected rejection for '{invalid}'"
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_ingest_split_gguf_shards_valid_and_gc_pinning() {
        let tmp = make_temp_dir("gguf_valid");
        let src_dir = tmp.join("src");
        fs::create_dir_all(&src_dir).expect("src dir");
        let store = open_test_store(&tmp.join("store"));

        // Payload larger than STREAM_COPY_BUF_BYTES to exercise multi-chunk streaming
        let s1_bytes: Vec<u8> = (0..(STREAM_COPY_BUF_BYTES + 123))
            .map(|i| u8::try_from(i % 251).expect("fits u8"))
            .collect();
        let s2_bytes = b"gguf-shard-two-payload".to_vec();
        let s1_path = src_dir.join("llama-00001-of-00002.gguf");
        let s2_path = src_dir.join("llama-00002-of-00002.gguf");
        fs::write(&s1_path, &s1_bytes).expect("write s1");
        fs::write(&s2_path, &s2_bytes).expect("write s2");

        let mut expected = BTreeMap::new();
        expected.insert(
            "llama-00001-of-00002.gguf".to_owned(),
            Sha256::digest(&s1_bytes),
        );
        expected.insert(
            "llama-00002-of-00002.gguf".to_owned(),
            Sha256::digest(&s2_bytes),
        );

        // Pass out of order to verify sorting 1..=N
        let summary = ingest_split_gguf_shards(&store, "llama", &[&s2_path, &s1_path], &expected)
            .expect("ingest split gguf");
        assert_eq!(
            summary.shard_digests,
            vec![Sha256::digest(&s1_bytes), Sha256::digest(&s2_bytes)]
        );
        assert_eq!(
            summary.total_shard_bytes,
            (s1_bytes.len() + s2_bytes.len()) as u64
        );
        assert_eq!(summary.tensor_count, 0);

        let gc = StorageGarbageCollector::new(Arc::clone(&store));
        let pinned_report = gc.run_gc(false).expect("gc while pinned");
        assert_eq!(pinned_report.reclaimed_blobs, Vec::<String>::new());

        unpin_pipeline_manifest(&store, &summary.manifest_digest).expect("unpin gguf");
        let reclaimed = gc.run_gc(false).expect("gc after unpin");
        assert_eq!(reclaimed.reclaimed_blobs.len(), 2);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_ingest_split_gguf_shards_gap_digest_mismatch_and_rollback() {
        let tmp = make_temp_dir("gguf_errors");
        let src_dir = tmp.join("src");
        fs::create_dir_all(&src_dir).expect("src dir");
        let store_root = tmp.join("store");
        let store = open_test_store(&store_root);

        let s1_path = src_dir.join("qwen-00001-of-00003.gguf");
        let s3_path = src_dir.join("qwen-00003-of-00003.gguf");
        fs::write(&s1_path, b"shard-one").expect("write s1");
        fs::write(&s3_path, b"shard-three").expect("write s3");

        // Gap in contiguous 1..=3 sequence
        let err_gap =
            ingest_split_gguf_shards(&store, "qwen", &[&s1_path, &s3_path], &BTreeMap::new())
                .unwrap_err();
        assert!(err_gap.to_string().contains("00002-of-00003"));
        assert_eq!(store.catalog().list_blobs().unwrap(), Vec::new());

        // Digest mismatch on shard 2 must roll back shard 1 staging file and promote nothing
        let p1 = src_dir.join("mix-00001-of-00002.gguf");
        let p2 = src_dir.join("mix-00002-of-00002.gguf");
        fs::write(&p1, b"valid-shard-one").expect("write p1");
        fs::write(&p2, b"corrupted-shard-two").expect("write p2");

        let mut expected = BTreeMap::new();
        expected.insert(
            "mix-00001-of-00002.gguf".to_owned(),
            Sha256::digest(b"valid-shard-one"),
        );
        expected.insert("mix-00002-of-00002.gguf".to_owned(), "0".repeat(64));

        let err_digest =
            ingest_split_gguf_shards(&store, "mix", &[&p1, &p2], &expected).unwrap_err();
        assert!(err_digest.to_string().contains("SHA-256 mismatch"));
        assert_eq!(store.catalog().list_blobs().unwrap(), Vec::new());
        assert_eq!(store.catalog().list_manifests().unwrap(), Vec::new());
        let staging_left = fs::read_dir(store.staging_dir()).map_or(0, Iterator::count);
        assert_eq!(staging_left, 0);

        // Verify no blob files were written on rollback
        let blob_files = fs::read_dir(store.blobs_dir()).map_or(0, Iterator::count);
        assert_eq!(blob_files, 0);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_ingest_sharded_safetensors_files_streaming_and_rollback() {
        let tmp = make_temp_dir("st_files");
        let src_dir = tmp.join("src");
        fs::create_dir_all(&src_dir).expect("src dir");
        let store = open_test_store(&tmp.join("store"));

        let s1: Vec<u8> = (0..(STREAM_COPY_BUF_BYTES + 37))
            .map(|i| u8::try_from((i * 7) % 253).expect("fits u8"))
            .collect();
        let s2 = b"safetensors-shard-two".to_vec();
        fs::write(src_dir.join("model-00001-of-00002.safetensors"), &s1).expect("write s1");
        fs::write(src_dir.join("model-00002-of-00002.safetensors"), &s2).expect("write s2");

        let index_json = serde_json::json!({
            "metadata": { "total_size": s1.len() + s2.len() },
            "weight_map": {
                "layer.0.weight": "model-00001-of-00002.safetensors",
                "layer.1.weight": "model-00002-of-00002.safetensors"
            }
        })
        .to_string();

        let mut expected = BTreeMap::new();
        expected.insert(
            "model-00001-of-00002.safetensors".to_owned(),
            Sha256::digest(&s1),
        );
        expected.insert(
            "model-00002-of-00002.safetensors".to_owned(),
            Sha256::digest(&s2),
        );

        let summary = ingest_sharded_safetensors_files(
            &store,
            "flux",
            index_json.as_bytes(),
            &expected,
            |name| Ok(src_dir.join(name)),
        )
        .expect("ingest sharded safetensors files");
        assert_eq!(summary.shard_digests.len(), 2);
        assert_eq!(summary.total_shard_bytes, (s1.len() + s2.len()) as u64);
        assert_eq!(summary.tensor_count, 2);

        let gc = StorageGarbageCollector::new(Arc::clone(&store));
        assert_eq!(
            gc.run_gc(false).expect("gc pinned").reclaimed_blobs,
            Vec::<String>::new()
        );
        unpin_pipeline_manifest(&store, &summary.manifest_digest).expect("unpin");
        assert_eq!(
            gc.run_gc(false).expect("gc unpinned").reclaimed_blobs.len(),
            2
        );

        // Path traversal shard name in index must fail closed
        let traversal_index = serde_json::json!({
            "metadata": { "total_size": 10 },
            "weight_map": {
                "bad": "../escape-00001-of-00001.safetensors"
            }
        })
        .to_string();
        assert!(
            ingest_sharded_safetensors_files(
                &store,
                "flux",
                traversal_index.as_bytes(),
                &BTreeMap::new(),
                |name| Ok(src_dir.join(name)),
            )
            .is_err()
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}

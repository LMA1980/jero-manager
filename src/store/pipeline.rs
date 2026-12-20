//! Multi-shard `SafeTensors` index and composite [`PipelineManifest`] CAS ingestion,
//! atomic digest pinning for `jero-manager-gc`, and orphaned staging partial cleanup (`#168`).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use jero_core::{K3Error, PipelineFootprint, PipelineManifest, ShardedSafeTensorsIndex};
use serde::{Deserialize, Serialize};

use super::cas::{ContentAddressedStore, validate_sha256_digest};
use super::sha256::Sha256;
use crate::persistence::{BlobReferenceRecord, ModelBlobRecord, ModelManifestRecord};

/// Maximum permitted serialized size for a sharded `SafeTensors` index JSON document (`16 MiB`).
pub const MAX_SHARD_INDEX_JSON_BYTES: usize = 16 * 1024 * 1024;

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
    expected_shard_digests: &std::collections::BTreeMap<String, String>,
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

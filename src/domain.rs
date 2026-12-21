//! Cgroup v2 leaf domain placement and OS thread/process affinity fallback.
//!
//! Enforces control-plane (`.../control`) and compute worker (`.../engines/<model>`)
//! isolation domains via cgroup v2 `cpuset.cpus` with automatic fallback to OS
//! thread/process affinity (`sched_setaffinity`) per ADR-007, ADR-008, ADR-041,
//! `specs/runtime/isolation.md`, and Issue #70.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use jero_core::K3Error;
use jero_core::affinity::{
    A100_CLUSTER_MASK, DEFAULT_X100_COMPUTE_CAP_MASK, ResolvedControlCapacity, SOC_CLUSTER_MASK,
};
pub use jero_core::profile::TuningProfile;

use crate::error::ManagerError;
use crate::supervisor::WorkerPlacement;

/// Validates optional Dory recurrent loop and KV cache mode overrides on a [`TuningProfile`].
///
/// # Errors
///
/// Returns [`ManagerError`] if `recurrent_loops` is outside `1..=4` or `recurrent_kv_cache_mode`
/// is neither `"per_loop"` nor `"last_loop"`.
pub fn validate_tuning_profile_dory_overrides(profile: &TuningProfile) -> Result<(), ManagerError> {
    profile
        .validate_dory_overrides()
        .map_err(ManagerError::from)
}

// ============================================================================
// Canonical cpuset.cpus list syntax formatter and parser
// ============================================================================

/// Converts a 64-bit physical core bitmask into canonical Linux `cpuset.cpus` list syntax.
///
/// Formats contiguous runs of 2 or more cores as ranges (`start-end`), isolated cores
/// as individual numbers (`core`), and disjoint runs as comma-separated entries
/// (e.g. `0-5`, `6-7`, `8-15`, `0-2,6-7`).
///
/// # Errors
///
/// Returns [`ManagerError::Affinity`] if `mask == 0` or if `mask` specifies cores outside
/// the 16-core `SoC` topology (`0xFFFF`).
pub fn format_cpuset_list(mask: u64) -> Result<String, ManagerError> {
    if mask == 0 {
        return Err(ManagerError::Affinity(K3Error::AffinityError {
            requested_mask: 0,
            requested_threads: 0,
            reason: "core bitmask cannot be zero".to_string(),
        }));
    }
    if (mask & !SOC_CLUSTER_MASK) != 0 {
        return Err(ManagerError::Affinity(K3Error::AffinityError {
            requested_mask: mask,
            requested_threads: mask.count_ones() as usize,
            reason: format!(
                "core bitmask 0x{mask:04X} specifies cores outside valid 16-core SoC mask 0x{SOC_CLUSTER_MASK:04X}"
            ),
        }));
    }

    let cores: Vec<usize> = (0..16).filter(|&i| (mask & (1 << i)) != 0).collect();
    let mut ranges: Vec<String> = Vec::new();
    let mut i = 0;
    while i < cores.len() {
        let start = cores[i];
        let mut end = start;
        while i + 1 < cores.len() && cores[i + 1] == end + 1 {
            end = cores[i + 1];
            i += 1;
        }
        if start == end {
            ranges.push(format!("{start}"));
        } else {
            ranges.push(format!("{start}-{end}"));
        }
        i += 1;
    }

    Ok(ranges.join(","))
}

/// Parses canonical Linux `cpuset.cpus` list syntax into a 64-bit physical core bitmask.
///
/// Accepts comma-separated single core IDs (e.g. `5`) and ranges (e.g. `0-5`, `8-15`).
///
/// # Errors
///
/// Returns [`ManagerError::Affinity`] if the syntax is malformed, contains empty tokens,
/// specifies cores `>= 16`, defines an inverted range (`start > end`), or results in a zero mask.
#[allow(clippy::too_many_lines)]
pub fn parse_cpuset_list(s: &str) -> Result<u64, ManagerError> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(ManagerError::Affinity(K3Error::AffinityError {
            requested_mask: 0,
            requested_threads: 0,
            reason: "cpuset string cannot be empty".to_string(),
        }));
    }

    let mut mask = 0_u64;
    for token in trimmed.split(',') {
        let t = token.trim();
        if t.is_empty() {
            return Err(ManagerError::Affinity(K3Error::AffinityError {
                requested_mask: 0,
                requested_threads: 0,
                reason: format!("malformed cpuset string '{trimmed}': empty entry between commas"),
            }));
        }

        if let Some((start_str, end_str)) = t.split_once('-') {
            let s_trimmed = start_str.trim();
            let e_trimmed = end_str.trim();
            if s_trimmed.is_empty()
                || !s_trimmed.chars().all(|c| c.is_ascii_digit())
                || e_trimmed.is_empty()
                || !e_trimmed.chars().all(|c| c.is_ascii_digit())
            {
                return Err(ManagerError::Affinity(K3Error::AffinityError {
                    requested_mask: 0,
                    requested_threads: 0,
                    reason: format!("invalid range format '{t}' in cpuset '{trimmed}'"),
                }));
            }

            let start: usize = s_trimmed.parse().map_err(|e| {
                ManagerError::Affinity(K3Error::AffinityError {
                    requested_mask: 0,
                    requested_threads: 0,
                    reason: format!("invalid range start '{start_str}' in cpuset '{trimmed}': {e}"),
                })
            })?;
            let end: usize = e_trimmed.parse().map_err(|e| {
                ManagerError::Affinity(K3Error::AffinityError {
                    requested_mask: 0,
                    requested_threads: 0,
                    reason: format!("invalid range end '{end_str}' in cpuset '{trimmed}': {e}"),
                })
            })?;

            if start > end {
                return Err(ManagerError::Affinity(K3Error::AffinityError {
                    requested_mask: 0,
                    requested_threads: 0,
                    reason: format!(
                        "inverted cpuset range '{t}' in '{trimmed}': start {start} > end {end}"
                    ),
                }));
            }
            if end >= 16 {
                return Err(ManagerError::Affinity(K3Error::AffinityError {
                    requested_mask: 0,
                    requested_threads: 0,
                    reason: format!(
                        "cpuset core {end} in range '{t}' exceeds 16-core SoC boundary (0..15)"
                    ),
                }));
            }

            for core in start..=end {
                mask |= 1 << core;
            }
        } else {
            if !t.chars().all(|c| c.is_ascii_digit()) {
                return Err(ManagerError::Affinity(K3Error::AffinityError {
                    requested_mask: 0,
                    requested_threads: 0,
                    reason: format!(
                        "invalid core '{t}' in cpuset '{trimmed}': non-digit characters"
                    ),
                }));
            }

            let core: usize = t.parse().map_err(|e| {
                ManagerError::Affinity(K3Error::AffinityError {
                    requested_mask: 0,
                    requested_threads: 0,
                    reason: format!("invalid core '{t}' in cpuset '{trimmed}': {e}"),
                })
            })?;

            if core >= 16 {
                return Err(ManagerError::Affinity(K3Error::AffinityError {
                    requested_mask: 0,
                    requested_threads: 0,
                    reason: format!("cpuset core {core} exceeds 16-core SoC boundary (0..15)"),
                }));
            }
            mask |= 1 << core;
        }
    }

    if mask == 0 {
        return Err(ManagerError::Affinity(K3Error::AffinityError {
            requested_mask: 0,
            requested_threads: 0,
            reason: "parsed cpuset resulted in zero mask".to_string(),
        }));
    }

    Ok(mask)
}

/// Resolves the effective compute core bitmask for a [`WorkerPlacement`].
///
/// Parses hex (`0x...`), decimal, or cpuset list syntax if specified in `placement.affinity`,
/// or applies default cluster compute masks:
/// - Cluster `"x100"`: [`DEFAULT_X100_COMPUTE_CAP_MASK`] (`0x003F`, cores 0–5)
/// - Cluster `"a100"`: [`A100_CLUSTER_MASK`] (`0xFF00`, cores 8–15)
///
/// # Errors
///
/// Returns [`ManagerError::WorkerSpawn`] if affinity string cannot be parsed,
/// or [`ManagerError::Affinity`] if the resolved mask is zero or out of bounds.
pub fn resolve_worker_compute_mask(placement: &WorkerPlacement) -> Result<u64, ManagerError> {
    if let Some(ref aff_str) = placement.affinity {
        let trimmed = aff_str.trim();
        if trimmed.is_empty() {
            return Err(ManagerError::WorkerSpawn(format!(
                "invalid integer affinity '{aff_str}': empty string"
            )));
        }
        if trimmed.starts_with('-') {
            return Err(ManagerError::WorkerSpawn(format!(
                "invalid integer affinity '{aff_str}': parse error"
            )));
        }

        let mask = if let Some(hex_str) = trimmed
            .strip_prefix("0x")
            .or_else(|| trimmed.strip_prefix("0X"))
        {
            u64::from_str_radix(hex_str, 16).map_err(|e| {
                ManagerError::WorkerSpawn(format!("invalid hex affinity '{aff_str}': {e}"))
            })?
        } else if trimmed.contains('-') || trimmed.contains(',') {
            if let Ok(val) = parse_cpuset_list(trimmed) {
                val
            } else {
                return Err(ManagerError::WorkerSpawn(format!(
                    "invalid integer affinity '{aff_str}': parse error"
                )));
            }
        } else if let Ok(val) = trimmed.parse::<u64>() {
            if placement.cluster.eq_ignore_ascii_case("a100") && (8..=15).contains(&val) {
                1_u64 << val
            } else {
                val
            }
        } else if let Ok(val) = parse_cpuset_list(trimmed) {
            val
        } else {
            return Err(ManagerError::WorkerSpawn(format!(
                "invalid integer affinity '{aff_str}': parse error"
            )));
        };

        if mask == 0 {
            return Err(ManagerError::Affinity(K3Error::AffinityError {
                requested_mask: 0,
                requested_threads: 0,
                reason: "worker compute affinity mask cannot be zero".to_string(),
            }));
        }
        if (mask & !SOC_CLUSTER_MASK) != 0 {
            return Err(ManagerError::Affinity(K3Error::AffinityError {
                requested_mask: mask,
                requested_threads: mask.count_ones() as usize,
                reason: format!(
                    "worker compute affinity 0x{mask:04X} specifies cores outside 16-core SoC mask 0x{SOC_CLUSTER_MASK:04X}"
                ),
            }));
        }
        Ok(mask)
    } else if placement.cluster.eq_ignore_ascii_case("a100") {
        Ok(A100_CLUSTER_MASK)
    } else {
        Ok(DEFAULT_X100_COMPUTE_CAP_MASK)
    }
}

/// Validates that a model identifier is safe for cgroup leaf directory naming.
///
/// # Errors
/// Returns [`ManagerError::WorkerSpawn`] if `model_id` is empty, whitespace-only,
/// contains leading/trailing whitespace, path separators (`/`, `\`), control characters, null bytes,
/// or directory traversal (`..`, `.`).
pub fn validate_model_id(model_id: &str) -> Result<(), ManagerError> {
    let trimmed = model_id.trim();
    if trimmed.is_empty() {
        return Err(ManagerError::WorkerSpawn(
            "model_id cannot be empty".to_string(),
        ));
    }
    if model_id != trimmed {
        return Err(ManagerError::WorkerSpawn(format!(
            "invalid model_id '{model_id}': cannot contain leading or trailing whitespace"
        )));
    }
    if trimmed == "."
        || trimmed == ".."
        || trimmed.starts_with('.')
        || trimmed.starts_with("cgroup.")
        || trimmed.starts_with("cpuset.")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
        || trimmed.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return Err(ManagerError::WorkerSpawn(format!(
            "invalid model_id '{model_id}': cannot contain path separators, whitespace, control characters, cgroup interface prefixes, or traversal components"
        )));
    }
    Ok(())
}

// ============================================================================
// Placement Outcome Types
// ============================================================================

/// Mode and details under which domain isolation was enforced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DomainPlacementMode {
    /// Enforced via cgroup v2 cpuset and proc/thread migration.
    CgroupV2 {
        /// Leaf cgroup path (e.g. `/sys/fs/cgroup/k3.slice/control` or `.../engines/<model>`).
        cgroup_path: PathBuf,
        /// Canonical cpuset list string applied (e.g. `"6-7"` or `"0-5"`).
        cpuset: String,
    },
    /// Enforced via OS thread/process affinity (`sched_setaffinity`).
    OsAffinityFallback {
        /// Core bitmask applied via OS affinity.
        mask: u64,
        /// Diagnostic reason why cgroup v2 placement fell back to OS affinity.
        reason: String,
    },
}

impl DomainPlacementMode {
    /// Returns `true` if isolation was enforced via cgroup v2.
    #[must_use]
    pub const fn is_cgroup_v2(&self) -> bool {
        matches!(self, Self::CgroupV2 { .. })
    }

    /// Returns `true` if isolation was enforced via OS thread/process affinity fallback.
    #[must_use]
    pub const fn is_os_affinity_fallback(&self) -> bool {
        matches!(self, Self::OsAffinityFallback { .. })
    }
}

/// Structured outcome of an isolation domain placement operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementOutcome {
    /// Target process ID or thread ID that was placed.
    pub target_id: u32,
    /// Placement mode and diagnostics.
    pub mode: DomainPlacementMode,
}

// ============================================================================
// Mockable Cgroup Filesystem Backend Abstraction
// ============================================================================

/// Filesystem backend interface for cgroup v2 hierarchy operations.
pub trait CgroupFs: Send + Sync + fmt::Debug {
    /// Creates directory and parent directories.
    ///
    /// # Errors
    /// Returns [`io::Error`] on failure.
    fn create_dir_all(&self, path: &Path) -> io::Result<()>;

    /// Removes an empty cgroup directory.
    ///
    /// # Errors
    /// Returns [`io::Error`] on failure.
    fn remove_dir(&self, path: &Path) -> io::Result<()>;

    /// Writes byte contents to file.
    ///
    /// # Errors
    /// Returns [`io::Error`] on failure.
    fn write(&self, path: &Path, contents: &[u8]) -> io::Result<()>;

    /// Reads file content into a string.
    ///
    /// # Errors
    /// Returns [`io::Error`] on failure.
    fn read_to_string(&self, path: &Path) -> io::Result<String>;

    /// Returns `true` if path exists.
    fn exists(&self, path: &Path) -> bool;
}

/// Standard host filesystem implementation using `std::fs`.
#[derive(Debug, Default, Clone, Copy)]
pub struct RealCgroupFs;

impl CgroupFs for RealCgroupFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        std::fs::create_dir_all(path)
    }

    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        std::fs::remove_dir(path)
    }

    fn write(&self, path: &Path, contents: &[u8]) -> io::Result<()> {
        std::fs::write(path, contents)
    }

    fn read_to_string(&self, path: &Path) -> io::Result<String> {
        std::fs::read_to_string(path)
    }

    fn exists(&self, path: &Path) -> bool {
        path.exists()
    }
}

/// In-memory mock cgroup filesystem backend for deterministic error injection and verification.
#[derive(Debug, Default)]
pub struct MockCgroupFs {
    files: Mutex<HashMap<PathBuf, Vec<u8>>>,
    write_history: Mutex<Vec<(PathBuf, Vec<u8>)>>,
    created_dirs: Mutex<HashSet<PathBuf>>,
    removed_dirs: Mutex<Vec<PathBuf>>,
    error_injections: Mutex<HashMap<PathBuf, io::ErrorKind>>,
    strict_hierarchy: AtomicBool,
    internal_procs: Mutex<HashSet<PathBuf>>,
}

#[allow(clippy::missing_panics_doc)]
impl MockCgroupFs {
    /// Creates a new empty [`MockCgroupFs`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            files: Mutex::new(HashMap::new()),
            write_history: Mutex::new(Vec::new()),
            created_dirs: Mutex::new(HashSet::new()),
            removed_dirs: Mutex::new(Vec::new()),
            error_injections: Mutex::new(HashMap::new()),
            strict_hierarchy: AtomicBool::new(false),
            internal_procs: Mutex::new(HashSet::new()),
        }
    }

    /// Creates a [`MockCgroupFs`] enforcing Linux cgroup v2 controller inheritance,
    /// no-internal-processes (`EBUSY`), and non-empty leaf removal semantics.
    #[must_use]
    pub fn new_strict() -> Self {
        let fs = Self::new();
        fs.strict_hierarchy.store(true, Ordering::Release);
        fs
    }

    /// Enables or disables strict cgroup v2 hierarchy validation.
    pub fn set_strict_hierarchy(&self, strict: bool) {
        self.strict_hierarchy.store(strict, Ordering::Release);
    }

    /// Seeds `dir/cgroup.controllers` (and registers `dir` as existing).
    pub fn set_controllers(&self, dir: impl Into<PathBuf>, controllers: &str) {
        let dir_path = dir.into();
        let mut dirs = self.created_dirs.lock().expect("lock dirs");
        for ancestor in dir_path.ancestors() {
            dirs.insert(ancestor.to_path_buf());
        }
        drop(dirs);
        self.files.lock().expect("lock files").insert(
            dir_path.join("cgroup.controllers"),
            format!("{}\n", controllers.trim()).into_bytes(),
        );
    }

    /// Seeds `dir/cgroup.subtree_control` (and registers `dir` as existing).
    pub fn set_subtree_control(&self, dir: impl Into<PathBuf>, controllers: &str) {
        let dir_path = dir.into();
        let mut dirs = self.created_dirs.lock().expect("lock dirs");
        for ancestor in dir_path.ancestors() {
            dirs.insert(ancestor.to_path_buf());
        }
        drop(dirs);
        let value = if controllers.trim().is_empty() {
            String::new()
        } else {
            format!("{}\n", controllers.trim())
        };
        self.files
            .lock()
            .expect("lock files")
            .insert(dir_path.join("cgroup.subtree_control"), value.into_bytes());
    }

    /// Marks whether `dir` currently holds live processes in `cgroup.procs`.
    pub fn set_has_internal_procs(&self, dir: impl Into<PathBuf>, has_procs: bool) {
        let mut procs = self.internal_procs.lock().expect("lock internal_procs");
        if has_procs {
            procs.insert(dir.into());
        } else {
            procs.remove(&dir.into());
        }
    }

    /// Returns `true` if `dir` is currently tracked as holding live processes.
    #[must_use]
    pub fn has_internal_procs(&self, dir: impl AsRef<Path>) -> bool {
        self.internal_procs
            .lock()
            .expect("lock internal_procs")
            .contains(dir.as_ref())
    }

    /// Returns the sequence of removed directories in invocation order.
    #[must_use]
    pub fn removed_dirs(&self) -> Vec<PathBuf> {
        self.removed_dirs.lock().expect("lock removed_dirs").clone()
    }

    /// Injects a simulated I/O error kind for operations on `path`.
    pub fn inject_error(&self, path: impl Into<PathBuf>, kind: io::ErrorKind) {
        self.error_injections
            .lock()
            .expect("lock error_injections")
            .insert(path.into(), kind);
    }

    /// Clears any injected error for `path`.
    pub fn clear_error(&self, path: impl Into<PathBuf>) {
        self.error_injections
            .lock()
            .expect("lock error_injections")
            .remove(&path.into());
    }

    /// Returns the string content written to `path`, if any.
    #[must_use]
    pub fn written_file(&self, path: impl AsRef<Path>) -> Option<String> {
        self.files
            .lock()
            .expect("lock files")
            .get(path.as_ref())
            .and_then(|bytes| String::from_utf8(bytes.clone()).ok())
    }

    /// Returns the write history as `(path, contents)` pairs in invocation order.
    #[must_use]
    pub fn write_history(&self) -> Vec<(PathBuf, Vec<u8>)> {
        self.write_history.lock().expect("lock history").clone()
    }

    /// Returns the sequence of written file paths in invocation order.
    #[must_use]
    pub fn written_paths(&self) -> Vec<PathBuf> {
        self.write_history
            .lock()
            .expect("lock history")
            .iter()
            .map(|(p, _)| p.clone())
            .collect()
    }

    /// Returns `true` if `path` was created as a directory.
    #[must_use]
    pub fn is_dir_created(&self, path: impl AsRef<Path>) -> bool {
        self.created_dirs
            .lock()
            .expect("lock dirs")
            .contains(path.as_ref())
    }

    /// Returns snapshot of all written files.
    #[must_use]
    pub fn files(&self) -> HashMap<PathBuf, Vec<u8>> {
        self.files.lock().expect("lock files").clone()
    }

    /// Returns snapshot of all created directories.
    #[must_use]
    pub fn created_dirs(&self) -> HashSet<PathBuf> {
        self.created_dirs.lock().expect("lock dirs").clone()
    }

    fn check_error(&self, path: &Path) -> io::Result<()> {
        let errors = self.error_injections.lock().expect("lock error_injections");
        if let Some(&kind) = errors.get(path) {
            return Err(io::Error::new(
                kind,
                format!("mock injected error on '{}'", path.display()),
            ));
        }
        for ancestor in path.ancestors() {
            if let Some(&kind) = errors.get(ancestor) {
                return Err(io::Error::new(
                    kind,
                    format!(
                        "mock injected ancestor error on '{}' for '{}'",
                        ancestor.display(),
                        path.display()
                    ),
                ));
            }
        }
        Ok(())
    }
}

impl CgroupFs for MockCgroupFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.check_error(path)?;
        let mut dirs = self.created_dirs.lock().expect("lock dirs");
        for ancestor in path.ancestors() {
            dirs.insert(ancestor.to_path_buf());
        }
        Ok(())
    }

    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.check_error(path)?;
        if self.strict_hierarchy.load(Ordering::Acquire)
            && self
                .internal_procs
                .lock()
                .expect("lock internal_procs")
                .contains(path)
        {
            return Err(io::Error::from_raw_os_error(libc::EBUSY));
        }
        let mut dirs = self.created_dirs.lock().expect("lock dirs");
        if !dirs.remove(path) {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("mock directory not found: '{}'", path.display()),
            ));
        }
        drop(dirs);

        self.internal_procs
            .lock()
            .expect("lock internal_procs")
            .remove(path);
        self.files
            .lock()
            .expect("lock files")
            .retain(|file_path, _| file_path.parent() != Some(path));
        self.removed_dirs
            .lock()
            .expect("lock removed_dirs")
            .push(path.to_path_buf());
        Ok(())
    }

    fn write(&self, path: &Path, contents: &[u8]) -> io::Result<()> {
        self.check_error(path)?;
        if self.strict_hierarchy.load(Ordering::Acquire) {
            return self.write_strict(path, contents);
        }
        self.files
            .lock()
            .expect("lock files")
            .insert(path.to_path_buf(), contents.to_vec());
        self.write_history
            .lock()
            .expect("lock history")
            .push((path.to_path_buf(), contents.to_vec()));
        Ok(())
    }

    fn read_to_string(&self, path: &Path) -> io::Result<String> {
        self.check_error(path)?;
        self.files
            .lock()
            .expect("lock files")
            .get(path)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "file not found"))
            .and_then(|bytes| {
                String::from_utf8(bytes.clone())
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
            })
    }

    fn exists(&self, path: &Path) -> bool {
        self.files.lock().expect("lock files").contains_key(path)
            || self.created_dirs.lock().expect("lock dirs").contains(path)
    }
}

impl MockCgroupFs {
    fn record_write(&self, path: &Path, contents: &[u8]) {
        self.files
            .lock()
            .expect("lock files")
            .insert(path.to_path_buf(), contents.to_vec());
        self.write_history
            .lock()
            .expect("lock history")
            .push((path.to_path_buf(), contents.to_vec()));
    }

    fn write_strict_subtree_control(
        &self,
        dir: &Path,
        path: &Path,
        contents: &[u8],
        text: &str,
    ) -> io::Result<()> {
        if self
            .internal_procs
            .lock()
            .expect("lock internal_procs")
            .contains(dir)
        {
            return Err(io::Error::from_raw_os_error(libc::EBUSY));
        }
        let available = {
            let files = self.files.lock().expect("lock files");
            let ctrl_path = dir.join("cgroup.controllers");
            let raw = files.get(&ctrl_path).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("missing '{}'", ctrl_path.display()),
                )
            })?;
            parse_controller_tokens(raw)
        };
        let mut files = self.files.lock().expect("lock files");
        let mut active = files
            .get(path)
            .map(|raw| parse_controller_tokens(raw))
            .unwrap_or_default();
        for token in text.split_whitespace() {
            if let Some(ctrl) = token.strip_prefix('+') {
                if !available.contains(ctrl) {
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        format!(
                            "controller '{ctrl}' unavailable in '{}/cgroup.controllers'",
                            dir.display()
                        ),
                    ));
                }
                active.insert(ctrl.to_owned());
            } else if let Some(ctrl) = token.strip_prefix('-') {
                active.remove(ctrl);
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid subtree_control token '{token}'"),
                ));
            }
        }
        let rendered = active.iter().cloned().collect::<Vec<_>>().join(" ");
        let persisted = if rendered.is_empty() {
            Vec::new()
        } else {
            format!("{rendered}\n").into_bytes()
        };
        files.insert(path.to_path_buf(), persisted);
        drop(files);

        // Propagate newly enabled subtree_control into existing child cgroup.controllers.
        let children: Vec<PathBuf> = self
            .created_dirs
            .lock()
            .expect("lock dirs")
            .iter()
            .filter(|d| d.parent() == Some(dir))
            .cloned()
            .collect();
        let mut files = self.files.lock().expect("lock files");
        for child in children {
            let child_ctrl = if rendered.is_empty() {
                Vec::new()
            } else {
                format!("{rendered}\n").into_bytes()
            };
            files.insert(child.join("cgroup.controllers"), child_ctrl);
        }
        drop(files);

        self.write_history
            .lock()
            .expect("lock history")
            .push((path.to_path_buf(), contents.to_vec()));
        Ok(())
    }

    fn write_strict_controller_limit(
        &self,
        dir: &Path,
        path: &Path,
        file_name: &str,
        contents: &[u8],
    ) -> io::Result<()> {
        let required = file_name.split('.').next().unwrap_or("");
        let parent = dir.parent().unwrap_or_else(|| Path::new("/"));
        let parent_sc_path = parent.join("cgroup.subtree_control");
        let parent_active = self
            .files
            .lock()
            .expect("lock files")
            .get(&parent_sc_path)
            .map(|raw| parse_controller_tokens(raw))
            .unwrap_or_default();
        if !parent_active.contains(required) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "controller '{required}' not enabled in '{}'",
                    parent_sc_path.display()
                ),
            ));
        }
        self.record_write(path, contents);
        Ok(())
    }

    fn write_strict(&self, path: &Path, contents: &[u8]) -> io::Result<()> {
        let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let dir = path.parent().unwrap_or_else(|| Path::new("/"));
        let text = std::str::from_utf8(contents)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        match file_name {
            "cgroup.subtree_control" => {
                self.write_strict_subtree_control(dir, path, contents, text)
            }
            "cpuset.cpus" | "memory.max" | "pids.max" | "io.max" => {
                self.write_strict_controller_limit(dir, path, file_name, contents)
            }
            "cgroup.procs" => {
                let mut procs = self.internal_procs.lock().expect("lock internal_procs");
                procs.insert(dir.to_path_buf());
                if let Some(parent) = dir.parent() {
                    procs.remove(parent);
                }
                drop(procs);
                self.record_write(path, contents);
                Ok(())
            }
            "cgroup.kill" => {
                if text.trim() == "1" {
                    self.internal_procs
                        .lock()
                        .expect("lock internal_procs")
                        .remove(dir);
                }
                self.record_write(path, contents);
                Ok(())
            }
            _ => {
                self.record_write(path, contents);
                Ok(())
            }
        }
    }
}

fn parse_controller_tokens(raw: &[u8]) -> BTreeSet<String> {
    std::str::from_utf8(raw)
        .unwrap_or("")
        .split_whitespace()
        .map(str::to_owned)
        .collect()
}

// ============================================================================
// OS Thread/Process Affinity Backend Abstraction
// ============================================================================

/// Backend interface for applying OS thread/process affinity (`sched_setaffinity`).
pub trait OsAffinityBackend: Send + Sync + fmt::Debug {
    /// Conditionally registers `pid` (or current TID when `pid == 0`) with `/proc/set_ai_thread`
    /// when `mask` targets `A100` (`0xFF00`) and `/proc/set_ai_thread` exists.
    ///
    /// Returns `Ok(true)` if registration occurred, `Ok(false)` if not applicable/absent.
    ///
    /// # Errors
    /// Returns [`ManagerError::Affinity`] if writing `/proc/set_ai_thread` fails.
    fn register_ai_thread(&self, pid: u32, mask: u64) -> Result<bool, ManagerError>;

    /// Applies the physical core bitmask to the target PID (or TID).
    ///
    /// If `pid == 0`, targets the calling process/thread.
    ///
    /// # Errors
    /// Returns [`ManagerError::Affinity`] if OS affinity cannot be applied.
    fn set_affinity(&self, pid: u32, mask: u64) -> Result<(), ManagerError>;
}

/// Real OS affinity implementation using Linux syscalls (`sched_setaffinity` & `/proc/set_ai_thread`).
#[derive(Debug, Default, Clone, Copy)]
pub struct RealOsAffinityBackend;

impl OsAffinityBackend for RealOsAffinityBackend {
    fn register_ai_thread(&self, pid: u32, mask: u64) -> Result<bool, ManagerError> {
        if (mask & A100_CLUSTER_MASK) == 0 {
            return Ok(false);
        }

        #[cfg(target_os = "linux")]
        {
            // AGENTS.md §6: SpacemiT HMP invariant:
            // Before pinning to Cluster 1 (A100 cores 8–15, mask 0xFF00),
            // conditionally write thread ID to /proc/set_ai_thread if it exists.
            let set_ai_thread_path = Path::new("/proc/set_ai_thread");
            if set_ai_thread_path.exists() {
                let tid_str = if pid == 0 {
                    // SAFETY: SYS_gettid syscall takes no arguments and has no side effects.
                    let tid = unsafe { libc::syscall(libc::SYS_gettid) };
                    format!("{tid}\n")
                } else {
                    format!("{pid}\n")
                };
                std::fs::write(set_ai_thread_path, tid_str).map_err(|e| {
                    ManagerError::Affinity(K3Error::AffinityError {
                        requested_mask: mask,
                        requested_threads: mask.count_ones() as usize,
                        reason: format!("failed to write /proc/set_ai_thread for pid {pid}: {e}"),
                    })
                })?;
                return Ok(true);
            }
            Ok(false)
        }

        #[cfg(not(target_os = "linux"))]
        {
            let _ = pid;
            Ok(false)
        }
    }

    fn set_affinity(&self, pid: u32, mask: u64) -> Result<(), ManagerError> {
        #[cfg(target_os = "linux")]
        {
            let _ = self.register_ai_thread(pid, mask)?;

            // SAFETY: libc::cpu_set_t zero initialization and CPU_SET macro calls.
            let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            for bit in 0..16 {
                if (mask & (1 << bit)) != 0 {
                    // SAFETY: bit is bounded in 0..16, within standard cpu_set_t bounds (1024 cpus).
                    unsafe { libc::CPU_SET(bit, &mut set) };
                }
            }

            let target = pid as libc::pid_t;
            // SAFETY: Invokes standard sched_setaffinity syscall for target pid.
            let ret = unsafe {
                libc::sched_setaffinity(target, size_of::<libc::cpu_set_t>(), &raw const set)
            };
            if ret != 0 {
                let err = io::Error::last_os_error();
                return Err(ManagerError::Affinity(K3Error::AffinityError {
                    requested_mask: mask,
                    requested_threads: mask.count_ones() as usize,
                    reason: format!("sched_setaffinity failed for pid {pid}: {err}"),
                }));
            }
            Ok(())
        }

        #[cfg(not(target_os = "linux"))]
        {
            // Non-Linux hosts (e.g. macOS host development): no-op success
            let _ = (pid, mask);
            Ok(())
        }
    }
}

/// Mock OS affinity backend for deterministic verification and call tracing.
#[derive(Debug, Default)]
pub struct MockOsAffinityBackend {
    calls: Mutex<Vec<(u32, u64)>>,
    ai_thread_writes: Mutex<Vec<u32>>,
    failing_pids: Mutex<HashSet<u32>>,
}

#[allow(clippy::missing_panics_doc)]
impl MockOsAffinityBackend {
    /// Creates a new empty [`MockOsAffinityBackend`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            ai_thread_writes: Mutex::new(Vec::new()),
            failing_pids: Mutex::new(HashSet::new()),
        }
    }

    /// Configures `pid` to fail when `set_affinity` is called.
    pub fn fail_pid(&self, pid: u32) {
        self.failing_pids
            .lock()
            .expect("lock failing_pids")
            .insert(pid);
    }

    /// Returns recorded `(pid, mask)` affinity calls.
    #[must_use]
    pub fn calls(&self) -> Vec<(u32, u64)> {
        self.calls.lock().expect("lock calls").clone()
    }

    /// Returns recorded PIDs registered via simulated `/proc/set_ai_thread`.
    #[must_use]
    pub fn ai_thread_writes(&self) -> Vec<u32> {
        self.ai_thread_writes.lock().expect("lock ai").clone()
    }

    /// Returns `true` if `(pid, mask)` was called.
    #[must_use]
    pub fn has_called(&self, pid: u32, mask: u64) -> bool {
        self.calls
            .lock()
            .expect("lock calls")
            .contains(&(pid, mask))
    }
}

impl OsAffinityBackend for MockOsAffinityBackend {
    fn register_ai_thread(&self, pid: u32, mask: u64) -> Result<bool, ManagerError> {
        if self
            .failing_pids
            .lock()
            .expect("lock failing_pids")
            .contains(&pid)
        {
            return Err(ManagerError::Affinity(K3Error::AffinityError {
                requested_mask: mask,
                requested_threads: mask.count_ones() as usize,
                reason: format!("mock /proc/set_ai_thread failure for pid {pid}"),
            }));
        }

        if (mask & A100_CLUSTER_MASK) != 0 {
            self.ai_thread_writes.lock().expect("lock ai").push(pid);
            return Ok(true);
        }
        Ok(false)
    }

    fn set_affinity(&self, pid: u32, mask: u64) -> Result<(), ManagerError> {
        let _ = self.register_ai_thread(pid, mask)?;

        self.calls.lock().expect("lock calls").push((pid, mask));
        Ok(())
    }
}

// ============================================================================
// Isolation Domain Controller Trait
// ============================================================================

/// Root mount path for Linux cgroup v2 unified hierarchy.
pub const CGROUP_V2_ROOT_PATH: &str = "/sys/fs/cgroup";

/// Default procfs path for current process cgroup membership (`0::<rel>`).
pub const PROC_SELF_CGROUP_PATH: &str = "/proc/self/cgroup";

/// Required cgroup v2 controllers for Jero Runner domain isolation.
pub const CGROUP_REQUIRED_CONTROLLERS: &[&str] = &["cpuset", "memory", "pids"];

/// Optional cgroup v2 controllers enabled when present in `cgroup.controllers`.
pub const CGROUP_OPTIONAL_CONTROLLERS: &[&str] = &["io"];

/// Environment variable selecting cgroup v2 domain enforcement mode.
pub const ENV_DOMAIN_ENFORCEMENT_MODE: &str = "JERO_DOMAIN_ENFORCEMENT_MODE";

/// Controls whether [`CgroupV2DomainController`] fails closed or falls back to OS affinity
/// when cgroup v2 placement fails.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum DomainEnforcementMode {
    /// Fail closed on any cgroup v2 delegation, controller, limit, or migration error.
    Strict,
    /// Fall back to `sched_setaffinity` when cgroup v2 placement fails (for unprivileged tests).
    #[default]
    AllowAffinityFallback,
}

impl DomainEnforcementMode {
    /// Parses [`DomainEnforcementMode`] from [`ENV_DOMAIN_ENFORCEMENT_MODE`], returning `default`
    /// when unset or unrecognized.
    #[must_use]
    pub fn from_env_or(default: Self) -> Self {
        match std::env::var(ENV_DOMAIN_ENFORCEMENT_MODE) {
            Ok(raw) => Self::parse_str(&raw).unwrap_or(default),
            Err(_) => default,
        }
    }

    /// Parses a textual mode selector (`strict` vs `fallback` / `allow_affinity_fallback`).
    #[must_use]
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "strict" | "1" | "true" | "yes" | "on" => Some(Self::Strict),
            "fallback"
            | "allow_affinity_fallback"
            | "allow-affinity-fallback"
            | "0"
            | "false"
            | "no"
            | "off" => Some(Self::AllowAffinityFallback),
            _ => None,
        }
    }

    /// Returns `true` when strict fail-closed enforcement is active.
    #[must_use]
    pub const fn is_strict(self) -> bool {
        matches!(self, Self::Strict)
    }
}

/// Controllers enabled on delegated parent cgroup subtrees (`cpuset`, `memory`, `pids`).
pub const CGROUP_SUBTREE_CONTROLLERS: &str = "+cpuset +memory +pids\n";

/// Default per-engine cgroup v2 `memory.max` ceiling (28 GiB / `29,360,128` KB).
pub const DEFAULT_ENGINE_MEMORY_MAX_BYTES: u64 = 29_360_128 * 1024;

/// Default per-engine cgroup v2 `pids.max` ceiling matching `jero-engine.service` `TasksMax=128`.
pub const DEFAULT_ENGINE_PIDS_MAX: u64 = 128;

/// Canonical systemd slice cgroup v2 path for Jero Runner domains.
pub const CANONICAL_SLICE_CGROUP_PATH: &str = "/sys/fs/cgroup/jero-runner.slice";

/// Legacy Phase 1 systemd slice cgroup v2 path fallback.
pub const LEGACY_SLICE_CGROUP_PATH: &str = "/sys/fs/cgroup/k3.slice";

fn resolve_default_slice_path_with(exists: impl Fn(&Path) -> bool) -> PathBuf {
    let canonical = Path::new(CANONICAL_SLICE_CGROUP_PATH);
    if exists(canonical) {
        return canonical.to_path_buf();
    }
    let legacy = Path::new(LEGACY_SLICE_CGROUP_PATH);
    if exists(legacy) {
        return legacy.to_path_buf();
    }
    canonical.to_path_buf()
}

/// Resolves the delegated base cgroup path from `/proc/self/cgroup` (`0::/...`) when present
/// and existing under `/sys/fs/cgroup`, falling back to `jero-runner.slice` or `k3.slice`.
fn resolve_base_cgroup_with(
    proc_self_cgroup: Option<&str>,
    exists: impl Fn(&Path) -> bool,
) -> PathBuf {
    if let Some(contents) = proc_self_cgroup {
        for line in contents.lines() {
            if let Some(raw_rel) = line.strip_prefix("0::") {
                let mut rel = raw_rel.trim().trim_start_matches('/');
                if rel == "control" {
                    rel = "";
                } else if let Some(stripped) = rel.strip_suffix("/control") {
                    rel = stripped;
                }
                if !rel.is_empty() && !rel.split('/').any(|seg| seg.is_empty() || seg == "..") {
                    let candidate = Path::new(CGROUP_V2_ROOT_PATH).join(rel);
                    if exists(&candidate) {
                        return candidate;
                    }
                }
            }
        }
    }
    resolve_default_slice_path_with(exists)
}

/// Core controller trait managing cgroup v2 domain placement and OS affinity fallback.
pub trait IsolationDomainController: Send + Sync + fmt::Debug {
    /// Places `jero-manager` into the `.../control` leaf domain with reserved control-plane cores.
    ///
    /// If `target_pid == 0`, targets current process (`std::process::id()`).
    ///
    /// # Errors
    /// Returns [`ManagerError`] if mask is invalid or if both cgroup and fallback fail.
    fn place_control_plane(
        &self,
        target_pid: u32,
        capacity: &ResolvedControlCapacity,
    ) -> Result<PlacementOutcome, ManagerError>;

    /// Places a spawned `jero-engine` process into delegated `.../engines/<model>` leaf domain.
    ///
    /// # Errors
    /// Returns [`ManagerError`] if mask is invalid or if both cgroup and fallback fail.
    fn place_worker(
        &self,
        worker_pid: u32,
        model_id: &str,
        compute_mask: u64,
    ) -> Result<PlacementOutcome, ManagerError>;

    /// Terminates and removes the delegated `.../engines/<model>` cgroup leaf domain
    /// (`cgroup.kill` + `rmdir`) when an engine worker shuts down.
    ///
    /// # Errors
    /// Returns [`ManagerError`] if `model_id` is invalid or cgroup teardown fails.
    fn remove_worker_domain(&self, model_id: &str) -> Result<(), ManagerError>;
}

// ============================================================================
// CgroupV2DomainController Implementation
// ============================================================================

/// Cgroup v2 isolation domain controller with configurable strict enforcement or OS affinity fallback.
#[derive(Debug, Clone)]
pub struct CgroupV2DomainController {
    base_path: PathBuf,
    fs: Arc<dyn CgroupFs>,
    affinity_backend: Arc<dyn OsAffinityBackend>,
    include_spare_in_control: bool,
    engine_memory_max_bytes: u64,
    engine_pids_max: u64,
    enforcement_mode: DomainEnforcementMode,
}

impl CgroupV2DomainController {
    /// Constructs a domain controller rooted at the process's delegated cgroup v2 subtree
    /// from `/proc/self/cgroup` (`0::/...`) when present, falling back to
    /// `/sys/fs/cgroup/jero-runner.slice` and `/sys/fs/cgroup/k3.slice`.
    ///
    /// Defaults to [`DomainEnforcementMode::AllowAffinityFallback`] for unprivileged
    /// development and test environments; production daemons should call
    /// [`Self::with_enforcement_mode`] with [`DomainEnforcementMode::Strict`] or
    /// [`Self::default_slice_strict`].
    #[must_use]
    pub fn default_slice() -> Self {
        let proc_self = std::fs::read_to_string(PROC_SELF_CGROUP_PATH).ok();
        Self {
            base_path: resolve_base_cgroup_with(proc_self.as_deref(), Path::exists),
            fs: Arc::new(RealCgroupFs),
            affinity_backend: Arc::new(RealOsAffinityBackend),
            include_spare_in_control: true,
            engine_memory_max_bytes: DEFAULT_ENGINE_MEMORY_MAX_BYTES,
            engine_pids_max: DEFAULT_ENGINE_PIDS_MAX,
            enforcement_mode: DomainEnforcementMode::AllowAffinityFallback,
        }
    }

    /// Constructs a domain controller rooted at the delegated cgroup v2 subtree with
    /// [`DomainEnforcementMode::Strict`] enabled (fail-closed on cgroup errors).
    #[must_use]
    pub fn default_slice_strict() -> Self {
        Self::default_slice().with_enforcement_mode(DomainEnforcementMode::Strict)
    }

    /// Constructs a domain controller rooted at a custom cgroup base path.
    #[must_use]
    pub fn new(base_path: impl Into<PathBuf>) -> Self {
        Self {
            base_path: base_path.into(),
            fs: Arc::new(RealCgroupFs),
            affinity_backend: Arc::new(RealOsAffinityBackend),
            include_spare_in_control: true,
            engine_memory_max_bytes: DEFAULT_ENGINE_MEMORY_MAX_BYTES,
            engine_pids_max: DEFAULT_ENGINE_PIDS_MAX,
            enforcement_mode: DomainEnforcementMode::AllowAffinityFallback,
        }
    }

    /// Sets custom cgroup filesystem backend.
    #[must_use]
    pub fn with_fs(mut self, fs: Arc<dyn CgroupFs>) -> Self {
        self.fs = fs;
        self
    }

    /// Sets custom OS affinity backend.
    #[must_use]
    pub fn with_affinity_backend(mut self, backend: Arc<dyn OsAffinityBackend>) -> Self {
        self.affinity_backend = backend;
        self
    }

    /// Sets whether spare recovery core(s) are included in the `.../control` cpuset.
    #[must_use]
    pub const fn with_include_spare(mut self, include_spare: bool) -> Self {
        self.include_spare_in_control = include_spare;
        self
    }

    /// Sets per-engine cgroup v2 `memory.max` (bytes) and `pids.max` limits.
    #[must_use]
    pub const fn with_engine_limits(mut self, memory_max_bytes: u64, pids_max: u64) -> Self {
        self.engine_memory_max_bytes = memory_max_bytes;
        self.engine_pids_max = pids_max;
        self
    }

    /// Sets the cgroup v2 enforcement mode ([`DomainEnforcementMode::Strict`] or
    /// [`DomainEnforcementMode::AllowAffinityFallback`]).
    #[must_use]
    pub const fn with_enforcement_mode(mut self, mode: DomainEnforcementMode) -> Self {
        self.enforcement_mode = mode;
        self
    }

    /// Returns reference to cgroup base path.
    #[must_use]
    pub fn base_path(&self) -> &Path {
        &self.base_path
    }

    /// Returns whether spare recovery cores are included in control cpuset.
    #[must_use]
    pub const fn include_spare_in_control(&self) -> bool {
        self.include_spare_in_control
    }

    /// Returns the active [`DomainEnforcementMode`].
    #[must_use]
    pub const fn enforcement_mode(&self) -> DomainEnforcementMode {
        self.enforcement_mode
    }

    /// Places `jero-manager` into the `.../control` leaf domain with reserved control-plane cores.
    ///
    /// # Errors
    /// Returns [`ManagerError`] if mask is invalid or if both cgroup and fallback fail.
    pub fn place_control_plane(
        &self,
        target_pid: u32,
        capacity: &ResolvedControlCapacity,
    ) -> Result<PlacementOutcome, ManagerError> {
        IsolationDomainController::place_control_plane(self, target_pid, capacity)
    }

    /// Places a spawned `jero-engine` process into delegated `.../engines/<model>` leaf domain.
    ///
    /// # Errors
    /// Returns [`ManagerError`] if mask is invalid or if both cgroup and fallback fail.
    pub fn place_worker(
        &self,
        worker_pid: u32,
        model_id: &str,
        compute_mask: u64,
    ) -> Result<PlacementOutcome, ManagerError> {
        IsolationDomainController::place_worker(self, worker_pid, model_id, compute_mask)
    }

    /// Terminates and removes the delegated `.../engines/<model>` cgroup leaf domain
    /// (`cgroup.kill` + `rmdir`) when an engine worker shuts down.
    ///
    /// # Errors
    /// Returns [`ManagerError`] if `model_id` is invalid or cgroup teardown fails.
    pub fn remove_worker_domain(&self, model_id: &str) -> Result<(), ManagerError> {
        IsolationDomainController::remove_worker_domain(self, model_id)
    }

    fn write_cgroup_procs(&self, leaf_dir: &Path, pid: u32) -> io::Result<()> {
        let procs_file = leaf_dir.join("cgroup.procs");
        let content = format!("{pid}\n");
        self.fs.write(&procs_file, content.as_bytes()).map_err(|e| {
            let reason = format!(
                "failed to migrate pid {pid} into domain via '{}': {e}",
                procs_file.display()
            );
            eprintln!("[jero-manager cgroupv2] {reason}");
            io::Error::new(e.kind(), reason)
        })
    }

    fn resolve_subtree_control_payload(&self, dir: &Path) -> io::Result<Option<String>> {
        let controllers_file = dir.join("cgroup.controllers");
        let available_raw = match self.fs.read_to_string(&controllers_file) {
            Ok(raw) => raw,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                // Minimal test mocks may omit cgroup.controllers; preserve baseline write.
                return Ok(Some(CGROUP_SUBTREE_CONTROLLERS.to_owned()));
            }
            Err(e) => {
                let reason = format!("failed to read '{}': {e}", controllers_file.display());
                eprintln!("[jero-manager cgroupv2] {reason}");
                return Err(io::Error::new(e.kind(), reason));
            }
        };

        let available = parse_controller_tokens(available_raw.as_bytes());
        let missing: Vec<&str> = CGROUP_REQUIRED_CONTROLLERS
            .iter()
            .copied()
            .filter(|ctrl| !available.contains(*ctrl))
            .collect();
        if !missing.is_empty() {
            let reason = format!(
                "cgroup '{}' is missing required controller(s) [{}] in cgroup.controllers ('{}')",
                dir.display(),
                missing.join(", "),
                available_raw.trim()
            );
            eprintln!("[jero-manager cgroupv2] {reason}");
            return Err(io::Error::new(io::ErrorKind::Unsupported, reason));
        }

        let active = self
            .fs
            .read_to_string(&dir.join("cgroup.subtree_control"))
            .map(|raw| parse_controller_tokens(raw.as_bytes()))
            .unwrap_or_default();

        let mut tokens = Vec::new();
        for ctrl in CGROUP_REQUIRED_CONTROLLERS {
            if !active.contains(*ctrl) {
                tokens.push(format!("+{ctrl}"));
            }
        }
        for ctrl in CGROUP_OPTIONAL_CONTROLLERS {
            if available.contains(*ctrl) && !active.contains(*ctrl) {
                tokens.push(format!("+{ctrl}"));
            }
        }

        if tokens.is_empty() {
            Ok(None)
        } else {
            Ok(Some(format!("{}\n", tokens.join(" "))))
        }
    }

    fn enable_subtree_controllers(&self, dir: &Path) -> io::Result<()> {
        let Some(payload) = self.resolve_subtree_control_payload(dir)? else {
            return Ok(());
        };
        let subtree_file = dir.join("cgroup.subtree_control");
        self.fs
            .write(&subtree_file, payload.as_bytes())
            .map_err(|e| {
                let is_ebusy = e.kind() == io::ErrorKind::ResourceBusy
                    || e.raw_os_error() == Some(libc::EBUSY);
                let detail = if is_ebusy {
                    format!(
                        "EBUSY (cgroup v2 no-internal-processes rule: evacuate processes from '{}' before enabling '{}')",
                        dir.display(),
                        payload.trim()
                    )
                } else {
                    format!("{e}")
                };
                let reason = format!(
                    "failed to enable controllers '{}' on '{}': {detail}",
                    payload.trim(),
                    subtree_file.display()
                );
                eprintln!("[jero-manager cgroupv2] {reason}");
                io::Error::new(e.kind(), reason)
            })
    }

    fn try_control_cgroup_placement(
        &self,
        control_dir: &Path,
        cpuset_str: &str,
        pid: u32,
    ) -> io::Result<()> {
        self.fs.create_dir_all(control_dir)?;

        // Satisfy Linux cgroup v2 no-internal-processes rule: evacuate the manager PID into
        // `<base>/control` FIRST so `<base>/cgroup.procs` is empty before enabling controllers
        // on `<base>/cgroup.subtree_control`.
        self.write_cgroup_procs(control_dir, pid)?;
        self.enable_subtree_controllers(&self.base_path)?;

        let cpuset_file = control_dir.join("cpuset.cpus");
        self.fs
            .write(&cpuset_file, format!("{cpuset_str}\n").as_bytes())
    }

    fn try_worker_cgroup_placement(
        &self,
        engine_dir: &Path,
        cpuset_str: &str,
        worker_pid: u32,
        compute_mask: u64,
    ) -> io::Result<()> {
        self.fs.create_dir_all(engine_dir)?;

        // Enable required controllers (+ optional +io) on intermediate cgroup ancestors between
        // base_path and engine_dir in strictly TOP-DOWN order per Linux cgroup v2 delegation rules.
        let mut ancestors = Vec::new();
        if let Some(parent) = engine_dir.parent() {
            let mut curr = parent;
            while curr.starts_with(&self.base_path) {
                ancestors.push(curr.to_path_buf());
                if curr == self.base_path {
                    break;
                }
                if let Some(p) = curr.parent() {
                    curr = p;
                } else {
                    break;
                }
            }
        }
        ancestors.reverse();

        for anc in ancestors {
            self.enable_subtree_controllers(&anc)?;
        }

        let cpuset_file = engine_dir.join("cpuset.cpus");
        self.fs
            .write(&cpuset_file, format!("{cpuset_str}\n").as_bytes())?;

        let memory_max_file = engine_dir.join("memory.max");
        self.fs.write(
            &memory_max_file,
            format!("{}\n", self.engine_memory_max_bytes).as_bytes(),
        )?;

        let pids_max_file = engine_dir.join("pids.max");
        self.fs.write(
            &pids_max_file,
            format!("{}\n", self.engine_pids_max).as_bytes(),
        )?;

        // AGENTS.md §6: For A100 (0xFF00) worker placement, conditionally register with
        // /proc/set_ai_thread before migrating the process into cpuset.cpus = "8-15".
        if (compute_mask & A100_CLUSTER_MASK) != 0 {
            self.affinity_backend
                .register_ai_thread(worker_pid, compute_mask)
                .map_err(|e| io::Error::other(e.to_string()))?;
        }

        self.write_cgroup_procs(engine_dir, worker_pid)
    }
}

impl Default for CgroupV2DomainController {
    fn default() -> Self {
        Self::default_slice()
    }
}

impl IsolationDomainController for CgroupV2DomainController {
    fn place_control_plane(
        &self,
        target_pid: u32,
        capacity: &ResolvedControlCapacity,
    ) -> Result<PlacementOutcome, ManagerError> {
        if target_pid > (i32::MAX as u32) {
            return Err(ManagerError::WorkerSpawn(format!(
                "invalid target pid {target_pid}: must be 0 (current process) or positive 32-bit process ID (1..={})",
                i32::MAX
            )));
        }

        let control_mask = if self.include_spare_in_control && capacity.spare_recovery_mask != 0 {
            capacity.active_control_mask | capacity.spare_recovery_mask
        } else {
            capacity.active_control_mask
        };

        if control_mask == 0 {
            return Err(ManagerError::Affinity(K3Error::AffinityError {
                requested_mask: 0,
                requested_threads: 0,
                reason: "control plane core mask cannot be zero".to_string(),
            }));
        }
        if (control_mask & !SOC_CLUSTER_MASK) != 0 {
            return Err(ManagerError::Affinity(K3Error::AffinityError {
                requested_mask: control_mask,
                requested_threads: control_mask.count_ones() as usize,
                reason: format!(
                    "control mask 0x{control_mask:04X} specifies invalid cores outside 16-core SoC mask 0x{SOC_CLUSTER_MASK:04X}"
                ),
            }));
        }

        let pid = if target_pid == 0 {
            std::process::id()
        } else {
            target_pid
        };

        let cpuset_str = format_cpuset_list(control_mask)?;
        let control_dir = self.base_path.join("control");

        match self.try_control_cgroup_placement(&control_dir, &cpuset_str, pid) {
            Ok(()) => Ok(PlacementOutcome {
                target_id: pid,
                mode: DomainPlacementMode::CgroupV2 {
                    cgroup_path: control_dir,
                    cpuset: cpuset_str,
                },
            }),
            Err(cgroup_err) => {
                if self.enforcement_mode.is_strict() {
                    return Err(ManagerError::WorkerSpawn(format!(
                        "strict cgroup v2 control placement failed on '{}': {cgroup_err}",
                        control_dir.display()
                    )));
                }
                self.affinity_backend.set_affinity(pid, control_mask)?;
                Ok(PlacementOutcome {
                    target_id: pid,
                    mode: DomainPlacementMode::OsAffinityFallback {
                        mask: control_mask,
                        reason: format!(
                            "cgroup v2 control placement failed on '{}' ({cgroup_err}); applied OS affinity fallback",
                            control_dir.display()
                        ),
                    },
                })
            }
        }
    }

    fn place_worker(
        &self,
        worker_pid: u32,
        model_id: &str,
        compute_mask: u64,
    ) -> Result<PlacementOutcome, ManagerError> {
        validate_model_id(model_id)?;
        if worker_pid == 0 || worker_pid > (i32::MAX as u32) {
            return Err(ManagerError::WorkerSpawn(format!(
                "invalid worker pid {worker_pid}: must be a positive 32-bit process ID (1..={})",
                i32::MAX
            )));
        }
        if compute_mask == 0 {
            return Err(ManagerError::Affinity(K3Error::AffinityError {
                requested_mask: 0,
                requested_threads: 0,
                reason: "compute core mask cannot be zero".to_string(),
            }));
        }
        if (compute_mask & !SOC_CLUSTER_MASK) != 0 {
            return Err(ManagerError::Affinity(K3Error::AffinityError {
                requested_mask: compute_mask,
                requested_threads: compute_mask.count_ones() as usize,
                reason: format!(
                    "compute mask 0x{compute_mask:04X} specifies invalid cores outside 16-core SoC mask 0x{SOC_CLUSTER_MASK:04X}"
                ),
            }));
        }

        let cpuset_str = format_cpuset_list(compute_mask)?;
        let engine_dir = self.base_path.join("engines").join(model_id);

        match self.try_worker_cgroup_placement(&engine_dir, &cpuset_str, worker_pid, compute_mask) {
            Ok(()) => Ok(PlacementOutcome {
                target_id: worker_pid,
                mode: DomainPlacementMode::CgroupV2 {
                    cgroup_path: engine_dir,
                    cpuset: cpuset_str,
                },
            }),
            Err(cgroup_err) => {
                if self.enforcement_mode.is_strict() {
                    return Err(ManagerError::WorkerSpawn(format!(
                        "strict cgroup v2 engine placement failed on '{}': {cgroup_err}",
                        engine_dir.display()
                    )));
                }
                self.affinity_backend
                    .set_affinity(worker_pid, compute_mask)?;
                Ok(PlacementOutcome {
                    target_id: worker_pid,
                    mode: DomainPlacementMode::OsAffinityFallback {
                        mask: compute_mask,
                        reason: format!(
                            "cgroup v2 engine placement failed on '{}' ({cgroup_err}); applied OS affinity fallback",
                            engine_dir.display()
                        ),
                    },
                })
            }
        }
    }

    fn remove_worker_domain(&self, model_id: &str) -> Result<(), ManagerError> {
        validate_model_id(model_id)?;
        let engine_dir = self.base_path.join("engines").join(model_id);
        if !self.fs.exists(&engine_dir) {
            return Ok(());
        }

        let kill_file = engine_dir.join("cgroup.kill");
        if let Err(e) = self.fs.write(&kill_file, b"1\n")
            && e.kind() != io::ErrorKind::NotFound
        {
            eprintln!(
                "[jero-manager cgroupv2] failed to kill worker domain '{}': {e}",
                kill_file.display()
            );
            return Err(ManagerError::WorkerSpawn(format!(
                "failed to kill worker cgroup domain '{}': {e}",
                engine_dir.display()
            )));
        }

        for attempt in 0..10 {
            match self.fs.remove_dir(&engine_dir) {
                Ok(()) => return Ok(()),
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
                Err(e)
                    if attempt < 9
                        && matches!(
                            e.kind(),
                            io::ErrorKind::ResourceBusy | io::ErrorKind::DirectoryNotEmpty
                        ) =>
                {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(e) => {
                    eprintln!(
                        "[jero-manager cgroupv2] failed to remove worker domain '{}': {e}",
                        engine_dir.display()
                    );
                    return Err(ManagerError::WorkerSpawn(format!(
                        "failed to remove worker cgroup domain '{}': {e}",
                        engine_dir.display()
                    )));
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jero_core::affinity::ControlPlaneCapacityConfig;

    #[test]
    fn test_format_cpuset_list_canonical_ranges() {
        assert_eq!(format_cpuset_list(0x003F).unwrap(), "0-5");
        assert_eq!(format_cpuset_list(0x00C0).unwrap(), "6-7");
        assert_eq!(format_cpuset_list(0x00E0).unwrap(), "5-7");
        assert_eq!(format_cpuset_list(0x0020).unwrap(), "5");
        assert_eq!(format_cpuset_list(0x0080).unwrap(), "7");
        assert_eq!(format_cpuset_list(0xFF00).unwrap(), "8-15");
        assert_eq!(format_cpuset_list(0xFFFF).unwrap(), "0-15");
        assert_eq!(format_cpuset_list(0x00F3).unwrap(), "0-1,4-7");
        assert_eq!(format_cpuset_list(0x00A5).unwrap(), "0,2,5,7");
    }

    #[test]
    fn test_format_cpuset_list_rejects_zero_and_out_of_bounds() {
        assert!(format_cpuset_list(0).is_err());
        assert!(format_cpuset_list(0x1_0000).is_err());
        assert!(format_cpuset_list(0x8000_0000_0000_0000).is_err());
    }

    #[test]
    fn test_parse_cpuset_list_valid_syntax() {
        assert_eq!(parse_cpuset_list("0-5").unwrap(), 0x003F);
        assert_eq!(parse_cpuset_list("6-7").unwrap(), 0x00C0);
        assert_eq!(parse_cpuset_list("5").unwrap(), 0x0020);
        assert_eq!(parse_cpuset_list("8-15").unwrap(), 0xFF00);
        assert_eq!(parse_cpuset_list("0-1,4-7").unwrap(), 0x00F3);
        assert_eq!(parse_cpuset_list(" 0 , 2 , 5 , 7 ").unwrap(), 0x00A5);
    }

    #[test]
    fn test_parse_cpuset_list_rejects_invalid_syntax() {
        assert!(parse_cpuset_list("").is_err());
        assert!(parse_cpuset_list("   ").is_err());
        assert!(parse_cpuset_list("0,,1").is_err());
        assert!(parse_cpuset_list("16").is_err());
        assert!(parse_cpuset_list("0-16").is_err());
        assert!(parse_cpuset_list("5-3").is_err());
        assert!(parse_cpuset_list("abc").is_err());
    }

    #[test]
    fn test_mock_cgroup_v2_happy_path_placement() {
        let fs = Arc::new(MockCgroupFs::new());
        let aff = Arc::new(MockOsAffinityBackend::new());
        let controller = CgroupV2DomainController::new("/mock/cgroup")
            .with_fs(fs.clone())
            .with_affinity_backend(aff.clone());

        let cap = ControlPlaneCapacityConfig::default()
            .resolve_default()
            .unwrap();

        // Control plane placement
        let control_res = controller.place_control_plane(1001, &cap).unwrap();
        assert_eq!(control_res.target_id, 1001);
        assert!(control_res.mode.is_cgroup_v2());
        assert_eq!(
            fs.written_file("/mock/cgroup/control/cpuset.cpus")
                .as_deref(),
            Some("5-7\n")
        );
        assert_eq!(
            fs.written_file("/mock/cgroup/control/cgroup.procs")
                .as_deref(),
            Some("1001\n")
        );
        assert_eq!(aff.calls().len(), 0);

        // Worker placement
        let worker_res = controller.place_worker(2002, "qwen2.5-7b", 0x003F).unwrap();
        assert_eq!(worker_res.target_id, 2002);
        assert!(worker_res.mode.is_cgroup_v2());
        assert_eq!(
            fs.written_file("/mock/cgroup/engines/qwen2.5-7b/cpuset.cpus")
                .as_deref(),
            Some("0-5\n")
        );
        assert_eq!(
            fs.written_file("/mock/cgroup/engines/qwen2.5-7b/cgroup.procs")
                .as_deref(),
            Some("2002\n")
        );
        assert_eq!(aff.calls().len(), 0);
    }

    #[test]
    fn test_mock_cgroup_v2_fallback_to_os_affinity_on_eacces_and_enoent() {
        let fs = Arc::new(MockCgroupFs::new());
        let aff = Arc::new(MockOsAffinityBackend::new());
        let controller = CgroupV2DomainController::new("/mock/cgroup")
            .with_fs(fs.clone())
            .with_affinity_backend(aff.clone());

        // Inject EACCES on worker engine leaf
        fs.inject_error(
            "/mock/cgroup/engines/qwen2.5-7b",
            io::ErrorKind::PermissionDenied,
        );

        let res = controller.place_worker(3003, "qwen2.5-7b", 0x003F).unwrap();
        assert_eq!(res.target_id, 3003);
        assert!(res.mode.is_os_affinity_fallback());
        assert!(aff.has_called(3003, 0x003F));

        // Inject ENOENT on control dir
        fs.inject_error("/mock/cgroup/control", io::ErrorKind::NotFound);
        let cap = ControlPlaneCapacityConfig::default()
            .resolve_default()
            .unwrap();

        let control_res = controller.place_control_plane(4004, &cap).unwrap();
        assert_eq!(control_res.target_id, 4004);
        assert!(control_res.mode.is_os_affinity_fallback());
        assert!(aff.has_called(4004, 0x00E0));
    }

    #[test]
    fn test_mock_cgroup_v2_a100_ai_thread_registration() {
        let fs = Arc::new(MockCgroupFs::new());
        let aff = Arc::new(MockOsAffinityBackend::new());
        let controller = CgroupV2DomainController::new("/mock/cgroup")
            .with_fs(fs.clone())
            .with_affinity_backend(aff.clone());

        // Fail cgroup to force OS affinity fallback
        fs.inject_error(
            "/mock/cgroup/engines/deepseek",
            io::ErrorKind::PermissionDenied,
        );

        let res = controller.place_worker(5005, "deepseek", 0xFF00).unwrap();
        assert!(res.mode.is_os_affinity_fallback());
        assert!(aff.has_called(5005, 0xFF00));
        assert_eq!(aff.ai_thread_writes(), vec![5005]);
    }

    #[test]
    fn test_tuning_profile_dory_loop_overrides() {
        let default_profile = TuningProfile::conservative_default();
        assert_eq!(default_profile.recurrent_loops, None);
        assert_eq!(default_profile.recurrent_kv_cache_mode, None);
        validate_tuning_profile_dory_overrides(&default_profile).unwrap();

        let tuned = default_profile
            .clone()
            .with_dory_overrides(Some(4), Some("last_loop".to_string()))
            .unwrap();
        assert_eq!(tuned.recurrent_loops, Some(4));
        assert_eq!(tuned.recurrent_kv_cache_mode.as_deref(), Some("last_loop"));
        validate_tuning_profile_dory_overrides(&tuned).unwrap();

        let json = serde_json::to_string(&tuned).unwrap();
        let roundtrip: TuningProfile = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip.recurrent_loops, Some(4));
        assert_eq!(
            roundtrip.recurrent_kv_cache_mode.as_deref(),
            Some("last_loop")
        );

        assert!(
            default_profile
                .clone()
                .with_dory_overrides(Some(5), None)
                .is_err()
        );
        let mut bad_loops = default_profile.clone();
        bad_loops.recurrent_loops = Some(5);
        assert!(validate_tuning_profile_dory_overrides(&bad_loops).is_err());

        let mut bad_mode = default_profile;
        bad_mode.recurrent_kv_cache_mode = Some("invalid_mode".to_string());
        assert!(validate_tuning_profile_dory_overrides(&bad_mode).is_err());
    }

    #[test]
    fn test_default_slice_prefers_jero_runner_and_falls_back_to_k3() {
        // 1. Both exist -> canonical jero-runner.slice
        assert_eq!(
            resolve_default_slice_path_with(|_| true),
            PathBuf::from(CANONICAL_SLICE_CGROUP_PATH)
        );

        // 2. Only canonical exists -> canonical jero-runner.slice
        assert_eq!(
            resolve_default_slice_path_with(|p| p == Path::new(CANONICAL_SLICE_CGROUP_PATH)),
            PathBuf::from(CANONICAL_SLICE_CGROUP_PATH)
        );

        // 3. Only legacy k3.slice exists -> legacy k3.slice fallback
        assert_eq!(
            resolve_default_slice_path_with(|p| p == Path::new(LEGACY_SLICE_CGROUP_PATH)),
            PathBuf::from(LEGACY_SLICE_CGROUP_PATH)
        );

        // 4. Neither exists -> defaults to canonical jero-runner.slice
        assert_eq!(
            resolve_default_slice_path_with(|_| false),
            PathBuf::from(CANONICAL_SLICE_CGROUP_PATH)
        );

        // 5. Real constructor resolves consistently with host /proc/self/cgroup & slice state
        let controller = CgroupV2DomainController::default_slice();
        let proc_self = std::fs::read_to_string(PROC_SELF_CGROUP_PATH).ok();
        let expected = resolve_base_cgroup_with(proc_self.as_deref(), Path::exists);
        assert_eq!(controller.base_path(), expected.as_path());
    }

    #[test]
    fn test_resolve_base_cgroup_prefers_delegated_proc_self_cgroup() {
        let delegated = "/sys/fs/cgroup/jero-runner.slice/jero-manager.service";
        // 1. Delegated service cgroup present -> preferred over slice root
        assert_eq!(
            resolve_base_cgroup_with(Some("0::/jero-runner.slice/jero-manager.service\n"), |p| p
                == Path::new(delegated)
                || p == Path::new(CANONICAL_SLICE_CGROUP_PATH),),
            PathBuf::from(delegated)
        );

        // 2. Process already placed in .../control -> resolves parent delegated service cgroup
        assert_eq!(
            resolve_base_cgroup_with(
                Some("0::/jero-runner.slice/jero-manager.service/control\n"),
                |p| p == Path::new(delegated),
            ),
            PathBuf::from(delegated)
        );

        // 3. Root cgroup `0::/` or missing candidate -> falls back to slice resolution
        assert_eq!(
            resolve_base_cgroup_with(Some("0::/\n"), |p| p == Path::new(LEGACY_SLICE_CGROUP_PATH)),
            PathBuf::from(LEGACY_SLICE_CGROUP_PATH)
        );
        assert_eq!(
            resolve_base_cgroup_with(Some("0::/jero-runner.slice/nonexistent.service\n"), |p| p
                == Path::new(CANONICAL_SLICE_CGROUP_PATH),),
            PathBuf::from(CANONICAL_SLICE_CGROUP_PATH)
        );

        // 4. Path traversal in /proc/self/cgroup is rejected
        assert_eq!(
            resolve_base_cgroup_with(Some("0::/../../etc\n"), |_| true),
            PathBuf::from(CANONICAL_SLICE_CGROUP_PATH)
        );
    }

    #[test]
    fn test_control_plane_evacuates_before_enabling_subtree_control() {
        let fs = Arc::new(MockCgroupFs::new());
        let aff = Arc::new(MockOsAffinityBackend::new());
        let base = "/sys/fs/cgroup/jero-runner.slice/jero-manager.service";
        let controller = CgroupV2DomainController::new(base)
            .with_fs(fs.clone())
            .with_affinity_backend(aff.clone());

        let cap = ControlPlaneCapacityConfig::default()
            .resolve_default()
            .unwrap();
        let outcome = controller.place_control_plane(4242, &cap).unwrap();
        assert!(outcome.mode.is_cgroup_v2());

        let paths = fs.written_paths();
        let procs_idx = paths
            .iter()
            .position(|p| p == Path::new(&format!("{base}/control/cgroup.procs")))
            .expect("control/cgroup.procs written");
        let subtree_idx = paths
            .iter()
            .position(|p| p == Path::new(&format!("{base}/cgroup.subtree_control")))
            .expect("base/cgroup.subtree_control written");
        let cpuset_idx = paths
            .iter()
            .position(|p| p == Path::new(&format!("{base}/control/cpuset.cpus")))
            .expect("control/cpuset.cpus written");

        assert!(
            procs_idx < subtree_idx,
            "control/cgroup.procs MUST be written before base/cgroup.subtree_control (no-internal-processes rule)"
        );
        assert!(
            subtree_idx < cpuset_idx,
            "base/cgroup.subtree_control MUST be written before control/cpuset.cpus"
        );
        assert_eq!(
            fs.written_file(format!("{base}/cgroup.subtree_control"))
                .as_deref(),
            Some("+cpuset +memory +pids\n")
        );
        assert_eq!(aff.calls().len(), 0);
    }

    #[test]
    fn test_subtree_control_error_is_propagated_not_silently_ignored() {
        let fs = Arc::new(MockCgroupFs::new());
        let aff = Arc::new(MockOsAffinityBackend::new());
        let base = "/mock/delegated";
        let controller = CgroupV2DomainController::new(base)
            .with_fs(fs.clone())
            .with_affinity_backend(aff.clone());

        fs.inject_error(
            format!("{base}/cgroup.subtree_control"),
            io::ErrorKind::PermissionDenied,
        );

        let cap = ControlPlaneCapacityConfig::default()
            .resolve_default()
            .unwrap();
        let ctrl_res = controller.place_control_plane(1111, &cap).unwrap();
        assert!(ctrl_res.mode.is_os_affinity_fallback());
        assert!(aff.has_called(1111, 0x00E0));

        let worker_res = controller.place_worker(2222, "llama-3", 0x003F).unwrap();
        assert!(worker_res.mode.is_os_affinity_fallback());
        assert!(aff.has_called(2222, 0x003F));
    }

    #[test]
    fn test_worker_a100_cgroup_placement_enforces_limits_and_registers_ai_thread() {
        let fs = Arc::new(MockCgroupFs::new());
        let aff = Arc::new(MockOsAffinityBackend::new());
        let base = "/mock/delegated";
        let controller = CgroupV2DomainController::new(base)
            .with_fs(fs.clone())
            .with_affinity_backend(aff.clone())
            .with_engine_limits(8_589_934_592, 64);

        let outcome = controller
            .place_worker(7777, "qwen-a100", A100_CLUSTER_MASK)
            .unwrap();
        assert!(outcome.mode.is_cgroup_v2());
        assert_eq!(aff.ai_thread_writes(), vec![7777]);
        assert_eq!(aff.calls().len(), 0);

        let leaf = format!("{base}/engines/qwen-a100");
        assert_eq!(
            fs.written_file(format!("{leaf}/cpuset.cpus")).as_deref(),
            Some("8-15\n")
        );
        assert_eq!(
            fs.written_file(format!("{leaf}/memory.max")).as_deref(),
            Some("8589934592\n")
        );
        assert_eq!(
            fs.written_file(format!("{leaf}/pids.max")).as_deref(),
            Some("64\n")
        );

        let paths = fs.written_paths();
        let base_st = paths
            .iter()
            .position(|p| p == Path::new(&format!("{base}/cgroup.subtree_control")))
            .unwrap();
        let eng_st = paths
            .iter()
            .position(|p| p == Path::new(&format!("{base}/engines/cgroup.subtree_control")))
            .unwrap();
        let cpuset_idx = paths
            .iter()
            .position(|p| p == Path::new(&format!("{leaf}/cpuset.cpus")))
            .unwrap();
        let mem_idx = paths
            .iter()
            .position(|p| p == Path::new(&format!("{leaf}/memory.max")))
            .unwrap();
        let pids_idx = paths
            .iter()
            .position(|p| p == Path::new(&format!("{leaf}/pids.max")))
            .unwrap();
        let procs_idx = paths
            .iter()
            .position(|p| p == Path::new(&format!("{leaf}/cgroup.procs")))
            .unwrap();

        assert!(base_st < eng_st);
        assert!(eng_st < cpuset_idx);
        assert!(cpuset_idx < mem_idx);
        assert!(mem_idx < pids_idx);
        assert!(pids_idx < procs_idx);
    }

    #[test]
    fn test_remove_worker_domain_kills_and_removes_cgroup_dir() {
        let fs = Arc::new(MockCgroupFs::new());
        let aff = Arc::new(MockOsAffinityBackend::new());
        let base = "/mock/delegated";
        let controller = CgroupV2DomainController::new(base)
            .with_fs(fs.clone())
            .with_affinity_backend(aff);

        controller.place_worker(9001, "ephemeral", 0x003F).unwrap();
        let leaf = PathBuf::from(format!("{base}/engines/ephemeral"));
        assert!(fs.is_dir_created(&leaf));

        controller.remove_worker_domain("ephemeral").unwrap();
        assert_eq!(
            fs.write_history().last(),
            Some(&(leaf.join("cgroup.kill"), b"1\n".to_vec()))
        );
        assert_eq!(fs.removed_dirs(), vec![leaf.clone()]);
        assert!(!fs.is_dir_created(&leaf));

        // Idempotent when domain is already gone
        controller.remove_worker_domain("ephemeral").unwrap();
    }
}

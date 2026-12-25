//! Memory residency policy and bounded `RLIMIT_MEMLOCK` admission accounting.
//!
//! Supports per-model weight residency selection between fully locked RAM (`locked_ram`),
//! adaptive fallback to read-only `NVMe` `mmap` when locked RAM ceilings would be exceeded
//! (`adaptive_zero_copy_nvme`), and forced read-only `NVMe` `mmap` (`force_zero_copy_nvme`).
//! Mutable KV cache and scratch arenas remain strictly bounded against `RLIMIT_MEMLOCK`
//! and available RAM across all modes.

use core::fmt;
use core::str::FromStr;

use jero_core::K3Error;
use serde::{Deserialize, Serialize};

/// Environment variable propagating the requested [`MemoryResidencyMode`] to worker processes.
pub const ENV_JERO_RESIDENCY_MODE: &str = "JERO_RESIDENCY_MODE";

/// Environment variable matching `jero-engine`'s `--memory-mode` (`mlock`, `auto`, or `mmap`).
pub const ENV_JERO_ENGINE_MEMORY_MODE: &str = "JERO_ENGINE_MEMORY_MODE";

/// Controls whether read-only model checkpoint weights and derived tile blobs are pinned in
/// locked RAM or mapped read-only from `NVMe` storage without consuming `RLIMIT_MEMLOCK`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryResidencyMode {
    /// Pin read-only weights together with KV/scratch arenas under `RLIMIT_MEMLOCK` (default).
    #[default]
    LockedRam,
    /// Pin weights when weights plus locked arenas fit within memory bounds; otherwise fall back
    /// to read-only `NVMe` `mmap` for weights while keeping KV/scratch arenas strictly locked.
    AdaptiveZeroCopyNvme,
    /// Always map read-only weights from `NVMe` without counting them against `RLIMIT_MEMLOCK`,
    /// while keeping KV/scratch arenas strictly bounded and locked.
    ForceZeroCopyNvme,
}

impl MemoryResidencyMode {
    /// Returns the canonical `snake_case` mode identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LockedRam => "locked_ram",
            Self::AdaptiveZeroCopyNvme => "adaptive_zero_copy_nvme",
            Self::ForceZeroCopyNvme => "force_zero_copy_nvme",
        }
    }

    /// Returns the matching `jero-engine` `--memory-mode` value (`mlock`, `auto`, or `mmap`).
    #[must_use]
    pub const fn engine_memory_mode(self) -> &'static str {
        match self {
            Self::LockedRam => "mlock",
            Self::AdaptiveZeroCopyNvme => "auto",
            Self::ForceZeroCopyNvme => "mmap",
        }
    }

    /// Parses a residency mode identifier (case-insensitive `snake_case`, `kebab-case`, or
    /// `jero-engine` `--memory-mode` aliases `mlock` / `auto` / `mmap`).
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `raw` does not match a known mode.
    pub fn parse(raw: &str) -> Result<Self, K3Error> {
        let normalized = raw.trim().to_ascii_lowercase().replace('-', "_");
        match normalized.as_str() {
            "locked_ram" | "mlock" => Ok(Self::LockedRam),
            "adaptive_zero_copy_nvme" | "auto" => Ok(Self::AdaptiveZeroCopyNvme),
            "force_zero_copy_nvme" | "mmap" => Ok(Self::ForceZeroCopyNvme),
            _ => Err(K3Error::CapabilityMismatch {
                architecture: "memory_residency".to_owned(),
                reason: format!(
                    "unsupported memory residency mode '{raw}'; expected 'locked_ram', \
                     'adaptive_zero_copy_nvme', 'force_zero_copy_nvme', 'mlock', 'auto', or 'mmap'"
                ),
            }),
        }
    }

    /// Resolves the requested mode from [`ENV_JERO_RESIDENCY_MODE`], defaulting to
    /// [`Self::LockedRam`] when the variable is unset or blank.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if the variable is set to an invalid value.
    pub fn from_env() -> Result<Self, K3Error> {
        match std::env::var(ENV_JERO_RESIDENCY_MODE) {
            Ok(val) if !val.trim().is_empty() => Self::parse(&val),
            _ => Ok(Self::default()),
        }
    }
}

impl fmt::Display for MemoryResidencyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MemoryResidencyMode {
    type Err = K3Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Admission accounting summary produced by [`evaluate_residency_memlock_admission`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidencyAdmissionReport {
    /// Policy requested by the caller or placement record.
    pub requested_mode: MemoryResidencyMode,
    /// Concrete backing strategy selected (`LockedRam` or `ForceZeroCopyNvme`).
    pub effective_mode: MemoryResidencyMode,
    /// Total read-only weight or derived-tile bytes considered for residency.
    pub weight_bytes: u64,
    /// Mutable KV cache and scratch arena bytes that must remain locked.
    pub locked_arena_bytes: u64,
    /// Total bytes charged against `RLIMIT_MEMLOCK` and available RAM.
    pub locked_required_bytes: u64,
    /// Read-only weight bytes excluded from `RLIMIT_MEMLOCK` via `NVMe` `mmap`.
    pub nvme_mapped_weight_bytes: u64,
    /// Available physical memory ceiling passed to admission (`0` disables check).
    pub available_ram_bytes: u64,
    /// Process `RLIMIT_MEMLOCK` ceiling passed to admission (`0` disables check).
    pub memlock_ceiling_bytes: u64,
}

/// Resolves the concrete effective weight backing mode given the checkpoint weight footprint,
/// mandatory locked arena footprint, and `RLIMIT_MEMLOCK` ceiling.
///
/// Under [`MemoryResidencyMode::AdaptiveZeroCopyNvme`], returns
/// [`MemoryResidencyMode::ForceZeroCopyNvme`] when `memlock_ceiling_bytes > 0` and
/// `weight_bytes + locked_arena_bytes > memlock_ceiling_bytes`; otherwise returns
/// [`MemoryResidencyMode::LockedRam`].
#[must_use]
pub const fn resolve_effective_residency(
    weight_bytes: u64,
    locked_arena_bytes: u64,
    memlock_ceiling_bytes: u64,
    requested: MemoryResidencyMode,
) -> MemoryResidencyMode {
    match requested {
        MemoryResidencyMode::LockedRam => MemoryResidencyMode::LockedRam,
        MemoryResidencyMode::ForceZeroCopyNvme => MemoryResidencyMode::ForceZeroCopyNvme,
        MemoryResidencyMode::AdaptiveZeroCopyNvme => {
            let total = weight_bytes.saturating_add(locked_arena_bytes);
            if memlock_ceiling_bytes > 0 && total > memlock_ceiling_bytes {
                MemoryResidencyMode::ForceZeroCopyNvme
            } else {
                MemoryResidencyMode::LockedRam
            }
        }
    }
}

/// Evaluates bounded `RLIMIT_MEMLOCK` and available-RAM admission under `requested` residency.
///
/// Read-only weight bytes are excluded from locked memory accounting when the resolved mode is
/// [`MemoryResidencyMode::ForceZeroCopyNvme`]. Locked KV and scratch arena bytes are always
/// strictly enforced and fail closed with [`K3Error::InsufficientLockableMemory`] when exceeding
/// either `memlock_ceiling_bytes` or `available_ram_bytes`.
///
/// # Errors
/// Returns [`K3Error::InsufficientLockableMemory`] when required locked bytes exceed bounds.
pub fn evaluate_residency_memlock_admission(
    weight_bytes: u64,
    locked_arena_bytes: u64,
    available_ram_bytes: u64,
    memlock_ceiling_bytes: u64,
    requested: MemoryResidencyMode,
) -> Result<ResidencyAdmissionReport, K3Error> {
    let effective_ceiling = match (memlock_ceiling_bytes > 0, available_ram_bytes > 0) {
        (true, true) => memlock_ceiling_bytes.min(available_ram_bytes),
        (true, false) => memlock_ceiling_bytes,
        (false, true) => available_ram_bytes,
        (false, false) => 0,
    };

    let effective_mode = resolve_effective_residency(
        weight_bytes,
        locked_arena_bytes,
        effective_ceiling,
        requested,
    );

    let (charged_weight_bytes, nvme_mapped_weight_bytes) = match effective_mode {
        MemoryResidencyMode::LockedRam => (weight_bytes, 0),
        MemoryResidencyMode::ForceZeroCopyNvme | MemoryResidencyMode::AdaptiveZeroCopyNvme => {
            (0, weight_bytes)
        }
    };

    let locked_required_bytes = charged_weight_bytes.saturating_add(locked_arena_bytes);

    if (memlock_ceiling_bytes > 0 && locked_required_bytes > memlock_ceiling_bytes)
        || (available_ram_bytes > 0 && locked_required_bytes > available_ram_bytes)
    {
        return Err(K3Error::InsufficientLockableMemory {
            required_bytes: locked_required_bytes,
            weight_bytes: charged_weight_bytes,
            kv_bytes: locked_arena_bytes,
            available_bytes: available_ram_bytes,
            rlimit_memlock_bytes: memlock_ceiling_bytes,
        });
    }

    Ok(ResidencyAdmissionReport {
        requested_mode: requested,
        effective_mode,
        weight_bytes,
        locked_arena_bytes,
        locked_required_bytes,
        nvme_mapped_weight_bytes,
        available_ram_bytes,
        memlock_ceiling_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_memory_residency_mode_parse_display_serde() {
        assert_eq!(
            MemoryResidencyMode::default(),
            MemoryResidencyMode::LockedRam
        );

        let cases = [
            (MemoryResidencyMode::LockedRam, "locked_ram", "mlock"),
            (
                MemoryResidencyMode::AdaptiveZeroCopyNvme,
                "adaptive_zero_copy_nvme",
                "auto",
            ),
            (
                MemoryResidencyMode::ForceZeroCopyNvme,
                "force_zero_copy_nvme",
                "mmap",
            ),
        ];

        for (mode, expected, engine_alias) in cases {
            assert_eq!(mode.as_str(), expected);
            assert_eq!(mode.engine_memory_mode(), engine_alias);
            assert_eq!(mode.to_string(), expected);
            assert_eq!(MemoryResidencyMode::parse(expected).unwrap(), mode);
            assert_eq!(MemoryResidencyMode::parse(engine_alias).unwrap(), mode);
            assert_eq!(expected.parse::<MemoryResidencyMode>().unwrap(), mode);
            let kebab = expected.replace('_', "-");
            assert_eq!(MemoryResidencyMode::parse(&kebab).unwrap(), mode);
            let upper = format!("  {}  ", expected.to_ascii_uppercase());
            assert_eq!(MemoryResidencyMode::parse(&upper).unwrap(), mode);

            let json = serde_json::to_string(&mode).unwrap();
            assert_eq!(json, format!("\"{expected}\""));
            let decoded: MemoryResidencyMode = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, mode);
        }

        let err = MemoryResidencyMode::parse("invalid_mode").unwrap_err();
        assert!(matches!(err, K3Error::CapabilityMismatch { .. }));
    }

    #[test]
    fn test_resolve_effective_residency() {
        let mib = 1024 * 1024_u64;

        assert_eq!(
            resolve_effective_residency(
                64 * mib,
                8 * mib,
                32 * mib,
                MemoryResidencyMode::LockedRam
            ),
            MemoryResidencyMode::LockedRam
        );
        assert_eq!(
            resolve_effective_residency(
                8 * mib,
                4 * mib,
                64 * mib,
                MemoryResidencyMode::ForceZeroCopyNvme
            ),
            MemoryResidencyMode::ForceZeroCopyNvme
        );
        assert_eq!(
            resolve_effective_residency(
                16 * mib,
                8 * mib,
                32 * mib,
                MemoryResidencyMode::AdaptiveZeroCopyNvme
            ),
            MemoryResidencyMode::LockedRam
        );
        assert_eq!(
            resolve_effective_residency(
                32 * mib,
                8 * mib,
                32 * mib,
                MemoryResidencyMode::AdaptiveZeroCopyNvme
            ),
            MemoryResidencyMode::ForceZeroCopyNvme
        );
        // Unbounded ceiling (0) stays locked under AdaptiveZeroCopyNvme
        assert_eq!(
            resolve_effective_residency(
                32 * mib,
                8 * mib,
                0,
                MemoryResidencyMode::AdaptiveZeroCopyNvme
            ),
            MemoryResidencyMode::LockedRam
        );
    }

    #[test]
    fn test_evaluate_residency_memlock_admission_policies() {
        let mib = 1024 * 1024_u64;

        // LockedRam fails when weights + arena exceed ceiling
        let err_locked = evaluate_residency_memlock_admission(
            40 * mib,
            8 * mib,
            128 * mib,
            44 * mib,
            MemoryResidencyMode::LockedRam,
        )
        .unwrap_err();
        assert!(matches!(
            err_locked,
            K3Error::InsufficientLockableMemory {
                required_bytes,
                weight_bytes,
                kv_bytes,
                ..
            } if required_bytes == 48 * mib && weight_bytes == 40 * mib && kv_bytes == 8 * mib
        ));

        // AdaptiveZeroCopyNvme fits within ceiling -> stays LockedRam
        let fit = evaluate_residency_memlock_admission(
            24 * mib,
            8 * mib,
            128 * mib,
            44 * mib,
            MemoryResidencyMode::AdaptiveZeroCopyNvme,
        )
        .unwrap();
        assert_eq!(
            fit.requested_mode,
            MemoryResidencyMode::AdaptiveZeroCopyNvme
        );
        assert_eq!(fit.effective_mode, MemoryResidencyMode::LockedRam);
        assert_eq!(fit.locked_required_bytes, 32 * mib);
        assert_eq!(fit.nvme_mapped_weight_bytes, 0);

        // AdaptiveZeroCopyNvme falls back when weights + arena exceed ceiling
        let fallback = evaluate_residency_memlock_admission(
            40 * mib,
            8 * mib,
            128 * mib,
            44 * mib,
            MemoryResidencyMode::AdaptiveZeroCopyNvme,
        )
        .unwrap();
        assert_eq!(
            fallback.effective_mode,
            MemoryResidencyMode::ForceZeroCopyNvme
        );
        assert_eq!(fallback.locked_required_bytes, 8 * mib);
        assert_eq!(fallback.nvme_mapped_weight_bytes, 40 * mib);

        // AdaptiveZeroCopyNvme also falls back when available RAM is tighter than memlock ceiling
        let ram_tight = evaluate_residency_memlock_admission(
            40 * mib,
            8 * mib,
            32 * mib,
            128 * mib,
            MemoryResidencyMode::AdaptiveZeroCopyNvme,
        )
        .unwrap();
        assert_eq!(
            ram_tight.effective_mode,
            MemoryResidencyMode::ForceZeroCopyNvme
        );
        assert_eq!(ram_tight.locked_required_bytes, 8 * mib);

        // ForceZeroCopyNvme excludes weights even when total fits
        let forced = evaluate_residency_memlock_admission(
            24 * mib,
            8 * mib,
            128 * mib,
            64 * mib,
            MemoryResidencyMode::ForceZeroCopyNvme,
        )
        .unwrap();
        assert_eq!(
            forced.effective_mode,
            MemoryResidencyMode::ForceZeroCopyNvme
        );
        assert_eq!(forced.locked_required_bytes, 8 * mib);
        assert_eq!(forced.nvme_mapped_weight_bytes, 24 * mib);

        // Locked arena exceeding memlock ceiling MUST fail closed under both NVMe modes
        for mode in [
            MemoryResidencyMode::AdaptiveZeroCopyNvme,
            MemoryResidencyMode::ForceZeroCopyNvme,
        ] {
            let err =
                evaluate_residency_memlock_admission(40 * mib, 16 * mib, 128 * mib, 12 * mib, mode)
                    .unwrap_err();
            assert!(matches!(
                err,
                K3Error::InsufficientLockableMemory {
                    required_bytes,
                    weight_bytes: 0,
                    kv_bytes,
                    ..
                } if required_bytes == 16 * mib && kv_bytes == 16 * mib
            ));
        }
    }
}

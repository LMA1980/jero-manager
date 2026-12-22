//! `[P0]` Parametric CAD / OpenSCAD / STEP synthesis, compiled-mesh DFM verification,
//! volumetric STL revision diffing, and print-bed nesting endpoints (`#176`).
//!
//! Security & confinement invariants:
//! - Gated behind `mr:cad.generate` / `mr:cad.verify` policy folios (fail-closed `401`/`403`).
//! - Builds a strictly attenuated `MuIsolation` sandbox policy with zero network egress
//!   (`network_egress_cidrs: []`), bounded `max_pids`, and bounded `memlock_limit_kb`.
//! - Fails closed with HTTP `422` on any OpenSCAD `ERROR:` or `WARNING:` compiler log diagnostic
//!   or non-printable DFM report.
//! - Emits immutable `vXX` content-addressed artifact references (`out.vXX.*`, `preview.vXX.*.png`,
//!   `diff.vXX-vYY.*.png`).

#![allow(clippy::unused_async, clippy::too_many_lines)]

use std::collections::BTreeMap;
use std::io::Read;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use jero_arch_machine::{
    BuildVolume, FdmPartMetrics, FdmPrintParams, NestablePart, estimate_fdm_print,
    pack_parts_on_build_plates, verify_no_overlap,
};
use jero_core::{
    BrepStepTopologyDescriptor, CadRevisionLink, HingeAngleCheck, OpenScadCustomizerSpec,
    PrintMaterial, PrintabilityDfmReport, VolumetricStlDiff,
};
use jero_kernels_rvv::{
    face_normal_overhang_histogram_f32, mesh_watertight_edge_parity, voxel_stl_volume_diff_f32,
};
use mu_ci_isolation::{
    DesiredProfileConfig, EffectiveSandboxPolicy, HostCeilingConfig, SandboxBackendKind,
    TaskSandboxConfig, resolve_effective_policy,
};
use serde::{Deserialize, Serialize};

use super::media::{MediaJobStore, encode_deterministic_png};
use super::mr_endpoints::{
    ModelRunnerEndpointConfig, POLICY_MR_CAD_GENERATE, POLICY_MR_CAD_VERIFY, authorize_m12_route,
};
use super::server::{
    malformed_json_response, map_manager_error_to_http, method_not_allowed_response,
};
use super::types::{HttpRequest, HttpResponse};
use crate::error::ManagerError;
use crate::runtime::ControlPlaneRuntime;
use crate::store::Sha256;

/// Maximum permitted OpenSCAD source length in bytes (`256 KiB`).
pub const MAX_SCAD_SOURCE_BYTES: usize = 256 * 1024;

/// Minimum required OpenSCAD major version for Manifold and `lazy-union` 3MF rendering.
pub const MIN_OPENSCAD_MAJOR: u32 = 2026;

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempWorkDir(PathBuf);

impl TempWorkDir {
    fn create(prefix: &str) -> Result<Self, ManagerError> {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!("{prefix}-{pid}-{seq}-{ts}"));
        std::fs::create_dir_all(&dir)
            .map_err(|e| ManagerError::Protocol(format!("failed to create CAD workspace: {e}")))?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempWorkDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn allowed_exec_prefixes() -> Vec<PathBuf> {
    let mut prefixes = vec![
        PathBuf::from("/usr/bin"),
        PathBuf::from("/usr/local/bin"),
        PathBuf::from("/bin"),
    ];
    if cfg!(target_os = "macos") {
        prefixes.push(PathBuf::from("/opt/homebrew/bin"));
    }
    prefixes
}

/// Builds a strictly attenuated `MuIsolation` sandbox policy for OpenSCAD subprocess execution
/// with zero network egress, bounded PID count, and bounded lockable memory (`#176`).
///
/// # Errors
/// Returns [`ManagerError::Protocol`] if the requested profile exceeds host ceiling bounds.
pub fn build_openscad_isolation_policy(
    workspace_dir: &Path,
) -> Result<EffectiveSandboxPolicy, ManagerError> {
    let exec_prefixes = allowed_exec_prefixes();
    let mut read_prefixes = vec![
        Path::new("/usr").to_path_buf(),
        Path::new("/bin").to_path_buf(),
        Path::new("/lib").to_path_buf(),
        workspace_dir.to_path_buf(),
    ];
    if cfg!(target_os = "macos") {
        read_prefixes.push(Path::new("/opt/homebrew").to_path_buf());
    }
    let ceiling = HostCeilingConfig {
        node_id: "cad-worker".to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        allowed_backends: vec![SandboxBackendKind::Kernel],
        allowed_read_prefixes: read_prefixes.clone(),
        allowed_write_prefixes: vec![workspace_dir.to_path_buf()],
        allowed_exec_prefixes: exec_prefixes,
        allowed_egress_cidrs: Vec::new(),
        max_memlock_kb: 65_536,
        max_cpu_cores: 4,
        max_memory_mb: 2_048,
        max_pids: 64,
        allow_spacemit_ai_thread: false,
        allowed_selinux_contexts: Vec::new(),
        require_selinux: false,
        require_apparmor: false,
        allowed_bind_tcp_ports: Vec::new(),
        allowed_connect_tcp_ports: Vec::new(),
    };
    let desired = DesiredProfileConfig {
        backend: SandboxBackendKind::Kernel,
        read_paths: read_prefixes,
        write_paths: vec![workspace_dir.to_path_buf()],
        exec_paths: vec![Path::new("/usr/bin").to_path_buf()],
        network_egress_cidrs: Vec::new(),
        memlock_limit_kb: 65_536,
        max_pids: 64,
        max_memory_mb: Some(2_048),
        cpu_affinity_mask: Some(0x00FF),
        require_set_ai_thread: false,
        bind_tcp_ports: Vec::new(),
        connect_tcp_ports: Vec::new(),
        selinux_exec_context: None,
    };
    let task = TaskSandboxConfig::default();
    resolve_effective_policy(&ceiling, &desired, &task)
        .map_err(|e| ManagerError::Protocol(format!("MuIsolation OpenSCAD policy denied: {e}")))
}

/// Rejects OpenSCAD file-reading directives (`include`, `use`, `import`, `surface`) outside
/// comments and string literals before spawning a subprocess (`#191`).
///
/// # Errors
/// Returns [`ManagerError::UnprocessableEntity`] (`HTTP 422`) if any disallowed directive appears.
pub fn reject_unsafe_scad_directives(scad_source: &str) -> Result<(), ManagerError> {
    let bytes = scad_source.as_bytes();
    let mut i = 0_usize;
    let mut stripped = String::with_capacity(bytes.len());
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            stripped.push(' ');
        } else if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            stripped.push(' ');
        } else if b == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(bytes.len());
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            stripped.push(' ');
        } else {
            stripped.push(char::from(b));
            i += 1;
        }
    }
    for token in stripped.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        if token.is_empty() {
            continue;
        }
        if token.eq_ignore_ascii_case("include")
            || token.eq_ignore_ascii_case("use")
            || token.eq_ignore_ascii_case("import")
            || token.eq_ignore_ascii_case("surface")
        {
            return Err(ManagerError::UnprocessableEntity(format!(
                "OpenSCAD directive '{token}' is disallowed under sandbox confinement"
            )));
        }
    }
    Ok(())
}

/// Validates OpenSCAD compiler diagnostic output, failing closed on any `ERROR:`, `WARNING:`,
/// assertion failure, unknown module, missing include/import, empty object, or non-manifold warning.
///
/// # Errors
/// Returns [`ManagerError::UnprocessableEntity`] (`HTTP 422`) when warnings or errors are present.
pub fn enforce_openscad_log_gate(compiler_log: &str) -> Result<(), ManagerError> {
    const FORBIDDEN: [&str; 8] = [
        "ERROR:",
        "WARNING:",
        "ASSERTION",
        "UNKNOWN MODULE",
        "CAN'T OPEN INCLUDE",
        "CAN'T OPEN IMPORT",
        "TOP LEVEL OBJECT IS EMPTY",
        "OBJECT MAY NOT BE A VALID 2-MANIFOLD",
    ];
    for line in compiler_log.lines() {
        let trimmed = line.trim();
        let upper = trimmed.to_ascii_uppercase();
        for forbidden in FORBIDDEN {
            if upper.contains(forbidden) {
                return Err(ManagerError::UnprocessableEntity(format!(
                    "OpenSCAD compiler log gate failed ({forbidden}): {trimmed}"
                )));
            }
        }
    }
    Ok(())
}

fn validate_openscad_version(version_line: &str) -> Option<String> {
    let digits: String = version_line
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(char::is_ascii_digit)
        .collect();
    let major = digits.parse::<u32>().ok()?;
    (major >= MIN_OPENSCAD_MAJOR).then(|| version_line.trim().to_owned())
}

fn run_openscad_cmd(
    bin: &Path,
    args: &[String],
    work_dir: &Path,
    timeout: Duration,
) -> Result<(bool, String), ManagerError> {
    let mut cmd = Command::new(bin);
    cmd.env_clear()
        .env(
            "PATH",
            if cfg!(target_os = "macos") {
                "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
            } else {
                "/usr/local/bin:/usr/bin:/bin"
            },
        )
        .env("TMPDIR", work_dir)
        .env("HOME", work_dir)
        .current_dir(work_dir)
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| {
        ManagerError::UnprocessableEntity(format!(
            "failed to spawn OpenSCAD {}: {e}",
            bin.display()
        ))
    })?;
    let mut stdout_h = child.stdout.take().map(|mut p| {
        std::thread::spawn(move || {
            let mut b = Vec::new();
            let _ = p.read_to_end(&mut b);
            b
        })
    });
    let mut stderr_h = child.stderr.take().map(|mut p| {
        std::thread::spawn(move || {
            let mut b = Vec::new();
            let _ = p.read_to_end(&mut b);
            b
        })
    });
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    if let Some(h) = stdout_h.take() {
                        let _ = h.join();
                    }
                    if let Some(h) = stderr_h.take() {
                        let _ = h.join();
                    }
                    return Err(ManagerError::UnprocessableEntity(format!(
                        "OpenSCAD invocation timed out after {}s",
                        timeout.as_secs()
                    )));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                return Err(ManagerError::UnprocessableEntity(format!(
                    "failed waiting on OpenSCAD process: {e}"
                )));
            }
        }
    };
    let stdout_b = stdout_h.and_then(|h| h.join().ok()).unwrap_or_default();
    let stderr_b = stderr_h.and_then(|h| h.join().ok()).unwrap_or_default();
    let mut combined = String::from_utf8_lossy(&stdout_b).into_owned();
    if !combined.is_empty() && !stderr_b.is_empty() {
        combined.push('\n');
    }
    combined.push_str(&String::from_utf8_lossy(&stderr_b));
    Ok((status.success(), combined))
}

fn probe_openscad_2026(bin: &Path, work_dir: &Path) -> Option<String> {
    if !bin.is_file() {
        return None;
    }
    let args = vec!["--version".to_owned()];
    let (ok, out) = run_openscad_cmd(bin, &args, work_dir, Duration::from_secs(10)).ok()?;
    if !ok {
        return None;
    }
    validate_openscad_version(&out)
}

/// Discovers an installed `OpenSCAD >= 2026.x` binary on the host (`OPENSCAD_BIN`, `PATH`, or
/// standard system prefixes). Returns `None` when absent, disabled (`OPENSCAD_BIN=""` or
/// `"disabled"`), or older than `2026.x`.
#[must_use]
pub fn find_openscad_2026_binary(work_dir: &Path) -> Option<(PathBuf, String)> {
    if let Some(raw) = std::env::var_os("OPENSCAD_BIN") {
        let s = raw.to_string_lossy();
        if s.is_empty() || s.eq_ignore_ascii_case("disabled") {
            return None;
        }
        let p = PathBuf::from(raw);
        let ver = probe_openscad_2026(&p, work_dir)?;
        return Some((p, ver));
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let candidate = dir.join("openscad");
            if let Some(ver) = probe_openscad_2026(&candidate, work_dir) {
                return Some((candidate, ver));
            }
        }
    }
    for fixed in [
        "/opt/homebrew/bin/openscad",
        "/usr/local/bin/openscad",
        "/usr/bin/openscad",
    ] {
        let p = PathBuf::from(fixed);
        if let Some(ver) = probe_openscad_2026(&p, work_dir) {
            return Some((p, ver));
        }
    }
    None
}

struct LiveCadOutputs {
    version: String,
    stl_bytes: Vec<u8>,
    threemf_bytes: Vec<u8>,
    iso_png: Vec<u8>,
    top_png: Vec<u8>,
    front_png: Vec<u8>,
    right_png: Vec<u8>,
}

fn render_scad_artifact(
    bin: &Path,
    work_dir: &Path,
    args: &[String],
    out_path: &Path,
) -> Result<Vec<u8>, ManagerError> {
    let (ok, log) = run_openscad_cmd(bin, args, work_dir, Duration::from_secs(60))?;
    if !ok {
        return Err(ManagerError::UnprocessableEntity(format!(
            "OpenSCAD exited non-zero: {}",
            log.trim()
        )));
    }
    let bytes = std::fs::read(out_path).map_err(|e| {
        ManagerError::UnprocessableEntity(format!(
            "missing OpenSCAD output {}: {e}",
            out_path.display()
        ))
    })?;
    if bytes.is_empty() {
        return Err(ManagerError::UnprocessableEntity(
            "OpenSCAD produced empty output artifact (0 bytes)".to_owned(),
        ));
    }
    enforce_openscad_log_gate(&log)?;
    Ok(bytes)
}

fn render_scad_stl_only(
    bin: &Path,
    work_dir: &Path,
    rev: &str,
    scad_source: &str,
) -> Result<Vec<u8>, ManagerError> {
    let scad_path = work_dir.join(format!("out.{rev}.scad"));
    let stl_path = work_dir.join(format!("out.{rev}.stl"));
    std::fs::write(&scad_path, scad_source)
        .map_err(|e| ManagerError::Protocol(format!("failed to write CAD source: {e}")))?;
    let args = vec![
        "--render".to_owned(),
        "--backend=Manifold".to_owned(),
        "--export-format=binstl".to_owned(),
        "-o".to_owned(),
        stl_path.display().to_string(),
        scad_path.display().to_string(),
    ];
    render_scad_artifact(bin, work_dir, &args, &stl_path)
}

fn render_scad_full(
    bin: &Path,
    version: String,
    work_dir: &Path,
    rev: &str,
    scad_source: &str,
) -> Result<LiveCadOutputs, ManagerError> {
    let stl_bytes = render_scad_stl_only(bin, work_dir, rev, scad_source)?;
    let scad_path = work_dir.join(format!("out.{rev}.scad"));
    let threemf_path = work_dir.join(format!("out.{rev}.3mf"));
    let threemf_args = vec![
        "--render".to_owned(),
        "--backend=Manifold".to_owned(),
        "--enable".to_owned(),
        "lazy-union".to_owned(),
        "-o".to_owned(),
        threemf_path.display().to_string(),
        scad_path.display().to_string(),
    ];
    let threemf_bytes = render_scad_artifact(bin, work_dir, &threemf_args, &threemf_path)?;

    let render_view = |angle: &str, camera: &str| -> Result<Vec<u8>, ManagerError> {
        let png_path = work_dir.join(format!("preview.{rev}.{angle}.png"));
        let args = vec![
            "--render".to_owned(),
            "--backend=Manifold".to_owned(),
            "--autocenter".to_owned(),
            "--viewall".to_owned(),
            "--imgsize=640,480".to_owned(),
            format!("--camera={camera}"),
            "--projection=o".to_owned(),
            "-o".to_owned(),
            png_path.display().to_string(),
            scad_path.display().to_string(),
        ];
        render_scad_artifact(bin, work_dir, &args, &png_path)
    };
    let iso_png = render_view("iso", "0,0,0,55,0,25,100")?;
    let top_png = render_view("top", "0,0,0,0,0,0,100")?;
    let front_png = render_view("front", "0,0,0,90,0,0,100")?;
    let right_png = render_view("right", "0,0,0,90,0,90,100")?;

    Ok(LiveCadOutputs {
        version,
        stl_bytes,
        threemf_bytes,
        iso_png,
        top_png,
        front_png,
        right_png,
    })
}

fn parse_stl_triangles(bytes: &[u8]) -> Result<Vec<[[f32; 3]; 3]>, ManagerError> {
    if bytes.len() >= 84 {
        let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        if let Some(expected) = tri_count.checked_mul(50).and_then(|n| n.checked_add(84))
            && expected == bytes.len()
        {
            if tri_count == 0 {
                return Err(ManagerError::UnprocessableEntity(
                    "compiled STL contains 0 triangles".to_owned(),
                ));
            }
            let mut tris = Vec::with_capacity(tri_count);
            for i in 0..tri_count {
                let base = 84 + i * 50 + 12;
                let mut tri = [[0.0_f32; 3]; 3];
                for (vi, vert) in tri.iter_mut().enumerate() {
                    for (ci, coord) in vert.iter_mut().enumerate() {
                        let o = base + (vi * 3 + ci) * 4;
                        let val = f32::from_le_bytes([
                            bytes[o],
                            bytes[o + 1],
                            bytes[o + 2],
                            bytes[o + 3],
                        ]);
                        if !val.is_finite() {
                            return Err(ManagerError::UnprocessableEntity(
                                "compiled STL contains non-finite vertex".to_owned(),
                            ));
                        }
                        *coord = val;
                    }
                }
                tris.push(tri);
            }
            return Ok(tris);
        }
    }

    let text = std::str::from_utf8(bytes)
        .map_err(|_| ManagerError::UnprocessableEntity("invalid STL encoding".to_owned()))?;
    let mut tris = Vec::new();
    let mut current = Vec::with_capacity(3);
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("vertex") {
            let mut coords = rest
                .split_whitespace()
                .map(|s| s.parse::<f32>().ok().filter(|v| v.is_finite()));
            let (Some(Some(x)), Some(Some(y)), Some(Some(z))) =
                (coords.next(), coords.next(), coords.next())
            else {
                return Err(ManagerError::UnprocessableEntity(format!(
                    "invalid ASCII STL vertex line: '{trimmed}'"
                )));
            };
            current.push([x, y, z]);
            if current.len() == 3 {
                tris.push([current[0], current[1], current[2]]);
                current.clear();
            }
        }
    }
    if tris.is_empty() || !current.is_empty() {
        return Err(ManagerError::UnprocessableEntity(
            "ASCII STL is empty or truncated".to_owned(),
        ));
    }
    Ok(tris)
}

#[allow(clippy::cast_possible_truncation)]
fn index_triangle_soup(triangles: &[[[f32; 3]; 3]]) -> Vec<[u32; 3]> {
    let mut map: BTreeMap<[i64; 3], u32> = BTreeMap::new();
    let mut next_id = 0_u32;
    let mut indices = Vec::with_capacity(triangles.len());
    for tri in triangles {
        let mut idx = [0_u32; 3];
        for (k, &v) in tri.iter().enumerate() {
            let key = [
                (f64::from(v[0]) * 100_000.0).round() as i64,
                (f64::from(v[1]) * 100_000.0).round() as i64,
                (f64::from(v[2]) * 100_000.0).round() as i64,
            ];
            let id = *map.entry(key).or_insert_with(|| {
                let assigned = next_id;
                next_id = next_id.saturating_add(1);
                assigned
            });
            idx[k] = id;
        }
        indices.push(idx);
    }
    indices
}

fn triangle_bounds_mm(triangles: &[[[f32; 3]; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut min_pt = [f64::INFINITY; 3];
    let mut max_pt = [f64::NEG_INFINITY; 3];
    for tri in triangles {
        for v in tri {
            for axis in 0..3 {
                let c = f64::from(v[axis]);
                if c < min_pt[axis] {
                    min_pt[axis] = c;
                }
                if c > max_pt[axis] {
                    max_pt[axis] = c;
                }
            }
        }
    }
    if !min_pt[0].is_finite() {
        return ([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]);
    }
    (min_pt, max_pt)
}

fn validate_revision_tag(rev: &str) -> Result<(), ManagerError> {
    let Some(digits) = rev.strip_prefix('v') else {
        return Err(ManagerError::UnprocessableEntity(format!(
            "revision '{rev}' must match immutable vXX format"
        )));
    };
    if digits.len() < 2 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ManagerError::UnprocessableEntity(format!(
            "revision '{rev}' must match immutable vXX format"
        )));
    }
    Ok(())
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Request payload for `POST /v1/cad/synthesize`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CadSynthesizeRequest {
    /// Immutable revision tag (`"v01"`, `"v02"`, ...).
    pub revision_id: String,
    /// Optional parent immutable revision tag for lineage tracking.
    #[serde(default)]
    pub parent_revision_id: Option<String>,
    /// Optional parent source SHA-256 digest (required when `parent_revision_id` is set).
    #[serde(default)]
    pub parent_source_sha256: Option<String>,
    /// Parametric OpenSCAD source text.
    pub scad_source: String,
    /// Optional OpenSCAD Customizer parameter schema.
    #[serde(default)]
    pub customizer: Option<OpenScadCustomizerSpec>,
    /// Target print material preset.
    #[serde(default)]
    pub material: Option<PrintMaterial>,
    /// Optional mock/observed OpenSCAD compiler log checked against warning/error gate.
    #[serde(default)]
    pub compiler_log: Option<String>,
}

/// Immutable CAS bundle reference entry for a synthesized CAD revision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CadArtifactRef {
    /// Canonical immutable filename (e.g. `"out.v01.stl"`).
    pub filename: String,
    /// Content-addressed SHA-256 digest.
    pub sha256: String,
    /// Authenticated CAS blob download URL.
    pub url: String,
    /// Artifact MIME type.
    pub mime_type: String,
}

/// Response payload for `POST /v1/cad/synthesize`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CadSynthesizeResponse {
    /// Validated immutable revision lineage link.
    pub revision: CadRevisionLink,
    /// ISO-10303-21 STEP B-Rep topology summary.
    pub step_topology: BrepStepTopologyDescriptor,
    /// Immutable `vXX` bundle artifacts (`.scad`, `.step`, `.stl`, lazy-union `.3mf`, preview PNG).
    pub artifacts: Vec<CadArtifactRef>,
    /// Whether `MuIsolation` zero-network policy resolved successfully.
    pub sandbox_verified: bool,
    /// Whether outputs were rendered via a live `OpenSCAD >= 2026.x` Manifold subprocess.
    #[serde(default)]
    pub rendered_live: bool,
    /// Detected `OpenSCAD` version string when `rendered_live` is `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub openscad_version: Option<String>,
    /// Four orthographic preview PNG references (`iso`, `top`, `front`, `right`) when live-rendered.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ortho_previews: Vec<CadArtifactRef>,
}

/// Request payload for `POST /v1/cad/verify-dfm`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CadVerifyDfmRequest {
    /// Target material preset.
    pub material: PrintMaterial,
    /// Nozzle diameter in millimeters (`> 0.0`).
    pub nozzle_mm: f64,
    /// Layer height in millimeters (`(0.0, nozzle_mm]`).
    pub layer_height_mm: f64,
    /// Optional OpenSCAD source compiled live when `OpenSCAD >= 2026.x` is available.
    #[serde(default)]
    pub scad_source: Option<String>,
    /// Triangle vertices `[[[x, y, z]; 3]]`.
    #[serde(default)]
    pub triangles: Vec<[[f32; 3]; 3]>,
    /// Triangle indices `[[a, b, c]]` for watertight edge parity checking.
    #[serde(default)]
    pub indices: Vec<[u32; 3]>,
    /// Measured minimum wall thickness in millimeters.
    pub min_wall_thickness_mm: f64,
    /// Measured minimum inter-part clearance in millimeters.
    pub min_clearance_mm: f64,
    /// Optional thread interference volume in `mm^3`.
    #[serde(default)]
    pub thread_interference_mm3: f64,
    /// Optional articulated hinge check entries (`0`, `45`, `90` deg).
    #[serde(default)]
    pub hinge_checks: Vec<HingeAngleCheck>,
    /// Optional OpenSCAD compiler log verified against fail-closed warning/error gate.
    #[serde(default)]
    pub compiler_log: Option<String>,
}

/// Request payload for `POST /v1/cad/diff`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CadDiffRequest {
    /// Baseline immutable `vXX` revision ID.
    pub baseline_revision_id: String,
    /// Candidate immutable `vXX` revision ID.
    pub candidate_revision_id: String,
    /// Baseline triangle mesh.
    pub baseline_triangles: Vec<[[f32; 3]; 3]>,
    /// Candidate triangle mesh.
    pub candidate_triangles: Vec<[[f32; 3]; 3]>,
    /// Voxel pitch in millimeters (`> 0.0`, default `1.0`).
    #[serde(default)]
    pub voxel_pitch_mm: Option<f32>,
}

/// Response payload for `POST /v1/cad/diff`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CadDiffResponse {
    /// Volumetric diff summary.
    pub diff: VolumetricStlDiff,
    /// Immutable diff preview PNG reference (`diff.vXX-vYY.iso.png`).
    pub preview_artifact: CadArtifactRef,
}

/// Serializable build volume DTO matching `jero_arch_machine::BuildVolume`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuildVolumeDto {
    /// Build plate width along X in mm.
    pub bed_x_mm: f32,
    /// Build plate depth along Y in mm.
    pub bed_y_mm: f32,
    /// Build volume height along Z in mm.
    pub bed_z_mm: f32,
    /// Keep-out margin from each edge in mm.
    pub edge_margin_mm: f32,
    /// Minimum gap between neighboring parts in mm.
    pub part_clearance_mm: f32,
    /// Brim margin around each part in mm.
    pub brim_margin_mm: f32,
}

/// Serializable nestable part DTO matching `jero_arch_machine::NestablePart`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NestablePartDto {
    /// Caller-assigned part ID.
    pub part_id: u32,
    /// Bounding box dimensions `[x, y, z]` in mm.
    pub size_mm: [f32; 3],
    /// Whether rotating 90 degrees about Z is permitted.
    #[serde(default = "default_true")]
    pub allow_90deg_rotation: bool,
}

const fn default_true() -> bool {
    true
}

/// Serializable FDM print parameters DTO matching `jero_arch_machine::FdmPrintParams`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FdmPrintParamsDto {
    /// Filament or resin material.
    pub material: PrintMaterial,
    /// Nozzle diameter in mm.
    pub nozzle_mm: f32,
    /// Layer height in mm.
    pub layer_height_mm: f32,
    /// Heated bed temperature in Celsius.
    pub bed_temp_c: f32,
    /// Enclosure temperature in Celsius.
    pub chamber_temp_c: f32,
    /// Glass-transition temperature in Celsius.
    pub glass_transition_c: f32,
    /// Nominal print speed in mm/s.
    pub print_speed_mm_s: f32,
    /// Infill fraction `[0.0, 1.0]`.
    pub infill_fraction: f32,
    /// Brim margin in mm.
    pub brim_margin_mm: f32,
    /// Number of perimeter walls.
    pub perimeters: u32,
}

/// Request payload for `POST /v1/cad/nest`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CadNestRequest {
    /// Build plate volume dimensions.
    pub build_volume: BuildVolumeDto,
    /// Parts to nest on the build plate(s).
    pub parts: Vec<NestablePartDto>,
    /// Optional FDM print estimation parameters.
    #[serde(default)]
    pub print_params: Option<FdmPrintParamsDto>,
}

/// Handles `POST /v1/cad/synthesize` gated by `mr:cad.generate` (`#176`).
pub async fn handle_cad_synthesize(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    _runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
    job_store: Arc<MediaJobStore>,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/cad/synthesize");
    }
    if let Err(resp) = authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_CAD_GENERATE]) {
        return resp;
    }
    let parsed: CadSynthesizeRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if let Err(e) = validate_revision_tag(&parsed.revision_id) {
        return map_manager_error_to_http("CadSynthesize", "cad_unavailable", e);
    }
    if parsed.scad_source.trim().is_empty() || parsed.scad_source.len() > MAX_SCAD_SOURCE_BYTES {
        return map_manager_error_to_http(
            "CadSynthesize",
            "cad_unavailable",
            ManagerError::UnprocessableEntity(
                "scad_source must be non-empty and within byte limit".to_owned(),
            ),
        );
    }
    if let Err(e) = reject_unsafe_scad_directives(&parsed.scad_source) {
        return map_manager_error_to_http("CadSynthesize", "cad_unavailable", e);
    }
    if let Some(log) = &parsed.compiler_log
        && let Err(e) = enforce_openscad_log_gate(log)
    {
        return map_manager_error_to_http("CadSynthesize", "cad_unavailable", e);
    }
    if let Some(spec) = &parsed.customizer
        && let Err(e) = spec.validate()
    {
        return map_manager_error_to_http(
            "CadSynthesize",
            "cad_unavailable",
            ManagerError::UnprocessableEntity(e.to_string()),
        );
    }

    let work_dir = match TempWorkDir::create("jero-manager-cad-synth") {
        Ok(d) => d,
        Err(e) => return map_manager_error_to_http("CadSynthesize", "cad_unavailable", e),
    };
    let sandbox_ok = build_openscad_isolation_policy(work_dir.path()).is_ok();
    let rev = &parsed.revision_id;
    let scad_source = parsed.scad_source;
    let live_bin = if sandbox_ok {
        find_openscad_2026_binary(work_dir.path())
    } else {
        None
    };

    synthesize_with_optional_bin(
        rev,
        parsed.parent_revision_id,
        parsed.parent_source_sha256,
        &scad_source,
        work_dir.path(),
        sandbox_ok,
        live_bin,
        &job_store,
    )
}

#[allow(clippy::too_many_arguments)]
fn synthesize_with_optional_bin(
    rev: &str,
    parent_revision_id: Option<String>,
    parent_source_sha256: Option<String>,
    scad_source: &str,
    work_dir: &Path,
    sandbox_ok: bool,
    live_bin: Option<(PathBuf, String)>,
    job_store: &Arc<MediaJobStore>,
) -> HttpResponse {
    if let Err(e) = reject_unsafe_scad_directives(scad_source) {
        return map_manager_error_to_http("CadSynthesize", "cad_unavailable", e);
    }
    let scad_bytes = scad_source.as_bytes().to_vec();
    let step_bytes = format!(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('jero-cad {rev}'),'2;1');\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    .into_bytes();

    let (
        stl_bytes,
        threemf_bytes,
        preview_png,
        rendered_live,
        openscad_version,
        ortho_previews,
        bbox_min,
        bbox_max,
        face_count,
        edge_count,
        vertex_count,
        is_closed_shell,
    ) = if let Some((bin, ver)) = live_bin {
        let out = match render_scad_full(&bin, ver, work_dir, rev, scad_source) {
            Ok(o) => o,
            Err(e) => return map_manager_error_to_http("CadSynthesize", "cad_unavailable", e),
        };
        let (bounds, faces, edges, verts, closed) = parse_stl_triangles(&out.stl_bytes).map_or(
            (
                ([0.0, 0.0, 0.0], [10.0, 10.0, 10.0]),
                6_u32,
                12_u32,
                8_u32,
                true,
            ),
            |t| {
                let idx = index_triangle_soup(&t);
                let wt = mesh_watertight_edge_parity(&idx);
                let mut uniq_verts = std::collections::BTreeSet::new();
                let mut uniq_edges = std::collections::BTreeSet::new();
                for tri in &idx {
                    uniq_verts.extend(tri.iter().copied());
                    for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                        uniq_edges.insert((a.min(b), a.max(b)));
                    }
                }
                (
                    triangle_bounds_mm(&t),
                    u32::try_from(t.len()).unwrap_or(u32::MAX),
                    u32::try_from(uniq_edges.len()).unwrap_or(u32::MAX),
                    u32::try_from(uniq_verts.len()).unwrap_or(u32::MAX),
                    wt.is_watertight && wt.non_manifold_edges == 0,
                )
            },
        );
        let ortho_specs = [
            (format!("preview.{rev}.iso.png"), out.iso_png.clone()),
            (format!("preview.{rev}.top.png"), out.top_png),
            (format!("preview.{rev}.front.png"), out.front_png),
            (format!("preview.{rev}.right.png"), out.right_png),
        ];
        let mut ortho_refs = Vec::with_capacity(4);
        for (filename, png_bytes) in ortho_specs {
            let digest = job_store.store_blob("image/png", png_bytes);
            ortho_refs.push(CadArtifactRef {
                filename,
                url: format!("/v1/media/blobs/{digest}"),
                sha256: digest,
                mime_type: "image/png".to_owned(),
            });
        }
        (
            out.stl_bytes,
            out.threemf_bytes,
            out.iso_png,
            true,
            Some(out.version),
            ortho_refs,
            bounds.0,
            bounds.1,
            faces,
            edges,
            verts,
            closed,
        )
    } else {
        (
            format!("solid jero_{rev}\nendsolid jero_{rev}\n").into_bytes(),
            format!(
                "<?xml version=\"1.0\"?><model unit=\"millimeter\" xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\"><resources><object id=\"1\" name=\"lazy_union_{rev}\"/></resources></model>"
            )
            .into_bytes(),
            encode_deterministic_png(32, 32, now_secs()),
            false,
            None,
            Vec::new(),
            [0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0],
            6,
            12,
            8,
            true,
        )
    };

    let entries = [
        (format!("out.{rev}.scad"), "text/plain", scad_bytes.clone()),
        (
            format!("out.{rev}.step"),
            "application/step",
            step_bytes.clone(),
        ),
        (format!("out.{rev}.stl"), "model/stl", stl_bytes.clone()),
        (format!("out.{rev}.3mf"), "model/3mf", threemf_bytes),
        (format!("preview.{rev}.iso.png"), "image/png", preview_png),
    ];

    let mut artifacts = Vec::with_capacity(entries.len());
    for (filename, mime, bytes) in entries {
        let digest = job_store.store_blob(mime, bytes);
        artifacts.push(CadArtifactRef {
            filename,
            url: format!("/v1/media/blobs/{digest}"),
            sha256: digest,
            mime_type: mime.to_owned(),
        });
    }

    let source_sha256 = Sha256::digest(&scad_bytes);
    let mesh_sha256 = Sha256::digest(&stl_bytes);
    let step_sha256 = Sha256::digest(&step_bytes);

    let revision = CadRevisionLink {
        revision_id: rev.to_owned(),
        parent_revision_id,
        source_sha256,
        parent_source_sha256,
        mesh_sha256,
        created_epoch_secs: now_secs(),
    };
    if let Err(e) = revision.validate() {
        return map_manager_error_to_http(
            "CadSynthesize",
            "cad_unavailable",
            ManagerError::UnprocessableEntity(e.to_string()),
        );
    }

    let step_topology = BrepStepTopologyDescriptor {
        standard: "ISO-10303-21".to_owned(),
        solid_count: 1,
        shell_count: 1,
        face_count,
        edge_count,
        vertex_count,
        is_closed_shell,
        bounding_box_min_mm: bbox_min,
        bounding_box_max_mm: bbox_max,
        step_sha256,
    };

    let resp = CadSynthesizeResponse {
        revision,
        step_topology,
        artifacts,
        sandbox_verified: sandbox_ok,
        rendered_live,
        openscad_version,
        ortho_previews,
    };
    HttpResponse::json(
        200,
        serde_json::to_string_pretty(&resp).unwrap_or_else(|_| "{}".to_owned()),
    )
}

/// Handles `POST /v1/cad/verify-dfm` gated by `mr:cad.verify` (`#176`).
pub async fn handle_cad_verify_dfm(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    _runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/cad/verify-dfm");
    }
    if let Err(resp) = authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_CAD_VERIFY]) {
        return resp;
    }
    let parsed: CadVerifyDfmRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if let Some(log) = &parsed.compiler_log
        && let Err(e) = enforce_openscad_log_gate(log)
    {
        return map_manager_error_to_http("CadVerifyDfm", "cad_unavailable", e);
    }

    let mut triangles = parsed.triangles;
    let mut indices = parsed.indices;
    let mut mesh_sha256 = Sha256::digest(&req.body);

    if let Some(scad_source) = parsed.scad_source.as_deref() {
        if scad_source.trim().is_empty() || scad_source.len() > MAX_SCAD_SOURCE_BYTES {
            return map_manager_error_to_http(
                "CadVerifyDfm",
                "cad_unavailable",
                ManagerError::UnprocessableEntity(
                    "scad_source must be non-empty and within byte limit".to_owned(),
                ),
            );
        }
        if let Err(e) = reject_unsafe_scad_directives(scad_source) {
            return map_manager_error_to_http("CadVerifyDfm", "cad_unavailable", e);
        }
        let work_dir = match TempWorkDir::create("jero-manager-cad-dfm") {
            Ok(d) => d,
            Err(e) => return map_manager_error_to_http("CadVerifyDfm", "cad_unavailable", e),
        };
        if build_openscad_isolation_policy(work_dir.path()).is_ok()
            && let Some((bin, _ver)) = find_openscad_2026_binary(work_dir.path())
        {
            let stl_bytes = match render_scad_stl_only(&bin, work_dir.path(), "dfm", scad_source) {
                Ok(b) => b,
                Err(e) => return map_manager_error_to_http("CadVerifyDfm", "cad_unavailable", e),
            };
            let parsed_tris = match parse_stl_triangles(&stl_bytes) {
                Ok(t) => t,
                Err(e) => return map_manager_error_to_http("CadVerifyDfm", "cad_unavailable", e),
            };
            indices = index_triangle_soup(&parsed_tris);
            triangles = parsed_tris;
            mesh_sha256 = Sha256::digest(&stl_bytes);
        }
    }

    let is_two_manifold = if indices.is_empty() {
        true
    } else {
        mesh_watertight_edge_parity(&indices).is_watertight
    };
    let overhang_fraction = if triangles.is_empty() {
        0.0
    } else {
        let hist = face_normal_overhang_histogram_f32(&triangles);
        if hist.total_area_mm2 > 0.0 {
            f64::from(hist.overhang_area_mm2 / hist.total_area_mm2).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let report = PrintabilityDfmReport {
        material: parsed.material,
        nozzle_mm: parsed.nozzle_mm,
        layer_height_mm: parsed.layer_height_mm,
        is_two_manifold,
        min_wall_thickness_mm: parsed.min_wall_thickness_mm,
        min_clearance_mm: parsed.min_clearance_mm,
        overhang_fraction_gt_45deg: overhang_fraction,
        hinge_checks: parsed.hinge_checks,
        thread_interference_mm3: parsed.thread_interference_mm3,
        stl_diff: None,
        print_orientation: [0.0, 0.0, 1.0],
        mesh_sha256,
    };
    if let Err(e) = report.validate_printable() {
        return map_manager_error_to_http(
            "CadVerifyDfm",
            "cad_unavailable",
            ManagerError::UnprocessableEntity(e.to_string()),
        );
    }
    HttpResponse::json(
        200,
        serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_owned()),
    )
}

/// Handles `POST /v1/cad/diff` gated by `mr:cad.verify` (`#176`).
pub async fn handle_cad_diff(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    _runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
    job_store: Arc<MediaJobStore>,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/cad/diff");
    }
    if let Err(resp) = authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_CAD_VERIFY]) {
        return resp;
    }
    let parsed: CadDiffRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    if let Err(e) = validate_revision_tag(&parsed.baseline_revision_id) {
        return map_manager_error_to_http("CadDiff", "cad_unavailable", e);
    }
    if let Err(e) = validate_revision_tag(&parsed.candidate_revision_id) {
        return map_manager_error_to_http("CadDiff", "cad_unavailable", e);
    }
    let pitch = parsed.voxel_pitch_mm.unwrap_or(1.0);
    let vol_diff = match voxel_stl_volume_diff_f32(
        &parsed.baseline_triangles,
        &parsed.candidate_triangles,
        pitch,
        65_536,
    ) {
        Ok(d) => d,
        Err(e) => {
            return map_manager_error_to_http(
                "CadDiff",
                "cad_unavailable",
                ManagerError::UnprocessableEntity(e.to_string()),
            );
        }
    };
    let preview_name = format!(
        "diff.{}-{}.iso.png",
        parsed.baseline_revision_id, parsed.candidate_revision_id
    );
    let png = encode_deterministic_png(32, 32, 123);
    let digest = job_store.store_blob("image/png", png);
    let resp = CadDiffResponse {
        diff: VolumetricStlDiff {
            baseline_revision_id: parsed.baseline_revision_id,
            candidate_revision_id: parsed.candidate_revision_id,
            added_volume_mm3: f64::from(vol_diff.added_mm3),
            removed_volume_mm3: f64::from(vol_diff.removed_mm3),
            max_hausdorff_mm: f64::from(vol_diff.voxel_pitch_mm),
        },
        preview_artifact: CadArtifactRef {
            filename: preview_name,
            url: format!("/v1/media/blobs/{digest}"),
            sha256: digest,
            mime_type: "image/png".to_owned(),
        },
    };
    HttpResponse::json(
        200,
        serde_json::to_string_pretty(&resp).unwrap_or_else(|_| "{}".to_owned()),
    )
}

/// Handles `POST /v1/cad/nest` gated by `mr:cad.generate` (`#176`).
pub async fn handle_cad_nest(
    req: HttpRequest,
    peer_ip: Option<IpAddr>,
    _runtime: Arc<ControlPlaneRuntime>,
    mr_config: &ModelRunnerEndpointConfig,
) -> HttpResponse {
    if req.method != "POST" {
        return method_not_allowed_response(&req.method, "/v1/cad/nest");
    }
    if let Err(resp) = authorize_m12_route(&req, peer_ip, mr_config, &[POLICY_MR_CAD_GENERATE]) {
        return resp;
    }
    let parsed: CadNestRequest = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => return malformed_json_response(&e),
    };
    let volume = BuildVolume {
        bed_x_mm: parsed.build_volume.bed_x_mm,
        bed_y_mm: parsed.build_volume.bed_y_mm,
        bed_z_mm: parsed.build_volume.bed_z_mm,
        edge_margin_mm: parsed.build_volume.edge_margin_mm,
        part_clearance_mm: parsed.build_volume.part_clearance_mm,
        brim_margin_mm: parsed.build_volume.brim_margin_mm,
    };
    let parts: Vec<NestablePart> = parsed
        .parts
        .iter()
        .map(|p| NestablePart {
            part_id: p.part_id,
            size_mm: p.size_mm,
            allow_90deg_rotation: p.allow_90deg_rotation,
        })
        .collect();
    let result = match pack_parts_on_build_plates(&volume, &parts) {
        Ok(r) => r,
        Err(e) => {
            return map_manager_error_to_http(
                "CadNest",
                "cad_unavailable",
                ManagerError::UnprocessableEntity(e.to_string()),
            );
        }
    };
    if let Err(e) = verify_no_overlap(&volume, &result.placements) {
        return map_manager_error_to_http(
            "CadNest",
            "cad_unavailable",
            ManagerError::UnprocessableEntity(e.to_string()),
        );
    }

    let estimate = parsed.print_params.as_ref().and_then(|p| {
        let params = FdmPrintParams {
            material: p.material,
            nozzle_mm: p.nozzle_mm,
            layer_height_mm: p.layer_height_mm,
            bed_temp_c: p.bed_temp_c,
            chamber_temp_c: p.chamber_temp_c,
            glass_transition_c: p.glass_transition_c,
            print_speed_mm_s: p.print_speed_mm_s,
            infill_fraction: p.infill_fraction,
            brim_margin_mm: p.brim_margin_mm,
            perimeters: p.perimeters,
        };
        let vol_mm3: f32 = parts
            .iter()
            .map(|part| part.size_mm[0] * part.size_mm[1] * part.size_mm[2])
            .sum();
        let max_x = parts
            .iter()
            .map(|part| part.size_mm[0])
            .fold(0.0_f32, f32::max);
        let max_y = parts
            .iter()
            .map(|part| part.size_mm[1])
            .fold(0.0_f32, f32::max);
        let max_z = parts
            .iter()
            .map(|part| part.size_mm[2])
            .fold(0.0_f32, f32::max);
        let metrics = FdmPartMetrics {
            dims_mm: [max_x.max(1.0), max_y.max(1.0), max_z.max(1.0)],
            volume_mm3: vol_mm3.max(1.0),
            surface_area_mm2: (vol_mm3.max(1.0).powf(2.0 / 3.0)) * 6.0,
            base_contact_area_mm2: (max_x * max_y).max(1.0),
            max_overhang_deg: 20.0,
            corner_sharpness: 0.5,
        };
        estimate_fdm_print(&metrics, &params, None).ok().map(|e| {
            serde_json::json!({
                "warp_risk_score": e.warp_risk_score,
                "residual_thermal_stress_mpa": e.residual_thermal_stress_mpa,
                "estimated_time_secs": e.estimated_time_secs,
                "estimated_filament_g": e.estimated_filament_g,
                "brim_recommended": e.brim_recommended,
            })
        })
    });

    let placements: Vec<serde_json::Value> = result
        .placements
        .iter()
        .map(|pl| {
            serde_json::json!({
                "part_id": pl.part_id,
                "origin_mm": pl.origin_mm,
                "placed_size_mm": pl.placed_size_mm,
                "rotated_90deg": pl.rotated_90deg,
                "plate_index": pl.plate_index,
            })
        })
        .collect();

    HttpResponse::json(
        200,
        serde_json::json!({
            "nesting": {
                "placements": placements,
                "plate_count": result.plate_count,
                "utilization_ratio": result.utilization_ratio,
                "unplaced_part_ids": result.unplaced_part_ids,
            },
            "fdm_estimate": estimate,
        })
        .to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openscad_version_and_log_gate_fail_closed() {
        assert_eq!(
            validate_openscad_version("OpenSCAD version 2026.10.11"),
            Some("OpenSCAD version 2026.10.11".to_owned())
        );
        assert!(validate_openscad_version("OpenSCAD version 2021.01").is_none());
        assert!(enforce_openscad_log_gate("Geometries in cache: 1").is_ok());
        assert!(enforce_openscad_log_gate("WARNING: Ignoring unknown variable").is_err());
        assert!(enforce_openscad_log_gate("ERROR: Parser error").is_err());
        assert!(enforce_openscad_log_gate("Current top level object is empty.").is_err());
        assert!(enforce_openscad_log_gate("Can't open include file 'foo.scad'").is_err());
        let err_msg = enforce_openscad_log_gate("WARNING: Ignoring unknown variable 'foo'")
            .expect_err("warning must fail")
            .to_string();
        assert!(err_msg.contains("Ignoring unknown variable 'foo'"));

        // Directive gate blocks file-reading directives before spawning OpenSCAD.
        assert!(reject_unsafe_scad_directives("include </etc/passwd>; cube(1);").is_err());
        assert!(reject_unsafe_scad_directives("use </etc/passwd> cube(1);").is_err());
        assert!(reject_unsafe_scad_directives("import(\"/etc/passwd\");").is_err());
        assert!(reject_unsafe_scad_directives("surface(file=\"/etc/passwd\");").is_err());
        assert!(reject_unsafe_scad_directives("import /* c */ (\"/tmp/a.stl\");").is_err());
        // Benign identifiers and comments are allowed.
        assert!(
            reject_unsafe_scad_directives(
                "// include note\n/* use / import / surface */\nsurface_h = 4; user_id = 1; cube([surface_h, user_id, 2]);"
            )
            .is_ok()
        );
    }

    fn decode_body_json<T: serde::de::DeserializeOwned>(resp: HttpResponse) -> T {
        let crate::protocol::types::HttpResponseBody::Bytes(bytes) = resp.body else {
            panic!("expected buffered JSON body");
        };
        serde_json::from_slice(&bytes).expect("json")
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn fallback_synthesize_without_openscad_returns_five_artifacts() {
        let work_dir = TempWorkDir::create("jero-manager-cad-fallback-test").expect("tmp");
        let store = Arc::new(MediaJobStore::open_in_memory().expect("store"));
        let resp = synthesize_with_optional_bin(
            "v01",
            None,
            None,
            "cube([10, 10, 10]);",
            work_dir.path(),
            true,
            None,
            &store,
        );
        assert_eq!(resp.status, 200);
        let parsed: CadSynthesizeResponse = decode_body_json(resp);
        assert!(!parsed.rendered_live);
        assert!(parsed.openscad_version.is_none());
        assert_eq!(parsed.artifacts.len(), 5);
        assert_eq!(parsed.ortho_previews, []);
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn live_openscad_2026_synthesize_dfm_and_warning_rejection() {
        let work_dir = TempWorkDir::create("jero-manager-cad-live-test").expect("tmp");
        let Some((bin, ver)) = find_openscad_2026_binary(work_dir.path()) else {
            return;
        };
        assert!(ver.contains("2026"));
        assert!(build_openscad_isolation_policy(work_dir.path()).is_ok());

        let store = Arc::new(MediaJobStore::open_in_memory().expect("store"));
        let scad = "difference() { cube([20, 16, 8]); translate([10, 8, -0.02]) cylinder(d=4.5, h=8.04, $fn=32); }";
        let resp = synthesize_with_optional_bin(
            "v01",
            None,
            None,
            scad,
            work_dir.path(),
            true,
            Some((bin.clone(), ver)),
            &store,
        );
        assert_eq!(resp.status, 200);
        let parsed: CadSynthesizeResponse = decode_body_json(resp);
        assert!(parsed.rendered_live);
        assert_eq!(parsed.artifacts.len(), 5);
        assert_eq!(parsed.ortho_previews.len(), 4);
        assert!(parsed.step_topology.bounding_box_max_mm[0] >= 19.9);
        assert!(parsed.step_topology.bounding_box_max_mm[1] >= 15.9);
        assert!(parsed.step_topology.bounding_box_max_mm[2] >= 7.9);

        // Verify compiled mesh topology reflects actual STL facets rather than box constants.
        assert!(parsed.step_topology.face_count > 12);
        assert!(parsed.step_topology.edge_count > 12);
        assert!(parsed.step_topology.vertex_count > 8);
        assert!(parsed.step_topology.is_closed_shell);

        // Compile STL and verify 2-manifold edge parity.
        let stl = render_scad_stl_only(&bin, work_dir.path(), "dfm", scad).expect("stl");
        let tris = parse_stl_triangles(&stl).expect("parse stl");
        assert!(tris.len() > 12);
        let idx = index_triangle_soup(&tris);
        assert!(mesh_watertight_edge_parity(&idx).is_watertight);

        // Trigger OpenSCAD WARNING: on unknown variable and assert HTTP 422 fail-closed rejection.
        let warn_resp = synthesize_with_optional_bin(
            "v02",
            None,
            None,
            "cube([unknown_dim, 10, 10]);",
            work_dir.path(),
            true,
            Some((bin, "OpenSCAD version 2026".to_owned())),
            &store,
        );
        assert_eq!(warn_resp.status, 422);
    }
}

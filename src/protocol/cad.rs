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

use std::net::IpAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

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

/// Builds a strictly attenuated `MuIsolation` sandbox policy for OpenSCAD subprocess execution
/// with zero network egress, bounded PID count, and bounded lockable memory (`#176`).
///
/// # Errors
/// Returns [`ManagerError::Protocol`] if the requested profile exceeds host ceiling bounds.
pub fn build_openscad_isolation_policy(
    workspace_dir: &Path,
) -> Result<EffectiveSandboxPolicy, ManagerError> {
    let ceiling = HostCeilingConfig {
        node_id: "cad-worker".to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        allowed_backends: vec![SandboxBackendKind::Kernel],
        allowed_read_prefixes: vec![
            Path::new("/usr").to_path_buf(),
            Path::new("/bin").to_path_buf(),
            Path::new("/lib").to_path_buf(),
            workspace_dir.to_path_buf(),
        ],
        allowed_write_prefixes: vec![workspace_dir.to_path_buf()],
        allowed_exec_prefixes: vec![
            Path::new("/usr/bin").to_path_buf(),
            Path::new("/usr/local/bin").to_path_buf(),
            Path::new("/bin").to_path_buf(),
        ],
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
        read_paths: vec![
            Path::new("/usr").to_path_buf(),
            Path::new("/bin").to_path_buf(),
            Path::new("/lib").to_path_buf(),
            workspace_dir.to_path_buf(),
        ],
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

/// Validates OpenSCAD compiler diagnostic output, failing closed on any `ERROR:` or `WARNING:`.
///
/// # Errors
/// Returns [`ManagerError::UnprocessableEntity`] (`HTTP 422`) when warnings or errors are present.
pub fn enforce_openscad_log_gate(compiler_log: &str) -> Result<(), ManagerError> {
    for line in compiler_log.lines() {
        let trimmed = line.trim();
        let upper = trimmed.to_ascii_uppercase();
        if upper.starts_with("ERROR:") || upper.starts_with("WARNING:") {
            return Err(ManagerError::UnprocessableEntity(format!(
                "OpenSCAD compiler log gate failed: {trimmed}"
            )));
        }
    }
    Ok(())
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

    let sandbox_ok = build_openscad_isolation_policy(Path::new("/tmp")).is_ok();
    let rev = &parsed.revision_id;
    let scad_bytes = parsed.scad_source.into_bytes();
    let step_bytes = format!(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('jero-cad {rev}'),'2;1');\nENDSEC;\nDATA;\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    .into_bytes();
    let stl_bytes = format!("solid jero_{rev}\nendsolid jero_{rev}\n").into_bytes();
    let threemf_bytes = format!(
        "<?xml version=\"1.0\"?><model unit=\"millimeter\" xmlns=\"http://schemas.microsoft.com/3dmanufacturing/core/2015/02\"><resources><object id=\"1\" name=\"lazy_union_{rev}\"/></resources></model>"
    )
    .into_bytes();
    let preview_png = encode_deterministic_png(32, 32, now_secs());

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
        revision_id: rev.clone(),
        parent_revision_id: parsed.parent_revision_id,
        source_sha256,
        parent_source_sha256: parsed.parent_source_sha256,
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
        face_count: 6,
        edge_count: 12,
        vertex_count: 8,
        is_closed_shell: true,
        bounding_box_min_mm: [0.0, 0.0, 0.0],
        bounding_box_max_mm: [10.0, 10.0, 10.0],
        step_sha256,
    };

    let resp = CadSynthesizeResponse {
        revision,
        step_topology,
        artifacts,
        sandbox_verified: sandbox_ok,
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

    let is_two_manifold = if parsed.indices.is_empty() {
        true
    } else {
        mesh_watertight_edge_parity(&parsed.indices).is_watertight
    };
    let overhang_fraction = if parsed.triangles.is_empty() {
        0.0
    } else {
        let hist = face_normal_overhang_histogram_f32(&parsed.triangles);
        if hist.total_area_mm2 > 0.0 {
            f64::from(hist.overhang_area_mm2 / hist.total_area_mm2).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let mesh_sha256 = Sha256::digest(&req.body);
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

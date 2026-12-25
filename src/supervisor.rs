//! Isolated compute worker supervisor and fault recovery lifecycle management.
//!
//! Supervises isolated `jero-engine` OS processes per model placement (ADR-018, ADR-041),
//! passes context memory arenas over UDS via `SCM_RIGHTS` (`AttachArenaCommand`),
//! manages shared-memory `ArenaHeader` and `KvBlockMeta` tags,
//! and orchestrates fault containment and clean recovery upon worker crash (Scenario 2).

use std::collections::HashMap;
use std::fs;
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::capacity::ResolvedControlCapacityExt;
use jero_core::affinity::{
    ControlPlaneCapacityConfig, DEFAULT_X100_MAX_COMPUTE_CORES, ResolvedControlCapacity,
};
use jero_core::ipc::layout::{ArenaHeader, KvBlockMeta, KvBlockTag};
use jero_core::ipc::protocol::{
    AttachArenaCommand, IpcMessage, StatusCode, WorkerHeartbeatRequest, WorkerHeartbeatResponse,
    recv_frame, recv_msg_frame, send_msg_frame,
};
use jero_core::ipc::shm::SharedMemoryArena;
use jero_core::profile::TuningProfile;

use crate::dispatch::{ForwardPassRequest, ForwardPassResult, dispatch_forward_pass};
use crate::domain::{
    CgroupV2DomainController, IsolationDomainController, PlacementOutcome,
    resolve_worker_compute_mask, validate_model_id,
};
use crate::error::ManagerError;
use crate::residency::{ENV_JERO_ENGINE_MEMORY_MODE, ENV_JERO_RESIDENCY_MODE, MemoryResidencyMode};

/// Primary environment variable overriding the compute worker (`jero-engine`) binary path.
pub const ENV_JERO_ENGINE_BIN: &str = "JERO_ENGINE_BIN";

/// Phase 1 compatibility environment variable overriding the compute worker binary path.
pub const ENV_JERO_WORKER_BIN: &str = "JERO_WORKER_BIN";

/// Legacy environment variable overriding the compute worker binary path.
pub const ENV_K3_WORKER_BIN: &str = "K3_WORKER_BIN";

const WORKER_ENV_VARS: &[&str] = &[
    ENV_JERO_ENGINE_BIN,
    ENV_JERO_WORKER_BIN,
    ENV_K3_WORKER_BIN,
    "CARGO_BIN_EXE_jero_engine",
    "CARGO_BIN_EXE_jero-engine",
    "CARGO_BIN_EXE_jero_worker",
    "CARGO_BIN_EXE_jero-worker",
    "CARGO_BIN_EXE_k3_worker",
    "CARGO_BIN_EXE_k3-worker",
];

const WORKER_BINARY_NAMES: &[&str] = &["jero-engine", "jero-worker", "k3-worker"];

const WORKER_RELATIVE_PREFIXES: &[&str] = &[
    "target/debug",
    "target/release",
    "../target/debug",
    "../target/release",
    "../../target/debug",
    "../../target/release",
    "code/target/debug",
    "code/target/release",
    "../code/target/debug",
    "../code/target/release",
];

fn is_llvm_cov_target_path(path: &Path) -> bool {
    path.components()
        .any(|component| component.as_os_str() == "llvm-cov-target")
}

fn find_worker_binary_with(
    get_env: impl Fn(&str) -> Option<String>,
    compile_time_bin: Option<&str>,
    current_exe: Option<PathBuf>,
    path_env: Option<&std::ffi::OsStr>,
    exists: impl Fn(&Path) -> bool,
    is_file: impl Fn(&Path) -> bool,
    canonicalize: impl Fn(&Path) -> std::io::Result<PathBuf>,
) -> Result<PathBuf, ManagerError> {
    // 1. Explicit runtime environment variable overrides
    for env_key in WORKER_ENV_VARS {
        if let Some(val) = get_env(env_key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if exists(&p) {
                    return Ok(p);
                }
            }
        }
    }

    // 2. Compile-time environment variable overrides (Cargo converts hyphens to underscores)
    if let Some(bin) = compile_time_bin {
        let p = PathBuf::from(bin);
        if exists(&p) {
            return Ok(p);
        }
    }

    // 3. Search relative to current test/executable binary (e.g. under cargo test or cargo llvm-cov).
    // Deprioritize `llvm-cov-target` candidates so a coverage run in a shared target directory
    // prefers the uninstrumented worker binary and avoids cross-repo `.profraw` contention.
    let mut llvm_cov_fallback: Option<PathBuf> = None;
    if let Some(curr) = current_exe {
        let mut ancestor = curr.parent();
        while let Some(dir) = ancestor {
            for name in WORKER_BINARY_NAMES {
                for candidate in [
                    dir.join(name),
                    dir.join("debug").join(name),
                    dir.join("release").join(name),
                ] {
                    if is_file(&candidate) {
                        if is_llvm_cov_target_path(&candidate) {
                            if llvm_cov_fallback.is_none() {
                                llvm_cov_fallback = Some(candidate);
                            }
                        } else {
                            return Ok(candidate);
                        }
                    }
                }
            }
            ancestor = dir.parent();
        }
    }

    // 4. Relative paths from workspace CWD (`jero-engine` ahead of `jero-worker` ahead of `k3-worker`)
    for name in WORKER_BINARY_NAMES {
        for prefix in WORKER_RELATIVE_PREFIXES {
            let p = Path::new(prefix).join(name);
            if exists(&p) {
                return canonicalize(&p).map_err(|e| {
                    ManagerError::WorkerSpawn(format!("failed to canonicalize worker path: {e}"))
                });
            }
        }
    }

    // 5. Search PATH directories (`jero-engine` ahead of `jero-worker` ahead of `k3-worker`)
    if let Some(paths) = path_env {
        for name in WORKER_BINARY_NAMES {
            for dir in std::env::split_paths(paths) {
                let candidate = dir.join(name);
                if is_file(&candidate) {
                    return Ok(candidate);
                }
            }
        }
    }

    // 6. Fall back to an `llvm-cov-target` candidate only if no uninstrumented binary exists.
    if let Some(candidate) = llvm_cov_fallback {
        return Ok(candidate);
    }

    Ok(PathBuf::from("jero-engine"))
}

/// Locates the `jero-engine` worker binary across environment variables, target outputs, and `PATH`.
///
/// Precedence: `JERO_ENGINE_BIN` -> `JERO_WORKER_BIN` -> `K3_WORKER_BIN` -> `CARGO_BIN_EXE_*` ->
/// executable-relative / workspace-relative / `PATH` search (`jero-engine` ahead of `jero-worker`
/// ahead of `k3-worker`).
///
/// # Errors
/// Returns [`ManagerError::WorkerSpawn`] if binary canonicalization fails.
pub fn find_worker_binary() -> Result<PathBuf, ManagerError> {
    let compile_time_bin = option_env!("CARGO_BIN_EXE_jero_engine")
        .or(option_env!("CARGO_BIN_EXE_jero-engine"))
        .or(option_env!("CARGO_BIN_EXE_jero_worker"))
        .or(option_env!("CARGO_BIN_EXE_jero-worker"))
        .or(option_env!("CARGO_BIN_EXE_k3_worker"))
        .or(option_env!("CARGO_BIN_EXE_k3-worker"));
    let path_env = std::env::var_os("PATH");
    find_worker_binary_with(
        |k| std::env::var(k).ok(),
        compile_time_bin,
        std::env::current_exe().ok(),
        path_env.as_deref(),
        Path::exists,
        Path::is_file,
        |p| fs::canonicalize(p),
    )
}

/// Default socket timeout for compute worker heartbeat requests (500ms).
pub const DEFAULT_HEARTBEAT_TIMEOUT: Duration = Duration::from_millis(500);

/// Default socket timeout for compute worker forward pass execution (5s).
pub const DEFAULT_PASS_TIMEOUT: Duration = Duration::from_secs(5);

/// Placement and isolation parameters for an isolated model compute worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerPlacement {
    /// Logical model identifier (e.g. `"qwen2.5-7b"`).
    pub model_id: String,
    /// Filesystem path to model weights file.
    pub weights_path: PathBuf,
    /// Unix Domain Socket path for supervisor IPC.
    pub socket_path: PathBuf,
    /// Target compute cluster (`"x100"` or `"a100"`).
    pub cluster: String,
    /// Worker thread count or parallel execution threads.
    pub threads: Option<u32>,
    /// Bounded operator memory ceiling in bytes.
    pub memlock_limit: Option<u64>,
    /// Thread affinity or core pinning specification.
    pub affinity: Option<String>,
    /// Explicit executable path override for `k3-worker`.
    pub worker_binary: Option<PathBuf>,
    /// Heartbeat timeout threshold override.
    pub heartbeat_timeout: Option<Duration>,
    /// Forward pass timeout threshold override.
    pub pass_timeout: Option<Duration>,
    /// Authoritative tuning profile configuration (ADR-031, ADR-032).
    pub tuning: Option<TuningProfile>,
    /// Per-model weight memory residency mode propagated to worker processes.
    pub residency_mode: MemoryResidencyMode,
    residency_mode_explicit: bool,
}

impl WorkerPlacement {
    /// Creates a new placement specification with required parameters.
    #[must_use]
    pub fn new(
        model_id: impl Into<String>,
        weights_path: impl Into<PathBuf>,
        socket_path: impl Into<PathBuf>,
        cluster: impl Into<String>,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            weights_path: weights_path.into(),
            socket_path: socket_path.into(),
            cluster: cluster.into(),
            threads: None,
            memlock_limit: None,
            affinity: None,
            worker_binary: None,
            heartbeat_timeout: None,
            pass_timeout: None,
            tuning: None,
            residency_mode: MemoryResidencyMode::default(),
            residency_mode_explicit: false,
        }
    }

    /// Attaches an operator tuning profile or conservative default.
    #[must_use]
    pub fn with_tuning(mut self, tuning: TuningProfile) -> Self {
        self.tuning = Some(tuning);
        self
    }

    /// Attaches a tuning profile.
    #[must_use]
    pub fn with_profile(mut self, profile: TuningProfile) -> Self {
        self.tuning = Some(profile);
        self
    }

    /// Creates an unprofiled placement with conservative defaults (ADR-028, ADR-031).
    #[must_use]
    pub fn unprofiled(
        model_id: impl Into<String>,
        weights_path: impl Into<PathBuf>,
        socket_path: impl Into<PathBuf>,
    ) -> Self {
        let model_id_str = model_id.into();
        let mut tuning = TuningProfile::conservative_default();
        tuning.model_id = Some(model_id_str.clone());
        Self {
            model_id: model_id_str,
            weights_path: weights_path.into(),
            socket_path: socket_path.into(),
            cluster: "x100".to_owned(),
            threads: Some(u32::try_from(DEFAULT_X100_MAX_COMPUTE_CORES).unwrap_or(6)),
            memlock_limit: None,
            affinity: None,
            worker_binary: None,
            heartbeat_timeout: None,
            pass_timeout: None,
            tuning: Some(tuning),
            residency_mode: MemoryResidencyMode::default(),
            residency_mode_explicit: false,
        }
    }

    /// Sets the per-model [`MemoryResidencyMode`] propagated via `jero-engine`'s
    /// `--memory-mode <mlock|auto|mmap>`, [`ENV_JERO_ENGINE_MEMORY_MODE`], and
    /// [`ENV_JERO_RESIDENCY_MODE`].
    #[must_use]
    pub const fn with_residency_mode(mut self, mode: MemoryResidencyMode) -> Self {
        self.residency_mode = mode;
        self.residency_mode_explicit = true;
        self
    }

    /// Sets thread count.
    #[must_use]
    pub const fn with_threads(mut self, threads: u32) -> Self {
        self.threads = Some(threads);
        self
    }

    /// Sets memlock ceiling in bytes.
    #[must_use]
    pub const fn with_memlock_limit(mut self, limit: u64) -> Self {
        self.memlock_limit = Some(limit);
        self
    }

    /// Sets core pinning affinity.
    #[must_use]
    pub fn with_affinity(mut self, affinity: impl Into<String>) -> Self {
        self.affinity = Some(affinity.into());
        self
    }

    /// Sets explicit worker binary path.
    #[must_use]
    pub fn with_worker_binary(mut self, binary: impl Into<PathBuf>) -> Self {
        self.worker_binary = Some(binary.into());
        self
    }

    /// Sets explicit heartbeat timeout override.
    #[must_use]
    pub const fn with_heartbeat_timeout(mut self, timeout: Duration) -> Self {
        self.heartbeat_timeout = Some(timeout);
        self
    }

    /// Sets explicit forward pass timeout override.
    #[must_use]
    pub const fn with_pass_timeout(mut self, timeout: Duration) -> Self {
        self.pass_timeout = Some(timeout);
        self
    }
}

/// Supervised compute worker instance managing an isolated OS process.
#[derive(Debug)]
pub struct ManagedWorker {
    placement: WorkerPlacement,
    child: Option<Child>,
    stream: Option<UnixStream>,
    arena_id: u64,
    arena_bytes: usize,
    n_ctx: u32,
    max_blocks: u32,
    arena: SharedMemoryArena,
    generation: u64,
    is_alive: bool,
    last_placement_outcome: Option<PlacementOutcome>,
    heartbeat_timeout: Duration,
    pass_timeout: Duration,
    active_pass_start: Option<Instant>,
    last_heartbeat_latency: Option<Duration>,
    last_heartbeat_time: Option<Instant>,
    has_timed_out: bool,
    domain_controller: Option<Arc<dyn IsolationDomainController>>,
}

impl ManagedWorker {
    /// Returns the placement configuration.
    #[must_use]
    pub const fn placement(&self) -> &WorkerPlacement {
        &self.placement
    }

    /// Returns the context window limit in tokens.
    #[must_use]
    pub const fn n_ctx(&self) -> u32 {
        self.n_ctx
    }

    /// Returns the attached tuning profile, if any.
    #[must_use]
    pub fn tuning(&self) -> Option<&TuningProfile> {
        self.placement.tuning.as_ref()
    }

    /// Returns `true` if this worker is running under unprofiled conservative defaults.
    #[must_use]
    pub fn is_unprofiled(&self) -> bool {
        self.placement.tuning.as_ref().is_none_or(|t| t.unprofiled)
    }

    /// Returns the model identifier.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.placement.model_id
    }

    /// Returns the OS process ID if running.
    #[must_use]
    pub fn pid(&self) -> Option<u32> {
        self.child.as_ref().map(Child::id)
    }

    /// Returns the arena identifier.
    #[must_use]
    pub const fn arena_id(&self) -> u64 {
        self.arena_id
    }

    /// Returns a reference to the mapped shared memory arena.
    #[must_use]
    pub const fn arena(&self) -> &SharedMemoryArena {
        &self.arena
    }

    /// Returns a mutable reference to the mapped shared memory arena.
    pub fn arena_mut(&mut self) -> &mut SharedMemoryArena {
        &mut self.arena
    }

    /// Returns the generation count (incremented on each spawn/recovery).
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns the most recent isolation domain placement outcome for this worker, if available.
    #[must_use]
    pub const fn last_placement_outcome(&self) -> Option<&PlacementOutcome> {
        self.last_placement_outcome.as_ref()
    }

    /// Returns the configured socket heartbeat timeout for this worker.
    #[must_use]
    pub const fn heartbeat_timeout(&self) -> Duration {
        self.heartbeat_timeout
    }

    /// Sets the socket heartbeat timeout for this worker.
    pub fn set_heartbeat_timeout(&mut self, timeout: Duration) {
        self.heartbeat_timeout = timeout;
    }

    /// Returns the configured forward pass timeout for this worker.
    #[must_use]
    pub const fn pass_timeout(&self) -> Duration {
        self.pass_timeout
    }

    /// Sets the forward pass timeout for this worker.
    pub fn set_pass_timeout(&mut self, timeout: Duration) {
        self.pass_timeout = timeout;
    }

    /// Returns the start instant of the currently executing forward pass, if any.
    #[must_use]
    pub const fn active_pass_start(&self) -> Option<Instant> {
        self.active_pass_start
    }

    /// Returns elapsed duration of the currently executing forward pass, if any.
    #[must_use]
    pub fn active_pass_elapsed(&self) -> Option<Duration> {
        self.active_pass_start.map(|t| t.elapsed())
    }

    /// Returns `true` if a forward pass is currently in flight.
    #[must_use]
    pub const fn is_pass_in_flight(&self) -> bool {
        self.active_pass_start.is_some()
    }

    /// Returns the measured roundtrip latency of the most recent heartbeat.
    #[must_use]
    pub const fn last_heartbeat_latency(&self) -> Option<Duration> {
        self.last_heartbeat_latency
    }

    /// Returns the timestamp of the most recent successful heartbeat.
    #[must_use]
    pub const fn last_heartbeat_time(&self) -> Option<Instant> {
        self.last_heartbeat_time
    }

    /// Returns `true` if this worker has timed out or breached a deadline.
    #[must_use]
    pub const fn has_timed_out(&self) -> bool {
        self.has_timed_out
    }

    /// Sets the timed out flag on this worker.
    pub fn set_timed_out(&mut self, timed_out: bool) {
        self.has_timed_out = timed_out;
    }

    /// Constructs a simulated [`ManagedWorker`] for testing deadline-bounded IPC and fault recovery.
    #[doc(hidden)]
    #[must_use]
    pub fn create_test_worker(
        placement: WorkerPlacement,
        stream: UnixStream,
        arena: SharedMemoryArena,
        arena_id: u64,
        arena_bytes: usize,
        n_ctx: u32,
        max_blocks: u32,
    ) -> Self {
        let heartbeat_timeout = placement
            .heartbeat_timeout
            .unwrap_or(DEFAULT_HEARTBEAT_TIMEOUT);
        let pass_timeout = placement.pass_timeout.unwrap_or(DEFAULT_PASS_TIMEOUT);
        Self {
            placement,
            child: None,
            stream: Some(stream),
            arena_id,
            arena_bytes,
            n_ctx,
            max_blocks,
            arena,
            generation: 1,
            is_alive: true,
            last_placement_outcome: None,
            heartbeat_timeout,
            pass_timeout,
            active_pass_start: None,
            last_heartbeat_latency: None,
            last_heartbeat_time: None,
            has_timed_out: false,
            domain_controller: None,
        }
    }

    /// Attaches an [`IsolationDomainController`] so [`Self::shutdown`] cleans up the worker's
    /// delegated cgroup v2 leaf domain.
    #[must_use]
    pub fn with_domain_controller(
        mut self,
        controller: Arc<dyn IsolationDomainController>,
    ) -> Self {
        self.domain_controller = Some(controller);
        self
    }

    /// Checks if the worker process is currently running and healthy.
    pub fn is_alive(&mut self) -> bool {
        if let Some(child) = &mut self.child {
            match child.try_wait() {
                Ok(None) => {
                    self.is_alive = true;
                    true
                }
                Ok(Some(_status)) => {
                    self.is_alive = false;
                    false
                }
                Err(_) => {
                    self.is_alive = false;
                    false
                }
            }
        } else {
            self.is_alive
        }
    }

    /// Sends an OS signal to the worker process (for fault containment testing).
    ///
    /// # Errors
    /// Returns [`ManagerError::WorkerIpc`] if sending signal fails.
    pub fn kill(&mut self, signal: libc::c_int) -> Result<(), ManagerError> {
        let is_non_terminating = matches!(
            signal,
            libc::SIGSTOP
                | libc::SIGCONT
                | libc::SIGTSTP
                | libc::SIGTTIN
                | libc::SIGTTOU
                | libc::SIGCHLD
                | libc::SIGWINCH
                | libc::SIGURG
        );

        if let Some(child) = &mut self.child {
            let pid = child.id();
            // SAFETY: kill sends standard signal to supervised child pid.
            let ret = unsafe { libc::kill(pid as libc::pid_t, signal) };
            if ret != 0 {
                let err = std::io::Error::last_os_error();
                return Err(ManagerError::WorkerIpc(format!(
                    "failed to send signal {signal} to pid {pid}: {err}"
                )));
            }

            if is_non_terminating {
                // Non-terminating signal: process remains alive in OS; stream remains open
                return Ok(());
            }

            // Wait briefly for kernel to deliver signal and record exit status
            let start = Instant::now();
            while start.elapsed() < Duration::from_millis(50) {
                if let Ok(Some(_)) = child.try_wait() {
                    self.is_alive = false;
                    self.stream = None;
                    return Ok(());
                }
                std::thread::sleep(Duration::from_millis(5));
            }

            if let Ok(Some(_)) = child.try_wait() {
                self.is_alive = false;
                self.stream = None;
            }

            Ok(())
        } else {
            if is_non_terminating {
                return Ok(());
            }
            self.is_alive = false;
            self.stream = None;
            Ok(())
        }
    }

    /// Reaps the worker process if it has exited.
    ///
    /// # Errors
    /// Returns [`ManagerError::Io`] on wait failure.
    pub fn reap(&mut self) -> Result<Option<std::process::ExitStatus>, ManagerError> {
        if let Some(child) = &mut self.child {
            let status = child.try_wait()?;
            if status.is_some() {
                self.child = None;
                self.is_alive = false;
                self.stream = None;
            }
            Ok(status)
        } else {
            Ok(None)
        }
    }

    /// Waits synchronously for the child process to exit.
    ///
    /// # Errors
    /// Returns [`ManagerError::Io`] on wait failure.
    pub fn wait(&mut self) -> Result<std::process::ExitStatus, ManagerError> {
        if let Some(mut child) = self.child.take() {
            let status = child.wait()?;
            self.is_alive = false;
            self.stream = None;
            Ok(status)
        } else {
            Err(ManagerError::WorkerIpc(
                "no child process to wait on".to_owned(),
            ))
        }
    }

    /// Sends a heartbeat request to the worker over UDS with deadline-bounded timeout.
    ///
    /// # Errors
    /// Returns [`ManagerError::WorkerUnresponsive`] if heartbeat times out, or [`ManagerError`] on communication failure.
    #[allow(clippy::cast_possible_truncation)]
    pub fn send_heartbeat(&mut self) -> Result<WorkerHeartbeatResponse, ManagerError> {
        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| ManagerError::WorkerIpc("worker stream is closed".to_owned()))?;

        let _ = stream.set_read_timeout(Some(self.heartbeat_timeout));
        let _ = stream.set_write_timeout(Some(self.heartbeat_timeout));

        let t0 = Instant::now();
        let timestamp_ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;
        let req = IpcMessage::WorkerHeartbeatRequest(WorkerHeartbeatRequest { timestamp_ns });

        if let Err(e) = send_msg_frame(stream, &req, None) {
            let elapsed_ms = t0.elapsed().as_millis() as u64;
            let is_timeout = e.kind() == std::io::ErrorKind::WouldBlock
                || e.kind() == std::io::ErrorKind::TimedOut
                || e.raw_os_error() == Some(libc::EAGAIN)
                || e.raw_os_error() == Some(libc::ETIMEDOUT);
            if is_timeout {
                self.has_timed_out = true;
                return Err(ManagerError::WorkerUnresponsive {
                    model_id: self.placement.model_id.clone(),
                    pid: self.pid(),
                    elapsed_ms,
                });
            }
            return Err(ManagerError::WorkerIpc(format!(
                "failed to send WorkerHeartbeatRequest: {e}"
            )));
        }

        let (reply, _) = match recv_msg_frame(stream) {
            Ok(r) => r,
            Err(e) => {
                let elapsed_ms = t0.elapsed().as_millis() as u64;
                let is_timeout = e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut
                    || e.raw_os_error() == Some(libc::EAGAIN)
                    || e.raw_os_error() == Some(libc::ETIMEDOUT);
                if is_timeout {
                    self.has_timed_out = true;
                    return Err(ManagerError::WorkerUnresponsive {
                        model_id: self.placement.model_id.clone(),
                        pid: self.pid(),
                        elapsed_ms,
                    });
                }
                return Err(ManagerError::WorkerIpc(format!(
                    "failed to receive WorkerHeartbeatResponse: {e}"
                )));
            }
        };

        match reply {
            IpcMessage::WorkerHeartbeatResponse(resp) => {
                let latency = t0.elapsed();
                self.last_heartbeat_latency = Some(latency);
                self.last_heartbeat_time = Some(Instant::now());
                self.has_timed_out = false;
                Ok(resp)
            }
            other => Err(ManagerError::Protocol(format!(
                "expected WorkerHeartbeatResponse, got {other:?}"
            ))),
        }
    }

    /// Instructs the worker to shut down cleanly (`ShutdownCommand` / Type ID 206).
    ///
    /// # Errors
    /// Returns [`ManagerError`] on failure.
    pub fn shutdown(&mut self, graceful: bool) -> Result<(), ManagerError> {
        if graceful && let Some(stream) = &self.stream {
            let cmd = IpcMessage::ShutdownCommand(jero_core::ipc::protocol::ShutdownCommand {
                graceful: true,
            });
            let _ = send_msg_frame(stream, &cmd, None);
        }
        self.stream = None;
        if let Some(mut child) = self.child.take() {
            if graceful {
                let start = Instant::now();
                let mut exited = false;
                while start.elapsed() < Duration::from_millis(500) {
                    if let Ok(Some(_)) = child.try_wait() {
                        exited = true;
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                if !exited {
                    let _ = child.kill();
                }
            } else {
                let _ = child.kill();
            }
            let _ = child.wait();
        }
        self.is_alive = false;
        let _ = fs::remove_file(&self.placement.socket_path);
        if let Some(controller) = &self.domain_controller {
            controller.remove_worker_domain(&self.placement.model_id)?;
        }
        Ok(())
    }

    /// Dispatches a zero-copy forward pass to this worker with deadline-bounded timeout.
    ///
    /// # Errors
    /// Returns [`ManagerError::WorkerUnresponsive`] if pass times out, or [`ManagerError`] on failure.
    #[allow(clippy::cast_possible_truncation)]
    pub fn execute_forward_pass(
        &mut self,
        req: &ForwardPassRequest,
    ) -> Result<ForwardPassResult, ManagerError> {
        if !self.is_alive() {
            let status = self
                .child
                .as_mut()
                .and_then(|c| c.try_wait().ok().flatten());
            let exit_code = status.as_ref().and_then(std::process::ExitStatus::code);
            let signal = status.as_ref().and_then(ExitStatusExt::signal);
            return Err(ManagerError::WorkerCrashed {
                model_id: self.placement.model_id.clone(),
                exit_code,
                signal,
            });
        }

        let stream = self
            .stream
            .as_ref()
            .ok_or_else(|| ManagerError::WorkerIpc("worker UDS connection is dead".to_owned()))?;

        let _ = stream.set_read_timeout(Some(self.pass_timeout));
        let _ = stream.set_write_timeout(Some(self.pass_timeout));

        let t0 = Instant::now();
        self.active_pass_start = Some(t0);

        let res = dispatch_forward_pass(stream, &mut self.arena, req);
        self.active_pass_start = None;

        match res {
            Ok(val) => {
                self.has_timed_out = false;
                Ok(val)
            }
            Err(e) => {
                let elapsed_ms = t0.elapsed().as_millis() as u64;
                let is_timeout = match &e {
                    ManagerError::Io(io_err) => {
                        io_err.kind() == std::io::ErrorKind::WouldBlock
                            || io_err.kind() == std::io::ErrorKind::TimedOut
                            || io_err.raw_os_error() == Some(libc::EAGAIN)
                            || io_err.raw_os_error() == Some(libc::ETIMEDOUT)
                    }
                    ManagerError::WorkerIpc(msg) => {
                        msg.contains("timed out")
                            || msg.contains("Resource temporarily unavailable")
                            || msg.contains("Operation timed out")
                    }
                    _ => false,
                };

                if is_timeout {
                    self.has_timed_out = true;
                    return Err(ManagerError::WorkerUnresponsive {
                        model_id: self.placement.model_id.clone(),
                        pid: self.pid(),
                        elapsed_ms,
                    });
                }

                // Check if process crashed mid-pass
                if !self.is_alive() {
                    let status = self
                        .child
                        .as_mut()
                        .and_then(|c| c.try_wait().ok().flatten());
                    let exit_code = status.as_ref().and_then(std::process::ExitStatus::code);
                    let signal = status.as_ref().and_then(ExitStatusExt::signal);
                    return Err(ManagerError::WorkerCrashed {
                        model_id: self.placement.model_id.clone(),
                        exit_code,
                        signal,
                    });
                }

                Err(e)
            }
        }
    }

    /// Dispatches a zero-copy forward pass to this worker with deadline-bounded timeout.
    ///
    /// Alias for [`execute_forward_pass`](Self::execute_forward_pass) fulfilling US-06.3 (#75) requirements.
    ///
    /// # Errors
    /// Returns [`ManagerError::WorkerUnresponsive`] if pass times out, or [`ManagerError`] on failure.
    pub fn dispatch_forward_pass(
        &mut self,
        req: &ForwardPassRequest,
    ) -> Result<ForwardPassResult, ManagerError> {
        self.execute_forward_pass(req)
    }

    // ========================================================================
    // Shared Memory Arena & KV Block Meta Management (ADR-018, ADR-042)
    // ========================================================================

    /// Reads the [`ArenaHeader`] at offset 0 of the shared memory arena.
    ///
    /// # Errors
    /// Returns [`ManagerError`] on bounds check failure.
    pub fn arena_header(&self) -> Result<ArenaHeader, ManagerError> {
        let hdr = *self.arena.header()?;
        Ok(hdr)
    }

    /// Sets retention tag on the specified KV cache block index (`purge`, `persist`, `volatile`).
    ///
    /// # Errors
    /// Returns [`ManagerError`] on bounds check failure.
    pub fn set_block_tag(&mut self, block_idx: usize, tag: KvBlockTag) -> Result<(), ManagerError> {
        let block = self.arena.block_meta_mut(block_idx)?;
        block.set_tag(tag);
        Ok(())
    }

    /// Returns the metadata record for the specified KV cache block index.
    ///
    /// # Errors
    /// Returns [`ManagerError`] on bounds check failure.
    pub fn get_block_meta(&self, block_idx: usize) -> Result<KvBlockMeta, ManagerError> {
        let block = *self.arena.block_meta(block_idx)?;
        Ok(block)
    }

    /// Updates the committed token count on the specified KV cache block index.
    ///
    /// # Errors
    /// Returns [`ManagerError`] on bounds check failure.
    pub fn set_block_committed_tokens(
        &mut self,
        block_idx: usize,
        tokens: u32,
    ) -> Result<(), ManagerError> {
        let block = self.arena.block_meta_mut(block_idx)?;
        block.set_committed_tokens(tokens);
        Ok(())
    }

    /// Updates the 256-bit sampler PRNG state on the specified KV cache block index.
    ///
    /// # Errors
    /// Returns [`ManagerError`] on bounds check failure.
    pub fn set_block_rng_state(
        &mut self,
        block_idx: usize,
        rng_state: [u64; 4],
    ) -> Result<(), ManagerError> {
        let block = self.arena.block_meta_mut(block_idx)?;
        block.sampler_rng_state = rng_state;
        Ok(())
    }

    /// Marks a block for purging and zeroing (`KvBlockTag::Purge`).
    ///
    /// # Errors
    /// Returns [`ManagerError`] on bounds check failure.
    pub fn purge_block(&mut self, block_idx: usize) -> Result<(), ManagerError> {
        self.set_block_tag(block_idx, KvBlockTag::Purge)?;
        self.set_block_committed_tokens(block_idx, 0)?;
        Ok(())
    }

    /// Marks a block as persistent checkpoint (`KvBlockTag::Persist`).
    ///
    /// # Errors
    /// Returns [`ManagerError`] on bounds check failure.
    pub fn persist_block(&mut self, block_idx: usize) -> Result<(), ManagerError> {
        self.set_block_tag(block_idx, KvBlockTag::Persist)
    }

    /// Marks a block as volatile context (`KvBlockTag::Volatile`).
    ///
    /// # Errors
    /// Returns [`ManagerError`] on bounds check failure.
    pub fn mark_volatile_block(&mut self, block_idx: usize) -> Result<(), ManagerError> {
        self.set_block_tag(block_idx, KvBlockTag::Volatile)
    }

    /// Inspects the surviving arena metadata across `block_indices` to reconstruct resumption state (ADR-026, US-16).
    ///
    /// # Errors
    /// Returns [`ManagerError`] on bounds check failure.
    pub fn inspect_resumption_state(
        &self,
        block_indices: &[u32],
        prompt_len: u32,
    ) -> Result<ResumptionSnapshot, ManagerError> {
        let mut total_committed: u32 = 0;
        let mut last_rng_state = [42_u64, 0, 0, 0];

        for &b_idx in block_indices {
            let meta = self.arena.block_meta(b_idx as usize)?;
            total_committed += meta.committed_token_count;
            if meta.committed_token_count > 0 && !meta.sampler_rng_state.iter().all(|&x| x == 0) {
                last_rng_state = meta.sampler_rng_state;
            }
        }

        let skip_prefill = total_committed >= prompt_len && total_committed > 0;
        let next_decode_pos = total_committed;

        Ok(ResumptionSnapshot {
            total_committed_tokens: total_committed,
            skip_prefill,
            next_decode_pos,
            sampler_rng_state: last_rng_state,
        })
    }

    /// Resumes autoregressive decode loop starting from `committed_token_count` without re-running prefill.
    ///
    /// # Errors
    /// Returns [`ManagerError`] on failure.
    pub fn resume_decode(
        &mut self,
        request_id: u64,
        sequence_id: u64,
        prompt_len: u32,
        block_indices: &[u32],
        last_token: u32,
    ) -> Result<ForwardPassResult, ManagerError> {
        let snapshot = self.inspect_resumption_state(block_indices, prompt_len)?;
        if !snapshot.skip_prefill {
            return Err(ManagerError::IncompletePrefillResumptionNotSupported {
                committed_tokens: snapshot.total_committed_tokens,
                prompt_len,
            });
        }
        let req = ForwardPassRequest::new_decode(
            request_id,
            sequence_id,
            last_token,
            snapshot.next_decode_pos,
            block_indices.to_vec(),
        );
        self.execute_forward_pass(&req)
    }

    /// Atomically commits forced jump-forward token counts across KV block checkpoints (ADR-026).
    ///
    /// Validates capacity across `block_indices` prior to mutating any block metadata so failed or
    /// oversized bursts leave zero torn KV checkpoint state. Returns the updated cumulative committed
    /// token count across `block_indices`.
    ///
    /// # Errors
    /// Returns [`ManagerError`] if `block_indices` is empty, block lookup fails, or capacity is exceeded.
    pub fn commit_jump_forward_checkpoint(
        &mut self,
        block_indices: &[u32],
        burst_token_count: u32,
        rng_state: [u64; 4],
    ) -> Result<u32, ManagerError> {
        if block_indices.is_empty() {
            return Err(ManagerError::Kv(
                "commit_jump_forward_checkpoint requires at least one block index".to_owned(),
            ));
        }
        let tokens_per_block = self.arena.header()?.tokens_per_block.max(1);
        let mut available_room = 0_u32;
        let mut existing_total = 0_u32;

        for &b_idx in block_indices {
            let meta = self.arena.block_meta(b_idx as usize)?;
            existing_total = existing_total.saturating_add(meta.committed_token_count);
            available_room = available_room
                .saturating_add(tokens_per_block.saturating_sub(meta.committed_token_count));
        }

        if burst_token_count > available_room {
            return Err(ManagerError::Kv(format!(
                "jump-forward burst of {burst_token_count} tokens exceeds remaining block capacity ({available_room})"
            )));
        }

        let mut remaining = burst_token_count;
        for &b_idx in block_indices {
            let block = self.arena.block_meta_mut(b_idx as usize)?;
            let room = tokens_per_block.saturating_sub(block.committed_token_count);
            let step = room.min(remaining);
            if step > 0 {
                block.set_committed_tokens(block.committed_token_count.saturating_add(step));
                block.sampler_rng_state = rng_state;
                remaining = remaining.saturating_sub(step);
            } else if burst_token_count == 0 && block.committed_token_count > 0 {
                block.sampler_rng_state = rng_state;
            }
            if remaining == 0 && burst_token_count > 0 {
                break;
            }
        }

        Ok(existing_total.saturating_add(burst_token_count))
    }
}

/// Resumption snapshot describing context state recovered from surviving shared memory arena (ADR-026, ADR-042, US-16).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResumptionSnapshot {
    /// Total number of committed tokens across all active blocks.
    pub total_committed_tokens: u32,
    /// Whether prompt prefill has already been fully committed in the arena.
    pub skip_prefill: bool,
    /// Next sequence position to decode.
    pub next_decode_pos: u32,
    /// Recovered deterministic sampler PRNG state.
    pub sampler_rng_state: [u64; 4],
}

impl Drop for ManagedWorker {
    fn drop(&mut self) {
        let _ = self.shutdown(false);
    }
}

fn build_worker_command(
    bin_path: &Path,
    placement: &WorkerPlacement,
) -> Result<Command, ManagerError> {
    let mut cmd = Command::new(bin_path);
    cmd.arg("--model").arg(&placement.weights_path);
    cmd.arg("--socket").arg(&placement.socket_path);
    cmd.arg("--cluster").arg(&placement.cluster);

    if placement.affinity.is_some() {
        let compute_mask = resolve_worker_compute_mask(placement)?;
        cmd.arg("--affinity").arg(format!("0x{compute_mask:04X}"));
    }
    if let Some(threads) = placement.threads {
        cmd.arg("--threads").arg(threads.to_string());
    }
    if let Some(limit) = placement.memlock_limit {
        cmd.arg("--memlock-limit").arg(limit.to_string());
    }
    if placement.residency_mode_explicit {
        let engine_mode = placement.residency_mode.engine_memory_mode();
        cmd.arg("--memory-mode").arg(engine_mode);
        cmd.env(ENV_JERO_ENGINE_MEMORY_MODE, engine_mode);
        cmd.env(ENV_JERO_RESIDENCY_MODE, placement.residency_mode.as_str());
    }
    cmd.arg("--model-id").arg(&placement.model_id);
    Ok(cmd)
}

/// Spawns an isolated `k3-worker` process and establishes UDS IPC with arena transfer.
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn spawn_and_attach_process(
    placement: &WorkerPlacement,
    arena: &SharedMemoryArena,
    arena_id: u64,
    arena_bytes: usize,
    n_ctx: u32,
    max_blocks: u32,
) -> Result<(Child, UnixStream), ManagerError> {
    // 1. Prepare socket path and bind listener
    let socket_path = &placement.socket_path;
    if socket_path.exists() {
        let _ = fs::remove_file(socket_path);
    }
    if let Some(parent) = socket_path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        fs::create_dir_all(parent)?;
    }

    let listener = UnixListener::bind(socket_path).map_err(|e| {
        ManagerError::WorkerSpawn(format!(
            "failed to bind supervisor listener on '{}': {e}",
            socket_path.display()
        ))
    })?;

    listener.set_nonblocking(true).map_err(|e| {
        ManagerError::WorkerSpawn(format!("failed to set nonblocking listener: {e}"))
    })?;

    // 2. Resolve worker binary
    let bin_path = if let Some(bin) = &placement.worker_binary {
        bin.clone()
    } else {
        find_worker_binary()?
    };

    // 3. Spawn isolated compute worker process
    let mut cmd = build_worker_command(&bin_path, placement)?;

    let mut child = cmd.spawn().map_err(|e| {
        let _ = fs::remove_file(socket_path);
        ManagerError::WorkerSpawn(format!(
            "failed to spawn worker process '{}': {e}",
            bin_path.display()
        ))
    })?;

    // 4. Accept incoming connection from worker with 5-second timeout and fast exit detection
    let start_wait = Instant::now();
    let timeout = Duration::from_secs(5);
    let mut stream: Option<UnixStream> = None;

    while start_wait.elapsed() < timeout {
        match listener.accept() {
            Ok((s, _)) => {
                stream = Some(s);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                // Proactively detect premature child exit without waiting full timeout
                if let Ok(Some(status)) = child.try_wait() {
                    let _ = fs::remove_file(socket_path);
                    return Err(ManagerError::WorkerSpawn(format!(
                        "worker process exited prematurely with status {status}"
                    )));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = fs::remove_file(socket_path);
                return Err(ManagerError::WorkerSpawn(format!("accept error: {e}")));
            }
        }
    }

    let Some(stream) = stream else {
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_file(socket_path);
        return Err(ManagerError::WorkerSpawn(format!(
            "worker failed to connect to socket '{}' within timeout",
            socket_path.display()
        )));
    };

    if let Err(e) = stream.set_nonblocking(false) {
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_file(socket_path);
        return Err(ManagerError::WorkerSpawn(format!(
            "failed to set stream blocking: {e}"
        )));
    }

    let attach_timeout = Duration::from_secs(5);
    let _ = stream.set_read_timeout(Some(attach_timeout));
    let _ = stream.set_write_timeout(Some(attach_timeout));

    // 5. Transfer shared-memory arena FD via SCM_RIGHTS (AttachArenaCommand / Type ID 201)
    let arena_fd = match arena.duplicate_fd() {
        Ok(fd) => fd,
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_file(socket_path);
            return Err(ManagerError::Shm(e));
        }
    };

    let attach_cmd = IpcMessage::AttachArenaCommand(AttachArenaCommand {
        arena_id,
        arena_bytes: arena_bytes as u64,
        n_ctx,
        max_blocks,
    });

    if let Err(e) = send_msg_frame(&stream, &attach_cmd, Some(arena_fd.as_raw_fd())) {
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_file(socket_path);
        return Err(ManagerError::WorkerIpc(format!(
            "failed to send AttachArenaCommand via SCM_RIGHTS: {e}"
        )));
    }

    // 6. Await confirmation frame from worker (Type ID 206 with StatusCode::Success)
    let (header, payload, _) = match recv_frame(stream.as_raw_fd()) {
        Ok(f) => f,
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_file(socket_path);
            return Err(ManagerError::WorkerIpc(format!(
                "failed to receive AttachArena response: {e}"
            )));
        }
    };

    if header.type_id != 206 {
        let _ = child.kill();
        let _ = child.wait();
        let _ = fs::remove_file(socket_path);
        return Err(ManagerError::Protocol(format!(
            "expected AttachArena response type 206, got {}",
            header.type_id
        )));
    }

    if payload.len() >= 4 {
        let status_code = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
        let status = StatusCode::from_u32(status_code);
        if !status.is_success() {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_file(socket_path);
            return Err(ManagerError::Status {
                status,
                message: format!("AttachArena returned failure status: {status:?}"),
            });
        }
    }

    Ok((child, stream))
}

/// Default maximum number of simultaneously active models loaded in memory (ADR-043).
pub const DEFAULT_MAX_ACTIVE_MODELS: usize = 3;

/// Control-plane supervisor managing isolated compute workers and orchestrating recovery.
#[derive(Debug)]
pub struct WorkerSupervisor {
    workers: HashMap<String, ManagedWorker>,
    domain_controller: Arc<dyn IsolationDomainController>,
    capacity: ResolvedControlCapacity,
    default_heartbeat_timeout: Duration,
    default_pass_timeout: Duration,
    max_active_models: usize,
}

impl Default for WorkerSupervisor {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkerSupervisor {
    /// Constructs a new [`WorkerSupervisor`] using the default cgroup v2 domain controller
    /// and default resolved control plane capacity.
    #[must_use]
    #[allow(clippy::missing_panics_doc)]
    pub fn new() -> Self {
        let capacity = ControlPlaneCapacityConfig::default()
            .resolve_default()
            .expect("default control plane capacity resolution is guaranteed valid");
        Self {
            workers: HashMap::new(),
            domain_controller: Arc::new(CgroupV2DomainController::default()),
            capacity,
            default_heartbeat_timeout: DEFAULT_HEARTBEAT_TIMEOUT,
            default_pass_timeout: DEFAULT_PASS_TIMEOUT,
            max_active_models: DEFAULT_MAX_ACTIVE_MODELS,
        }
    }

    /// Returns the maximum allowed active models loaded concurrently.
    #[must_use]
    pub const fn max_active_models(&self) -> usize {
        self.max_active_models
    }

    /// Sets the maximum allowed active models loaded concurrently.
    pub fn set_max_active_models(&mut self, max: usize) {
        self.max_active_models = max;
    }

    /// Sets the maximum allowed active models loaded concurrently using builder syntax.
    #[must_use]
    pub const fn with_max_active_models(mut self, max: usize) -> Self {
        self.max_active_models = max;
        self
    }

    /// Sets the custom [`IsolationDomainController`] for compute worker and control domain placement.
    pub fn set_domain_controller(&mut self, controller: Arc<dyn IsolationDomainController>) {
        self.domain_controller = controller;
    }

    /// Sets the custom [`IsolationDomainController`] using builder syntax.
    #[must_use]
    pub fn with_domain_controller(
        mut self,
        controller: Arc<dyn IsolationDomainController>,
    ) -> Self {
        self.domain_controller = controller;
        self
    }

    /// Sets the custom [`ResolvedControlCapacity`] for compute worker placement admission.
    pub fn set_capacity(&mut self, capacity: ResolvedControlCapacity) {
        self.capacity = capacity;
    }

    /// Sets the custom [`ResolvedControlCapacity`] using builder syntax.
    #[must_use]
    pub fn with_capacity(mut self, capacity: ResolvedControlCapacity) -> Self {
        self.capacity = capacity;
        self
    }

    /// Returns a reference to the active [`ResolvedControlCapacity`].
    #[must_use]
    pub const fn capacity(&self) -> &ResolvedControlCapacity {
        &self.capacity
    }

    /// Returns the default heartbeat timeout.
    #[must_use]
    pub const fn default_heartbeat_timeout(&self) -> Duration {
        self.default_heartbeat_timeout
    }

    /// Sets the default heartbeat timeout.
    pub fn set_default_heartbeat_timeout(&mut self, timeout: Duration) {
        self.default_heartbeat_timeout = timeout;
    }

    /// Sets the default heartbeat timeout using builder syntax.
    #[must_use]
    pub const fn with_default_heartbeat_timeout(mut self, timeout: Duration) -> Self {
        self.default_heartbeat_timeout = timeout;
        self
    }

    /// Returns the default forward pass timeout.
    #[must_use]
    pub const fn default_pass_timeout(&self) -> Duration {
        self.default_pass_timeout
    }

    /// Sets the default forward pass timeout.
    pub fn set_default_pass_timeout(&mut self, timeout: Duration) {
        self.default_pass_timeout = timeout;
    }

    /// Sets the default forward pass timeout using builder syntax.
    #[must_use]
    pub const fn with_default_pass_timeout(mut self, timeout: Duration) -> Self {
        self.default_pass_timeout = timeout;
        self
    }

    /// Returns a reference to the active [`IsolationDomainController`].
    #[must_use]
    pub fn domain_controller(&self) -> &Arc<dyn IsolationDomainController> {
        &self.domain_controller
    }

    /// Places the control plane into its isolated cgroup v2 domain (`.../control`) or OS affinity fallback.
    ///
    /// If `target_pid` is 0, targets the current process ID (`std::process::id()`).
    ///
    /// # Errors
    /// Returns [`ManagerError`] if domain placement fails.
    pub fn place_control_plane(
        &self,
        target_pid: u32,
        capacity: &ResolvedControlCapacity,
    ) -> Result<PlacementOutcome, ManagerError> {
        self.domain_controller
            .place_control_plane(target_pid, capacity)
    }

    /// Returns the number of managed workers.
    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    /// Returns a sorted list of registered model identifiers.
    #[must_use]
    pub fn model_ids(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.workers.keys().cloned().collect();
        ids.sort_unstable();
        ids
    }

    /// Returns `true` if a worker for `model_id` is registered.
    #[must_use]
    pub fn contains_model(&self, model_id: &str) -> bool {
        self.workers.contains_key(model_id)
    }

    /// Returns a reference to the [`ManagedWorker`] for `model_id`.
    #[must_use]
    pub fn get_worker(&self, model_id: &str) -> Option<&ManagedWorker> {
        self.workers.get(model_id)
    }

    /// Returns a mutable reference to the [`ManagedWorker`] for `model_id`.
    pub fn get_worker_mut(&mut self, model_id: &str) -> Option<&mut ManagedWorker> {
        self.workers.get_mut(model_id)
    }

    /// Registers a pre-constructed [`ManagedWorker`] into the supervisor.
    pub fn register_worker(&mut self, worker: ManagedWorker) {
        self.workers.insert(worker.model_id().to_owned(), worker);
    }

    /// Spawns a new isolated compute worker for the specified model placement,
    /// attaches its arena, and enforces cgroup v2 or OS affinity isolation.
    ///
    /// # Errors
    /// Returns [`ManagerError`] on spawn, IPC, or isolation domain placement failure.
    #[allow(clippy::missing_panics_doc)]
    pub fn spawn_worker(
        &mut self,
        mut placement: WorkerPlacement,
        arena: SharedMemoryArena,
        arena_id: u64,
        arena_bytes: usize,
        n_ctx: u32,
        max_blocks: u32,
    ) -> Result<&mut ManagedWorker, ManagerError> {
        // Validate model identifier and placement capacity upfront before spawning process
        validate_model_id(&placement.model_id)?;
        self.capacity.validate_worker_placement(&placement)?;
        let compute_mask = resolve_worker_compute_mask(&placement)?;

        // Enforce max_active_models concurrency cap at load time (ADR-043, US-09 Scenario 3)
        let is_existing = self.workers.contains_key(&placement.model_id);
        if !is_existing && self.workers.len() >= self.max_active_models {
            return Err(ManagerError::ConcurrencyLimitExceeded {
                active: self.workers.len(),
                max: self.max_active_models,
            });
        }

        // Enforce unprofiled conservative defaults and operator tuning invariants (US-07 Scenario 1, ADR-028, ADR-030, ADR-031)
        let is_unprofiled = placement.tuning.as_ref().is_none_or(|t| t.unprofiled);

        if is_unprofiled {
            // Unprofiled models must reside on X100 only (a100_cores == 0 per ADR-028)
            if !placement.cluster.eq_ignore_ascii_case("x100") {
                return Err(ManagerError::Affinity(jero_core::K3Error::AffinityError {
                    requested_mask: compute_mask,
                    requested_threads: placement.threads.unwrap_or(0) as usize,
                    reason: format!(
                        "unprofiled model '{}' cannot be placed on cluster '{}'; unprofiled defaults require X100 compute pool only (ADR-028, ADR-031)",
                        placement.model_id, placement.cluster
                    ),
                }));
            }

            // Unprofiled models cannot enable dynamic idle core lending or borrowing (ADR-030) or allocate A100 cores
            if let Some(ref t) = placement.tuning {
                if t.a100_cores > 0 {
                    return Err(ManagerError::Affinity(jero_core::K3Error::AffinityError {
                        requested_mask: compute_mask,
                        requested_threads: placement.threads.unwrap_or(0) as usize,
                        reason: format!(
                            "unprofiled model '{}' cannot allocate A100 cores (a100_cores: {}); unprofiled defaults require a100_cores == 0 (ADR-028, ADR-031)",
                            placement.model_id, t.a100_cores
                        ),
                    }));
                }
                if t.lend_idle_cores || t.borrow_idle_cores {
                    return Err(ManagerError::WorkerSpawn(format!(
                        "unprofiled model '{}' cannot enable dynamic idle core lending or borrowing (ADR-030)",
                        placement.model_id
                    )));
                }
            }

            // Attach conservative defaults if not explicitly set
            if placement.tuning.is_none() {
                let mut def = TuningProfile::conservative_default_with_n_ctx(n_ctx as usize);
                def.model_id = Some(placement.model_id.clone());
                placement.tuning = Some(def);
            }
        }

        // If a worker with this model_id already exists, cleanly tear it down first
        if let Some(mut existing) = self.workers.remove(&placement.model_id) {
            let _ = existing.shutdown(false);
            let _ = self
                .domain_controller
                .remove_worker_domain(&placement.model_id);
        }

        let (child, stream) =
            spawn_and_attach_process(&placement, &arena, arena_id, arena_bytes, n_ctx, max_blocks)?;

        let pid = child.id();
        let placement_outcome =
            match self
                .domain_controller
                .place_worker(pid, &placement.model_id, compute_mask)
            {
                Ok(outcome) => outcome,
                Err(e) => {
                    let mut dead_child = child;
                    let _ = dead_child.kill();
                    let _ = dead_child.wait();
                    let _ = fs::remove_file(&placement.socket_path);
                    let _ = self
                        .domain_controller
                        .remove_worker_domain(&placement.model_id);
                    return Err(e);
                }
            };

        let model_id = placement.model_id.clone();
        let heartbeat_timeout = placement
            .heartbeat_timeout
            .unwrap_or(self.default_heartbeat_timeout);
        let pass_timeout = placement.pass_timeout.unwrap_or(self.default_pass_timeout);

        let worker = ManagedWorker {
            placement,
            child: Some(child),
            stream: Some(stream),
            arena_id,
            arena_bytes,
            n_ctx,
            max_blocks,
            arena,
            generation: 1,
            is_alive: true,
            last_placement_outcome: Some(placement_outcome),
            heartbeat_timeout,
            pass_timeout,
            active_pass_start: None,
            last_heartbeat_latency: None,
            last_heartbeat_time: None,
            has_timed_out: false,
            domain_controller: Some(Arc::clone(&self.domain_controller)),
        };

        self.workers.insert(model_id.clone(), worker);
        Ok(self.workers.get_mut(&model_id).expect("worker inserted"))
    }

    /// Checks if a worker for `model_id` is alive.
    pub fn is_worker_alive(&mut self, model_id: &str) -> bool {
        self.workers
            .get_mut(model_id)
            .is_some_and(ManagedWorker::is_alive)
    }

    /// Dispatches a forward pass to the worker for `model_id`.
    ///
    /// # Errors
    /// Returns [`ManagerError`] on failure.
    pub fn forward_pass(
        &mut self,
        model_id: &str,
        req: &ForwardPassRequest,
    ) -> Result<ForwardPassResult, ManagerError> {
        let worker = self
            .workers
            .get_mut(model_id)
            .ok_or_else(|| ManagerError::ModelNotFound(model_id.to_owned()))?;

        worker.execute_forward_pass(req)
    }

    /// Dispatches a forward pass to the worker for `model_id`.
    ///
    /// Alias for [`forward_pass`](Self::forward_pass) fulfilling US-06.3 (#75) requirements.
    ///
    /// # Errors
    /// Returns [`ManagerError`] on failure.
    pub fn dispatch_forward_pass(
        &mut self,
        model_id: &str,
        req: &ForwardPassRequest,
    ) -> Result<ForwardPassResult, ManagerError> {
        self.forward_pass(model_id, req)
    }

    /// Reaps a crashed or exited worker process for `model_id`.
    ///
    /// # Errors
    /// Returns [`ManagerError`] on failure.
    pub fn reap_worker(
        &mut self,
        model_id: &str,
    ) -> Result<Option<std::process::ExitStatus>, ManagerError> {
        let worker = self
            .workers
            .get_mut(model_id)
            .ok_or_else(|| ManagerError::ModelNotFound(model_id.to_owned()))?;
        worker.reap()
    }

    /// Recovers a failed worker process: reaps the old child, spawns a replacement worker process,
    /// re-attaches it to the surviving context arena via `SCM_RIGHTS`, and increments the generation counter.
    ///
    /// The shared-memory arena, committed KV blocks, retention tags, and PRNG states remain intact.
    ///
    /// # Errors
    /// Returns [`ManagerError`] on recovery failure.
    #[allow(clippy::missing_panics_doc)]
    pub fn recover_worker(&mut self, model_id: &str) -> Result<&mut ManagedWorker, ManagerError> {
        let worker = self
            .workers
            .get_mut(model_id)
            .ok_or_else(|| ManagerError::ModelNotFound(model_id.to_owned()))?;

        // 1. Cleanly ensure previous child process is reaped/terminated and stale leaf removed
        if let Some(mut child) = worker.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        worker.is_alive = false;
        worker.stream = None;
        let model_id_owned = worker.placement.model_id.clone();

        validate_model_id(&model_id_owned)?;
        self.capacity.validate_worker_placement(&worker.placement)?;
        let compute_mask = resolve_worker_compute_mask(&worker.placement)?;
        let _ = self.domain_controller.remove_worker_domain(&model_id_owned);

        // 2. Spawn replacement worker and re-attach surviving arena via SCM_RIGHTS
        let (child, stream) = spawn_and_attach_process(
            &worker.placement,
            &worker.arena,
            worker.arena_id,
            worker.arena_bytes,
            worker.n_ctx,
            worker.max_blocks,
        )?;

        let pid = child.id();
        let placement_outcome =
            match self
                .domain_controller
                .place_worker(pid, &model_id_owned, compute_mask)
            {
                Ok(outcome) => outcome,
                Err(e) => {
                    let mut dead_child = child;
                    let _ = dead_child.kill();
                    let _ = dead_child.wait();
                    let _ = fs::remove_file(&worker.placement.socket_path);
                    let _ = self.domain_controller.remove_worker_domain(&model_id_owned);
                    return Err(e);
                }
            };

        worker.child = Some(child);
        worker.stream = Some(stream);
        worker.generation += 1;
        worker.is_alive = true;
        worker.last_placement_outcome = Some(placement_outcome);
        worker.active_pass_start = None;
        worker.has_timed_out = false;

        Ok(self.workers.get_mut(model_id).expect("worker exists"))
    }

    /// Recovers a supervised test worker by attaching a replacement mock socket stream,
    /// incrementing generation count, and restoring active state, while preserving the surviving arena.
    ///
    /// # Errors
    /// Returns [`ManagerError::ModelNotFound`] if no worker is registered for `model_id`.
    pub fn recover_test_worker(
        &mut self,
        model_id: &str,
        stream: UnixStream,
    ) -> Result<&mut ManagedWorker, ManagerError> {
        let worker = self
            .workers
            .get_mut(model_id)
            .ok_or_else(|| ManagerError::ModelNotFound(model_id.to_owned()))?;
        worker.stream = Some(stream);
        worker.generation += 1;
        worker.is_alive = true;
        worker.active_pass_start = None;
        worker.has_timed_out = false;
        Ok(worker)
    }

    /// Checks if a worker process has terminated or crashed.
    ///
    /// # Errors
    /// Returns [`ManagerError::ModelNotFound`] if no worker is registered for `model_id`.
    pub fn is_worker_crashed(&mut self, model_id: &str) -> Result<bool, ManagerError> {
        let worker = self
            .workers
            .get_mut(model_id)
            .ok_or_else(|| ManagerError::ModelNotFound(model_id.to_owned()))?;
        Ok(!worker.is_alive())
    }

    /// Inspects the surviving arena metadata for a registered model across `block_indices` (US-16).
    ///
    /// # Errors
    /// Returns [`ManagerError`] on failure.
    pub fn inspect_resumption_state(
        &self,
        model_id: &str,
        block_indices: &[u32],
        prompt_len: u32,
    ) -> Result<ResumptionSnapshot, ManagerError> {
        let worker = self
            .workers
            .get(model_id)
            .ok_or_else(|| ManagerError::ModelNotFound(model_id.to_owned()))?;
        worker.inspect_resumption_state(block_indices, prompt_len)
    }

    /// Resumes autoregressive decode execution on a recovered worker starting from `committed_token_count`.
    ///
    /// Skips prefill computation completely if prompt tokens were already committed in the surviving arena.
    ///
    /// # Errors
    /// Returns [`ManagerError`] on failure.
    pub fn resume_decode(
        &mut self,
        model_id: &str,
        request_id: u64,
        sequence_id: u64,
        prompt_len: u32,
        block_indices: &[u32],
        last_token: u32,
    ) -> Result<ForwardPassResult, ManagerError> {
        let worker = self
            .workers
            .get_mut(model_id)
            .ok_or_else(|| ManagerError::ModelNotFound(model_id.to_owned()))?;
        worker.resume_decode(
            request_id,
            sequence_id,
            prompt_len,
            block_indices,
            last_token,
        )
    }

    /// Shuts down a single supervised worker by `model_id` and tears down its
    /// delegated cgroup v2 leaf domain (`cgroup.kill` + `rmdir`).
    ///
    /// # Errors
    /// Returns [`ManagerError::ModelNotFound`] if no worker is registered for `model_id`,
    /// or [`ManagerError`] if worker shutdown or cgroup teardown fails.
    pub fn shutdown_worker(&mut self, model_id: &str, graceful: bool) -> Result<(), ManagerError> {
        let mut worker = self
            .workers
            .remove(model_id)
            .ok_or_else(|| ManagerError::ModelNotFound(model_id.to_owned()))?;
        let shutdown_res = worker.shutdown(graceful);
        let domain_res = self.domain_controller.remove_worker_domain(model_id);
        shutdown_res?;
        domain_res
    }

    /// Shuts down and unregisters all supervised workers cleanly, removing their
    /// delegated cgroup v2 worker domains.
    pub fn shutdown_all(&mut self) {
        let model_ids: Vec<String> = self.workers.keys().cloned().collect();
        for worker in self.workers.values_mut() {
            let _ = worker.shutdown(true);
        }
        self.workers.clear();
        for model_id in model_ids {
            let _ = self.domain_controller.remove_worker_domain(&model_id);
        }
    }
}

impl Drop for WorkerSupervisor {
    fn drop(&mut self) {
        self.shutdown_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jero_core::profile::PriorityClass;

    #[test]
    fn test_worker_placement_unprofiled_constructor() {
        let placement =
            WorkerPlacement::unprofiled("unprofiled-model", "/weights/test.gguf", "/tmp/test.sock");
        assert_eq!(placement.model_id, "unprofiled-model");
        assert_eq!(placement.cluster, "x100");
        assert_eq!(placement.threads, Some(6));
        assert!(placement.affinity.is_none());
        assert!(placement.tuning.is_some());

        let tuning = placement.tuning.as_ref().unwrap();
        assert!(tuning.unprofiled);
        assert_eq!(tuning.cluster, "x100");
        assert_eq!(tuning.a100_cores, 0);
        assert_eq!(tuning.x100_cores, 6);
        assert_eq!(tuning.priority_class, PriorityClass::Throughput);
        assert!(!tuning.lend_idle_cores);
        assert!(!tuning.borrow_idle_cores);
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_spawn_worker_rejects_unprofiled_on_a100() {
        let dummy_weights = PathBuf::from("/tmp/weights.gguf");
        let dummy_socket = PathBuf::from("/tmp/socket.sock");
        let arena = SharedMemoryArena::create("a100_unprofiled_arena", 4096).expect("create arena");
        let mut supervisor = WorkerSupervisor::new();

        // 8 threads on A100 passes capacity check, but unprofiled defaults require X100 only (ADR-028, ADR-031)
        let placement =
            WorkerPlacement::new("unprofiled_a100", &dummy_weights, &dummy_socket, "a100")
                .with_threads(8);

        let dup_arena = arena
            .duplicate_fd()
            .and_then(|fd| SharedMemoryArena::from_existing_fd(fd, 4096, "dup", false))
            .expect("dup arena");

        let err = supervisor
            .spawn_worker(placement, dup_arena, 1, 4096, 64, 4)
            .unwrap_err();

        assert!(matches!(err, ManagerError::Affinity(_)));
        let err_str = format!("{err}");
        assert!(err_str.contains("unprofiled defaults require X100 compute pool only"));
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn test_spawn_worker_rejects_unprofiled_with_core_lending() {
        let dummy_weights = PathBuf::from("/tmp/weights.gguf");
        let dummy_socket = PathBuf::from("/tmp/socket.sock");
        let arena =
            SharedMemoryArena::create("lending_unprofiled_arena", 4096).expect("create arena");
        let mut supervisor = WorkerSupervisor::new();

        let mut unprofiled_tuning = TuningProfile::conservative_default();
        unprofiled_tuning.lend_idle_cores = true;

        let placement =
            WorkerPlacement::new("unprofiled_lend", &dummy_weights, &dummy_socket, "x100")
                .with_threads(4)
                .with_tuning(unprofiled_tuning);

        let dup_arena = arena
            .duplicate_fd()
            .and_then(|fd| SharedMemoryArena::from_existing_fd(fd, 4096, "dup", false))
            .expect("dup arena");

        let err = supervisor
            .spawn_worker(placement, dup_arena, 1, 4096, 64, 4)
            .unwrap_err();

        assert!(matches!(err, ManagerError::WorkerSpawn(_)));
        let err_str = format!("{err}");
        assert!(err_str.contains("cannot enable dynamic idle core lending or borrowing"));
    }

    #[test]
    fn test_find_worker_binary_env_precedence_and_fallbacks() {
        use std::collections::{HashMap, HashSet};

        let ok_canon = |p: &Path| -> std::io::Result<PathBuf> { Ok(p.to_path_buf()) };
        let envs = HashMap::from([
            (ENV_JERO_ENGINE_BIN, "/opt/bin/jero-engine"),
            (ENV_JERO_WORKER_BIN, "/opt/bin/jero-worker"),
            (ENV_K3_WORKER_BIN, "/opt/bin/k3-worker"),
            ("CARGO_BIN_EXE_jero_engine", "/cargo/jero-engine"),
        ]);

        // 1. JERO_ENGINE_BIN beats JERO_WORKER_BIN and K3_WORKER_BIN
        let found = find_worker_binary_with(
            |k| envs.get(k).map(|v| (*v).to_owned()),
            None,
            None,
            None,
            |_| true,
            |_| true,
            ok_canon,
        )
        .unwrap();
        assert_eq!(found, PathBuf::from("/opt/bin/jero-engine"));

        // 2. Falls through nonexistent JERO_ENGINE_BIN to existing JERO_WORKER_BIN
        let existing_worker: HashSet<&Path> = HashSet::from([
            Path::new("/opt/bin/jero-worker"),
            Path::new("/opt/bin/k3-worker"),
        ]);
        let found_worker = find_worker_binary_with(
            |k| envs.get(k).map(|v| (*v).to_owned()),
            None,
            None,
            None,
            |p| existing_worker.contains(p),
            |p| existing_worker.contains(p),
            ok_canon,
        )
        .unwrap();
        assert_eq!(found_worker, PathBuf::from("/opt/bin/jero-worker"));

        // 3. Falls through to K3_WORKER_BIN when only legacy env binary exists
        let existing_legacy: HashSet<&Path> = HashSet::from([Path::new("/opt/bin/k3-worker")]);
        let found_legacy = find_worker_binary_with(
            |k| envs.get(k).map(|v| (*v).to_owned()),
            None,
            None,
            None,
            |p| existing_legacy.contains(p),
            |p| existing_legacy.contains(p),
            ok_canon,
        )
        .unwrap();
        assert_eq!(found_legacy, PathBuf::from("/opt/bin/k3-worker"));
    }

    #[test]
    fn test_find_worker_binary_search_order_and_default() {
        use std::collections::HashSet;

        let no_env = |_: &str| -> Option<String> { None };
        let no_fs = |_: &Path| -> bool { false };
        let ok_canon = |p: &Path| -> std::io::Result<PathBuf> { Ok(p.to_path_buf()) };

        // 1. Relative to current_exe prefers jero-engine ahead of jero-worker ahead of k3-worker
        let exe_dir_files: HashSet<&Path> = HashSet::from([
            Path::new("/build/target/debug/k3-worker"),
            Path::new("/build/target/debug/jero-worker"),
            Path::new("/build/target/debug/jero-engine"),
        ]);
        let found_exe_rel = find_worker_binary_with(
            no_env,
            None,
            Some(PathBuf::from("/build/target/debug/deps/test_bin")),
            None,
            |p| exe_dir_files.contains(p),
            |p| exe_dir_files.contains(p),
            ok_canon,
        )
        .unwrap();
        assert_eq!(
            found_exe_rel,
            PathBuf::from("/build/target/debug/jero-engine")
        );

        let exe_dir_legacy: HashSet<&Path> = HashSet::from([
            Path::new("/build/target/debug/k3-worker"),
            Path::new("/build/target/debug/jero-worker"),
        ]);
        let found_exe_worker = find_worker_binary_with(
            no_env,
            None,
            Some(PathBuf::from("/build/target/debug/deps/test_bin")),
            None,
            |p| exe_dir_legacy.contains(p),
            |p| exe_dir_legacy.contains(p),
            ok_canon,
        )
        .unwrap();
        assert_eq!(
            found_exe_worker,
            PathBuf::from("/build/target/debug/jero-worker")
        );

        // 2. CWD relative search prefers jero-engine ahead of jero-worker ahead of k3-worker
        let rel_files: HashSet<&Path> = HashSet::from([
            Path::new("target/debug/k3-worker"),
            Path::new("target/release/jero-worker"),
            Path::new("../code/target/release/jero-engine"),
        ]);
        let found_rel = find_worker_binary_with(
            no_env,
            None,
            None,
            None,
            |p| rel_files.contains(p),
            no_fs,
            ok_canon,
        )
        .unwrap();
        assert_eq!(
            found_rel,
            PathBuf::from("../code/target/release/jero-engine")
        );

        // 3. PATH search prefers jero-engine ahead of jero-worker ahead of k3-worker
        let path_os = std::env::join_paths(["/usr/local/bin", "/usr/bin"]).unwrap();
        let path_files: HashSet<&Path> = HashSet::from([
            Path::new("/usr/local/bin/k3-worker"),
            Path::new("/usr/bin/jero-engine"),
        ]);
        let found_path = find_worker_binary_with(
            no_env,
            None,
            None,
            Some(&path_os),
            |p| path_files.contains(p),
            |p| path_files.contains(p),
            ok_canon,
        )
        .unwrap();
        assert_eq!(found_path, PathBuf::from("/usr/bin/jero-engine"));

        // 4. Fallback when nothing exists returns "jero-engine"
        let found_default =
            find_worker_binary_with(no_env, None, None, None, no_fs, no_fs, ok_canon).unwrap();
        assert_eq!(found_default, PathBuf::from("jero-engine"));
    }

    #[test]
    fn test_find_worker_binary_deprioritizes_llvm_cov_target() {
        use std::collections::HashSet;

        let no_env = |_: &str| -> Option<String> { None };
        let ok_canon = |p: &Path| -> std::io::Result<PathBuf> { Ok(p.to_path_buf()) };
        let cov_exe = Some(PathBuf::from(
            "/build/target_shared/llvm-cov-target/debug/build/jero-manager/hash/out/test_bin",
        ));

        // 1. Prefer uninstrumented debug binary over sibling llvm-cov-target binary
        let both_files: HashSet<&Path> = HashSet::from([
            Path::new("/build/target_shared/llvm-cov-target/debug/jero-engine"),
            Path::new("/build/target_shared/debug/jero-engine"),
        ]);
        let found_uninstrumented = find_worker_binary_with(
            no_env,
            None,
            cov_exe.clone(),
            None,
            |p| both_files.contains(p),
            |p| both_files.contains(p),
            ok_canon,
        )
        .unwrap();
        assert_eq!(
            found_uninstrumented,
            PathBuf::from("/build/target_shared/debug/jero-engine")
        );

        // 2. Fall back to llvm-cov-target binary when no uninstrumented binary exists
        let cov_only: HashSet<&Path> = HashSet::from([Path::new(
            "/build/target_shared/llvm-cov-target/debug/jero-engine",
        )]);
        let found_fallback = find_worker_binary_with(
            no_env,
            None,
            cov_exe,
            None,
            |p| cov_only.contains(p),
            |p| cov_only.contains(p),
            ok_canon,
        )
        .unwrap();
        assert_eq!(
            found_fallback,
            PathBuf::from("/build/target_shared/llvm-cov-target/debug/jero-engine")
        );
    }

    #[test]
    fn test_build_worker_command_propagates_residency_mode() {
        let default_placement =
            WorkerPlacement::new("default-model", "/models/def.gguf", "/tmp/def.sock", "x100");
        let default_cmd =
            build_worker_command(Path::new("/usr/local/bin/jero-engine"), &default_placement)
                .expect("build default worker command");
        let default_args: Vec<&std::ffi::OsStr> = default_cmd.get_args().collect();
        assert!(
            !default_args.iter().any(|a| *a == "--memory-mode"),
            "default placement must omit --memory-mode for backward compatibility"
        );
        assert!(
            !default_cmd
                .get_envs()
                .any(|(k, _)| k == ENV_JERO_ENGINE_MEMORY_MODE || k == ENV_JERO_RESIDENCY_MODE)
        );

        let placement =
            WorkerPlacement::new("nvme-model", "/models/nvme.gguf", "/tmp/nvme.sock", "x100")
                .with_residency_mode(MemoryResidencyMode::AdaptiveZeroCopyNvme);

        let cmd = build_worker_command(Path::new("/usr/local/bin/jero-engine"), &placement)
            .expect("build worker command");
        let args: Vec<&std::ffi::OsStr> = cmd.get_args().collect();
        let pos = args
            .iter()
            .position(|a| *a == "--memory-mode")
            .expect("--memory-mode arg present");
        assert_eq!(args[pos + 1], "auto");

        let engine_env = cmd
            .get_envs()
            .find(|(k, _)| *k == ENV_JERO_ENGINE_MEMORY_MODE)
            .and_then(|(_, v)| v)
            .expect("JERO_ENGINE_MEMORY_MODE env present");
        assert_eq!(engine_env, "auto");

        let env_val = cmd
            .get_envs()
            .find(|(k, _)| *k == ENV_JERO_RESIDENCY_MODE)
            .and_then(|(_, v)| v)
            .expect("JERO_RESIDENCY_MODE env present");
        assert_eq!(env_val, "adaptive_zero_copy_nvme");
    }
}

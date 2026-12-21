//! Unit tests for US-06.3: Deadline-bounded UDS I/O & Health Supervisor (#75, #76).

#![allow(
    clippy::assert_is_empty,
    clippy::missing_panics_doc,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]

use std::mem::size_of;
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use jero_core::affinity::ControlPlaneCapacityConfig;
use jero_core::ipc::layout::ArenaHeader;
use jero_core::ipc::protocol::{
    IpcMessage, WorkerHeartbeatResponse, recv_msg_frame, send_msg_frame,
};
use jero_core::ipc::shm::SharedMemoryArena;
use jero_manager::domain::MockOsAffinityBackend;
use jero_manager::{
    ControlPlaneRuntime, ForwardPassRequest, HealthSupervisor, ManagedWorker, ManagerError,
    RecoveryAction, RecoveryTarget, SimpleTokenizer, WorkerPlacement, WorkerSupervisor,
};

fn init_dummy_arena(name: &str) -> SharedMemoryArena {
    let mut arena = SharedMemoryArena::create(name, 65536).expect("create arena");
    let hdr = ArenaHeader {
        total_bytes: 65536,
        n_ctx: 64,
        token_slots_offset: 1024,
        output_slabs_offset: 2048,
        vocab_size: 10,
        ..Default::default()
    };
    let slice = arena.slice_mut(0, 128).expect("slice hdr");
    // SAFETY: Transmuting valid aligned ArenaHeader struct to its byte representation
    let hdr_bytes = unsafe {
        std::slice::from_raw_parts((&raw const hdr).cast::<u8>(), size_of::<ArenaHeader>())
    };
    slice[..hdr_bytes.len()].copy_from_slice(hdr_bytes);
    arena
}

fn unique_socket_path(prefix: &str) -> std::path::PathBuf {
    let pid = std::process::id();
    let seq = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let candidate = std::env::temp_dir().join(format!("{prefix}_{pid}_{seq}.sock"));
    if candidate.as_os_str().len() < 100 {
        candidate
    } else {
        let short_seq = seq % 1_000_000_000;
        std::path::PathBuf::from(format!("/tmp/jm_u6_{pid}_{short_seq}.sock"))
    }
}

fn create_dummy_weights(name: &str) -> std::path::PathBuf {
    let pid = std::process::id();
    let seq = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("{name}_{pid}_{seq}.gguf"));
    let gguf = jero_core::test_helpers::create_synthetic_gguf_v3("synthetic", 32, &[]);
    let _ = std::fs::write(&path, gguf);
    path
}

// ============================================================================
// US-06.3.1 (#75): Deadline-Bounded Socket I/O Unit Tests
// ============================================================================

#[test]
fn test_sub_issue_75_heartbeat_timeout_returns_worker_unresponsive() {
    let (mgr_sock, dummy_worker) = UnixStream::pair().expect("socketpair");
    let arena = init_dummy_arena("shm_hb_timeout");

    let placement = WorkerPlacement::new("test-hb", "/dummy", "/dummy.sock", "x100")
        .with_heartbeat_timeout(Duration::from_millis(50));

    let mut worker = ManagedWorker::create_test_worker(placement, mgr_sock, arena, 1, 65536, 64, 4);

    // Dummy worker reads the request but intentionally NEVER replies
    let worker_read_handle = std::thread::spawn(move || {
        let (msg, _) = recv_msg_frame(&dummy_worker).expect("dummy receive");
        assert!(matches!(msg, IpcMessage::WorkerHeartbeatRequest(_)));
        // Do not reply, hold socket open to simulate wedged worker
        std::thread::sleep(Duration::from_millis(200));
        let _ = dummy_worker;
    });

    let res = worker.send_heartbeat();
    assert!(res.is_err(), "heartbeat must fail on unresponsive socket");

    match res.unwrap_err() {
        ManagerError::WorkerUnresponsive {
            model_id,
            pid,
            elapsed_ms,
        } => {
            assert_eq!(model_id, "test-hb");
            assert!(pid.is_none());
            assert!(
                elapsed_ms >= 30,
                "elapsed_ms must reflect deadline bound (observed {elapsed_ms}ms)"
            );
        }
        other => panic!("expected WorkerUnresponsive, got {other:?}"),
    }

    assert!(worker.has_timed_out());
    let _ = worker_read_handle.join();
}

#[test]
fn test_sub_issue_75_forward_pass_timeout_returns_worker_unresponsive() {
    let (mgr_sock, dummy_worker) = UnixStream::pair().expect("socketpair");
    let arena = init_dummy_arena("shm_pass_timeout");

    let placement = WorkerPlacement::new("test-pass", "/dummy", "/dummy.sock", "x100")
        .with_pass_timeout(Duration::from_millis(50));

    let mut worker = ManagedWorker::create_test_worker(placement, mgr_sock, arena, 1, 65536, 64, 4);

    // Dummy worker receives the ForwardPassCommand but stalls without replying
    let worker_read_handle = std::thread::spawn(move || {
        let (msg, _) = recv_msg_frame(&dummy_worker).expect("dummy receive");
        assert!(matches!(msg, IpcMessage::ForwardPassCommand(_)));
        std::thread::sleep(Duration::from_millis(200));
        let _ = dummy_worker;
    });

    let req = ForwardPassRequest::new_prefill(1001, 1, vec![1, 2, 3], vec![0]);
    let res = worker.execute_forward_pass(&req);
    assert!(
        res.is_err(),
        "forward pass must fail on unresponsive socket"
    );

    match res.unwrap_err() {
        ManagerError::WorkerUnresponsive {
            model_id,
            pid,
            elapsed_ms,
        } => {
            assert_eq!(model_id, "test-pass");
            assert!(pid.is_none());
            assert!(
                elapsed_ms >= 30,
                "elapsed_ms must reflect deadline bound (observed {elapsed_ms}ms)"
            );
        }
        other => panic!("expected WorkerUnresponsive, got {other:?}"),
    }

    assert!(worker.has_timed_out());
    assert!(!worker.is_pass_in_flight());
    let _ = worker_read_handle.join();
}

#[test]
fn test_sub_issue_75_successful_heartbeat_records_latency_and_timestamp() {
    let (mgr_sock, dummy_worker) = UnixStream::pair().expect("socketpair");
    let arena = init_dummy_arena("shm_hb_success");

    let placement = WorkerPlacement::new("test-ok", "/dummy", "/dummy.sock", "x100")
        .with_heartbeat_timeout(Duration::from_millis(500));

    let mut worker = ManagedWorker::create_test_worker(placement, mgr_sock, arena, 1, 65536, 64, 4);

    let dummy_thread = std::thread::spawn(move || {
        let (msg, _) = recv_msg_frame(&dummy_worker).expect("receive");
        if let IpcMessage::WorkerHeartbeatRequest(req) = msg {
            let resp = IpcMessage::WorkerHeartbeatResponse(WorkerHeartbeatResponse {
                timestamp_ns: req.timestamp_ns,
                is_busy: false,
                completed_passes: 42,
            });
            send_msg_frame(&dummy_worker, &resp, None).expect("send");
        }
    });

    let resp = worker.send_heartbeat().expect("heartbeat should succeed");
    assert_eq!(resp.completed_passes, 42);
    assert!(!worker.has_timed_out());
    assert!(worker.last_heartbeat_latency().is_some());
    assert!(worker.last_heartbeat_time().is_some());

    let _ = dummy_thread.join();
}

// ============================================================================
// US-06.3.2 (#76): Dedicated Spare Recovery Watchdog Thread Unit Tests
// ============================================================================

#[test]
fn test_sub_issue_76_watchdog_thread_affinity_pinning_spare_mask() {
    let capacity = ControlPlaneCapacityConfig::default()
        .resolve_default()
        .expect("valid capacity");

    let mock_affinity = Arc::new(MockOsAffinityBackend::default());
    let mut supervisor = HealthSupervisor::with_affinity_backend(
        capacity,
        Arc::clone(&mock_affinity) as Arc<dyn jero_manager::OsAffinityBackend>,
    )
    .expect("create health supervisor");

    assert_eq!(supervisor.spare_recovery_mask(), 0x0020);
    assert_eq!(supervisor.spare_recovery_core(), Some(5));
    assert!(!supervisor.is_watchdog_running());

    supervisor.start_watchdog().expect("start watchdog");
    assert!(supervisor.is_watchdog_running());

    // Verify watchdog thread executed affinity pinning to spare_recovery_mask (0x0020)
    let affinities = mock_affinity.calls();
    assert!(
        affinities.iter().any(|&(_pid, mask)| mask == 0x0020),
        "watchdog thread must pin to spare_recovery_mask 0x0020, recorded: {affinities:?}"
    );

    supervisor.stop_watchdog();
    assert!(!supervisor.is_watchdog_running());
}

#[test]
fn test_sub_issue_76_runaway_control_task_lease_preemption_and_thread_replacement() {
    let capacity = ControlPlaneCapacityConfig::default()
        .resolve_default()
        .expect("valid capacity");

    let mock_affinity = Arc::new(MockOsAffinityBackend::default());
    let runtime = Arc::new(
        ControlPlaneRuntime::with_affinity_backend(
            capacity.clone(),
            Arc::clone(&mock_affinity) as Arc<dyn jero_manager::OsAffinityBackend>,
        )
        .expect("runtime creation"),
    );

    let mut health_supervisor = HealthSupervisor::with_affinity_backend(
        capacity,
        Arc::clone(&mock_affinity) as Arc<dyn jero_manager::OsAffinityBackend>,
    )
    .expect("health supervisor")
    .with_control_runtime(Arc::clone(&runtime))
    .with_task_lease_duration(Duration::from_millis(50));

    health_supervisor.start_watchdog().expect("start watchdog");

    // Register simple tokenizer
    let mut tok = SimpleTokenizer::new();
    tok.add_token("hello", 1);
    runtime.register_tokenizer("m1", Arc::new(tok));

    // 1. Dispatch a runaway control-plane task with a 50ms lease that simulates an infinite loop
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let cancel_clone = Arc::clone(&cancel_flag);

    let runaway_res: Result<(), ManagerError> = runtime.dispatch_cancellable_task_with_lease(
        Duration::from_millis(50),
        move |token, _core| {
            while !token.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(5));
            }
            cancel_clone.store(true, Ordering::SeqCst);
        },
    );

    // Assert that the lease expired and preemption error was returned
    assert!(runaway_res.is_err(), "runaway task must be preempted");
    match runaway_res.unwrap_err() {
        ManagerError::WorkerUnresponsive {
            model_id,
            elapsed_ms,
            ..
        } => {
            assert_eq!(model_id, "control-plane");
            assert!(
                elapsed_ms >= 40,
                "elapsed time should reflect lease deadline (observed {elapsed_ms}ms)"
            );
        }
        other => panic!("expected WorkerUnresponsive, got {other:?}"),
    }

    assert!(
        cancel_flag.load(Ordering::SeqCst),
        "cooperative cancellation token must be set"
    );

    // 2. Verify that control plane responsiveness is immediately restored on that core
    let post_recovery_tokens = runtime
        .tokenize_prompt("m1", "hello", false, 64)
        .expect("tokenization must immediately succeed after worker thread replacement");
    assert_eq!(post_recovery_tokens, vec![1]);

    // 3. Verify audit events recorded (with bounded polling for watchdog thread commit)
    let start_wait = std::time::Instant::now();
    let mut found = false;
    while start_wait.elapsed() < Duration::from_millis(500) {
        if health_supervisor
            .audit_events()
            .iter()
            .any(|e| matches!(e.target, RecoveryTarget::ControlTask { .. }))
        {
            found = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(found, "audit event must record control task preemption");

    health_supervisor.stop_watchdog();
}

#[test]
fn test_sub_issue_76_audit_events_recording_and_clearing() {
    let capacity = ControlPlaneCapacityConfig::default()
        .resolve_default()
        .expect("valid capacity");

    let supervisor = HealthSupervisor::new(capacity).expect("health supervisor");

    assert!(supervisor.audit_events().is_empty());

    let event = jero_manager::RecoveryAuditEvent {
        timestamp: std::time::Instant::now(),
        target: RecoveryTarget::ControlTask {
            task_id: 101,
            core_id: 6,
        },
        reason: "task lease deadline breached (500ms limit)".to_string(),
        action: RecoveryAction::ControlTaskPreempted {
            task_id: 101,
            thread_replaced: true,
        },
    };

    let disp = format!("{event}");
    assert!(disp.contains("RECOVERY: control task 101 on core 6"));
    assert!(disp.contains("thread_replaced: true"));

    supervisor.clear_audit_events();
    assert!(supervisor.audit_events().is_empty());
}

#[test]
fn test_sub_issue_76_watchdog_thread_affinity_failure_propagates_error() {
    let capacity = ControlPlaneCapacityConfig::default()
        .resolve_default()
        .expect("valid capacity");

    let mock_affinity = Arc::new(MockOsAffinityBackend::default());
    // Configure affinity to fail on PID 0
    mock_affinity.fail_pid(0);

    let mut supervisor = HealthSupervisor::with_affinity_backend(
        capacity,
        Arc::clone(&mock_affinity) as Arc<dyn jero_manager::OsAffinityBackend>,
    )
    .expect("create health supervisor");

    let start_res = supervisor.start_watchdog();
    assert!(start_res.is_err(), "affinity failure must be propagated");
    match start_res.unwrap_err() {
        ManagerError::Affinity(_) => {}
        other => panic!("expected ManagerError::Affinity, got {other:?}"),
    }
    assert!(!supervisor.is_watchdog_running());
}

#[test]
fn test_sub_issue_76_check_once_detects_unresponsive_worker_and_recovers() {
    let capacity = ControlPlaneCapacityConfig::default()
        .resolve_default()
        .expect("valid capacity");

    let mock_affinity = Arc::new(MockOsAffinityBackend::default());
    let mut ws = WorkerSupervisor::new().with_capacity(capacity.clone());

    let (mgr_sock, dummy_worker) = UnixStream::pair().expect("socketpair");
    let arena = init_dummy_arena("shm_check_once");

    let sock_path = unique_socket_path("check_once_sock");
    let weights_path = create_dummy_weights("check_once_weights");

    let placement = WorkerPlacement::new("worker-unresp", weights_path, sock_path, "x100")
        .with_heartbeat_timeout(Duration::from_millis(50));

    let worker = ManagedWorker::create_test_worker(placement, mgr_sock, arena, 1, 65536, 64, 4);
    ws.register_worker(worker);

    let ws_arc = Arc::new(Mutex::new(ws));
    let supervisor = HealthSupervisor::with_affinity_backend(
        capacity,
        Arc::clone(&mock_affinity) as Arc<dyn jero_manager::OsAffinityBackend>,
    )
    .expect("health supervisor")
    .with_worker_supervisor(Arc::clone(&ws_arc));

    // Dummy worker thread stalls without replying to heartbeat
    let worker_stall = std::thread::spawn(move || {
        let (msg, _) = recv_msg_frame(&dummy_worker).expect("dummy receive");
        assert!(matches!(msg, IpcMessage::WorkerHeartbeatRequest(_)));
        std::thread::sleep(Duration::from_millis(150));
        let _ = dummy_worker;
    });

    // Run synchronous single health check cycle
    let events = supervisor.check_once();
    assert_eq!(events.len(), 1, "exactly one recovery event expected");
    assert!(
        matches!(events[0].target, RecoveryTarget::ComputeWorker { ref model_id, .. } if model_id == "worker-unresp"),
        "recovery target must be ComputeWorker 'worker-unresp'"
    );
    assert!(
        events[0].reason.contains("timed out") || events[0].reason.contains("heartbeat"),
        "failure reason must indicate heartbeat timeout: {}",
        events[0].reason
    );

    let _ = worker_stall.join();
}

#[test]
fn test_sub_issue_76_control_plane_runtime_affinity_failure_propagates_error() {
    let capacity = ControlPlaneCapacityConfig::default()
        .resolve_default()
        .expect("valid capacity");

    let mock_affinity = Arc::new(MockOsAffinityBackend::default());
    // Configure affinity to fail on PID 0
    mock_affinity.fail_pid(0);

    let rt_res = ControlPlaneRuntime::with_affinity_backend(
        capacity,
        Arc::clone(&mock_affinity) as Arc<dyn jero_manager::OsAffinityBackend>,
    );

    assert!(
        rt_res.is_err(),
        "control plane runtime creation must fail when affinity fails"
    );
    match rt_res.unwrap_err() {
        ManagerError::Affinity(_) => {}
        other => panic!("expected ManagerError::Affinity, got {other:?}"),
    }
}

#[test]
fn test_sub_issue_75_managed_worker_dispatch_forward_pass_alias() {
    let (mgr_sock, dummy_worker) = UnixStream::pair().expect("socketpair");
    let arena = init_dummy_arena("shm_alias_test");

    let placement = WorkerPlacement::new("test-alias", "/dummy", "/dummy.sock", "x100")
        .with_pass_timeout(Duration::from_millis(50));

    let mut worker = ManagedWorker::create_test_worker(placement, mgr_sock, arena, 1, 65536, 64, 4);

    let dummy_thread = std::thread::spawn(move || {
        let (msg, _) = recv_msg_frame(&dummy_worker).expect("receive");
        assert!(matches!(msg, IpcMessage::ForwardPassCommand(_)));
        std::thread::sleep(Duration::from_millis(150));
        let _ = dummy_worker;
    });

    let req = ForwardPassRequest::new_prefill(5001, 1, vec![1, 2, 3], vec![0]);
    let res = worker.dispatch_forward_pass(&req);
    assert!(
        res.is_err(),
        "dispatch_forward_pass must return error on timeout"
    );
    match res.unwrap_err() {
        ManagerError::WorkerUnresponsive {
            model_id,
            elapsed_ms,
            ..
        } => {
            assert_eq!(model_id, "test-alias");
            assert!(elapsed_ms >= 30);
        }
        other => panic!("expected WorkerUnresponsive, got {other:?}"),
    }

    let _ = dummy_thread.join();
}

#[test]
fn test_sub_issue_76_non_terminating_signals_preserve_worker_stream_and_liveness() {
    let (mgr_sock, _dummy_worker) = UnixStream::pair().expect("socketpair");
    let arena = init_dummy_arena("shm_sig_test");

    let placement = WorkerPlacement::new("test-sig", "/dummy", "/dummy.sock", "x100");
    let mut worker = ManagedWorker::create_test_worker(placement, mgr_sock, arena, 1, 65536, 64, 4);

    assert!(worker.is_alive());

    // Sending non-terminating signals like SIGSTOP and SIGCONT should preserve liveness
    worker.kill(libc::SIGSTOP).expect("send SIGSTOP");
    assert!(worker.is_alive());

    worker.kill(libc::SIGCONT).expect("send SIGCONT");
    assert!(worker.is_alive());
}

#[derive(Debug)]
struct PanickingOsAffinityBackend;

impl jero_manager::OsAffinityBackend for PanickingOsAffinityBackend {
    fn register_ai_thread(&self, _pid: u32, _mask: u64) -> Result<bool, ManagerError> {
        Ok(false)
    }

    fn set_affinity(&self, _pid: u32, _mask: u64) -> Result<(), ManagerError> {
        panic!("simulated panic inside affinity backend during thread initialization");
    }
}

#[test]
fn test_sub_issue_76_watchdog_thread_initialization_panic_propagates_error() {
    let capacity = ControlPlaneCapacityConfig::default()
        .resolve_default()
        .expect("valid capacity");

    let mut supervisor =
        HealthSupervisor::with_affinity_backend(capacity, Arc::new(PanickingOsAffinityBackend))
            .expect("health supervisor");

    let res = supervisor.start_watchdog();
    assert!(res.is_err(), "thread initialization panic must return Err");
    match res.unwrap_err() {
        ManagerError::WorkerSpawn(msg) => {
            assert!(msg.contains("panicked during initialization"));
        }
        other => panic!("expected WorkerSpawn, got {other:?}"),
    }
    assert!(!supervisor.is_watchdog_running());
}

#[test]
fn test_sub_issue_76_supervisor_config_timeouts_applied_to_worker_health_checks() {
    let capacity = ControlPlaneCapacityConfig::default()
        .resolve_default()
        .expect("valid capacity");

    let mock_affinity = Arc::new(MockOsAffinityBackend::default());
    let supervisor = HealthSupervisor::with_affinity_backend(
        capacity,
        Arc::clone(&mock_affinity) as Arc<dyn jero_manager::OsAffinityBackend>,
    )
    .expect("health supervisor")
    .with_heartbeat_timeout(Duration::from_millis(77))
    .with_pass_timeout(Duration::from_millis(88));

    assert_eq!(
        supervisor.config().heartbeat_timeout,
        Duration::from_millis(77)
    );
    assert_eq!(supervisor.config().pass_timeout, Duration::from_millis(88));
}

#[test]
fn test_sub_issue_76_worker_health_snapshot_updates_pid_on_recovery() {
    let capacity = ControlPlaneCapacityConfig::default()
        .resolve_default()
        .expect("valid capacity");

    let mock_affinity = Arc::new(MockOsAffinityBackend::default());
    let runtime = ControlPlaneRuntime::with_affinity_backend(
        capacity,
        Arc::clone(&mock_affinity) as Arc<dyn jero_manager::OsAffinityBackend>,
    )
    .expect("runtime creation");

    runtime.record_model_placement("model-snap".to_owned(), "x100".to_owned(), Some(1234));
    let initial_snap = runtime
        .worker_health_snapshots()
        .into_iter()
        .find(|s| s.model_id == "model-snap")
        .expect("snapshot exists");
    assert_eq!(initial_snap.pid, Some(1234));
    assert_eq!(initial_snap.generation, 1);

    // Update with new PID and generation after recovery
    runtime.update_worker_health_with_pid("model-snap", Some(5678), true, 2);

    let updated_snap = runtime
        .worker_health_snapshots()
        .into_iter()
        .find(|s| s.model_id == "model-snap")
        .expect("snapshot exists");
    assert_eq!(updated_snap.pid, Some(5678));
    assert_eq!(updated_snap.generation, 2);
    assert!(updated_snap.is_alive);

    // Update when recovery fails (None pid, is_alive false)
    runtime.update_worker_health_with_pid("model-snap", None, false, 0);
    let dead_snap = runtime
        .worker_health_snapshots()
        .into_iter()
        .find(|s| s.model_id == "model-snap")
        .expect("snapshot exists");
    assert_eq!(dead_snap.pid, None);
    assert!(!dead_snap.is_alive);
}

#[test]
fn test_sub_issue_75_worker_supervisor_dispatch_forward_pass_alias() {
    let capacity = ControlPlaneCapacityConfig::default()
        .resolve_default()
        .expect("valid capacity");

    let mut supervisor = WorkerSupervisor::new().with_capacity(capacity);
    let req = ForwardPassRequest::new_prefill(1, 1, vec![1, 2], vec![0]);

    let res = supervisor.dispatch_forward_pass("non-existent-model", &req);
    assert!(res.is_err());
    match res.unwrap_err() {
        ManagerError::ModelNotFound(m) => assert_eq!(m, "non-existent-model"),
        other => panic!("expected ModelNotFound, got {other:?}"),
    }
}

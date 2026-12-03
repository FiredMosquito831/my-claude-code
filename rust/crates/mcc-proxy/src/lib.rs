//! `mcc-proxy`: GUI-free Tokio + Axum + Hyper + Reqwest front-door gateway for My Claude Code.

pub mod auth;
pub mod gateway;
pub mod health;
pub mod learned_facts;
pub mod optimizations;
pub mod proxy_fallback;
pub mod runtime_policy;
pub mod snapshot_watch;
pub mod telemetry;
pub mod upstream;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use anyhow::{Context, Result};
use tokio::net::TcpListener;
use tokio::sync::watch;

use crate::gateway::{GatewayState, build_router};
use crate::snapshot_watch::{SharedSnapshot, spawn_snapshot_watcher};

/// Configuration for running an `mcc-proxy` server instance.
#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub host: String,
    pub port: u16,
    pub snapshot_path: Option<PathBuf>,
    pub backend_url: Option<String>,
    pub spawn_backend: Option<PathBuf>,
    pub spawn_backend_args: Vec<String>,
    pub backend_port: Option<u16>,
    pub static_dir: Option<PathBuf>,
    pub db_path: Option<PathBuf>,
}

impl Default for ProxyConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: mcc_core::DEFAULT_ISOLATED_PORT,
            snapshot_path: None,
            backend_url: None,
            spawn_backend: None,
            spawn_backend_args: Vec::new(),
            backend_port: None,
            static_dir: None,
            db_path: None,
        }
    }
}

/// Pick an available loopback TCP port by binding `127.0.0.1:0` and releasing it immediately.
pub fn pick_free_loopback_port() -> Result<u16> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")
        .context("binding ephemeral 127.0.0.1:0 to select backend port")?;
    let port = listener.local_addr()?.port();
    drop(listener);
    Ok(port)
}

/// Supervised child Python backend handle with automatic process-tree termination on drop.
pub struct ChildBackendGuard {
    child: Child,
    #[cfg(windows)]
    job: Option<win32_job::JobHandle>,
}

impl ChildBackendGuard {
    pub fn spawn(
        exe: &Path,
        args: &[String],
        backend_port: u16,
        snapshot_path: Option<&Path>,
    ) -> Result<Self> {
        Self::spawn_with_proxy_port(exe, args, backend_port, None, snapshot_path)
    }

    pub fn spawn_with_proxy_port(
        exe: &Path,
        args: &[String],
        backend_port: u16,
        proxy_port: Option<u16>,
        snapshot_path: Option<&Path>,
    ) -> Result<Self> {
        let mut cmd = Command::new(exe);
        cmd.args(args)
            .env("PORT", backend_port.to_string())
            .env("HOST", "127.0.0.1")
            .env("MCC_INTERNAL_BACKEND_PORT", backend_port.to_string())
            .env(mcc_core::RUST_DATA_PLANE_ENV, "1")
            .stdin(Stdio::null());
        if let Some(pp) = proxy_port {
            cmd.env("MCC_PROXY_PORT", pp.to_string());
        }
        if let Some(snap_path) = snapshot_path {
            cmd.env("MCC_RUNTIME_SNAPSHOT_PATH", snap_path);
        }

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt as _;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        #[cfg(windows)]
        let job = win32_job::create_kill_on_close_job();

        let child = cmd
            .spawn()
            .with_context(|| format!("spawning internal backend '{}'", exe.display()))?;

        #[cfg(windows)]
        if let Some(ref j) = job {
            use std::os::windows::io::AsRawHandle as _;
            let _ = j.assign_process(child.as_raw_handle());
        }

        Ok(Self {
            child,
            #[cfg(windows)]
            job,
        })
    }

    pub fn id(&self) -> u32 {
        self.child.id()
    }

    pub fn try_wait(&mut self) -> Result<Option<std::process::ExitStatus>> {
        Ok(self.child.try_wait()?)
    }

    pub fn terminate(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for ChildBackendGuard {
    fn drop(&mut self) {
        self.terminate();
        #[cfg(windows)]
        {
            let _ = self.job.take();
        }
    }
}

#[cfg(windows)]
mod win32_job {
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::ptr::null;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    unsafe extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *const c_void, lp_name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            h_job: *mut c_void,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: *mut c_void, h_process: *mut c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    pub struct JobHandle(*mut c_void);

    unsafe impl Send for JobHandle {}
    unsafe impl Sync for JobHandle {}

    impl JobHandle {
        pub fn assign_process(&self, process_handle: *mut c_void) -> bool {
            unsafe { AssignProcessToJobObject(self.0, process_handle) != 0 }
        }
    }

    impl Drop for JobHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
                self.0 = std::ptr::null_mut();
            }
        }
    }

    pub fn create_kill_on_close_job() -> Option<JobHandle> {
        let raw = unsafe { CreateJobObjectW(null(), null()) };
        if raw.is_null() {
            return None;
        }
        let mut info: JobObjectExtendedLimitInformation = unsafe { zeroed() };
        info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = unsafe {
            SetInformationJobObject(
                raw,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                (&raw const info).cast::<c_void>(),
                size_of::<JobObjectExtendedLimitInformation>() as u32,
            )
        };
        if ok == 0 {
            unsafe {
                CloseHandle(raw);
            }
            return None;
        }
        Some(JobHandle(raw))
    }
}

/// Running test/embedded server handle returning bound address and graceful shutdown trigger.
pub struct RunningGateway {
    pub local_addr: SocketAddr,
    pub state: Arc<GatewayState>,
    shutdown_tx: Option<watch::Sender<bool>>,
    join: Option<tokio::task::JoinHandle<()>>,
}

impl RunningGateway {
    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(true);
        }
        if let Some(handle) = self.join.take() {
            let _ = handle.await;
        }
        self.state.telemetry.flush_and_close();
    }
}

/// Spawn `mcc-proxy` onto an already-bound `TcpListener` (ideal for tests and embedding).
pub fn spawn_gateway_on_listener(
    listener: TcpListener,
    config: ProxyConfig,
) -> Result<RunningGateway> {
    let local_addr = listener.local_addr()?;
    let shared_snapshot = SharedSnapshot::new(config.snapshot_path.clone());
    if let Some(ref path) = config.snapshot_path
        && path.is_file()
    {
        let _ = shared_snapshot.load_from_path(path);
    }

    let state = Arc::new(GatewayState::new(
        shared_snapshot.clone(),
        config.backend_url.clone(),
        config.spawn_backend.is_some(),
        config.static_dir.clone(),
        config.db_path.clone(),
    ));
    if let Some(snap) = shared_snapshot.current().snapshot.as_ref()
        && !snap.config_dir.trim().is_empty()
    {
        let _ = state
            .telemetry
            .ensure_open(&PathBuf::from(&snap.config_dir).join("requests.db"));
    }

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let _watcher = spawn_snapshot_watcher(shared_snapshot, shutdown_rx.clone());

    if let Some(ref backend_url) = config.backend_url {
        let poll_state = state.clone();
        let poll_url = format!("{}/health", backend_url.trim_end_matches('/'));
        let mut poll_shutdown = shutdown_rx.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_millis(150));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tokio::select! {
                    _ = interval.tick() => {
                        if let Ok(resp) = poll_state
                            .backend_client
                            .get(&poll_url)
                            .timeout(Duration::from_millis(500))
                            .send()
                            .await
                            && resp.status().is_success()
                        {
                            poll_state.backend_ready.store(true, Ordering::Release);
                            break;
                        }
                    }
                    changed = poll_shutdown.changed() => {
                        if changed.is_err() || *poll_shutdown.borrow() {
                            break;
                        }
                    }
                }
            }
        });
    }

    let app = build_router(state.clone()).into_make_service_with_connect_info::<SocketAddr>();
    let mut server_shutdown = shutdown_rx;
    let join = tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                while !*server_shutdown.borrow() {
                    if server_shutdown.changed().await.is_err() {
                        break;
                    }
                }
            })
            .await;
    });

    Ok(RunningGateway {
        local_addr,
        state,
        shutdown_tx: Some(shutdown_tx),
        join: Some(join),
    })
}

/// Run the full `mcc-proxy` CLI server including optional supervised child backend.
pub async fn run_proxy_server(mut config: ProxyConfig) -> Result<()> {
    let bind_addr = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&bind_addr)
        .await
        .with_context(|| format!("binding mcc-proxy listener on {bind_addr}"))?;

    let local_port = listener.local_addr()?.port();
    let mut child_guard: Option<ChildBackendGuard> = None;
    if let Some(ref exe) = config.spawn_backend {
        let backend_port = match config.backend_port {
            Some(p) => p,
            None => pick_free_loopback_port()?,
        };
        config.backend_url = Some(format!("http://127.0.0.1:{backend_port}"));
        let guard = ChildBackendGuard::spawn_with_proxy_port(
            exe,
            &config.spawn_backend_args,
            backend_port,
            Some(local_port),
            config.snapshot_path.as_deref(),
        )?;
        child_guard = Some(guard);
    }

    let running = spawn_gateway_on_listener(listener, config)?;

    // Wait for Ctrl-C / SIGTERM or unexpected child backend exit
    let mut child_poll = tokio::time::interval(Duration::from_millis(250));
    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                break;
            }
            _ = child_poll.tick() => {
                if let Some(ref mut guard) = child_guard
                    && let Ok(Some(status)) = guard.try_wait()
                {
                    eprintln!("mcc-proxy: internal backend exited ({status}); shutting down.");
                    break;
                }
            }
        }
    }

    running.shutdown().await;
    if let Some(mut guard) = child_guard {
        guard.terminate();
    }
    Ok(())
}

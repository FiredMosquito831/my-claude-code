//! Cross-platform interactive PTY bridge (Win32 ConPTY + POSIX PTY).
//!
//! Mirrors `my_claude_code.runtime.remote.pty_bridge`:
//! - `win_exec_argv`: wraps `.cmd` / `.bat` shims with `cmd.exe /c` on Windows.
//! - `SCROLLBACK_MAX_BYTES = 256 * 1024`: bounded output ring buffer.
//! - Async spawn, write, resize, signal (`SIGINT` -> `\x03`), subscribe, and clean close.

use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use tokio::sync::broadcast;

pub const SCROLLBACK_MAX_BYTES: usize = 256 * 1024;
pub const READ_CHUNK_SIZE: usize = 4096;

/// Wraps `.cmd` / `.bat` shims with `cmd.exe /c` when `is_windows` is true.
pub fn win_exec_argv_for_platform(argv: &[String], is_windows: bool) -> Vec<String> {
    if is_windows {
        if let Some(first) = argv.first() {
            let lower = first.to_ascii_lowercase();
            if lower.ends_with(".cmd") || lower.ends_with(".bat") {
                let mut out = Vec::with_capacity(argv.len() + 2);
                out.push("cmd.exe".to_string());
                out.push("/c".to_string());
                out.extend(argv.iter().cloned());
                return out;
            }
        }
    }
    argv.to_vec()
}

/// Wraps `.cmd` / `.bat` shims with `cmd.exe /c` on Windows (`pty_bridge.win_exec_argv`).
pub fn win_exec_argv(argv: &[String]) -> Vec<String> {
    win_exec_argv_for_platform(argv, cfg!(windows))
}

/// Clamps terminal columns to `[20, 500]`.
pub fn clamp_cols(cols: u16) -> u16 {
    cols.clamp(20, 500)
}

/// Clamps terminal rows to `[5, 200]`.
pub fn clamp_rows(rows: u16) -> u16 {
    rows.clamp(5, 200)
}

/// Quotes an argument slice into a Windows command line matching Python `subprocess.list2cmdline`.
pub fn quote_windows_cmdline(argv: &[String]) -> String {
    let mut result = String::new();
    for (idx, arg) in argv.iter().enumerate() {
        if idx > 0 {
            result.push(' ');
        }
        let needquote = arg.is_empty() || arg.chars().any(|c| c == ' ' || c == '\t');
        if needquote {
            result.push('"');
        }
        let mut bs_buf = String::new();
        for ch in arg.chars() {
            if ch == '\\' {
                bs_buf.push('\\');
            } else if ch == '"' {
                result.push_str(&bs_buf);
                result.push_str(&bs_buf);
                bs_buf.clear();
                result.push_str("\\\"");
            } else {
                if !bs_buf.is_empty() {
                    result.push_str(&bs_buf);
                    bs_buf.clear();
                }
                result.push(ch);
            }
        }
        if !bs_buf.is_empty() {
            result.push_str(&bs_buf);
        }
        if needquote {
            result.push_str(&bs_buf);
            result.push('"');
        }
    }
    result
}

/// Bounded 256 KiB FIFO scrollback ring buffer matching `PtySession._append_output`.
#[derive(Debug, Default)]
pub struct ScrollbackBuffer {
    chunks: VecDeque<Vec<u8>>,
    total_bytes: usize,
    max_bytes: usize,
}

impl ScrollbackBuffer {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            chunks: VecDeque::new(),
            total_bytes: 0,
            max_bytes,
        }
    }

    pub fn push(&mut self, chunk: &[u8]) {
        if chunk.is_empty() {
            return;
        }
        self.chunks.push_back(chunk.to_vec());
        self.total_bytes += chunk.len();
        while self.total_bytes > self.max_bytes {
            let Some(dropped) = self.chunks.pop_front() else {
                break;
            };
            self.total_bytes -= dropped.len();
        }
    }

    pub fn snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.total_bytes);
        for chunk in &self.chunks {
            out.extend_from_slice(chunk);
        }
        out
    }

    pub fn len(&self) -> usize {
        self.total_bytes
    }

    pub fn is_empty(&self) -> bool {
        self.total_bytes == 0
    }
}

/// Events emitted by `PtyBridge` subscribers.
#[derive(Debug, Clone)]
pub enum PtyOutputEvent {
    Data(Vec<u8>),
    Exited(i32),
}

struct SharedState {
    pid: Option<u32>,
    exit_code: Option<i32>,
    closed: bool,
    scrollback: ScrollbackBuffer,
    platform: platform::PlatformHandles,
}

/// Cross-platform async interactive PTY bridge with 256 KiB scrollback replay.
pub struct PtyBridge {
    shared: Arc<Mutex<SharedState>>,
    tx: broadcast::Sender<PtyOutputEvent>,
    closing: Arc<AtomicBool>,
    reader_handle: Mutex<Option<tokio::task::JoinHandle<()>>>,
    waiter_handle: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl PtyBridge {
    /// Spawns `argv` inside a real OS PTY (ConPTY on Windows, POSIX PTY on Unix).
    pub async fn spawn(
        argv: &[String],
        cwd: &Path,
        env: Option<&BTreeMap<String, String>>,
        cols: u16,
        rows: u16,
    ) -> Result<Self> {
        if argv.is_empty() {
            bail!("PTY argv must not be empty");
        }
        let mut merged_env: BTreeMap<String, String> = match env {
            Some(map) => map.clone(),
            None => std::env::vars().collect(),
        };
        merged_env
            .entry("TERM".to_string())
            .or_insert_with(|| "xterm-256color".to_string());
        merged_env
            .entry("COLORTERM".to_string())
            .or_insert_with(|| "truecolor".to_string());

        let bounded_cols = clamp_cols(cols);
        let bounded_rows = clamp_rows(rows);
        let argv_owned = argv.to_vec();
        let cwd_owned = cwd.to_path_buf();

        let (pid, handles) = tokio::task::spawn_blocking(move || {
            platform::spawn_pty(
                &argv_owned,
                &cwd_owned,
                &merged_env,
                bounded_cols,
                bounded_rows,
            )
        })
        .await
        .context("joining PTY spawn blocking task")??;

        let (tx, _rx) = broadcast::channel(1024);
        let shared = Arc::new(Mutex::new(SharedState {
            pid: Some(pid),
            exit_code: None,
            closed: false,
            scrollback: ScrollbackBuffer::new(SCROLLBACK_MAX_BYTES),
            platform: handles,
        }));
        let closing = Arc::new(AtomicBool::new(false));

        let reader_shared = Arc::clone(&shared);
        let reader_tx = tx.clone();
        let reader_handle = tokio::task::spawn_blocking(move || {
            platform::read_loop(&reader_shared, &reader_tx);
        });

        let waiter_shared = Arc::clone(&shared);
        let waiter_tx = tx.clone();
        let waiter_handle = tokio::task::spawn_blocking(move || {
            platform::wait_loop(&waiter_shared, &waiter_tx);
        });

        Ok(Self {
            shared,
            tx,
            closing,
            reader_handle: Mutex::new(Some(reader_handle)),
            waiter_handle: Mutex::new(Some(waiter_handle)),
        })
    }

    pub fn pid(&self) -> Option<u32> {
        self.shared.lock().expect("PtyBridge mutex poisoned").pid
    }

    pub fn exit_code(&self) -> Option<i32> {
        self.shared
            .lock()
            .expect("PtyBridge mutex poisoned")
            .exit_code
    }

    pub fn is_closed(&self) -> bool {
        self.shared.lock().expect("PtyBridge mutex poisoned").closed
    }

    pub fn scrollback_bytes(&self) -> Vec<u8> {
        self.shared
            .lock()
            .expect("PtyBridge mutex poisoned")
            .scrollback
            .snapshot()
    }

    /// Returns `(initial_scrollback, already_closed, receiver)` atomically so subscribers
    /// never miss bytes between snapshot and live streaming.
    pub fn subscribe(&self) -> (Vec<u8>, bool, broadcast::Receiver<PtyOutputEvent>) {
        let guard = self.shared.lock().expect("PtyBridge mutex poisoned");
        let snapshot = guard.scrollback.snapshot();
        let closed = guard.closed;
        let rx = self.tx.subscribe();
        (snapshot, closed, rx)
    }

    /// Writes bytes to the PTY input side.
    pub async fn write(&self, data: &[u8]) -> Result<()> {
        if data.is_empty() || self.is_closed() {
            return Ok(());
        }
        let shared = Arc::clone(&self.shared);
        let owned = data.to_vec();
        tokio::task::spawn_blocking(move || platform::write_pty(&shared, &owned))
            .await
            .context("joining PTY write task")?
    }

    /// Resizes the PTY window (`cols` clamped to `[20, 500]`, `rows` clamped to `[5, 200]`).
    pub async fn resize(&self, cols: u16, rows: u16) -> Result<()> {
        if self.is_closed() {
            return Ok(());
        }
        let bounded_cols = clamp_cols(cols);
        let bounded_rows = clamp_rows(rows);
        let shared = Arc::clone(&self.shared);
        tokio::task::spawn_blocking(move || {
            platform::resize_pty(&shared, bounded_cols, bounded_rows)
        })
        .await
        .context("joining PTY resize task")?
    }

    /// Sends `SIGINT` (writes `\x03`) or another POSIX signal (`SIGTERM`, `SIGKILL`, etc.).
    pub async fn send_signal(&self, sig_name: &str) -> Result<()> {
        if self.is_closed() {
            return Ok(());
        }
        if sig_name.eq_ignore_ascii_case("SIGINT") {
            return self.write(b"\x03").await;
        }
        let shared = Arc::clone(&self.shared);
        let sig = sig_name.to_ascii_uppercase();
        tokio::task::spawn_blocking(move || platform::send_signal_pty(&shared, &sig))
            .await
            .context("joining PTY signal task")?
    }

    /// Waits for the child process to exit (if not already exited) and returns its exit code.
    pub async fn wait(&self) -> Option<i32> {
        let waiter = {
            let mut guard = self
                .waiter_handle
                .lock()
                .expect("waiter_handle mutex poisoned");
            guard.take()
        };
        if let Some(handle) = waiter {
            let _ = handle.await;
        }
        let reader = {
            let mut guard = self
                .reader_handle
                .lock()
                .expect("reader_handle mutex poisoned");
            guard.take()
        };
        if let Some(handle) = reader {
            let _ = tokio::time::timeout(std::time::Duration::from_secs(2), handle).await;
        }
        self.exit_code()
    }

    /// Terminates the child process (if still alive) and cleans up all OS handles.
    pub async fn close(&self) -> Result<()> {
        if self.closing.swap(true, Ordering::SeqCst) {
            return Ok(());
        }
        let shared = Arc::clone(&self.shared);
        tokio::task::spawn_blocking(move || {
            platform::close_pty(&shared);
        })
        .await
        .context("joining PTY close task")?;

        let waiter = {
            let mut guard = self
                .waiter_handle
                .lock()
                .expect("waiter_handle mutex poisoned");
            guard.take()
        };
        if let Some(handle) = waiter {
            let _ = tokio::time::timeout(std::time::Duration::from_secs(2), handle).await;
        }
        let reader = {
            let mut guard = self
                .reader_handle
                .lock()
                .expect("reader_handle mutex poisoned");
            guard.take()
        };
        if let Some(handle) = reader {
            let _ = tokio::time::timeout(std::time::Duration::from_secs(2), handle).await;
        }
        Ok(())
    }
}

impl Drop for PtyBridge {
    fn drop(&mut self) {
        if !self.closing.swap(true, Ordering::SeqCst) {
            platform::cleanup_handles_sync(&self.shared);
        }
    }
}

fn append_output_and_broadcast(
    shared: &Arc<Mutex<SharedState>>,
    tx: &broadcast::Sender<PtyOutputEvent>,
    chunk: &[u8],
) {
    if chunk.is_empty() {
        return;
    }
    {
        let mut guard = shared.lock().expect("PtyBridge mutex poisoned");
        guard.scrollback.push(chunk);
    }
    let _ = tx.send(PtyOutputEvent::Data(chunk.to_vec()));
}

#[cfg(windows)]
mod platform {
    use std::collections::BTreeMap;
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::process::CommandExt;
    use std::path::Path;
    use std::process::{Command, Stdio};
    use std::ptr;
    use std::sync::{Arc, Mutex};

    use anyhow::{Result, bail};
    use tokio::sync::broadcast;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
    use windows_sys::Win32::Storage::FileSystem::{ReadFile, WriteFile};
    use windows_sys::Win32::System::Console::{
        COORD, ClosePseudoConsole, CreatePseudoConsole, HPCON, ResizePseudoConsole,
    };
    use windows_sys::Win32::System::Pipes::CreatePipe;
    use windows_sys::Win32::System::Threading::{
        CREATE_NO_WINDOW, CREATE_UNICODE_ENVIRONMENT, CreateProcessW,
        DeleteProcThreadAttributeList, EXTENDED_STARTUPINFO_PRESENT, GetExitCodeProcess, INFINITE,
        InitializeProcThreadAttributeList, LPPROC_THREAD_ATTRIBUTE_LIST,
        PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE, PROCESS_INFORMATION, STARTF_USESTDHANDLES,
        STARTUPINFOEXW, STARTUPINFOW, TerminateProcess, UpdateProcThreadAttribute,
        WaitForSingleObject,
    };

    use super::{
        PtyOutputEvent, READ_CHUNK_SIZE, SharedState, append_output_and_broadcast,
        quote_windows_cmdline, win_exec_argv,
    };

    #[derive(Default)]
    pub struct PlatformHandles {
        pub hpc: Option<isize>,
        pub in_write: Option<isize>,
        pub out_read: Option<isize>,
        pub h_process: Option<isize>,
    }

    fn build_win_env_block(env: &BTreeMap<String, String>) -> Vec<u16> {
        let mut block = String::new();
        for (k, v) in env {
            if k.contains('\0') || v.contains('\0') || k.contains('=') {
                continue;
            }
            block.push_str(k);
            block.push('=');
            block.push_str(v);
            block.push('\0');
        }
        block.push('\0');
        block.encode_utf16().collect()
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        std::ffi::OsStr::new(s)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }

    pub fn spawn_pty(
        argv: &[String],
        cwd: &Path,
        env: &BTreeMap<String, String>,
        cols: u16,
        rows: u16,
    ) -> Result<(u32, PlatformHandles)> {
        let sa = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: ptr::null_mut(),
            bInheritHandle: 0,
        };
        let mut in_read: HANDLE = ptr::null_mut();
        let mut in_write: HANDLE = ptr::null_mut();
        let mut out_read: HANDLE = ptr::null_mut();
        let mut out_write: HANDLE = ptr::null_mut();

        if unsafe { CreatePipe(&mut in_read, &mut in_write, &sa, 0) } == 0 {
            bail!(
                "CreatePipe(stdin) failed: {}",
                std::io::Error::last_os_error()
            );
        }
        if unsafe { CreatePipe(&mut out_read, &mut out_write, &sa, 0) } == 0 {
            let err = std::io::Error::last_os_error();
            unsafe {
                CloseHandle(in_read);
                CloseHandle(in_write);
            }
            bail!("CreatePipe(stdout) failed: {err}");
        }

        let mut hpc: HPCON = 0;
        let size = COORD {
            X: cols as i16,
            Y: rows as i16,
        };
        let hr = unsafe { CreatePseudoConsole(size, in_read, out_write, 0, &mut hpc) };
        unsafe {
            CloseHandle(in_read);
            CloseHandle(out_write);
        }
        if hr != 0 {
            unsafe {
                CloseHandle(in_write);
                CloseHandle(out_read);
            }
            bail!(
                "CreatePseudoConsole failed with HRESULT 0x{:08x}",
                hr as u32
            );
        }

        let mut attr_size: usize = 0;
        unsafe {
            InitializeProcThreadAttributeList(ptr::null_mut(), 1, 0, &mut attr_size);
        }
        if attr_size == 0 {
            unsafe {
                ClosePseudoConsole(hpc);
                CloseHandle(in_write);
                CloseHandle(out_read);
            }
            bail!("InitializeProcThreadAttributeList returned zero size");
        }
        let mut attr_buf = vec![0u8; attr_size];
        let attr_list = attr_buf.as_mut_ptr() as LPPROC_THREAD_ATTRIBUTE_LIST;
        if unsafe { InitializeProcThreadAttributeList(attr_list, 1, 0, &mut attr_size) } == 0 {
            let err = std::io::Error::last_os_error();
            unsafe {
                ClosePseudoConsole(hpc);
                CloseHandle(in_write);
                CloseHandle(out_read);
            }
            bail!("InitializeProcThreadAttributeList failed: {err}");
        }

        if unsafe {
            UpdateProcThreadAttribute(
                attr_list,
                0,
                PROC_THREAD_ATTRIBUTE_PSEUDOCONSOLE as usize,
                hpc as *const c_void,
                std::mem::size_of::<HPCON>(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        } == 0
        {
            let err = std::io::Error::last_os_error();
            unsafe {
                DeleteProcThreadAttributeList(attr_list);
                ClosePseudoConsole(hpc);
                CloseHandle(in_write);
                CloseHandle(out_read);
            }
            bail!("UpdateProcThreadAttribute failed: {err}");
        }

        let mut si_ex: STARTUPINFOEXW = unsafe { std::mem::zeroed() };
        si_ex.StartupInfo = STARTUPINFOW {
            cb: std::mem::size_of::<STARTUPINFOEXW>() as u32,
            dwFlags: STARTF_USESTDHANDLES,
            ..unsafe { std::mem::zeroed() }
        };
        si_ex.lpAttributeList = attr_list;

        let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
        let effective_argv = win_exec_argv(argv);
        let cmdline = quote_windows_cmdline(&effective_argv);
        let mut cmd_wide = to_wide_null(&cmdline);
        let env_wide = build_win_env_block(env);
        let cwd_str = cwd.to_string_lossy();
        let cwd_wide = to_wide_null(&cwd_str);

        let ok = unsafe {
            CreateProcessW(
                ptr::null(),
                cmd_wide.as_mut_ptr(),
                ptr::null(),
                ptr::null(),
                0,
                EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT,
                env_wide.as_ptr() as *const c_void,
                cwd_wide.as_ptr(),
                &si_ex.StartupInfo,
                &mut pi,
            )
        };
        unsafe {
            DeleteProcThreadAttributeList(attr_list);
        }
        if ok == 0 {
            let err = std::io::Error::last_os_error();
            unsafe {
                ClosePseudoConsole(hpc);
                CloseHandle(in_write);
                CloseHandle(out_read);
            }
            bail!("CreateProcessW failed: {err}");
        }

        unsafe {
            CloseHandle(pi.hThread);
        }

        let handles = PlatformHandles {
            hpc: Some(hpc as isize),
            in_write: Some(in_write as isize),
            out_read: Some(out_read as isize),
            h_process: Some(pi.hProcess as isize),
        };
        Ok((pi.dwProcessId, handles))
    }

    pub fn read_loop(shared: &Arc<Mutex<SharedState>>, tx: &broadcast::Sender<PtyOutputEvent>) {
        let out_read_raw = {
            let mut guard = shared.lock().expect("PtyBridge mutex poisoned");
            guard.platform.out_read.take()
        };
        let Some(raw) = out_read_raw else {
            return;
        };
        let handle = raw as HANDLE;
        let mut buf = vec![0u8; READ_CHUNK_SIZE];
        loop {
            let mut bytes_read: u32 = 0;
            let ok = unsafe {
                ReadFile(
                    handle,
                    buf.as_mut_ptr(),
                    READ_CHUNK_SIZE as u32,
                    &mut bytes_read,
                    ptr::null_mut(),
                )
            };
            if ok == 0 || bytes_read == 0 {
                break;
            }
            append_output_and_broadcast(shared, tx, &buf[..bytes_read as usize]);
        }
        unsafe {
            CloseHandle(handle);
        }
    }

    pub fn wait_loop(shared: &Arc<Mutex<SharedState>>, tx: &broadcast::Sender<PtyOutputEvent>) {
        let h_proc_raw = {
            let guard = shared.lock().expect("PtyBridge mutex poisoned");
            guard.platform.h_process
        };
        let Some(raw) = h_proc_raw else {
            return;
        };
        let handle = raw as HANDLE;
        unsafe {
            WaitForSingleObject(handle, INFINITE);
        }
        let mut code: u32 = 0;
        let rc = if unsafe { GetExitCodeProcess(handle, &mut code) } != 0 {
            code as i32
        } else {
            -1
        };
        {
            let mut guard = shared.lock().expect("PtyBridge mutex poisoned");
            guard.exit_code = Some(rc);
        }
        cleanup_handles_sync(shared);
        let _ = tx.send(PtyOutputEvent::Exited(rc));
    }

    pub fn write_pty(shared: &Arc<Mutex<SharedState>>, data: &[u8]) -> Result<()> {
        let handle_raw = {
            let guard = shared.lock().expect("PtyBridge mutex poisoned");
            if guard.closed {
                return Ok(());
            }
            guard.platform.in_write
        };
        let Some(raw) = handle_raw else {
            return Ok(());
        };
        let handle = raw as HANDLE;
        let mut offset = 0usize;
        while offset < data.len() {
            let mut written: u32 = 0;
            let remaining = &data[offset..];
            let chunk_len = remaining.len().min(u32::MAX as usize) as u32;
            let ok = unsafe {
                WriteFile(
                    handle,
                    remaining.as_ptr(),
                    chunk_len,
                    &mut written,
                    ptr::null_mut(),
                )
            };
            if ok == 0 {
                bail!(
                    "WriteFile to ConPTY failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            if written == 0 {
                break;
            }
            offset += written as usize;
        }
        Ok(())
    }

    pub fn resize_pty(shared: &Arc<Mutex<SharedState>>, cols: u16, rows: u16) -> Result<()> {
        let hpc_raw = {
            let guard = shared.lock().expect("PtyBridge mutex poisoned");
            if guard.closed {
                return Ok(());
            }
            guard.platform.hpc
        };
        if let Some(raw) = hpc_raw {
            let size = COORD {
                X: cols as i16,
                Y: rows as i16,
            };
            let hr = unsafe { ResizePseudoConsole(raw as HPCON, size) };
            if hr != 0 {
                bail!(
                    "ResizePseudoConsole failed with HRESULT 0x{:08x}",
                    hr as u32
                );
            }
        }
        Ok(())
    }

    pub fn send_signal_pty(_shared: &Arc<Mutex<SharedState>>, _sig_name: &str) -> Result<()> {
        Ok(())
    }

    pub fn close_pty(shared: &Arc<Mutex<SharedState>>) {
        let (pid, h_proc) = {
            let guard = shared.lock().expect("PtyBridge mutex poisoned");
            (guard.pid, guard.platform.h_process)
        };
        if let (Some(pid_val), Some(proc_raw)) = (pid, h_proc) {
            let _ = Command::new("taskkill")
                .args(["/PID", &pid_val.to_string(), "/T", "/F"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(CREATE_NO_WINDOW)
                .status();
            unsafe {
                TerminateProcess(proc_raw as HANDLE, 1);
            }
        }
        cleanup_handles_sync(shared);
    }

    pub fn cleanup_handles_sync(shared: &Arc<Mutex<SharedState>>) {
        let (hpc, in_write, h_proc) = {
            let mut guard = shared.lock().expect("PtyBridge mutex poisoned");
            if guard.closed {
                return;
            }
            guard.closed = true;
            (
                guard.platform.hpc.take(),
                guard.platform.in_write.take(),
                guard.platform.h_process.take(),
            )
        };
        if let Some(raw) = hpc {
            unsafe {
                ClosePseudoConsole(raw as HPCON);
            }
        }
        if let Some(raw) = in_write {
            unsafe {
                CloseHandle(raw as HANDLE);
            }
        }
        if let Some(raw) = h_proc {
            unsafe {
                CloseHandle(raw as HANDLE);
            }
        }
    }
}

#[cfg(unix)]
mod platform {
    use std::collections::BTreeMap;
    use std::ffi::CStr;
    use std::os::fd::RawFd;
    use std::os::unix::process::CommandExt;
    use std::path::Path;
    use std::process::{Child, Command, Stdio};
    use std::sync::{Arc, Mutex};

    use anyhow::{Context, Result, bail};
    use tokio::sync::broadcast;

    use super::{PtyOutputEvent, READ_CHUNK_SIZE, SharedState, append_output_and_broadcast};

    static PTY_OPEN_LOCK: Mutex<()> = Mutex::new(());

    #[derive(Default)]
    pub struct PlatformHandles {
        pub master_fd: Option<RawFd>,
        pub child: Option<Child>,
    }

    fn open_pty_pair(cols: u16, rows: u16) -> Result<(RawFd, RawFd)> {
        let _guard = PTY_OPEN_LOCK.lock().expect("PTY_OPEN_LOCK poisoned");
        let master = unsafe { libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY) };
        if master < 0 {
            bail!("posix_openpt failed: {}", std::io::Error::last_os_error());
        }
        if unsafe { libc::grantpt(master) } != 0 {
            let err = std::io::Error::last_os_error();
            unsafe {
                libc::close(master);
            }
            bail!("grantpt failed: {err}");
        }
        if unsafe { libc::unlockpt(master) } != 0 {
            let err = std::io::Error::last_os_error();
            unsafe {
                libc::close(master);
            }
            bail!("unlockpt failed: {err}");
        }
        let name_ptr = unsafe { libc::ptsname(master) };
        if name_ptr.is_null() {
            let err = std::io::Error::last_os_error();
            unsafe {
                libc::close(master);
            }
            bail!("ptsname failed: {err}");
        }
        let name_cstr = unsafe { CStr::from_ptr(name_ptr) };
        let slave = unsafe { libc::open(name_cstr.as_ptr(), libc::O_RDWR | libc::O_NOCTTY) };
        if slave < 0 {
            let err = std::io::Error::last_os_error();
            unsafe {
                libc::close(master);
            }
            bail!("open(ptsname) failed: {err}");
        }

        let ws = libc::winsize {
            ws_row: rows,
            ws_col: cols,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        unsafe {
            libc::ioctl(slave, libc::TIOCSWINSZ as _, &ws);
        }
        Ok((master, slave))
    }

    pub fn spawn_pty(
        argv: &[String],
        cwd: &Path,
        env: &BTreeMap<String, String>,
        cols: u16,
        rows: u16,
    ) -> Result<(u32, PlatformHandles)> {
        let (master_fd, slave_fd) = open_pty_pair(cols, rows)?;

        let mut cmd = Command::new(&argv[0]);
        if argv.len() > 1 {
            cmd.args(&argv[1..]);
        }
        cmd.current_dir(cwd);
        cmd.env_clear();
        cmd.envs(env);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::null());
        cmd.stderr(Stdio::null());

        unsafe {
            cmd.pre_exec(move || {
                if libc::setsid() < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::ioctl(slave_fd, libc::TIOCSCTTY as _, 0) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::dup2(slave_fd, 0) < 0
                    || libc::dup2(slave_fd, 1) < 0
                    || libc::dup2(slave_fd, 2) < 0
                {
                    return Err(std::io::Error::last_os_error());
                }
                if master_fd > 2 {
                    libc::close(master_fd);
                }
                if slave_fd > 2 {
                    libc::close(slave_fd);
                }
                Ok(())
            });
        }

        let child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                unsafe {
                    libc::close(master_fd);
                    libc::close(slave_fd);
                }
                return Err(err).context("spawning POSIX PTY child process");
            }
        };
        unsafe {
            libc::close(slave_fd);
        }
        let pid = child.id();
        Ok((
            pid,
            PlatformHandles {
                master_fd: Some(master_fd),
                child: Some(child),
            },
        ))
    }

    pub fn read_loop(shared: &Arc<Mutex<SharedState>>, tx: &broadcast::Sender<PtyOutputEvent>) {
        let mut buf = vec![0u8; READ_CHUNK_SIZE];
        loop {
            let fd = {
                let guard = shared.lock().expect("PtyBridge mutex poisoned");
                guard.platform.master_fd
            };
            let Some(fd) = fd else {
                break;
            };
            let n =
                unsafe { libc::read(fd, buf.as_mut_ptr().cast::<libc::c_void>(), READ_CHUNK_SIZE) };
            if n <= 0 {
                break;
            }
            append_output_and_broadcast(shared, tx, &buf[..n as usize]);
        }
    }

    pub fn wait_loop(shared: &Arc<Mutex<SharedState>>, tx: &broadcast::Sender<PtyOutputEvent>) {
        let mut child = {
            let mut guard = shared.lock().expect("PtyBridge mutex poisoned");
            guard.platform.child.take()
        };
        let Some(ref mut proc) = child else {
            return;
        };
        let rc = match proc.wait() {
            Ok(status) => status.code().unwrap_or(-1),
            Err(_) => -1,
        };
        {
            let mut guard = shared.lock().expect("PtyBridge mutex poisoned");
            guard.exit_code = Some(rc);
        }
        cleanup_handles_sync(shared);
        let _ = tx.send(PtyOutputEvent::Exited(rc));
    }

    pub fn write_pty(shared: &Arc<Mutex<SharedState>>, data: &[u8]) -> Result<()> {
        let fd = {
            let guard = shared.lock().expect("PtyBridge mutex poisoned");
            if guard.closed {
                return Ok(());
            }
            guard.platform.master_fd
        };
        let Some(fd) = fd else {
            return Ok(());
        };
        let mut offset = 0usize;
        while offset < data.len() {
            let remaining = &data[offset..];
            let n = unsafe {
                libc::write(
                    fd,
                    remaining.as_ptr().cast::<libc::c_void>(),
                    remaining.len(),
                )
            };
            if n < 0 {
                bail!(
                    "write(master_fd) failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            if n == 0 {
                break;
            }
            offset += n as usize;
        }
        Ok(())
    }

    pub fn resize_pty(shared: &Arc<Mutex<SharedState>>, cols: u16, rows: u16) -> Result<()> {
        let (fd, pid) = {
            let guard = shared.lock().expect("PtyBridge mutex poisoned");
            if guard.closed {
                return Ok(());
            }
            (guard.platform.master_fd, guard.pid)
        };
        if let Some(fd) = fd {
            let ws = libc::winsize {
                ws_row: rows,
                ws_col: cols,
                ws_xpixel: 0,
                ws_ypixel: 0,
            };
            unsafe {
                libc::ioctl(fd, libc::TIOCSWINSZ as _, &ws);
            }
            if let Some(pid_val) = pid {
                unsafe {
                    let pgid = libc::getpgid(pid_val as libc::pid_t);
                    if pgid > 0 {
                        libc::killpg(pgid, libc::SIGWINCH);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn send_signal_pty(shared: &Arc<Mutex<SharedState>>, sig_name: &str) -> Result<()> {
        let pid = {
            let guard = shared.lock().expect("PtyBridge mutex poisoned");
            if guard.closed {
                return Ok(());
            }
            guard.pid
        };
        if let Some(pid_val) = pid {
            let sig = match sig_name {
                "SIGINT" => libc::SIGINT,
                "SIGKILL" => libc::SIGKILL,
                "SIGHUP" => libc::SIGHUP,
                "SIGQUIT" => libc::SIGQUIT,
                "SIGUSR1" => libc::SIGUSR1,
                "SIGUSR2" => libc::SIGUSR2,
                "SIGCONT" => libc::SIGCONT,
                "SIGSTOP" => libc::SIGSTOP,
                _ => libc::SIGTERM,
            };
            unsafe {
                let pgid = libc::getpgid(pid_val as libc::pid_t);
                if pgid > 0 {
                    libc::killpg(pgid, sig);
                } else {
                    libc::kill(pid_val as libc::pid_t, sig);
                }
            }
        }
        Ok(())
    }

    pub fn close_pty(shared: &Arc<Mutex<SharedState>>) {
        let pid = {
            let guard = shared.lock().expect("PtyBridge mutex poisoned");
            guard.pid
        };
        if let Some(pid_val) = pid {
            let target_pid = pid_val as libc::pid_t;
            unsafe {
                let pgid = libc::getpgid(target_pid);
                if pgid > 0 {
                    libc::killpg(pgid, libc::SIGTERM);
                } else {
                    libc::kill(target_pid, libc::SIGTERM);
                }
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
            let mut exited = false;
            while std::time::Instant::now() < deadline {
                let mut status: libc::c_int = 0;
                let waited = unsafe { libc::waitpid(target_pid, &mut status, libc::WNOHANG) };
                if waited == target_pid || waited < 0 {
                    exited = true;
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            if !exited {
                unsafe {
                    let pgid = libc::getpgid(target_pid);
                    if pgid > 0 {
                        libc::killpg(pgid, libc::SIGKILL);
                    } else {
                        libc::kill(target_pid, libc::SIGKILL);
                    }
                }
            }
        }
        cleanup_handles_sync(shared);
    }

    pub fn cleanup_handles_sync(shared: &Arc<Mutex<SharedState>>) {
        let fd = {
            let mut guard = shared.lock().expect("PtyBridge mutex poisoned");
            if guard.closed {
                return;
            }
            guard.closed = true;
            guard.platform.master_fd.take()
        };
        if let Some(fd) = fd {
            unsafe {
                libc::close(fd);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn win_exec_argv_wraps_cmd_and_bat_on_windows_only() {
        let argv = vec!["C:\\tools\\codex.CMD".to_string(), "--help".to_string()];
        assert_eq!(
            win_exec_argv_for_platform(&argv, true),
            vec!["cmd.exe", "/c", "C:\\tools\\codex.CMD", "--help"]
        );
        assert_eq!(win_exec_argv_for_platform(&argv, false), argv);

        let exe_argv = vec!["claude.exe".to_string(), "--version".to_string()];
        assert_eq!(win_exec_argv_for_platform(&exe_argv, true), exe_argv);
    }

    #[test]
    fn scrollback_ring_drops_oldest_chunks_above_limit() {
        let mut ring = ScrollbackBuffer::new(10);
        ring.push(b"12345");
        ring.push(b"67890");
        assert_eq!(ring.snapshot(), b"1234567890");
        ring.push(b"ab");
        assert_eq!(ring.snapshot(), b"67890ab");
        assert_eq!(ring.len(), 7);
    }

    #[test]
    fn windows_cmdline_quoting_matches_python_list2cmdline() {
        let argv = vec![
            "python.exe".to_string(),
            "-c".to_string(),
            "print(\"hello world\")".to_string(),
            "".to_string(),
        ];
        assert_eq!(
            quote_windows_cmdline(&argv),
            "python.exe -c \"print(\\\"hello world\\\")\" \"\""
        );
    }
}

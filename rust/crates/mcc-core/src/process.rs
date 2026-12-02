use std::collections::{HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

/// Console scripts in `pyproject.toml` that map to `cli.entrypoints:serve`.
pub const SERVER_ENTRYPOINT_NAMES: &[&str] = &[
    "mcc-server",
    "my-claude-code",
    "fcc-server",
    "free-claude-code",
];

/// Executable basenames that belong to MCC whatever they are doing.
pub const MCC_COMMAND_PREFIXES: &[&str] = &["mcc-", "fcc-", "my-claude-code", "free-claude-code"];

/// Python module prefixes that identify an MCC process via `-m`.
pub const MCC_MODULE_PREFIXES: &[&str] = &["my_claude_code", "free_claude_code"];

/// Substrings that identify MCC anywhere in a command line (port-takeover rule).
pub const MCC_COMMAND_SUBSTRINGS: &[&str] = &[
    "mcc-server",
    "mcc_server",
    "mcc-desktop",
    "my_claude_code",
    "my-claude-code",
    "free_claude_code",
    "fcc-server",
];

/// Executable stems that identify MCC unconditionally (port-takeover rule).
pub const MCC_IMAGE_NAMES: &[&str] = &[
    "mcc-server",
    "mcc-desktop",
    "my-claude-code",
    "fcc-server",
    "fcc-desktop",
];

/// Default bulk scan timeout in seconds.
pub const SCAN_TIMEOUT_SECONDS: f64 = 20.0;

/// Default seconds between polite stop and forced stop.
pub const TERMINATE_GRACE_SECONDS: f64 = 3.0;

/// Read-only OS facts for a single running process.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcessFacts {
    pub pid: u32,
    pub parent_pid: Option<u32>,
    pub image: Option<String>,
    pub executable: Option<String>,
    pub command: Option<String>,
    pub started_at: Option<f64>,
    pub command_tokens: Option<Vec<String>>,
}

/// One MCC server launch: root command and MCC descendants in discovery order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcessChain {
    pub root: ProcessFacts,
    pub members: Vec<ProcessFacts>,
}

/// Best-effort process identity for port takeover.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessIdentity {
    pub pid: u32,
    pub image: Option<String>,
    pub command: Option<String>,
    pub is_mcc: bool,
}

impl ProcessFacts {
    /// Command line tokens after the executable/interpreter token.
    pub fn argument_tokens(&self) -> Vec<String> {
        if let Some(tokens) = &self.command_tokens {
            return tokens.iter().skip(1).cloned().collect();
        }
        let command = self.command.as_deref().unwrap_or("");
        if command.trim().is_empty() {
            return Vec::new();
        }
        let tokens = split_command_posix_false(command);
        tokens
            .into_iter()
            .skip(1)
            .map(|token| token.trim_matches('"').to_string())
            .collect()
    }

    /// Whether this process is structurally an MCC server (never a launcher).
    pub fn is_mcc_server(&self) -> bool {
        if basename_is_server(self.executable.as_deref()) {
            return true;
        }
        if basename_is_server(self.image.as_deref()) {
            return true;
        }
        let tokens = self.argument_tokens();
        for (index, token) in tokens.iter().enumerate() {
            if basename_is_server(Some(token.as_str())) {
                return true;
            }
            if token == "-m"
                && let Some(module) = tokens.get(index + 1)
                && MCC_MODULE_PREFIXES
                    .iter()
                    .any(|prefix| module.starts_with(prefix))
            {
                return true;
            }
        }
        false
    }

    /// Whether this process belongs to MCC at all (including launchers).
    pub fn is_mcc(&self) -> bool {
        if self.is_mcc_server() {
            return true;
        }
        for candidate in [self.executable.as_deref(), self.image.as_deref()] {
            let s = stem(candidate);
            if !s.is_empty()
                && MCC_COMMAND_PREFIXES
                    .iter()
                    .any(|prefix| s.starts_with(prefix))
            {
                return true;
            }
        }
        for token in self.argument_tokens() {
            let s = stem(Some(token.as_str()));
            if !s.is_empty()
                && MCC_COMMAND_PREFIXES
                    .iter()
                    .any(|prefix| s.starts_with(prefix))
            {
                return true;
            }
            if MCC_MODULE_PREFIXES
                .iter()
                .any(|prefix| token.starts_with(prefix))
            {
                return true;
            }
        }
        false
    }
}

impl ProcessIdentity {
    /// Computes `is_mcc` using the port-takeover rule.
    pub fn from_parts(pid: u32, image: Option<String>, command: Option<String>) -> Self {
        let is_mcc = is_mcc_identity(image.as_deref(), command.as_deref());
        Self {
            pid,
            image,
            command,
            is_mcc,
        }
    }
}

/// Port-takeover broad identity rule matching `ProcessIdentity.is_mcc`.
pub fn is_mcc_identity(image: Option<&str>, command: Option<&str>) -> bool {
    let image_stem = stem(image);
    if MCC_IMAGE_NAMES
        .iter()
        .any(|prefix| image_stem.starts_with(prefix))
    {
        return true;
    }
    let command_lower = command.unwrap_or("").to_ascii_lowercase();
    MCC_COMMAND_SUBSTRINGS
        .iter()
        .any(|needle| command_lower.contains(needle))
}

/// Lowercased basename without its final extension, choosing Windows vs POSIX
/// path rules from the string itself (matching Python `core.mcc_processes._stem`).
pub fn stem(path: Option<&str>) -> String {
    let Some(raw) = path else {
        return String::new();
    };
    let text = raw.trim().trim_matches('"');
    if text.is_empty() {
        return String::new();
    }
    let looks_like_windows = text.contains('\\') || text.chars().nth(1) == Some(':');
    let filename = if looks_like_windows {
        windows_basename(text)
    } else {
        posix_basename(text)
    };
    pure_path_stem(filename).to_lowercase()
}

fn posix_basename(text: &str) -> &str {
    let trimmed = text.trim_end_matches('/');
    if trimmed.is_empty() {
        return "";
    }
    match trimmed.rsplit_once('/') {
        Some((_, tail)) => tail,
        None => trimmed,
    }
}

fn windows_basename(text: &str) -> &str {
    // Strip drive letter prefix like `C:` if present.
    let without_drive = if text.chars().nth(1) == Some(':')
        && text
            .chars()
            .next()
            .is_some_and(|ch| ch.is_ascii_alphabetic())
    {
        &text[2..]
    } else {
        text
    };
    let trimmed = without_drive.trim_end_matches(['\\', '/']);
    if trimmed.is_empty() {
        return "";
    }
    // Handle UNC `\\server\share` (no file component beyond share in PureWindowsPath if only 2 parts).
    if text.starts_with("\\\\") || text.starts_with("//") {
        let parts: Vec<&str> = trimmed
            .trim_start_matches(['\\', '/'])
            .split(['\\', '/'])
            .filter(|part| !part.is_empty())
            .collect();
        if parts.len() <= 2 {
            return "";
        }
    }
    match trimmed.rsplit_once(['\\', '/']) {
        Some((_, tail)) => tail,
        None => trimmed,
    }
}

fn pure_path_stem(name: &str) -> &str {
    if name.is_empty() || name == "." {
        return "";
    }
    if name == ".." {
        return "..";
    }
    match name.rsplit_once('.') {
        Some((prefix, _suffix)) if !prefix.is_empty() => prefix,
        _ => name,
    }
}

/// Whether `path`'s stem is one of `SERVER_ENTRYPOINT_NAMES`.
pub fn basename_is_server(path: Option<&str>) -> bool {
    let s = stem(path);
    SERVER_ENTRYPOINT_NAMES.iter().any(|name| *name == s)
}

/// Splits a command string identically to Python's `shlex.split(cmd, posix=False)`
/// with fallback to `cmd.split()` on unbalanced quotes.
pub fn split_command_posix_false(command: &str) -> Vec<String> {
    match try_shlex_posix_false(command) {
        Some(tokens) => tokens,
        None => command.split_whitespace().map(str::to_string).collect(),
    }
}

fn try_shlex_posix_false(command: &str) -> Option<Vec<String>> {
    let mut tokens: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut in_quote: Option<char> = None;
    let mut has_token = false;

    for ch in command.chars() {
        match in_quote {
            Some(q) => {
                current.push(ch);
                if ch == q {
                    in_quote = None;
                }
            }
            None => {
                if ch.is_whitespace() {
                    if has_token {
                        tokens.push(std::mem::take(&mut current));
                        has_token = false;
                    }
                } else if ch == '\'' || ch == '"' {
                    current.push(ch);
                    in_quote = Some(ch);
                    has_token = true;
                } else {
                    current.push(ch);
                    has_token = true;
                }
            }
        }
    }

    if in_quote.is_some() {
        return None;
    }
    if has_token {
        tokens.push(current);
    }
    Some(tokens)
}

/// Groups MCC server processes into one chain per launch, preserving discovery order.
pub fn mcc_server_chains(facts: &[ProcessFacts]) -> Vec<ProcessChain> {
    let mut by_pid: HashMap<u32, usize> = HashMap::with_capacity(facts.len());
    let mut servers: HashSet<u32> = HashSet::new();
    let mut children: HashMap<u32, Vec<usize>> = HashMap::new();

    for (idx, item) in facts.iter().enumerate() {
        by_pid.insert(item.pid, idx);
        if item.is_mcc_server() {
            servers.insert(item.pid);
        }
        if let Some(parent_pid) = item.parent_pid {
            children.entry(parent_pid).or_default().push(idx);
        }
    }

    let is_rooted_here = |item: &ProcessFacts| -> bool {
        let Some(parent_pid) = item.parent_pid else {
            return true;
        };
        if parent_pid == item.pid {
            return true;
        }
        if !by_pid.contains_key(&parent_pid) {
            return true;
        }
        !servers.contains(&parent_pid)
    };

    let mut chains = Vec::new();
    for item in facts {
        if !servers.contains(&item.pid) || !is_rooted_here(item) {
            continue;
        }
        let mut members = vec![item.clone()];
        let mut queue: VecDeque<usize> = children
            .get(&item.pid)
            .map(|list| list.iter().copied().collect())
            .unwrap_or_default();
        let mut seen = HashSet::new();
        seen.insert(item.pid);

        while let Some(child_idx) = queue.pop_front() {
            let child = &facts[child_idx];
            if !seen.insert(child.pid) {
                continue;
            }
            if !child.is_mcc() {
                continue;
            }
            members.push(child.clone());
            if let Some(grand_children) = children.get(&child.pid) {
                for &gc in grand_children {
                    queue.push_back(gc);
                }
            }
        }
        chains.push(ProcessChain {
            root: item.clone(),
            members,
        });
    }
    chains
}

/// Scans all visible processes on the current OS without spawning WMI/PowerShell/tasklist.
pub fn scan_processes() -> Vec<ProcessFacts> {
    #[cfg(windows)]
    {
        win32::scan_processes()
    }
    #[cfg(target_os = "linux")]
    {
        linux::scan_processes()
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        posix_fallback::scan_processes()
    }
}

/// Returns whether `pid` currently exists. Conservatively returns `true` on EPERM/ACCESS_DENIED.
pub fn process_is_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(windows)]
    {
        win32::process_is_alive(pid)
    }
    #[cfg(unix)]
    {
        unix_common::process_is_alive(pid)
    }
}

/// Stops exactly `pid` (never touching self PID): polite terminate -> wait grace -> force.
pub fn stop_process(pid: u32, grace_seconds: f64) -> bool {
    if pid == 0 || pid == std::process::id() {
        return false;
    }
    #[cfg(windows)]
    {
        win32::stop_process(pid, grace_seconds)
    }
    #[cfg(unix)]
    {
        unix_common::stop_process(pid, grace_seconds)
    }
}

/// Best-effort identity (image + command) for a single `pid` without spawning subprocesses.
pub fn identify_process(pid: u32) -> ProcessIdentity {
    #[cfg(windows)]
    {
        win32::identify_process(pid)
    }
    #[cfg(target_os = "linux")]
    {
        linux::identify_process(pid)
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        posix_fallback::identify_process(pid)
    }
}

/// Best-effort `(image, command)` lookup for a PID (used by Win32 port diagnostics).
#[cfg(windows)]
pub(crate) fn process_name_and_command(pid: u32) -> (Option<String>, Option<String>) {
    let identity = identify_process(pid);
    (identity.image, identity.command)
}

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::time::{Duration, Instant};

    use super::{ProcessFacts, ProcessIdentity};

    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const PROCESS_VM_READ: u32 = 0x0010;
    const PROCESS_TERMINATE: u32 = 0x0001;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const STILL_ACTIVE: u32 = 259;
    const WAIT_OBJECT_0: u32 = 0;
    const WAIT_TIMEOUT: u32 = 258;
    const ERROR_ACCESS_DENIED: u32 = 5;
    const ERROR_INVALID_PARAMETER: u32 = 87;
    const PROCESS_BASIC_INFORMATION_CLASS: u32 = 0;
    const PROCESS_WOW64_INFORMATION_CLASS: u32 = 26;
    const WINDOWS_TO_UNIX_EPOCH_TICKS: u64 = 116_444_736_000_000_000;

    #[repr(C)]
    struct ProcessEntry32W {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; 260],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FileTime {
        dw_low_date_time: u32,
        dw_high_date_time: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ProcessBasicInformation {
        exit_status: isize,
        peb_base_address: usize,
        affinity_mask: usize,
        base_priority: isize,
        unique_process_id: usize,
        inherited_from_unique_process_id: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct UnicodeString64 {
        length: u16,
        maximum_length: u16,
        _pad: u32,
        buffer: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct UnicodeString32 {
        length: u16,
        maximum_length: u16,
        buffer: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> *mut c_void;
        fn Process32FirstW(h_snapshot: *mut c_void, lppe: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(h_snapshot: *mut c_void, lppe: *mut ProcessEntry32W) -> i32;
        fn OpenProcess(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_process_id: u32,
        ) -> *mut c_void;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn QueryFullProcessImageNameW(
            h_process: *mut c_void,
            dw_flags: u32,
            lp_exe_name: *mut u16,
            lpdw_size: *mut u32,
        ) -> i32;
        fn GetProcessTimes(
            h_process: *mut c_void,
            lp_creation_time: *mut FileTime,
            lp_exit_time: *mut FileTime,
            lp_kernel_time: *mut FileTime,
            lp_user_time: *mut FileTime,
        ) -> i32;
        fn ReadProcessMemory(
            h_process: *mut c_void,
            lp_base_address: *const c_void,
            lp_buffer: *mut c_void,
            n_size: usize,
            lp_number_of_bytes_read: *mut usize,
        ) -> i32;
        fn GetExitCodeProcess(h_process: *mut c_void, lp_exit_code: *mut u32) -> i32;
        fn WaitForSingleObject(h_handle: *mut c_void, dw_milliseconds: u32) -> u32;
        fn TerminateProcess(h_process: *mut c_void, u_exit_code: u32) -> i32;
        fn GetLastError() -> u32;
    }

    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtQueryInformationProcess(
            process_handle: *mut c_void,
            process_information_class: u32,
            process_information: *mut c_void,
            process_information_length: u32,
            return_length: *mut u32,
        ) -> i32;
    }

    struct OwnedHandle(*mut c_void);

    impl OwnedHandle {
        fn new(raw: *mut c_void) -> Option<Self> {
            let invalid = (-1isize) as *mut c_void;
            if raw.is_null() || raw == invalid {
                None
            } else {
                Some(Self(raw))
            }
        }
    }

    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            unsafe {
                CloseHandle(self.0);
            }
        }
    }

    fn utf16_z_to_string(buf: &[u16]) -> Option<String> {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        if len == 0 {
            return None;
        }
        let s = String::from_utf16_lossy(&buf[..len]);
        let trimmed = s.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }

    fn query_executable(handle: *mut c_void) -> Option<String> {
        let mut buf = vec![0u16; 1024];
        let mut size = buf.len() as u32;
        let ok = unsafe { QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut size) };
        if ok == 0 || size == 0 {
            return None;
        }
        let s = String::from_utf16_lossy(&buf[..size as usize]);
        let trimmed = s.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }

    fn query_started_at(handle: *mut c_void) -> Option<f64> {
        let mut creation = FileTime::default();
        let mut exit = FileTime::default();
        let mut kernel = FileTime::default();
        let mut user = FileTime::default();
        let ok =
            unsafe { GetProcessTimes(handle, &mut creation, &mut exit, &mut kernel, &mut user) };
        if ok == 0 {
            return None;
        }
        let ticks =
            ((creation.dw_high_date_time as u64) << 32) | (creation.dw_low_date_time as u64);
        if ticks < WINDOWS_TO_UNIX_EPOCH_TICKS {
            return None;
        }
        Some(((ticks - WINDOWS_TO_UNIX_EPOCH_TICKS) as f64) / 10_000_000.0)
    }

    unsafe fn read_remote<T: Copy>(handle: *mut c_void, address: usize) -> Option<T> {
        if address == 0 {
            return None;
        }
        let mut value: T = unsafe { zeroed() };
        let mut read = 0usize;
        let ok = unsafe {
            ReadProcessMemory(
                handle,
                address as *const c_void,
                (&mut value as *mut T).cast::<c_void>(),
                size_of::<T>(),
                &mut read,
            )
        };
        if ok == 0 || read != size_of::<T>() {
            return None;
        }
        Some(value)
    }

    fn read_remote_utf16(handle: *mut c_void, buffer_addr: usize, byte_len: u16) -> Option<String> {
        if buffer_addr == 0 || byte_len == 0 || byte_len % 2 != 0 {
            return None;
        }
        let char_count = (byte_len as usize) / 2;
        let mut buf = vec![0u16; char_count];
        let mut read = 0usize;
        let ok = unsafe {
            ReadProcessMemory(
                handle,
                buffer_addr as *const c_void,
                buf.as_mut_ptr().cast::<c_void>(),
                byte_len as usize,
                &mut read,
            )
        };
        if ok == 0 || read < 2 {
            return None;
        }
        let actual_chars = read / 2;
        let raw = String::from_utf16_lossy(&buf[..actual_chars]);
        let sanitized = raw.replace(['\r', '\n', '\t'], " ");
        let trimmed = sanitized.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }

    fn query_command_line(handle: *mut c_void) -> Option<String> {
        // Check WOW64 first so 32-bit processes on 64-bit Windows read PEB32 cleanly.
        let mut wow64_peb: usize = 0;
        let mut ret_len: u32 = 0;
        let wow_status = unsafe {
            NtQueryInformationProcess(
                handle,
                PROCESS_WOW64_INFORMATION_CLASS,
                (&mut wow64_peb as *mut usize).cast::<c_void>(),
                size_of::<usize>() as u32,
                &mut ret_len,
            )
        };
        if wow_status >= 0 && wow64_peb != 0 {
            let params_addr: u32 = unsafe { read_remote(handle, wow64_peb + 0x10)? };
            if params_addr == 0 {
                return None;
            }
            let cmd_str: UnicodeString32 =
                unsafe { read_remote(handle, (params_addr as usize) + 0x40)? };
            return read_remote_utf16(handle, cmd_str.buffer as usize, cmd_str.length);
        }

        let mut pbi = ProcessBasicInformation::default();
        let status = unsafe {
            NtQueryInformationProcess(
                handle,
                PROCESS_BASIC_INFORMATION_CLASS,
                (&mut pbi as *mut ProcessBasicInformation).cast::<c_void>(),
                size_of::<ProcessBasicInformation>() as u32,
                &mut ret_len,
            )
        };
        if status < 0 || pbi.peb_base_address == 0 {
            return None;
        }
        let params_addr: usize = unsafe { read_remote(handle, pbi.peb_base_address + 0x20)? };
        if params_addr == 0 {
            return None;
        }
        let cmd_str: UnicodeString64 = unsafe { read_remote(handle, params_addr + 0x70)? };
        read_remote_utf16(handle, cmd_str.buffer as usize, cmd_str.length)
    }

    fn open_for_inspection(pid: u32) -> (Option<OwnedHandle>, bool) {
        let full = OwnedHandle::new(unsafe {
            OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, 0, pid)
        });
        if full.is_some() {
            return (full, true);
        }
        let limited =
            OwnedHandle::new(unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) });
        (limited, false)
    }

    pub fn scan_processes() -> Vec<ProcessFacts> {
        let Some(snapshot) =
            OwnedHandle::new(unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) })
        else {
            return Vec::new();
        };

        let mut entry: ProcessEntry32W = unsafe { zeroed() };
        entry.dw_size = size_of::<ProcessEntry32W>() as u32;

        if unsafe { Process32FirstW(snapshot.0, &mut entry) } == 0 {
            return Vec::new();
        }

        let mut result = Vec::new();
        loop {
            let pid = entry.th32_process_id;
            let image = utf16_z_to_string(&entry.sz_exe_file);
            let parent_pid = Some(entry.th32_parent_process_id);

            let (executable, started_at, command) = if pid == 0 {
                (None, None, None)
            } else {
                let (handle_opt, can_read_vm) = open_for_inspection(pid);
                if let Some(handle) = handle_opt {
                    let exe = query_executable(handle.0);
                    let started = query_started_at(handle.0);
                    let cmd = if can_read_vm {
                        query_command_line(handle.0)
                    } else {
                        None
                    };
                    (exe, started, cmd)
                } else {
                    (None, None, None)
                }
            };

            result.push(ProcessFacts {
                pid,
                parent_pid,
                image,
                executable,
                command,
                started_at,
                command_tokens: None,
            });

            entry = unsafe { zeroed() };
            entry.dw_size = size_of::<ProcessEntry32W>() as u32;
            if unsafe { Process32NextW(snapshot.0, &mut entry) } == 0 {
                break;
            }
        }
        result
    }

    pub fn process_is_alive(pid: u32) -> bool {
        let handle = OwnedHandle::new(unsafe {
            OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, 0, pid)
        })
        .or_else(|| {
            OwnedHandle::new(unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) })
        });
        let Some(handle) = handle else {
            let err = unsafe { GetLastError() };
            if err == ERROR_ACCESS_DENIED {
                return true;
            }
            if err == ERROR_INVALID_PARAMETER {
                return false;
            }
            return true;
        };

        let wait = unsafe { WaitForSingleObject(handle.0, 0) };
        if wait == WAIT_OBJECT_0 {
            return false;
        }
        if wait == WAIT_TIMEOUT {
            return true;
        }

        let mut exit_code: u32 = 0;
        if unsafe { GetExitCodeProcess(handle.0, &mut exit_code) } == 0 {
            return true;
        }
        exit_code == STILL_ACTIVE
    }

    pub fn stop_process(pid: u32, grace_seconds: f64) -> bool {
        let Some(handle) = OwnedHandle::new(unsafe {
            OpenProcess(
                PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE,
                0,
                pid,
            )
        }) else {
            let err = unsafe { GetLastError() };
            if err == ERROR_INVALID_PARAMETER {
                return true;
            }
            return !process_is_alive(pid);
        };

        // Windows has no portable out-of-console SIGTERM equivalent; terminate via
        // Win32 TerminateProcess (same underlying Win32 primitive as Python os.kill).
        let _ = unsafe { TerminateProcess(handle.0, 1) };
        let wait_ms = if grace_seconds > 0.0 {
            (grace_seconds * 1000.0).min(u32::MAX as f64) as u32
        } else {
            0
        };
        let deadline = Instant::now() + Duration::from_millis(u64::from(wait_ms));
        while Instant::now() < deadline {
            if unsafe { WaitForSingleObject(handle.0, 200) } == WAIT_OBJECT_0 {
                return true;
            }
        }
        if !process_is_alive(pid) {
            return true;
        }
        let _ = unsafe { TerminateProcess(handle.0, 1) };
        let _ = unsafe { WaitForSingleObject(handle.0, 1000) };
        if !process_is_alive(pid) {
            return true;
        }
        // Fallback matching core/mcc_processes.py (`taskkill /PID ... /T /F`)
        {
            use std::os::windows::process::CommandExt as _;
            let _ = std::process::Command::new("taskkill")
                .args(["/PID", &pid.to_string(), "/T", "/F"])
                .creation_flags(0x0800_0000)
                .output();
        }
        !process_is_alive(pid)
    }

    pub fn identify_process(pid: u32) -> ProcessIdentity {
        if pid == 0 {
            return ProcessIdentity::from_parts(pid, None, None);
        }
        let (handle_opt, can_read_vm) = open_for_inspection(pid);
        let Some(handle) = handle_opt else {
            return ProcessIdentity::from_parts(pid, None, None);
        };
        let exe = query_executable(handle.0);
        let image = exe.as_deref().and_then(|path| {
            path.rsplit(['\\', '/'])
                .next()
                .filter(|name| !name.is_empty())
                .map(str::to_string)
        });
        let command = if can_read_vm {
            query_command_line(handle.0)
        } else {
            None
        };
        ProcessIdentity::from_parts(pid, image, command)
    }
}

#[cfg(any(target_os = "linux", test))]
fn linux_proc_stat_is_dead_state(stat_text: &str) -> bool {
    let Some((_, tail)) = stat_text.rsplit_once(')') else {
        return false;
    };
    matches!(
        tail.split_whitespace().next(),
        Some("Z") | Some("X") | Some("x")
    )
}

#[cfg(unix)]
mod unix_common {
    use std::thread;
    use std::time::{Duration, Instant};

    pub fn process_is_alive(pid: u32) -> bool {
        let Ok(raw_pid) = libc::pid_t::try_from(pid) else {
            return false;
        };
        let rc = unsafe { libc::kill(raw_pid, 0) };
        if rc == 0 {
            #[cfg(target_os = "linux")]
            if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) {
                if super::linux_proc_stat_is_dead_state(&stat) {
                    return false;
                }
            }
            return true;
        }
        let err = std::io::Error::last_os_error().raw_os_error();
        err != Some(libc::ESRCH)
    }

    pub fn stop_process(pid: u32, grace_seconds: f64) -> bool {
        let Ok(raw_pid) = libc::pid_t::try_from(pid) else {
            return false;
        };
        unsafe {
            libc::kill(raw_pid, libc::SIGTERM);
        }
        let grace = Duration::from_secs_f64(grace_seconds.max(0.0));
        let deadline = Instant::now() + grace;
        while Instant::now() < deadline {
            if !process_is_alive(pid) {
                return true;
            }
            thread::sleep(Duration::from_millis(200));
        }
        let rc = unsafe { libc::kill(raw_pid, libc::SIGKILL) };
        if rc != 0 {
            let err = std::io::Error::last_os_error().raw_os_error();
            if err != Some(libc::ESRCH) {
                return false;
            }
        }
        !process_is_alive(pid)
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use std::fs;
    use std::path::Path;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::{ProcessFacts, ProcessIdentity};

    fn shlex_join_posix(tokens: &[String]) -> String {
        tokens
            .iter()
            .map(|token| quote_posix_token(token))
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn quote_posix_token(token: &str) -> String {
        if token.is_empty() {
            return "''".to_string();
        }
        if token.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'_' | b'-' | b'.' | b'/' | b':' | b'@' | b'+' | b'=' | b','
                )
        }) {
            return token.to_string();
        }
        let escaped = token.replace('\'', "'\"'\"'");
        format!("'{escaped}'")
    }

    fn read_uptime_and_clk_tck() -> Option<(f64, f64)> {
        let clk_tck = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
        if clk_tck <= 0 {
            return None;
        }
        let uptime_text = fs::read_to_string("/proc/uptime").ok()?;
        let uptime: f64 = uptime_text.split_whitespace().next()?.parse().ok()?;
        Some((uptime, clk_tck as f64))
    }

    fn read_proc_entry(entry: &Path, pid: u32, clock_info: Option<(f64, f64)>) -> ProcessFacts {
        let mut command = None;
        let mut command_tokens = None;
        if let Ok(raw) = fs::read(entry.join("cmdline"))
            && !raw.is_empty()
        {
            let tokens: Vec<String> = raw
                .split(|&b| b == 0)
                .filter(|part| !part.is_empty())
                .map(|part| String::from_utf8_lossy(part).into_owned())
                .collect();
            if !tokens.is_empty() {
                command = Some(shlex_join_posix(&tokens));
            } else {
                command = Some(String::new());
            }
            command_tokens = Some(tokens);
        }

        let image = fs::read_to_string(entry.join("comm"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let executable = fs::read_link(entry.join("exe"))
            .ok()
            .map(|p| p.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty());

        let mut parent_pid = None;
        let mut started_at = None;
        if let Ok(stat_text) = fs::read_to_string(entry.join("stat"))
            && let Some(rparen) = stat_text.rfind(')')
        {
            let tail: Vec<&str> = stat_text[rparen + 1..].split_whitespace().collect();
            if let Some(ppid_str) = tail.get(1)
                && let Ok(ppid) = ppid_str.parse::<u32>()
            {
                parent_pid = Some(ppid);
            }
            if let Some(start_ticks_str) = tail.get(19)
                && let Ok(start_ticks) = start_ticks_str.parse::<f64>()
                && let Some((uptime, clk_tck)) = clock_info
                && let Ok(now) = SystemTime::now().duration_since(UNIX_EPOCH)
            {
                started_at = Some(now.as_secs_f64() - uptime + (start_ticks / clk_tck));
            }
        }

        ProcessFacts {
            pid,
            parent_pid,
            image,
            executable,
            command,
            started_at,
            command_tokens,
        }
    }

    pub fn scan_processes() -> Vec<ProcessFacts> {
        let Ok(entries) = fs::read_dir("/proc") else {
            return Vec::new();
        };
        let clock_info = read_uptime_and_clk_tck();
        let mut facts = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            let Ok(pid) = name_str.parse::<u32>() else {
                continue;
            };
            facts.push(read_proc_entry(&entry.path(), pid, clock_info));
        }
        facts
    }

    pub fn identify_process(pid: u32) -> ProcessIdentity {
        let proc_dir = Path::new("/proc").join(pid.to_string());
        let command = fs::read(proc_dir.join("cmdline"))
            .ok()
            .filter(|raw| !raw.is_empty())
            .map(|raw| {
                let replaced: Vec<u8> = raw
                    .into_iter()
                    .map(|b| if b == 0 { b' ' } else { b })
                    .collect();
                String::from_utf8_lossy(&replaced).trim().to_string()
            });
        let image = fs::read_to_string(proc_dir.join("comm"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        ProcessIdentity::from_parts(pid, image, command)
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
mod posix_fallback {
    use std::process::Command;

    use super::{ProcessFacts, ProcessIdentity};

    pub fn scan_processes() -> Vec<ProcessFacts> {
        let Ok(out) = Command::new("ps")
            .args(["-axo", "pid=,ppid=,comm=,args="])
            .output()
        else {
            return Vec::new();
        };
        if !out.status.success() {
            return Vec::new();
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let mut facts = Vec::new();
        for line in text.lines() {
            let mut parts = line.split_whitespace();
            let Some(pid) = parts.next().and_then(|s| s.parse::<u32>().ok()) else {
                continue;
            };
            let parent_pid = parts.next().and_then(|s| s.parse::<u32>().ok());
            let image = parts.next().map(str::to_string);
            let rest: Vec<&str> = parts.collect();
            let command = if rest.is_empty() {
                None
            } else {
                Some(rest.join(" "))
            };
            facts.push(ProcessFacts {
                pid,
                parent_pid,
                image,
                executable: None,
                command,
                started_at: None,
                command_tokens: None,
            });
        }
        facts
    }

    pub fn identify_process(pid: u32) -> ProcessIdentity {
        let image = Command::new("ps")
            .args(["-p", &pid.to_string(), "-o", "comm="])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty());
        let command = Command::new("ps")
            .args(["-p", &pid.to_string(), "-o", "args="])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty());
        ProcessIdentity::from_parts(pid, image, command)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOOL_PYTHON: &str =
        r"C:\Users\x\AppData\Roaming\uv\tools\my-claude-code\Scripts\python.exe";
    const MANAGED_PYTHON: &str =
        r"C:\Users\x\AppData\Roaming\uv\python\cpython-3.14.0-windows-x86_64-none\python.exe";

    fn fact(
        pid: u32,
        parent_pid: Option<u32>,
        image: Option<&str>,
        executable: Option<&str>,
        command: Option<&str>,
    ) -> ProcessFacts {
        ProcessFacts {
            pid,
            parent_pid,
            image: image.map(str::to_string),
            executable: executable.map(str::to_string),
            command: command.map(str::to_string),
            started_at: Some(1000.0),
            command_tokens: None,
        }
    }

    #[test]
    fn stem_matches_python_pure_path_flavour_rules() {
        assert_eq!(
            stem(Some(r"C:\Users\x\.local\bin\mcc-server.exe")),
            "mcc-server"
        );
        assert_eq!(stem(Some(TOOL_PYTHON)), "python");
        assert_eq!(stem(Some(r"C:\Users\x\.local\")), ".local");
        assert_eq!(stem(Some(r"C:\")), "");
        assert_eq!(stem(Some("C:foo.exe")), "foo");
        assert_eq!(stem(Some(".hidden")), ".hidden");
        assert_eq!(stem(Some(".a.b")), ".a");
        assert_eq!(stem(Some("foo.")), "foo");
        assert_eq!(stem(Some("..")), "..");
        assert_eq!(stem(Some(".")), "");
        assert_eq!(stem(Some("/home/x/.local/bin/mcc-server")), "mcc-server");
        assert_eq!(stem(None), "");
    }

    #[test]
    fn split_command_matches_python_shlex_posix_false() {
        let cmd = format!(r#""{TOOL_PYTHON}" "C:\Users\x\.local\bin\mcc-server.exe" --port 8083"#);
        let facts = fact(1, None, Some("python.exe"), Some(TOOL_PYTHON), Some(&cmd));
        assert_eq!(
            facts.argument_tokens(),
            vec![r"C:\Users\x\.local\bin\mcc-server.exe", "--port", "8083"]
        );

        let broken = fact(2, None, Some("python.exe"), None, Some(r#""C:\broken"#));
        assert!(broken.argument_tokens().is_empty());
        assert!(!broken.is_mcc_server());

        let fallback = fact(
            3,
            None,
            Some("python.exe"),
            None,
            Some(r#"python.exe "C:\broken mcc-server.exe"#),
        );
        assert_eq!(
            fallback.argument_tokens(),
            vec![r"C:\broken", "mcc-server.exe"]
        );
    }

    #[test]
    fn server_vs_launcher_classification_parity() {
        let server_cmd = format!(r#""{TOOL_PYTHON}" "C:\Users\x\.local\bin\mcc-server.exe""#);
        let launcher_cmd =
            format!(r#""{TOOL_PYTHON}" "C:\Users\x\.local\bin\mcc-claude.exe" --resume"#);

        let srv = fact(
            10,
            Some(1),
            Some("python.exe"),
            Some(TOOL_PYTHON),
            Some(&server_cmd),
        );
        assert!(srv.is_mcc_server());
        assert!(srv.is_mcc());

        let launcher = fact(
            11,
            Some(1),
            Some("python.exe"),
            Some(MANAGED_PYTHON),
            Some(&launcher_cmd),
        );
        assert!(!launcher.is_mcc_server());
        assert!(launcher.is_mcc());

        let stranger = fact(
            12,
            Some(1),
            Some("python.exe"),
            Some(r"C:\Python\python.exe"),
            Some("python -m http.server 8082"),
        );
        assert!(!stranger.is_mcc_server());
        assert!(!stranger.is_mcc());

        let unreadable = fact(13, Some(1), None, None, None);
        assert!(!unreadable.is_mcc_server());
        assert!(!unreadable.is_mcc());
    }

    #[test]
    fn chains_exclude_conhost_and_side_launchers() {
        let cmd = format!(r#""{TOOL_PYTHON}" "C:\Users\x\.local\bin\mcc-server.exe""#);
        let processes = vec![
            fact(
                6764,
                Some(47740),
                Some("mcc-server.exe"),
                Some(r"C:\Users\x\.local\bin\mcc-server.exe"),
                Some(r#""mcc-server""#),
            ),
            fact(
                36856,
                Some(6764),
                Some("python.exe"),
                Some(TOOL_PYTHON),
                Some(&cmd),
            ),
            fact(
                63484,
                Some(36856),
                Some("python.exe"),
                Some(MANAGED_PYTHON),
                Some(&cmd),
            ),
            fact(
                43064,
                Some(6764),
                Some("conhost.exe"),
                Some(r"C:\Windows\system32\conhost.exe"),
                Some(r"\??\C:\Windows\system32\conhost.exe 0x4"),
            ),
            fact(
                59780,
                Some(47740),
                Some("mcc-claude.exe"),
                Some(r"C:\Users\x\.local\bin\mcc-claude.exe"),
                Some(r#""mcc-claude""#),
            ),
        ];
        let chains = mcc_server_chains(&processes);
        assert_eq!(chains.len(), 1);
        let pids: Vec<u32> = chains[0].members.iter().map(|m| m.pid).collect();
        assert_eq!(pids, vec![6764, 36856, 63484]);
    }

    #[test]
    fn self_liveness_and_stop_guard() {
        let me = std::process::id();
        assert!(process_is_alive(me));
        assert!(!process_is_alive(u32::MAX));
        assert!(!stop_process(me, 0.1));
    }

    #[test]
    fn linux_proc_stat_recognizes_zombie_and_dead_states() {
        assert!(linux_proc_stat_is_dead_state(
            "1234 (python3) Z 100 1234 100 0 -1 4194304"
        ));
        assert!(linux_proc_stat_is_dead_state(
            "1234 (my (weird) proc) X 100 1234 100"
        ));
        assert!(linux_proc_stat_is_dead_state(
            "1234 (worker) x 100 1234 100"
        ));
        assert!(!linux_proc_stat_is_dead_state(
            "1234 (python3) S 100 1234 100"
        ));
        assert!(!linux_proc_stat_is_dead_state(
            "1234 (python3) R 100 1234 100"
        ));
        assert!(!linux_proc_stat_is_dead_state("malformed"));
    }
}

use std::collections::BTreeSet;
use std::net::{Ipv4Addr, Ipv6Addr};

use serde::{Deserialize, Serialize};

/// Listening TCP endpoint `(port, pid)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ListeningEndpoint {
    pub port: u16,
    pub pid: u32,
}

/// Process holding a listening socket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortOwner {
    pub pid: Option<u32>,
    pub name: Option<String>,
    pub command: Option<String>,
}

/// Result of a port-owner diagnostic lookup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortOwnerLookup {
    pub owner: Option<PortOwner>,
    pub undetermined: bool,
    pub reason: Option<String>,
}

/// Enumerates every `(port, pid)` listening TCP socket on this machine without WMI or netstat on Windows.
pub fn listening_endpoints() -> Vec<ListeningEndpoint> {
    #[cfg(windows)]
    {
        win32::listening_endpoints().unwrap_or_default()
    }
    #[cfg(target_os = "linux")]
    {
        linux::listening_endpoints()
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        posix_fallback::listening_endpoints()
    }
}

/// Looks up the owner of a listening TCP socket on `port`.
pub fn lookup_port_owner(port: u16, timeout_secs: f64) -> PortOwnerLookup {
    #[cfg(windows)]
    {
        let _ = timeout_secs;
        win32::lookup_port_owner(port)
    }
    #[cfg(target_os = "linux")]
    {
        linux::lookup_port_owner(port, timeout_secs)
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        posix_fallback::lookup_port_owner(port, timeout_secs)
    }
}

/// Decodes a Linux `/proc/net/tcp[6]` address column (`0100007F:1F92`).
pub fn parse_proc_endpoint(field: &str) -> Option<(String, u16)> {
    let (raw_addr, raw_port) = field.rsplit_once(':')?;
    let port = u16::from_str_radix(raw_port, 16).ok()?;
    if raw_addr.len() != 8 && raw_addr.len() != 32 {
        return None;
    }
    let packed = decode_hex(raw_addr)?;
    let mut words = Vec::with_capacity(packed.len());
    for chunk in packed.chunks_exact(4) {
        words.extend(chunk.iter().rev().copied());
    }
    if words.len() == 4 {
        let addr = Ipv4Addr::new(words[0], words[1], words[2], words[3]);
        Some((addr.to_string(), port))
    } else if words.len() == 16 {
        let arr: [u8; 16] = words.try_into().ok()?;
        let addr = Ipv6Addr::from(arr);
        Some((addr.to_string(), port))
    } else {
        None
    }
}

fn decode_hex(hex: &str) -> Option<Vec<u8>> {
    if hex.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    let bytes = hex.as_bytes();
    for pair in bytes.chunks_exact(2) {
        let s = std::str::from_utf8(pair).ok()?;
        let val = u8::from_str_radix(s, 16).ok()?;
        out.push(val);
    }
    Some(out)
}

/// Extracts `(inode, "addr:port")` for every `TCP_LISTEN` (`0A`) row matching `port`.
pub fn parse_proc_listening_sockets(text: &str, port: u16) -> Vec<(String, String)> {
    let mut found = Vec::new();
    for line in text.lines().skip(1) {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 10 || !fields[3].eq_ignore_ascii_case("0A") {
            continue;
        }
        let Some((address, ep_port)) = parse_proc_endpoint(fields[1]) else {
            continue;
        };
        if ep_port != port {
            continue;
        }
        let inode = fields[9];
        if !inode.is_empty() && inode != "0" && inode.bytes().all(|b| b.is_ascii_digit()) {
            let shown = if address.contains(':') {
                format!("[{address}]")
            } else {
                address
            };
            found.push((inode.to_string(), format!("{shown}:{port}")));
        }
    }
    found
}

/// Deduplicates and sorts `(port, pid)` pairs.
pub fn normalize_endpoints(
    items: impl IntoIterator<Item = ListeningEndpoint>,
) -> Vec<ListeningEndpoint> {
    let set: BTreeSet<ListeningEndpoint> = items.into_iter().collect();
    set.into_iter().collect()
}

#[cfg(windows)]
mod win32 {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::ptr;

    use crate::process::process_name_and_command;

    use super::{ListeningEndpoint, PortOwner, PortOwnerLookup, normalize_endpoints};

    const AF_INET: u32 = 2;
    const AF_INET6: u32 = 23;
    const TCP_TABLE_OWNER_PID_LISTENER: u32 = 3;
    const MIB_TCP_STATE_LISTEN: u32 = 2;
    const NO_ERROR: u32 = 0;
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MibTcpRowOwnerPid {
        dw_state: u32,
        dw_local_addr: u32,
        dw_local_port: u32,
        dw_remote_addr: u32,
        dw_remote_port: u32,
        dw_owning_pid: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MibTcp6RowOwnerPid {
        uc_local_addr: [u8; 16],
        dw_local_scope_id: u32,
        dw_local_port: u32,
        uc_remote_addr: [u8; 16],
        dw_remote_scope_id: u32,
        dw_remote_port: u32,
        dw_state: u32,
        dw_owning_pid: u32,
    }

    #[link(name = "iphlpapi")]
    unsafe extern "system" {
        fn GetExtendedTcpTable(
            p_tcp_table: *mut c_void,
            pdw_size: *mut u32,
            b_order: i32,
            ul_af: u32,
            table_class: u32,
            reserved: u32,
        ) -> u32;
    }

    fn fetch_table(af: u32) -> Result<Vec<u32>, u32> {
        let mut size: u32 = 0;
        let first = unsafe {
            GetExtendedTcpTable(
                ptr::null_mut(),
                &mut size,
                0,
                af,
                TCP_TABLE_OWNER_PID_LISTENER,
                0,
            )
        };
        if first == NO_ERROR && size == 0 {
            return Ok(Vec::new());
        }
        if first != ERROR_INSUFFICIENT_BUFFER && first != NO_ERROR {
            return Err(first);
        }
        for _ in 0..4 {
            let word_len = (size as usize).div_ceil(4);
            if word_len == 0 {
                return Ok(Vec::new());
            }
            let mut words = vec![0u32; word_len];
            let rc = unsafe {
                GetExtendedTcpTable(
                    words.as_mut_ptr().cast::<c_void>(),
                    &mut size,
                    0,
                    af,
                    TCP_TABLE_OWNER_PID_LISTENER,
                    0,
                )
            };
            if rc == NO_ERROR {
                return Ok(words);
            }
            if rc != ERROR_INSUFFICIENT_BUFFER {
                return Err(rc);
            }
        }
        Err(ERROR_INSUFFICIENT_BUFFER)
    }

    fn parse_v4_table(words: &[u32], out: &mut Vec<ListeningEndpoint>) {
        if words.is_empty() {
            return;
        }
        let count = words[0] as usize;
        let byte_avail = (words.len() - 1) * size_of::<u32>();
        let row_size = size_of::<MibTcpRowOwnerPid>();
        let safe_count = count.min(byte_avail / row_size);
        let base = unsafe { words.as_ptr().add(1).cast::<MibTcpRowOwnerPid>() };
        for idx in 0..safe_count {
            let row = unsafe { ptr::read_unaligned(base.add(idx)) };
            if row.dw_state != MIB_TCP_STATE_LISTEN {
                continue;
            }
            let port = u16::from_be((row.dw_local_port & 0xFFFF) as u16);
            out.push(ListeningEndpoint {
                port,
                pid: row.dw_owning_pid,
            });
        }
    }

    fn parse_v6_table(words: &[u32], out: &mut Vec<ListeningEndpoint>) {
        if words.is_empty() {
            return;
        }
        let count = words[0] as usize;
        let byte_avail = (words.len() - 1) * size_of::<u32>();
        let row_size = size_of::<MibTcp6RowOwnerPid>();
        let safe_count = count.min(byte_avail / row_size);
        let base = unsafe { words.as_ptr().add(1).cast::<MibTcp6RowOwnerPid>() };
        for idx in 0..safe_count {
            let row = unsafe { ptr::read_unaligned(base.add(idx)) };
            if row.dw_state != MIB_TCP_STATE_LISTEN {
                continue;
            }
            let port = u16::from_be((row.dw_local_port & 0xFFFF) as u16);
            out.push(ListeningEndpoint {
                port,
                pid: row.dw_owning_pid,
            });
        }
    }

    pub fn listening_endpoints() -> Result<Vec<ListeningEndpoint>, String> {
        let mut raw = Vec::new();
        let mut any_ok = false;
        let mut errs = Vec::new();

        match fetch_table(AF_INET) {
            Ok(words) => {
                any_ok = true;
                parse_v4_table(&words, &mut raw);
            }
            Err(code) => errs.push(format!("AF_INET GetExtendedTcpTable error {code}")),
        }

        match fetch_table(AF_INET6) {
            Ok(words) => {
                any_ok = true;
                parse_v6_table(&words, &mut raw);
            }
            Err(code) => errs.push(format!("AF_INET6 GetExtendedTcpTable error {code}")),
        }

        if !any_ok {
            return Err(errs.join("; "));
        }
        Ok(normalize_endpoints(raw))
    }

    pub fn lookup_port_owner(port: u16) -> PortOwnerLookup {
        match listening_endpoints() {
            Ok(endpoints) => {
                // Prefer non-zero PIDs when system PID 0 shares dual-stack rows on the port.
                if let Some(ep) = endpoints
                    .iter()
                    .find(|item| item.port == port && item.pid != 0)
                    .or_else(|| endpoints.iter().find(|item| item.port == port))
                {
                    let (name, command) = process_name_and_command(ep.pid);
                    PortOwnerLookup {
                        owner: Some(PortOwner {
                            pid: Some(ep.pid),
                            name,
                            command,
                        }),
                        undetermined: false,
                        reason: None,
                    }
                } else {
                    PortOwnerLookup {
                        owner: None,
                        undetermined: false,
                        reason: None,
                    }
                }
            }
            Err(err) => PortOwnerLookup {
                owner: None,
                undetermined: true,
                reason: Some(err),
            },
        }
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use std::collections::{HashMap, HashSet};
    use std::fs;
    use std::path::Path;
    use std::process::Command;

    use super::{
        ListeningEndpoint, PortOwner, PortOwnerLookup, normalize_endpoints, parse_proc_endpoint,
        parse_proc_listening_sockets,
    };

    fn collect_proc_listeners() -> (bool, HashMap<String, (u16, String)>) {
        let mut readable = false;
        let mut by_target: HashMap<String, (u16, String)> = HashMap::new();
        for table in ["tcp", "tcp6"] {
            let path = Path::new("/proc/net").join(table);
            let Ok(text) = fs::read_to_string(&path) else {
                continue;
            };
            readable = true;
            for line in text.lines().skip(1) {
                let fields: Vec<&str> = line.split_whitespace().collect();
                if fields.len() < 10 || !fields[3].eq_ignore_ascii_case("0A") {
                    continue;
                }
                let Some((addr, port)) = parse_proc_endpoint(fields[1]) else {
                    continue;
                };
                let inode = fields[9];
                if !inode.is_empty() && inode != "0" && inode.bytes().all(|b| b.is_ascii_digit()) {
                    let shown = if addr.contains(':') {
                        format!("[{addr}]")
                    } else {
                        addr
                    };
                    by_target.insert(
                        format!("socket:[{inode}]"),
                        (port, format!("{shown}:{port}")),
                    );
                }
            }
        }
        (readable, by_target)
    }

    pub fn listening_endpoints() -> Vec<ListeningEndpoint> {
        let (readable, by_target) = collect_proc_listeners();
        if !readable || by_target.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let Ok(entries) = fs::read_dir("/proc") else {
            return Vec::new();
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            let Ok(pid) = name_str.parse::<u32>() else {
                continue;
            };
            let Ok(fds) = fs::read_dir(entry.path().join("fd")) else {
                continue;
            };
            for fd in fds.flatten() {
                let Ok(link) = fs::read_link(fd.path()) else {
                    continue;
                };
                if let Some(link_str) = link.to_str()
                    && let Some(&(port, _)) = by_target.get(link_str)
                {
                    out.push(ListeningEndpoint { port, pid });
                }
            }
        }
        normalize_endpoints(out)
    }

    pub fn lookup_port_owner(port: u16, _timeout_secs: f64) -> PortOwnerLookup {
        let mut sockets: Vec<(String, String)> = Vec::new();
        let mut readable = false;
        for table in ["tcp", "tcp6"] {
            let path = Path::new("/proc/net").join(table);
            let Ok(text) = fs::read_to_string(&path) else {
                continue;
            };
            readable = true;
            sockets.extend(parse_proc_listening_sockets(&text, port));
        }
        if !readable {
            return PortOwnerLookup {
                owner: None,
                undetermined: true,
                reason: Some("/proc/net/tcp could not be read".to_string()),
            };
        }
        if sockets.is_empty() {
            return PortOwnerLookup {
                owner: None,
                undetermined: false,
                reason: None,
            };
        }

        let targets: HashSet<String> = sockets
            .iter()
            .map(|(inode, _)| format!("socket:[{inode}]"))
            .collect();
        let mut seen_where = HashSet::new();
        let where_str = sockets
            .iter()
            .filter(|(_, shown)| seen_where.insert(shown.clone()))
            .map(|(_, shown)| shown.as_str())
            .collect::<Vec<_>>()
            .join(", ");

        let mut denied = 0usize;
        if let Ok(entries) = fs::read_dir("/proc") {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(name_str) = name.to_str() else {
                    continue;
                };
                let Ok(pid) = name_str.parse::<u32>() else {
                    continue;
                };
                let fd_dir = entry.path().join("fd");
                let fds = match fs::read_dir(&fd_dir) {
                    Ok(iter) => iter,
                    Err(err) => {
                        if err.kind() == std::io::ErrorKind::PermissionDenied {
                            denied += 1;
                        }
                        continue;
                    }
                };
                for fd in fds.flatten() {
                    let Ok(link) = fs::read_link(fd.path()) else {
                        continue;
                    };
                    if let Some(link_str) = link.to_str()
                        && targets.contains(link_str)
                    {
                        let proc_name = fs::read_to_string(entry.path().join("comm"))
                            .ok()
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());
                        return PortOwnerLookup {
                            owner: Some(PortOwner {
                                pid: Some(pid),
                                name: proc_name,
                                command: None,
                            }),
                            undetermined: false,
                            reason: None,
                        };
                    }
                }
            }
        }

        // Fallback to `ss` if /proc/pid/fd was insufficient (unlikely for own-user sockets).
        if let Ok(out) = Command::new("ss").args(["-ltnp"]).output()
            && out.status.success()
        {
            let stdout = String::from_utf8_lossy(&out.stdout);
            for line in stdout.lines() {
                if !line.contains(&format!(":{port}"))
                    || !line.to_ascii_lowercase().contains("listen")
                {
                    continue;
                }
                if let Some(idx) = line.find("pid=") {
                    let digits: String = line[idx + 4..]
                        .chars()
                        .take_while(|c| c.is_ascii_digit())
                        .collect();
                    if let Ok(pid) = digits.parse::<u32>() {
                        let proc_name = fs::read_to_string(format!("/proc/{pid}/comm"))
                            .ok()
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());
                        return PortOwnerLookup {
                            owner: Some(PortOwner {
                                pid: Some(pid),
                                name: proc_name,
                                command: None,
                            }),
                            undetermined: false,
                            reason: None,
                        };
                    }
                }
            }
        }

        let why = if denied > 0 {
            format!(
                "its process could not be read (permission denied on /proc/<pid>/fd for {denied} processes)"
            )
        } else {
            "no process holding it was found".to_string()
        };
        PortOwnerLookup {
            owner: None,
            undetermined: true,
            reason: Some(format!(
                "/proc/net/tcp lists a listener on {where_str}, but {why}"
            )),
        }
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
mod posix_fallback {
    use std::process::Command;

    use super::{ListeningEndpoint, PortOwner, PortOwnerLookup, normalize_endpoints};

    pub fn listening_endpoints() -> Vec<ListeningEndpoint> {
        let Ok(out) = Command::new("lsof")
            .args(["-nP", "-iTCP", "-sTCP:LISTEN"])
            .output()
        else {
            return Vec::new();
        };
        if !out.status.success() {
            return Vec::new();
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let mut items = Vec::new();
        for line in text.lines() {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() < 4 || fields[0] == "COMMAND" || fields.last() != Some(&"(LISTEN)") {
                continue;
            }
            let Some((_, raw_port)) = fields[fields.len() - 2].rsplit_once(':') else {
                continue;
            };
            if let (Ok(port), Ok(pid)) = (raw_port.parse::<u16>(), fields[1].parse::<u32>()) {
                items.push(ListeningEndpoint { port, pid });
            }
        }
        normalize_endpoints(items)
    }

    pub fn lookup_port_owner(port: u16, _timeout_secs: f64) -> PortOwnerLookup {
        let Ok(out) = Command::new("lsof")
            .args(["-nP", &format!("-iTCP:{port}"), "-sTCP:LISTEN"])
            .output()
        else {
            return PortOwnerLookup {
                owner: None,
                undetermined: true,
                reason: Some("lsof was not found".to_string()),
            };
        };
        let stdout = String::from_utf8_lossy(&out.stdout);
        for line in stdout.lines() {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() < 4 || fields[0] == "COMMAND" || fields.last() != Some(&"(LISTEN)") {
                continue;
            }
            if fields[fields.len() - 2].rsplit_once(':').map(|(_, p)| p)
                != Some(port.to_string().as_str())
            {
                continue;
            }
            if let Ok(pid) = fields[1].parse::<u32>() {
                return PortOwnerLookup {
                    owner: Some(PortOwner {
                        pid: Some(pid),
                        name: Some(fields[0].to_string()),
                        command: None,
                    }),
                    undetermined: false,
                    reason: None,
                };
            }
        }
        if out.status.code() == Some(1) {
            return PortOwnerLookup {
                owner: None,
                undetermined: false,
                reason: None,
            };
        }
        PortOwnerLookup {
            owner: None,
            undetermined: true,
            reason: Some(format!("lsof exited with status {:?}", out.status.code())),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;

    use super::*;

    #[test]
    fn proc_endpoint_decodes_ipv4_and_ipv6_kernel_hex() {
        assert_eq!(
            parse_proc_endpoint("00000000:1F92"),
            Some(("0.0.0.0".to_string(), 8082))
        );
        assert_eq!(
            parse_proc_endpoint("0100007F:1F92"),
            Some(("127.0.0.1".to_string(), 8082))
        );
        assert_eq!(
            parse_proc_endpoint("00000000000000000000000001000000:1F92"),
            Some(("::1".to_string(), 8082))
        );
        assert_eq!(
            parse_proc_endpoint("B80D0120000000000000000001000000:01BB"),
            Some(("2001:db8::1".to_string(), 443))
        );
        assert_eq!(parse_proc_endpoint("malformed"), None);
    }

    #[test]
    fn listening_endpoints_and_port_owner_detect_real_listener() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral listener");
        let port = listener.local_addr().expect("local addr").port();
        let me = std::process::id();

        let endpoints = listening_endpoints();
        assert!(
            endpoints.contains(&ListeningEndpoint { port, pid: me }),
            "expected ({port}, {me}) in {endpoints:?}"
        );

        let lookup = lookup_port_owner(port, 2.0);
        assert!(!lookup.undetermined);
        let owner = lookup.owner.expect("owner must be identified");
        assert_eq!(owner.pid, Some(me));
    }
}

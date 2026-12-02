//! WireGuard `.conf` parser, `wireproxy` TOML renderer, and child-process lifecycle
//! (`config/wireguard_profiles.py`, `application/proxy_runner_sources.py`, `runtime/proxy_runner_process.py`).

use std::collections::HashMap;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::str::FromStr;

use base64::Engine as _;
use base64::alphabet::STANDARD as BASE64_ALPHABET;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use ipnet::IpNet;
use regex::Regex;
use serde::{Deserialize, Serialize};

pub const WARP_PEER_PUBLIC_KEY: &str = "bmXOC+F1FxEMF9dyiK2H5/1SUtzH0JuVo51h2wPfgyo=";
pub const WARP_ENDPOINT_SUFFIX: &str = ".cloudflareclient.com";
pub const PERSISTENT_KEEPALIVE_SECONDS: u16 = 25;
pub const RESOLVE_STRATEGY: &str = "auto";
pub const NAME_MAX_LENGTH: usize = 48;

const SYSTEM_KEYS: &[&str] = &[
    "listenport",
    "fwmark",
    "table",
    "preup",
    "postup",
    "predown",
    "postdown",
    "saveconfig",
];

const AMNEZIA_KEYS: &[&str] = &[
    "jc", "jmin", "jmax", "s1", "s2", "h1", "h2", "h3", "h4", "i1", "i2", "i3",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileError(pub String);

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ProfileError {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireGuardProfile {
    pub private_key: String,
    pub addresses: Vec<String>,
    pub peer_public_key: String,
    pub endpoint_host: String,
    pub endpoint_port: u16,
    pub allowed_ips: Vec<String>,
    pub dns: Vec<String>,
    pub mtu: u16,
    pub preshared_key: String,
    #[serde(default = "default_keepalive")]
    pub persistent_keepalive: u16,
}

fn default_keepalive() -> u16 {
    PERSISTENT_KEEPALIVE_SECONDS
}

impl WireGuardProfile {
    pub fn endpoint(&self) -> String {
        join_endpoint(&self.endpoint_host, self.endpoint_port)
    }

    pub fn is_warp(&self) -> bool {
        self.peer_public_key == WARP_PEER_PUBLIC_KEY
            || self
                .endpoint_host
                .to_ascii_lowercase()
                .ends_with(WARP_ENDPOINT_SUFFIX)
    }

    pub fn check_alive(&self) -> String {
        for value in &self.dns {
            if let Ok(IpAddr::V4(_)) = value.parse::<IpAddr>() {
                return value.clone();
            }
        }
        self.dns.first().cloned().unwrap_or_default()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportedProfile {
    pub profile: WireGuardProfile,
    pub name: String,
    pub vendor: String,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunnerTunnel {
    pub local_port: u16,
    pub host: String,
    pub port: u16,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireproxyRenderOptions {
    pub source_id: String,
    pub socks_port: u16,
    pub username: String,
    pub password: String,
    pub http_port: Option<u16>,
    pub tunnels: Vec<RunnerTunnel>,
}

impl Default for WireproxyRenderOptions {
    fn default() -> Self {
        Self {
            source_id: "src_runner".to_string(),
            socks_port: 41000,
            username: String::new(),
            password: String::new(),
            http_port: None,
            tunnels: Vec::new(),
        }
    }
}

pub fn join_endpoint(host: &str, port: u16) -> String {
    if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

fn validate_wireguard_key(text: &str, what: &str) -> Result<String, ProfileError> {
    let cleaned = text.trim();
    let engine = GeneralPurpose::new(
        &BASE64_ALPHABET,
        GeneralPurposeConfig::new()
            .with_decode_padding_mode(DecodePaddingMode::RequireCanonical)
            .with_decode_allow_trailing_bits(true),
    );
    if cleaned.len() != 44
        || !cleaned.ends_with('=')
        || engine
            .decode(cleaned.as_bytes())
            .map_or(true, |raw| raw.len() != 32)
    {
        return Err(ProfileError(format!(
            "The {what} is not a WireGuard key (44 characters of base64 that decode to 32 bytes)."
        )));
    }
    Ok(cleaned.to_string())
}

fn parse_interfaces(values: &[String], what: &str) -> Result<Vec<String>, ProfileError> {
    let mut kept = Vec::new();
    for raw in values {
        let trimmed = raw.trim();
        let text = if let Ok(net) = IpNet::from_str(trimmed) {
            net.to_string()
        } else if let Ok(addr) = IpAddr::from_str(trimmed) {
            match addr {
                IpAddr::V4(v4) => format!("{v4}/32"),
                IpAddr::V6(v6) => format!("{v6}/128"),
            }
        } else {
            return Err(ProfileError(format!("{what} {raw:?} is not an address.")));
        };
        if !kept.contains(&text) {
            kept.push(text);
        }
    }
    Ok(kept)
}

fn parse_networks(values: &[String]) -> Result<Vec<String>, ProfileError> {
    let mut kept = Vec::new();
    for raw in values {
        let trimmed = raw.trim();
        let text = if let Ok(net) = IpNet::from_str(trimmed) {
            net.trunc().to_string()
        } else if let Ok(addr) = IpAddr::from_str(trimmed) {
            match addr {
                IpAddr::V4(v4) => format!("{v4}/32"),
                IpAddr::V6(v6) => format!("{v6}/128"),
            }
        } else {
            return Err(ProfileError(format!(
                "AllowedIPs {raw:?} is not a network."
            )));
        };
        if !kept.contains(&text) {
            kept.push(text);
        }
    }
    Ok(kept)
}

fn parse_dns(values: &[String]) -> (Vec<String>, Vec<String>) {
    let mut kept = Vec::new();
    let mut dropped = Vec::new();
    for raw in values {
        let trimmed = raw.trim();
        match IpAddr::from_str(trimmed) {
            Ok(addr) => {
                let s = addr.to_string();
                if !kept.contains(&s) {
                    kept.push(s);
                }
            }
            Err(_) => {
                dropped.push(trimmed.to_string());
            }
        }
    }
    (kept, dropped)
}

fn is_valid_hostname(host: &str) -> bool {
    if host.is_empty() || host.len() > 253 {
        return false;
    }
    let stripped = host.strip_suffix('.').unwrap_or(host);
    if stripped.is_empty() {
        return false;
    }
    for label in stripped.split('.') {
        if label.is_empty()
            || label.len() > 63
            || label.starts_with('-')
            || label.ends_with('-')
            || !label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return false;
        }
    }
    true
}

pub fn split_endpoint(text: &str) -> Result<(String, u16), ProfileError> {
    let cleaned = text.trim();
    let (host, port_text) = if let Some(after_open) = cleaned.strip_prefix('[') {
        let Some((h, rest)) = after_open.split_once(']') else {
            return Err(ProfileError(format!(
                "Endpoint {cleaned:?} is not an address."
            )));
        };
        let p_str = rest.strip_prefix(':').unwrap_or("");
        if Ipv6Addr::from_str(h).is_err() {
            return Err(ProfileError(format!(
                "Endpoint {cleaned:?} is not an address."
            )));
        }
        (h.to_string(), p_str.to_string())
    } else {
        let Some((h, p_str)) = cleaned.rsplit_once(':') else {
            return Err(ProfileError(format!("Endpoint {cleaned:?} names no port.")));
        };
        if h.is_empty() {
            return Err(ProfileError(format!("Endpoint {cleaned:?} names no port.")));
        }
        if Ipv4Addr::from_str(h).is_err() && !is_valid_hostname(h) {
            return Err(ProfileError(format!(
                "Endpoint {cleaned:?} is not a host name or address."
            )));
        }
        (h.to_string(), p_str.to_string())
    };

    let port: u16 = port_text
        .parse()
        .map_err(|_| ProfileError(format!("Endpoint {cleaned:?} names no port.")))?;
    if port == 0 {
        return Err(ProfileError(format!("Endpoint {cleaned:?} names no port.")));
    }
    Ok((host.trim_end_matches('.').to_string(), port))
}

fn clean_name(text: &str) -> String {
    let filtered: String = text
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '#' | '.' | '_' | ' ' | '-'))
        .collect();
    let trimmed = filtered.trim_matches(|c| matches!(c, ' ' | '.' | '-' | '_'));
    let limited: String = trimmed.chars().take(NAME_MAX_LENGTH).collect();
    limited.trim().to_string()
}

fn name_from_filename(filename: &str) -> String {
    let normalized = filename.replace('\\', "/");
    let mut stem = normalized.rsplit('/').next().unwrap_or("");
    loop {
        let mut changed = false;
        for suffix in [".conf", ".CONF", ".txt"] {
            if let Some(stripped) = stem.strip_suffix(suffix) {
                stem = stripped;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    clean_name(stem)
}

fn guess_vendor(profile: &WireGuardProfile, comments: &[String]) -> String {
    if profile.is_warp() {
        return "warp".to_string();
    }
    let joined = comments.join("\n").to_ascii_lowercase();
    if joined.contains("netshield") || joined.contains("vpn accelerator") {
        return "proton".to_string();
    }
    if profile.dns.iter().any(|d| d == "10.64.0.1") {
        return "mullvad".to_string();
    }
    "other".to_string()
}

struct ParsedSection {
    kind: String,
    entries: HashMap<String, Vec<String>>,
    comments: Vec<String>,
}

/// Parse a `wg-quick` `.conf` file into an `ImportedProfile`, matching Python's
/// `config/wireguard_profiles.py:parse_wireguard_file`.
pub fn parse_wireguard_file(text: &str, filename: &str) -> Result<ImportedProfile, ProfileError> {
    if text.trim().is_empty() {
        return Err(ProfileError(
            "Paste or upload a WireGuard file (a .conf).".to_string(),
        ));
    }
    if text.len() > 64 * 1024 {
        return Err(ProfileError(
            "That is not a WireGuard file: it is over 64 KB.".to_string(),
        ));
    }

    let mut sections: Vec<ParsedSection> = Vec::new();
    let mut notes: Vec<String> = Vec::new();

    for (idx, raw_line) in text.lines().enumerate() {
        let number = idx + 1;
        let line = raw_line.trim().trim_start_matches('\u{feff}');
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') || line.starts_with(';') {
            if let Some(last) = sections.last_mut() {
                last.comments
                    .push(line.trim_start_matches(['#', ';']).trim().to_string());
            }
            continue;
        }
        if line.starts_with('[') {
            let title = line
                .trim_matches(|c| matches!(c, '[' | ']' | ' ' | '\t'))
                .to_ascii_lowercase();
            if title != "interface" && title != "peer" {
                let raw_title = line.trim_matches(|c| matches!(c, '[' | ']' | ' '));
                return Err(ProfileError(format!(
                    "Line {number}: [{raw_title}] is not a WireGuard section ([Interface] or [Peer])."
                )));
            }
            sections.push(ParsedSection {
                kind: title,
                entries: HashMap::new(),
                comments: Vec::new(),
            });
            continue;
        }
        let Some((key, raw_value)) = line.split_once('=') else {
            return Err(ProfileError(format!(
                "Line {number} is not 'Key = value' inside [Interface] or [Peer]."
            )));
        };
        let Some(last) = sections.last_mut() else {
            return Err(ProfileError(format!(
                "Line {number} is not 'Key = value' inside [Interface] or [Peer]."
            )));
        };
        let value = raw_value.split_once(" #").map_or(raw_value, |(v, _)| v);
        let entry_list = last
            .entries
            .entry(key.trim().to_ascii_lowercase())
            .or_default();
        for part in value.split(',') {
            let p = part.trim();
            if !p.is_empty() {
                entry_list.push(p.to_string());
            }
        }
    }

    let interfaces: Vec<&ParsedSection> =
        sections.iter().filter(|s| s.kind == "interface").collect();
    let peers: Vec<&ParsedSection> = sections.iter().filter(|s| s.kind == "peer").collect();

    if interfaces.len() != 1 {
        return Err(ProfileError(
            "A WireGuard file has exactly one [Interface] section.".to_string(),
        ));
    }
    if peers.len() != 1 {
        return Err(ProfileError(format!(
            "This file has {} [Peer] sections; a runner takes a file with exactly one server.",
            peers.len()
        )));
    }

    let iface = interfaces[0];
    let peer = peers[0];

    let mut amnezia: Vec<String> = AMNEZIA_KEYS
        .iter()
        .filter(|k| iface.entries.contains_key(**k))
        .map(|k| {
            let mut chars = k.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                None => String::new(),
            }
        })
        .collect();
    amnezia.sort();
    if !amnezia.is_empty() {
        return Err(ProfileError(format!(
            "This is an AmneziaWG file (it sets {}); wireproxy speaks plain WireGuard.",
            amnezia.join(", ")
        )));
    }

    let mut dropped: Vec<&str> = SYSTEM_KEYS
        .iter()
        .copied()
        .filter(|k| iface.entries.contains_key(*k))
        .collect();
    dropped.sort();
    if !dropped.is_empty() {
        notes.push(format!(
            "Dropped what wg-quick would run on this computer ({}): MCC never runs a command or changes a route a file names.",
            dropped.join(", ")
        ));
    }

    let Some(priv_keys) = iface.entries.get("privatekey").filter(|v| !v.is_empty()) else {
        return Err(ProfileError(
            "The [Interface] section has no PrivateKey.".to_string(),
        ));
    };
    let Some(iface_addrs) = iface.entries.get("address").filter(|v| !v.is_empty()) else {
        return Err(ProfileError(
            "The [Interface] section has no Address.".to_string(),
        ));
    };
    let Some(peer_pubs) = peer.entries.get("publickey").filter(|v| !v.is_empty()) else {
        return Err(ProfileError(
            "The [Peer] section has no PublicKey.".to_string(),
        ));
    };
    let Some(peer_endpoints) = peer.entries.get("endpoint").filter(|v| !v.is_empty()) else {
        return Err(ProfileError(
            "The [Peer] section has no Endpoint.".to_string(),
        ));
    };

    let (dns, dropped_dns) = parse_dns(iface.entries.get("dns").map_or(&[][..], |v| v.as_slice()));
    if !dropped_dns.is_empty() {
        notes.push(format!(
            "Dropped DNS search domains: {}.",
            dropped_dns.join(", ")
        ));
    }

    let mut mtu: u16 = 0;
    if let Some(mtu_vals) = iface.entries.get("mtu").filter(|v| !v.is_empty()) {
        let parsed: i64 = mtu_vals
            .last()
            .expect("non-empty")
            .parse()
            .map_err(|_| ProfileError("MTU is not a number.".to_string()))?;
        if !(1..65536).contains(&parsed) {
            return Err(ProfileError("MTU is not a usable size.".to_string()));
        }
        mtu = parsed as u16;
    }

    let mut allowed = parse_networks(
        peer.entries
            .get("allowedips")
            .map_or(&[][..], |v| v.as_slice()),
    )?;
    if allowed.is_empty() {
        allowed = vec!["0.0.0.0/0".to_string(), "::/0".to_string()];
        notes.push("No AllowedIPs: everything goes through the tunnel.".to_string());
    }

    let persistent_keepalive = PERSISTENT_KEEPALIVE_SECONDS;

    let (endpoint_host, endpoint_port) = split_endpoint(peer_endpoints.last().expect("non-empty"))?;
    let private_key = validate_wireguard_key(priv_keys.last().expect("non-empty"), "PrivateKey")?;
    let addresses = parse_interfaces(iface_addrs, "Address")?;
    let peer_public_key =
        validate_wireguard_key(peer_pubs.last().expect("non-empty"), "PublicKey")?;
    let preshared_key =
        if let Some(psk) = peer.entries.get("presharedkey").filter(|v| !v.is_empty()) {
            validate_wireguard_key(psk.last().expect("non-empty"), "PresharedKey")?
        } else {
            String::new()
        };

    let profile = WireGuardProfile {
        private_key,
        addresses,
        peer_public_key,
        endpoint_host,
        endpoint_port,
        allowed_ips: allowed,
        dns,
        mtu,
        preshared_key,
        persistent_keepalive,
    };

    if profile.check_alive().is_empty() {
        notes.push(
            "The file names no DNS server, so the tunnel's own check has \
             nothing to ask: Ready means the SOCKS5 port answers."
                .to_string(),
        );
    }

    let comment_kv = Regex::new(r"^[A-Za-z][A-Za-z0-9 ()_-]*\s=").expect("valid regex");
    let comment_name = peer
        .comments
        .iter()
        .find(|c| !c.is_empty() && !comment_kv.is_match(c))
        .map(|c| clean_name(c))
        .unwrap_or_default();

    let name = if !comment_name.is_empty() {
        comment_name
    } else {
        let from_file = name_from_filename(filename);
        if !from_file.is_empty() {
            from_file
        } else {
            "WireGuard".to_string()
        }
    };

    let mut all_comments = Vec::with_capacity(iface.comments.len() + peer.comments.len());
    all_comments.extend(iface.comments.iter().cloned());
    all_comments.extend(peer.comments.iter().cloned());
    let vendor = guess_vendor(&profile, &all_comments);

    Ok(ImportedProfile {
        profile,
        name,
        vendor,
        notes,
    })
}

fn safe_toml_value<'a>(value: &'a str, what: &str) -> Result<&'a str, ProfileError> {
    if value.is_empty()
        || value
            .chars()
            .any(|c| matches!(c, '\r' | '\n' | '#' | ';' | '='))
    {
        return Err(ProfileError(format!(
            "{what} cannot go into a wireproxy config."
        )));
    }
    Ok(value)
}

/// Render a `wireproxy` configuration matching Python's `render_wireproxy_config`.
pub fn render_wireproxy_config(
    profile: &WireGuardProfile,
    opts: &WireproxyRenderOptions,
) -> Result<String, ProfileError> {
    let source_id = safe_toml_value(&opts.source_id, "The id")?;
    let endpoint = profile.endpoint();
    let safe_endpoint = safe_toml_value(&endpoint, "The endpoint")?;

    let header = [
        format!("# Written by My Claude Code for the source {source_id}."),
        "# Rewritten from proxy_sources.json on every start; an edit here".to_string(),
        "# is lost. It holds the tunnel's private key: readable by you only.".to_string(),
    ]
    .join("\n");

    let mut interface_lines = vec![
        "[Interface]".to_string(),
        format!("PrivateKey = {}", profile.private_key),
        format!("Address = {}", profile.addresses.join(", ")),
    ];
    if !profile.dns.is_empty() {
        interface_lines.push(format!("DNS = {}", profile.dns.join(", ")));
    }
    if profile.mtu > 0 {
        interface_lines.push(format!("MTU = {}", profile.mtu));
    }
    let check_alive = profile.check_alive();
    if !check_alive.is_empty() {
        interface_lines.push(format!("CheckAlive = {check_alive}"));
    }

    let mut peer_lines = vec![
        "[Peer]".to_string(),
        format!("PublicKey = {}", profile.peer_public_key),
    ];
    if !profile.preshared_key.is_empty() {
        peer_lines.push(format!("PresharedKey = {}", profile.preshared_key));
    }
    peer_lines.push(format!("Endpoint = {safe_endpoint}"));
    peer_lines.push(format!("AllowedIPs = {}", profile.allowed_ips.join(", ")));
    peer_lines.push(format!(
        "PersistentKeepalive = {PERSISTENT_KEEPALIVE_SECONDS}"
    ));

    let resolve_block = format!("[Resolve]\nResolveStrategy = {RESOLVE_STRATEGY}");

    let user = safe_toml_value(&opts.username, "The local username")?;
    let pass = safe_toml_value(&opts.password, "The local password")?;
    let socks_lines = [
        "[Socks5]".to_string(),
        format!("BindAddress = 127.0.0.1:{}", opts.socks_port),
        format!("Username = {user}"),
        format!("Password = {pass}"),
    ];

    let mut blocks = vec![
        header,
        interface_lines.join("\n"),
        peer_lines.join("\n"),
        resolve_block,
        socks_lines.join("\n"),
    ];

    if let Some(http_port) = opts.http_port {
        blocks.push(format!("[http]\nBindAddress = 127.0.0.1:{http_port}"));
    }

    for tunnel in &opts.tunnels {
        let target = join_endpoint(&tunnel.host, tunnel.port);
        let safe_target = safe_toml_value(&target, "An exit")?;
        blocks.push(format!(
            "[TCPClientTunnel]\nBindAddress = 127.0.0.1:{}\nTarget = {safe_target}",
            tunnel.local_port
        ));
    }

    Ok(format!("{}\n", blocks.join("\n\n")))
}

// ------------------------------------------------------------------ Process lifecycle

/// Process creation identity token matching Python `runtime/proxy_runner_process.py:creation_token`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessCreationToken {
    pub pid: u32,
    pub token: Option<String>,
}

/// Return the opaque creation token for a live `pid`, or `None` if dead/missing.
/// Never sends a signal to `pid`.
pub fn creation_token(pid: u32) -> Option<String> {
    if pid == 0 {
        return None;
    }
    platform_creation_token(pid)
}

#[cfg(windows)]
fn platform_creation_token(pid: u32) -> Option<String> {
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME};
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };

    const STILL_ACTIVE: u32 = 259;

    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        return None;
    }

    let result = (|| {
        let mut exit_code: u32 = 0;
        let ok_code = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
        if ok_code == 0 || exit_code != STILL_ACTIVE {
            return None;
        }
        let mut created = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let mut exit_t = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let mut kernel_t = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let mut user_t = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let ok_times = unsafe {
            GetProcessTimes(
                handle,
                &mut created,
                &mut exit_t,
                &mut kernel_t,
                &mut user_t,
            )
        };
        if ok_times == 0 {
            return None;
        }
        let ticks = ((created.dwHighDateTime as u64) << 32) | (created.dwLowDateTime as u64);
        Some(ticks.to_string())
    })();

    unsafe {
        CloseHandle(handle);
    }
    result
}

#[cfg(target_os = "linux")]
fn platform_creation_token(pid: u32) -> Option<String> {
    let text = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let after_comm = text.rsplit(')').next()?;
    let fields: Vec<&str> = after_comm.split_whitespace().collect();
    if fields.len() < 20 || fields[0] == "Z" {
        return None;
    }
    Some(fields[19].to_string())
}

#[cfg(all(unix, not(target_os = "linux")))]
fn platform_creation_token(pid: u32) -> Option<String> {
    let output = std::process::Command::new("ps")
        .args(["-o", "lstart=", "-p", &pid.to_string()])
        .stdin(std::process::Stdio::null())
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if text.is_empty() { None } else { Some(text) }
}

/// Windows Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
/// Inert on non-Windows platforms.
pub struct KillOnCloseJob {
    #[cfg(windows)]
    handle: Option<windows_sys::Win32::Foundation::HANDLE>,
    pub problem: String,
}

#[cfg(windows)]
unsafe impl Send for KillOnCloseJob {}
#[cfg(windows)]
unsafe impl Sync for KillOnCloseJob {}

impl Default for KillOnCloseJob {
    fn default() -> Self {
        Self::new()
    }
}

impl KillOnCloseJob {
    #[cfg(windows)]
    pub fn new() -> Self {
        use std::mem::{size_of, zeroed};
        use std::ptr::null;
        use windows_sys::Win32::Foundation::{CloseHandle, GetLastError};
        use windows_sys::Win32::System::JobObjects::{
            CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JobObjectExtendedLimitInformation,
            SetInformationJobObject,
        };

        let raw = unsafe { CreateJobObjectW(null(), null()) };
        if raw.is_null() {
            let err = unsafe { GetLastError() };
            return Self {
                handle: None,
                problem: format!("CreateJobObject failed ({err})"),
            };
        }
        let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { zeroed() };
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok = unsafe {
            SetInformationJobObject(
                raw,
                JobObjectExtendedLimitInformation,
                (&raw const limits).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        };
        if ok == 0 {
            let err = unsafe { GetLastError() };
            unsafe {
                CloseHandle(raw);
            }
            return Self {
                handle: None,
                problem: format!("SetInformationJobObject failed ({err})"),
            };
        }
        Self {
            handle: Some(raw),
            problem: String::new(),
        }
    }

    #[cfg(not(windows))]
    pub fn new() -> Self {
        Self {
            problem: String::new(),
        }
    }

    pub fn active(&self) -> bool {
        #[cfg(windows)]
        {
            self.handle.is_some()
        }
        #[cfg(not(windows))]
        {
            false
        }
    }

    #[cfg(windows)]
    pub fn assign(&mut self, pid: u32) -> bool {
        use windows_sys::Win32::Foundation::{CloseHandle, GetLastError};
        use windows_sys::Win32::System::JobObjects::AssignProcessToJobObject;
        use windows_sys::Win32::System::Threading::{
            OpenProcess, PROCESS_SET_QUOTA, PROCESS_TERMINATE,
        };

        let Some(job) = self.handle else {
            return false;
        };
        let process = unsafe { OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, 0, pid) };
        if process.is_null() {
            let err = unsafe { GetLastError() };
            self.problem = format!("OpenProcess failed ({err})");
            return false;
        }
        let ok = unsafe { AssignProcessToJobObject(job, process) };
        unsafe {
            CloseHandle(process);
        }
        if ok == 0 {
            let err = unsafe { GetLastError() };
            self.problem = format!("AssignProcessToJobObject failed ({err})");
            return false;
        }
        true
    }

    #[cfg(not(windows))]
    pub fn assign(&mut self, _pid: u32) -> bool {
        false
    }

    pub fn close(&mut self) {
        #[cfg(windows)]
        if let Some(h) = self.handle.take() {
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(h);
            }
        }
    }
}

impl Drop for KillOnCloseJob {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_KEY_A: &str = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=";
    const TEST_KEY_B: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa=";

    fn sample_conf() -> String {
        format!(
            "\
[Interface]
PrivateKey = {TEST_KEY_A}
Address = 10.2.0.2/32
DNS = 10.2.0.1
MTU = 1420

[Peer]
# NL-FREE#12
PublicKey = {TEST_KEY_B}
AllowedIPs = 0.0.0.0/0
Endpoint = 192.0.2.12:51820
"
        )
    }

    #[test]
    fn parses_wireguard_conf_and_renders_wireproxy_toml() {
        let imported = parse_wireguard_file(&sample_conf(), "wg-NL-FREE-12.conf").unwrap();
        assert_eq!(imported.name, "NL-FREE#12");
        assert_eq!(imported.profile.addresses, vec!["10.2.0.2/32"]);
        assert_eq!(imported.profile.dns, vec!["10.2.0.1"]);
        assert_eq!(imported.profile.mtu, 1420);
        assert_eq!(imported.profile.check_alive(), "10.2.0.1");

        let rendered = render_wireproxy_config(
            &imported.profile,
            &WireproxyRenderOptions {
                source_id: "src_runner_x".to_string(),
                socks_port: 41000,
                username: "mcc-0a1b2c3d".to_string(),
                password: "f".repeat(32),
                http_port: Some(41001),
                tunnels: vec![RunnerTunnel {
                    local_port: 41002,
                    host: "se-sto-wg-socks5-001.relays.mullvad.net".to_string(),
                    port: 1080,
                }],
            },
        )
        .unwrap();

        assert!(rendered.contains("[Socks5]\nBindAddress = 127.0.0.1:41000\n"));
        assert!(rendered.contains("Username = mcc-0a1b2c3d\n"));
        assert!(rendered.contains("[http]\nBindAddress = 127.0.0.1:41001\n"));
        assert!(rendered.contains("[TCPClientTunnel]\nBindAddress = 127.0.0.1:41002\n"));
        assert!(rendered.contains("PersistentKeepalive = 25"));
    }

    #[test]
    fn rejects_amnezia_and_drops_wg_quick_system_keys() {
        let amnezia = sample_conf().replace("PrivateKey", "Jc = 4\nPrivateKey");
        let err = parse_wireguard_file(&amnezia, "").unwrap_err();
        assert!(err.0.contains("AmneziaWG"));

        let with_postup = sample_conf().replace(
            "DNS = 10.2.0.1",
            "DNS = 10.2.0.1, corp.example\nPostUp = iptables -A x\nTable = off",
        );
        let imported = parse_wireguard_file(&with_postup, "").unwrap();
        assert_eq!(imported.profile.dns, vec!["10.2.0.1"]);
        assert!(imported.notes.iter().any(|n| n.contains("postup")));
        assert!(imported.notes.iter().any(|n| n.contains("corp.example")));
    }

    #[test]
    fn creation_token_returns_some_for_self_pid_and_none_for_dead() {
        let self_tok = creation_token(std::process::id());
        assert!(self_tok.is_some());
        assert!(!self_tok.unwrap().is_empty());
        assert_eq!(creation_token(0), None);
        assert_eq!(creation_token(99_999_999), None);
    }

    #[test]
    fn kill_on_close_job_initializes_cleanly() {
        let mut job = KillOnCloseJob::new();
        #[cfg(windows)]
        assert!(job.active(), "{}", job.problem);
        #[cfg(not(windows))]
        assert!(!job.active());
        job.close();
        assert!(!job.active());
    }

    #[test]
    fn name_from_filename_strips_chained_extensions() {
        assert_eq!(name_from_filename("/tmp/my-tunnel.txt.conf"), "my-tunnel");
        assert_eq!(name_from_filename("C:\\vpns\\edge.conf.txt"), "edge");
    }
}

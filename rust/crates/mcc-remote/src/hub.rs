//! Remote Hub state machine, event/sequence replay, Axum WebSocket codecs/router,
//! sidecar survival & PID/creation-token verification, and tunnel validation.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use axum::Router;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{ConnectInfo, Extension, Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::IntoResponse;
use axum::routing::get;
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use mcc_core::process::process_is_alive;
use mcc_net::wireproxy::creation_token;
use rand::Rng;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use subtle::ConstantTimeEq;
use tokio::sync::broadcast;
use url::Url;

use crate::pty::{PtyBridge, PtyOutputEvent};
use crate::store::{
    DeviceRecord, EventRecord, RemoteStore, atomic_write_text, now_epoch_f64, random_hex,
    sign_device_token, verify_device_token,
};

pub const RC_RUNTIME_FILENAME: &str = "rc_runtime.json";
pub const RC_SESSION_COOKIE: &str = "mcc_rc_session";
pub const RC_CSRF_COOKIE: &str = "mcc_rc_csrf";
pub const RC_CSRF_HEADER: &str = "x-mcc-rc-csrf";

pub const PAIRING_TOKEN_TTL_SECONDS: f64 = 60.0;
pub const PAIR_RATE_LIMIT_MAX_ATTEMPTS: usize = 8;
pub const PAIR_RATE_LIMIT_WINDOW_SECONDS: f64 = 60.0;

pub const ACTIVE_STATUSES: &[&str] = &[
    "starting",
    "idle",
    "running",
    "awaiting_approval",
    "awaiting_question",
];

pub const RC_PERMISSION_MODE_VALUES: &[&str] = &["ask", "auto_edits", "yolo"];

pub const RC_REASONING_EFFORT_VALUES: &[&str] = &[
    "off", "minimal", "low", "medium", "high", "xhigh", "max", "auto",
];

/// Returns the effective driver tier badge for `harness` and `driver_mode` (`hub.driver_tier_for_harness`).
pub fn driver_tier_for_harness(harness: &str, driver_mode: &str) -> &'static str {
    if driver_mode == "pty" {
        return "tier_3_pty";
    }
    match harness {
        "claude" => "tier_1b_claude",
        "opencode" | "opencode2" | "kilo" => "tier_1a_opencode",
        "codex" => "tier_1a_codex",
        "openclaw" => "tier_1a_openclaw",
        "hermes" | "gemini_cli" | "qwen_code" | "kimi_code" | "cline_cli" | "goose" | "droid" => {
            "tier_2_acp"
        }
        "pi" => "tier_2_pi_rpc",
        "commandcode_cli" => "tier_2_commandcode",
        _ => "tier_3_pty",
    }
}

fn expand_tilde_dir(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~" || trimmed.starts_with("~/") || trimmed.starts_with("~\\") {
        let home = std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from);
        if let Some(home_dir) = home {
            let rest = trimmed
                .strip_prefix("~/")
                .or_else(|| trimmed.strip_prefix("~\\"))
                .unwrap_or("");
            return if rest.is_empty() {
                home_dir
            } else {
                home_dir.join(rest)
            };
        }
    }
    PathBuf::from(trimmed)
}

/// Parses `RC_ALLOWED_DIRS` (comma- and OS-pathsep-separated) into canonicalized directory roots.
pub fn parse_allowed_dirs(raw: &str) -> Vec<PathBuf> {
    let text = raw.trim();
    if text.is_empty() {
        return Vec::new();
    }
    let sep = if cfg!(windows) { ';' } else { ':' };
    let mut parts = Vec::new();
    for chunk in text.split(',') {
        for sub in chunk.split(sep) {
            let cleaned = sub.trim();
            if !cleaned.is_empty() {
                parts.push(cleaned);
            }
        }
    }
    let mut roots = Vec::new();
    for part in parts {
        let expanded = expand_tilde_dir(part);
        if let Ok(resolved) = fs::canonicalize(expanded) {
            roots.push(resolved);
        }
    }
    roots
}

/// Returns `true` only when `candidate` resolves inside one of `roots` (`discovery.is_within_allowed_roots`).
pub fn is_within_allowed_roots(candidate: &Path, roots: &[PathBuf]) -> bool {
    if roots.is_empty() {
        return false;
    }
    let Ok(resolved) = fs::canonicalize(candidate) else {
        return false;
    };
    roots
        .iter()
        .any(|root| resolved == *root || resolved.starts_with(root))
}

fn sort_json_keys(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut sorted = Map::new();
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for k in keys {
                sorted.insert(k.clone(), sort_json_keys(&map[k]));
            }
            Value::Object(sorted)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sort_json_keys).collect()),
        other => other.clone(),
    }
}

fn to_python_default_json(val: &Value) -> String {
    match val {
        Value::Object(map) => {
            if map.is_empty() {
                return "{}".to_string();
            }
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut parts = Vec::with_capacity(keys.len());
            for k in keys {
                let k_json = serde_json::to_string(k).unwrap_or_default();
                let v_json = to_python_default_json(&map[k]);
                parts.push(format!("{k_json}: {v_json}"));
            }
            format!("{{{}}}", parts.join(", "))
        }
        Value::Array(arr) => {
            if arr.is_empty() {
                return "[]".to_string();
            }
            let parts: Vec<String> = arr.iter().map(to_python_default_json).collect();
            format!("[{}]", parts.join(", "))
        }
        other => serde_json::to_string(other).unwrap_or_else(|_| "null".to_string()),
    }
}

/// Computes a stable digest matching `RemoteRuntimeHub._telemetry_digest`.
pub fn telemetry_digest(telemetry: &Value) -> String {
    let mut stable = Map::new();
    if let Some(obj) = telemetry.as_object() {
        for (k, v) in obj {
            if k != "inflight" {
                stable.insert(k.clone(), sort_json_keys(v));
            }
        }
    }
    let mut inflight_keys: Vec<Value> = Vec::new();
    if let Some(arr) = telemetry.get("inflight").and_then(Value::as_array) {
        for item in arr {
            if let Some(m) = item.as_object() {
                inflight_keys.push(json!([
                    m.get("request_id").cloned().unwrap_or(Value::Null),
                    m.get("phase").cloned().unwrap_or(Value::Null),
                    m.get("attempt").cloned().unwrap_or(Value::Null),
                ]));
            }
        }
    }
    let doc = sort_json_keys(&json!({
        "stable": Value::Object(stable),
        "inflight": inflight_keys,
    }));
    to_python_default_json(&doc)
}

// ----------------------------------------------------------------- auth/WS

/// Returns `true` when `host` is a loopback IP literal or `localhost`.
pub fn is_loopback_ip(host: Option<&str>) -> bool {
    let Some(raw) = host else {
        return false;
    };
    let normalized = raw.trim().trim_start_matches('[').trim_end_matches(']');
    if normalized.eq_ignore_ascii_case("localhost") {
        return true;
    }
    normalized
        .parse::<IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

/// Normalizes a Host header, URL, or host:port string to a lowercase hostname.
pub fn normalize_host(raw: Option<&str>) -> Option<String> {
    let candidate = raw?.trim().to_ascii_lowercase();
    if candidate.is_empty() {
        return None;
    }
    if candidate.contains("://") {
        let parsed = Url::parse(&candidate).ok()?;
        return parsed.host_str().map(|h| h.to_ascii_lowercase());
    }
    if candidate.starts_with('[') {
        if let Some(end) = candidate.find(']') {
            return Some(candidate[1..end].to_string());
        }
        return Some(candidate);
    }
    let host_only = candidate.split(':').next().unwrap_or("");
    if host_only.is_empty() {
        None
    } else {
        Some(host_only.to_string())
    }
}

/// Computes the allowed WebSocket Origin hostnames for an incoming upgrade request.
pub fn allowed_ws_hosts(
    host_header: Option<&str>,
    client_host: Option<&str>,
    x_forwarded_host: Option<&str>,
    configured_hosts: &[&str],
) -> HashSet<String> {
    let mut hosts = HashSet::new();
    if let Some(h) = normalize_host(host_header) {
        hosts.insert(h);
    }
    if is_loopback_ip(client_host) {
        if let Some(fwd) = normalize_host(x_forwarded_host) {
            hosts.insert(fwd);
        }
    }
    for cfg in configured_hosts {
        if let Some(norm) = normalize_host(Some(cfg)) {
            hosts.insert(norm);
        }
    }
    hosts
}

/// Validates a WebSocket `Origin` header matching `RemoteAuthManager.authenticate_websocket`.
pub fn verify_ws_origin(
    origin: Option<&str>,
    host_header: Option<&str>,
    client_host: Option<&str>,
    x_forwarded_host: Option<&str>,
    configured_hosts: &[&str],
) -> bool {
    let Some(raw_origin) = origin else {
        return true;
    };
    let stripped = raw_origin.trim();
    if stripped.is_empty() || stripped.eq_ignore_ascii_case("null") {
        return false;
    }
    let Ok(parsed) = Url::parse(stripped) else {
        return false;
    };
    let scheme = parsed.scheme().to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return false;
    }
    let Some(origin_host_raw) = parsed.host_str() else {
        return false;
    };
    let origin_host = origin_host_raw.to_ascii_lowercase();
    let allowed = allowed_ws_hosts(host_header, client_host, x_forwarded_host, configured_hosts);
    if allowed.contains(&origin_host) {
        return true;
    }
    is_loopback_ip(Some(&origin_host)) && allowed.iter().any(|h| is_loopback_ip(Some(h)))
}

#[derive(Debug, Clone)]
pub struct PairingTokenRecord {
    pub token: String,
    pub label: String,
    pub created_at_mono: Instant,
    pub expires_at_mono: Instant,
    pub expires_at_epoch: f64,
    pub used: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PairingError {
    RateLimited(String),
    Unauthorized(String),
    StoreError(String),
}

struct PairingInner {
    tokens: HashMap<String, PairingTokenRecord>,
    failed_attempts: HashMap<String, Vec<Instant>>,
}

/// Single-use pairing token manager + per-client brute-force rate limiter (`remote_auth.py`).
#[derive(Clone)]
pub struct PairingTokenManager {
    inner: Arc<Mutex<PairingInner>>,
}

impl Default for PairingTokenManager {
    fn default() -> Self {
        Self::new()
    }
}

impl PairingTokenManager {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(PairingInner {
                tokens: HashMap::new(),
                failed_attempts: HashMap::new(),
            })),
        }
    }

    fn prune_locked(inner: &mut PairingInner, now_mono: Instant) {
        inner
            .tokens
            .retain(|_, rec| !rec.used && rec.expires_at_mono > now_mono);
        let window = Duration::from_secs_f64(PAIR_RATE_LIMIT_WINDOW_SECONDS);
        inner.failed_attempts.retain(|_, stamps| {
            stamps.retain(|stamp| now_mono.duration_since(*stamp) < window);
            !stamps.is_empty()
        });
    }

    pub fn issue_pairing_token(&self, label: &str, ttl_seconds: f64) -> PairingTokenRecord {
        let now_mono = Instant::now();
        let now_epoch = now_epoch_f64();
        let mut raw = [0u8; 32];
        rand::rng().fill_bytes(&mut raw);
        let token = URL_SAFE_NO_PAD.encode(raw);
        let clean_label: String = {
            let trimmed = label.trim();
            if trimmed.is_empty() {
                "Paired device".to_string()
            } else {
                trimmed.chars().take(80).collect()
            }
        };
        let ttl = if ttl_seconds > 0.0 {
            ttl_seconds
        } else {
            PAIRING_TOKEN_TTL_SECONDS
        };
        let rec = PairingTokenRecord {
            token: token.clone(),
            label: clean_label,
            created_at_mono: now_mono,
            expires_at_mono: now_mono + Duration::from_secs_f64(ttl),
            expires_at_epoch: now_epoch + ttl,
            used: false,
        };
        let mut guard = self
            .inner
            .lock()
            .expect("PairingTokenManager mutex poisoned");
        Self::prune_locked(&mut guard, now_mono);
        guard.tokens.insert(token, rec.clone());
        rec
    }

    pub fn redeem_pairing_token(
        &self,
        token: &str,
        label: &str,
        rate_key: &str,
        user_agent: &str,
        store: &RemoteStore,
        signing_secret: &str,
    ) -> std::result::Result<(DeviceRecord, String, String), PairingError> {
        let now_mono = Instant::now();
        let cleaned = token.trim();
        let matched_label: String;
        {
            let mut guard = self
                .inner
                .lock()
                .expect("PairingTokenManager mutex poisoned");
            Self::prune_locked(&mut guard, now_mono);
            let failures = guard
                .failed_attempts
                .get(rate_key)
                .map(|v| v.len())
                .unwrap_or(0);
            if failures >= PAIR_RATE_LIMIT_MAX_ATTEMPTS {
                return Err(PairingError::RateLimited(
                    "Too many pairing attempts. Wait 60 seconds and generate a new token."
                        .to_string(),
                ));
            }
            let mut found_key: Option<String> = None;
            for candidate_key in guard.tokens.keys() {
                if candidate_key.len() == cleaned.len()
                    && candidate_key.as_bytes().ct_eq(cleaned.as_bytes()).into()
                {
                    found_key = Some(candidate_key.clone());
                    break;
                }
            }
            let matched = found_key.as_ref().and_then(|k| guard.tokens.get(k));
            if cleaned.is_empty() || matched.is_none_or(|m| m.used || m.expires_at_mono <= now_mono)
            {
                guard
                    .failed_attempts
                    .entry(rate_key.to_string())
                    .or_default()
                    .push(now_mono);
                return Err(PairingError::Unauthorized(
                    "Invalid or expired pairing token".to_string(),
                ));
            }
            let key = found_key.expect("matched key exists");
            let rec = guard.tokens.remove(&key).expect("matched record exists");
            matched_label = rec.label;
        }

        let device_id = random_hex(16);
        let device_label: String = {
            let trimmed = label.trim();
            if trimmed.is_empty() {
                matched_label
            } else {
                trimmed.chars().take(80).collect()
            }
        };
        let ua: String = user_agent.chars().take(240).collect();
        let device = store
            .register_device(&device_id, &device_label, &ua, rate_key)
            .map_err(|e| PairingError::StoreError(e.to_string()))?;
        let session_cookie = sign_device_token(signing_secret, &device_id, now_epoch_f64() as i64);
        let mut csrf_raw = [0u8; 24];
        rand::rng().fill_bytes(&mut csrf_raw);
        let csrf_token = URL_SAFE_NO_PAD.encode(csrf_raw);
        Ok((device, session_cookie, csrf_token))
    }
}

// ------------------------------------------------------- sidecar & runtime

/// Sidecar entry persisted in `rc_runtime.json` (fields sorted alphabetically to match Python `sort_keys=True`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RcRuntimeEntry {
    #[serde(default)]
    pub creation_token: Option<String>,
    pub cwd: String,
    #[serde(default = "default_driver_tier")]
    pub driver_tier: String,
    pub harness: String,
    #[serde(default = "default_loopback_host")]
    pub host: String,
    #[serde(default)]
    pub model: String,
    #[serde(default = "default_origin")]
    pub origin: String,
    #[serde(default = "default_permission_mode")]
    pub permission_mode: String,
    #[serde(default)]
    pub pid: Option<u32>,
    pub port: u16,
    pub secret: String,
    pub session_id: String,
    #[serde(default)]
    pub sidecar_creation_token: Option<String>,
    #[serde(default)]
    pub sidecar_pid: Option<u32>,
    #[serde(default)]
    pub started_at: f64,
    #[serde(default)]
    pub title: String,
}

fn default_driver_tier() -> String {
    "tier_3_pty".to_string()
}

fn default_loopback_host() -> String {
    "127.0.0.1".to_string()
}

fn default_origin() -> String {
    "rc_server".to_string()
}

fn default_permission_mode() -> String {
    "ask".to_string()
}

fn check_pid_with_optional_token(pid: u32, expected_token: Option<&str>) -> bool {
    if pid == 0 || !process_is_alive(pid) {
        return false;
    }
    if let Some(expected) = expected_token.filter(|t| !t.is_empty()) {
        if let Some(actual) = creation_token(pid) {
            return actual == expected;
        }
    }
    true
}

/// Checks whether a sidecar runtime entry's sidecar PID (and optional child PID + creation tokens) are alive.
pub fn sidecar_entry_is_alive(entry: &RcRuntimeEntry) -> bool {
    let Some(sidecar_pid) = entry.sidecar_pid else {
        return false;
    };
    if !check_pid_with_optional_token(sidecar_pid, entry.sidecar_creation_token.as_deref()) {
        return false;
    }
    if let Some(child_pid) = entry.pid {
        if !check_pid_with_optional_token(child_pid, entry.creation_token.as_deref()) {
            return false;
        }
    }
    true
}

struct RuntimeFileLockGuard {
    lock_path: PathBuf,
    acquired: bool,
}

impl Drop for RuntimeFileLockGuard {
    fn drop(&mut self) {
        if self.acquired {
            let _ = fs::remove_file(&self.lock_path);
        }
    }
}

fn acquire_runtime_file_lock(runtime_path: &Path) -> RuntimeFileLockGuard {
    if let Some(parent) = runtime_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let file_name = runtime_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("rc_runtime.json");
    let lock_path = runtime_path.with_file_name(format!("{file_name}.lock"));
    let deadline = Instant::now() + Duration::from_secs(3);
    let mut acquired = false;
    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(_) => {
                acquired = true;
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                if let Ok(meta) = fs::metadata(&lock_path) {
                    if let Ok(modified) = meta.modified() {
                        if let Ok(age) = std::time::SystemTime::now().duration_since(modified) {
                            if age > Duration::from_secs(15) {
                                let _ = fs::remove_file(&lock_path);
                                continue;
                            }
                        }
                    }
                }
                if Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(15));
            }
            Err(_) => break,
        }
    }
    RuntimeFileLockGuard {
        lock_path,
        acquired,
    }
}

fn read_raw_runtime_map(path: &Path) -> BTreeMap<String, RcRuntimeEntry> {
    if !path.is_file() {
        return BTreeMap::new();
    }
    let Ok(raw_text) = fs::read_to_string(path) else {
        return BTreeMap::new();
    };
    let Ok(parsed) = serde_json::from_str::<Value>(&raw_text) else {
        return BTreeMap::new();
    };
    let Some(sidecars) = parsed.get("sidecars").and_then(Value::as_object) else {
        return BTreeMap::new();
    };
    let mut out = BTreeMap::new();
    for (sid, val) in sidecars {
        if let Ok(entry) = serde_json::from_value::<RcRuntimeEntry>(val.clone()) {
            out.insert(sid.clone(), entry);
        }
    }
    out
}

fn write_raw_runtime_map(path: &Path, sidecars: &BTreeMap<String, RcRuntimeEntry>) -> Result<()> {
    let payload = format!(
        "{}\n",
        serde_json::to_string_pretty(&json!({ "sidecars": sidecars }))?
    );
    atomic_write_text(path, &payload, true)
}

/// Reads `rc_runtime.json`, optionally pruning entries whose PIDs/creation tokens are dead.
pub fn read_rc_runtime(path: &Path, prune_stale: bool) -> Result<BTreeMap<String, RcRuntimeEntry>> {
    let _lock = acquire_runtime_file_lock(path);
    let entries = read_raw_runtime_map(path);
    if !prune_stale || entries.is_empty() {
        return Ok(entries);
    }
    let total = entries.len();
    let alive: BTreeMap<String, RcRuntimeEntry> = entries
        .into_iter()
        .filter(|(_sid, entry)| sidecar_entry_is_alive(entry))
        .collect();
    if alive.len() != total {
        write_raw_runtime_map(path, &alive)?;
    }
    Ok(alive)
}

/// Inserts or updates a sidecar entry in `rc_runtime.json` (owner-only, atomic).
pub fn upsert_rc_runtime_entry(path: &Path, entry: &RcRuntimeEntry) -> Result<()> {
    if entry.session_id.trim().is_empty() {
        bail!("session_id is required in rc_runtime entry");
    }
    let _lock = acquire_runtime_file_lock(path);
    let entries = read_raw_runtime_map(path);
    let mut alive: BTreeMap<String, RcRuntimeEntry> = entries
        .into_iter()
        .filter(|(_sid, rec)| sidecar_entry_is_alive(rec))
        .collect();
    alive.insert(entry.session_id.clone(), entry.clone());
    write_raw_runtime_map(path, &alive)
}

/// Removes `session_id` from `rc_runtime.json` if present.
pub fn remove_rc_runtime_entry(path: &Path, session_id: &str) -> Result<bool> {
    let _lock = acquire_runtime_file_lock(path);
    let mut entries = read_raw_runtime_map(path);
    if entries.remove(session_id).is_none() {
        return Ok(false);
    }
    write_raw_runtime_map(path, &entries)?;
    Ok(true)
}

/// Verifies a sidecar TCP auth frame in constant time (`SidecarServer._verify_auth`).
pub fn verify_sidecar_auth(msg: &Value, expected_secret: &str) -> bool {
    if expected_secret.is_empty() {
        return false;
    }
    let Some(obj) = msg.as_object() else {
        return false;
    };
    if obj.get("type").and_then(Value::as_str) != Some("auth") {
        return false;
    }
    let Some(provided) = obj.get("secret").and_then(Value::as_str) else {
        return false;
    };
    if provided.is_empty() || provided.len() != expected_secret.len() {
        return false;
    }
    provided.as_bytes().ct_eq(expected_secret.as_bytes()).into()
}

// ----------------------------------------------------------------- tunnels

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TunnelMode {
    Off,
    TailscaleServe,
    TailscaleLocal,
    Cloudflare,
}

impl TunnelMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "tailscale_serve" => Ok(Self::TailscaleServe),
            "tailscale_local" => Ok(Self::TailscaleLocal),
            "cloudflare" => Ok(Self::Cloudflare),
            other => bail!("Unsupported tunnel mode: {other:?}"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::TailscaleServe => "tailscale_serve",
            Self::TailscaleLocal => "tailscale_local",
            Self::Cloudflare => "cloudflare",
        }
    }
}

/// Normalizes a hostname or URL and ensures it ends with `suffix` (default `"/rc"`).
pub fn normalize_public_url(raw: &str, suffix: &str) -> String {
    let text = raw.trim().trim_end_matches('/');
    if text.is_empty() {
        return String::new();
    }
    let mut url = if text.contains("://") {
        text.to_string()
    } else {
        format!("https://{text}")
    };
    if !suffix.is_empty() && !url.ends_with(suffix) {
        url.push_str(suffix);
    }
    url
}

/// Extracts a `https://<slug>.trycloudflare.com` quick-tunnel URL from a `cloudflared` stderr line.
pub fn extract_quick_tunnel_url(line: &str) -> Option<String> {
    let re = Regex::new(r"(?i)https://[a-z0-9-]+\.trycloudflare\.com").expect("valid regex");
    re.find(line).map(|m| m.as_str().to_string())
}

/// Parsed Tailscale inspection report matching `TunnelManager._probe_tailscale`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TailscaleInspectResult {
    pub installed: bool,
    pub binary_path: String,
    pub running: bool,
    pub backend_state: String,
    pub hostname: String,
    pub dns_name: String,
    pub tailscale_ips: Vec<String>,
    pub local_url: String,
    pub serve_url: String,
    pub serve_active: bool,
    pub bind_warning: String,
    pub error: String,
}

/// Parses `tailscale status --json` output into `TailscaleInspectResult`.
pub fn parse_tailscale_status_json(
    raw_json: &str,
    binary_path: &str,
    port: u16,
    bind_host: &str,
    override_host: &str,
    serve_active: bool,
) -> TailscaleInspectResult {
    let mut result = TailscaleInspectResult {
        installed: true,
        binary_path: binary_path.to_string(),
        running: false,
        backend_state: String::new(),
        hostname: String::new(),
        dns_name: String::new(),
        tailscale_ips: Vec::new(),
        local_url: String::new(),
        serve_url: String::new(),
        serve_active,
        bind_warning: String::new(),
        error: String::new(),
    };
    let Ok(data) = serde_json::from_str::<Value>(raw_json) else {
        result.error = "tailscale status returned invalid JSON".to_string();
        return result;
    };
    let backend = data
        .get("BackendState")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let self_info = data.get("Self").and_then(Value::as_object);
    let dns_name = self_info
        .and_then(|s| s.get("DNSName"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim_end_matches('.')
        .to_string();
    let hostname = self_info
        .and_then(|s| s.get("HostName"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let ips_raw = data
        .get("TailscaleIPs")
        .and_then(Value::as_array)
        .or_else(|| {
            self_info
                .and_then(|s| s.get("TailscaleIPs"))
                .and_then(Value::as_array)
        });
    let ips: Vec<String> = ips_raw
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default();
    let ipv4 = ips
        .iter()
        .find(|ip| ip.contains('.'))
        .or_else(|| ips.first())
        .cloned()
        .unwrap_or_default();

    result.running = backend.eq_ignore_ascii_case("running");
    result.backend_state = backend;
    result.hostname = hostname;
    result.dns_name = dns_name.clone();
    result.tailscale_ips = ips;

    let clean_override = override_host.trim().trim_end_matches('.');
    let effective_host = if clean_override.is_empty() {
        dns_name.as_str()
    } else {
        clean_override
    };
    if !effective_host.is_empty() {
        result.serve_url = normalize_public_url(effective_host, "/rc");
    }
    if !ipv4.is_empty() {
        let host_part = if ipv4.contains(':') {
            format!("[{ipv4}]")
        } else {
            ipv4
        };
        result.local_url = format!("http://{host_part}:{port}/rc");
    }
    if matches!(
        bind_host.trim(),
        "127.0.0.1" | "localhost" | "::1" | "[::1]"
    ) {
        result.bind_warning = "HOST is loopback-only: tailscale_serve proxies 127.0.0.1 safely, \
whereas direct Tailnet IP access (tailscale_local) requires HOST=0.0.0.0."
            .to_string();
    }
    result
}

/// Resolves a CLI binary on PATH (or explicit path).
pub fn resolve_binary_on_path(
    configured: &str,
    default_name: &str,
    win_fallback: Option<&str>,
) -> Option<PathBuf> {
    let explicit = configured.trim();
    if !explicit.is_empty() {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
        return find_in_path(explicit);
    }
    if let Some(found) = find_in_path(default_name) {
        return Some(found);
    }
    if cfg!(windows) {
        if let Some(fallback) = win_fallback {
            let p = PathBuf::from(fallback);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn find_in_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand);
        }
        if cfg!(windows) {
            for ext in [".exe", ".cmd", ".bat"] {
                let with_ext = dir.join(format!("{name}{ext}"));
                if with_ext.is_file() {
                    return Some(with_ext);
                }
            }
        }
    }
    None
}

// --------------------------------------------------- Hub & WebSocket codecs

/// Inbound WebSocket JSON commands on `/rc/ws/sessions/{session_id}`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WsEventClientCmd {
    Ping,
    Message {
        text: String,
    },
    Interrupt,
    Approve {
        approval_id: String,
        #[serde(default = "default_deny")]
        decision: String,
        #[serde(default)]
        updated_input: Option<Value>,
        #[serde(default)]
        answers: Option<Value>,
        #[serde(default)]
        message: String,
    },
}

fn default_deny() -> String {
    "deny".to_string()
}

/// Inbound WebSocket text frames on `/rc/ws/sessions/{session_id}/pty`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WsPtyInput {
    Resize { cols: u16, rows: u16 },
    Bytes(Vec<u8>),
}

/// Decodes a WebSocket text frame on `/rc/ws/sessions/{session_id}/pty` matching `remote_routes.py`.
pub fn decode_ws_pty_text(raw_text: &str) -> Option<WsPtyInput> {
    if raw_text.is_empty() {
        return None;
    }
    if raw_text.starts_with('{') {
        if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(raw_text) {
            match obj.get("type").and_then(Value::as_str) {
                Some("resize") => {
                    let cols = obj
                        .get("cols")
                        .and_then(Value::as_u64)
                        .filter(|&n| n > 0)
                        .unwrap_or(120)
                        .min(u16::MAX as u64) as u16;
                    let rows = obj
                        .get("rows")
                        .and_then(Value::as_u64)
                        .filter(|&n| n > 0)
                        .unwrap_or(36)
                        .min(u16::MAX as u64) as u16;
                    return Some(WsPtyInput::Resize { cols, rows });
                }
                Some("input") => {
                    if let Some(data) = obj.get("data").and_then(Value::as_str) {
                        return Some(WsPtyInput::Bytes(data.as_bytes().to_vec()));
                    }
                }
                _ => {}
            }
        }
    }
    Some(WsPtyInput::Bytes(raw_text.as_bytes().to_vec()))
}

/// Core Remote Hub coordinating `RemoteStore`, event broadcasting/replay, PTY bridges, and device auth.
pub struct RemoteHub {
    pub store: RemoteStore,
    pub enabled: bool,
    pub signing_secret: String,
    pub pairing: PairingTokenManager,
    pub configured_ws_hosts: Vec<String>,
    event_channels: Mutex<HashMap<String, broadcast::Sender<EventRecord>>>,
    pty_sessions: Mutex<HashMap<String, Arc<PtyBridge>>>,
}

impl RemoteHub {
    pub fn new(
        store: RemoteStore,
        configured_secret: &str,
        enabled: bool,
        configured_ws_hosts: Vec<String>,
    ) -> Result<Self> {
        let signing_secret = store.get_or_create_signing_secret(configured_secret)?;
        Ok(Self {
            store,
            enabled,
            signing_secret,
            pairing: PairingTokenManager::new(),
            configured_ws_hosts,
            event_channels: Mutex::new(HashMap::new()),
            pty_sessions: Mutex::new(HashMap::new()),
        })
    }

    pub fn emit_event(&self, session_id: &str, kind: &str, payload: &Value) -> Result<EventRecord> {
        let ev = self.store.append_event(session_id, kind, payload)?;
        let tx = {
            let guard = self.event_channels.lock().expect("event_channels poisoned");
            guard.get(session_id).cloned()
        };
        if let Some(sender) = tx {
            let _ = sender.send(ev.clone());
        }
        Ok(ev)
    }

    /// Replays events with `seq > since_seq` from SQLite and returns a live broadcast receiver
    /// plus `last_seq` for deduplication (`RemoteRuntimeHub.subscribe_events`).
    pub fn subscribe_events(
        &self,
        session_id: &str,
        since_seq: i64,
    ) -> Result<(Vec<EventRecord>, i64, broadcast::Receiver<EventRecord>)> {
        if self.store.get_session(session_id)?.is_none() {
            bail!("Session {session_id:?} not found");
        }
        let rx = {
            let mut guard = self.event_channels.lock().expect("event_channels poisoned");
            let tx = guard.entry(session_id.to_string()).or_insert_with(|| {
                let (tx, _rx) = broadcast::channel(1024);
                tx
            });
            tx.subscribe()
        };
        let mut last_seq = since_seq.max(0);
        let backlog = self.store.list_events(session_id, last_seq, 1000)?;
        for ev in &backlog {
            if ev.seq > last_seq {
                last_seq = ev.seq;
            }
        }
        Ok((backlog, last_seq, rx))
    }

    pub fn attach_pty(&self, session_id: &str, pty: Arc<PtyBridge>) {
        let mut guard = self.pty_sessions.lock().expect("pty_sessions poisoned");
        guard.insert(session_id.to_string(), pty);
    }

    pub fn get_pty(&self, session_id: &str) -> Option<Arc<PtyBridge>> {
        let guard = self.pty_sessions.lock().expect("pty_sessions poisoned");
        guard.get(session_id).cloned()
    }

    pub fn authenticate_ws_headers(
        &self,
        headers: &HeaderMap,
        client_host: Option<&str>,
    ) -> Option<String> {
        if !self.enabled {
            return None;
        }
        let origin = headers.get("origin").and_then(|v| v.to_str().ok());
        let host = headers.get("host").and_then(|v| v.to_str().ok());
        let xfh = headers
            .get("x-forwarded-host")
            .and_then(|v| v.to_str().ok());
        let extra_refs: Vec<&str> = self
            .configured_ws_hosts
            .iter()
            .map(String::as_str)
            .collect();
        if !verify_ws_origin(origin, host, client_host, xfh, &extra_refs) {
            return None;
        }
        let cookie_hdr = headers.get("cookie").and_then(|v| v.to_str().ok())?;
        let token = extract_cookie(cookie_hdr, RC_SESSION_COOKIE)?;
        let device_id = verify_device_token(&self.signing_secret, token)?;
        if !self.store.is_device_active(&device_id) {
            return None;
        }
        Some(device_id)
    }
}

fn peer_ip_string(connect_info: Option<&Extension<ConnectInfo<SocketAddr>>>) -> Option<String> {
    connect_info.map(|Extension(ConnectInfo(addr))| addr.ip().to_string())
}

fn extract_cookie<'a>(cookie_header: &'a str, name: &str) -> Option<&'a str> {
    for part in cookie_header.split(';') {
        let trimmed = part.trim();
        if let Some((k, v)) = trimmed.split_once('=') {
            if k.trim() == name {
                return Some(v.trim());
            }
        }
    }
    None
}

#[derive(Deserialize)]
pub struct WsEventsQuery {
    #[serde(default)]
    pub since_seq: i64,
}

/// Builds an Axum router serving `/rc/ws/sessions/{session_id}` and `/rc/ws/sessions/{session_id}/pty`.
pub fn remote_ws_router(hub: Arc<RemoteHub>) -> Router {
    Router::new()
        .route(
            "/rc/ws/sessions/{session_id}",
            get(ws_session_events_handler),
        )
        .route(
            "/rc/ws/sessions/{session_id}/pty",
            get(ws_session_pty_handler),
        )
        .with_state(hub)
}

async fn ws_session_events_handler(
    ws: WebSocketUpgrade,
    AxumPath(session_id): AxumPath<String>,
    Query(query): Query<WsEventsQuery>,
    headers: HeaderMap,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    State(hub): State<Arc<RemoteHub>>,
) -> impl IntoResponse {
    let client_ip = peer_ip_string(connect_info.as_ref());
    if hub
        .authenticate_ws_headers(&headers, client_ip.as_deref())
        .is_none()
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let Ok((backlog, mut last_seq, mut rx)) = hub.subscribe_events(&session_id, query.since_seq)
    else {
        return StatusCode::NOT_FOUND.into_response();
    };
    ws.on_upgrade(move |socket: WebSocket| async move {
        let (mut sender, mut receiver) = socket.split();
        for ev in backlog {
            let Ok(text) = serde_json::to_string(&ev) else {
                continue;
            };
            if sender.send(Message::Text(text.into())).await.is_err() {
                return;
            }
        }
        loop {
            tokio::select! {
                recv_ev = rx.recv() => {
                    match recv_ev {
                        Ok(ev) => {
                            if ev.seq <= last_seq {
                                continue;
                            }
                            last_seq = ev.seq;
                            if let Ok(text) = serde_json::to_string(&ev) {
                                if sender.send(Message::Text(text.into())).await.is_err() {
                                    break;
                                }
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(broadcast::error::RecvError::Closed) => break,
                    }
                }
                incoming = receiver.next() => {
                    match incoming {
                        Some(Ok(Message::Text(raw))) => {
                            if let Ok(cmd) = serde_json::from_str::<WsEventClientCmd>(&raw) {
                                match cmd {
                                    WsEventClientCmd::Ping => {
                                        if sender.send(Message::Text(r#"{"kind":"pong"}"#.into())).await.is_err() {
                                            break;
                                        }
                                    }
                                    WsEventClientCmd::Message { text } => {
                                        if let Some(pty) = hub.get_pty(&session_id) {
                                            let line = format!("{}\r", text.trim_end_matches(['\r', '\n']));
                                            let _ = pty.write(line.as_bytes()).await;
                                        }
                                    }
                                    WsEventClientCmd::Interrupt => {
                                        if let Some(pty) = hub.get_pty(&session_id) {
                                            let _ = pty.send_signal("SIGINT").await;
                                        }
                                    }
                                    WsEventClientCmd::Approve {
                                        approval_id,
                                        decision,
                                        updated_input,
                                        answers,
                                        message,
                                    } => {
                                        let is_pending = hub
                                            .store
                                            .list_pending_approvals(&session_id)
                                            .is_ok_and(|pending| {
                                                pending.iter().any(|row| row.id == approval_id)
                                            });
                                        if is_pending {
                                            let status = if matches!(
                                                decision.as_str(),
                                                "allow" | "allow_once" | "allow_always"
                                            ) {
                                                "approved"
                                            } else {
                                                "denied"
                                            };
                                            if hub
                                                .store
                                                .resolve_approval(&approval_id, status, &decision)
                                                .is_ok()
                                            {
                                                let _ = hub.emit_event(
                                                    &session_id,
                                                    "approval.resolved",
                                                    &json!({
                                                        "id": approval_id,
                                                        "status": status,
                                                        "decision": decision,
                                                        "updated_input": updated_input,
                                                        "answers": answers,
                                                        "message": message,
                                                    }),
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Some(Ok(Message::Close(_))) | None => break,
                        _ => {}
                    }
                }
            }
        }
    })
}

async fn ws_session_pty_handler(
    ws: WebSocketUpgrade,
    AxumPath(session_id): AxumPath<String>,
    headers: HeaderMap,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    State(hub): State<Arc<RemoteHub>>,
) -> impl IntoResponse {
    let client_ip = peer_ip_string(connect_info.as_ref());
    if hub
        .authenticate_ws_headers(&headers, client_ip.as_deref())
        .is_none()
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    let Some(pty) = hub.get_pty(&session_id) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let (initial, closed, mut rx) = pty.subscribe();
    ws.on_upgrade(move |socket: WebSocket| async move {
        let (mut sender, mut receiver) = socket.split();
        if !initial.is_empty()
            && sender
                .send(Message::Binary(Bytes::from(initial)))
                .await
                .is_err()
        {
            return;
        }
        if closed {
            return;
        }
        loop {
            tokio::select! {
                ev = rx.recv() => {
                    match ev {
                        Ok(PtyOutputEvent::Data(chunk)) => {
                            if sender.send(Message::Binary(Bytes::from(chunk))).await.is_err() {
                                break;
                            }
                        }
                        Ok(PtyOutputEvent::Exited(_)) => break,
                        Err(broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(broadcast::error::RecvError::Closed) => break,
                    }
                }
                incoming = receiver.next() => {
                    match incoming {
                        Some(Ok(Message::Binary(data))) => {
                            let _ = pty.write(&data).await;
                        }
                        Some(Ok(Message::Text(text))) => {
                            if let Some(parsed) = decode_ws_pty_text(&text) {
                                match parsed {
                                    WsPtyInput::Resize { cols, rows } => {
                                        let _ = pty.resize(cols, rows).await;
                                    }
                                    WsPtyInput::Bytes(bytes) => {
                                        let _ = pty.write(&bytes).await;
                                    }
                                }
                            }
                        }
                        Some(Ok(Message::Close(_))) | None => break,
                        _ => {}
                    }
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ws_origin_and_pairing_rate_limit_work() {
        assert!(verify_ws_origin(
            Some("http://127.0.0.1:8082"),
            Some("127.0.0.1:8082"),
            Some("127.0.0.1"),
            None,
            &[],
        ));
        assert!(!verify_ws_origin(
            Some("https://evil.example"),
            Some("127.0.0.1:8082"),
            Some("127.0.0.1"),
            None,
            &[],
        ));
        assert!(!verify_ws_origin(
            Some("null"),
            Some("127.0.0.1:8082"),
            Some("127.0.0.1"),
            None,
            &[],
        ));

        let dir = std::env::temp_dir().join(format!("mcc-remote-hub-{}", random_hex(6)));
        fs::create_dir_all(&dir).unwrap();
        let store = RemoteStore::open_in_config_dir(&dir).unwrap();
        let secret = store.get_or_create_signing_secret("").unwrap();
        let mgr = PairingTokenManager::new();
        let rec = mgr.issue_pairing_token("Pixel 9", 60.0);
        let (_dev, _cookie, _csrf) = mgr
            .redeem_pairing_token(
                &rec.token,
                "My Phone",
                "ip:127.0.0.1",
                "UA",
                &store,
                &secret,
            )
            .unwrap();
        assert!(matches!(
            mgr.redeem_pairing_token(&rec.token, "", "ip:127.0.0.1", "UA", &store, &secret),
            Err(PairingError::Unauthorized(_))
        ));
        for _ in 0..7 {
            let _ = mgr.redeem_pairing_token("bad", "", "ip:127.0.0.1", "UA", &store, &secret);
        }
        assert!(matches!(
            mgr.redeem_pairing_token("bad", "", "ip:127.0.0.1", "UA", &store, &secret),
            Err(PairingError::RateLimited(_))
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tunnel_and_sidecar_validation_match_python() {
        assert_eq!(
            normalize_public_url("box.ts.net/", "/rc"),
            "https://box.ts.net/rc"
        );
        assert_eq!(
            extract_quick_tunnel_url("INF +https://demo-unit.trycloudflare.com ok").as_deref(),
            Some("https://demo-unit.trycloudflare.com")
        );
        let parsed = parse_tailscale_status_json(
            r#"{"BackendState":"Running","Self":{"HostName":"box","DNSName":"box.ts.net."},"TailscaleIPs":["100.64.1.2"]}"#,
            "/usr/bin/tailscale",
            18567,
            "127.0.0.1",
            "",
            false,
        );
        assert!(parsed.running);
        assert_eq!(parsed.serve_url, "https://box.ts.net/rc");
        assert_eq!(parsed.local_url, "http://100.64.1.2:18567/rc");
        assert!(parsed.bind_warning.contains("127.0.0.1"));

        assert!(verify_sidecar_auth(
            &json!({"type": "auth", "secret": "abc123"}),
            "abc123"
        ));
        assert!(!verify_sidecar_auth(
            &json!({"type": "auth", "secret": "wrong"}),
            "abc123"
        ));
    }

    #[test]
    fn sidecar_runtime_prunes_dead_and_keeps_live_with_creation_token() {
        let dir = std::env::temp_dir().join(format!("mcc-remote-sidecar-{}", random_hex(6)));
        fs::create_dir_all(&dir).unwrap();
        let rt_path = dir.join(RC_RUNTIME_FILENAME);
        let my_pid = std::process::id();
        let my_tok = creation_token(my_pid);

        upsert_rc_runtime_entry(
            &rt_path,
            &RcRuntimeEntry {
                creation_token: my_tok.clone(),
                cwd: dir.to_string_lossy().into_owned(),
                driver_tier: "tier_3_pty".to_string(),
                harness: "claude".to_string(),
                host: "127.0.0.1".to_string(),
                model: String::new(),
                origin: "rc_server".to_string(),
                permission_mode: "ask".to_string(),
                pid: Some(my_pid),
                port: 49998,
                secret: "live-secret-0123456789".to_string(),
                session_id: "rc_live".to_string(),
                sidecar_creation_token: my_tok,
                sidecar_pid: Some(my_pid),
                started_at: now_epoch_f64(),
                title: "live".to_string(),
            },
        )
        .unwrap();

        upsert_rc_runtime_entry(
            &rt_path,
            &RcRuntimeEntry {
                creation_token: None,
                cwd: dir.to_string_lossy().into_owned(),
                driver_tier: "tier_3_pty".to_string(),
                harness: "claude".to_string(),
                host: "127.0.0.1".to_string(),
                model: String::new(),
                origin: "rc_server".to_string(),
                permission_mode: "ask".to_string(),
                pid: Some(99_999_998),
                port: 49999,
                secret: "stale-secret-0123456789".to_string(),
                session_id: "rc_stale".to_string(),
                sidecar_creation_token: None,
                sidecar_pid: Some(99_999_999),
                started_at: now_epoch_f64(),
                title: "stale".to_string(),
            },
        )
        .unwrap();

        let pruned = read_rc_runtime(&rt_path, true).unwrap();
        assert!(pruned.contains_key("rc_live"));
        assert!(!pruned.contains_key("rc_stale"));
        assert!(remove_rc_runtime_entry(&rt_path, "rc_live").unwrap());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ws_pty_zero_resize_defaults_and_non_loopback_xfh_rejected() {
        assert_eq!(
            decode_ws_pty_text(r#"{"type":"resize","cols":0,"rows":0}"#),
            Some(WsPtyInput::Resize {
                cols: 120,
                rows: 36
            })
        );
        // Remote client cannot spoof Origin via X-Forwarded-Host when peer IP is non-loopback.
        assert!(!verify_ws_origin(
            Some("https://evil.example"),
            Some("127.0.0.1:8082"),
            Some("203.0.113.50"),
            Some("evil.example"),
            &[],
        ));
        assert!(verify_ws_origin(
            Some("https://tunnel.example"),
            Some("127.0.0.1:8082"),
            Some("127.0.0.1"),
            Some("tunnel.example"),
            &[],
        ));
    }
}

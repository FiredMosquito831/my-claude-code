//! Persistent SQLite WAL session/event store and atomic device/secret persistence for `/rc`.
//!
//! Maintains 100% schema, column, and JSON file parity with
//! `my_claude_code.runtime.remote.store` so Python and Rust can read and write
//! the exact same `rc_sessions.db`, `rc_devices.json`, and `rc_session_secret.key`.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use hmac::{Hmac, Mac};
use mcc_core::owner_only::write_owner_only_bytes;
use mcc_sqlite::rusqlite::{self, Connection, OptionalExtension, ToSql, params};
use rand::Rng;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::Sha256;
use subtle::ConstantTimeEq;

type HmacSha256 = Hmac<Sha256>;

pub const RC_SESSIONS_DB_FILENAME: &str = "rc_sessions.db";
pub const RC_DEVICES_FILENAME: &str = "rc_devices.json";
pub const RC_SESSION_SECRET_FILENAME: &str = "rc_session_secret.key";

const ALLOWED_SESSION_UPDATE_FIELDS: &[&str] = &[
    "driver_tier",
    "title",
    "cwd",
    "worktree_path",
    "branch_name",
    "permission_mode",
    "status",
    "model",
    "reasoning_effort",
    "provider_id",
    "external_session_id",
    "server_url",
    "attach_hint",
    "origin",
    "pid",
    "sidecar_pid",
    "updated_at",
    "last_error",
];

/// Returns current Unix epoch seconds as `f64`.
pub fn now_epoch_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Generates `n_bytes` of cryptographic randomness as a lowercase hex string.
pub fn random_hex(n_bytes: usize) -> String {
    let mut bytes = vec![0u8; n_bytes];
    rand::rng().fill_bytes(&mut bytes);
    bytes_to_hex(&bytes)
}

/// Encodes raw bytes as lowercase hex.
pub fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0f)] as char);
    }
    out
}

/// Atomically writes UTF-8 text to `path`, enforcing owner-only permissions when `private` is true.
pub fn atomic_write_text(path: &Path, text: &str, private: bool) -> Result<()> {
    if private {
        write_owner_only_bytes(path, text.as_bytes())
            .with_context(|| format!("writing private file {}", path.display()))?;
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let staged_name = format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("file"),
        random_hex(4)
    );
    let staged = path.with_file_name(staged_name);
    if let Err(err) = fs::write(&staged, text.as_bytes()) {
        let _ = fs::remove_file(&staged);
        return Err(err.into());
    }
    if let Err(err) = fs::rename(&staged, path) {
        let _ = fs::remove_file(&staged);
        return Err(err.into());
    }
    Ok(())
}

/// Row shape in `rc_sessions`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionRecord {
    pub id: String,
    pub harness: String,
    pub driver_tier: String,
    pub title: String,
    pub cwd: String,
    #[serde(default)]
    pub worktree_path: String,
    #[serde(default)]
    pub branch_name: String,
    pub permission_mode: String,
    pub status: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub reasoning_effort: String,
    #[serde(default)]
    pub provider_id: String,
    #[serde(default)]
    pub external_session_id: String,
    #[serde(default)]
    pub server_url: String,
    #[serde(default)]
    pub attach_hint: String,
    #[serde(default)]
    pub origin: String,
    #[serde(default)]
    pub pid: Option<i64>,
    #[serde(default)]
    pub sidecar_pid: Option<i64>,
    pub created_at: f64,
    pub updated_at: f64,
    #[serde(default)]
    pub last_error: String,
}

/// Event row returned by `append_event` / `list_events`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EventRecord {
    pub seq: i64,
    pub session_id: String,
    pub ts: f64,
    pub kind: String,
    pub payload: Value,
}

/// Approval row returned by `create_approval`, `resolve_approval`, and `list_pending_approvals`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApprovalRecord {
    pub id: String,
    pub session_id: String,
    pub tool_name: String,
    pub tool_use_id: String,
    pub input: Value,
    pub status: String,
    pub decision: String,
    pub created_at: f64,
    pub resolved_at: Option<f64>,
}

/// Web Push subscription row stored in `rc_push_subscriptions`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PushSubscriptionRecord {
    pub endpoint: String,
    pub p256dh: String,
    pub auth: String,
    pub device_id: String,
    pub created_at: f64,
    pub updated_at: f64,
}

/// Paired device entry persisted in `rc_devices.json` (fields sorted alphabetically to match Python `sort_keys=True`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceRecord {
    pub created_at: f64,
    pub device_id: String,
    pub ip: String,
    pub label: String,
    pub last_seen_at: f64,
    pub revoked: bool,
    pub revoked_at: Option<f64>,
    pub user_agent: String,
}

/// Signs a device cookie token `{device_id}.{issued_at}.{hmac_hex}` matching `remote_auth._sign_device_token`.
pub fn sign_device_token(secret: &str, device_id: &str, issued_at: i64) -> String {
    let payload = format!("{device_id}.{issued_at}");
    let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).expect("HMAC accepts any key size");
    mac.update(payload.as_bytes());
    let digest = bytes_to_hex(&mac.finalize().into_bytes());
    format!("{device_id}.{issued_at}.{digest}")
}

/// Verifies a signed device cookie token and returns `Some(device_id)` when valid.
pub fn verify_device_token(secret: &str, raw: &str) -> Option<String> {
    let mut parts = raw.split('.');
    let device_id = parts.next()?;
    let issued_raw = parts.next()?;
    let sig = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    if device_id.is_empty()
        || issued_raw.is_empty()
        || !issued_raw.bytes().all(|b| b.is_ascii_digit())
        || sig.is_empty()
    {
        return None;
    }
    let payload = format!("{device_id}.{issued_raw}");
    let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).ok()?;
    mac.update(payload.as_bytes());
    let expected = bytes_to_hex(&mac.finalize().into_bytes());
    if expected.len() != sig.len() {
        return None;
    }
    if expected.as_bytes().ct_eq(sig.as_bytes()).into() {
        Some(device_id.to_string())
    } else {
        None
    }
}

struct StoreInner {
    conn: Connection,
    db_path: PathBuf,
    devices_path: PathBuf,
    secret_path: PathBuf,
}

/// Thread-safe SQLite WAL store + atomic JSON device/secret persistence for `/rc`.
#[derive(Clone)]
pub struct RemoteStore {
    inner: Arc<Mutex<StoreInner>>,
}

impl RemoteStore {
    /// Opens or initializes `rc_sessions.db` at `db_path`, placing `rc_devices.json` and
    /// `rc_session_secret.key` in the same parent directory.
    pub fn open(db_path: impl AsRef<Path>) -> Result<Self> {
        let db_path = db_path.as_ref().to_path_buf();
        let parent = db_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        fs::create_dir_all(&parent)?;
        let devices_path = parent.join(RC_DEVICES_FILENAME);
        let secret_path = parent.join(RC_SESSION_SECRET_FILENAME);
        Self::open_with_paths(db_path, devices_path, secret_path)
    }

    /// Opens or initializes the remote store inside a config directory (e.g. `MCC_CONFIG_DIR`).
    pub fn open_in_config_dir(config_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = config_dir.as_ref();
        fs::create_dir_all(dir)?;
        Self::open_with_paths(
            dir.join(RC_SESSIONS_DB_FILENAME),
            dir.join(RC_DEVICES_FILENAME),
            dir.join(RC_SESSION_SECRET_FILENAME),
        )
    }

    /// Opens or initializes with explicit paths for the DB, devices JSON, and signing secret file.
    pub fn open_with_paths(
        db_path: PathBuf,
        devices_path: PathBuf,
        secret_path: PathBuf,
    ) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let conn = Connection::open(&db_path)
            .with_context(|| format!("opening rc_sessions DB {}", db_path.display()))?;
        conn.busy_timeout(Duration::from_secs(10))?;
        conn.execute_batch(
            "
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=NORMAL;
            PRAGMA foreign_keys=ON;
            ",
        )?;
        init_schema(&conn)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(StoreInner {
                conn,
                db_path,
                devices_path,
                secret_path,
            })),
        })
    }

    pub fn db_path(&self) -> PathBuf {
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        guard.db_path.clone()
    }

    pub fn devices_path(&self) -> PathBuf {
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        guard.devices_path.clone()
    }

    pub fn secret_path(&self) -> PathBuf {
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        guard.secret_path.clone()
    }

    // -------------------------------------------------------------- sessions

    pub fn create_session(&self, record: &SessionRecord) -> Result<SessionRecord> {
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        guard.conn.execute(
            "
            INSERT INTO rc_sessions (
                id, harness, driver_tier, title, cwd, worktree_path,
                branch_name, permission_mode, status, model, reasoning_effort,
                provider_id, external_session_id, server_url, attach_hint,
                origin, pid, sidecar_pid, created_at, updated_at, last_error
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ",
            params![
                record.id,
                record.harness,
                record.driver_tier,
                record.title,
                record.cwd,
                record.worktree_path,
                record.branch_name,
                record.permission_mode,
                record.status,
                record.model,
                record.reasoning_effort,
                record.provider_id,
                record.external_session_id,
                record.server_url,
                record.attach_hint,
                record.origin,
                record.pid,
                record.sidecar_pid,
                record.created_at,
                record.updated_at,
                record.last_error,
            ],
        )?;
        fetch_session(&guard.conn, &record.id)?
            .ok_or_else(|| anyhow::anyhow!("inserted session missing: {}", record.id))
    }

    pub fn update_session_fields(
        &self,
        session_id: &str,
        fields: &Map<String, Value>,
    ) -> Result<Option<SessionRecord>> {
        if fields.is_empty() {
            return self.get_session(session_id);
        }
        let allowed: HashSet<&str> = ALLOWED_SESSION_UPDATE_FIELDS.iter().copied().collect();
        let mut assignments: Vec<String> = Vec::new();
        let mut values: Vec<rusqlite::types::Value> = Vec::new();
        let mut saw_updated_at = false;
        for (k, v) in fields {
            if !allowed.contains(k.as_str()) {
                continue;
            }
            if k == "updated_at" {
                saw_updated_at = true;
            }
            assignments.push(format!("{k} = ?"));
            values.push(json_to_sqlite_value(v)?);
        }
        if assignments.is_empty() {
            return self.get_session(session_id);
        }
        if !saw_updated_at {
            assignments.push("updated_at = ?".to_string());
            values.push(rusqlite::types::Value::Real(now_epoch_f64()));
        }
        values.push(rusqlite::types::Value::Text(session_id.to_string()));
        let sql = format!(
            "UPDATE rc_sessions SET {} WHERE id = ?",
            assignments.join(", ")
        );
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        let params_ref: Vec<&dyn ToSql> = values.iter().map(|v| v as &dyn ToSql).collect();
        guard.conn.execute(&sql, params_ref.as_slice())?;
        fetch_session(&guard.conn, session_id)
    }

    pub fn get_session(&self, session_id: &str) -> Result<Option<SessionRecord>> {
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        fetch_session(&guard.conn, session_id)
    }

    pub fn list_sessions(&self) -> Result<Vec<SessionRecord>> {
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        let mut stmt = guard.conn.prepare(
            "SELECT id, harness, driver_tier, title, cwd, worktree_path,
                    branch_name, permission_mode, status, model, reasoning_effort,
                    provider_id, external_session_id, server_url, attach_hint,
                    origin, pid, sidecar_pid, created_at, updated_at, last_error
             FROM rc_sessions
             ORDER BY updated_at DESC, created_at DESC",
        )?;
        let rows = stmt.query_map([], row_to_session)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn delete_session(&self, session_id: &str) -> Result<bool> {
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        guard.conn.execute(
            "DELETE FROM rc_approvals WHERE session_id = ?",
            params![session_id],
        )?;
        guard.conn.execute(
            "DELETE FROM rc_events WHERE session_id = ?",
            params![session_id],
        )?;
        let deleted = guard
            .conn
            .execute("DELETE FROM rc_sessions WHERE id = ?", params![session_id])?;
        Ok(deleted > 0)
    }

    // ---------------------------------------------------------------- events

    pub fn append_event(
        &self,
        session_id: &str,
        kind: &str,
        payload: &Value,
    ) -> Result<EventRecord> {
        let ts = now_epoch_f64();
        let payload_json = serde_json::to_string(payload)?;
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        guard.conn.execute(
            "INSERT INTO rc_events (session_id, ts, kind, payload_json) VALUES (?, ?, ?, ?)",
            params![session_id, ts, kind, payload_json],
        )?;
        let seq = guard.conn.last_insert_rowid();
        Ok(EventRecord {
            seq,
            session_id: session_id.to_string(),
            ts,
            kind: kind.to_string(),
            payload: payload.clone(),
        })
    }

    pub fn list_events(
        &self,
        session_id: &str,
        since_seq: i64,
        limit: usize,
    ) -> Result<Vec<EventRecord>> {
        let bounded = limit.clamp(1, 5000) as i64;
        let since = since_seq.max(0);
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        let mut stmt = guard.conn.prepare(
            "SELECT seq, session_id, ts, kind, payload_json
             FROM rc_events
             WHERE session_id = ? AND seq > ?
             ORDER BY seq ASC
             LIMIT ?",
        )?;
        let rows = stmt.query_map(params![session_id, since, bounded], |row| {
            let payload_raw: String = row.get(4)?;
            let payload = serde_json::from_str(&payload_raw).unwrap_or_else(|_| json!({}));
            Ok(EventRecord {
                seq: row.get(0)?,
                session_id: row.get(1)?,
                ts: row.get(2)?,
                kind: row.get(3)?,
                payload,
            })
        })?;
        let mut events = Vec::new();
        for row in rows {
            events.push(row?);
        }
        Ok(events)
    }

    // ------------------------------------------------------------- approvals

    pub fn create_approval(
        &self,
        approval_id: &str,
        session_id: &str,
        tool_name: &str,
        tool_use_id: &str,
        tool_input: &Value,
    ) -> Result<ApprovalRecord> {
        let created_at = now_epoch_f64();
        let input_json = serde_json::to_string(tool_input)?;
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        guard.conn.execute(
            "INSERT INTO rc_approvals (
                id, session_id, tool_name, tool_use_id, input_json, status, created_at
            ) VALUES (?, ?, ?, ?, ?, 'pending', ?)",
            params![
                approval_id,
                session_id,
                tool_name,
                tool_use_id,
                input_json,
                created_at
            ],
        )?;
        Ok(ApprovalRecord {
            id: approval_id.to_string(),
            session_id: session_id.to_string(),
            tool_name: tool_name.to_string(),
            tool_use_id: tool_use_id.to_string(),
            input: tool_input.clone(),
            status: "pending".to_string(),
            decision: String::new(),
            created_at,
            resolved_at: None,
        })
    }

    pub fn resolve_approval(
        &self,
        approval_id: &str,
        status: &str,
        decision: &str,
    ) -> Result<Option<ApprovalRecord>> {
        let resolved_at = now_epoch_f64();
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        guard.conn.execute(
            "UPDATE rc_approvals SET status = ?, decision = ?, resolved_at = ? WHERE id = ?",
            params![status, decision, resolved_at, approval_id],
        )?;
        guard
            .conn
            .query_row(
                "SELECT id, session_id, tool_name, tool_use_id, input_json, status, decision, created_at, resolved_at
                 FROM rc_approvals WHERE id = ?",
                params![approval_id],
                row_to_approval,
            )
            .optional()
            .map_err(Into::into)
    }

    pub fn list_pending_approvals(&self, session_id: &str) -> Result<Vec<ApprovalRecord>> {
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        let mut stmt = guard.conn.prepare(
            "SELECT id, session_id, tool_name, tool_use_id, input_json, status, decision, created_at, resolved_at
             FROM rc_approvals
             WHERE session_id = ? AND status = 'pending'
             ORDER BY created_at ASC",
        )?;
        let rows = stmt.query_map(params![session_id], row_to_approval)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    // ------------------------------------------------------- devices & secret

    pub fn get_or_create_signing_secret(&self, configured_secret: &str) -> Result<String> {
        let explicit = configured_secret.trim();
        if !explicit.is_empty() {
            return Ok(explicit.to_string());
        }
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        if guard.secret_path.is_file() {
            let existing = fs::read_to_string(&guard.secret_path)?;
            let trimmed = existing.trim();
            if !trimmed.is_empty() {
                return Ok(trimmed.to_string());
            }
        }
        let generated = random_hex(32);
        let text = format!("{generated}\n");
        atomic_write_text(&guard.secret_path, &text, true)?;
        Ok(generated)
    }

    fn read_devices_map_locked(devices_path: &Path) -> BTreeMap<String, DeviceRecord> {
        if !devices_path.is_file() {
            return BTreeMap::new();
        }
        let Ok(raw_text) = fs::read_to_string(devices_path) else {
            return BTreeMap::new();
        };
        let Ok(parsed) = serde_json::from_str::<Value>(&raw_text) else {
            return BTreeMap::new();
        };
        let Some(devices_obj) = parsed.get("devices").and_then(Value::as_object) else {
            return BTreeMap::new();
        };
        let mut out = BTreeMap::new();
        for (k, v) in devices_obj {
            if let Ok(rec) = serde_json::from_value::<DeviceRecord>(v.clone()) {
                out.insert(k.clone(), rec);
            }
        }
        out
    }

    fn write_devices_map_locked(
        devices_path: &Path,
        devices: &BTreeMap<String, DeviceRecord>,
    ) -> Result<()> {
        let wrapper = json!({ "devices": devices });
        let payload = format!("{}\n", serde_json::to_string_pretty(&wrapper)?);
        atomic_write_text(devices_path, &payload, true)
    }

    pub fn register_device(
        &self,
        device_id: &str,
        label: &str,
        user_agent: &str,
        ip: &str,
    ) -> Result<DeviceRecord> {
        let now = now_epoch_f64();
        let record = DeviceRecord {
            created_at: now,
            device_id: device_id.to_string(),
            ip: ip.to_string(),
            label: label.to_string(),
            last_seen_at: now,
            revoked: false,
            revoked_at: None,
            user_agent: user_agent.to_string(),
        };
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        let mut devices = Self::read_devices_map_locked(&guard.devices_path);
        devices.insert(device_id.to_string(), record.clone());
        Self::write_devices_map_locked(&guard.devices_path, &devices)?;
        Ok(record)
    }

    pub fn list_devices(&self) -> Vec<DeviceRecord> {
        let devices = {
            let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
            Self::read_devices_map_locked(&guard.devices_path)
        };
        let mut active: Vec<DeviceRecord> = devices.into_values().filter(|d| !d.revoked).collect();
        active.sort_by(|a, b| {
            b.last_seen_at
                .partial_cmp(&a.last_seen_at)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        active
    }

    pub fn is_device_active(&self, device_id: &str) -> bool {
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        let devices = Self::read_devices_map_locked(&guard.devices_path);
        devices.get(device_id).is_some_and(|d| !d.revoked)
    }

    pub fn touch_device(&self, device_id: &str, ip: &str, user_agent: &str) -> Result<bool> {
        let now = now_epoch_f64();
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        let mut devices = Self::read_devices_map_locked(&guard.devices_path);
        let Some(rec) = devices.get_mut(device_id) else {
            return Ok(false);
        };
        if rec.revoked {
            return Ok(false);
        }
        if now - rec.last_seen_at < 30.0 && rec.ip == ip {
            return Ok(true);
        }
        rec.last_seen_at = now;
        if !ip.is_empty() {
            rec.ip = ip.to_string();
        }
        if !user_agent.is_empty() {
            rec.user_agent = user_agent.to_string();
        }
        Self::write_devices_map_locked(&guard.devices_path, &devices)?;
        Ok(true)
    }

    pub fn revoke_device(&self, device_id: &str) -> Result<bool> {
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        let mut devices = Self::read_devices_map_locked(&guard.devices_path);
        let Some(rec) = devices.get_mut(device_id) else {
            return Ok(false);
        };
        if rec.revoked {
            return Ok(false);
        }
        rec.revoked = true;
        rec.revoked_at = Some(now_epoch_f64());
        Self::write_devices_map_locked(&guard.devices_path, &devices)?;
        Ok(true)
    }

    pub fn revoke_all_devices(&self) -> Result<usize> {
        let now = now_epoch_f64();
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        let mut devices = Self::read_devices_map_locked(&guard.devices_path);
        let mut count = 0usize;
        for rec in devices.values_mut() {
            if !rec.revoked {
                rec.revoked = true;
                rec.revoked_at = Some(now);
                count += 1;
            }
        }
        if count > 0 {
            Self::write_devices_map_locked(&guard.devices_path, &devices)?;
        }
        Ok(count)
    }

    // --------------------------------------------------- push subscriptions

    pub fn upsert_push_subscription(
        &self,
        endpoint: &str,
        p256dh: &str,
        auth: &str,
        device_id: &str,
    ) -> Result<PushSubscriptionRecord> {
        let now = now_epoch_f64();
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        guard.conn.execute(
            "INSERT INTO rc_push_subscriptions (
                endpoint, p256dh, auth, device_id, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(endpoint) DO UPDATE SET
                p256dh = excluded.p256dh,
                auth = excluded.auth,
                device_id = excluded.device_id,
                updated_at = excluded.updated_at",
            params![endpoint, p256dh, auth, device_id, now, now],
        )?;
        guard
            .conn
            .query_row(
                "SELECT endpoint, p256dh, auth, device_id, created_at, updated_at
                 FROM rc_push_subscriptions WHERE endpoint = ?",
                params![endpoint],
                row_to_push_sub,
            )
            .map_err(Into::into)
    }

    pub fn delete_push_subscription(&self, endpoint: &str) -> Result<bool> {
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        let deleted = guard.conn.execute(
            "DELETE FROM rc_push_subscriptions WHERE endpoint = ?",
            params![endpoint],
        )?;
        Ok(deleted > 0)
    }

    pub fn list_push_subscriptions(
        &self,
        device_id: Option<&str>,
    ) -> Result<Vec<PushSubscriptionRecord>> {
        let guard = self.inner.lock().expect("RemoteStore mutex poisoned");
        let mut out = Vec::new();
        if let Some(dev_id) = device_id.filter(|s| !s.is_empty()) {
            let mut stmt = guard.conn.prepare(
                "SELECT endpoint, p256dh, auth, device_id, created_at, updated_at
                 FROM rc_push_subscriptions WHERE device_id = ?
                 ORDER BY updated_at DESC",
            )?;
            let rows = stmt.query_map(params![dev_id], row_to_push_sub)?;
            for row in rows {
                out.push(row?);
            }
        } else {
            let mut stmt = guard.conn.prepare(
                "SELECT endpoint, p256dh, auth, device_id, created_at, updated_at
                 FROM rc_push_subscriptions
                 ORDER BY updated_at DESC",
            )?;
            let rows = stmt.query_map([], row_to_push_sub)?;
            for row in rows {
                out.push(row?);
            }
        }
        Ok(out)
    }
}

fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS rc_sessions (
            id TEXT PRIMARY KEY,
            harness TEXT NOT NULL,
            driver_tier TEXT NOT NULL,
            title TEXT NOT NULL,
            cwd TEXT NOT NULL,
            worktree_path TEXT NOT NULL DEFAULT '',
            branch_name TEXT NOT NULL DEFAULT '',
            permission_mode TEXT NOT NULL,
            status TEXT NOT NULL,
            model TEXT NOT NULL DEFAULT '',
            reasoning_effort TEXT NOT NULL DEFAULT '',
            provider_id TEXT NOT NULL DEFAULT '',
            external_session_id TEXT NOT NULL DEFAULT '',
            server_url TEXT NOT NULL DEFAULT '',
            attach_hint TEXT NOT NULL DEFAULT '',
            origin TEXT NOT NULL DEFAULT '',
            pid INTEGER,
            sidecar_pid INTEGER,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            last_error TEXT NOT NULL DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS rc_events (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            ts REAL NOT NULL,
            kind TEXT NOT NULL,
            payload_json TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_rc_events_session_seq
            ON rc_events (session_id, seq);

        CREATE TABLE IF NOT EXISTS rc_approvals (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            tool_use_id TEXT NOT NULL DEFAULT '',
            input_json TEXT NOT NULL,
            status TEXT NOT NULL,
            decision TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            resolved_at REAL
        );

        CREATE INDEX IF NOT EXISTS idx_rc_approvals_session_status
            ON rc_approvals (session_id, status);

        CREATE TABLE IF NOT EXISTS rc_push_subscriptions (
            endpoint TEXT PRIMARY KEY,
            p256dh TEXT NOT NULL,
            auth TEXT NOT NULL,
            device_id TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_rc_push_subs_device
            ON rc_push_subscriptions (device_id);
        ",
    )?;

    let mut stmt = conn.prepare("PRAGMA table_info(rc_sessions)")?;
    let cols: HashSet<String> = stmt
        .query_map([], |row| row.get::<_, String>(1))?
        .filter_map(std::result::Result::ok)
        .collect();

    if !cols.contains("server_url") {
        conn.execute(
            "ALTER TABLE rc_sessions ADD COLUMN server_url TEXT NOT NULL DEFAULT ''",
            [],
        )?;
    }
    if !cols.contains("attach_hint") {
        conn.execute(
            "ALTER TABLE rc_sessions ADD COLUMN attach_hint TEXT NOT NULL DEFAULT ''",
            [],
        )?;
    }
    if !cols.contains("reasoning_effort") {
        conn.execute(
            "ALTER TABLE rc_sessions ADD COLUMN reasoning_effort TEXT NOT NULL DEFAULT ''",
            [],
        )?;
    }
    if !cols.contains("origin") {
        conn.execute(
            "ALTER TABLE rc_sessions ADD COLUMN origin TEXT NOT NULL DEFAULT ''",
            [],
        )?;
    }
    if !cols.contains("sidecar_pid") {
        conn.execute("ALTER TABLE rc_sessions ADD COLUMN sidecar_pid INTEGER", [])?;
    }
    Ok(())
}

fn fetch_session(conn: &Connection, session_id: &str) -> Result<Option<SessionRecord>> {
    conn.query_row(
        "SELECT id, harness, driver_tier, title, cwd, worktree_path,
                branch_name, permission_mode, status, model, reasoning_effort,
                provider_id, external_session_id, server_url, attach_hint,
                origin, pid, sidecar_pid, created_at, updated_at, last_error
         FROM rc_sessions WHERE id = ?",
        params![session_id],
        row_to_session,
    )
    .optional()
    .map_err(Into::into)
}

fn row_to_session(row: &rusqlite::Row<'_>) -> rusqlite::Result<SessionRecord> {
    Ok(SessionRecord {
        id: row.get(0)?,
        harness: row.get(1)?,
        driver_tier: row.get(2)?,
        title: row.get(3)?,
        cwd: row.get(4)?,
        worktree_path: row.get(5)?,
        branch_name: row.get(6)?,
        permission_mode: row.get(7)?,
        status: row.get(8)?,
        model: row.get(9)?,
        reasoning_effort: row.get(10)?,
        provider_id: row.get(11)?,
        external_session_id: row.get(12)?,
        server_url: row.get(13)?,
        attach_hint: row.get(14)?,
        origin: row.get(15)?,
        pid: row.get(16)?,
        sidecar_pid: row.get(17)?,
        created_at: row.get(18)?,
        updated_at: row.get(19)?,
        last_error: row.get(20)?,
    })
}

fn row_to_approval(row: &rusqlite::Row<'_>) -> rusqlite::Result<ApprovalRecord> {
    let input_raw: String = row.get(4)?;
    let input = serde_json::from_str(&input_raw).unwrap_or_else(|_| json!({}));
    Ok(ApprovalRecord {
        id: row.get(0)?,
        session_id: row.get(1)?,
        tool_name: row.get(2)?,
        tool_use_id: row.get(3)?,
        input,
        status: row.get(5)?,
        decision: row.get(6)?,
        created_at: row.get(7)?,
        resolved_at: row.get(8)?,
    })
}

fn row_to_push_sub(row: &rusqlite::Row<'_>) -> rusqlite::Result<PushSubscriptionRecord> {
    Ok(PushSubscriptionRecord {
        endpoint: row.get(0)?,
        p256dh: row.get(1)?,
        auth: row.get(2)?,
        device_id: row.get(3)?,
        created_at: row.get(4)?,
        updated_at: row.get(5)?,
    })
}

fn json_to_sqlite_value(v: &Value) -> Result<rusqlite::types::Value> {
    match v {
        Value::Null => Ok(rusqlite::types::Value::Null),
        Value::Bool(b) => Ok(rusqlite::types::Value::Integer(if *b { 1 } else { 0 })),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(rusqlite::types::Value::Integer(i))
            } else if let Some(f) = n.as_f64() {
                Ok(rusqlite::types::Value::Real(f))
            } else {
                bail!("unsupported numeric value in session update")
            }
        }
        Value::String(s) => Ok(rusqlite::types::Value::Text(s.clone())),
        other => Ok(rusqlite::types::Value::Text(other.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mcc-remote-{label}-{}", random_hex(6)));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn session_events_approvals_push_and_devices_roundtrip() {
        let dir = temp_dir("store");
        let store = RemoteStore::open_in_config_dir(&dir).unwrap();
        let now = now_epoch_f64();
        let rec = SessionRecord {
            id: "rc_test_1".to_string(),
            harness: "claude".to_string(),
            driver_tier: "tier_1b_claude".to_string(),
            title: "demo".to_string(),
            cwd: dir.to_string_lossy().into_owned(),
            worktree_path: String::new(),
            branch_name: String::new(),
            permission_mode: "ask".to_string(),
            status: "running".to_string(),
            model: "claude-sonnet".to_string(),
            reasoning_effort: "medium".to_string(),
            provider_id: "anthropic".to_string(),
            external_session_id: String::new(),
            server_url: String::new(),
            attach_hint: String::new(),
            origin: "rc_server".to_string(),
            pid: Some(1234),
            sidecar_pid: Some(5678),
            created_at: now,
            updated_at: now,
            last_error: String::new(),
        };
        let created = store.create_session(&rec).unwrap();
        assert_eq!(created.id, "rc_test_1");
        assert_eq!(created.pid, Some(1234));

        let mut patch = Map::new();
        patch.insert("status".to_string(), json!("exited"));
        patch.insert("pid".to_string(), Value::Null);
        let updated = store
            .update_session_fields("rc_test_1", &patch)
            .unwrap()
            .unwrap();
        assert_eq!(updated.status, "exited");
        assert_eq!(updated.pid, None);

        let ev = store
            .append_event("rc_test_1", "session.state", &json!({"status": "exited"}))
            .unwrap();
        assert_eq!(ev.seq, 1);
        let events = store.list_events("rc_test_1", 0, 100).unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].kind, "session.state");

        let ap = store
            .create_approval("ap_1", "rc_test_1", "Bash", "tu_1", &json!({"cmd": "ls"}))
            .unwrap();
        assert_eq!(ap.status, "pending");
        assert_eq!(store.list_pending_approvals("rc_test_1").unwrap().len(), 1);
        let resolved = store
            .resolve_approval("ap_1", "approved", "allow")
            .unwrap()
            .unwrap();
        assert_eq!(resolved.status, "approved");
        assert!(
            store
                .list_pending_approvals("rc_test_1")
                .unwrap()
                .is_empty()
        );

        store
            .upsert_push_subscription("https://push.example/1", "pk", "ak", "dev_1")
            .unwrap();
        assert_eq!(
            store.list_push_subscriptions(Some("dev_1")).unwrap().len(),
            1
        );
        assert!(
            store
                .delete_push_subscription("https://push.example/1")
                .unwrap()
        );

        let secret = store.get_or_create_signing_secret("").unwrap();
        assert_eq!(secret.len(), 64);
        assert_eq!(store.get_or_create_signing_secret("").unwrap(), secret);

        let dev = store
            .register_device("dev_1", "Phone", "UA", "ip:127.0.0.1")
            .unwrap();
        assert_eq!(dev.device_id, "dev_1");
        assert!(store.is_device_active("dev_1"));

        let tok = sign_device_token(&secret, "dev_1", 1_700_000_000);
        assert_eq!(verify_device_token(&secret, &tok).as_deref(), Some("dev_1"));
        assert_eq!(verify_device_token(&secret, "dev_1.1700000000.bad"), None);

        assert!(store.revoke_device("dev_1").unwrap());
        assert!(!store.is_device_active("dev_1"));
        assert!(store.delete_session("rc_test_1").unwrap());

        let _ = fs::remove_dir_all(&dir);
    }
}

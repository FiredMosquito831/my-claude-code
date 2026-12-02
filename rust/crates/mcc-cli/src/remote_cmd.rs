use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use mcc_remote::hub::{
    RcRuntimeEntry, RemoteHub, WsPtyInput, decode_ws_pty_text, driver_tier_for_harness,
    extract_quick_tunnel_url, is_within_allowed_roots, normalize_public_url, parse_allowed_dirs,
    parse_tailscale_status_json, read_rc_runtime, telemetry_digest, upsert_rc_runtime_entry,
    verify_sidecar_auth, verify_ws_origin,
};
use mcc_remote::notifications::{
    DEFAULT_VAPID_SUBJECT, build_vapid_jwt, build_vapid_jwt_at, encrypt_web_push_payload,
    format_messenger_alert, format_notification_content, load_or_create_vapid_keys,
    notification_dedup_key,
};
use mcc_remote::pty::{PtyBridge, PtyOutputEvent, win_exec_argv};
use mcc_remote::qr::render_qr_svg_info;
use mcc_remote::store::{
    RemoteStore, SessionRecord, now_epoch_f64, sign_device_token, verify_device_token,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::{has_flag, optional_value, require_value};

fn read_json_input(args: &[String], cmd: &str) -> Result<String> {
    if let Some(path) = optional_value(args, "--input") {
        if path == "-" {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            return Ok(buf);
        }
        return fs::read_to_string(&path).with_context(|| format!("reading {path} for {cmd}"));
    }
    if has_flag(args, "--stdin") {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf)?;
        return Ok(buf);
    }
    bail!("{cmd} requires --input <PATH|-> or --stdin")
}

// ---------------------------------------------------------------------------
// remote-qr
// ---------------------------------------------------------------------------

#[derive(Deserialize, Default)]
struct RemoteQrInput {
    #[serde(default)]
    url: String,
    #[serde(default = "default_quiet_zone")]
    quiet_zone: usize,
    #[serde(default = "default_module_px")]
    module_px: usize,
}

fn default_quiet_zone() -> usize {
    4
}

fn default_module_px() -> usize {
    6
}

pub fn run_remote_qr(args: &[String]) -> Result<ExitCode> {
    let (url, quiet_zone, module_px) = if let Some(u) =
        optional_value(args, "--url").or_else(|| optional_value(args, "--text"))
    {
        let qz = optional_value(args, "--quiet-zone")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4);
        let px = optional_value(args, "--module-px")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(6);
        (u, qz, px)
    } else {
        let raw = read_json_input(args, "remote-qr")?;
        let parsed: RemoteQrInput = serde_json::from_str(&raw).context("parsing remote-qr JSON")?;
        (parsed.url, parsed.quiet_zone, parsed.module_px)
    };

    let rendered = render_qr_svg_info(&url, quiet_zone, module_px)?;
    println!(
        "{}",
        serde_json::to_string(&json!({
            "ok": true,
            "version": rendered.version,
            "module_count": rendered.module_count,
            "total_px": rendered.total_px,
            "svg": rendered.svg,
        }))?
    );
    Ok(ExitCode::SUCCESS)
}

// ---------------------------------------------------------------------------
// remote-store-inspect & remote-store-roundtrip
// ---------------------------------------------------------------------------

pub fn run_remote_store_inspect(args: &[String]) -> Result<ExitCode> {
    let db_path = PathBuf::from(require_value(args, "--db")?);
    let session_id = optional_value(args, "--session-id");
    let since_seq = optional_value(args, "--since-seq")
        .and_then(|v| v.parse::<i64>().ok())
        .unwrap_or(0);
    let limit = optional_value(args, "--limit")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(500);

    let store = RemoteStore::open(&db_path)?;
    let sessions = store.list_sessions()?;
    let session = match session_id.as_deref() {
        Some(sid) => store.get_session(sid)?,
        None => None,
    };
    let events = match session_id.as_deref() {
        Some(sid) => store.list_events(sid, since_seq, limit)?,
        None => Vec::new(),
    };
    let pending_approvals = match session_id.as_deref() {
        Some(sid) => store.list_pending_approvals(sid)?,
        None => Vec::new(),
    };
    let push_subscriptions = store.list_push_subscriptions(None)?;
    let devices = store.list_devices();

    println!(
        "{}",
        serde_json::to_string(&json!({
            "ok": true,
            "db_path": db_path.to_string_lossy(),
            "sessions": sessions,
            "session": session,
            "events": events,
            "pending_approvals": pending_approvals,
            "push_subscriptions": push_subscriptions,
            "devices": devices,
        }))?
    );
    Ok(ExitCode::SUCCESS)
}

#[derive(Deserialize, Default)]
struct StoreUpdateOp {
    session_id: String,
    fields: Map<String, Value>,
}

#[derive(Deserialize, Default)]
struct StoreAppendEventOp {
    session_id: String,
    kind: String,
    #[serde(default)]
    payload: Value,
}

#[derive(Deserialize, Default)]
struct StoreCreateApprovalOp {
    approval_id: String,
    session_id: String,
    tool_name: String,
    #[serde(default)]
    tool_use_id: String,
    #[serde(default)]
    input: Value,
}

#[derive(Deserialize, Default)]
struct StoreResolveApprovalOp {
    approval_id: String,
    status: String,
    decision: String,
}

#[derive(Deserialize, Default)]
struct StorePushSubOp {
    endpoint: String,
    p256dh: String,
    auth: String,
    #[serde(default)]
    device_id: String,
}

#[derive(Deserialize, Default)]
struct StoreRegisterDeviceOp {
    device_id: String,
    label: String,
    #[serde(default)]
    user_agent: String,
    #[serde(default)]
    ip: String,
}

#[derive(Deserialize, Default)]
struct StoreSignTokenOp {
    secret: String,
    device_id: String,
    issued_at: i64,
}

#[derive(Deserialize, Default)]
struct StoreVerifyTokenOp {
    secret: String,
    token: String,
}

#[derive(Deserialize, Default)]
struct StoreRoundtripInput {
    #[serde(default)]
    create_sessions: Vec<SessionRecord>,
    #[serde(default)]
    update_sessions: Vec<StoreUpdateOp>,
    #[serde(default)]
    append_events: Vec<StoreAppendEventOp>,
    #[serde(default)]
    create_approvals: Vec<StoreCreateApprovalOp>,
    #[serde(default)]
    resolve_approvals: Vec<StoreResolveApprovalOp>,
    #[serde(default)]
    upsert_push_subscriptions: Vec<StorePushSubOp>,
    #[serde(default)]
    delete_push_subscriptions: Vec<String>,
    #[serde(default)]
    register_devices: Vec<StoreRegisterDeviceOp>,
    #[serde(default)]
    revoke_devices: Vec<String>,
    #[serde(default)]
    configured_secret: Option<String>,
    #[serde(default)]
    sign_token: Option<StoreSignTokenOp>,
    #[serde(default)]
    verify_token: Option<StoreVerifyTokenOp>,
    #[serde(default)]
    delete_sessions: Vec<String>,
    #[serde(default)]
    inspect_session_id: Option<String>,
    #[serde(default)]
    since_seq: i64,
}

pub fn run_remote_store_roundtrip(args: &[String]) -> Result<ExitCode> {
    let db_path = PathBuf::from(require_value(args, "--db")?);
    let raw = read_json_input(args, "remote-store-roundtrip")?;
    let input: StoreRoundtripInput =
        serde_json::from_str(&raw).context("parsing remote-store-roundtrip JSON")?;

    let store = RemoteStore::open(&db_path)?;

    let mut created_sessions = Vec::new();
    for rec in &input.create_sessions {
        created_sessions.push(store.create_session(rec)?);
    }

    let mut updated_sessions = Vec::new();
    for op in &input.update_sessions {
        updated_sessions.push(store.update_session_fields(&op.session_id, &op.fields)?);
    }

    let mut appended_events = Vec::new();
    for ev in &input.append_events {
        let payload = if ev.payload.is_null() {
            json!({})
        } else {
            ev.payload.clone()
        };
        appended_events.push(store.append_event(&ev.session_id, &ev.kind, &payload)?);
    }

    let mut created_approvals = Vec::new();
    for ap in &input.create_approvals {
        let inp = if ap.input.is_null() {
            json!({})
        } else {
            ap.input.clone()
        };
        created_approvals.push(store.create_approval(
            &ap.approval_id,
            &ap.session_id,
            &ap.tool_name,
            &ap.tool_use_id,
            &inp,
        )?);
    }

    let mut resolved_approvals = Vec::new();
    for ap in &input.resolve_approvals {
        resolved_approvals.push(store.resolve_approval(
            &ap.approval_id,
            &ap.status,
            &ap.decision,
        )?);
    }

    for sub in &input.upsert_push_subscriptions {
        store.upsert_push_subscription(&sub.endpoint, &sub.p256dh, &sub.auth, &sub.device_id)?;
    }
    for ep in &input.delete_push_subscriptions {
        store.delete_push_subscription(ep)?;
    }

    for dev in &input.register_devices {
        store.register_device(&dev.device_id, &dev.label, &dev.user_agent, &dev.ip)?;
    }
    for dev_id in &input.revoke_devices {
        store.revoke_device(dev_id)?;
    }

    let signing_secret = match input.configured_secret.as_deref() {
        Some(cfg) => Some(store.get_or_create_signing_secret(cfg)?),
        None => None,
    };
    let signed_token = input
        .sign_token
        .as_ref()
        .map(|s| sign_device_token(&s.secret, &s.device_id, s.issued_at));
    let verified_device_id = input
        .verify_token
        .as_ref()
        .and_then(|v| verify_device_token(&v.secret, &v.token));

    let mut deleted_sessions = Vec::new();
    for sid in &input.delete_sessions {
        deleted_sessions.push(store.delete_session(sid)?);
    }

    let sessions = store.list_sessions()?;
    let inspected_session = match input.inspect_session_id.as_deref() {
        Some(sid) => store.get_session(sid)?,
        None => None,
    };
    let inspected_events = match input.inspect_session_id.as_deref() {
        Some(sid) => store.list_events(sid, input.since_seq, 500)?,
        None => Vec::new(),
    };
    let inspected_pending_approvals = match input.inspect_session_id.as_deref() {
        Some(sid) => store.list_pending_approvals(sid)?,
        None => Vec::new(),
    };

    println!(
        "{}",
        serde_json::to_string(&json!({
            "ok": true,
            "created_sessions": created_sessions,
            "updated_sessions": updated_sessions,
            "appended_events": appended_events,
            "created_approvals": created_approvals,
            "resolved_approvals": resolved_approvals,
            "deleted_sessions": deleted_sessions,
            "signing_secret": signing_secret,
            "signed_token": signed_token,
            "verified_device_id": verified_device_id,
            "sessions": sessions,
            "inspected_session": inspected_session,
            "inspected_events": inspected_events,
            "inspected_pending_approvals": inspected_pending_approvals,
            "push_subscriptions": store.list_push_subscriptions(None)?,
            "devices": store.list_devices(),
        }))?
    );
    Ok(ExitCode::SUCCESS)
}

// ---------------------------------------------------------------------------
// remote-pty-run
// ---------------------------------------------------------------------------

#[derive(Deserialize, Default)]
struct PtyStep {
    #[serde(default)]
    wait_for: Option<String>,
    #[serde(default)]
    resize: Option<[u16; 2]>,
    #[serde(default)]
    write: Option<String>,
    #[serde(default)]
    write_b64: Option<String>,
}

#[derive(Deserialize)]
struct PtyRunInput {
    argv: Vec<String>,
    cwd: String,
    #[serde(default = "default_cols")]
    cols: u16,
    #[serde(default = "default_rows")]
    rows: u16,
    #[serde(default)]
    steps: Vec<PtyStep>,
    #[serde(default = "default_true")]
    wait_for_exit: bool,
    #[serde(default = "default_timeout_ms")]
    timeout_ms: u64,
}

fn default_cols() -> u16 {
    120
}

fn default_rows() -> u16 {
    36
}

fn default_true() -> bool {
    true
}

fn default_timeout_ms() -> u64 {
    10_000
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

pub fn run_remote_pty_run(args: &[String]) -> Result<ExitCode> {
    let raw = read_json_input(args, "remote-pty-run")?;
    let input: PtyRunInput = serde_json::from_str(&raw).context("parsing remote-pty-run JSON")?;

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("building tokio runtime for remote-pty-run")?;

    let output = rt.block_on(async move {
        let win_argv = win_exec_argv(&input.argv);
        let pty = PtyBridge::spawn(
            &input.argv,
            Path::new(&input.cwd),
            None,
            input.cols,
            input.rows,
        )
        .await?;
        let pid = pty.pid();
        let (initial, already_closed, mut rx) = pty.subscribe();
        let mut collected = initial;
        let mut saw_exit: Option<i32> = if already_closed {
            pty.exit_code()
        } else {
            None
        };
        let overall_deadline = Instant::now() + Duration::from_millis(input.timeout_ms.max(500));

        for step in &input.steps {
            if let Some(needle) = step.wait_for.as_deref() {
                let needle_bytes = needle.as_bytes();
                while !contains_subslice(&collected, needle_bytes) {
                    let remaining = overall_deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        bail!("timed out waiting for PTY output {needle:?}");
                    }
                    match tokio::time::timeout(remaining, rx.recv()).await {
                        Ok(Ok(PtyOutputEvent::Data(chunk))) => collected.extend_from_slice(&chunk),
                        Ok(Ok(PtyOutputEvent::Exited(rc))) => {
                            saw_exit = Some(rc);
                            break;
                        }
                        Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => continue,
                        Ok(Err(tokio::sync::broadcast::error::RecvError::Closed)) => break,
                        Err(_) => bail!("timed out waiting for PTY output {needle:?}"),
                    }
                }
            }
            if let Some([c, r]) = step.resize {
                pty.resize(c, r).await?;
            }
            if let Some(b64) = step.write_b64.as_deref() {
                let bytes = BASE64_STANDARD.decode(b64.as_bytes())?;
                pty.write(&bytes).await?;
            } else if let Some(text) = step.write.as_deref() {
                pty.write(text.as_bytes()).await?;
            }
        }

        if input.wait_for_exit && saw_exit.is_none() {
            while saw_exit.is_none() {
                let remaining = overall_deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                match tokio::time::timeout(remaining, rx.recv()).await {
                    Ok(Ok(PtyOutputEvent::Data(chunk))) => collected.extend_from_slice(&chunk),
                    Ok(Ok(PtyOutputEvent::Exited(rc))) => {
                        saw_exit = Some(rc);
                    }
                    Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => continue,
                    Ok(Err(tokio::sync::broadcast::error::RecvError::Closed)) => break,
                    Err(_) => break,
                }
            }
        }

        let scrollback = pty.scrollback_bytes();
        let exit_code = if saw_exit.is_some() {
            pty.wait().await.or(saw_exit)
        } else {
            pty.close().await?;
            pty.exit_code()
        };

        Ok::<Value, anyhow::Error>(json!({
            "ok": true,
            "pid": pid,
            "exit_code": exit_code,
            "output_b64": BASE64_STANDARD.encode(&collected),
            "output_text": String::from_utf8_lossy(&collected),
            "scrollback_b64": BASE64_STANDARD.encode(&scrollback),
            "scrollback_bytes": scrollback.len(),
            "win_exec_argv": win_argv,
        }))
    })?;

    println!("{}", serde_json::to_string(&output)?);
    Ok(ExitCode::SUCCESS)
}

// ---------------------------------------------------------------------------
// remote-hub-event
// ---------------------------------------------------------------------------

#[derive(Deserialize, Default)]
struct WsOriginCheckInput {
    origin: Option<String>,
    host: Option<String>,
    client_host: Option<String>,
    x_forwarded_host: Option<String>,
    #[serde(default)]
    configured_hosts: Vec<String>,
}

#[derive(Deserialize, Default)]
struct TunnelParseInput {
    #[serde(default)]
    tailscale_json: String,
    #[serde(default)]
    binary_path: String,
    #[serde(default = "default_port")]
    port: u16,
    #[serde(default = "default_bind_host")]
    bind_host: String,
    #[serde(default)]
    override_host: String,
    #[serde(default)]
    serve_active: bool,
    #[serde(default)]
    quick_tunnel_line: String,
    #[serde(default)]
    raw_public_url: String,
}

fn default_port() -> u16 {
    8082
}

fn default_bind_host() -> String {
    "127.0.0.1".to_string()
}

#[derive(Deserialize, Default)]
struct SidecarRuntimeCheckInput {
    runtime_path: String,
    #[serde(default)]
    entries: Vec<RcRuntimeEntry>,
    #[serde(default = "default_true")]
    prune_stale: bool,
    #[serde(default)]
    auth_frame: Option<Value>,
    #[serde(default)]
    expected_secret: String,
}

#[derive(Deserialize, Default)]
struct HubEventInput {
    #[serde(default)]
    db_path: Option<String>,
    #[serde(default)]
    session_id: String,
    #[serde(default)]
    since_seq: i64,
    #[serde(default)]
    emit: Vec<StoreAppendEventOp>,
    #[serde(default)]
    ws_pty_texts: Vec<String>,
    #[serde(default)]
    ws_origin_check: Option<WsOriginCheckInput>,
    #[serde(default)]
    telemetry: Option<Value>,
    #[serde(default)]
    harness: Option<String>,
    #[serde(default)]
    driver_mode: Option<String>,
    #[serde(default)]
    allowed_dirs_raw: Option<String>,
    #[serde(default)]
    candidate_dir: Option<String>,
    #[serde(default)]
    tunnel_parse: Option<TunnelParseInput>,
    #[serde(default)]
    sidecar_runtime: Option<SidecarRuntimeCheckInput>,
}

pub fn run_remote_hub_event(args: &[String]) -> Result<ExitCode> {
    let raw = read_json_input(args, "remote-hub-event")?;
    let input: HubEventInput =
        serde_json::from_str(&raw).context("parsing remote-hub-event JSON")?;

    let mut replayed_events = Value::Null;
    let mut emitted_events = Vec::new();
    if let Some(db_path_str) = input.db_path.as_deref() {
        let store = RemoteStore::open(db_path_str)?;
        let hub = RemoteHub::new(store.clone(), "", true, Vec::new())?;
        if !input.session_id.is_empty() && store.get_session(&input.session_id)?.is_none() {
            let now = now_epoch_f64();
            store.create_session(&SessionRecord {
                id: input.session_id.clone(),
                harness: "claude".to_string(),
                driver_tier: "tier_1b_claude".to_string(),
                title: "hub-parity".to_string(),
                cwd: ".".to_string(),
                worktree_path: String::new(),
                branch_name: String::new(),
                permission_mode: "ask".to_string(),
                status: "running".to_string(),
                model: String::new(),
                reasoning_effort: String::new(),
                provider_id: String::new(),
                external_session_id: String::new(),
                server_url: String::new(),
                attach_hint: String::new(),
                origin: "rc_server".to_string(),
                pid: None,
                sidecar_pid: None,
                created_at: now,
                updated_at: now,
                last_error: String::new(),
            })?;
        }
        if !input.session_id.is_empty() {
            let (backlog, last_seq, mut rx) =
                hub.subscribe_events(&input.session_id, input.since_seq)?;
            for ev in &input.emit {
                let payload = if ev.payload.is_null() {
                    json!({})
                } else {
                    ev.payload.clone()
                };
                emitted_events.push(hub.emit_event(&ev.session_id, &ev.kind, &payload)?);
            }
            let mut live_received = Vec::new();
            let mut cursor = last_seq;
            while let Ok(ev) = rx.try_recv() {
                if ev.seq > cursor {
                    cursor = ev.seq;
                    live_received.push(ev);
                }
            }
            replayed_events = json!({
                "backlog": backlog,
                "last_seq": cursor,
                "live": live_received,
            });
        }
    }

    let ws_pty_decoded: Vec<Value> = input
        .ws_pty_texts
        .iter()
        .map(|t| match decode_ws_pty_text(t) {
            Some(WsPtyInput::Resize { cols, rows }) => {
                json!({ "kind": "resize", "cols": cols, "rows": rows })
            }
            Some(WsPtyInput::Bytes(b)) => {
                json!({ "kind": "bytes", "data_b64": BASE64_STANDARD.encode(&b) })
            }
            None => Value::Null,
        })
        .collect();

    let ws_origin_ok = input.ws_origin_check.as_ref().map(|c| {
        let extra_refs: Vec<&str> = c.configured_hosts.iter().map(String::as_str).collect();
        verify_ws_origin(
            c.origin.as_deref(),
            c.host.as_deref(),
            c.client_host.as_deref(),
            c.x_forwarded_host.as_deref(),
            &extra_refs,
        )
    });

    let tel_digest = input.telemetry.as_ref().map(telemetry_digest);
    let tier = input
        .harness
        .as_deref()
        .map(|h| driver_tier_for_harness(h, input.driver_mode.as_deref().unwrap_or("auto")));

    let candidate_allowed = match (
        input.allowed_dirs_raw.as_deref(),
        input.candidate_dir.as_deref(),
    ) {
        (Some(raw_dirs), Some(cand)) => {
            let roots = parse_allowed_dirs(raw_dirs);
            Some(is_within_allowed_roots(Path::new(cand), &roots))
        }
        _ => None,
    };

    let tunnel_out = input.tunnel_parse.as_ref().map(|t| {
        let ts = parse_tailscale_status_json(
            &t.tailscale_json,
            &t.binary_path,
            t.port,
            &t.bind_host,
            &t.override_host,
            t.serve_active,
        );
        json!({
            "tailscale": ts,
            "quick_tunnel_url": extract_quick_tunnel_url(&t.quick_tunnel_line),
            "normalized_public_url": normalize_public_url(&t.raw_public_url, "/rc"),
        })
    });

    let sidecar_out = match input.sidecar_runtime.as_ref() {
        Some(sc) => {
            let rt_path = Path::new(&sc.runtime_path);
            for entry in &sc.entries {
                upsert_rc_runtime_entry(rt_path, entry)?;
            }
            let alive_map = read_rc_runtime(rt_path, sc.prune_stale)?;
            let auth_ok = sc
                .auth_frame
                .as_ref()
                .map(|frame| verify_sidecar_auth(frame, &sc.expected_secret));
            Some(json!({
                "alive_session_ids": alive_map.keys().collect::<Vec<_>>(),
                "entries": alive_map,
                "auth_ok": auth_ok,
            }))
        }
        None => None,
    };

    println!(
        "{}",
        serde_json::to_string(&json!({
            "ok": true,
            "emitted_events": emitted_events,
            "replayed_events": replayed_events,
            "ws_pty_decoded": ws_pty_decoded,
            "ws_origin_ok": ws_origin_ok,
            "telemetry_digest": tel_digest,
            "driver_tier": tier,
            "candidate_allowed": candidate_allowed,
            "tunnel": tunnel_out,
            "sidecar": sidecar_out,
        }))?
    );
    Ok(ExitCode::SUCCESS)
}

// ---------------------------------------------------------------------------
// remote-notify-build
// ---------------------------------------------------------------------------

#[derive(Deserialize, Default)]
struct NotifyJwtInput {
    private_pem: String,
    endpoint: String,
    #[serde(default)]
    subject: Option<String>,
    #[serde(default = "default_ttl")]
    ttl_seconds: i64,
    #[serde(default)]
    now_epoch: Option<i64>,
}

fn default_ttl() -> i64 {
    43200
}

#[derive(Deserialize, Default)]
struct NotifyEncryptInput {
    #[serde(default)]
    plaintext: Option<String>,
    #[serde(default)]
    plaintext_b64: Option<String>,
    p256dh: String,
    auth: String,
}

#[derive(Deserialize, Default)]
struct NotifyFormatInput {
    session: Value,
    kind: String,
    #[serde(default)]
    payload: Value,
    #[serde(default)]
    telemetry: Option<Value>,
}

#[derive(Deserialize, Default)]
struct NotifyBuildInput {
    #[serde(default)]
    vapid_path: Option<String>,
    #[serde(default)]
    jwt: Option<NotifyJwtInput>,
    #[serde(default)]
    encrypt: Option<NotifyEncryptInput>,
    #[serde(default)]
    format: Option<NotifyFormatInput>,
}

pub fn run_remote_notify_build(args: &[String]) -> Result<ExitCode> {
    let raw = read_json_input(args, "remote-notify-build")?;
    let input: NotifyBuildInput =
        serde_json::from_str(&raw).context("parsing remote-notify-build JSON")?;

    let vapid_keys = match input.vapid_path.as_deref() {
        Some(p) => Some(load_or_create_vapid_keys(Path::new(p))?),
        None => None,
    };

    let jwt = match input.jwt.as_ref() {
        Some(j) => {
            let subj = j
                .subject
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or(DEFAULT_VAPID_SUBJECT);
            let pem = if j.private_pem.is_empty() {
                vapid_keys
                    .as_ref()
                    .map(|k| k.ec_private_pem.as_str())
                    .unwrap_or("")
            } else {
                j.private_pem.as_str()
            };
            let token = match j.now_epoch {
                Some(ts) => build_vapid_jwt_at(pem, &j.endpoint, subj, j.ttl_seconds, ts)?,
                None => build_vapid_jwt(pem, &j.endpoint, subj, j.ttl_seconds)?,
            };
            Some(token)
        }
        None => None,
    };

    let encrypted_b64 = match input.encrypt.as_ref() {
        Some(enc) => {
            let pt = if let Some(b64) = enc.plaintext_b64.as_deref() {
                BASE64_STANDARD.decode(b64.as_bytes())?
            } else {
                enc.plaintext.as_deref().unwrap_or("").as_bytes().to_vec()
            };
            let frame = encrypt_web_push_payload(&pt, &enc.p256dh, &enc.auth)?;
            Some(BASE64_STANDARD.encode(&frame))
        }
        None => None,
    };

    let (formatted, messenger_text, dedup_key) = match input.format.as_ref() {
        Some(fmt) => {
            let payload = if fmt.payload.is_null() {
                json!({})
            } else {
                fmt.payload.clone()
            };
            let content = format_notification_content(
                &fmt.session,
                &fmt.kind,
                &payload,
                fmt.telemetry.as_ref(),
            );
            let msg_text = content
                .as_ref()
                .map(|c| format_messenger_alert(&c.title, &c.body));
            let sid = fmt.session.get("id").and_then(Value::as_str).unwrap_or("");
            let dkey = notification_dedup_key(sid, &fmt.kind, &payload);
            (content, msg_text, Some(dkey))
        }
        None => (None, None, None),
    };

    println!(
        "{}",
        serde_json::to_string(&json!({
            "ok": true,
            "vapid_keys": vapid_keys,
            "jwt": jwt,
            "encrypted_b64": encrypted_b64,
            "formatted": formatted,
            "messenger_text": messenger_text,
            "dedup_key": dedup_key,
        }))?
    );
    Ok(ExitCode::SUCCESS)
}

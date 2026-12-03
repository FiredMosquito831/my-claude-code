//! Asynchronous request telemetry persistence, search indexing, and live
//! in-flight tracking backed by `mcc-sqlite`.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::http::HeaderMap;
use mcc_core::snapshot::{ModelMetaSnapshot, SettingsSnapshot};
use mcc_sqlite::search::{BlobUnits, RequestSearchStore, extract_search_units, search_index_path};
use mcc_sqlite::store::{
    CapturedImageInput, RequestLogStore, RequestRecord, RouteAttemptInput, format_utc_iso,
};
use mcc_sqlite::zstd_codec::{pack_input_blob, pack_rest_blob};
use mcc_wire::image_tokens::decode_base64_and_dimensions;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

const SEARCH_QUEUE_CAPACITY: usize = 2048;
const TEXT_CAP_CHARS: usize = 524_288;
const MAX_MEDIA_NESTING: usize = 4;

/// Divisor converting USD-per-million-token catalogue rates into USD per single token.
pub const TOKENS_PER_MILLION: f64 = 1_000_000.0;

/// Valid `cost_source` values matching `src/my_claude_code/application/cost.py::ALL_COST_SOURCES`.
pub const COST_SOURCE_PROVIDER: &str = "provider";
pub const COST_SOURCE_MODELS_DEV: &str = "models_dev";
pub const COST_SOURCE_LITELLM: &str = "litellm";
pub const COST_SOURCE_CROSS_PROVIDER: &str = "cross_provider";
pub const COST_SOURCE_MODELS_DEV_BACKFILL: &str = "models_dev_backfill";
pub const COST_SOURCE_LITELLM_BACKFILL: &str = "litellm_backfill";
pub const COST_SOURCE_CROSS_PROVIDER_BACKFILL: &str = "cross_provider_backfill";
pub const COST_SOURCE_UNPRICED: &str = "unpriced";
pub const COST_SOURCE_UNPRICED_1H_WRITE: &str = "unpriced_1h_write";

pub const ALL_COST_SOURCES: [&str; 9] = [
    COST_SOURCE_PROVIDER,
    COST_SOURCE_MODELS_DEV,
    COST_SOURCE_LITELLM,
    COST_SOURCE_CROSS_PROVIDER,
    COST_SOURCE_MODELS_DEV_BACKFILL,
    COST_SOURCE_LITELLM_BACKFILL,
    COST_SOURCE_CROSS_PROVIDER_BACKFILL,
    COST_SOURCE_UNPRICED,
    COST_SOURCE_UNPRICED_1H_WRITE,
];

/// Lazily initialized handle to `mcc_sqlite::RequestLogStore` + `RequestSearchStore`.
#[derive(Clone)]
pub struct TelemetryRecorder {
    store: Arc<Mutex<Option<Arc<RequestLogStore>>>>,
    search_tx: Arc<Mutex<Option<SyncSender<SearchJob>>>>,
    explicit_db_path: Option<PathBuf>,
    opened_path: Arc<Mutex<Option<PathBuf>>>,
}

enum SearchJob {
    Blobs(Vec<BlobUnits>),
    Flush(mpsc::Sender<()>),
    Shutdown,
}

impl TelemetryRecorder {
    pub fn new(explicit_db_path: Option<PathBuf>) -> Self {
        let recorder = Self {
            store: Arc::new(Mutex::new(None)),
            search_tx: Arc::new(Mutex::new(None)),
            explicit_db_path: explicit_db_path.clone(),
            opened_path: Arc::new(Mutex::new(None)),
        };
        if let Some(ref p) = explicit_db_path {
            let _ = recorder.ensure_open(p);
        }
        recorder
    }

    pub fn ensure_open(&self, db_path: &Path) -> Option<Arc<RequestLogStore>> {
        let target = self.explicit_db_path.as_deref().unwrap_or(db_path);
        {
            let guard = self.store.lock().expect("telemetry store lock");
            if let Some(ref existing) = *guard {
                return Some(existing.clone());
            }
        }
        if let Some(parent) = target.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match RequestLogStore::open_with_options(target, true, true) {
            Ok(opened) => {
                let arc = Arc::new(opened);
                let mut guard = self.store.lock().expect("telemetry store lock");
                if let Some(ref existing) = *guard {
                    return Some(existing.clone());
                }
                *guard = Some(arc.clone());
                *self.opened_path.lock().expect("telemetry path lock") = Some(target.to_path_buf());
                self.ensure_search_worker(target);
                Some(arc)
            }
            Err(_) => None,
        }
    }

    fn ensure_search_worker(&self, db_path: &Path) {
        let mut guard = self.search_tx.lock().expect("search tx lock");
        if guard.is_some() {
            return;
        }
        let search_db = search_index_path(db_path);
        let (tx, rx) = mpsc::sync_channel::<SearchJob>(SEARCH_QUEUE_CAPACITY);
        let Ok(mut store) = RequestSearchStore::open_path(&search_db) else {
            return;
        };
        std::thread::Builder::new()
            .name("mcc-search-idx".to_string())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    match job {
                        SearchJob::Blobs(blobs) => {
                            let _ = store.add_blobs(&blobs);
                            let _ = store.train_dictionary_if_due();
                        }
                        SearchJob::Flush(done) => {
                            let _ = done.send(());
                        }
                        SearchJob::Shutdown => break,
                    }
                }
            })
            .ok();
        *guard = Some(tx);
    }

    pub fn enqueue(&self, config_dir: Option<&str>, record: RequestRecord) {
        let store = {
            let guard = self.store.lock().expect("telemetry store lock");
            guard.clone()
        }
        .or_else(|| {
            if let Some(ref p) = self.explicit_db_path {
                self.ensure_open(p)
            } else if let Some(dir) = config_dir.filter(|s| !s.trim().is_empty()) {
                self.ensure_open(&Path::new(dir).join("requests.db"))
            } else {
                None
            }
        });

        let search_blobs = build_search_blobs(&record);
        if let Some(s) = store {
            let _ = s.enqueue(record);
        }
        if !search_blobs.is_empty()
            && let Some(tx) = self.search_tx.lock().expect("search tx lock").as_ref()
        {
            let _ = tx.try_send(SearchJob::Blobs(search_blobs));
        }
    }

    pub fn store(&self) -> Option<Arc<RequestLogStore>> {
        self.store.lock().expect("telemetry store lock").clone()
    }

    pub fn flush(&self) {
        if let Some(tx) = self.search_tx.lock().expect("search tx lock").as_ref() {
            let (done_tx, done_rx) = mpsc::channel();
            if tx.send(SearchJob::Flush(done_tx)).is_ok() {
                let _ = done_rx.recv_timeout(std::time::Duration::from_secs(2));
            }
        }
        if let Some(s) = self.store() {
            let _ = s.flush();
        }
    }

    pub fn flush_and_close(&self) {
        let search_tx = self.search_tx.lock().expect("search tx lock").take();
        if let Some(tx) = search_tx {
            let (done_tx, done_rx) = mpsc::channel();
            let _ = tx.send(SearchJob::Flush(done_tx));
            let _ = done_rx.recv_timeout(std::time::Duration::from_secs(2));
            let _ = tx.send(SearchJob::Shutdown);
        }
        let store = {
            let mut guard = self.store.lock().expect("telemetry store lock");
            guard.take()
        };
        if let Some(s) = store {
            let _ = s.flush();
            s.close();
        }
    }
}

fn cap_text(raw: &str, max_chars: usize) -> String {
    match raw.char_indices().nth(max_chars) {
        Some((idx, _)) => raw[..idx].to_string(),
        None => raw.to_string(),
    }
}

fn build_search_blobs(record: &RequestRecord) -> Vec<BlobUnits> {
    let mut blobs = Vec::new();
    let capped_in = record
        .input_text
        .as_deref()
        .map(|s| cap_text(s, TEXT_CAP_CHARS));
    let capped_out = record
        .output_text
        .as_deref()
        .map(|s| cap_text(s, TEXT_CAP_CHARS));
    let capped_think = record
        .thinking_text
        .as_deref()
        .map(|s| cap_text(s, TEXT_CAP_CHARS));

    if let Some(input_raw) = pack_input_blob(capped_in.as_deref())
        && let Some(units) = extract_search_units(&input_raw)
    {
        blobs.push(units);
    }
    if let Some(rest_raw) = pack_rest_blob(
        capped_out.as_deref(),
        capped_think.as_deref(),
        record.tool_calls.as_ref(),
    ) && let Some(units) = extract_search_units(&rest_raw)
    {
        blobs.push(units);
    }
    blobs
}

/// Live in-flight request row (`GET /admin/api/requests/in-flight`).
#[derive(Debug, Clone)]
pub struct InFlightEntry {
    pub id: String,
    pub started_mono: Instant,
    pub phase_since_mono: Instant,
    pub endpoint: String,
    pub protocol: String,
    pub stream: bool,
    pub harness: Option<String>,
    pub requested_model: Option<String>,
    pub provider: Option<String>,
    pub model_ref: Option<String>,
    pub attempt_index: Option<i64>,
    pub phase: String,
    pub chunks: i64,
    pub ttft_ms: Option<f64>,
    pub output_chars: i64,
    pub thinking_chars: i64,
    pub key_label: Option<String>,
    pub proxy_label: Option<String>,
    pub tools_count: usize,
    pub input_chars: usize,
    pub image_count: usize,
    pub session_id: Option<String>,
    pub agent_id: Option<String>,
    pub parent_session_id: Option<String>,
    pub project_dir: Option<String>,
}

/// Parameters for updating an active in-flight entry on a new attempt.
pub struct InFlightAttemptUpdate<'a> {
    pub id: &'a str,
    pub attempt_index: i64,
    pub provider: &'a str,
    pub model_ref: &'a str,
    pub key_label: Option<String>,
    pub proxy_label: Option<String>,
    pub phase: &'a str,
}

/// Lock-light registry of requests currently executing in `mcc-proxy`.
#[derive(Clone, Default)]
pub struct InFlightRegistry {
    origin: Option<Instant>,
    entries: Arc<Mutex<Vec<InFlightEntry>>>,
}

impl InFlightRegistry {
    pub fn new() -> Self {
        Self {
            origin: Some(Instant::now()),
            entries: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn insert(&self, entry: InFlightEntry) {
        let mut guard = self.entries.lock().expect("inflight lock");
        guard.push(entry);
    }

    pub fn update_attempt(&self, upd: InFlightAttemptUpdate<'_>) {
        let mut guard = self.entries.lock().expect("inflight lock");
        if let Some(entry) = guard.iter_mut().find(|e| e.id == upd.id) {
            entry.attempt_index = Some(upd.attempt_index);
            entry.provider = Some(upd.provider.to_string());
            entry.model_ref = Some(upd.model_ref.to_string());
            entry.key_label = upd.key_label;
            entry.proxy_label = upd.proxy_label;
            entry.phase = upd.phase.to_string();
            entry.phase_since_mono = Instant::now();
        }
    }

    pub fn mark_stream_chunk(&self, id: &str, delta_chars: i64, ttft_ms: Option<f64>) {
        let mut guard = self.entries.lock().expect("inflight lock");
        if let Some(entry) = guard.iter_mut().find(|e| e.id == id) {
            if entry.phase != "streaming" {
                entry.phase = "streaming".to_string();
                entry.phase_since_mono = Instant::now();
            }
            if entry.ttft_ms.is_none() {
                entry.ttft_ms = ttft_ms;
            }
            entry.chunks += 1;
            entry.output_chars += delta_chars;
        }
    }

    pub fn remove(&self, id: &str) {
        let mut guard = self.entries.lock().expect("inflight lock");
        guard.retain(|e| e.id != id);
    }

    pub fn rows_json(&self) -> Vec<Value> {
        let origin = self.origin.unwrap_or_else(Instant::now);
        let now = Instant::now();
        let guard = self.entries.lock().expect("inflight lock");
        guard
            .iter()
            .map(|e| {
                let phase_since = e.phase_since_mono.saturating_duration_since(origin).as_secs_f64();
                let phase_elapsed_ms = now.saturating_duration_since(e.phase_since_mono).as_secs_f64() * 1000.0;
                json!({
                    "id": e.id,
                    "age_s": (now.saturating_duration_since(e.started_mono).as_secs_f64() * 1000.0).round() / 1000.0,
                    "endpoint": e.endpoint,
                    "protocol": e.protocol,
                    "stream": e.stream,
                    "harness": e.harness,
                    "requested_model": e.requested_model,
                    "attempt_index": e.attempt_index,
                    "provider": e.provider,
                    "model_ref": e.model_ref,
                    "phase": e.phase,
                    "phase_since": (phase_since * 1000.0).round() / 1000.0,
                    "phase_elapsed_ms": (phase_elapsed_ms * 10.0).round() / 10.0,
                    "describe_hops": 0,
                    "observed": e.chunks > 0,
                    "ttft_ms": e.ttft_ms.map(|v| (v * 10.0).round() / 10.0),
                    "first_content_ms": Value::Null,
                    "output_chars": if e.chunks > 0 { Value::from(e.output_chars) } else { Value::Null },
                    "thinking_chars": Value::Null,
                    "chunks_to_client": e.chunks,
                    "last_chunk_age_s": Value::Null,
                    "waited_s": 0.0,
                    "attempt_tries": e.attempt_index,
                    "last_try_status": Value::Null,
                    "last_try_error_kind": Value::Null,
                    "key_label": e.key_label,
                    "proxy_label": e.proxy_label,
                    "tools_count": e.tools_count,
                    "input_chars": e.input_chars,
                    "image_count": e.image_count,
                    "session_id": e.session_id,
                    "session_short": e.session_id.as_deref().map(|s| s.chars().take(8).collect::<String>()),
                    "agent_id": e.agent_id,
                    "parent_session_id": e.parent_session_id,
                    "project_dir": e.project_dir,
                    "project_short": e.project_dir.as_deref().and_then(|p| Path::new(p).file_name().and_then(|n| n.to_str())),
                    "project_dir_pending": false,
                    "origin_source": "rust_gateway",
                })
            })
            .collect()
    }
}

pub fn now_unix_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

pub fn sha256_text_hex(text: &str) -> String {
    sha256_bytes_hex(text.as_bytes())
}

pub struct ClientRequestMeta {
    pub harness: Option<String>,
    pub session_id: Option<String>,
    pub agent_id: Option<String>,
    pub parent_session_id: Option<String>,
    pub project_dir: Option<String>,
    pub captured_headers: Option<Value>,
}

pub fn extract_client_meta(headers: &HeaderMap) -> ClientRequestMeta {
    extract_client_meta_with_settings(headers, None, None)
}

pub fn extract_client_meta_with_settings(
    headers: &HeaderMap,
    body: Option<&Value>,
    settings: Option<&SettingsSnapshot>,
) -> ClientRequestMeta {
    let ua = headers
        .get("user-agent")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let ua_lower = ua.to_ascii_lowercase();
    let harness = if let Some(explicit) = headers.get("x-mcc-harness").and_then(|v| v.to_str().ok())
    {
        Some(explicit.trim().to_string())
    } else if ua_lower.contains("claude") {
        Some("claude_code".to_string())
    } else if ua_lower.contains("codex") {
        Some("codex".to_string())
    } else if ua_lower.contains("opencode") {
        Some("opencode".to_string())
    } else if ua_lower.contains("crush") {
        Some("crush".to_string())
    } else if ua_lower.contains("gemini") {
        Some("gemini".to_string())
    } else {
        None
    };

    let capture_session = settings.is_none_or(|s| s.request_log_capture_session);
    let capture_folder = settings.is_none_or(|s| s.request_log_capture_folder);

    let session_id = if capture_session {
        headers
            .get("x-claude-code-session-id")
            .or_else(|| headers.get("x-session-id"))
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    } else {
        None
    };
    let agent_id = if capture_session {
        headers
            .get("x-claude-code-agent-id")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    } else {
        None
    };
    let parent_session_id = if capture_session {
        headers
            .get("x-claude-code-parent-session-id")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    } else {
        None
    };

    let project_dir = if capture_folder {
        headers
            .get("x-mcc-cwd")
            .or_else(|| headers.get("x-claude-code-cwd"))
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| body.and_then(extract_working_directory_from_body))
    } else {
        None
    };

    let mut header_map = BTreeMap::new();
    for (name, val) in headers.iter() {
        let lower = name.as_str().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "authorization" | "x-api-key" | "cookie" | "set-cookie" | "proxy-authorization"
        ) {
            continue;
        }
        if let Ok(s) = val.to_str() {
            header_map.insert(lower, Value::String(s.to_string()));
        }
    }
    let captured_headers = if header_map.is_empty() {
        None
    } else {
        Some(serde_json::to_value(header_map).unwrap_or(Value::Null))
    };

    ClientRequestMeta {
        harness,
        session_id,
        agent_id,
        parent_session_id,
        project_dir,
        captured_headers,
    }
}

fn extract_working_directory_from_body(body: &Value) -> Option<String> {
    let summary = extract_input_text_summary(body);
    for line in summary.lines() {
        let trimmed = line.trim();
        for prefix in [
            "Primary working directory:",
            "Working directory:",
            "Current working directory:",
        ] {
            if let Some(rest) = trimmed.strip_prefix(prefix) {
                let cand = rest.trim().trim_end_matches('.');
                if !cand.is_empty() {
                    return Some(cand.to_string());
                }
            }
        }
    }
    None
}

pub fn extract_request_params_json(body: &Value) -> Option<Value> {
    let obj = body.as_object()?;
    let mut out = Map::new();
    for key in [
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
        "temperature",
        "top_p",
        "top_k",
        "frequency_penalty",
        "presence_penalty",
        "seed",
        "stop",
        "stop_sequences",
        "thinking",
        "reasoning",
        "reasoning_effort",
        "service_tier",
    ] {
        if let Some(val) = obj.get(key)
            && !val.is_null()
        {
            out.insert(key.to_string(), val.clone());
        }
    }
    (!out.is_empty()).then_some(Value::Object(out))
}

fn parse_data_url_image(url: &str) -> Option<(Option<String>, &str)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(";base64,")?;
    let mime = meta.trim();
    let media_type = (!mime.is_empty()).then(|| mime.to_ascii_lowercase());
    Some((media_type, data))
}

fn capture_image_block(kind: &str, block: &Value) -> CapturedImageInput {
    if let Some(source) = block.get("source").and_then(Value::as_object) {
        let media_type = source
            .get("media_type")
            .and_then(Value::as_str)
            .map(str::to_string);
        if let Some(data) = source
            .get("data")
            .or_else(|| source.get("base64"))
            .and_then(Value::as_str)
        {
            if let Some((raw, dims)) = decode_base64_and_dimensions(data) {
                return CapturedImageInput {
                    sha256: sha256_bytes_hex(&raw),
                    kind: kind.to_string(),
                    media_type,
                    source_bytes: Some(raw.len() as i64),
                    width: dims.map(|d| i64::from(d.width)),
                    height: dims.map(|d| i64::from(d.height)),
                    ..CapturedImageInput::default()
                };
            }
            return CapturedImageInput {
                sha256: sha256_text_hex(data),
                kind: kind.to_string(),
                media_type,
                ..CapturedImageInput::default()
            };
        }
        if let Some(url) = source.get("url").and_then(Value::as_str) {
            if let Some((parsed_mime, data)) = parse_data_url_image(url)
                && let Some((raw, dims)) = decode_base64_and_dimensions(data)
            {
                return CapturedImageInput {
                    sha256: sha256_bytes_hex(&raw),
                    kind: kind.to_string(),
                    media_type: media_type.or(parsed_mime),
                    source_bytes: Some(raw.len() as i64),
                    width: dims.map(|d| i64::from(d.width)),
                    height: dims.map(|d| i64::from(d.height)),
                    ..CapturedImageInput::default()
                };
            }
            return CapturedImageInput {
                sha256: sha256_text_hex(url),
                kind: kind.to_string(),
                media_type,
                ..CapturedImageInput::default()
            };
        }
        return CapturedImageInput {
            sha256: sha256_text_hex(""),
            kind: kind.to_string(),
            media_type,
            ..CapturedImageInput::default()
        };
    }

    let url = block
        .get("image_url")
        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
        .or_else(|| block.get("url").and_then(Value::as_str))
        .unwrap_or("");
    if let Some((parsed_mime, data)) = parse_data_url_image(url)
        && let Some((raw, dims)) = decode_base64_and_dimensions(data)
    {
        return CapturedImageInput {
            sha256: sha256_bytes_hex(&raw),
            kind: kind.to_string(),
            media_type: parsed_mime,
            source_bytes: Some(raw.len() as i64),
            width: dims.map(|d| i64::from(d.width)),
            height: dims.map(|d| i64::from(d.height)),
            ..CapturedImageInput::default()
        };
    }
    CapturedImageInput {
        sha256: sha256_text_hex(url),
        kind: kind.to_string(),
        ..CapturedImageInput::default()
    }
}

fn collect_visual_blocks(block: &Value, depth: usize, out: &mut Vec<CapturedImageInput>) {
    if depth > MAX_MEDIA_NESTING {
        return;
    }
    let ty = block.get("type").and_then(Value::as_str).unwrap_or("");
    if matches!(ty, "image" | "document" | "image_url" | "input_image") {
        out.push(capture_image_block(ty, block));
    } else if ty == "tool_result"
        && let Some(content) = block.get("content")
    {
        if let Some(nested) = content.as_array() {
            for inner in nested {
                collect_visual_blocks(inner, depth + 1, out);
            }
        } else if content.is_object() {
            collect_visual_blocks(content, depth + 1, out);
        }
    }
}

/// Extract `CapturedImageInput` records from a canonical Anthropic request payload.
pub fn extract_captured_images(canonical_anthropic: &Value) -> Vec<CapturedImageInput> {
    let Some(msgs) = canonical_anthropic
        .get("messages")
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for msg in msgs {
        let Some(arr) = msg.get("content").and_then(Value::as_array) else {
            continue;
        };
        for block in arr {
            collect_visual_blocks(block, 0, &mut out);
        }
    }
    out
}

pub fn count_request_images(canonical_anthropic: &Value) -> i64 {
    extract_captured_images(canonical_anthropic).len() as i64
}

/// Extract Anthropic `usage.cache_creation.{ephemeral_5m_input_tokens, ephemeral_1h_input_tokens}`.
pub fn extract_cache_write_split(usage: &Value) -> (Option<i64>, Option<i64>) {
    let Some(split) = usage.get("cache_creation").and_then(Value::as_object) else {
        return (None, None);
    };
    let five_min = split
        .get("ephemeral_5m_input_tokens")
        .and_then(Value::as_i64);
    let one_hour = split
        .get("ephemeral_1h_input_tokens")
        .and_then(Value::as_i64);
    (five_min, one_hour)
}

/// Token counts and optional reported / 1-hour write rate inputs for cost calculation.
#[derive(Debug, Clone, Copy, Default)]
pub struct CostUsageInput {
    pub reported_usd: Option<f64>,
    pub tokens_in: Option<i64>,
    pub tokens_out: Option<i64>,
    pub cache_read_tokens: Option<i64>,
    pub cache_write_tokens: Option<i64>,
    pub cache_write_1h_tokens: Option<i64>,
    pub cache_write_1h_price_per_million: Option<f64>,
}

/// Compute request cost in USD and its valid `cost_source` label (`cost.py::ALL_COST_SOURCES`).
///
/// `ModelMetaSnapshot.*_price` stores USD per **million** tokens (matching `CatalogueModel`).
pub fn compute_cost_usd(
    meta: Option<&ModelMetaSnapshot>,
    tokens_in: Option<i64>,
    tokens_out: Option<i64>,
    cache_read_tokens: Option<i64>,
    cache_write_tokens: Option<i64>,
) -> (Option<f64>, Option<String>) {
    compute_cost_usd_with_split(
        meta,
        CostUsageInput {
            tokens_in,
            tokens_out,
            cache_read_tokens,
            cache_write_tokens,
            ..CostUsageInput::default()
        },
    )
}

/// Compute cost with optional upstream-reported USD and 1-hour cache-write split.
pub fn compute_cost_usd_with_split(
    meta: Option<&ModelMetaSnapshot>,
    input: CostUsageInput,
) -> (Option<f64>, Option<String>) {
    if let Some(usd) = input.reported_usd {
        return (Some(usd), Some(COST_SOURCE_PROVIDER.to_string()));
    }
    let Some(m) = meta else {
        return (None, None);
    };
    let t_in = input.tokens_in.unwrap_or(0).max(0);
    let t_out = input.tokens_out.unwrap_or(0).max(0);
    let t_cr = input.cache_read_tokens.unwrap_or(0).max(0);
    let t_cw = input.cache_write_tokens.unwrap_or(0).max(0);
    if t_in == 0 && t_out == 0 && t_cr == 0 && t_cw == 0 {
        return (None, None);
    }
    // `RateCard.covers`: every non-zero token counter must have a stated rate.
    if (t_in > 0 && m.input_price.is_none())
        || (t_out > 0 && m.output_price.is_none())
        || (t_cr > 0 && m.cache_read_price.is_none())
        || (t_cw > 0 && m.cache_write_price.is_none())
    {
        return (None, None);
    }

    let one_hour = match input.cache_write_1h_tokens {
        Some(v) if v > 0 && t_cw > 0 => v.min(t_cw),
        _ => 0,
    };
    let in_p = m.input_price.unwrap_or(0.0);
    let out_p = m.output_price.unwrap_or(0.0);
    let cr_p = m.cache_read_price.unwrap_or(0.0);
    let cw_p = m.cache_write_price.unwrap_or(0.0);

    if one_hour > 0 {
        let Some(rate_1h) = input.cache_write_1h_price_per_million else {
            return (None, Some(COST_SOURCE_UNPRICED_1H_WRITE.to_string()));
        };
        let five_min = t_cw - one_hour;
        let total = ((t_in as f64) * in_p
            + (t_out as f64) * out_p
            + (t_cr as f64) * cr_p
            + (five_min as f64) * cw_p
            + (one_hour as f64) * rate_1h)
            / TOKENS_PER_MILLION;
        return (Some(total), Some(COST_SOURCE_MODELS_DEV.to_string()));
    }

    let total = ((t_in as f64) * in_p
        + (t_out as f64) * out_p
        + (t_cr as f64) * cr_p
        + (t_cw as f64) * cw_p)
        / TOKENS_PER_MILLION;
    (Some(total), Some(COST_SOURCE_MODELS_DEV.to_string()))
}

pub fn extract_input_text_summary(body: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(sys) = body.get("system") {
        if let Some(s) = sys.as_str() {
            if !s.is_empty() {
                parts.push(s.to_string());
            }
        } else if let Some(arr) = sys.as_array() {
            for b in arr {
                if let Some(t) = b.get("text").and_then(Value::as_str)
                    && !t.is_empty()
                {
                    parts.push(t.to_string());
                }
            }
        }
    }
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        for msg in msgs {
            if let Some(c) = msg.get("content") {
                if let Some(s) = c.as_str() {
                    if !s.is_empty() {
                        parts.push(s.to_string());
                    }
                } else if let Some(arr) = c.as_array() {
                    for b in arr {
                        if let Some(t) = b.get("text").and_then(Value::as_str)
                            && !t.is_empty()
                        {
                            parts.push(t.to_string());
                        }
                    }
                }
            }
        }
    } else if let Some(input) = body.get("input") {
        if let Some(s) = input.as_str() {
            if !s.is_empty() {
                parts.push(s.to_string());
            }
        } else if let Some(arr) = input.as_array() {
            for item in arr {
                if let Some(t) = item.get("text").and_then(Value::as_str)
                    && !t.is_empty()
                {
                    parts.push(t.to_string());
                } else if let Some(c) = item.get("content").and_then(Value::as_str)
                    && !c.is_empty()
                {
                    parts.push(c.to_string());
                }
            }
        }
    }
    parts.join("\n")
}

pub fn extract_anthropic_output_summary(msg: &Value) -> (String, String, Vec<Value>) {
    let mut text_parts = Vec::new();
    let mut thinking_parts = Vec::new();
    let mut tool_calls = Vec::new();

    if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
        for block in blocks {
            match block.get("type").and_then(Value::as_str).unwrap_or("") {
                "text" => {
                    if let Some(t) = block.get("text").and_then(Value::as_str) {
                        text_parts.push(t.to_string());
                    }
                }
                "thinking" => {
                    if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                        thinking_parts.push(t.to_string());
                    }
                }
                "tool_use" => {
                    tool_calls.push(json!({
                        "id": block.get("id").cloned().unwrap_or(Value::Null),
                        "name": block.get("name").cloned().unwrap_or(Value::Null),
                        "input": block.get("input").cloned().unwrap_or(Value::Null),
                    }));
                }
                _ => {}
            }
        }
    }

    (text_parts.join(""), thinking_parts.join("\n"), tool_calls)
}

pub struct TelemetryRecordParams {
    pub request_id: String,
    pub endpoint: String,
    pub protocol: String,
    pub requested_model: Option<String>,
    pub provider: Option<String>,
    pub resolved_model: Option<String>,
    pub route_attempt: Option<i64>,
    pub route_primary_model: Option<String>,
    pub route_chain: Option<String>,
    pub route_diverted_from: Option<String>,
    pub route_diversion: Option<String>,
    pub stream: bool,
    pub capture_bodies: bool,
    pub input_text: String,
    pub output_text: String,
    pub thinking_text: String,
    pub tool_calls: Vec<Value>,
    pub reasoning: Option<String>,
    pub requested_reasoning: Option<String>,
    pub reasoning_adaptation: Option<String>,
    pub reasoning_adaptation_kind: Option<String>,
    pub params: Option<Value>,
    pub headers: Option<Value>,
    pub tokens_in: Option<i64>,
    pub tokens_out: Option<i64>,
    pub est_tokens_in: Option<i64>,
    pub input_image_count: Option<i64>,
    pub image_delivery: Option<String>,
    pub images: Vec<CapturedImageInput>,
    pub cache_read_tokens: Option<i64>,
    pub cache_write_tokens: Option<i64>,
    pub cache_write_5m_tokens: Option<i64>,
    pub cache_write_1h_tokens: Option<i64>,
    pub reasoning_tokens: Option<i64>,
    pub ttft_ms: Option<f64>,
    pub ttft_winner_ms: Option<f64>,
    pub duration_ms: f64,
    pub status: String,
    pub error_kind: Option<String>,
    pub error_message: Option<String>,
    pub key_index: Option<i64>,
    pub key_label: Option<String>,
    pub optimization: Option<String>,
    pub optimization_tokens_saved: Option<i64>,
    pub cost_usd: Option<f64>,
    pub cost_source: Option<String>,
    pub harness: Option<String>,
    pub session_id: Option<String>,
    pub agent_id: Option<String>,
    pub parent_session_id: Option<String>,
    pub project_dir: Option<String>,
    pub keepalive_frames: Option<i64>,
    pub tools: Vec<Value>,
    pub attempts: Vec<RouteAttemptInput>,
}

impl Default for TelemetryRecordParams {
    fn default() -> Self {
        Self {
            request_id: String::new(),
            endpoint: String::new(),
            protocol: String::new(),
            requested_model: None,
            provider: None,
            resolved_model: None,
            route_attempt: None,
            route_primary_model: None,
            route_chain: None,
            route_diverted_from: None,
            route_diversion: None,
            stream: false,
            capture_bodies: true,
            input_text: String::new(),
            output_text: String::new(),
            thinking_text: String::new(),
            tool_calls: Vec::new(),
            reasoning: None,
            requested_reasoning: None,
            reasoning_adaptation: None,
            reasoning_adaptation_kind: None,
            params: None,
            headers: None,
            tokens_in: None,
            tokens_out: None,
            est_tokens_in: None,
            input_image_count: None,
            image_delivery: None,
            images: Vec::new(),
            cache_read_tokens: None,
            cache_write_tokens: None,
            cache_write_5m_tokens: None,
            cache_write_1h_tokens: None,
            reasoning_tokens: None,
            ttft_ms: None,
            ttft_winner_ms: None,
            duration_ms: 0.0,
            status: String::new(),
            error_kind: None,
            error_message: None,
            key_index: None,
            key_label: None,
            optimization: None,
            optimization_tokens_saved: None,
            cost_usd: None,
            cost_source: None,
            harness: None,
            session_id: None,
            agent_id: None,
            parent_session_id: None,
            project_dir: None,
            keepalive_frames: None,
            tools: Vec::new(),
            attempts: Vec::new(),
        }
    }
}

pub fn build_request_record(p: TelemetryRecordParams) -> RequestRecord {
    let ts_epoch = now_unix_seconds();
    let ts_iso = Some(format_utc_iso(ts_epoch));
    let input_chars = Some(p.input_text.chars().count() as i64);
    let output_chars = Some(p.output_text.chars().count() as i64);
    let input_sha256 = if p.input_text.is_empty() {
        None
    } else {
        Some(sha256_text_hex(&p.input_text))
    };
    let output_sha256 = if p.output_text.is_empty() {
        None
    } else {
        Some(sha256_text_hex(&p.output_text))
    };
    let thinking_chars = if p.thinking_text.is_empty() {
        None
    } else {
        Some(p.thinking_text.chars().count() as i64)
    };
    let tool_call_count = if p.tool_calls.is_empty() {
        None
    } else {
        Some(p.tool_calls.len() as i64)
    };

    let (input_text, output_text, thinking_text, tool_calls) = if p.capture_bodies {
        (
            (!p.input_text.is_empty()).then_some(p.input_text),
            (!p.output_text.is_empty()).then_some(p.output_text),
            (!p.thinking_text.is_empty()).then_some(p.thinking_text),
            (!p.tool_calls.is_empty()).then_some(Value::Array(p.tool_calls)),
        )
    } else {
        (None, None, None, None)
    };

    let input_image_count = p
        .input_image_count
        .or_else(|| (!p.images.is_empty()).then_some(p.images.len() as i64));

    RequestRecord {
        id: p.request_id,
        ts_epoch,
        ts_iso,
        endpoint: p.endpoint,
        protocol: p.protocol,
        requested_model: p.requested_model,
        provider: p.provider,
        resolved_model: p.resolved_model,
        route_attempt: p.route_attempt,
        route_primary_model: p.route_primary_model,
        route_chain: p.route_chain,
        route_diverted_from: p.route_diverted_from,
        route_diversion: p.route_diversion,
        stream: p.stream,
        input_text,
        output_text,
        input_sha256,
        output_sha256,
        input_chars,
        output_chars,
        reasoning: p.reasoning,
        requested_reasoning: p.requested_reasoning,
        reasoning_adaptation: p.reasoning_adaptation,
        reasoning_adaptation_kind: p.reasoning_adaptation_kind,
        params: p.params,
        headers: p.headers,
        tokens_in: p.tokens_in,
        tokens_out: p.tokens_out,
        est_tokens_in: p.est_tokens_in,
        input_image_count,
        image_delivery: p.image_delivery,
        images: p.images,
        cache_read_tokens: p.cache_read_tokens,
        cache_write_tokens: p.cache_write_tokens,
        cache_write_5m_tokens: p.cache_write_5m_tokens,
        cache_write_1h_tokens: p.cache_write_1h_tokens,
        reasoning_tokens: p.reasoning_tokens,
        ttft_ms: p.ttft_ms,
        ttft_winner_ms: p.ttft_winner_ms.or(p.ttft_ms),
        duration_ms: Some(p.duration_ms),
        status: p.status,
        error_kind: p.error_kind,
        error_message: p.error_message,
        key_index: p.key_index,
        key_label: p.key_label,
        thinking_text,
        thinking_chars,
        tool_calls,
        tool_call_count,
        optimization: p.optimization,
        optimization_tokens_saved: p.optimization_tokens_saved,
        cost_usd: p.cost_usd,
        cost_source: p.cost_source,
        harness: p.harness,
        session_id: p.session_id,
        agent_id: p.agent_id,
        parent_session_id: p.parent_session_id,
        project_dir: p.project_dir,
        origin_source: Some("rust_gateway".to_string()),
        keepalive_frames: p.keepalive_frames,
        tools: if p.capture_bodies {
            deduplicate_tools(p.tools)
        } else {
            Vec::new()
        },
        attempts: p.attempts,
        ..RequestRecord::default()
    }
}

fn deduplicate_tools(tools: Vec<Value>) -> Vec<Value> {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(tools.len());
    for tool in tools {
        let key = serde_json::to_string(&tool).unwrap_or_default();
        if seen.insert(key) {
            out.push(tool);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_meta() -> ModelMetaSnapshot {
        ModelMetaSnapshot {
            kind: "chat".to_string(),
            display_name: Some("Claude Sonnet".to_string()),
            context_length: Some(200_000),
            max_output_tokens: Some(8192),
            supports_vision: Some(true),
            supports_tool_calls: Some(true),
            reasoning: None,
            input_price: Some(3.0),
            output_price: Some(15.0),
            cache_read_price: Some(0.3),
            cache_write_price: Some(3.75),
            supported_parameters: None,
            default_parameters: None,
            declared_surfaces: Vec::new(),
            ..ModelMetaSnapshot::default()
        }
    }

    #[test]
    fn compute_cost_divides_per_million_and_emits_valid_cost_source() {
        let meta = sample_meta();
        let (cost, src) = compute_cost_usd(
            Some(&meta),
            Some(1_000_000),
            Some(200_000),
            Some(500_000),
            Some(100_000),
        );
        // 3.0 + 3.0 + 0.15 + 0.375 = 6.525 USD (not 6_525_000 USD!)
        let usd = cost.expect("cost present");
        assert!((usd - 6.525).abs() < 1e-9, "unexpected cost: {usd}");
        let source = src.expect("source present");
        assert_eq!(source, COST_SOURCE_MODELS_DEV);
        assert!(ALL_COST_SOURCES.contains(&source.as_str()));
    }

    #[test]
    fn compute_cost_respects_covers_free_models_and_1h_write_split() {
        let mut partial = sample_meta();
        partial.cache_read_price = None;
        // Missing cache_read_price when cache_read_tokens > 0 must yield (None, None)
        assert_eq!(
            compute_cost_usd(Some(&partial), Some(1000), Some(500), Some(100), None),
            (None, None)
        );
        // Without cache_read_tokens, it still prices cleanly
        let (usd, src) = compute_cost_usd(Some(&partial), Some(1000), Some(500), Some(0), None);
        assert!((usd.unwrap() - (0.003 + 0.0075)).abs() < 1e-9);
        assert_eq!(src.as_deref(), Some(COST_SOURCE_MODELS_DEV));

        // 1h write without 1h rate -> (None, Some("unpriced_1h_write"))
        let meta = sample_meta();
        let (usd_1h, src_1h) = compute_cost_usd_with_split(
            Some(&meta),
            CostUsageInput {
                tokens_in: Some(1_000),
                tokens_out: Some(500),
                cache_write_tokens: Some(200),
                cache_write_1h_tokens: Some(150),
                ..CostUsageInput::default()
            },
        );
        assert_eq!(usd_1h, None);
        assert_eq!(src_1h.as_deref(), Some(COST_SOURCE_UNPRICED_1H_WRITE));

        // 1h write WITH 1h rate -> prices 50 at 5m rate (3.75/M) and 150 at 1h rate (6.0/M)
        let (usd_1h_ok, src_1h_ok) = compute_cost_usd_with_split(
            Some(&meta),
            CostUsageInput {
                tokens_in: Some(1_000_000),
                tokens_out: Some(0),
                cache_write_tokens: Some(200_000),
                cache_write_1h_tokens: Some(150_000),
                cache_write_1h_price_per_million: Some(6.0),
                ..CostUsageInput::default()
            },
        );
        let expected = 3.0 + (50_000.0 * 3.75 + 150_000.0 * 6.0) / 1_000_000.0;
        assert!((usd_1h_ok.unwrap() - expected).abs() < 1e-9);
        assert_eq!(src_1h_ok.as_deref(), Some(COST_SOURCE_MODELS_DEV));

        // Reported cost takes precedence as "provider"
        let (rep_usd, rep_src) = compute_cost_usd_with_split(
            Some(&meta),
            CostUsageInput {
                reported_usd: Some(0.042),
                tokens_in: Some(100),
                ..CostUsageInput::default()
            },
        );
        assert_eq!(rep_usd, Some(0.042));
        assert_eq!(rep_src.as_deref(), Some(COST_SOURCE_PROVIDER));
    }

    #[test]
    fn extracts_cache_write_split_images_and_diversion_fields() {
        let usage = json!({
            "input_tokens": 100,
            "output_tokens": 50,
            "cache_creation_input_tokens": 300,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 100,
                "ephemeral_1h_input_tokens": 200
            }
        });
        assert_eq!(extract_cache_write_split(&usage), (Some(100), Some(200)));

        // Minimal 1x1 PNG base64
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&16u32.to_be_bytes());
        png.extend_from_slice(&32u32.to_be_bytes());
        use mcc_wire::image_tokens::decode_base64_and_dimensions;
        let encoded = {
            // Simple base64 encoder test via known literal or roundtrip check
            let literal = "iVBORw0KGgoAAAANSUhEUgAAABAAAAAgCAYAAAA=";
            assert!(decode_base64_and_dimensions(literal).is_some());
            literal
        };

        let body = json!({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": encoded}},
                        {"type": "tool_result", "tool_use_id": "t1", "content": [
                            {"type": "image_url", "image_url": {"url": "https://example.invalid/pic.png"}}
                        ]}
                    ]
                }
            ]
        });
        let imgs = extract_captured_images(&body);
        assert_eq!(imgs.len(), 2);
        assert_eq!(imgs[0].kind, "image");
        assert_eq!(imgs[0].media_type.as_deref(), Some("image/png"));
        assert_eq!(imgs[0].width, Some(16));
        assert_eq!(imgs[0].height, Some(32));
        assert_eq!(imgs[1].kind, "image_url");
        assert_eq!(imgs[1].sha256.len(), 64);

        let rec = build_request_record(TelemetryRecordParams {
            request_id: "req-1".to_string(),
            endpoint: "/v1/messages".to_string(),
            protocol: "anthropic".to_string(),
            route_diverted_from: Some("deepseek/deepseek-chat".to_string()),
            route_diversion: Some("vision_unavailable".to_string()),
            cache_write_5m_tokens: Some(100),
            cache_write_1h_tokens: Some(200),
            images: imgs,
            ..TelemetryRecordParams::default()
        });
        assert_eq!(
            rec.route_diverted_from.as_deref(),
            Some("deepseek/deepseek-chat")
        );
        assert_eq!(rec.route_diversion.as_deref(), Some("vision_unavailable"));
        assert_eq!(rec.cache_write_5m_tokens, Some(100));
        assert_eq!(rec.cache_write_1h_tokens, Some(200));
        assert_eq!(rec.input_image_count, Some(2));
        assert_eq!(rec.images.len(), 2);
    }
}

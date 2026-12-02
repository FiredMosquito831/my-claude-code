//! Asynchronous request telemetry persistence backed by `mcc-sqlite`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::HeaderMap;
use mcc_sqlite::store::{RequestLogStore, RequestRecord, RouteAttemptInput, format_utc_iso};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// Lazily initialized handle to `mcc_sqlite::RequestLogStore`.
#[derive(Clone)]
pub struct TelemetryRecorder {
    store: Arc<Mutex<Option<Arc<RequestLogStore>>>>,
    explicit_db_path: Option<PathBuf>,
    opened_path: Arc<Mutex<Option<PathBuf>>>,
}

impl TelemetryRecorder {
    pub fn new(explicit_db_path: Option<PathBuf>) -> Self {
        let recorder = Self {
            store: Arc::new(Mutex::new(None)),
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
                Some(arc)
            }
            Err(_) => None,
        }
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

        if let Some(s) = store {
            let _ = s.enqueue(record);
        }
    }

    pub fn flush_and_close(&self) {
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

pub fn now_unix_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn sha256_text_hex(text: &str) -> String {
    let digest = Sha256::digest(text.as_bytes());
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

pub struct ClientRequestMeta {
    pub harness: Option<String>,
    pub session_id: Option<String>,
}

pub fn extract_client_meta(headers: &HeaderMap) -> ClientRequestMeta {
    let ua = headers
        .get("user-agent")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let harness = if let Some(explicit) = headers.get("x-mcc-harness").and_then(|v| v.to_str().ok())
    {
        Some(explicit.trim().to_string())
    } else if ua.to_ascii_lowercase().contains("claude") {
        Some("claude_code".to_string())
    } else if ua.to_ascii_lowercase().contains("codex") {
        Some("codex".to_string())
    } else if ua.to_ascii_lowercase().contains("opencode") {
        Some("opencode".to_string())
    } else {
        None
    };

    let session_id = headers
        .get("x-claude-code-session-id")
        .or_else(|| headers.get("x-session-id"))
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    ClientRequestMeta {
        harness,
        session_id,
    }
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

#[derive(Default)]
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
    pub stream: bool,
    pub input_text: String,
    pub output_text: String,
    pub thinking_text: String,
    pub tool_calls: Vec<Value>,
    pub tokens_in: Option<i64>,
    pub tokens_out: Option<i64>,
    pub cache_read_tokens: Option<i64>,
    pub cache_write_tokens: Option<i64>,
    pub ttft_ms: Option<f64>,
    pub duration_ms: f64,
    pub status: String,
    pub error_kind: Option<String>,
    pub error_message: Option<String>,
    pub key_index: Option<i64>,
    pub key_label: Option<String>,
    pub harness: Option<String>,
    pub session_id: Option<String>,
    pub tools: Vec<Value>,
    pub attempts: Vec<RouteAttemptInput>,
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
        stream: p.stream,
        input_text: if p.input_text.is_empty() {
            None
        } else {
            Some(p.input_text)
        },
        output_text: if p.output_text.is_empty() {
            None
        } else {
            Some(p.output_text)
        },
        input_sha256,
        output_sha256,
        input_chars,
        output_chars,
        tokens_in: p.tokens_in,
        tokens_out: p.tokens_out,
        cache_read_tokens: p.cache_read_tokens,
        cache_write_tokens: p.cache_write_tokens,
        ttft_ms: p.ttft_ms,
        ttft_winner_ms: p.ttft_ms,
        duration_ms: Some(p.duration_ms),
        status: p.status,
        error_kind: p.error_kind,
        error_message: p.error_message,
        key_index: p.key_index,
        key_label: p.key_label,
        thinking_text: if p.thinking_text.is_empty() {
            None
        } else {
            Some(p.thinking_text)
        },
        thinking_chars,
        tool_calls: if p.tool_calls.is_empty() {
            None
        } else {
            Some(Value::Array(p.tool_calls))
        },
        tool_call_count,
        harness: p.harness,
        session_id: p.session_id,
        tools: deduplicate_tools(p.tools),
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

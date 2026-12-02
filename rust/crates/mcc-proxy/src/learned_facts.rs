//! Persistent `learned_facts.json` loader, TTL filter, and atomic writer.
//!
//! Mirrors `providers/recovery/store.py` and `providers/recovery/facts.py` so
//! `mcc-proxy` honours facts learned by Python (and persists new facts learned
//! during Rust-native retry/recovery walks).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use mcc_core::owner_only::write_owner_only_bytes;
use mcc_route::reasoning_gating::ReasoningEffort;
use mcc_route::recovery::{
    ALLOWED_FACT_KINDS, FACT_EFFORT_ENUM, FACT_EFFORT_VALUE_REJECTED,
    FACT_HISTORY_THINKING_REJECTED, FACT_MODEL_WITHHELD, FACT_OUTPUT_CAP,
    FACT_PREFERRED_SURFACE_REFUSED, FACT_PROMPT_CACHE_LIFETIME_REFUSED,
    FACT_REASONING_FIELD_REJECTED, FACT_RESPONSE_SURFACE, FACT_RESPONSES_REASONING_ITEM_REJECTED,
    FACT_RESPONSES_TOOL_CHOICE_AUTO_ONLY, FACT_RESPONSES_TOOLS_MAX_COUNT,
    FACT_STREAM_USAGE_UNSUPPORTED, FACT_STRUCTURED_OUTPUT_UNSUPPORTED, fact_ttl_seconds,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const DOCUMENT_VERSION: u32 = 1;
const LEARNED_FACTS_FILENAME: &str = "learned_facts.json";
const MAX_EVIDENCE_CHARS: usize = 240;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LearnedFactRow {
    pub provider_id: String,
    pub model_id: String,
    pub fact_kind: String,
    #[serde(default)]
    pub detail: String,
    #[serde(default)]
    pub value: Value,
    #[serde(default = "default_source")]
    pub source: String,
    #[serde(default)]
    pub evidence: String,
    #[serde(default)]
    pub first_seen_at: String,
    #[serde(default)]
    pub last_confirmed_at: String,
}

fn default_source() -> String {
    "rejection".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LearnedFactsDocument {
    #[serde(default = "default_version")]
    version: u32,
    #[serde(default)]
    facts: Vec<LearnedFactRow>,
}

fn default_version() -> u32 {
    DOCUMENT_VERSION
}

/// Active (unexpired) learned facts view for one `(provider_id, model_id)`.
#[derive(Debug, Clone, Default)]
pub struct ModelLearnedFacts {
    pub output_cap: Option<u64>,
    pub rejected_reasoning_fields: HashSet<String>,
    pub rejected_efforts: HashSet<ReasoningEffort>,
    pub effort_enum: Option<Vec<ReasoningEffort>>,
    pub history_thinking_rejected: bool,
    pub responses_reasoning_item_rejected: bool,
    pub structured_output_unsupported: bool,
    pub stream_usage_unsupported: bool,
    pub responses_tools_max_count: Option<usize>,
    pub responses_tool_choice_auto_only: bool,
    pub response_surface: Option<String>,
    pub refused_surfaces: HashSet<String>,
    pub refused_cache_ttls: HashSet<String>,
    pub model_withheld: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    modified: Option<SystemTime>,
    len: u64,
}

#[derive(Default)]
struct StoreInner {
    config_dir: Option<PathBuf>,
    stamp: Option<FileStamp>,
    facts: Vec<LearnedFactRow>,
}

/// Thread-safe cache and persistence handle for `<config_dir>/learned_facts.json`.
#[derive(Clone, Default)]
pub struct LearnedFactsStore {
    inner: Arc<Mutex<StoreInner>>,
}

/// Parameters for recording one learned fact row.
pub struct RecordFactParams<'a> {
    pub config_dir: Option<&'a Path>,
    pub provider_id: &'a str,
    pub model_id: &'a str,
    pub fact_kind: &'a str,
    pub detail: &'a str,
    pub value: Value,
    pub source: &'a str,
    pub evidence: &'a str,
}

impl LearnedFactsStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn sync_dir(&self, config_dir: &Path) {
        let path = config_dir.join(LEARNED_FACTS_FILENAME);
        let stamp = read_stamp(&path);
        let mut guard = self.inner.lock().expect("learned facts lock");
        let dir_changed = guard.config_dir.as_deref() != Some(config_dir);
        if !dir_changed && stamp == guard.stamp {
            return;
        }
        guard.config_dir = Some(config_dir.to_path_buf());
        guard.stamp = stamp;
        guard.facts = load_facts_file(&path);
    }

    /// Return all non-expired facts merged for `(provider_id, model_id)` and `*`.
    pub fn for_model(&self, provider_id: &str, model_id: &str) -> ModelLearnedFacts {
        let guard = self.inner.lock().expect("learned facts lock");
        let now_s = now_unix_s();
        let mut out = ModelLearnedFacts::default();

        for row in &guard.facts {
            if row.provider_id != provider_id {
                continue;
            }
            if row.model_id != model_id && row.model_id != "*" {
                continue;
            }
            if is_expired(row, now_s) {
                continue;
            }
            apply_fact_row(&mut out, row);
        }
        out
    }

    /// Record a newly observed or rejected fact and atomically persist to `learned_facts.json`.
    pub fn record(&self, p: RecordFactParams<'_>) {
        if !ALLOWED_FACT_KINDS.contains(&p.fact_kind) {
            return;
        }
        let now_iso = current_utc_iso();
        let bounded_ev = bound_evidence(p.evidence);
        let mut guard = self.inner.lock().expect("learned facts lock");
        let target_dir = p
            .config_dir
            .map(Path::to_path_buf)
            .or_else(|| guard.config_dir.clone());

        if let Some(existing) = guard.facts.iter_mut().find(|r| {
            r.provider_id == p.provider_id
                && r.model_id == p.model_id
                && r.fact_kind == p.fact_kind
                && r.detail == p.detail
        }) {
            existing.value = p.value;
            existing.source = p.source.to_string();
            existing.evidence = bounded_ev;
            existing.last_confirmed_at = now_iso;
        } else {
            guard.facts.push(LearnedFactRow {
                provider_id: p.provider_id.to_string(),
                model_id: p.model_id.to_string(),
                fact_kind: p.fact_kind.to_string(),
                detail: p.detail.to_string(),
                value: p.value,
                source: p.source.to_string(),
                evidence: bounded_ev,
                first_seen_at: now_iso.clone(),
                last_confirmed_at: now_iso,
            });
        }

        if let Some(dir) = target_dir {
            let path = dir.join(LEARNED_FACTS_FILENAME);
            let doc = LearnedFactsDocument {
                version: DOCUMENT_VERSION,
                facts: guard.facts.clone(),
            };
            if let Ok(bytes) = serde_json::to_vec_pretty(&doc)
                && write_owner_only_bytes(&path, &bytes).is_ok()
            {
                guard.config_dir = Some(dir);
                guard.stamp = read_stamp(&path);
            }
        }
    }
}

fn apply_fact_row(out: &mut ModelLearnedFacts, row: &LearnedFactRow) {
    match row.fact_kind.as_str() {
        FACT_OUTPUT_CAP => {
            if let Some(cap) = row.value.as_u64().filter(|&v| v > 0) {
                out.output_cap = Some(out.output_cap.map_or(cap, |cur| cur.min(cap)));
            }
        }
        FACT_REASONING_FIELD_REJECTED => {
            if !row.detail.trim().is_empty() {
                out.rejected_reasoning_fields
                    .insert(row.detail.trim().to_ascii_lowercase());
            } else if let Some(field) = row.value.as_str()
                && !field.trim().is_empty()
            {
                out.rejected_reasoning_fields
                    .insert(field.trim().to_ascii_lowercase());
            }
        }
        FACT_EFFORT_VALUE_REJECTED => {
            let eff_raw = row
                .detail
                .split_once('=')
                .map(|(_, v)| v)
                .unwrap_or(row.detail.as_str());
            if let Some(eff) = ReasoningEffort::from_str_lossy(eff_raw) {
                out.rejected_efforts.insert(eff);
            }
        }
        FACT_EFFORT_ENUM => {
            if let Some(arr) = row.value.as_array() {
                let parsed: Vec<ReasoningEffort> = arr
                    .iter()
                    .filter_map(Value::as_str)
                    .filter_map(ReasoningEffort::from_str_lossy)
                    .collect();
                if !parsed.is_empty() {
                    out.effort_enum = Some(parsed);
                }
            }
        }
        FACT_HISTORY_THINKING_REJECTED => {
            if row.value.as_bool() == Some(true) {
                out.history_thinking_rejected = true;
            }
        }
        FACT_RESPONSES_REASONING_ITEM_REJECTED => {
            if row.value.as_bool() == Some(true) {
                out.responses_reasoning_item_rejected = true;
            }
        }
        FACT_STRUCTURED_OUTPUT_UNSUPPORTED => {
            if row.value.as_bool() == Some(true) {
                out.structured_output_unsupported = true;
            }
        }
        FACT_STREAM_USAGE_UNSUPPORTED => {
            if row.value.as_bool() == Some(true) {
                out.stream_usage_unsupported = true;
            }
        }
        FACT_RESPONSES_TOOLS_MAX_COUNT => {
            if let Some(cap) = row.value.as_u64() {
                let c = cap as usize;
                out.responses_tools_max_count =
                    Some(out.responses_tools_max_count.map_or(c, |cur| cur.min(c)));
            }
        }
        FACT_RESPONSES_TOOL_CHOICE_AUTO_ONLY => {
            if row.value.as_bool() == Some(true) {
                out.responses_tool_choice_auto_only = true;
            }
        }
        FACT_RESPONSE_SURFACE => {
            if let Some(surface) = row.value.as_str()
                && !surface.trim().is_empty()
            {
                out.response_surface = Some(surface.trim().to_ascii_lowercase());
            }
        }
        FACT_PREFERRED_SURFACE_REFUSED => {
            let s = if !row.detail.trim().is_empty() {
                row.detail.trim()
            } else {
                row.value.as_str().unwrap_or("")
            };
            if !s.is_empty() {
                out.refused_surfaces.insert(s.to_ascii_lowercase());
            }
        }
        FACT_PROMPT_CACHE_LIFETIME_REFUSED => {
            let ttl = if !row.detail.trim().is_empty() {
                row.detail.trim()
            } else {
                row.value.as_str().unwrap_or("")
            };
            if !ttl.is_empty() {
                out.refused_cache_ttls.insert(ttl.to_string());
            }
        }
        FACT_MODEL_WITHHELD => {
            if row.value.as_bool() == Some(true) {
                out.model_withheld = true;
            }
        }
        _ => {}
    }
}

fn load_facts_file(path: &Path) -> Vec<LearnedFactRow> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(doc) = serde_json::from_str::<LearnedFactsDocument>(&raw) else {
        return Vec::new();
    };
    if doc.version != DOCUMENT_VERSION {
        return Vec::new();
    }
    doc.facts
}

fn read_stamp(path: &Path) -> Option<FileStamp> {
    let meta = fs::metadata(path).ok()?;
    Some(FileStamp {
        modified: meta.modified().ok(),
        len: meta.len(),
    })
}

fn is_expired(row: &LearnedFactRow, now_s: f64) -> bool {
    let Some(ts) =
        parse_iso_unix_s(&row.last_confirmed_at).or_else(|| parse_iso_unix_s(&row.first_seen_at))
    else {
        return false;
    };
    let ttl = fact_ttl_seconds(&row.fact_kind);
    now_s - ts > ttl
}

fn now_unix_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn current_utc_iso() -> String {
    mcc_sqlite::store::format_utc_iso(now_unix_s())
}

fn parse_iso_unix_s(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.len() < 19 {
        return None;
    }
    let bytes = trimmed.as_bytes();
    if bytes.get(4) != Some(&b'-') || bytes.get(7) != Some(&b'-') {
        return None;
    }
    let year: i64 = trimmed[0..4].parse().ok()?;
    let month: i64 = trimmed[5..7].parse().ok()?;
    let day: i64 = trimmed[8..10].parse().ok()?;
    let hour: i64 = trimmed[11..13].parse().ok()?;
    let min: i64 = trimmed[14..16].parse().ok()?;
    let sec: i64 = trimmed[17..19].parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let days = days_from_civil(year, month, day);
    Some((days * 86400 + hour * 3600 + min * 60 + sec) as f64)
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - if m <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

fn bound_evidence(raw: &str) -> String {
    let clean = mcc_wire::anthropic::redact_sensitive_error_text(raw);
    let collapsed = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= MAX_EVIDENCE_CHARS {
        return collapsed;
    }
    let truncated: String = collapsed.chars().take(MAX_EVIDENCE_CHARS - 1).collect();
    format!("{truncated}…")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_iso_and_records_fact() {
        assert!(parse_iso_unix_s("2026-12-01T12:00:00Z").is_some());
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("mcc-lf-test-{nanos}"));
        let _ = fs::create_dir_all(&dir);

        let store = LearnedFactsStore::new();
        store.record(RecordFactParams {
            config_dir: Some(&dir),
            provider_id: "openai",
            model_id: "gpt-5",
            fact_kind: FACT_OUTPUT_CAP,
            detail: "",
            value: serde_json::json!(8192),
            source: "rejection",
            evidence: "max_tokens must be <= 8192",
        });

        let fresh_store = LearnedFactsStore::new();
        fresh_store.sync_dir(&dir);
        let loaded = fresh_store.for_model("openai", "gpt-5");
        assert_eq!(loaded.output_cap, Some(8192));

        let _ = fs::remove_dir_all(&dir);
    }
}

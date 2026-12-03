//! Persistent `learned_facts.json` loader, TTL filter, and atomic writer.
//!
//! Mirrors `providers/recovery/store.py` and `providers/recovery/facts.py` so
//! `mcc-proxy` honours facts learned by Python (and persists new facts learned
//! during Rust-native retry/recovery walks).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use mcc_core::owner_only::write_owner_only_bytes;
use mcc_route::reasoning_gating::ReasoningEffort;
use mcc_route::recovery::{
    ALLOWED_FACT_KINDS, ALLOWED_FACT_SOURCES, FACT_CLIENT_IDENTITY_REQUIRED, FACT_EFFORT_ENUM,
    FACT_EFFORT_VALUE_REJECTED, FACT_HISTORY_THINKING_REJECTED, FACT_MEDIA_ENCODING_REFUSED,
    FACT_MEDIA_ENDPOINT_REFUSED, FACT_MEDIA_ENDPOINT_SURFACE, FACT_MEDIA_PARAM_ENUM,
    FACT_MEDIA_PARAM_REFUSED, FACT_MEDIA_PARAM_REQUIRED, FACT_MODEL_WITHHELD, FACT_MODELS_ETAG,
    FACT_OUTPUT_CAP, FACT_PREFERRED_SURFACE_REFUSED, FACT_PROMPT_CACHE_LIFETIME_REFUSED,
    FACT_REASONING_CHANNEL, FACT_REASONING_FIELD_REJECTED, FACT_RESPONSE_SURFACE,
    FACT_RESPONSES_REASONING_ITEM_REJECTED, FACT_RESPONSES_TOOL_CHOICE_AUTO_ONLY,
    FACT_RESPONSES_TOOL_NAME_MAX_LENGTH, FACT_RESPONSES_TOOL_SCHEMA_KEYWORD,
    FACT_RESPONSES_TOOLS_MAX_COUNT, FACT_STREAM_USAGE_UNSUPPORTED,
    FACT_STRUCTURED_OUTPUT_UNSUPPORTED, FACT_TOOL_CALLS_UNSUPPORTED, FACT_VISION_UNSUPPORTED,
    FactTtlOverrides, LEARNED_FACTS_DOCUMENT_VERSION, fact_ttl_seconds_with_overrides,
    superseded_kinds,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const DOCUMENT_VERSION: u32 = LEARNED_FACTS_DOCUMENT_VERSION;
const LEARNED_FACTS_FILENAME: &str = "learned_facts.json";
pub const MAX_EVIDENCE_CHARS: usize = 160;
pub const MAX_FACT_ROWS: usize = 5000;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LearnedFactRow {
    pub provider_id: String,
    pub model_id: String,
    pub fact_kind: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub detail: String,
    #[serde(default)]
    pub value: Value,
    #[serde(default = "default_source")]
    pub source: String,
    #[serde(default)]
    pub evidence: String,
    #[serde(default, alias = "first_seen_at")]
    pub learned_at: String,
    #[serde(default)]
    pub last_confirmed_at: String,
    #[serde(default = "default_hits")]
    pub hits: u64,
    #[serde(default, skip_serializing_if = "is_false")]
    pub retired: bool,
}

fn default_source() -> String {
    "rejection".to_string()
}

fn default_hits() -> u64 {
    1
}

fn is_false(v: &bool) -> bool {
    !*v
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LearnedFactsDocument {
    #[serde(default = "default_legacy_version")]
    version: u32,
    #[serde(default)]
    facts: Vec<LearnedFactRow>,
}

fn default_legacy_version() -> u32 {
    1
}

/// Active (unexpired) learned facts view for one `(provider_id, model_id)`.
#[derive(Debug, Clone, Default)]
pub struct ModelLearnedFacts {
    pub output_cap: Option<u64>,
    pub rejected_reasoning_fields: HashSet<String>,
    pub rejected_efforts: HashSet<ReasoningEffort>,
    pub rejected_effort_values: BTreeMap<String, BTreeSet<String>>,
    pub effort_enum: Option<Vec<ReasoningEffort>>,
    pub history_thinking_rejected: bool,
    pub responses_reasoning_item_rejected: bool,
    pub structured_output_unsupported: bool,
    pub stream_usage_unsupported: bool,
    pub vision_unsupported: bool,
    pub tool_calls_unsupported: bool,
    pub models_etag: BTreeMap<String, String>,
    pub client_identity_required: Option<bool>,
    pub responses_tool_name_max_length: Option<usize>,
    pub responses_tool_schema_keywords: BTreeSet<String>,
    pub responses_tools_max_count: Option<usize>,
    pub responses_tool_choice_auto_only: bool,
    pub response_surface: Option<String>,
    pub refused_surfaces: HashSet<String>,
    pub refused_cache_ttls: HashSet<String>,
    pub reasoning_channels: BTreeMap<String, String>,
    pub media_params_required: BTreeSet<String>,
    pub media_params_refused: BTreeSet<String>,
    pub media_endpoint_surfaces: BTreeMap<String, Value>,
    pub media_endpoints_refused: BTreeSet<String>,
    pub media_param_enums: BTreeMap<String, Vec<String>>,
    pub media_encodings_refused: BTreeSet<String>,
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
    ttl_overrides: Option<FactTtlOverrides>,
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

    pub fn set_ttl_overrides(&self, overrides: Option<FactTtlOverrides>) {
        self.inner.lock().expect("learned facts lock").ttl_overrides = overrides;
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

    pub fn all_facts(&self) -> Vec<LearnedFactRow> {
        self.inner.lock().expect("learned facts lock").facts.clone()
    }

    /// Return all non-expired facts merged for `(provider_id, model_id)` and `*`.
    pub fn for_model(&self, provider_id: &str, model_id: &str) -> ModelLearnedFacts {
        let overrides = self.inner.lock().expect("learned facts lock").ttl_overrides;
        self.for_model_with_ttls(provider_id, model_id, overrides)
    }

    /// Return all non-expired facts merged for `(provider_id, model_id)` and `*` using `ttls`.
    pub fn for_model_with_ttls(
        &self,
        provider_id: &str,
        model_id: &str,
        ttls: Option<FactTtlOverrides>,
    ) -> ModelLearnedFacts {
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
            if is_expired_with_ttls(row, now_s, ttls) {
                continue;
            }
            apply_fact_row(&mut out, row);
        }
        out
    }

    /// Record a newly observed or rejected fact and atomically persist to `learned_facts.json`.
    pub fn record(&self, p: RecordFactParams<'_>) {
        let provider_id = p.provider_id.trim();
        let model_id = p.model_id.trim();
        let source = p.source.trim();
        if provider_id.is_empty()
            || model_id.is_empty()
            || !ALLOWED_FACT_KINDS.contains(&p.fact_kind)
            || !ALLOWED_FACT_SOURCES.contains(&source)
        {
            return;
        }
        let now_iso = current_utc_iso();
        let bounded_ev = bound_evidence(p.evidence);
        let mut guard = self.inner.lock().expect("learned facts lock");
        let target_dir = p
            .config_dir
            .map(Path::to_path_buf)
            .or_else(|| guard.config_dir.clone());

        if let Some(ref dir) = target_dir
            && guard.config_dir.as_deref() != Some(dir.as_path())
        {
            let path = dir.join(LEARNED_FACTS_FILENAME);
            guard.config_dir = Some(dir.clone());
            guard.stamp = read_stamp(&path);
            guard.facts = load_facts_file(&path);
        }

        if let Some(existing) = guard.facts.iter_mut().find(|r| {
            r.provider_id == provider_id
                && r.model_id == model_id
                && r.fact_kind == p.fact_kind
                && r.detail == p.detail
        }) {
            existing.value = p.value;
            existing.source = source.to_string();
            if !bounded_ev.is_empty() {
                existing.evidence = bounded_ev;
            }
            if existing.learned_at.trim().is_empty() {
                existing.learned_at = now_iso.clone();
            }
            existing.last_confirmed_at = now_iso;
            existing.hits = existing.hits.saturating_add(1);
            existing.retired = false;
        } else {
            guard.facts.push(LearnedFactRow {
                provider_id: provider_id.to_string(),
                model_id: model_id.to_string(),
                fact_kind: p.fact_kind.to_string(),
                detail: p.detail.to_string(),
                value: p.value,
                source: source.to_string(),
                evidence: bounded_ev,
                learned_at: now_iso.clone(),
                last_confirmed_at: now_iso,
                hits: 1,
                retired: false,
            });
        }

        evict_if_over_capacity(&mut guard.facts);
        persist_guard(&mut guard, target_dir);
    }

    /// Mark all facts for `(provider_id, model_id)` retired without deleting them.
    pub fn retire_model(
        &self,
        config_dir: Option<&Path>,
        provider_id: &str,
        model_id: &str,
    ) -> usize {
        let mut guard = self.inner.lock().expect("learned facts lock");
        let target_dir = config_dir
            .map(Path::to_path_buf)
            .or_else(|| guard.config_dir.clone());
        let mut count = 0usize;
        for row in &mut guard.facts {
            if row.provider_id == provider_id && row.model_id == model_id && !row.retired {
                row.retired = true;
                count += 1;
            }
        }
        if count > 0 {
            persist_guard(&mut guard, target_dir);
        }
        count
    }
}

fn persist_guard(guard: &mut StoreInner, target_dir: Option<PathBuf>) {
    let Some(dir) = target_dir else {
        return;
    };
    let mut rows = guard.facts.clone();
    rows.sort_by(|a, b| {
        (&a.provider_id, &a.model_id, &a.fact_kind, &a.detail).cmp(&(
            &b.provider_id,
            &b.model_id,
            &b.fact_kind,
            &b.detail,
        ))
    });
    let path = dir.join(LEARNED_FACTS_FILENAME);
    let doc = LearnedFactsDocument {
        version: DOCUMENT_VERSION,
        facts: rows,
    };
    if let Ok(bytes) = serde_json::to_vec_pretty(&doc)
        && write_owner_only_bytes(&path, &bytes).is_ok()
    {
        guard.config_dir = Some(dir);
        guard.stamp = read_stamp(&path);
    }
}

fn evict_if_over_capacity(facts: &mut Vec<LearnedFactRow>) {
    if facts.len() <= MAX_FACT_ROWS {
        return;
    }
    facts.sort_by(|a, b| {
        let ts_a = parse_iso_unix_s(&a.last_confirmed_at).unwrap_or(0.0);
        let ts_b = parse_iso_unix_s(&b.last_confirmed_at).unwrap_or(0.0);
        ts_a.total_cmp(&ts_b)
    });
    let surplus = facts.len() - MAX_FACT_ROWS;
    facts.drain(0..surplus);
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
            if let Some((field_raw, val_raw)) = row.detail.split_once('=') {
                let field = field_raw.trim();
                let val = val_raw.trim();
                if !field.is_empty() && !val.is_empty() {
                    out.rejected_effort_values
                        .entry(field.to_string())
                        .or_default()
                        .insert(val.to_string());
                }
                if let Some(eff) = ReasoningEffort::from_str_lossy(val) {
                    out.rejected_efforts.insert(eff);
                }
            } else if let Some(eff) = ReasoningEffort::from_str_lossy(row.detail.as_str()) {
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
            out.history_thinking_rejected |= row.value.as_bool() == Some(true);
        }
        FACT_RESPONSES_REASONING_ITEM_REJECTED => {
            out.responses_reasoning_item_rejected |= row.value.as_bool() == Some(true);
        }
        FACT_STRUCTURED_OUTPUT_UNSUPPORTED => {
            out.structured_output_unsupported |= row.value.as_bool() == Some(true);
        }
        FACT_STREAM_USAGE_UNSUPPORTED => {
            out.stream_usage_unsupported |= row.value.as_bool() == Some(true);
        }
        FACT_VISION_UNSUPPORTED => {
            out.vision_unsupported |= row.value.as_bool() == Some(true);
        }
        FACT_TOOL_CALLS_UNSUPPORTED => {
            out.tool_calls_unsupported |= row.value.as_bool() == Some(true);
        }
        FACT_MODELS_ETAG => {
            if let Some(map) = row.value.as_object() {
                for (k, v) in map {
                    if let Some(s) = v.as_str()
                        && !s.is_empty()
                    {
                        out.models_etag.insert(k.clone(), s.to_string());
                    }
                }
            }
        }
        FACT_CLIENT_IDENTITY_REQUIRED => {
            if let Some(b) = row.value.as_bool() {
                out.client_identity_required = Some(b);
            }
        }
        FACT_RESPONSES_TOOL_NAME_MAX_LENGTH => {
            if let Some(cap) = row.value.as_u64() {
                let c = cap as usize;
                out.responses_tool_name_max_length = Some(
                    out.responses_tool_name_max_length
                        .map_or(c, |cur| cur.min(c)),
                );
            }
        }
        FACT_RESPONSES_TOOL_SCHEMA_KEYWORD => {
            let detail = row.detail.trim();
            if !detail.is_empty() {
                out.responses_tool_schema_keywords
                    .insert(detail.to_string());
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
            out.responses_tool_choice_auto_only |= row.value.as_bool() == Some(true);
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
        FACT_REASONING_CHANNEL => {
            if let Some(ch) = row.value.as_str()
                && matches!(ch, "reasoning_content" | "reasoning" | "think_tags")
            {
                out.reasoning_channels
                    .insert(row.detail.clone(), ch.to_string());
            }
        }
        FACT_MEDIA_PARAM_REQUIRED => {
            let d = row.detail.trim();
            if !d.is_empty() && row.value.as_bool() == Some(true) {
                out.media_params_required.insert(d.to_string());
            }
        }
        FACT_MEDIA_PARAM_REFUSED => {
            let d = row.detail.trim();
            if !d.is_empty() && row.value.as_bool() == Some(true) {
                out.media_params_refused.insert(d.to_string());
            }
        }
        FACT_MEDIA_ENDPOINT_SURFACE => {
            let d = row.detail.trim();
            if !d.is_empty() && !row.value.is_null() {
                out.media_endpoint_surfaces
                    .insert(d.to_string(), row.value.clone());
            }
        }
        FACT_MEDIA_ENDPOINT_REFUSED => {
            let d = row.detail.trim();
            if !d.is_empty() && row.value.as_bool() == Some(true) {
                out.media_endpoints_refused.insert(d.to_string());
            }
        }
        FACT_MEDIA_PARAM_ENUM => {
            let d = row.detail.trim();
            if !d.is_empty()
                && let Some(arr) = row.value.as_array()
            {
                let vals: Vec<String> = arr
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect();
                if !vals.is_empty() {
                    out.media_param_enums.insert(d.to_string(), vals);
                }
            }
        }
        FACT_MEDIA_ENCODING_REFUSED => {
            let d = row.detail.trim();
            if !d.is_empty() && row.value.as_bool() == Some(true) {
                out.media_encodings_refused.insert(d.to_string());
            }
        }
        FACT_MODEL_WITHHELD => {
            out.model_withheld |= row.value.as_bool() == Some(true);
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
    let stored_version = if doc.version >= 1 { doc.version } else { 1 };
    let superseded = superseded_kinds(stored_version);
    let mut deduped: HashMap<(String, String, String, String), usize> = HashMap::new();
    let mut out: Vec<LearnedFactRow> = Vec::new();

    for mut row in doc.facts {
        row.provider_id = row.provider_id.trim().to_string();
        row.model_id = row.model_id.trim().to_string();
        row.fact_kind = row.fact_kind.trim().to_string();
        row.source = row.source.trim().to_string();
        if row.provider_id.is_empty()
            || row.model_id.is_empty()
            || !ALLOWED_FACT_KINDS.contains(&row.fact_kind.as_str())
            || !ALLOWED_FACT_SOURCES.contains(&row.source.as_str())
        {
            continue;
        }
        if superseded.contains(&row.fact_kind.as_str()) {
            continue;
        }
        row.learned_at = row.learned_at.trim().to_string();
        row.last_confirmed_at = row.last_confirmed_at.trim().to_string();
        if row.last_confirmed_at.is_empty() {
            row.last_confirmed_at = row.learned_at.clone();
        }
        if parse_iso_unix_s(&row.last_confirmed_at).is_none() {
            continue;
        }
        if row.learned_at.is_empty() {
            row.learned_at = row.last_confirmed_at.clone();
        }
        row.evidence = bound_evidence(&row.evidence);
        if row.hits == 0 {
            row.hits = 1;
        }
        let key = (
            row.provider_id.clone(),
            row.model_id.clone(),
            row.fact_kind.clone(),
            row.detail.clone(),
        );
        if let Some(&idx) = deduped.get(&key) {
            out[idx] = row;
        } else {
            deduped.insert(key, out.len());
            out.push(row);
        }
    }
    out
}

fn read_stamp(path: &Path) -> Option<FileStamp> {
    let meta = fs::metadata(path).ok()?;
    Some(FileStamp {
        modified: meta.modified().ok(),
        len: meta.len(),
    })
}

pub fn is_expired(row: &LearnedFactRow, now_s: f64) -> bool {
    is_expired_with_ttls(row, now_s, None)
}

pub fn is_expired_with_ttls(
    row: &LearnedFactRow,
    now_s: f64,
    ttls: Option<FactTtlOverrides>,
) -> bool {
    if row.retired {
        return true;
    }
    let Some(ts) =
        parse_iso_unix_s(&row.last_confirmed_at).or_else(|| parse_iso_unix_s(&row.learned_at))
    else {
        return true;
    };
    let ttl = fact_ttl_seconds_with_overrides(&row.fact_kind, ttls);
    (now_s - ts).max(0.0) > ttl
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

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("mcc-lf-{label}-{nanos}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn parses_iso_and_records_v2_fact_with_hits_and_evidence_cap() {
        assert!(parse_iso_unix_s("2026-12-01T12:00:00Z").is_some());
        let dir = temp_dir("v2-roundtrip");

        let long_ev = "x".repeat(250);
        let store = LearnedFactsStore::new();
        store.record(RecordFactParams {
            config_dir: Some(&dir),
            provider_id: "openai",
            model_id: "gpt-5",
            fact_kind: FACT_OUTPUT_CAP,
            detail: "",
            value: serde_json::json!(8192),
            source: "rejection",
            evidence: &long_ev,
        });
        store.record(RecordFactParams {
            config_dir: Some(&dir),
            provider_id: "openai",
            model_id: "gpt-5",
            fact_kind: FACT_OUTPUT_CAP,
            detail: "",
            value: serde_json::json!(4096),
            source: "rejection",
            evidence: "",
        });

        let raw = fs::read_to_string(dir.join(LEARNED_FACTS_FILENAME)).expect("read v2 file");
        let parsed: serde_json::Value = serde_json::from_str(&raw).expect("parse v2 JSON");
        assert_eq!(parsed["version"], 2);
        let row = &parsed["facts"][0];
        assert!(row.get("learned_at").is_some());
        assert!(row.get("first_seen_at").is_none());
        assert_eq!(row["hits"], 2);
        assert!(row.get("retired").is_none());
        assert_eq!(
            row["evidence"].as_str().unwrap().chars().count(),
            MAX_EVIDENCE_CHARS
        );

        let fresh_store = LearnedFactsStore::new();
        fresh_store.sync_dir(&dir);
        let loaded = fresh_store.for_model("openai", "gpt-5");
        assert_eq!(loaded.output_cap, Some(4096));

        // Retire stops applying without deleting
        assert_eq!(fresh_store.retire_model(Some(&dir), "openai", "gpt-5"), 1);
        assert_eq!(fresh_store.for_model("openai", "gpt-5").output_cap, None);
        assert_eq!(fresh_store.all_facts().len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn migrates_v1_to_v2_dropping_superseded_and_supports_all_27_kinds() {
        let dir = temp_dir("v1-migrate");
        let now_iso = current_utc_iso();
        let v1_doc = serde_json::json!({
            "version": 1,
            "facts": [
                {
                    "provider_id": "openai",
                    "model_id": "gpt-5",
                    "fact_kind": FACT_REASONING_FIELD_REJECTED,
                    "detail": "reasoning_effort",
                    "value": true,
                    "source": "rejection",
                    "evidence": "unsupported",
                    "first_seen_at": now_iso,
                    "last_confirmed_at": now_iso
                },
                {
                    "provider_id": "openai",
                    "model_id": "gpt-5",
                    "fact_kind": FACT_OUTPUT_CAP,
                    "value": 16384,
                    "source": "rejection",
                    "evidence": "max 16384",
                    "first_seen_at": now_iso,
                    "last_confirmed_at": now_iso
                }
            ]
        });
        fs::write(
            dir.join(LEARNED_FACTS_FILENAME),
            serde_json::to_vec_pretty(&v1_doc).unwrap(),
        )
        .unwrap();

        let store = LearnedFactsStore::new();
        store.sync_dir(&dir);
        let view = store.for_model("openai", "gpt-5");
        assert!(view.rejected_reasoning_fields.is_empty());
        assert_eq!(view.output_cap, Some(16384));

        // Now write a v2 document covering all 27 kinds
        let v2_doc = serde_json::json!({
            "version": 2,
            "facts": [
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_OUTPUT_CAP, "value": 4096, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_REASONING_FIELD_REJECTED, "detail": "thinking", "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_MODEL_WITHHELD, "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_STREAM_USAGE_UNSUPPORTED, "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_STRUCTURED_OUTPUT_UNSUPPORTED, "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_EFFORT_ENUM, "value": ["low", "high"], "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "probe", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_EFFORT_VALUE_REJECTED, "detail": "thinking.type=adaptive", "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_VISION_UNSUPPORTED, "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "probe", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_TOOL_CALLS_UNSUPPORTED, "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "probe", "hits": 1},
                {"provider_id": "p", "model_id": "*", "fact_kind": FACT_MODELS_ETAG, "value": {"etag": "\"abc\""}, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "observation", "hits": 1},
                {"provider_id": "p", "model_id": "*", "fact_kind": FACT_CLIENT_IDENTITY_REQUIRED, "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "probe", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_RESPONSE_SURFACE, "value": "responses", "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "probe", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_PREFERRED_SURFACE_REFUSED, "detail": "chat_completions", "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "*", "fact_kind": FACT_RESPONSES_TOOL_NAME_MAX_LENGTH, "value": 64, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "*", "fact_kind": FACT_RESPONSES_TOOL_SCHEMA_KEYWORD, "detail": "pattern:lookaround", "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "*", "fact_kind": FACT_RESPONSES_TOOLS_MAX_COUNT, "value": 128, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_RESPONSES_TOOL_CHOICE_AUTO_ONLY, "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_RESPONSES_REASONING_ITEM_REJECTED, "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_HISTORY_THINKING_REJECTED, "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_REASONING_CHANNEL, "detail": "chat_completions", "value": "reasoning_content", "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "observation", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_PROMPT_CACHE_LIFETIME_REFUSED, "detail": "1h", "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_MEDIA_PARAM_REQUIRED, "detail": "video_create:mode", "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_MEDIA_PARAM_REFUSED, "detail": "image_generate:image_config", "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_MEDIA_ENDPOINT_SURFACE, "detail": "image_generate", "value": "images_generations", "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "probe", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_MEDIA_ENDPOINT_REFUSED, "detail": "image_generate:responses", "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_MEDIA_PARAM_ENUM, "detail": "video_create:size", "value": ["1280x720"], "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1},
                {"provider_id": "p", "model_id": "m", "fact_kind": FACT_MEDIA_ENCODING_REFUSED, "detail": "image_edit:multipart", "value": true, "learned_at": now_iso, "last_confirmed_at": now_iso, "source": "rejection", "hits": 1}
            ]
        });
        fs::write(
            dir.join(LEARNED_FACTS_FILENAME),
            serde_json::to_vec_pretty(&v2_doc).unwrap(),
        )
        .unwrap();

        let store2 = LearnedFactsStore::new();
        store2.sync_dir(&dir);
        assert_eq!(store2.all_facts().len(), 27);
        let mf = store2.for_model("p", "m");
        assert_eq!(mf.output_cap, Some(4096));
        assert!(mf.rejected_reasoning_fields.contains("thinking"));
        assert!(mf.model_withheld);
        assert!(mf.stream_usage_unsupported);
        assert!(mf.structured_output_unsupported);
        assert_eq!(
            mf.effort_enum,
            Some(vec![ReasoningEffort::Low, ReasoningEffort::High])
        );
        assert!(
            mf.rejected_effort_values
                .get("thinking.type")
                .is_some_and(|s| s.contains("adaptive"))
        );
        assert!(mf.vision_unsupported);
        assert!(mf.tool_calls_unsupported);
        assert_eq!(
            mf.models_etag.get("etag").map(String::as_str),
            Some("\"abc\"")
        );
        assert_eq!(mf.client_identity_required, Some(true));
        assert_eq!(mf.response_surface.as_deref(), Some("responses"));
        assert!(mf.refused_surfaces.contains("chat_completions"));
        assert_eq!(mf.responses_tool_name_max_length, Some(64));
        assert!(
            mf.responses_tool_schema_keywords
                .contains("pattern:lookaround")
        );
        assert_eq!(mf.responses_tools_max_count, Some(128));
        assert!(mf.responses_tool_choice_auto_only);
        assert!(mf.responses_reasoning_item_rejected);
        assert!(mf.history_thinking_rejected);
        assert_eq!(
            mf.reasoning_channels
                .get("chat_completions")
                .map(String::as_str),
            Some("reasoning_content")
        );
        assert!(mf.refused_cache_ttls.contains("1h"));
        assert!(mf.media_params_required.contains("video_create:mode"));
        assert!(
            mf.media_params_refused
                .contains("image_generate:image_config")
        );
        assert_eq!(
            mf.media_endpoint_surfaces
                .get("image_generate")
                .and_then(Value::as_str),
            Some("images_generations")
        );
        assert!(
            mf.media_endpoints_refused
                .contains("image_generate:responses")
        );
        assert_eq!(
            mf.media_param_enums.get("video_create:size"),
            Some(&vec!["1280x720".to_string()])
        );
        assert!(mf.media_encodings_refused.contains("image_edit:multipart"));

        // Verify TTL override causes immediate expiry when set to negative/zero
        let zero_ttls = FactTtlOverrides {
            stated_seconds: Some(-1.0),
            inferred_seconds: Some(-1.0),
            withheld_seconds: Some(-1.0),
        };
        assert_eq!(
            store2
                .for_model_with_ttls("p", "m", Some(zero_ttls))
                .output_cap,
            None
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn evicts_oldest_confirmed_when_over_max_fact_rows() {
        let mut rows = Vec::with_capacity(MAX_FACT_ROWS + 5);
        for i in 0..(MAX_FACT_ROWS + 5) {
            let ts = mcc_sqlite::store::format_utc_iso(1_700_000_000.0 + (i as f64));
            rows.push(LearnedFactRow {
                provider_id: "p".to_string(),
                model_id: format!("m-{i}"),
                fact_kind: FACT_OUTPUT_CAP.to_string(),
                detail: String::new(),
                value: serde_json::json!(1024),
                source: "rejection".to_string(),
                evidence: String::new(),
                learned_at: ts.clone(),
                last_confirmed_at: ts,
                hits: 1,
                retired: false,
            });
        }
        evict_if_over_capacity(&mut rows);
        assert_eq!(rows.len(), MAX_FACT_ROWS);
        assert_eq!(rows[0].model_id, "m-5");
    }
}

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, bail};
use rust_xlsxwriter::{Format as XlsxFormat, Workbook};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::store::{QueryFilter, RequestLogStore, RequestRow};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExportFormat {
    Xlsx,
    Json,
    Csv,
}

impl ExportFormat {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "xlsx" => Ok(Self::Xlsx),
            "json" => Ok(Self::Json),
            "csv" => Ok(Self::Csv),
            other => bail!("unknown export format: {other:?}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExportScope {
    Requests,
    Attempts,
    Websearch,
}

impl ExportScope {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "requests" => Ok(Self::Requests),
            "attempts" => Ok(Self::Attempts),
            "websearch" => Ok(Self::Websearch),
            other => bail!("unknown export scope: {other:?}"),
        }
    }
}

pub const DEFAULT_REQUEST_FIELDS: [&str; 9] = [
    "providers",
    "models",
    "error_rate",
    "cache_hit",
    "total_input",
    "input_cached",
    "input_uncached",
    "tokens_out",
    "turns_with_tools",
];

pub const DEFAULT_ATTEMPT_FIELDS: [&str; 4] = ["failure", "tokens", "cost", "ladder"];

pub const DEFAULT_WEBSEARCH_FIELDS: [&str; 5] = [
    "provider",
    "status",
    "results_count",
    "duration_ms",
    "cost_usd",
];

const REQUEST_ALWAYS_COLUMNS: [&str; 15] = [
    "id",
    "ts_epoch",
    "stream",
    "ts_iso",
    "endpoint",
    "protocol",
    "key_label",
    "status",
    "tokens_in",
    "tokens_out",
    "duration_ms",
    "ttft_ms",
    "ttft_winner_ms",
    "route_attempt",
    "harness",
];

const REQUEST_ALWAYS_DERIVED: [&str; 4] = [
    "ttft_lost_to_fallbacks_ms",
    "cancel_reason",
    "success_reason",
    "key_name",
];

const REQUEST_COLUMN_ORDER: [&str; 65] = [
    "id",
    "ts_iso",
    "endpoint",
    "protocol",
    "provider",
    "requested_model",
    "resolved_model",
    "key_label",
    "key_name",
    "status",
    "cancel_reason",
    "success_reason",
    "error_kind",
    "error_message",
    "tokens_in",
    "cache_read_tokens",
    "cache_write_tokens",
    "tokens_out",
    "input_chars",
    "output_chars",
    "thinking_chars",
    "tool_call_count",
    "input_image_count",
    "media_operation",
    "output_image_count",
    "input_audio_seconds",
    "output_audio_seconds",
    "output_video_seconds",
    "media_job_id",
    "ttft_ms",
    "ttft_winner_ms",
    "ttft_lost_to_fallbacks_ms",
    "duration_ms",
    "reasoning_tokens",
    "route_attempt",
    "route_primary_model",
    "route_chain",
    "route_diverted_from",
    "route_diversion",
    "input_text",
    "output_text",
    "thinking_text",
    "tool_calls",
    "reasoning",
    "requested_reasoning",
    "reasoning_adaptation",
    "params",
    "headers",
    "harness",
    "input_sha256",
    "output_sha256",
    "tool_catalogue_sha",
    "session_id",
    "agent_id",
    "parent_session_id",
    "project_dir",
    "origin_source",
    "cache_hit_rate",
    "cost_usd",
    "cost_source",
    "ladder_tries",
    "ladder_statuses",
    "ladder_root_cause",
    "exit",
    "exits",
];

const ATTEMPT_ALWAYS_COLUMNS: [&str; 18] = [
    "request_id",
    "ts_iso",
    "harness",
    "endpoint",
    "requested_model",
    "resolved_model",
    "request_status",
    "attempt",
    "attempt_provider",
    "attempt_model",
    "outcome",
    "key_label",
    "ttft_ms",
    "first_reasoning_ms",
    "duration_ms",
    "gen_first_ms",
    "gen_last_ms",
    "request_status",
];

const ATTEMPT_ALWAYS_DERIVED: [&str; 6] = [
    "ended_by",
    "key_name",
    "request_cancel_reason",
    "request_success_reason",
    "generation_rate",
    "throughput",
];

const ATTEMPT_COLUMN_ORDER: [&str; 38] = [
    "request_id",
    "ts_iso",
    "attempt",
    "harness",
    "endpoint",
    "requested_model",
    "resolved_model",
    "request_status",
    "request_cancel_reason",
    "request_success_reason",
    "attempt_provider",
    "attempt_model",
    "outcome",
    "ended_by",
    "error_kind",
    "error_message",
    "bench_reason",
    "key_label",
    "key_name",
    "key_index",
    "ttft_ms",
    "first_reasoning_ms",
    "duration_ms",
    "gen_first_ms",
    "gen_last_ms",
    "generation_rate",
    "throughput",
    "tokens_in",
    "tokens_out",
    "cost_usd",
    "cost_source",
    "ladder_tries",
    "ladder_root_cause",
    "wire_surface",
    "reasoning_emitted",
    "early_retries",
    "midstream_recoveries",
    "salvages",
];

const WEBSEARCH_ALWAYS_COLUMNS: [&str; 8] = [
    "id",
    "ts_iso",
    "provider",
    "key_label",
    "query",
    "status",
    "duration_ms",
    "results_count",
];

const WEBSEARCH_COLUMN_ORDER: [&str; 27] = [
    "id",
    "ts_iso",
    "provider",
    "key_label",
    "key_name",
    "query",
    "status",
    "results_count",
    "duration_ms",
    "cost_usd",
    "error_kind",
    "error_message",
    "attempt_number",
    "route_id",
    "tool_kind",
    "door",
    "http_status",
    "empty_results",
    "chain_position",
    "outcome",
    "failure_kind",
    "tries_json",
    "tries_summary",
    "content_captured",
    "input",
    "output",
    "provider_config",
];

fn request_field_columns(field: &str) -> &'static [&'static str] {
    match field {
        "providers" => &["provider"],
        "models" => &[
            "resolved_model",
            "requested_model",
            "route_primary_model",
            "route_chain",
            "route_diverted_from",
            "route_diversion",
        ],
        "error_rate" => &["error_kind", "error_message"],
        "cache_hit" => &["cache_read_tokens", "cache_write_tokens", "cache_hit_rate"],
        "total_input" => &["tokens_in", "cache_read_tokens", "cache_write_tokens"],
        "input_cached" => &["cache_read_tokens"],
        "input_uncached" => &["tokens_in"],
        "tokens_out" => &["tokens_out", "reasoning_tokens"],
        "turns_with_tools" => &["tool_call_count"],
        "cost" => &["cost_usd", "cost_source"],
        "media" => &[
            "media_operation",
            "output_image_count",
            "input_audio_seconds",
            "output_audio_seconds",
            "output_video_seconds",
            "media_job_id",
        ],
        "input" => &["input_text", "input_chars"],
        "output" => &["output_text", "output_chars"],
        "tool_calls" => &["tool_calls", "tool_call_count"],
        "thinking" => &[
            "thinking_text",
            "thinking_chars",
            "reasoning_tokens",
            "reasoning",
            "requested_reasoning",
            "reasoning_adaptation",
        ],
        "ladder" => &["ladder_tries", "ladder_statuses", "ladder_root_cause"],
        "tool_catalogue" => &["tool_catalogue_sha"],
        "origin" => &[
            "session_id",
            "agent_id",
            "parent_session_id",
            "project_dir",
            "origin_source",
        ],
        "exit" => &["exit", "exits"],
        _ => &[],
    }
}

fn attempt_field_columns(field: &str) -> &'static [&'static str] {
    match field {
        "failure" => &["error_kind", "error_message", "bench_reason"],
        "tokens" => &["tokens_in", "tokens_out"],
        "cost" => &["cost_usd", "cost_source"],
        "ladder" => &["ladder_tries", "ladder_root_cause"],
        "wire" => &["reasoning_emitted", "key_index", "wire_surface"],
        "recovery" => &["early_retries", "midstream_recoveries", "salvages"],
        _ => &[],
    }
}

fn websearch_field_columns(field: &str) -> &'static [&'static str] {
    match field {
        "cost_usd" => &["cost_usd"],
        "error_kind" => &["error_kind"],
        "error_message" => &["error_message"],
        "attempt_number" => &["attempt_number"],
        "route_id" => &["route_id"],
        "tool_kind" => &["tool_kind"],
        "door" => &["door"],
        "http_status" => &["http_status"],
        "empty_results" => &["empty_results"],
        "chain_position" => &["chain_position"],
        "outcome" => &["outcome"],
        "failure_kind" => &["failure_kind"],
        "tries_json" => &["tries_json", "tries_summary"],
        "input" => &["input"],
        "output" => &["output"],
        "provider_config" => &["provider_config"],
        "content_captured" => &["content_captured"],
        _ => &[],
    }
}

pub fn request_column_label(col: &str) -> &str {
    match col {
        "id" => "ID",
        "ts_epoch" => "Timestamp (epoch)",
        "stream" => "Stream",
        "ts_iso" => "Time",
        "endpoint" => "Endpoint",
        "protocol" => "Protocol",
        "provider" => "Provider",
        "requested_model" => "Requested model",
        "resolved_model" => "Resolved model",
        "key_label" => "Key",
        "key_name" => "Key name",
        "status" => "Status",
        "cancel_reason" => "Cancelled because",
        "success_reason" => "No answer",
        "error_kind" => "Error kind",
        "error_message" => "Error message",
        "tokens_in" => "Input (uncached)",
        "cache_read_tokens" => "Cached input",
        "cache_write_tokens" => "Cache writes",
        "tokens_out" => "Tokens out",
        "input_chars" => "Input chars",
        "output_chars" => "Output chars",
        "thinking_chars" => "Thinking chars",
        "tool_call_count" => "Tool calls",
        "input_image_count" => "Images in",
        "media_operation" => "Media operation",
        "output_image_count" => "Images out",
        "input_audio_seconds" => "Audio in (s)",
        "output_audio_seconds" => "Audio out (s)",
        "output_video_seconds" => "Video (s)",
        "media_job_id" => "Video job",
        "ttft_ms" => "TTFT (ms)",
        "ttft_winner_ms" => "Winner TTFT (ms)",
        "ttft_lost_to_fallbacks_ms" => "Lost to fallbacks (ms)",
        "duration_ms" => "Duration (ms)",
        "reasoning_tokens" => "Reasoning tokens",
        "route_attempt" => "Route attempt",
        "route_primary_model" => "Route primary",
        "route_chain" => "Route chain",
        "route_diverted_from" => "Diverted from",
        "route_diversion" => "Diversion",
        "input_text" => "Input",
        "output_text" => "Output",
        "thinking_text" => "Reasoning",
        "tool_calls" => "Tool calls",
        "reasoning" => "Reasoning policy (applied)",
        "requested_reasoning" => "Reasoning policy (requested)",
        "reasoning_adaptation" => "Reasoning adaptation",
        "params" => "Params",
        "headers" => "Headers",
        "harness" => "Harness",
        "input_sha256" => "Input SHA-256",
        "output_sha256" => "Output SHA-256",
        "tool_catalogue_sha" => "Tool catalogue SHA-256",
        "session_id" => "Session",
        "agent_id" => "Subagent",
        "parent_session_id" => "Parent session",
        "project_dir" => "Folder",
        "origin_source" => "Origin source",
        "cache_hit_rate" => "Cache hit rate",
        "cost_usd" => "Cost (USD)",
        "cost_source" => "Cost source",
        "ladder_tries" => "Upstream tries",
        "ladder_statuses" => "Upstream statuses",
        "ladder_root_cause" => "Root cause",
        "exit" => "Exit",
        "exits" => "Exits tried",
        other => other,
    }
}

pub fn attempt_column_label(col: &str) -> &str {
    match col {
        "request_id" => "Request ID",
        "ts_iso" => "Time",
        "attempt" => "Attempt #",
        "harness" => "Harness",
        "endpoint" => "Endpoint",
        "requested_model" => "Requested model",
        "resolved_model" => "Resolved model",
        "request_status" => "Request status",
        "request_cancel_reason" => "Request cancelled because",
        "request_success_reason" => "Request no answer",
        "attempt_provider" => "Attempt provider",
        "attempt_model" => "Attempt model",
        "outcome" => "Outcome",
        "ended_by" => "Ended by",
        "error_kind" => "Failure kind",
        "error_message" => "Failure or skip reason",
        "bench_reason" => "Bench reason",
        "key_label" => "Key",
        "key_name" => "Key name",
        "key_index" => "Key index",
        "ttft_ms" => "TTFT (ms)",
        "first_reasoning_ms" => "First reasoning (ms)",
        "duration_ms" => "Duration (ms)",
        "gen_first_ms" => "Generation window start (ms)",
        "gen_last_ms" => "Generation window end (ms)",
        "generation_rate" => "Generation rate (tok/s)",
        "throughput" => "Throughput (tok/s)",
        "tokens_in" => "Attempt input tokens",
        "tokens_out" => "Attempt output tokens",
        "cost_usd" => "Attempt cost (USD)",
        "cost_source" => "Attempt cost source",
        "ladder_tries" => "Upstream tries",
        "ladder_root_cause" => "Root cause",
        "wire_surface" => "Wire surface",
        "reasoning_emitted" => "Reasoning emitted",
        "early_retries" => "Early retries",
        "midstream_recoveries" => "Midstream recoveries",
        "salvages" => "Salvages",
        other => other,
    }
}

pub fn websearch_column_label(col: &str) -> &str {
    match col {
        "id" => "ID",
        "ts_iso" => "Time",
        "provider" => "Provider",
        "key_label" => "Key",
        "key_name" => "Key name",
        "query" => "Query",
        "status" => "Status",
        "results_count" => "Results",
        "duration_ms" => "Duration (ms)",
        "cost_usd" => "Cost (USD)",
        "error_kind" => "Error kind",
        "error_message" => "Error message",
        "attempt_number" => "Attempt #",
        "route_id" => "Route",
        "tool_kind" => "Tool kind",
        "door" => "Door",
        "http_status" => "HTTP status",
        "empty_results" => "Empty results",
        "chain_position" => "Chain position",
        "outcome" => "Outcome",
        "failure_kind" => "Failure kind",
        "tries_json" => "Key tries",
        "tries_summary" => "Key tries summary",
        "content_captured" => "Content captured",
        "input" => "Input",
        "output" => "Output",
        "provider_config" => "Provider config",
        other => other,
    }
}

/// Resolve output columns & human-readable headers for the chosen scope & fields.
pub fn resolve_columns_and_headers(
    scope: ExportScope,
    fields: &[String],
) -> (Vec<String>, Vec<String>) {
    match scope {
        ExportScope::Requests => {
            let selected: HashSet<&str> = if fields.is_empty() {
                DEFAULT_REQUEST_FIELDS.iter().copied().collect()
            } else {
                fields.iter().map(String::as_str).collect()
            };
            let derived_all: HashSet<&str> = [
                "ttft_lost_to_fallbacks_ms",
                "cancel_reason",
                "success_reason",
                "key_name",
                "cache_hit_rate",
                "ladder_tries",
                "ladder_statuses",
                "ladder_root_cause",
                "exit",
                "exits",
            ]
            .into_iter()
            .collect();

            let mut sql_wanted: HashSet<&str> = HashSet::new();
            for c in REQUEST_ALWAYS_COLUMNS {
                sql_wanted.insert(c);
            }
            for f in &selected {
                for &c in request_field_columns(f) {
                    if !derived_all.contains(c) {
                        sql_wanted.insert(c);
                    }
                }
            }

            let mut cols = Vec::new();
            for c in REQUEST_ALWAYS_COLUMNS {
                if !REQUEST_COLUMN_ORDER.contains(&c) && !cols.iter().any(|x| x == c) {
                    cols.push(c.to_string());
                }
            }
            for c in REQUEST_COLUMN_ORDER {
                if sql_wanted.contains(c) && !cols.iter().any(|x| x == c) {
                    cols.push(c.to_string());
                }
            }

            for c in REQUEST_ALWAYS_DERIVED {
                if !cols.iter().any(|x| x == c) {
                    cols.push(c.to_string());
                }
            }
            for f in ["cache_hit", "ladder", "exit"] {
                if selected.contains(f) {
                    for &c in request_field_columns(f) {
                        if derived_all.contains(c) && !cols.iter().any(|x| x == c) {
                            cols.push(c.to_string());
                        }
                    }
                }
            }

            let headers = cols
                .iter()
                .map(|c| request_column_label(c).to_string())
                .collect();
            (cols, headers)
        }
        ExportScope::Attempts => {
            let selected: HashSet<&str> = if fields.is_empty() {
                DEFAULT_ATTEMPT_FIELDS.iter().copied().collect()
            } else {
                fields.iter().map(String::as_str).collect()
            };
            let mut wanted: HashSet<&str> = HashSet::new();
            for c in ATTEMPT_ALWAYS_COLUMNS {
                wanted.insert(c);
            }
            for c in ATTEMPT_ALWAYS_DERIVED {
                wanted.insert(c);
            }
            for f in &selected {
                for &c in attempt_field_columns(f) {
                    wanted.insert(c);
                }
            }
            let cols: Vec<String> = ATTEMPT_COLUMN_ORDER
                .iter()
                .filter(|c| wanted.contains(*c))
                .map(|c| (*c).to_string())
                .collect();
            let headers = cols
                .iter()
                .map(|c| attempt_column_label(c).to_string())
                .collect();
            (cols, headers)
        }
        ExportScope::Websearch => {
            let selected: HashSet<&str> = if fields.is_empty() {
                DEFAULT_WEBSEARCH_FIELDS.iter().copied().collect()
            } else {
                fields.iter().map(String::as_str).collect()
            };
            let mut wanted: HashSet<&str> = HashSet::new();
            for c in WEBSEARCH_ALWAYS_COLUMNS {
                wanted.insert(c);
            }
            wanted.insert("key_name");
            for f in &selected {
                for &c in websearch_field_columns(f) {
                    wanted.insert(c);
                }
            }
            let cols: Vec<String> = WEBSEARCH_COLUMN_ORDER
                .iter()
                .filter(|c| wanted.contains(*c))
                .map(|c| (*c).to_string())
                .collect();
            let headers = cols
                .iter()
                .map(|c| websearch_column_label(c).to_string())
                .collect();
            (cols, headers)
        }
    }
}

/// Neutralize Excel/CSV formula injection matching `core/export.py::_neutralize_formula_str`.
pub fn neutralize_formula_str(text: &str) -> String {
    let Some(first) = text.chars().next() else {
        return String::new();
    };
    if matches!(first, '=' | '+' | '@' | '\t' | '\r') {
        return format!("'{text}");
    }
    if first == '-' && text.parse::<f64>().is_err() {
        return format!("'{text}");
    }
    text.to_string()
}

/// Replace openpyxl/XML illegal C0 control characters (`0x00..=0x08`, `0x0B`, `0x0C`, `0x0E..=0x1F`)
/// with Unicode Control Pictures (`U+2400 + code`), matching `core/export.py::_XLSX_ILLEGAL`.
pub fn sanitize_xlsx_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        let code = ch as u32;
        if (code <= 0x08) || code == 0x0B || code == 0x0C || (0x0E..=0x1F).contains(&code) {
            if let Some(pic) = char::from_u32(0x2400 + code) {
                out.push(pic);
            }
        } else {
            out.push(ch);
        }
    }
    neutralize_formula_str(&out)
}

fn cancel_reason_text(label: Option<&str>) -> Option<&'static str> {
    match label? {
        "server_restart" => Some("server restart"),
        "stopped_mid_answer" => Some("stopped mid-answer"),
        "client_gave_up_waiting" => Some("client gave up waiting"),
        "committed_then_silent" => Some("committed, then silent"),
        _ => None,
    }
}

fn success_reason_text(label: Option<&str>) -> Option<&'static str> {
    match label? {
        "thought_only" => Some("thought only"),
        "empty" => Some("empty"),
        _ => None,
    }
}

/// Convert `RequestRow`s into flat export row maps (either `Requests` or `Attempts` scope).
pub fn shape_export_rows(rows: &[RequestRow], scope: ExportScope) -> Vec<Map<String, Value>> {
    match scope {
        ExportScope::Requests => rows.iter().map(shape_request_row).collect(),
        ExportScope::Attempts => rows.iter().flat_map(shape_attempt_rows).collect(),
        ExportScope::Websearch => Vec::new(),
    }
}

fn shape_request_row(row: &RequestRow) -> Map<String, Value> {
    let mut map = Map::new();
    map.insert("id".to_string(), Value::String(row.id.clone()));
    map.insert("ts_epoch".to_string(), serde_json::json!(row.ts_epoch));
    map.insert("stream".to_string(), Value::Bool(row.stream));
    map.insert("ts_iso".to_string(), Value::String(row.ts_iso.clone()));
    map.insert("endpoint".to_string(), Value::String(row.endpoint.clone()));
    map.insert("protocol".to_string(), Value::String(row.protocol.clone()));
    insert_opt_str(&mut map, "provider", row.provider.as_deref());
    insert_opt_str(&mut map, "requested_model", row.requested_model.as_deref());
    insert_opt_str(&mut map, "resolved_model", row.resolved_model.as_deref());
    insert_opt_str(&mut map, "key_label", row.key_label.as_deref());
    map.insert("key_name".to_string(), Value::String(String::new()));
    map.insert("status".to_string(), Value::String(row.status.clone()));
    insert_opt_str(
        &mut map,
        "cancel_reason",
        cancel_reason_text(row.cancel_reason.as_deref()),
    );
    insert_opt_str(
        &mut map,
        "success_reason",
        success_reason_text(row.success_reason.as_deref()),
    );
    insert_opt_str(&mut map, "error_kind", row.error_kind.as_deref());
    insert_opt_str(&mut map, "error_message", row.error_message.as_deref());
    insert_opt_i64(&mut map, "tokens_in", row.tokens_in);
    insert_opt_i64(&mut map, "cache_read_tokens", row.cache_read_tokens);
    insert_opt_i64(&mut map, "cache_write_tokens", row.cache_write_tokens);
    insert_opt_i64(&mut map, "tokens_out", row.tokens_out);
    insert_opt_i64(&mut map, "input_chars", row.input_chars);
    insert_opt_i64(&mut map, "output_chars", row.output_chars);
    insert_opt_i64(&mut map, "thinking_chars", row.thinking_chars);
    insert_opt_i64(&mut map, "tool_call_count", row.tool_call_count);
    insert_opt_i64(&mut map, "input_image_count", row.input_image_count);
    insert_opt_str(&mut map, "media_operation", row.media_operation.as_deref());
    insert_opt_i64(&mut map, "output_image_count", row.output_image_count);
    insert_opt_f64(&mut map, "input_audio_seconds", row.input_audio_seconds);
    insert_opt_f64(&mut map, "output_audio_seconds", row.output_audio_seconds);
    insert_opt_f64(&mut map, "output_video_seconds", row.output_video_seconds);
    insert_opt_str(&mut map, "media_job_id", row.media_job_id.as_deref());
    insert_opt_f64(&mut map, "ttft_ms", row.ttft_ms);
    insert_opt_f64(&mut map, "ttft_winner_ms", row.ttft_winner_ms);
    let lost = match (row.ttft_ms, row.ttft_winner_ms) {
        (Some(c), Some(w)) => Some(((c - w) * 1000.0).round() / 1000.0),
        _ => None,
    };
    insert_opt_f64(&mut map, "ttft_lost_to_fallbacks_ms", lost);
    insert_opt_f64(&mut map, "duration_ms", row.duration_ms);
    insert_opt_i64(&mut map, "reasoning_tokens", row.reasoning_tokens);
    insert_opt_i64(&mut map, "route_attempt", row.route_attempt);
    insert_opt_str(
        &mut map,
        "route_primary_model",
        row.route_primary_model.as_deref(),
    );
    insert_opt_str(&mut map, "route_chain", row.route_chain.as_deref());
    insert_opt_str(
        &mut map,
        "route_diverted_from",
        row.route_diverted_from.as_deref(),
    );
    insert_opt_str(&mut map, "route_diversion", row.route_diversion.as_deref());
    insert_opt_str(&mut map, "input_text", row.input_text.as_deref());
    insert_opt_str(&mut map, "output_text", row.output_text.as_deref());
    insert_opt_str(&mut map, "thinking_text", row.thinking_text.as_deref());
    map.insert(
        "tool_calls".to_string(),
        row.tool_calls.clone().unwrap_or(Value::Null),
    );
    insert_opt_str(&mut map, "reasoning", row.reasoning.as_deref());
    insert_opt_str(
        &mut map,
        "requested_reasoning",
        row.requested_reasoning.as_deref(),
    );
    insert_opt_str(
        &mut map,
        "reasoning_adaptation",
        row.reasoning_adaptation.as_deref(),
    );
    map.insert(
        "params".to_string(),
        row.params.clone().unwrap_or(Value::Null),
    );
    map.insert(
        "headers".to_string(),
        row.headers.clone().unwrap_or(Value::Null),
    );
    insert_opt_str(&mut map, "harness", row.harness.as_deref());
    insert_opt_str(&mut map, "input_sha256", row.input_sha256.as_deref());
    insert_opt_str(&mut map, "output_sha256", row.output_sha256.as_deref());
    insert_opt_str(
        &mut map,
        "tool_catalogue_sha",
        row.tool_catalogue_sha.as_deref(),
    );
    insert_opt_str(&mut map, "session_id", row.session_id.as_deref());
    insert_opt_str(&mut map, "agent_id", row.agent_id.as_deref());
    insert_opt_str(
        &mut map,
        "parent_session_id",
        row.parent_session_id.as_deref(),
    );
    insert_opt_str(&mut map, "project_dir", row.project_dir.as_deref());
    insert_opt_str(&mut map, "origin_source", row.origin_source.as_deref());
    let cache_rate = row.cache_read_tokens.and_then(|cached| {
        let total =
            (row.tokens_in.unwrap_or(0) + cached + row.cache_write_tokens.unwrap_or(0)) as f64;
        if total > 0.0 {
            Some(((cached as f64 / total) * 1_000_000.0).round() / 1_000_000.0)
        } else {
            None
        }
    });
    insert_opt_f64(&mut map, "cache_hit_rate", cache_rate);
    insert_opt_f64(&mut map, "cost_usd", row.cost_usd);
    insert_opt_str(&mut map, "cost_source", row.cost_source.as_deref());

    let tries_sum: Option<i64> = row
        .attempts
        .iter()
        .filter_map(|a| a.ladder_tries)
        .reduce(|a, b| a + b);
    insert_opt_i64(&mut map, "ladder_tries", tries_sum);
    map.insert("ladder_statuses".to_string(), Value::Null);
    map.insert("ladder_root_cause".to_string(), Value::Null);
    let last_exit = row
        .attempts
        .iter()
        .rev()
        .find_map(|a| a.proxy_label.clone());
    insert_opt_str(&mut map, "exit", last_exit.as_deref());
    let all_exits: Vec<String> = row
        .attempts
        .iter()
        .filter_map(|a| a.proxy_label.clone())
        .collect();
    if all_exits.is_empty() {
        map.insert("exits".to_string(), Value::Null);
    } else {
        map.insert("exits".to_string(), Value::String(all_exits.join("; ")));
    }
    map
}

fn shape_attempt_rows(row: &RequestRow) -> Vec<Map<String, Value>> {
    row.attempts
        .iter()
        .map(|att| {
            let mut map = Map::new();
            map.insert("request_id".to_string(), Value::String(row.id.clone()));
            map.insert("ts_iso".to_string(), Value::String(row.ts_iso.clone()));
            map.insert("attempt".to_string(), serde_json::json!(att.attempt));
            insert_opt_str(&mut map, "harness", row.harness.as_deref());
            map.insert("endpoint".to_string(), Value::String(row.endpoint.clone()));
            insert_opt_str(&mut map, "requested_model", row.requested_model.as_deref());
            insert_opt_str(&mut map, "resolved_model", row.resolved_model.as_deref());
            map.insert(
                "request_status".to_string(),
                Value::String(row.status.clone()),
            );
            insert_opt_str(
                &mut map,
                "request_cancel_reason",
                cancel_reason_text(row.cancel_reason.as_deref()),
            );
            insert_opt_str(
                &mut map,
                "request_success_reason",
                success_reason_text(row.success_reason.as_deref()),
            );
            insert_opt_str(&mut map, "attempt_provider", att.provider.as_deref());
            insert_opt_str(&mut map, "attempt_model", att.model_ref.as_deref());
            map.insert("outcome".to_string(), Value::String(att.outcome.clone()));
            let ended_by = att.error_kind.as_deref().unwrap_or(att.outcome.as_str());
            map.insert("ended_by".to_string(), Value::String(ended_by.to_string()));
            insert_opt_str(&mut map, "error_kind", att.error_kind.as_deref());
            insert_opt_str(&mut map, "error_message", att.error_message.as_deref());
            map.insert("bench_reason".to_string(), Value::Null);
            insert_opt_str(&mut map, "key_label", att.key_label.as_deref());
            map.insert("key_name".to_string(), Value::String(String::new()));
            insert_opt_i64(&mut map, "key_index", att.key_index);
            insert_opt_f64(&mut map, "ttft_ms", att.ttft_ms);
            insert_opt_f64(&mut map, "first_reasoning_ms", att.first_reasoning_ms);
            insert_opt_f64(&mut map, "duration_ms", att.duration_ms);
            insert_opt_f64(&mut map, "gen_first_ms", att.gen_first_ms);
            insert_opt_f64(&mut map, "gen_last_ms", att.gen_last_ms);
            let gen_rate = match (att.tokens_out, att.gen_first_ms, att.gen_last_ms) {
                (Some(tok), Some(f), Some(l)) if (l - f) >= 500.0 && tok >= 8 => {
                    Some((tok as f64) * 1000.0 / (l - f))
                }
                _ => None,
            };
            insert_opt_f64(&mut map, "generation_rate", gen_rate);
            let throughput = match (att.tokens_out, att.duration_ms) {
                (Some(tok), Some(dur)) if tok > 0 && dur > 0.0 => Some((tok as f64) * 1000.0 / dur),
                _ => None,
            };
            insert_opt_f64(&mut map, "throughput", throughput);
            insert_opt_i64(&mut map, "tokens_in", att.tokens_in);
            insert_opt_i64(&mut map, "tokens_out", att.tokens_out);
            insert_opt_f64(&mut map, "cost_usd", att.cost_usd);
            insert_opt_str(&mut map, "cost_source", att.cost_source.as_deref());
            insert_opt_i64(&mut map, "ladder_tries", att.ladder_tries);
            map.insert("ladder_root_cause".to_string(), Value::Null);
            let wire_surface = att
                .params
                .as_ref()
                .and_then(|p| p.get("wire"))
                .and_then(|w| w.get("surface"))
                .and_then(Value::as_str);
            insert_opt_str(&mut map, "wire_surface", wire_surface);
            if let Some(re) = att.reasoning_emitted {
                map.insert("reasoning_emitted".to_string(), Value::Bool(re));
            } else {
                map.insert("reasoning_emitted".to_string(), Value::Null);
            }
            let (early, mid, salv) = if let Some(Value::Object(p)) = &att.params {
                (
                    p.get("early_retries").and_then(Value::as_i64),
                    p.get("midstream_recoveries").and_then(Value::as_i64),
                    p.get("salvages").and_then(Value::as_i64),
                )
            } else {
                (None, None, None)
            };
            insert_opt_i64(&mut map, "early_retries", early);
            insert_opt_i64(&mut map, "midstream_recoveries", mid);
            insert_opt_i64(&mut map, "salvages", salv);
            map
        })
        .collect()
}

fn insert_opt_str(map: &mut Map<String, Value>, key: &str, val: Option<&str>) {
    match val {
        Some(v) => map.insert(key.to_string(), Value::String(v.to_string())),
        None => map.insert(key.to_string(), Value::Null),
    };
}

fn insert_opt_i64(map: &mut Map<String, Value>, key: &str, val: Option<i64>) {
    match val {
        Some(v) => map.insert(key.to_string(), serde_json::json!(v)),
        None => map.insert(key.to_string(), Value::Null),
    };
}

fn insert_opt_f64(map: &mut Map<String, Value>, key: &str, val: Option<f64>) {
    match val {
        Some(v) if v.is_finite() => map.insert(key.to_string(), serde_json::json!(v)),
        _ => map.insert(key.to_string(), Value::Null),
    };
}

/// Render rows as an XLSX workbook bytes buffer using `rust_xlsxwriter`.
pub fn render_xlsx_bytes(
    rows: &[Map<String, Value>],
    columns: &[String],
    headers: &[String],
    sheet_title: &str,
) -> Result<Vec<u8>> {
    let mut workbook = Workbook::new();
    let worksheet = workbook.add_worksheet();
    let truncated_title: String = sheet_title.chars().take(31).collect();
    worksheet
        .set_name(if truncated_title.is_empty() {
            "Export"
        } else {
            &truncated_title
        })
        .context("set worksheet name")?;

    let header_format = XlsxFormat::new().set_bold();
    for (col_idx, header) in headers.iter().enumerate() {
        worksheet.write_string_with_format(0, col_idx as u16, header, &header_format)?;
    }

    for (row_idx, row) in rows.iter().enumerate() {
        let target_row = (row_idx + 1) as u32;
        for (col_idx, col_name) in columns.iter().enumerate() {
            let c = col_idx as u16;
            match row.get(col_name) {
                None | Some(Value::Null) => {
                    worksheet.write_string(target_row, c, "")?;
                }
                Some(Value::Bool(b)) => {
                    worksheet.write_boolean(target_row, c, *b)?;
                }
                Some(Value::Number(n)) => {
                    if let Some(f) = n.as_f64() {
                        worksheet.write_number(target_row, c, f)?;
                    } else {
                        worksheet.write_string(target_row, c, n.to_string())?;
                    }
                }
                Some(Value::String(s)) => {
                    worksheet.write_string(target_row, c, sanitize_xlsx_text(s))?;
                }
                Some(other) => {
                    let serialized = serde_json::to_string(other).unwrap_or_default();
                    worksheet.write_string(target_row, c, sanitize_xlsx_text(&serialized))?;
                }
            }
        }
    }

    workbook
        .save_to_buffer()
        .context("serialize XLSX workbook to buffer")
}

/// Render rows as CSV with UTF-8 BOM and `\n` line endings (`core/export.py::render_csv` parity).
pub fn render_csv_bytes(
    rows: &[Map<String, Value>],
    columns: &[String],
    headers: &[String],
) -> Result<Vec<u8>> {
    let mut out = Vec::from("\u{feff}".as_bytes());
    write_csv_line(&mut out, headers.iter().map(String::as_str))?;
    for row in rows {
        let cells: Vec<String> = columns
            .iter()
            .map(|c| format_csv_cell(row.get(c)))
            .collect();
        write_csv_line(&mut out, cells.iter().map(String::as_str))?;
    }
    Ok(out)
}

fn format_csv_cell(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => neutralize_formula_str(s),
        Some(Value::Bool(b)) => {
            if *b {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Some(Value::Number(n)) => n.to_string(),
        Some(other) => neutralize_formula_str(&serde_json::to_string(other).unwrap_or_default()),
    }
}

fn write_csv_line<'a>(out: &mut Vec<u8>, cells: impl Iterator<Item = &'a str>) -> Result<()> {
    for (idx, cell) in cells.enumerate() {
        if idx > 0 {
            out.push(b',');
        }
        let needs_quotes = cell.contains([',', '"', '\n', '\r']);
        if needs_quotes {
            out.push(b'"');
            for ch in cell.chars() {
                if ch == '"' {
                    out.push(b'"');
                }
                let mut buf = [0u8; 4];
                out.write_all(ch.encode_utf8(&mut buf).as_bytes())?;
            }
            out.push(b'"');
        } else {
            out.write_all(cell.as_bytes())?;
        }
    }
    out.push(b'\n');
    Ok(())
}

/// Render projected rows as a JSON array.
pub fn render_json_bytes(rows: &[Map<String, Value>], columns: &[String]) -> Result<Vec<u8>> {
    let projected: Vec<Map<String, Value>> = rows
        .iter()
        .map(|row| {
            let mut item = Map::new();
            for col in columns {
                item.insert(col.clone(), row.get(col).cloned().unwrap_or(Value::Null));
            }
            item
        })
        .collect();
    serde_json::to_vec(&projected).context("serialize JSON export")
}

/// Export rows from `RequestLogStore` directly to `out_path`, returning row and byte counts.
pub fn export_from_store(
    store: &RequestLogStore,
    scope: ExportScope,
    format: ExportFormat,
    fields: &[String],
    filter: &QueryFilter,
    out_path: &Path,
) -> Result<(usize, usize, Vec<String>)> {
    let request_rows = if scope == ExportScope::Websearch {
        Vec::new()
    } else {
        store.list_requests(filter)?
    };
    let shaped = shape_export_rows(&request_rows, scope);
    let (columns, headers) = resolve_columns_and_headers(scope, fields);
    let sheet_title = match scope {
        ExportScope::Requests => "Requests",
        ExportScope::Attempts => "Attempts",
        ExportScope::Websearch => "Websearch",
    };

    let bytes = match format {
        ExportFormat::Xlsx => render_xlsx_bytes(&shaped, &columns, &headers, sheet_title)?,
        ExportFormat::Csv => render_csv_bytes(&shaped, &columns, &headers)?,
        ExportFormat::Json => render_json_bytes(&shaped, &columns)?,
    };

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create export parent dir {}", parent.display()))?;
    }
    std::fs::write(out_path, &bytes)
        .with_context(|| format!("write export file {}", out_path.display()))?;

    let _unused: HashMap<String, String> = HashMap::new();
    Ok((shaped.len(), bytes.len(), columns))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xlsx_output_starts_with_pkzip_magic_and_neutralizes_formulas_and_controls() {
        let mut row = Map::new();
        row.insert("id".to_string(), Value::String("r1".to_string()));
        row.insert(
            "ts_iso".to_string(),
            Value::String("2026-12-02T00:00:00+00:00".to_string()),
        );
        row.insert(
            "input_text".to_string(),
            Value::String("=1+1\x1b[31mred".to_string()),
        );
        row.insert("tokens_in".to_string(), serde_json::json!(42));

        let sanitized = sanitize_xlsx_text("=1+1\x1b[31m");
        assert_eq!(sanitized, "'=1+1\u{241b}[31m");

        let cols = vec![
            "id".to_string(),
            "ts_iso".to_string(),
            "input_text".to_string(),
            "tokens_in".to_string(),
        ];
        let headers = vec![
            "ID".to_string(),
            "Time".to_string(),
            "Input".to_string(),
            "Input (uncached)".to_string(),
        ];
        let xlsx = render_xlsx_bytes(&[row], &cols, &headers, "Requests").expect("render xlsx");
        assert!(
            xlsx.starts_with(b"PK\x03\x04"),
            "expected PKZip magic bytes"
        );
    }
}

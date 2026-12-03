//! Upstream refusal classification, echo pruning, learned facts, and recovery planner.
//!
//! Mirrors `providers/recovery/{complaint,facts,ladder,output_cap,reasoning_reject,
//! responses_refusals,structured_output,tool_schema_refusal,tools_count_refusal,surface}.py`.

use crate::failure_policy::{ExecutionFailure, FailureKind, classify_provider_failure};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Maximum complaint characters inspected (`providers/recovery/complaint.py`).
pub const MAX_RAW_CHARS: usize = 65_536;

/// Learned-fact TTL constants matching `providers/recovery/facts.py`.
pub const STATED_FACT_TTL_SECONDS: f64 = 30.0 * 86_400.0;
pub const INFERRED_FACT_TTL_SECONDS: f64 = 7.0 * 86_400.0;
pub const WITHHELD_FACT_TTL_SECONDS: f64 = 72.0 * 3600.0;

pub const FACT_OUTPUT_CAP: &str = "output_cap";
pub const FACT_REASONING_FIELD_REJECTED: &str = "reasoning_field_rejected";
pub const FACT_MODEL_WITHHELD: &str = "model_withheld";
pub const FACT_STREAM_USAGE_UNSUPPORTED: &str = "stream_usage_unsupported";
pub const FACT_STRUCTURED_OUTPUT_UNSUPPORTED: &str = "structured_output_unsupported";
pub const FACT_EFFORT_ENUM: &str = "effort_enum";
pub const FACT_EFFORT_VALUE_REJECTED: &str = "effort_value_rejected";
pub const FACT_VISION_UNSUPPORTED: &str = "vision_unsupported";
pub const FACT_TOOL_CALLS_UNSUPPORTED: &str = "tool_calls_unsupported";
pub const FACT_MODELS_ETAG: &str = "models_etag";
pub const FACT_CLIENT_IDENTITY_REQUIRED: &str = "client_identity_required";
pub const FACT_RESPONSE_SURFACE: &str = "response_surface";
pub const FACT_PREFERRED_SURFACE_REFUSED: &str = "preferred_surface_refused";
pub const FACT_RESPONSES_TOOL_NAME_MAX_LENGTH: &str = "responses_tool_name_max_length";
pub const FACT_RESPONSES_TOOL_SCHEMA_KEYWORD: &str = "responses_tool_schema_keyword";
pub const FACT_RESPONSES_TOOLS_MAX_COUNT: &str = "responses_tools_max_count";
pub const FACT_RESPONSES_TOOL_CHOICE_AUTO_ONLY: &str = "responses_tool_choice_auto_only";
pub const FACT_RESPONSES_REASONING_ITEM_REJECTED: &str = "responses_reasoning_item_rejected";
pub const FACT_HISTORY_THINKING_REJECTED: &str = "history_thinking_rejected";
pub const FACT_REASONING_CHANNEL: &str = "reasoning_channel";
pub const FACT_PROMPT_CACHE_LIFETIME_REFUSED: &str = "prompt_cache_lifetime_refused";
pub const FACT_MEDIA_PARAM_REQUIRED: &str = "media_param_required";
pub const FACT_MEDIA_PARAM_REFUSED: &str = "media_param_refused";
pub const FACT_MEDIA_ENDPOINT_SURFACE: &str = "media_endpoint_surface";
pub const FACT_MEDIA_ENDPOINT_REFUSED: &str = "media_endpoint_refused";
pub const FACT_MEDIA_PARAM_ENUM: &str = "media_param_enum";
pub const FACT_MEDIA_ENCODING_REFUSED: &str = "media_encoding_refused";

pub const PROVIDER_WIDE_MODEL_ID: &str = "*";
pub const LEARNED_FACTS_DOCUMENT_VERSION: u32 = 2;

pub const SOURCE_REJECTION: &str = "rejection";
pub const SOURCE_PROBE: &str = "probe";
pub const SOURCE_OBSERVATION: &str = "observation";

pub const ALLOWED_FACT_SOURCES: [&str; 3] = [SOURCE_REJECTION, SOURCE_PROBE, SOURCE_OBSERVATION];

/// Fact kinds superseded before a given `learned_facts.json` document version.
pub fn superseded_kinds(document_version: u32) -> &'static [&'static str] {
    if document_version < 2 {
        &[FACT_REASONING_FIELD_REJECTED]
    } else {
        &[]
    }
}

/// Optional per-evidence-class TTL overrides (seconds).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FactTtlOverrides {
    pub stated_seconds: Option<f64>,
    pub inferred_seconds: Option<f64>,
    pub withheld_seconds: Option<f64>,
}

/// All 27 permitted `fact_kind` keys from `providers/recovery/facts.py::ALLOWED_FACT_KINDS`.
pub const ALLOWED_FACT_KINDS: [&str; 27] = [
    FACT_OUTPUT_CAP,
    FACT_REASONING_FIELD_REJECTED,
    FACT_MODEL_WITHHELD,
    FACT_STREAM_USAGE_UNSUPPORTED,
    FACT_STRUCTURED_OUTPUT_UNSUPPORTED,
    FACT_EFFORT_ENUM,
    FACT_EFFORT_VALUE_REJECTED,
    FACT_VISION_UNSUPPORTED,
    FACT_TOOL_CALLS_UNSUPPORTED,
    FACT_MODELS_ETAG,
    FACT_CLIENT_IDENTITY_REQUIRED,
    FACT_RESPONSE_SURFACE,
    FACT_PREFERRED_SURFACE_REFUSED,
    FACT_RESPONSES_TOOL_NAME_MAX_LENGTH,
    FACT_RESPONSES_TOOL_SCHEMA_KEYWORD,
    FACT_RESPONSES_TOOLS_MAX_COUNT,
    FACT_RESPONSES_TOOL_CHOICE_AUTO_ONLY,
    FACT_RESPONSES_REASONING_ITEM_REJECTED,
    FACT_HISTORY_THINKING_REJECTED,
    FACT_REASONING_CHANNEL,
    FACT_PROMPT_CACHE_LIFETIME_REFUSED,
    FACT_MEDIA_PARAM_REQUIRED,
    FACT_MEDIA_PARAM_REFUSED,
    FACT_MEDIA_ENDPOINT_SURFACE,
    FACT_MEDIA_ENDPOINT_REFUSED,
    FACT_MEDIA_PARAM_ENUM,
    FACT_MEDIA_ENCODING_REFUSED,
];

/// Canonical TTL in seconds for each `fact_kind` (with optional evidence-class overrides).
pub fn fact_ttl_seconds_with_overrides(
    fact_kind: &str,
    overrides: Option<FactTtlOverrides>,
) -> f64 {
    let ov = overrides.unwrap_or_default();
    match fact_kind {
        FACT_OUTPUT_CAP
        | FACT_EFFORT_ENUM
        | FACT_MODELS_ETAG
        | FACT_RESPONSES_TOOL_NAME_MAX_LENGTH
        | FACT_RESPONSES_TOOL_SCHEMA_KEYWORD
        | FACT_RESPONSES_TOOLS_MAX_COUNT
        | FACT_MEDIA_PARAM_REQUIRED
        | FACT_MEDIA_PARAM_REFUSED
        | FACT_MEDIA_PARAM_ENUM
        | FACT_MEDIA_ENCODING_REFUSED
        | FACT_PROMPT_CACHE_LIFETIME_REFUSED
        | FACT_CLIENT_IDENTITY_REQUIRED => ov.stated_seconds.unwrap_or(STATED_FACT_TTL_SECONDS),
        FACT_MODEL_WITHHELD => ov.withheld_seconds.unwrap_or(WITHHELD_FACT_TTL_SECONDS),
        _ => ov.inferred_seconds.unwrap_or(INFERRED_FACT_TTL_SECONDS),
    }
}

/// Canonical TTL in seconds for each `fact_kind`.
pub fn fact_ttl_seconds(fact_kind: &str) -> f64 {
    fact_ttl_seconds_with_overrides(fact_kind, None)
}

fn strip_echoed_json_keys(value: &mut serde_json::Value, depth: usize) {
    if depth >= 4 {
        return;
    }
    const ECHO_KEYS: [&str; 8] = [
        "input", "body", "request", "payload", "data", "ctx", "value", "received",
    ];
    match value {
        serde_json::Value::Object(map) => {
            map.retain(|k, _| !ECHO_KEYS.contains(&k.to_ascii_lowercase().as_str()));
            for v in map.values_mut() {
                strip_echoed_json_keys(v, depth + 1);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                strip_echoed_json_keys(item, depth + 1);
            }
        }
        _ => {}
    }
}

/// Prune echoed request text from upstream complaint messages (`providers/recovery/complaint.py`).
pub fn prune_echoed_request(complaint: &str, echoed_fragments: &[String]) -> String {
    let source = if complaint.trim_start().starts_with('{')
        && let Ok(mut parsed) = serde_json::from_str::<serde_json::Value>(complaint)
    {
        strip_echoed_json_keys(&mut parsed, 0);
        parsed.to_string()
    } else {
        complaint.to_string()
    };
    let mut bounded = if source.len() > MAX_RAW_CHARS {
        let mut end = MAX_RAW_CHARS;
        while !source.is_char_boundary(end) && end > 0 {
            end -= 1;
        }
        source[..end].to_string()
    } else {
        source
    };
    for frag in echoed_fragments {
        let trimmed = frag.trim();
        if trimmed.len() >= 12 && bounded.contains(trimmed) {
            bounded = bounded.replace(trimmed, " ");
        }
    }
    bounded
}

/// Request context supplied to recovery classification.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RecoveryContext {
    pub status_code: Option<u16>,
    pub body: String,
    #[serde(default)]
    pub headers: Vec<(String, String)>,
    #[serde(default)]
    pub surface: String,
    #[serde(default)]
    pub sent_reasoning_field: Option<String>,
    #[serde(default)]
    pub sent_structured_output: bool,
    #[serde(default)]
    pub sent_tools_count: usize,
    #[serde(default)]
    pub sent_prompt_cache_ttl: Option<String>,
    #[serde(default)]
    pub echoed_fragments: Vec<String>,
}

/// One learned fact emitted by refusal classification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecoveryFact {
    pub fact_kind: String,
    pub value: serde_json::Value,
    pub ttl_seconds: f64,
}

/// Concrete mutation step the recovery ladder proposes before retrying.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryActionPlan {
    None,
    ClampMaxTokens,
    StripReasoningField,
    StripOutputConfigEffort,
    FallbackManualThinkingBudget,
    DowngradeReasoningEffort,
    StripHistoryThinking,
    StripStructuredOutput,
    StripToolStrict,
    SanitizeToolSchemas,
    CapToolsCount,
    ForceToolChoiceAuto,
    StripPromptCacheTtl,
    SwitchSurface,
    FailWithholdModel,
    RotateCredential,
}

/// Full outcome combining `ExecutionFailure`, learned facts, and next recovery step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassificationOutcome {
    pub failure: ExecutionFailure,
    pub pruned_complaint: String,
    pub action: RecoveryActionPlan,
    pub extracted_limit: Option<u64>,
    pub facts: Vec<RecoveryFact>,
}

fn push_fact(facts: &mut Vec<RecoveryFact>, kind: &str, value: serde_json::Value) {
    facts.push(RecoveryFact {
        fact_kind: kind.to_string(),
        value,
        ttl_seconds: fact_ttl_seconds(kind),
    });
}

fn extract_output_cap(complaint: &str) -> Option<u64> {
    static OUTPUT_CAP_RE: OnceLock<Regex> = OnceLock::new();
    let re = OUTPUT_CAP_RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:max_output_tokens|max_completion_tokens|max_tokens|output[_\s]+tokens?)[^0-9]{0,40}(?:must be|<=|less than or equal to|at most|exceeds?(?: the)? maximum(?: of)?|cannot exceed|max(?:imum)?(?: allowed)?(?: is|:)?)\s*(\d{2,7})",
        )
        .expect("valid output cap regex")
    });
    re.captures(complaint)
        .and_then(|c| c.get(1))
        .and_then(|m| m.as_str().parse::<u64>().ok())
        .filter(|&v| v > 0)
}

fn extract_tools_max_count(complaint: &str) -> Option<u64> {
    static TOOLS_COUNT_RE: OnceLock<Regex> = OnceLock::new();
    let re = TOOLS_COUNT_RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:tools|functions)[^0-9]{0,40}(?:at most|maximum(?: of)?|<=|no more than|limit(?:ed)? to|exceeds?)\s*(\d{1,4})",
        )
        .expect("valid tools count regex")
    });
    re.captures(complaint)
        .and_then(|c| c.get(1))
        .and_then(|m| m.as_str().parse::<u64>().ok())
        .filter(|&v| v > 0)
}

pub fn complaint_is_about_the_body(complaint: &str, field: &str) -> bool {
    static HISTORY_LOC_RE: OnceLock<Regex> = OnceLock::new();
    static OC_EFFORT_EXTRA_RE: OnceLock<Regex> = OnceLock::new();
    let hist_re = HISTORY_LOC_RE
        .get_or_init(|| Regex::new(r"\bmessages\.\d+\.").expect("valid history loc regex"));
    let lower = complaint.to_ascii_lowercase();
    if hist_re.is_match(&lower) {
        return true;
    }
    let field_lower = field.to_ascii_lowercase();
    if field_lower == "output_config" {
        let oc_re = OC_EFFORT_EXTRA_RE.get_or_init(|| {
            Regex::new(r"\boutput_config\.effort:\s*extra\b").expect("valid oc effort extra regex")
        });
        if oc_re.is_match(&lower) {
            return false;
        }
    }
    let pattern = format!(r"\b{}\.[\w.\[\]]+:\s*extra\b", regex::escape(&field_lower));
    Regex::new(&pattern)
        .map(|re| re.is_match(&lower))
        .unwrap_or(false)
}

fn has_sampling_parameter_evidence(complaint: &str) -> bool {
    static SAMPLING_RE: OnceLock<Regex> = OnceLock::new();
    let re = SAMPLING_RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:top_p|top_k|min_p|temperature|seed|frequency_penalty|presence_penalty|repetition_penalty|length_penalty)\b",
        )
        .expect("valid sampling param regex")
    });
    re.is_match(complaint)
}

fn mentions_adaptive_thinking_rejection(complaint: &str) -> bool {
    static ADAPTIVE_RE: OnceLock<Regex> = OnceLock::new();
    static THINKING_RE: OnceLock<Regex> = OnceLock::new();
    let adaptive_re =
        ADAPTIVE_RE.get_or_init(|| Regex::new(r"(?i)\badaptive\b").expect("valid adaptive regex"));
    let thinking_re =
        THINKING_RE.get_or_init(|| Regex::new(r"(?i)\bthinking\b").expect("valid thinking regex"));
    adaptive_re.is_match(complaint) && thinking_re.is_match(complaint)
}

fn mentions_output_config_effort_refusal(complaint: &str) -> bool {
    static OC_RE: OnceLock<Regex> = OnceLock::new();
    static EFFORT_RE: OnceLock<Regex> = OnceLock::new();
    static THINKING_RE: OnceLock<Regex> = OnceLock::new();
    let oc_re = OC_RE.get_or_init(|| Regex::new(r"(?i)\boutput_config\b").expect("valid oc regex"));
    let effort_re =
        EFFORT_RE.get_or_init(|| Regex::new(r"(?i)\beffort\b").expect("valid effort regex"));
    let thinking_re =
        THINKING_RE.get_or_init(|| Regex::new(r"(?i)\bthinking\b").expect("valid thinking regex"));

    let lower = complaint.to_ascii_lowercase();
    if (lower.contains("format") || lower.contains("json_schema") || lower.contains("structured"))
        && !lower.contains("effort")
    {
        return false;
    }
    let names_output_config = oc_re.is_match(&lower)
        && (lower.contains("effort")
            || (!lower.contains("format")
                && !lower.contains("json_schema")
                && !lower.contains("structured")));
    let names_effort_without_thinking = effort_re.is_match(&lower) && !thinking_re.is_match(&lower);
    (names_output_config || names_effort_without_thinking)
        && !has_sampling_parameter_evidence(&lower)
}

fn mentions_tool_strict_refusal(complaint: &str) -> bool {
    let lower = complaint.to_ascii_lowercase();
    lower.contains("strict")
        && (lower.contains("tool")
            || lower.contains("extra inputs are not permitted")
            || lower.contains("unrecognized")
            || lower.contains("unknown")
            || lower.contains("unsupported")
            || lower.contains("invalid"))
}

fn mentions_reasoning_rejection(complaint: &str) -> bool {
    let lower = complaint.to_ascii_lowercase();
    const PATTERNS: [&str; 9] = [
        "reasoning_effort",
        "reasoning.effort",
        "thinking.budget_tokens",
        "thinking_budget",
        "enable_thinking",
        "unsupported parameter: 'reasoning'",
        "unsupported value",
        "unknown parameter: 'reasoning",
        "extra inputs are not permitted",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
        && (lower.contains("reasoning") || lower.contains("thinking") || lower.contains("effort"))
}

fn mentions_structured_output_refusal(complaint: &str) -> bool {
    let lower = complaint.to_ascii_lowercase();
    if lower.contains("effort")
        && !lower.contains("format")
        && !lower.contains("json_schema")
        && !lower.contains("structured")
    {
        return false;
    }
    if lower.contains("verbosity")
        && !lower.contains("format")
        && !lower.contains("json_schema")
        && !lower.contains("structured")
    {
        return false;
    }
    (lower.contains("response_format")
        || lower.contains("json_schema")
        || lower.contains("output_config")
        || lower.contains("text.format")
        || lower.contains("structured_output")
        || lower.contains("json_object"))
        && (lower.contains("unsupported")
            || lower.contains("not supported")
            || lower.contains("invalid")
            || lower.contains("extra inputs")
            || lower.contains("unrecognized")
            || lower.contains("unknown")
            || lower.contains("not allowed"))
}

fn mentions_tool_schema_refusal(complaint: &str) -> bool {
    let lower = complaint.to_ascii_lowercase();
    (lower.contains("function.parameters")
        || lower.contains("input_schema")
        || lower.contains("additionalproperties")
        || lower.contains("tool_choice")
        || lower.contains("too long") && lower.contains("name"))
        && (lower.contains("invalid")
            || lower.contains("unsupported")
            || lower.contains("not allowed")
            || lower.contains("required")
            || lower.contains("extra"))
}

fn mentions_surface_refusal(complaint: &str) -> bool {
    let lower = complaint.to_ascii_lowercase();
    lower.contains("only supported in v1/responses")
        || lower.contains("not a chat model")
        || lower.contains("use the responses api")
        || lower.contains("unsupported endpoint")
}

fn mentions_cache_ttl_refusal(complaint: &str) -> bool {
    let lower = complaint.to_ascii_lowercase();
    lower.contains("cache_control")
        && (lower.contains("ttl")
            || lower.contains("extra inputs")
            || lower.contains("unsupported"))
}

/// Standard prompt fallback instruction for `json_object` / `json_schema` structured outputs.
pub const JSON_OBJECT_INSTRUCTION: &str = "Respond with a single valid JSON object and nothing else. Do not wrap it in Markdown code fences and do not add commentary.";

fn canonicalize_json(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut entries: Vec<(&String, &serde_json::Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            let mut out = serde_json::Map::new();
            for (k, v) in entries {
                out.insert(k.clone(), canonicalize_json(v));
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(canonicalize_json).collect())
        }
        other => other.clone(),
    }
}

/// Render a prompt-fallback instruction for any structured-output spec (`core/anthropic/structured_output.py`).
pub fn render_response_format_instruction(spec: &serde_json::Value) -> Option<String> {
    let obj = spec.as_object()?;
    let format_type = obj.get("type").and_then(serde_json::Value::as_str)?;
    match format_type {
        "text" => None,
        "json_object" => Some(JSON_OBJECT_INSTRUCTION.to_string()),
        "json_schema" => {
            let source = obj
                .get("json_schema")
                .and_then(serde_json::Value::as_object)
                .unwrap_or(obj);
            let schema = source.get("schema").filter(|v| v.is_object())?;
            let name_label = source
                .get("name")
                .and_then(serde_json::Value::as_str)
                .filter(|s| !s.is_empty())
                .map(|n| format!(" named '{n}'"))
                .unwrap_or_default();
            let canonical_schema = canonicalize_json(schema);
            let dumped = serde_json::to_string(&canonical_schema).ok()?;
            Some(format!(
                "{JSON_OBJECT_INSTRUCTION} The object{name_label} must validate against this JSON Schema:\n{dumped}"
            ))
        }
        _ => None,
    }
}

/// Clone an Anthropic Messages body without `output_config.format`, injecting prompt fallback into `system`.
pub fn apply_anthropic_structured_output_fallback(
    body: &serde_json::Value,
) -> Option<serde_json::Value> {
    let mut cloned = body.as_object()?.clone();
    let oc = cloned.get_mut("output_config")?.as_object_mut()?;
    let fmt = oc.remove("format")?;
    if !fmt.is_object() {
        return None;
    }
    if oc.is_empty() {
        cloned.remove("output_config");
    }
    if let Some(instruction) = render_response_format_instruction(&fmt) {
        match cloned.get_mut("system") {
            Some(serde_json::Value::String(existing)) => {
                if existing.is_empty() {
                    *existing = instruction;
                } else {
                    *existing = format!("{existing}\n\n{instruction}");
                }
            }
            Some(serde_json::Value::Array(blocks)) => {
                blocks.push(serde_json::json!({"type": "text", "text": instruction}));
            }
            _ => {
                cloned.insert("system".to_string(), serde_json::Value::String(instruction));
            }
        }
    }
    Some(serde_json::Value::Object(cloned))
}

/// Clone an OpenAI Chat body without `response_format`, injecting prompt fallback into `messages[0]`.
pub fn apply_chat_structured_output_fallback(
    body: &serde_json::Value,
) -> Option<serde_json::Value> {
    let mut cloned = body.as_object()?.clone();
    let fmt = cloned.remove("response_format")?;
    if !fmt.is_object() {
        return None;
    }
    if let Some(instruction) = render_response_format_instruction(&fmt) {
        let msgs = cloned
            .entry("messages")
            .or_insert_with(|| serde_json::Value::Array(Vec::new()));
        if let Some(arr) = msgs.as_array_mut() {
            let updated_first = arr
                .first_mut()
                .and_then(serde_json::Value::as_object_mut)
                .filter(|m| m.get("role").and_then(serde_json::Value::as_str) == Some("system"))
                .is_some_and(|sys| match sys.get_mut("content") {
                    Some(serde_json::Value::String(existing)) => {
                        *existing = if existing.is_empty() {
                            instruction.clone()
                        } else {
                            format!("{existing}\n\n{instruction}")
                        };
                        true
                    }
                    Some(serde_json::Value::Array(blocks)) => {
                        blocks.push(serde_json::json!({"type": "text", "text": instruction}));
                        true
                    }
                    _ => false,
                });
            if !updated_first {
                arr.insert(
                    0,
                    serde_json::json!({"role": "system", "content": instruction}),
                );
            }
        }
    }
    Some(serde_json::Value::Object(cloned))
}

/// Clone an Anthropic body downgraded from `thinking.type == "adaptive"` to a manual `budget_tokens`.
pub fn apply_manual_thinking_fallback(
    body: &serde_json::Value,
    budget: u64,
    preserve_effort: bool,
) -> Option<serde_json::Value> {
    let mut cloned = body.as_object()?.clone();
    let max_tokens = cloned.get("max_tokens").and_then(serde_json::Value::as_u64);
    let bounded = match max_tokens {
        Some(mt) if mt <= 1 => None,
        Some(mt) => Some(budget.clamp(1024.min(mt - 1), mt - 1)),
        None => Some(budget.max(1024)),
    };
    if !preserve_effort && let Some(serde_json::Value::Object(oc)) = cloned.get_mut("output_config")
    {
        oc.remove("effort");
        if oc.is_empty() {
            cloned.remove("output_config");
        }
    }
    let Some(b) = bounded else {
        cloned.remove("thinking");
        return None;
    };
    cloned.insert(
        "thinking".to_string(),
        serde_json::json!({"type": "enabled", "budget_tokens": b}),
    );
    Some(serde_json::Value::Object(cloned))
}

/// Classify a provider error + recovery context into learned facts and next progressive step.
pub fn classify_recovery_complaint(ctx: &RecoveryContext) -> ClassificationOutcome {
    let pruned = prune_echoed_request(&ctx.body, &ctx.echoed_fragments);
    let failure = classify_provider_failure(ctx.status_code, &pruned, &ctx.headers);
    let mut facts = Vec::new();

    if matches!(
        failure.kind,
        FailureKind::Authentication
            | FailureKind::Quota
            | FailureKind::RateLimit
            | FailureKind::FreeTier
    ) || failure.is_region_refusal
    {
        return ClassificationOutcome {
            failure,
            pruned_complaint: pruned,
            action: RecoveryActionPlan::RotateCredential,
            extracted_limit: None,
            facts,
        };
    }

    if failure.is_model_withheld {
        push_fact(&mut facts, FACT_MODEL_WITHHELD, serde_json::json!(true));
        return ClassificationOutcome {
            failure,
            pruned_complaint: pruned,
            action: RecoveryActionPlan::FailWithholdModel,
            extracted_limit: None,
            facts,
        };
    }

    if ctx.status_code == Some(400) || ctx.status_code == Some(422) {
        if let Some(cap) = extract_output_cap(&pruned) {
            push_fact(&mut facts, FACT_OUTPUT_CAP, serde_json::json!(cap));
            return ClassificationOutcome {
                failure,
                pruned_complaint: pruned,
                action: RecoveryActionPlan::ClampMaxTokens,
                extracted_limit: Some(cap),
                facts,
            };
        }
        if let Some(ttl) = &ctx.sent_prompt_cache_ttl
            && mentions_cache_ttl_refusal(&pruned)
        {
            push_fact(
                &mut facts,
                FACT_PROMPT_CACHE_LIFETIME_REFUSED,
                serde_json::json!(ttl),
            );
            return ClassificationOutcome {
                failure,
                pruned_complaint: pruned,
                action: RecoveryActionPlan::StripPromptCacheTtl,
                extracted_limit: None,
                facts,
            };
        }
        if mentions_surface_refusal(&pruned) {
            push_fact(
                &mut facts,
                FACT_PREFERRED_SURFACE_REFUSED,
                serde_json::json!(ctx.surface),
            );
            return ClassificationOutcome {
                failure,
                pruned_complaint: pruned,
                action: RecoveryActionPlan::SwitchSurface,
                extracted_limit: None,
                facts,
            };
        }
        if ctx
            .sent_reasoning_field
            .as_deref()
            .is_some_and(|f| f == "thinking" || f == "thinking.adaptive")
            && !complaint_is_about_the_body(&pruned, "thinking")
            && mentions_adaptive_thinking_rejection(&pruned)
        {
            push_fact(
                &mut facts,
                FACT_EFFORT_VALUE_REJECTED,
                serde_json::json!("thinking.type=adaptive"),
            );
            return ClassificationOutcome {
                failure,
                pruned_complaint: pruned,
                action: RecoveryActionPlan::FallbackManualThinkingBudget,
                extracted_limit: None,
                facts,
            };
        }
        if ctx
            .sent_reasoning_field
            .as_deref()
            .is_some_and(|f| f == "output_config" || f == "output_config.effort")
            && !complaint_is_about_the_body(&pruned, "output_config")
            && mentions_output_config_effort_refusal(&pruned)
        {
            push_fact(
                &mut facts,
                FACT_REASONING_FIELD_REJECTED,
                serde_json::json!("output_config"),
            );
            return ClassificationOutcome {
                failure,
                pruned_complaint: pruned,
                action: RecoveryActionPlan::StripOutputConfigEffort,
                extracted_limit: None,
                facts,
            };
        }
        if ctx.sent_reasoning_field.is_some() && mentions_reasoning_rejection(&pruned) {
            let field = ctx.sent_reasoning_field.as_deref().unwrap_or("reasoning");
            push_fact(
                &mut facts,
                FACT_REASONING_FIELD_REJECTED,
                serde_json::json!(field),
            );
            return ClassificationOutcome {
                failure,
                pruned_complaint: pruned,
                action: RecoveryActionPlan::StripReasoningField,
                extracted_limit: None,
                facts,
            };
        }
        if ctx.sent_structured_output && mentions_structured_output_refusal(&pruned) {
            push_fact(
                &mut facts,
                FACT_STRUCTURED_OUTPUT_UNSUPPORTED,
                serde_json::json!(true),
            );
            return ClassificationOutcome {
                failure,
                pruned_complaint: pruned,
                action: RecoveryActionPlan::StripStructuredOutput,
                extracted_limit: None,
                facts,
            };
        }
        if ctx.sent_tools_count > 0
            && let Some(max_tools) = extract_tools_max_count(&pruned)
        {
            push_fact(
                &mut facts,
                FACT_RESPONSES_TOOLS_MAX_COUNT,
                serde_json::json!(max_tools),
            );
            return ClassificationOutcome {
                failure,
                pruned_complaint: pruned,
                action: RecoveryActionPlan::CapToolsCount,
                extracted_limit: Some(max_tools),
                facts,
            };
        }
        if (ctx.sent_tools_count > 0 || pruned.to_ascii_lowercase().contains("tool"))
            && mentions_tool_strict_refusal(&pruned)
        {
            return ClassificationOutcome {
                failure,
                pruned_complaint: pruned,
                action: RecoveryActionPlan::StripToolStrict,
                extracted_limit: None,
                facts,
            };
        }
        if mentions_tool_schema_refusal(&pruned) {
            if pruned.to_ascii_lowercase().contains("tool_choice") {
                push_fact(
                    &mut facts,
                    FACT_RESPONSES_TOOL_CHOICE_AUTO_ONLY,
                    serde_json::json!(true),
                );
                return ClassificationOutcome {
                    failure,
                    pruned_complaint: pruned,
                    action: RecoveryActionPlan::ForceToolChoiceAuto,
                    extracted_limit: None,
                    facts,
                };
            }
            push_fact(
                &mut facts,
                FACT_RESPONSES_TOOL_SCHEMA_KEYWORD,
                serde_json::json!(true),
            );
            return ClassificationOutcome {
                failure,
                pruned_complaint: pruned,
                action: RecoveryActionPlan::SanitizeToolSchemas,
                extracted_limit: None,
                facts,
            };
        }
    }

    ClassificationOutcome {
        failure,
        pruned_complaint: pruned,
        action: RecoveryActionPlan::None,
        extracted_limit: None,
        facts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_output_cap_reasoning_reject_and_echo_pruning() {
        let out_cap = classify_recovery_complaint(&RecoveryContext {
            status_code: Some(400),
            body: "max_output_tokens must be <= 16384".to_string(),
            ..Default::default()
        });
        assert_eq!(out_cap.action, RecoveryActionPlan::ClampMaxTokens);
        assert_eq!(out_cap.extracted_limit, Some(16384));
        assert_eq!(out_cap.facts[0].fact_kind, FACT_OUTPUT_CAP);
        assert_eq!(out_cap.facts[0].ttl_seconds, STATED_FACT_TTL_SECONDS);

        let r_reject = classify_recovery_complaint(&RecoveryContext {
            status_code: Some(400),
            body: "Unsupported parameter: 'reasoning_effort'".to_string(),
            sent_reasoning_field: Some("reasoning_effort".to_string()),
            ..Default::default()
        });
        assert_eq!(r_reject.action, RecoveryActionPlan::StripReasoningField);
        assert_eq!(r_reject.facts[0].fact_kind, FACT_REASONING_FIELD_REJECTED);

        // Echoed user prompt mentioning max_tokens is stripped before classification
        let echoed = classify_recovery_complaint(&RecoveryContext {
            status_code: Some(400),
            body: "Bad request near user text: max_output_tokens must be <= 512".to_string(),
            echoed_fragments: vec!["max_output_tokens must be <= 512".to_string()],
            ..Default::default()
        });
        assert_eq!(echoed.action, RecoveryActionPlan::None);
    }

    #[test]
    fn classifies_additional_python_rungs_and_helpers() {
        // 1. tools[].strict refusal
        let strict_res = classify_recovery_complaint(&RecoveryContext {
            status_code: Some(400),
            body: "tools.0.strict: Extra inputs are not permitted".to_string(),
            sent_tools_count: 2,
            ..Default::default()
        });
        assert_eq!(strict_res.action, RecoveryActionPlan::StripToolStrict);
        assert!(strict_res.facts.is_empty());

        // 2. output_config.effort refusal (even when structured output is active)
        let effort_res = classify_recovery_complaint(&RecoveryContext {
            status_code: Some(400),
            body: "output_config.effort: Extra inputs are not permitted".to_string(),
            sent_reasoning_field: Some("output_config".to_string()),
            sent_structured_output: true,
            ..Default::default()
        });
        assert_eq!(
            effort_res.action,
            RecoveryActionPlan::StripOutputConfigEffort
        );
        assert_eq!(effort_res.facts[0].fact_kind, FACT_REASONING_FIELD_REJECTED);

        // 3. thinking.type == "adaptive" -> manual budget fallback
        let adaptive_res = classify_recovery_complaint(&RecoveryContext {
            status_code: Some(400),
            body: "thinking.type: 'adaptive' is not supported for this model".to_string(),
            sent_reasoning_field: Some("thinking".to_string()),
            ..Default::default()
        });
        assert_eq!(
            adaptive_res.action,
            RecoveryActionPlan::FallbackManualThinkingBudget
        );
        assert_eq!(adaptive_res.facts[0].fact_kind, FACT_EFFORT_VALUE_REJECTED);
        assert_eq!(
            adaptive_res.facts[0].value,
            serde_json::json!("thinking.type=adaptive")
        );

        let body = serde_json::json!({
            "model": "claude-sonnet",
            "max_tokens": 8192,
            "thinking": {"type": "adaptive"},
            "output_config": {
                "effort": "high",
                "format": {
                    "type": "json_schema",
                    "name": "answer",
                    "schema": {"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "integer"}}}
                }
            }
        });
        let downgraded =
            apply_manual_thinking_fallback(&body, 4096, true).expect("manual fallback");
        assert_eq!(
            downgraded["thinking"],
            serde_json::json!({"type": "enabled", "budget_tokens": 4096})
        );
        assert_eq!(downgraded["output_config"]["effort"], "high");

        let so_fallback =
            apply_anthropic_structured_output_fallback(&body).expect("structured fallback");
        assert!(so_fallback["output_config"].get("format").is_none());
        let sys = so_fallback["system"].as_str().expect("system instruction");
        assert!(sys.contains(JSON_OBJECT_INSTRUCTION));
        assert!(sys.contains("JSON Schema"));

        // 4. All 27 fact kinds have positive TTLs and overrides apply per evidence class
        assert_eq!(ALLOWED_FACT_KINDS.len(), 27);
        for kind in ALLOWED_FACT_KINDS {
            assert!(fact_ttl_seconds(kind) > 0.0, "missing TTL for {kind}");
        }
        let ov = FactTtlOverrides {
            stated_seconds: Some(120.0),
            inferred_seconds: Some(60.0),
            withheld_seconds: Some(30.0),
        };
        assert_eq!(
            fact_ttl_seconds_with_overrides(FACT_MEDIA_PARAM_REQUIRED, Some(ov)),
            120.0
        );
        assert_eq!(
            fact_ttl_seconds_with_overrides(FACT_MEDIA_ENDPOINT_SURFACE, Some(ov)),
            60.0
        );
        assert_eq!(
            fact_ttl_seconds_with_overrides(FACT_MODEL_WITHHELD, Some(ov)),
            30.0
        );
    }
}

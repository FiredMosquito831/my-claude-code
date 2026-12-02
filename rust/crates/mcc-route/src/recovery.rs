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

/// All permitted `fact_kind` keys from `providers/recovery/facts.py::ALLOWED_FACT_KINDS`.
pub const ALLOWED_FACT_KINDS: [&str; 21] = [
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
];

/// Canonical TTL in seconds for each `fact_kind`.
pub fn fact_ttl_seconds(fact_kind: &str) -> f64 {
    match fact_kind {
        FACT_OUTPUT_CAP
        | FACT_EFFORT_ENUM
        | FACT_MODELS_ETAG
        | FACT_RESPONSES_TOOL_NAME_MAX_LENGTH
        | FACT_RESPONSES_TOOL_SCHEMA_KEYWORD
        | FACT_RESPONSES_TOOLS_MAX_COUNT
        | FACT_PROMPT_CACHE_LIFETIME_REFUSED
        | FACT_CLIENT_IDENTITY_REQUIRED => STATED_FACT_TTL_SECONDS,
        FACT_MODEL_WITHHELD => WITHHELD_FACT_TTL_SECONDS,
        _ => INFERRED_FACT_TTL_SECONDS,
    }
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
    DowngradeReasoningEffort,
    StripHistoryThinking,
    StripStructuredOutput,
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
    (lower.contains("response_format")
        || lower.contains("json_schema")
        || lower.contains("output_config")
        || lower.contains("text.format"))
        && (lower.contains("unsupported")
            || lower.contains("not supported")
            || lower.contains("invalid")
            || lower.contains("extra inputs"))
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
}

//! Prompt-cache lifetime adaptation and wire-body marker placement/rewriting.
//!
//! Mirrors `config/prompt_cache_lifetimes.py`, `application/prompt_cache.py`,
//! `providers/anthropic_messages/request.py`, and `providers/openai_chat/prompt_cache.py`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::HashSet;

pub const PROMPT_CACHE_TTL_CLIENT: &str = "client";
pub const PROMPT_CACHE_TTL_INHERIT: &str = "inherit";
pub const PROMPT_CACHE_TTL_NULL: &str = "null";
pub const PROMPT_CACHE_TTL_MIN_MINUTES: u64 = 1;
pub const PROMPT_CACHE_TTL_MAX_MINUTES: u64 = 60;

pub const MODEL_OVERRIDE_SOURCE: &str = "model override";
pub const PROVIDER_OVERRIDE_SOURCE: &str = "provider override";
pub const GLOBAL_PROMPT_CACHE_TTL_ENV: &str = "PROMPT_CACHE_TTL";

pub const ANTHROPIC_MESSAGES_LIFETIMES: &str = "anthropic_messages";
pub const ANTHROPIC_MESSAGES_GATEWAY_LIFETIMES: &str = "anthropic_messages_gateway";
pub const OPENROUTER_ANTHROPIC_LIFETIMES: &str = "openrouter_anthropic";
pub const OPENAI_RETENTION_LIFETIMES: &str = "openai_retention";
pub const AUTOMATIC_PROMPT_CACHE: &str = "automatic";

pub const PLACEMENT_CLIENT_MARKERS: &str = "client_markers";
pub const PLACEMENT_TOP_LEVEL_MARKER: &str = "top_level_marker";
pub const PLACEMENT_BODY_FIELD: &str = "body_field";
pub const PLACEMENT_NONE: &str = "none";

pub const AUTOMATIC_PROMPT_CACHE_PROVIDERS: [&str; 16] = [
    "agnes",
    "bai",
    "chatgpt_oauth",
    "deepseek",
    "gemini",
    "hypercharm",
    "mistral",
    "mistral_codestral",
    "mistral_vibe",
    "nous_portal",
    "nvidia_nim",
    "open_router",
    "openai",
    "opencode",
    "opencode_go",
    "vertex",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheLifetime {
    pub minutes: u64,
    pub wire: String,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptCacheLifetimeFamily {
    pub family_id: String,
    #[serde(default)]
    pub label: String,
    pub wire_field: String,
    pub lifetimes: Vec<CacheLifetime>,
    pub default_wire: String,
    pub automatic_marker: bool,
    pub lifetimes_known: bool,
    pub rows_only: bool,
    pub refusal_per_host: bool,
    pub placement: String,
    #[serde(default)]
    pub source: String,
}

impl PromptCacheLifetimeFamily {
    pub fn is_automatic(&self) -> bool {
        self.lifetimes.is_empty()
    }
}

fn family_by_id(id: &str) -> Option<PromptCacheLifetimeFamily> {
    match id {
        ANTHROPIC_MESSAGES_LIFETIMES => Some(PromptCacheLifetimeFamily {
            family_id: ANTHROPIC_MESSAGES_LIFETIMES.to_string(),
            label: "Anthropic Messages".to_string(),
            wire_field: "cache_control.ttl".to_string(),
            lifetimes: vec![
                CacheLifetime {
                    minutes: 5,
                    wire: "5m".to_string(),
                    label: "5 min".to_string(),
                },
                CacheLifetime {
                    minutes: 60,
                    wire: "1h".to_string(),
                    label: "1 h".to_string(),
                },
            ],
            default_wire: "5m".to_string(),
            automatic_marker: true,
            lifetimes_known: true,
            rows_only: false,
            refusal_per_host: false,
            placement: PLACEMENT_CLIENT_MARKERS.to_string(),
            source: "platform.claude.com/docs/en/build-with-claude/prompt-caching".to_string(),
        }),
        ANTHROPIC_MESSAGES_GATEWAY_LIFETIMES => Some(PromptCacheLifetimeFamily {
            family_id: ANTHROPIC_MESSAGES_GATEWAY_LIFETIMES.to_string(),
            label: "Anthropic Messages gateway".to_string(),
            wire_field: "cache_control.ttl".to_string(),
            lifetimes: vec![
                CacheLifetime {
                    minutes: 5,
                    wire: "5m".to_string(),
                    label: "5 min".to_string(),
                },
                CacheLifetime {
                    minutes: 60,
                    wire: "1h".to_string(),
                    label: "1 h".to_string(),
                },
            ],
            default_wire: "5m".to_string(),
            automatic_marker: false,
            lifetimes_known: false,
            rows_only: true,
            refusal_per_host: true,
            placement: PLACEMENT_CLIENT_MARKERS.to_string(),
            source: "no lifetime published by the gateway (commandcode.ai/docs/provider, opencode.ai/docs/zen); Anthropic's spelling from platform.claude.com/docs/en/build-with-claude/prompt-caching".to_string(),
        }),
        OPENROUTER_ANTHROPIC_LIFETIMES => Some(PromptCacheLifetimeFamily {
            family_id: OPENROUTER_ANTHROPIC_LIFETIMES.to_string(),
            label: "OpenRouter, Claude upstream".to_string(),
            wire_field: "cache_control.ttl".to_string(),
            lifetimes: vec![
                CacheLifetime {
                    minutes: 5,
                    wire: "5m".to_string(),
                    label: "5 min".to_string(),
                },
                CacheLifetime {
                    minutes: 60,
                    wire: "1h".to_string(),
                    label: "1 h".to_string(),
                },
            ],
            default_wire: "5m".to_string(),
            automatic_marker: true,
            lifetimes_known: true,
            rows_only: false,
            refusal_per_host: false,
            placement: PLACEMENT_TOP_LEVEL_MARKER.to_string(),
            source: "openrouter.ai/docs/guides/best-practices/prompt-caching".to_string(),
        }),
        OPENAI_RETENTION_LIFETIMES => Some(PromptCacheLifetimeFamily {
            family_id: OPENAI_RETENTION_LIFETIMES.to_string(),
            label: "OpenAI prompt cache retention".to_string(),
            wire_field: "prompt_cache_retention".to_string(),
            lifetimes: vec![
                CacheLifetime {
                    minutes: 5,
                    wire: "in_memory".to_string(),
                    label: "in memory, about 5-10 min".to_string(),
                },
                CacheLifetime {
                    minutes: 24 * 60,
                    wire: "24h".to_string(),
                    label: "24 h".to_string(),
                },
            ],
            default_wire: "in_memory".to_string(),
            automatic_marker: false,
            lifetimes_known: true,
            rows_only: false,
            refusal_per_host: false,
            placement: PLACEMENT_BODY_FIELD.to_string(),
            source: "learn.microsoft.com/azure/foundry/openai/how-to/prompt-caching; developers.openai.com/api/reference (prompt_cache_retention)".to_string(),
        }),
        AUTOMATIC_PROMPT_CACHE => Some(PromptCacheLifetimeFamily {
            family_id: AUTOMATIC_PROMPT_CACHE.to_string(),
            label: "Automatic caching".to_string(),
            wire_field: String::new(),
            lifetimes: Vec::new(),
            default_wire: String::new(),
            automatic_marker: false,
            lifetimes_known: true,
            rows_only: false,
            refusal_per_host: false,
            placement: PLACEMENT_NONE.to_string(),
            source: "the host's documentation (Gemini implicit caching, DeepSeek context caching, OpenRouter's non-Anthropic upstreams, the ChatGPT/Codex backend) or cache reads in MCC's request log with no marker sent".to_string(),
        }),
        _ => None,
    }
}

/// Family declared for an Anthropic Messages provider (`PROVIDER_PROMPT_CACHE_FAMILY`).
pub fn prompt_cache_family_for(provider_id: &str) -> Option<PromptCacheLifetimeFamily> {
    match provider_id.trim() {
        "anthropic" | "anthropic_oauth" => family_by_id(ANTHROPIC_MESSAGES_LIFETIMES),
        _ => None,
    }
}

/// Whether `provider_id` is a non-Anthropic gateway speaking the Anthropic Messages protocol
/// (`commandcode`, `opencode`, `opencode_go`, custom Messages providers, etc.).
pub fn is_anthropic_messages_gateway_provider(provider_id: &str) -> bool {
    !matches!(provider_id.trim(), "anthropic" | "anthropic_oauth")
}

/// Family declared for any non-Anthropic host speaking Anthropic Messages.
pub fn prompt_cache_gateway_family() -> PromptCacheLifetimeFamily {
    family_by_id(ANTHROPIC_MESSAGES_GATEWAY_LIFETIMES).expect("defined")
}

/// Family for any provider receiving Anthropic Messages wire bodies: Anthropic native or gateway.
pub fn messages_prompt_cache_family_for(provider_id: &str) -> PromptCacheLifetimeFamily {
    prompt_cache_family_for(provider_id).unwrap_or_else(prompt_cache_gateway_family)
}

/// Upstream author segment for OpenRouter `<author>/<slug>` or `~<author>/<slug>` model IDs.
pub fn upstream_author(model_id: &str) -> String {
    let mut text = model_id.trim();
    if let Some(stripped) = text.strip_prefix('~') {
        text = stripped;
    }
    match text.split_once('/') {
        Some((author, slug)) if !slug.is_empty() => author.trim().to_ascii_lowercase(),
        _ => String::new(),
    }
}

/// Family declared for an OpenAI-shaped provider + model request.
pub fn chat_prompt_cache_family_for(
    provider_id: &str,
    model_id: &str,
) -> Option<PromptCacheLifetimeFamily> {
    let pid = provider_id.trim();
    if pid == "open_router" && upstream_author(model_id) == "anthropic" {
        return family_by_id(OPENROUTER_ANTHROPIC_LIFETIMES);
    }
    if pid == "azure_openai" {
        return family_by_id(OPENAI_RETENTION_LIFETIMES);
    }
    if AUTOMATIC_PROMPT_CACHE_PROVIDERS.contains(&pid) {
        return family_by_id(AUTOMATIC_PROMPT_CACHE);
    }
    None
}

/// Family declared for an OpenAI Responses provider + model request.
pub fn responses_prompt_cache_family_for(
    provider_id: &str,
    _model_id: &str,
) -> Option<PromptCacheLifetimeFamily> {
    let pid = provider_id.trim();
    if pid == "azure_openai" {
        return family_by_id(OPENAI_RETENTION_LIFETIMES);
    }
    if AUTOMATIC_PROMPT_CACHE_PROVIDERS.contains(&pid) {
        return family_by_id(AUTOMATIC_PROMPT_CACHE);
    }
    None
}

/// Family declared for a Gemini provider (`gemini`, `vertex`, or other automatic-cache hosts).
pub fn gemini_prompt_cache_family_for(provider_id: &str) -> Option<PromptCacheLifetimeFamily> {
    let pid = provider_id.trim();
    if AUTOMATIC_PROMPT_CACHE_PROVIDERS.contains(&pid) {
        return family_by_id(AUTOMATIC_PROMPT_CACHE);
    }
    None
}

/// Resolve the prompt-cache family for an arbitrary upstream surface (`anthropic`, `openai_chat`,
/// `openai_responses`, `gemini`).
pub fn prompt_cache_family_for_surface(
    surface: &str,
    provider_id: &str,
    model_id: &str,
) -> Option<PromptCacheLifetimeFamily> {
    match surface.trim().to_ascii_lowercase().as_str() {
        "anthropic" | "anthropic_messages" | "messages" => {
            Some(messages_prompt_cache_family_for(provider_id))
        }
        "openai_responses" | "responses" => {
            responses_prompt_cache_family_for(provider_id, model_id)
        }
        "gemini" => gemini_prompt_cache_family_for(provider_id),
        _ => chat_prompt_cache_family_for(provider_id, model_id)
            .or_else(|| prompt_cache_family_for(provider_id)),
    }
}

/// Resolved prompt-cache ask plus the level that set it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptCacheAsk {
    pub minutes: u64,
    pub source: String,
}

/// Precedence order (`model override > provider override > tier > global > client`).
pub fn resolve_prompt_cache_ask(
    model_override_ttl: Option<&str>,
    provider_override_ttl: Option<&str>,
    tier_ttl: Option<&str>,
    global_ttl: Option<&str>,
    family: &PromptCacheLifetimeFamily,
) -> Option<u64> {
    resolve_prompt_cache_ask_with_source(
        model_override_ttl,
        provider_override_ttl,
        tier_ttl.map(|v| ("tier", v)),
        global_ttl,
        family,
    )
    .map(|ask| ask.minutes)
}

/// Precedence order (`model override > provider override > tier > global > client`), preserving `source`.
pub fn resolve_prompt_cache_ask_with_source(
    model_override_ttl: Option<&str>,
    provider_override_ttl: Option<&str>,
    tier: Option<(&str, &str)>,
    global_ttl: Option<&str>,
    family: &PromptCacheLifetimeFamily,
) -> Option<PromptCacheAsk> {
    let rows = [
        (MODEL_OVERRIDE_SOURCE, model_override_ttl),
        (PROVIDER_OVERRIDE_SOURCE, provider_override_ttl),
    ];
    for (source, opt_val) in rows {
        let Some(candidate) = opt_val else {
            continue;
        };
        match parse_ask_setting(candidate) {
            AskParse::Minutes(minutes) => {
                return Some(PromptCacheAsk {
                    minutes,
                    source: source.to_string(),
                });
            }
            AskParse::Stop => return None,
            AskParse::Inherit => continue,
        }
    }
    if family.rows_only {
        return None;
    }
    let mut below: Vec<(&str, &str)> = Vec::new();
    if let Some((tier_name, tier_val)) = tier {
        below.push((tier_name, tier_val));
    }
    if let Some(global_val) = global_ttl {
        below.push((GLOBAL_PROMPT_CACHE_TTL_ENV, global_val));
    }
    for (source, candidate) in below {
        match parse_ask_setting(candidate) {
            AskParse::Minutes(minutes) => {
                return Some(PromptCacheAsk {
                    minutes,
                    source: source.to_string(),
                });
            }
            AskParse::Stop => return None,
            AskParse::Inherit => continue,
        }
    }
    None
}

enum AskParse {
    Minutes(u64),
    Stop,
    Inherit,
}

fn parse_ask_setting(raw: &str) -> AskParse {
    let t = raw.trim().to_ascii_lowercase();
    if t.is_empty() || t == PROMPT_CACHE_TTL_INHERIT {
        return AskParse::Inherit;
    }
    if t == PROMPT_CACHE_TTL_CLIENT || t == PROMPT_CACHE_TTL_NULL {
        return AskParse::Stop;
    }
    if let Ok(m) = t.parse::<u64>()
        && (PROMPT_CACHE_TTL_MIN_MINUTES..=PROMPT_CACHE_TTL_MAX_MINUTES).contains(&m)
    {
        return AskParse::Minutes(m);
    }
    // An invalid/unrecognized value stops inheritance just like Python `prompt_cache_ttl_minutes`.
    AskParse::Stop
}

/// Chosen lifetime plus metadata for wire notes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptCacheLifetimeChoice {
    pub ask_minutes: u64,
    pub family: PromptCacheLifetimeFamily,
    pub sent: Option<CacheLifetime>,
}

impl PromptCacheLifetimeChoice {
    /// Wire-note summary matching `application/prompt_cache.py::PromptCacheLifetimeChoice.note`.
    pub fn note(&self, source: Option<&str>, refused_by_host: &[String]) -> Value {
        let host_lifetimes: Vec<&str> = self
            .family
            .lifetimes
            .iter()
            .map(|l| l.wire.as_str())
            .collect();
        let mut record = Map::new();
        record.insert("requested".to_string(), json!(self.ask_minutes));
        if let Some(src) = source {
            record.insert("from".to_string(), json!(src));
        }
        record.insert(
            "sent".to_string(),
            match &self.sent {
                Some(lt) => json!(lt.wire),
                None => Value::Null,
            },
        );
        record.insert("host_lifetimes".to_string(), json!(host_lifetimes));
        record.insert("declared_for".to_string(), json!(self.family.label));
        if !self.family.lifetimes_known {
            record.insert("host_lifetimes_known".to_string(), json!(false));
        }
        if !refused_by_host.is_empty() {
            let ordered: Vec<&str> = self
                .family
                .lifetimes
                .iter()
                .filter(|lt| refused_by_host.iter().any(|r| r == &lt.wire))
                .map(|lt| lt.wire.as_str())
                .collect();
            if !ordered.is_empty() {
                record.insert("refused_by_host".to_string(), json!(ordered));
            }
        }
        Value::Object(record)
    }
}

/// Select the shortest accepted lifetime `>= ask_minutes`, else longest remaining (`IV.2`).
pub fn choose_prompt_cache_lifetime(
    ask_minutes: u64,
    family: &PromptCacheLifetimeFamily,
    refused_wires: &HashSet<String>,
) -> PromptCacheLifetimeChoice {
    if family.is_automatic() {
        return PromptCacheLifetimeChoice {
            ask_minutes,
            family: family.clone(),
            sent: None,
        };
    }
    if !family.lifetimes_known && !refused_wires.is_empty() {
        // Gateway whose lifetimes are unknown stops sending lifetimes after first refusal.
        return PromptCacheLifetimeChoice {
            ask_minutes,
            family: family.clone(),
            sent: None,
        };
    }
    let remaining: Vec<CacheLifetime> = family
        .lifetimes
        .iter()
        .filter(|lt| !refused_wires.contains(&lt.wire))
        .cloned()
        .collect();
    let sent = remaining
        .iter()
        .find(|lt| lt.minutes >= ask_minutes)
        .or_else(|| remaining.last())
        .cloned();
    PromptCacheLifetimeChoice {
        ask_minutes,
        family: family.clone(),
        sent,
    }
}

/// Apply chosen lifetime to an Anthropic Messages wire JSON body (`providers/anthropic_messages/request.py`).
pub fn apply_anthropic_prompt_cache_lifetime(
    body: &mut Value,
    choice: Option<&PromptCacheLifetimeChoice>,
) {
    let Some(ch) = choice else {
        return;
    };
    let Some(ref lifetime) = ch.sent else {
        return;
    };
    let mut marker_count = 0usize;
    retimed_in_body(
        body,
        &lifetime.wire,
        &ch.family.default_wire,
        &mut marker_count,
    );
    if marker_count == 0
        && ch.family.automatic_marker
        && let Some(map) = body.as_object_mut()
    {
        map.insert(
            "cache_control".to_string(),
            json!({"type": "ephemeral", "ttl": lifetime.wire}),
        );
    }
}

fn retimed_in_body(body: &mut Value, wire: &str, default_wire: &str, count: &mut usize) {
    let Some(map) = body.as_object_mut() else {
        return;
    };
    retime_marker(map, wire, default_wire, count);
    for key in ["tools", "system"] {
        if let Some(items) = map.get_mut(key).and_then(Value::as_array_mut) {
            for item in items {
                retime_recursive(item, wire, default_wire, count);
            }
        }
    }
    if let Some(msgs) = map.get_mut("messages").and_then(Value::as_array_mut) {
        for msg in msgs {
            if let Some(content) = msg.get_mut("content").and_then(Value::as_array_mut) {
                for block in content {
                    retime_recursive(block, wire, default_wire, count);
                }
            }
        }
    }
}

fn retime_recursive(val: &mut Value, wire: &str, default_wire: &str, count: &mut usize) {
    let Some(map) = val.as_object_mut() else {
        return;
    };
    retime_marker(map, wire, default_wire, count);
    if let Some(nested) = map.get_mut("content").and_then(Value::as_array_mut) {
        for inner in nested {
            retime_recursive(inner, wire, default_wire, count);
        }
    }
}

fn retime_marker(map: &mut Map<String, Value>, wire: &str, default_wire: &str, count: &mut usize) {
    if let Some(marker) = map.get_mut("cache_control").and_then(Value::as_object_mut) {
        *count += 1;
        let current = marker.get("ttl").and_then(Value::as_str);
        if current == Some(wire) || (current.is_none() && wire == default_wire) {
            return;
        }
        marker.insert("ttl".to_string(), json!(wire));
    }
}

/// Apply chosen lifetime to an OpenAI Chat wire JSON body (`providers/openai_chat/prompt_cache.py`).
pub fn apply_chat_prompt_cache_lifetime(
    body: &mut Value,
    choice: Option<&PromptCacheLifetimeChoice>,
) {
    let Some(ch) = choice else {
        return;
    };
    let Some(ref lifetime) = ch.sent else {
        return;
    };
    let Some(map) = body.as_object_mut() else {
        return;
    };
    match ch.family.placement.as_str() {
        PLACEMENT_TOP_LEVEL_MARKER => {
            let mut extra = map
                .get("extra_body")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let mut changed = false;
            if let Some(marker) = extra
                .get_mut("cache_control")
                .and_then(Value::as_object_mut)
            {
                let current = marker.get("ttl").and_then(Value::as_str);
                if current != Some(&lifetime.wire)
                    && !(current.is_none() && lifetime.wire == ch.family.default_wire)
                {
                    marker.insert("ttl".to_string(), json!(lifetime.wire));
                    changed = true;
                }
            } else if ch.family.automatic_marker {
                extra.insert(
                    "cache_control".to_string(),
                    json!({"type": "ephemeral", "ttl": lifetime.wire}),
                );
                changed = true;
            }
            if changed {
                map.insert("extra_body".to_string(), Value::Object(extra));
            }
        }
        PLACEMENT_BODY_FIELD => {
            let field = &ch.family.wire_field;
            if let Some(extra) = map.get_mut("extra_body").and_then(Value::as_object_mut)
                && extra.contains_key(field)
            {
                extra.insert(field.clone(), json!(lifetime.wire));
            } else {
                map.insert(field.clone(), json!(lifetime.wire));
            }
        }
        _ => {}
    }
}

/// Resolve prompt-cache choice for an OpenAI Responses request (`provider_id`, `model_id`).
pub fn resolve_responses_prompt_cache(
    model_override_ttl: Option<&str>,
    provider_override_ttl: Option<&str>,
    tier_ttl: Option<&str>,
    global_ttl: Option<&str>,
    provider_id: &str,
    model_id: &str,
    refused_wires: &HashSet<String>,
) -> Option<PromptCacheLifetimeChoice> {
    let fam = responses_prompt_cache_family_for(provider_id, model_id)?;
    if fam.is_automatic() {
        return None;
    }
    let ask = resolve_prompt_cache_ask(
        model_override_ttl,
        provider_override_ttl,
        tier_ttl,
        global_ttl,
        &fam,
    )?;
    Some(choose_prompt_cache_lifetime(ask, &fam, refused_wires))
}

/// Resolve prompt-cache choice for a Gemini request (`provider_id`).
pub fn resolve_gemini_prompt_cache(
    model_override_ttl: Option<&str>,
    provider_override_ttl: Option<&str>,
    tier_ttl: Option<&str>,
    global_ttl: Option<&str>,
    provider_id: &str,
    refused_wires: &HashSet<String>,
) -> Option<PromptCacheLifetimeChoice> {
    let fam = gemini_prompt_cache_family_for(provider_id)?;
    if fam.is_automatic() {
        return None;
    }
    let ask = resolve_prompt_cache_ask(
        model_override_ttl,
        provider_override_ttl,
        tier_ttl,
        global_ttl,
        &fam,
    )?;
    Some(choose_prompt_cache_lifetime(ask, &fam, refused_wires))
}

/// Apply chosen lifetime to an OpenAI Responses API JSON body (`prompt_cache_retention` when applicable).
pub fn apply_responses_prompt_cache_lifetime(
    body: &mut Value,
    choice: Option<&PromptCacheLifetimeChoice>,
) {
    let Some(ch) = choice else {
        return;
    };
    let Some(ref lifetime) = ch.sent else {
        return;
    };
    if ch.family.placement == PLACEMENT_BODY_FIELD
        && let Some(map) = body.as_object_mut()
    {
        map.insert(ch.family.wire_field.clone(), json!(lifetime.wire));
    }
}

/// Apply chosen lifetime to a Gemini `generateContent` JSON body (no-op for automatic implicit caching).
pub fn apply_gemini_prompt_cache_lifetime(
    body: &mut Value,
    choice: Option<&PromptCacheLifetimeChoice>,
) {
    let Some(ch) = choice else {
        return;
    };
    let Some(ref lifetime) = ch.sent else {
        return;
    };
    if ch.family.placement == PLACEMENT_BODY_FIELD
        && let Some(map) = body.as_object_mut()
    {
        map.insert(ch.family.wire_field.clone(), json!(lifetime.wire));
    }
}

/// Strip all `cache_control` markers recursively from an Anthropic or Chat wire body.
pub fn strip_cache_control(value: &mut Value) {
    match value {
        Value::Object(map) => {
            map.remove("cache_control");
            for v in map.values_mut() {
                strip_cache_control(v);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                strip_cache_control(item);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_prompt_cache_lifetimes_and_rewrites_bodies() {
        let fam = prompt_cache_family_for("anthropic").unwrap();
        let ask = resolve_prompt_cache_ask(None, None, Some("15"), Some("5"), &fam).unwrap();
        assert_eq!(ask, 15);
        let choice = choose_prompt_cache_lifetime(ask, &fam, &HashSet::new());
        assert_eq!(choice.sent.as_ref().unwrap().wire, "1h");

        // Refusing 1h clamps back to 5m
        let mut refused = HashSet::new();
        refused.insert("1h".to_string());
        let fallback = choose_prompt_cache_lifetime(ask, &fam, &refused);
        assert_eq!(fallback.sent.as_ref().unwrap().wire, "5m");

        // Automatic marker added when body has none
        let mut body = json!({"model": "claude-sonnet-5", "messages": []});
        apply_anthropic_prompt_cache_lifetime(&mut body, Some(&choice));
        assert_eq!(body["cache_control"]["ttl"], "1h");

        // OpenRouter Anthropic chat body placement
        let or_fam =
            chat_prompt_cache_family_for("open_router", "~anthropic/claude-sonnet-latest").unwrap();
        let or_choice = choose_prompt_cache_lifetime(60, &or_fam, &HashSet::new());
        let mut chat_body = json!({"model": "anthropic/claude-sonnet-latest", "messages": []});
        apply_chat_prompt_cache_lifetime(&mut chat_body, Some(&or_choice));
        assert_eq!(chat_body["extra_body"]["cache_control"]["ttl"], "1h");
    }

    #[test]
    fn supports_provider_overrides_gateway_messages_doors_and_responses_gemini() {
        let anth_fam = prompt_cache_family_for("anthropic").unwrap();
        // provider_override beats tier and global; "client" / "null" stops inheritance
        let p_ask =
            resolve_prompt_cache_ask(None, Some("60"), Some("5"), Some("5"), &anth_fam).unwrap();
        assert_eq!(p_ask, 60);
        assert!(
            resolve_prompt_cache_ask(None, Some("client"), Some("60"), None, &anth_fam).is_none()
        );
        assert!(
            resolve_prompt_cache_ask(None, Some("null"), Some("60"), None, &anth_fam).is_none()
        );
        assert!(
            resolve_prompt_cache_ask(None, Some("bogus"), Some("60"), None, &anth_fam).is_none()
        );

        // Gateway Anthropic Messages doors (`commandcode`, `opencode`, custom)
        assert!(prompt_cache_family_for("commandcode").is_none());
        assert!(is_anthropic_messages_gateway_provider("commandcode"));
        assert!(!is_anthropic_messages_gateway_provider("anthropic_oauth"));
        let gw = messages_prompt_cache_family_for("commandcode");
        assert_eq!(gw.family_id, ANTHROPIC_MESSAGES_GATEWAY_LIFETIMES);
        assert!(gw.rows_only);
        assert!(!gw.automatic_marker);
        assert!(gw.refusal_per_host);
        // Gateway ignores global/tier settings, honors provider/model override rows
        assert!(resolve_prompt_cache_ask(None, None, Some("60"), Some("60"), &gw).is_none());
        assert_eq!(
            resolve_prompt_cache_ask(None, Some("15"), Some("5"), Some("5"), &gw),
            Some(15)
        );
        // Unknown gateway stops sending after first refusal
        let mut gw_refused = HashSet::new();
        gw_refused.insert("1h".to_string());
        let gw_choice = choose_prompt_cache_lifetime(15, &gw, &gw_refused);
        assert!(gw_choice.sent.is_none());
        assert_eq!(
            gw_choice.note(Some(PROVIDER_OVERRIDE_SOURCE), &["1h".to_string()])["host_lifetimes_known"],
            false
        );

        // Gateway choice never adds an automatic cache_control marker if body has none
        let gw_ok = choose_prompt_cache_lifetime(60, &gw, &HashSet::new());
        let mut no_marker_body = json!({"model": "claude-sonnet-5", "messages": []});
        apply_anthropic_prompt_cache_lifetime(&mut no_marker_body, Some(&gw_ok));
        assert!(no_marker_body.get("cache_control").is_none());

        // Responses & Gemini resolution
        let az = resolve_responses_prompt_cache(
            None,
            None,
            None,
            Some("30"),
            "azure_openai",
            "gpt-5",
            &HashSet::new(),
        )
        .unwrap();
        assert_eq!(az.sent.as_ref().unwrap().wire, "24h");
        let mut resp_body = json!({"model": "gpt-5", "input": []});
        apply_responses_prompt_cache_lifetime(&mut resp_body, Some(&az));
        assert_eq!(resp_body["prompt_cache_retention"], "24h");
        assert!(
            resolve_responses_prompt_cache(
                None,
                None,
                None,
                Some("60"),
                "chatgpt_oauth",
                "gpt-5",
                &HashSet::new()
            )
            .is_none()
        );
        assert!(
            resolve_gemini_prompt_cache(None, None, None, Some("60"), "gemini", &HashSet::new())
                .is_none()
        );
    }
}

//! Prompt-cache lifetime adaptation and wire-body marker placement/rewriting.
//!
//! Mirrors `config/prompt_cache_lifetimes.py`, `application/prompt_cache.py`,
//! `providers/anthropic_messages/request.py`, and `providers/openai_chat/prompt_cache.py`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::HashSet;

pub const PROMPT_CACHE_TTL_CLIENT: &str = "client";
pub const PROMPT_CACHE_TTL_INHERIT: &str = "inherit";
pub const PROMPT_CACHE_TTL_MIN_MINUTES: u64 = 1;
pub const PROMPT_CACHE_TTL_MAX_MINUTES: u64 = 60;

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
    pub wire_field: String,
    pub lifetimes: Vec<CacheLifetime>,
    pub default_wire: String,
    pub automatic_marker: bool,
    pub lifetimes_known: bool,
    pub rows_only: bool,
    pub refusal_per_host: bool,
    pub placement: String,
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
        }),
        ANTHROPIC_MESSAGES_GATEWAY_LIFETIMES => Some(PromptCacheLifetimeFamily {
            family_id: ANTHROPIC_MESSAGES_GATEWAY_LIFETIMES.to_string(),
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
        }),
        OPENROUTER_ANTHROPIC_LIFETIMES => Some(PromptCacheLifetimeFamily {
            family_id: OPENROUTER_ANTHROPIC_LIFETIMES.to_string(),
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
        }),
        OPENAI_RETENTION_LIFETIMES => Some(PromptCacheLifetimeFamily {
            family_id: OPENAI_RETENTION_LIFETIMES.to_string(),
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
        }),
        AUTOMATIC_PROMPT_CACHE => Some(PromptCacheLifetimeFamily {
            family_id: AUTOMATIC_PROMPT_CACHE.to_string(),
            wire_field: String::new(),
            lifetimes: Vec::new(),
            default_wire: String::new(),
            automatic_marker: false,
            lifetimes_known: true,
            rows_only: false,
            refusal_per_host: false,
            placement: PLACEMENT_NONE.to_string(),
        }),
        _ => None,
    }
}

/// Family declared for an Anthropic Messages provider.
pub fn prompt_cache_family_for(provider_id: &str) -> Option<PromptCacheLifetimeFamily> {
    match provider_id.trim() {
        "anthropic" | "anthropic_oauth" => family_by_id(ANTHROPIC_MESSAGES_LIFETIMES),
        _ => None,
    }
}

/// Family declared for any non-Anthropic host speaking Anthropic Messages.
pub fn prompt_cache_gateway_family() -> PromptCacheLifetimeFamily {
    family_by_id(ANTHROPIC_MESSAGES_GATEWAY_LIFETIMES).expect("defined")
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

/// Precedence order (`model override > provider override > tier > global > client`).
pub fn resolve_prompt_cache_ask(
    model_override_ttl: Option<&str>,
    provider_override_ttl: Option<&str>,
    tier_ttl: Option<&str>,
    global_ttl: Option<&str>,
    family: &PromptCacheLifetimeFamily,
) -> Option<u64> {
    let rows = [model_override_ttl, provider_override_ttl];
    for candidate in rows.into_iter().flatten() {
        match parse_ask_setting(candidate) {
            AskParse::Minutes(m) => return Some(m),
            AskParse::Client => return None,
            AskParse::Inherit => continue,
        }
    }
    if family.rows_only {
        return None;
    }
    for candidate in [tier_ttl, global_ttl].into_iter().flatten() {
        match parse_ask_setting(candidate) {
            AskParse::Minutes(m) => return Some(m),
            AskParse::Client => return None,
            AskParse::Inherit => continue,
        }
    }
    None
}

enum AskParse {
    Minutes(u64),
    Client,
    Inherit,
}

fn parse_ask_setting(raw: &str) -> AskParse {
    let t = raw.trim().to_ascii_lowercase();
    if t.is_empty() || t == PROMPT_CACHE_TTL_INHERIT {
        return AskParse::Inherit;
    }
    if t == PROMPT_CACHE_TTL_CLIENT {
        return AskParse::Client;
    }
    if let Ok(m) = t.parse::<u64>()
        && (PROMPT_CACHE_TTL_MIN_MINUTES..=PROMPT_CACHE_TTL_MAX_MINUTES).contains(&m)
    {
        return AskParse::Minutes(m);
    }
    AskParse::Inherit
}

/// Chosen lifetime plus metadata for wire notes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptCacheLifetimeChoice {
    pub ask_minutes: u64,
    pub family: PromptCacheLifetimeFamily,
    pub sent: Option<CacheLifetime>,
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
            if let Some(marker) = extra
                .get_mut("cache_control")
                .and_then(Value::as_object_mut)
            {
                let current = marker.get("ttl").and_then(Value::as_str);
                if current != Some(&lifetime.wire)
                    && !(current.is_none() && lifetime.wire == ch.family.default_wire)
                {
                    marker.insert("ttl".to_string(), json!(lifetime.wire));
                }
            } else if ch.family.automatic_marker {
                extra.insert(
                    "cache_control".to_string(),
                    json!({"type": "ephemeral", "ttl": lifetime.wire}),
                );
            }
            map.insert("extra_body".to_string(), Value::Object(extra));
        }
        PLACEMENT_BODY_FIELD => {
            map.insert(ch.family.wire_field.clone(), json!(lifetime.wire));
        }
        _ => {}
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
}

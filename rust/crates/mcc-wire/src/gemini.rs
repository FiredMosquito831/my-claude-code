//! Google Gemini `generateContent` / `streamGenerateContent` <-> Anthropic Messages
//! protocol translation.
//!
//! Mirrors `core/gemini_api/{adapter,assembler,errors,events,input,models,response,stream,tools,usage}.py`.

use crate::anthropic::{extract_system_text, extract_tool_result_text_and_images};
use crate::sse::{format_anthropic_sse, parse_sse_events};
use crate::tokens::count_text_tokens;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, VecDeque};

/// Sentinel written by Gemini quirk helpers when no captured `thoughtSignature` is available.
pub const GEMINI_SKIP_THOUGHT_SIGNATURE_VALIDATOR: &str = "skip_thought_signature_validator";

/// Diagnostics note key recording that the skip-validator sentinel was written.
pub const GEMINI_THOUGHT_SIGNATURE_SKIPPED: &str = "gemini_thought_signature_skipped";

/// Diagnostics note matching `providers/gemini/quirks.py::thought_signature_skipped_note`.
pub fn thought_signature_skipped_note(count: usize) -> HashMap<String, String> {
    let mut out = HashMap::new();
    if count == 0 {
        return out;
    }
    let noun = if count == 1 {
        "tool call"
    } else {
        "tool calls"
    };
    out.insert(
        GEMINI_THOUGHT_SIGNATURE_SKIPPED.to_string(),
        format!(
            "wrote the skip-validator sentinel into {count} {noun} with no \
captured thoughtSignature; Google will not validate them"
        ),
    );
    out
}

fn thought_signature_from_extra_content(extra_content: Option<&Value>) -> Option<String> {
    extra_content
        .and_then(|ec| ec.get("google"))
        .and_then(|g| g.get("thought_signature"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn part_thought_signature(part: &Value) -> Option<String> {
    part.get("thoughtSignature")
        .or_else(|| part.get("thought_signature"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn set_tool_call_thought_signature(tool_call: &mut Value, signature: &str) {
    let Some(obj) = tool_call.as_object_mut() else {
        return;
    };
    if !obj.get("extra_content").is_some_and(Value::is_object) {
        obj.insert("extra_content".to_string(), json!({}));
    }
    if let Some(ec) = obj.get_mut("extra_content").and_then(Value::as_object_mut) {
        if !ec.get("google").is_some_and(Value::is_object) {
            ec.insert("google".to_string(), json!({}));
        }
        if let Some(google) = ec.get_mut("google").and_then(Value::as_object_mut) {
            google.insert("thought_signature".to_string(), json!(signature));
        }
    }
}

fn ensure_object_mut<'a>(
    container: &'a mut Map<String, Value>,
    key: &str,
) -> &'a mut Map<String, Value> {
    if !container.get(key).is_some_and(Value::is_object) {
        container.insert(key.to_string(), json!({}));
    }
    container
        .get_mut(key)
        .and_then(Value::as_object_mut)
        .expect("inserted object")
}

/// Ensure OpenAI-compat Google `extra_body.extra_body.google.thinking_config.include_thoughts = true`.
pub fn apply_gemini_thinking_config(extra_body: &mut Map<String, Value>) {
    let literal = ensure_object_mut(extra_body, "extra_body");
    let google = ensure_object_mut(literal, "google");
    let thinking_cfg = ensure_object_mut(google, "thinking_config");
    thinking_cfg
        .entry("include_thoughts".to_string())
        .or_insert_with(|| json!(true));
}

/// Restore `tool_call_signatures` from `gemini_envelope` onto OpenAI Chat assistant `tool_calls`.
pub fn apply_envelope_tool_call_signatures(
    messages: &mut [Value],
    gemini_envelope: Option<&Value>,
) {
    let Some(signatures) = gemini_envelope
        .and_then(|e| e.get("tool_call_signatures"))
        .and_then(Value::as_object)
    else {
        return;
    };
    if signatures.is_empty() {
        return;
    }
    for msg in messages {
        if msg.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(tool_calls) = msg.get_mut("tool_calls").and_then(Value::as_array_mut) else {
            continue;
        };
        for tc in tool_calls {
            if !tc.is_object()
                || thought_signature_from_extra_content(tc.get("extra_content")).is_some()
            {
                continue;
            }
            let Some(tid) = tc.get("id").and_then(Value::as_str) else {
                continue;
            };
            if let Some(sig) = signatures.get(tid).and_then(Value::as_str)
                && !sig.is_empty()
            {
                set_tool_call_thought_signature(tc, sig);
            }
        }
    }
}

fn openai_message_has_standard_user_content(msg: &Value) -> bool {
    if msg.get("role").and_then(Value::as_str) != Some("user") {
        return false;
    }
    match msg.get("content") {
        Some(Value::String(s)) => !s.trim().is_empty(),
        Some(Value::Array(parts)) => parts.iter().any(|p| {
            let ptype = p.get("type").and_then(Value::as_str).unwrap_or("");
            matches!(ptype, "image_url" | "input_image" | "input_audio" | "file")
                || p.get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|t| !t.trim().is_empty())
        }),
        _ => false,
    }
}

fn apply_cached_openai_tool_call_signatures(
    messages: &mut [Value],
    cached_by_id: &HashMap<String, Value>,
) {
    if cached_by_id.is_empty() {
        return;
    }
    for msg in messages {
        if msg.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(tool_calls) = msg.get_mut("tool_calls").and_then(Value::as_array_mut) else {
            continue;
        };
        for tc in tool_calls {
            if !tc.is_object()
                || thought_signature_from_extra_content(tc.get("extra_content")).is_some()
            {
                continue;
            }
            let Some(tid) = tc.get("id").and_then(Value::as_str) else {
                continue;
            };
            if let Some(cached) = cached_by_id.get(tid)
                && thought_signature_from_extra_content(Some(cached)).is_some()
                && let Some(obj) = tc.as_object_mut()
            {
                obj.insert("extra_content".to_string(), cached.clone());
            }
        }
    }
}

/// Apply OpenAI-compat Google thought-signature replay & skip-validator fallback on `body["messages"]`.
/// Returns the number of assistant turns that received the skip-validator sentinel.
pub fn apply_google_thought_signatures(
    body: &mut Value,
    tool_call_extra_content_by_id: Option<&HashMap<String, Value>>,
    gemini_envelope: Option<&Value>,
) -> usize {
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return 0;
    };
    apply_envelope_tool_call_signatures(messages, gemini_envelope);
    if let Some(cached) = tool_call_extra_content_by_id {
        apply_cached_openai_tool_call_signatures(messages, cached);
    }

    let start_index = messages
        .iter()
        .rposition(openai_message_has_standard_user_content);
    let tail_start = start_index.map_or(0, |idx| idx + 1);
    let mut written = 0;
    for msg in &mut messages[tail_start..] {
        if msg.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(first_tc) = msg
            .get_mut("tool_calls")
            .and_then(Value::as_array_mut)
            .and_then(|arr| arr.first_mut())
        else {
            continue;
        };
        if !first_tc.is_object()
            || thought_signature_from_extra_content(first_tc.get("extra_content")).is_some()
        {
            continue;
        }
        set_tool_call_thought_signature(first_tc, GEMINI_SKIP_THOUGHT_SIGNATURE_VALIDATOR);
        written += 1;
    }
    written
}

/// Apply Gemini OpenAI-compat request quirks (`extra_body` thinking config + tool-call signatures).
/// Returns the number of skipped thought signatures written.
pub fn apply_gemini_request_quirks(
    body: &mut Value,
    request_extra_body: Option<&Value>,
    requests_reasoning: bool,
    tool_call_extra_content_by_id: Option<&HashMap<String, Value>>,
    gemini_envelope: Option<&Value>,
) -> usize {
    let mut extra_body = Map::new();
    if let Some(Value::Object(req_extra)) = request_extra_body {
        for (k, v) in req_extra {
            extra_body.insert(k.clone(), v.clone());
        }
    }
    if requests_reasoning {
        apply_gemini_thinking_config(&mut extra_body);
    }
    if !extra_body.is_empty()
        && let Some(obj) = body.as_object_mut()
    {
        obj.insert("extra_body".to_string(), Value::Object(extra_body));
    }
    apply_google_thought_signatures(body, tool_call_extra_content_by_id, gemini_envelope)
}

fn native_turn_has_standard_user_content(turn: &Value) -> bool {
    let role = turn.get("role").and_then(Value::as_str).unwrap_or("user");
    if role == "model" {
        return false;
    }
    let Some(parts) = turn.get("parts").and_then(Value::as_array) else {
        return false;
    };
    parts.iter().any(|p| {
        p.get("inlineData").is_some()
            || p.get("inline_data").is_some()
            || p.get("fileData").is_some()
            || p.get("file_data").is_some()
            || p.get("text")
                .and_then(Value::as_str)
                .is_some_and(|t| !t.trim().is_empty())
    })
}

/// Restore or skip-fill `thoughtSignature` on native Gemini `contents[]` `functionCall` parts
/// (and set `generationConfig.thinkingConfig.includeThoughts` when `requests_reasoning` is true).
pub fn apply_native_gemini_thought_signatures(
    body: &mut Value,
    tool_call_signatures_by_id: Option<&HashMap<String, String>>,
    gemini_envelope: Option<&Value>,
    requests_reasoning: bool,
) -> usize {
    if requests_reasoning && let Some(obj) = body.as_object_mut() {
        let gen_cfg = ensure_object_mut(obj, "generationConfig");
        let thinking_cfg = ensure_object_mut(gen_cfg, "thinkingConfig");
        thinking_cfg
            .entry("includeThoughts".to_string())
            .or_insert_with(|| json!(true));
    }

    let env_sigs = gemini_envelope
        .and_then(|e| e.get("tool_call_signatures"))
        .and_then(Value::as_object);
    let Some(contents) = body.get_mut("contents").and_then(Value::as_array_mut) else {
        return 0;
    };

    for turn in contents.iter_mut() {
        if turn.get("role").and_then(Value::as_str) != Some("model") {
            continue;
        }
        let Some(parts) = turn.get_mut("parts").and_then(Value::as_array_mut) else {
            continue;
        };
        for part in parts {
            let Some(fc) = part
                .get("functionCall")
                .or_else(|| part.get("function_call"))
            else {
                continue;
            };
            if part_thought_signature(part).is_some() {
                continue;
            }
            let Some(fid) = fc.get("id").and_then(Value::as_str) else {
                continue;
            };
            let restored = env_sigs
                .and_then(|m| m.get(fid))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .or_else(|| {
                    tool_call_signatures_by_id
                        .and_then(|m| m.get(fid))
                        .filter(|s| !s.is_empty())
                        .cloned()
                });
            if let Some(sig) = restored
                && let Some(obj) = part.as_object_mut()
            {
                obj.insert("thoughtSignature".to_string(), json!(sig));
            }
        }
    }

    let start_index = contents
        .iter()
        .rposition(native_turn_has_standard_user_content);
    let tail_start = start_index.map_or(0, |idx| idx + 1);
    let mut written = 0;
    for turn in &mut contents[tail_start..] {
        if turn.get("role").and_then(Value::as_str) != Some("model") {
            continue;
        }
        let Some(parts) = turn.get_mut("parts").and_then(Value::as_array_mut) else {
            continue;
        };
        let Some(first_fc_part) = parts
            .iter_mut()
            .find(|p| p.get("functionCall").is_some() || p.get("function_call").is_some())
        else {
            continue;
        };
        if part_thought_signature(first_fc_part).is_some() {
            continue;
        }
        if let Some(obj) = first_fc_part.as_object_mut() {
            obj.insert(
                "thoughtSignature".to_string(),
                json!(GEMINI_SKIP_THOUGHT_SIGNATURE_VALIDATOR),
            );
            written += 1;
        }
    }
    written
}

/// Gemini `thinkingLevel` -> canonical reasoning effort mapping.
pub fn thinking_level_to_effort(level: &str) -> Option<&'static str> {
    match level.trim().to_ascii_uppercase().as_str() {
        "OFF" | "NONE" => Some("none"),
        "MINIMAL" => Some("minimal"),
        "LOW" => Some("low"),
        "MEDIUM" => Some("medium"),
        "HIGH" => Some("high"),
        _ => None,
    }
}

/// Canonical Gemini JSON Schema normalizer: lowercases proto uppercase types and drops unsupported fields.
pub fn normalize_schema(schema: &Value) -> Value {
    const DROP_KEYS: [&str; 9] = [
        "$schema",
        "$id",
        "$defs",
        "definitions",
        "additionalProperties",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "patternProperties",
        "propertyNames",
    ];
    match schema {
        Value::Object(map) => {
            let mut out = Map::new();
            for (k, v) in map {
                if DROP_KEYS.contains(&k.as_str()) {
                    continue;
                }
                if k == "type" {
                    if let Some(s) = v.as_str() {
                        out.insert(k.clone(), json!(s.to_ascii_lowercase()));
                    } else if let Some(arr) = v.as_array() {
                        let non_null: Vec<String> = arr
                            .iter()
                            .filter_map(Value::as_str)
                            .filter(|t| !t.eq_ignore_ascii_case("null"))
                            .map(str::to_ascii_lowercase)
                            .collect();
                        let has_null = arr
                            .iter()
                            .filter_map(Value::as_str)
                            .any(|t| t.eq_ignore_ascii_case("null"));
                        if let Some(first) = non_null.first() {
                            out.insert("type".to_string(), json!(first));
                        }
                        if has_null {
                            out.insert("nullable".to_string(), json!(true));
                        }
                    } else {
                        out.insert(k.clone(), normalize_schema(v));
                    }
                    continue;
                }
                if k == "properties"
                    && let Some(props) = v.as_object()
                {
                    let mut norm_props = Map::new();
                    for (pk, pv) in props {
                        norm_props.insert(pk.clone(), normalize_schema(pv));
                    }
                    out.insert(k.clone(), Value::Object(norm_props));
                    continue;
                }
                out.insert(k.clone(), normalize_schema(v));
            }
            if out.contains_key("properties") && !out.contains_key("type") {
                out.insert("type".to_string(), json!("object"));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(normalize_schema).collect()),
        other => other.clone(),
    }
}

/// Map Gemini `finishReason` to Anthropic `stop_reason`.
pub fn gemini_finish_reason_to_stop_reason(
    reason: Option<&str>,
    has_tool_calls: bool,
) -> &'static str {
    if has_tool_calls {
        return "tool_use";
    }
    match reason.map(|r| r.to_ascii_uppercase()).as_deref() {
        Some("MAX_TOKENS") => "max_tokens",
        Some("SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII") => "refusal",
        _ => "end_turn",
    }
}

/// Map Anthropic `stop_reason` to Gemini `finishReason`.
pub fn anthropic_stop_reason_to_gemini(stop_reason: Option<&str>) -> &'static str {
    match stop_reason {
        Some("max_tokens") => "MAX_TOKENS",
        Some("refusal") => "SAFETY",
        _ => "STOP",
    }
}

/// Usage tracker for Gemini `usageMetadata` <-> Anthropic usage mapping.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeminiUsageLedger {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_input_tokens: u64,
    pub thoughts_tokens: u64,
    #[serde(skip)]
    cache_write_input_tokens: u64,
    #[serde(skip)]
    has_input_count: bool,
    #[serde(skip)]
    has_output_count: bool,
    #[serde(skip)]
    thoughts_tokens_estimate: u64,
}

impl GeminiUsageLedger {
    pub fn record_usage_metadata(&mut self, meta: &Value) {
        let prompt = meta
            .get("promptTokenCount")
            .or_else(|| meta.get("prompt_token_count"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cached = meta
            .get("cachedContentTokenCount")
            .or_else(|| meta.get("cached_content_token_count"))
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .min(prompt);
        let candidates = meta
            .get("candidatesTokenCount")
            .or_else(|| meta.get("candidates_token_count"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let thoughts = meta
            .get("thoughtsTokenCount")
            .or_else(|| meta.get("thoughts_token_count"))
            .and_then(Value::as_u64)
            .unwrap_or(0);

        self.cache_read_input_tokens = cached;
        self.input_tokens = prompt.saturating_sub(cached);
        self.output_tokens = candidates + thoughts;
        self.thoughts_tokens = thoughts;
        self.has_input_count = true;
        self.has_output_count = true;
    }

    pub fn record_anthropic_message_start(&mut self, data: &Value) {
        if let Some(u) = data.get("message").and_then(|m| m.get("usage")) {
            self.absorb_anthropic_usage(u);
        }
    }

    pub fn record_anthropic_usage_delta(&mut self, data: &Value) {
        if let Some(u) = data.get("usage") {
            self.absorb_anthropic_usage(u);
        }
    }

    pub fn absorb_anthropic_usage(&mut self, usage: &Value) {
        let Some(map) = usage.as_object() else {
            return;
        };
        if let Some(in_tok) = map.get("input_tokens").and_then(Value::as_u64)
            && (!self.has_input_count || in_tok > 0)
        {
            self.input_tokens = in_tok;
            self.has_input_count = true;
        }
        if let Some(out_tok) = map.get("output_tokens").and_then(Value::as_u64) {
            self.output_tokens = out_tok;
            self.has_output_count = true;
        }
        if let Some(cache_read) = map.get("cache_read_input_tokens").and_then(Value::as_u64)
            && cache_read > 0
        {
            self.cache_read_input_tokens = cache_read;
        }
        if let Some(cache_write) = map
            .get("cache_creation_input_tokens")
            .and_then(Value::as_u64)
            && cache_write > 0
        {
            self.cache_write_input_tokens = cache_write;
        }
    }

    pub fn add_thought_text(&mut self, text: &str) {
        if !text.is_empty() {
            self.thoughts_tokens_estimate += count_text_tokens(text);
        }
    }

    pub fn has_counts(&self) -> bool {
        self.has_input_count || self.has_output_count
    }

    pub fn to_anthropic_usage(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("input_tokens".to_string(), json!(self.input_tokens));
        obj.insert("output_tokens".to_string(), json!(self.output_tokens));
        if self.cache_read_input_tokens > 0 {
            obj.insert(
                "cache_read_input_tokens".to_string(),
                json!(self.cache_read_input_tokens),
            );
        }
        Value::Object(obj)
    }

    pub fn to_gemini_usage_metadata(&self) -> Value {
        let prompt_tokens =
            self.input_tokens + self.cache_read_input_tokens + self.cache_write_input_tokens;
        let candidates_tokens = self.output_tokens;
        let mut obj = Map::new();
        obj.insert("promptTokenCount".to_string(), json!(prompt_tokens));
        obj.insert("candidatesTokenCount".to_string(), json!(candidates_tokens));
        obj.insert(
            "totalTokenCount".to_string(),
            json!(prompt_tokens + candidates_tokens),
        );
        if self.cache_read_input_tokens > 0 {
            obj.insert(
                "cachedContentTokenCount".to_string(),
                json!(self.cache_read_input_tokens),
            );
        }
        let thoughts = self
            .thoughts_tokens_estimate
            .max(self.thoughts_tokens)
            .min(candidates_tokens);
        if thoughts > 0 {
            obj.insert("thoughtsTokenCount".to_string(), json!(thoughts));
        }
        Value::Object(obj)
    }
}

/// Convert an Anthropic Messages request into a Gemini `generateContent` JSON body.
pub fn anthropic_request_to_gemini(req: &Value) -> Value {
    let mut contents: Vec<Value> = Vec::new();
    let mut tool_id_to_name: HashMap<String, String> = HashMap::new();
    let envelope = req.get("gemini_envelope");

    if let Some(messages) = req.get("messages").and_then(Value::as_array) {
        for msg in messages {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
            let gemini_role = if role == "assistant" { "model" } else { "user" };
            let mut parts: Vec<Value> = Vec::new();

            match msg.get("content") {
                Some(Value::String(s)) => {
                    if !s.is_empty() {
                        parts.push(json!({"text": s}));
                    }
                }
                Some(Value::Array(blocks)) => {
                    for block in blocks {
                        let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
                        match btype {
                            "text" => {
                                if let Some(t) = block.get("text").and_then(Value::as_str)
                                    && !t.is_empty()
                                {
                                    parts.push(json!({"text": t}));
                                }
                            }
                            "thinking" => {
                                if let Some(t) = block.get("thinking").and_then(Value::as_str)
                                    && !t.is_empty()
                                {
                                    let mut p = Map::new();
                                    p.insert("text".to_string(), json!(t));
                                    p.insert("thought".to_string(), json!(true));
                                    if let Some(sig) =
                                        block.get("signature").and_then(Value::as_str)
                                        && !sig.is_empty()
                                    {
                                        p.insert("thoughtSignature".to_string(), json!(sig));
                                    }
                                    parts.push(Value::Object(p));
                                }
                            }
                            "image" | "document" => {
                                if let Some(src) = block.get("source") {
                                    let stype =
                                        src.get("type").and_then(Value::as_str).unwrap_or("");
                                    let default_mime = if btype == "document" {
                                        "application/pdf"
                                    } else {
                                        "image/png"
                                    };
                                    if stype == "base64" {
                                        let mime = src
                                            .get("media_type")
                                            .and_then(Value::as_str)
                                            .unwrap_or(default_mime);
                                        let data =
                                            src.get("data").and_then(Value::as_str).unwrap_or("");
                                        if !data.is_empty() {
                                            parts.push(json!({
                                                "inlineData": {"mimeType": mime, "data": data}
                                            }));
                                        }
                                    } else if stype == "url"
                                        && let Some(uri) = src.get("url").and_then(Value::as_str)
                                        && !uri.is_empty()
                                    {
                                        parts.push(json!({
                                            "fileData": {"mimeType": default_mime, "fileUri": uri}
                                        }));
                                    }
                                }
                            }
                            "tool_use" => {
                                let id = block.get("id").and_then(Value::as_str).unwrap_or("");
                                let name = block.get("name").and_then(Value::as_str).unwrap_or("");
                                if !id.is_empty() && !name.is_empty() {
                                    tool_id_to_name.insert(id.to_string(), name.to_string());
                                }
                                let args = block.get("input").cloned().unwrap_or_else(|| json!({}));
                                let mut fc = Map::new();
                                if !id.is_empty() {
                                    fc.insert("id".to_string(), json!(id));
                                }
                                fc.insert("name".to_string(), json!(name));
                                fc.insert("args".to_string(), args);
                                let mut p = Map::new();
                                p.insert("functionCall".to_string(), Value::Object(fc));
                                if let Some(sig) =
                                    thought_signature_from_extra_content(block.get("extra_content"))
                                        .or_else(|| {
                                            envelope
                                                .and_then(|e| e.get("tool_call_signatures"))
                                                .and_then(|m| m.get(id))
                                                .and_then(Value::as_str)
                                                .filter(|s| !s.is_empty())
                                                .map(str::to_string)
                                        })
                                {
                                    p.insert("thoughtSignature".to_string(), json!(sig));
                                }
                                parts.push(Value::Object(p));
                            }
                            "tool_result" => {
                                let tid = block
                                    .get("tool_use_id")
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                let fn_name = tool_id_to_name
                                    .get(tid)
                                    .map(String::as_str)
                                    .unwrap_or("tool");
                                let (txt, _imgs) =
                                    extract_tool_result_text_and_images(block.get("content"));
                                let mut fr = Map::new();
                                if !tid.is_empty() {
                                    fr.insert("id".to_string(), json!(tid));
                                }
                                fr.insert("name".to_string(), json!(fn_name));
                                fr.insert("response".to_string(), json!({"result": txt}));
                                parts.push(json!({"functionResponse": Value::Object(fr)}));
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
            if !parts.is_empty() {
                contents.push(json!({"role": gemini_role, "parts": parts}));
            }
        }
    }

    let mut body = Map::new();
    let system_text = extract_system_text(req.get("system"));
    if !system_text.is_empty() {
        body.insert(
            "systemInstruction".to_string(),
            json!({"parts": [{"text": system_text}]}),
        );
    }
    body.insert("contents".to_string(), Value::Array(contents));

    let mut gen_cfg = Map::new();
    if let Some(max_tok) = req.get("max_tokens").and_then(Value::as_u64) {
        gen_cfg.insert("maxOutputTokens".to_string(), json!(max_tok));
    }
    if let Some(temp) = req.get("temperature")
        && !temp.is_null()
    {
        gen_cfg.insert("temperature".to_string(), temp.clone());
    }
    if let Some(top_p) = req.get("top_p")
        && !top_p.is_null()
    {
        gen_cfg.insert("topP".to_string(), top_p.clone());
    }
    if let Some(stops) = req.get("stop_sequences").and_then(Value::as_array)
        && !stops.is_empty()
    {
        gen_cfg.insert("stopSequences".to_string(), Value::Array(stops.clone()));
    }
    if let Some(thinking) = req.get("thinking")
        && thinking.get("type").and_then(Value::as_str) == Some("enabled")
    {
        let budget = thinking
            .get("budget_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(8192);
        gen_cfg.insert(
            "thinkingConfig".to_string(),
            json!({"includeThoughts": true, "thinkingBudget": budget}),
        );
    }
    if !gen_cfg.is_empty() {
        body.insert("generationConfig".to_string(), Value::Object(gen_cfg));
    }

    if let Some(tools) = req.get("tools").and_then(Value::as_array)
        && !tools.is_empty()
    {
        let decls: Vec<Value> = tools
            .iter()
            .filter_map(|t| {
                let name = t.get("name").and_then(Value::as_str)?;
                let mut obj = Map::new();
                obj.insert("name".to_string(), json!(name));
                if let Some(desc) = t.get("description").and_then(Value::as_str) {
                    obj.insert("description".to_string(), json!(desc));
                }
                if let Some(schema) = t.get("input_schema") {
                    obj.insert("parameters".to_string(), normalize_schema(schema));
                }
                Some(Value::Object(obj))
            })
            .collect();
        if !decls.is_empty() {
            body.insert(
                "tools".to_string(),
                json!([{"functionDeclarations": decls}]),
            );
        }
    }

    if let Some(tc) = req.get("tool_choice")
        && let Some(t) = tc.get("type").and_then(Value::as_str)
    {
        let cfg = match t {
            "auto" => Some(json!({"functionCallingConfig": {"mode": "AUTO"}})),
            "any" => Some(json!({"functionCallingConfig": {"mode": "ANY"}})),
            "none" => Some(json!({"functionCallingConfig": {"mode": "NONE"}})),
            "tool" => tc.get("name").and_then(Value::as_str).map(
                |n| json!({"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [n]}}),
            ),
            _ => None,
        };
        if let Some(c) = cfg {
            body.insert("toolConfig".to_string(), c);
        }
    }

    Value::Object(body)
}

/// Convert a Gemini `generateContent` request into an Anthropic Messages request.
pub fn gemini_request_to_anthropic(req: &Value, default_model: &str) -> Value {
    let mut call_counter: usize = 0;
    let mut pending_call_ids: VecDeque<(String, String)> = VecDeque::new();
    let mut out_messages: Vec<Value> = Vec::new();
    let mut tool_call_signatures: Map<String, Value> = Map::new();

    let system_text = req
        .get("systemInstruction")
        .or_else(|| req.get("system_instruction"))
        .and_then(|si| si.get("parts"))
        .and_then(Value::as_array)
        .map(|parts| {
            parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n\n")
        })
        .unwrap_or_default();

    if let Some(contents) = req.get("contents").and_then(Value::as_array) {
        for turn in contents {
            let role = turn.get("role").and_then(Value::as_str).unwrap_or("user");
            let anth_role = if role == "model" || role == "assistant" {
                "assistant"
            } else {
                "user"
            };
            let mut blocks: Vec<Value> = Vec::new();
            if let Some(parts) = turn.get("parts").and_then(Value::as_array) {
                for part in parts {
                    let sig = part_thought_signature(part);
                    if let Some(fc) = part
                        .get("functionCall")
                        .or_else(|| part.get("function_call"))
                    {
                        call_counter += 1;
                        let name = fc.get("name").and_then(Value::as_str).unwrap_or("");
                        let id = fc
                            .get("id")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("gemini_call_{call_counter}"));
                        pending_call_ids.push_back((name.to_string(), id.clone()));
                        let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                        let mut tu = Map::new();
                        tu.insert("type".to_string(), json!("tool_use"));
                        tu.insert("id".to_string(), json!(id));
                        tu.insert("name".to_string(), json!(name));
                        tu.insert("input".to_string(), args);
                        if let Some(sig) = sig {
                            tool_call_signatures.insert(id, json!(sig));
                            tu.insert(
                                "extra_content".to_string(),
                                json!({"google": {"thought_signature": sig}}),
                            );
                        }
                        blocks.push(Value::Object(tu));
                    } else if let Some(fr) = part
                        .get("functionResponse")
                        .or_else(|| part.get("function_response"))
                    {
                        let fname = fr.get("name").and_then(Value::as_str).unwrap_or("");
                        let matched_id = fr
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                            .or_else(|| take_matching_call_id(&mut pending_call_ids, fname))
                            .unwrap_or_else(|| {
                                call_counter += 1;
                                format!("gemini_call_{call_counter}")
                            });
                        let resp_val = fr.get("response").cloned().unwrap_or_else(|| json!({}));
                        let content_str =
                            if let Some(r) = resp_val.get("result").and_then(Value::as_str) {
                                r.to_string()
                            } else {
                                serde_json::to_string(&resp_val).unwrap_or_default()
                            };
                        blocks.push(json!({
                            "type": "tool_result",
                            "tool_use_id": matched_id,
                            "content": content_str,
                        }));
                    } else if let Some(inline) =
                        part.get("inlineData").or_else(|| part.get("inline_data"))
                    {
                        let mime = inline
                            .get("mimeType")
                            .or_else(|| inline.get("mime_type"))
                            .and_then(Value::as_str)
                            .unwrap_or("image/png");
                        let data = inline.get("data").and_then(Value::as_str).unwrap_or("");
                        let block_type = if mime.eq_ignore_ascii_case("application/pdf") {
                            "document"
                        } else {
                            "image"
                        };
                        blocks.push(json!({
                            "type": block_type,
                            "source": {"type": "base64", "media_type": mime, "data": data}
                        }));
                    } else if let Some(file_data) =
                        part.get("fileData").or_else(|| part.get("file_data"))
                    {
                        let mime = file_data
                            .get("mimeType")
                            .or_else(|| file_data.get("mime_type"))
                            .and_then(Value::as_str)
                            .unwrap_or("application/pdf");
                        let uri = file_data
                            .get("fileUri")
                            .or_else(|| file_data.get("file_uri"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        if !uri.is_empty() {
                            let block_type = if mime.eq_ignore_ascii_case("application/pdf") {
                                "document"
                            } else {
                                "image"
                            };
                            blocks.push(json!({
                                "type": block_type,
                                "source": {"type": "url", "url": uri}
                            }));
                        }
                    } else if part.get("thought").and_then(Value::as_bool) == Some(true) {
                        let t = part.get("text").and_then(Value::as_str).unwrap_or("");
                        let mut tb = Map::new();
                        tb.insert("type".to_string(), json!("thinking"));
                        tb.insert("thinking".to_string(), json!(t));
                        if let Some(sig) = sig {
                            tb.insert("signature".to_string(), json!(sig));
                        }
                        blocks.push(Value::Object(tb));
                    } else if let Some(t) = part.get("text").and_then(Value::as_str) {
                        blocks.push(json!({"type": "text", "text": t}));
                    }
                }
            }
            if !blocks.is_empty() {
                out_messages.push(json!({"role": anth_role, "content": blocks}));
            }
        }
    }

    let mut body = Map::new();
    let model = req
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_model);
    body.insert("model".to_string(), json!(model));
    if !system_text.is_empty() {
        body.insert("system".to_string(), json!(system_text));
    }
    body.insert("messages".to_string(), Value::Array(out_messages));

    let gen_cfg = req
        .get("generationConfig")
        .or_else(|| req.get("generation_config"));
    let max_tokens = gen_cfg
        .and_then(|g| {
            g.get("maxOutputTokens")
                .or_else(|| g.get("max_output_tokens"))
        })
        .and_then(Value::as_u64)
        .unwrap_or(4096);
    body.insert("max_tokens".to_string(), json!(max_tokens));

    if let Some(gc) = gen_cfg {
        if let Some(temp) = gc.get("temperature")
            && !temp.is_null()
        {
            body.insert("temperature".to_string(), temp.clone());
        }
        if let Some(tp) = gc.get("topP").or_else(|| gc.get("top_p"))
            && !tp.is_null()
        {
            body.insert("top_p".to_string(), tp.clone());
        }
        if let Some(stops) = gc
            .get("stopSequences")
            .or_else(|| gc.get("stop_sequences"))
            .and_then(Value::as_array)
            && !stops.is_empty()
        {
            body.insert("stop_sequences".to_string(), Value::Array(stops.clone()));
        }
    }

    if let Some(tools) = req.get("tools").and_then(Value::as_array) {
        let mut anth_tools = Vec::new();
        for tool_group in tools {
            if let Some(decls) = tool_group
                .get("functionDeclarations")
                .or_else(|| tool_group.get("function_declarations"))
                .and_then(Value::as_array)
            {
                for d in decls {
                    let Some(name) = d.get("name").and_then(Value::as_str) else {
                        continue;
                    };
                    let mut tobj = Map::new();
                    tobj.insert("name".to_string(), json!(name));
                    if let Some(desc) = d.get("description").and_then(Value::as_str) {
                        tobj.insert("description".to_string(), json!(desc));
                    }
                    tobj.insert(
                        "input_schema".to_string(),
                        d.get("parameters")
                            .map(normalize_schema)
                            .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                    );
                    anth_tools.push(Value::Object(tobj));
                }
            }
        }
        if !anth_tools.is_empty() {
            body.insert("tools".to_string(), Value::Array(anth_tools));
        }
    }

    if !tool_call_signatures.is_empty() {
        body.insert(
            "gemini_envelope".to_string(),
            json!({"tool_call_signatures": tool_call_signatures}),
        );
    }

    Value::Object(body)
}

fn take_matching_call_id(queue: &mut VecDeque<(String, String)>, fn_name: &str) -> Option<String> {
    if let Some(pos) = queue.iter().position(|(n, _)| n == fn_name) {
        return queue.remove(pos).map(|(_, id)| id);
    }
    queue.pop_front().map(|(_, id)| id)
}

/// Convert a non-streaming Gemini `generateContent` JSON response into an Anthropic Message payload.
pub fn gemini_response_to_anthropic(resp: &Value, default_model: &str) -> Value {
    let model = resp
        .get("modelVersion")
        .or_else(|| resp.get("model"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_model);
    let mut blocks: Vec<Value> = Vec::new();
    let mut has_tool_calls = false;
    let mut finish_reason: Option<&str> = None;
    let mut call_counter: usize = 0;

    if let Some(cand) = resp
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
    {
        finish_reason = cand
            .get("finishReason")
            .or_else(|| cand.get("finish_reason"))
            .and_then(Value::as_str);
        if let Some(parts) = cand
            .get("content")
            .and_then(|c| c.get("parts"))
            .and_then(Value::as_array)
        {
            for part in parts {
                if let Some(fc) = part
                    .get("functionCall")
                    .or_else(|| part.get("function_call"))
                {
                    has_tool_calls = true;
                    call_counter += 1;
                    let name = fc.get("name").and_then(Value::as_str).unwrap_or("");
                    let id = fc
                        .get("id")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("gemini_call_{call_counter}"));
                    let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                    let mut tu = Map::new();
                    tu.insert("type".to_string(), json!("tool_use"));
                    tu.insert("id".to_string(), json!(id));
                    tu.insert("name".to_string(), json!(name));
                    tu.insert("input".to_string(), args);
                    if let Some(sig) = part_thought_signature(part) {
                        tu.insert(
                            "extra_content".to_string(),
                            json!({"google": {"thought_signature": sig}}),
                        );
                    }
                    blocks.push(Value::Object(tu));
                } else if part.get("thought").and_then(Value::as_bool) == Some(true) {
                    let t = part.get("text").and_then(Value::as_str).unwrap_or("");
                    let mut tb = Map::new();
                    tb.insert("type".to_string(), json!("thinking"));
                    tb.insert("thinking".to_string(), json!(t));
                    if let Some(sig) = part_thought_signature(part) {
                        tb.insert("signature".to_string(), json!(sig));
                    }
                    blocks.push(Value::Object(tb));
                } else if let Some(t) = part.get("text").and_then(Value::as_str)
                    && !t.is_empty()
                {
                    blocks.push(json!({"type": "text", "text": t}));
                }
            }
        }
    }

    let mut ledger = GeminiUsageLedger::default();
    if let Some(u) = resp
        .get("usageMetadata")
        .or_else(|| resp.get("usage_metadata"))
    {
        ledger.record_usage_metadata(u);
    }

    let id = resp
        .get("responseId")
        .and_then(Value::as_str)
        .unwrap_or("msg_gemini");

    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": gemini_finish_reason_to_stop_reason(finish_reason, has_tool_calls),
        "stop_sequence": Value::Null,
        "usage": ledger.to_anthropic_usage(),
    })
}

/// Convert an Anthropic `Message` payload into a Gemini `generateContent` response JSON payload.
pub fn anthropic_message_to_gemini(msg: &Value) -> Value {
    let mut parts: Vec<Value> = Vec::new();
    let mut ledger = GeminiUsageLedger::default();
    if let Some(u) = msg.get("usage") {
        ledger.absorb_anthropic_usage(u);
    }

    if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
        for block in blocks {
            match block.get("type").and_then(Value::as_str).unwrap_or("") {
                "thinking" => {
                    let t = block.get("thinking").and_then(Value::as_str).unwrap_or("");
                    ledger.add_thought_text(t);
                    let mut p = Map::new();
                    p.insert("text".to_string(), json!(t));
                    p.insert("thought".to_string(), json!(true));
                    if let Some(sig) = block.get("signature").and_then(Value::as_str)
                        && !sig.is_empty()
                    {
                        p.insert("thoughtSignature".to_string(), json!(sig));
                    }
                    parts.push(Value::Object(p));
                }
                "text" => {
                    parts.push(
                        json!({"text": block.get("text").and_then(Value::as_str).unwrap_or("")}),
                    );
                }
                "tool_use" => {
                    let id = block.get("id").and_then(Value::as_str).unwrap_or("");
                    let name = block.get("name").and_then(Value::as_str).unwrap_or("");
                    let args = block.get("input").cloned().unwrap_or_else(|| json!({}));
                    let mut fc = Map::new();
                    if !id.is_empty() {
                        fc.insert("id".to_string(), json!(id));
                    }
                    fc.insert("name".to_string(), json!(name));
                    fc.insert("args".to_string(), args);
                    let mut p = Map::new();
                    p.insert("functionCall".to_string(), Value::Object(fc));
                    if let Some(sig) =
                        thought_signature_from_extra_content(block.get("extra_content"))
                    {
                        p.insert("thoughtSignature".to_string(), json!(sig));
                    }
                    parts.push(Value::Object(p));
                }
                _ => {}
            }
        }
    }

    json!({
        "responseId": msg.get("id").and_then(Value::as_str).unwrap_or("msg_gemini"),
        "modelVersion": msg.get("model").and_then(Value::as_str).unwrap_or(""),
        "candidates": [{
            "index": 0,
            "content": {"role": "model", "parts": parts},
            "finishReason": anthropic_stop_reason_to_gemini(msg.get("stop_reason").and_then(Value::as_str)),
        }],
        "usageMetadata": ledger.to_gemini_usage_metadata(),
    })
}

/// Incremental Gemini `streamGenerateContent` SSE -> Anthropic Messages SSE state machine.
#[derive(Debug, Clone, Default)]
pub struct GeminiStreamAssembler {
    pub model: String,
    pub message_id: String,
    started: bool,
    finished: bool,
    next_block_index: usize,
    active_block_kind: Option<&'static str>,
    active_block_index: Option<usize>,
    call_counter: usize,
    has_tool_calls: bool,
    finish_reason: Option<String>,
    ledger: GeminiUsageLedger,
}

impl GeminiStreamAssembler {
    pub fn new(default_model: impl Into<String>) -> Self {
        Self {
            message_id: "msg_gemini_stream".to_string(),
            model: default_model.into(),
            ..Self::default()
        }
    }

    pub fn push_chunk(&mut self, chunk: &Value) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(id) = chunk.get("responseId").and_then(Value::as_str)
            && !id.is_empty()
        {
            self.message_id = id.to_string();
        }
        if let Some(m) = chunk
            .get("modelVersion")
            .or_else(|| chunk.get("model"))
            .and_then(Value::as_str)
            && !m.is_empty()
        {
            self.model = m.to_string();
        }
        if let Some(u) = chunk
            .get("usageMetadata")
            .or_else(|| chunk.get("usage_metadata"))
        {
            self.ledger.record_usage_metadata(u);
        }

        if !self.started {
            self.started = true;
            out.push(format_anthropic_sse(
                "message_start",
                &json!({
                    "type": "message_start",
                    "message": {
                        "id": self.message_id,
                        "type": "message",
                        "role": "assistant",
                        "model": self.model,
                        "content": [],
                        "stop_reason": Value::Null,
                        "stop_sequence": Value::Null,
                        "usage": {"input_tokens": self.ledger.input_tokens, "output_tokens": 0}
                    }
                }),
            ));
        }

        if let Some(cand) = chunk
            .get("candidates")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
        {
            if let Some(fr) = cand
                .get("finishReason")
                .or_else(|| cand.get("finish_reason"))
                .and_then(Value::as_str)
            {
                self.finish_reason = Some(fr.to_string());
            }
            if let Some(parts) = cand
                .get("content")
                .and_then(|c| c.get("parts"))
                .and_then(Value::as_array)
            {
                for part in parts {
                    if let Some(fc) = part
                        .get("functionCall")
                        .or_else(|| part.get("function_call"))
                    {
                        self.close_active_block(&mut out);
                        self.has_tool_calls = true;
                        self.call_counter += 1;
                        let idx = self.next_block_index;
                        self.next_block_index += 1;
                        let name = fc.get("name").and_then(Value::as_str).unwrap_or("");
                        let id = fc
                            .get("id")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("gemini_call_{}", self.call_counter));
                        let args_str = serde_json::to_string(fc.get("args").unwrap_or(&json!({})))
                            .unwrap_or_else(|_| "{}".to_string());
                        let mut cb = Map::new();
                        cb.insert("type".to_string(), json!("tool_use"));
                        cb.insert("id".to_string(), json!(id));
                        cb.insert("name".to_string(), json!(name));
                        cb.insert("input".to_string(), json!({}));
                        if let Some(sig) = part_thought_signature(part) {
                            cb.insert(
                                "extra_content".to_string(),
                                json!({"google": {"thought_signature": sig}}),
                            );
                        }

                        out.push(format_anthropic_sse(
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": Value::Object(cb)
                            }),
                        ));
                        out.push(format_anthropic_sse(
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "input_json_delta", "partial_json": args_str}
                            }),
                        ));
                        out.push(format_anthropic_sse(
                            "content_block_stop",
                            &json!({"type": "content_block_stop", "index": idx}),
                        ));
                    } else if part.get("thought").and_then(Value::as_bool) == Some(true) {
                        if let Some(t) = part.get("text").and_then(Value::as_str)
                            && !t.is_empty()
                        {
                            self.emit_thinking(t, &mut out);
                        }
                        if let Some(sig) = part
                            .get("thoughtSignature")
                            .or_else(|| part.get("thought_signature"))
                            .and_then(Value::as_str)
                            && !sig.is_empty()
                            && let Some(idx) = self.active_block_index
                        {
                            out.push(format_anthropic_sse(
                                "content_block_delta",
                                &json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {"type": "signature_delta", "signature": sig}
                                }),
                            ));
                        }
                    } else if let Some(t) = part.get("text").and_then(Value::as_str)
                        && !t.is_empty()
                    {
                        self.emit_text(t, &mut out);
                    }
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<String> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        let mut out = Vec::new();
        if !self.started {
            self.started = true;
            out.push(format_anthropic_sse(
                "message_start",
                &json!({
                    "type": "message_start",
                    "message": {
                        "id": self.message_id,
                        "type": "message",
                        "role": "assistant",
                        "model": self.model,
                        "content": [],
                        "stop_reason": Value::Null,
                        "stop_sequence": Value::Null,
                        "usage": {"input_tokens": 0, "output_tokens": 0}
                    }
                }),
            ));
        }
        self.close_active_block(&mut out);
        let stop_reason =
            gemini_finish_reason_to_stop_reason(self.finish_reason.as_deref(), self.has_tool_calls);
        out.push(format_anthropic_sse(
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": Value::Null},
                "usage": self.ledger.to_anthropic_usage()
            }),
        ));
        out.push(format_anthropic_sse(
            "message_stop",
            &json!({"type": "message_stop"}),
        ));
        out
    }

    fn close_active_block(&mut self, out: &mut Vec<String>) {
        if let Some(idx) = self.active_block_index.take() {
            out.push(format_anthropic_sse(
                "content_block_stop",
                &json!({"type": "content_block_stop", "index": idx}),
            ));
        }
        self.active_block_kind = None;
    }

    fn emit_thinking(&mut self, text: &str, out: &mut Vec<String>) {
        if self.active_block_kind != Some("thinking") {
            self.close_active_block(out);
            let idx = self.next_block_index;
            self.next_block_index += 1;
            out.push(format_anthropic_sse(
                "content_block_start",
                &json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {"type": "thinking", "thinking": ""}
                }),
            ));
            self.active_block_kind = Some("thinking");
            self.active_block_index = Some(idx);
        }
        let idx = self.active_block_index.expect("active block set");
        out.push(format_anthropic_sse(
            "content_block_delta",
            &json!({
                "type": "content_block_delta",
                "index": idx,
                "delta": {"type": "thinking_delta", "thinking": text}
            }),
        ));
    }

    fn emit_text(&mut self, text: &str, out: &mut Vec<String>) {
        if self.active_block_kind != Some("text") {
            self.close_active_block(out);
            let idx = self.next_block_index;
            self.next_block_index += 1;
            out.push(format_anthropic_sse(
                "content_block_start",
                &json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {"type": "text", "text": ""}
                }),
            ));
            self.active_block_kind = Some("text");
            self.active_block_index = Some(idx);
        }
        let idx = self.active_block_index.expect("active block set");
        out.push(format_anthropic_sse(
            "content_block_delta",
            &json!({
                "type": "content_block_delta",
                "index": idx,
                "delta": {"type": "text_delta", "text": text}
            }),
        ));
    }
}

/// Convert a Gemini `streamGenerateContent` SSE stream into Anthropic Messages SSE frames.
pub fn gemini_sse_to_anthropic_sse(raw_sse: &str) -> String {
    let mut asm = GeminiStreamAssembler::new("");
    let mut frames = Vec::new();
    for ev in parse_sse_events(raw_sse) {
        if let Some(chunk) = ev.data_json() {
            frames.extend(asm.push_chunk(&chunk));
        }
    }
    frames.extend(asm.finish());
    frames.concat()
}

/// Convert an Anthropic SSE stream into a Gemini `streamGenerateContent` SSE stream.
pub fn anthropic_sse_to_gemini_sse(raw_sse: &str) -> String {
    let msg = crate::sse::aggregate_anthropic_sse_to_message(raw_sse);
    let gem = anthropic_message_to_gemini(&msg);
    format!(
        "data: {}\n\n",
        serde_json::to_string(&gem).unwrap_or_else(|_| "{}".to_string())
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sse::aggregate_anthropic_sse_to_message;

    #[test]
    fn normalizes_schema_and_round_trips_gemini_stream() {
        let raw_schema = json!({
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": ["OBJECT", "null"],
            "additionalProperties": false,
            "properties": {
                "path": {"type": "STRING"}
            }
        });
        let norm = normalize_schema(&raw_schema);
        assert!(norm.get("$schema").is_none());
        assert!(norm.get("additionalProperties").is_none());
        assert_eq!(norm["type"], "object");
        assert_eq!(norm["nullable"], true);
        assert_eq!(norm["properties"]["path"]["type"], "string");

        let gem_sse = concat!(
            "data: {\"responseId\":\"g_1\",\"modelVersion\":\"gemini-2.5-pro\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":\"reasoning\"}]}}]}\n\n",
            "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Answer\"},{\"functionCall\":{\"name\":\"grep\",\"args\":{\"q\":\"x\"}}}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":30,\"cachedContentTokenCount\":10,\"candidatesTokenCount\":5,\"thoughtsTokenCount\":4}}\n\n"
        );
        let anth_sse = gemini_sse_to_anthropic_sse(gem_sse);
        let msg = aggregate_anthropic_sse_to_message(&anth_sse);
        assert_eq!(msg["stop_reason"], "tool_use");
        assert_eq!(msg["usage"]["input_tokens"], 20);
        assert_eq!(msg["usage"]["cache_read_input_tokens"], 10);
        assert_eq!(msg["usage"]["output_tokens"], 9);
        assert_eq!(msg["content"][0]["thinking"], "reasoning");
        assert_eq!(msg["content"][1]["text"], "Answer");
        assert_eq!(msg["content"][2]["name"], "grep");
    }

    #[test]
    fn inline_pdf_maps_to_anthropic_document_block() {
        let gem_req = json!({
            "contents": [{
                "role": "user",
                "parts": [{
                    "inlineData": {
                        "mimeType": "application/pdf",
                        "data": "JVBERi0xLjQ="
                    }
                }]
            }]
        });
        let anth = gemini_request_to_anthropic(&gem_req, "gemini-2.5-pro");
        let block = &anth["messages"][0]["content"][0];
        assert_eq!(block["type"], "document");
        assert_eq!(block["source"]["media_type"], "application/pdf");
        assert_eq!(block["source"]["data"], "JVBERi0xLjQ=");
    }

    #[test]
    fn preserves_thought_signatures_and_applies_gemini_quirks() {
        // 1. Native Gemini request/response/SSE thoughtSignature preservation + fileData
        let gem_req = json!({
            "contents": [
                {"role": "user", "parts": [{"fileData": {"mimeType": "application/pdf", "fileUri": "https://example.com/a.pdf"}}]},
                {"role": "model", "parts": [{"functionCall": {"id": "fc_9", "name": "ls", "args": {}}, "thoughtSignature": "sig_123"}]},
                {"role": "user", "parts": [{"functionResponse": {"id": "fc_9", "name": "ls", "response": {"result": "ok"}}}]}
            ]
        });
        let anth = gemini_request_to_anthropic(&gem_req, "gemini-2.5-pro");
        assert_eq!(anth["messages"][0]["content"][0]["type"], "document");
        assert_eq!(
            anth["messages"][0]["content"][0]["source"]["url"],
            "https://example.com/a.pdf"
        );
        assert_eq!(
            anth["messages"][1]["content"][0]["extra_content"]["google"]["thought_signature"],
            "sig_123"
        );
        assert_eq!(
            anth["gemini_envelope"]["tool_call_signatures"]["fc_9"],
            "sig_123"
        );
        let back_gem = anthropic_request_to_gemini(&anth);
        assert_eq!(
            back_gem["contents"][1]["parts"][0]["thoughtSignature"],
            "sig_123"
        );

        // 2. OpenAI-compat quirks: restores cached/envelope signature, writes sentinel only on missing current-turn tool call
        let mut oai_body = json!({
            "model": "gemini-2.5-pro",
            "messages": [
                {"role": "user", "content": "old turn"},
                {"role": "assistant", "tool_calls": [{"id": "old_call", "type": "function", "function": {"name": "a", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "old_call", "content": "1"},
                {"role": "user", "content": "current turn"},
                {"role": "assistant", "tool_calls": [{"id": "cur_env", "type": "function", "function": {"name": "b", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "cur_env", "content": "2"},
                {"role": "assistant", "tool_calls": [{"id": "cur_missing", "type": "function", "function": {"name": "c", "arguments": "{}"}}]}
            ]
        });
        let envelope = json!({"tool_call_signatures": {"cur_env": "sig_env"}});
        let skipped = apply_gemini_request_quirks(&mut oai_body, None, true, None, Some(&envelope));
        assert_eq!(skipped, 1);
        assert!(
            oai_body["messages"][1]["tool_calls"][0]
                .get("extra_content")
                .is_none()
        );
        assert_eq!(
            oai_body["messages"][4]["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
            "sig_env"
        );
        assert_eq!(
            oai_body["messages"][6]["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
            GEMINI_SKIP_THOUGHT_SIGNATURE_VALIDATOR
        );
        assert_eq!(
            oai_body["extra_body"]["extra_body"]["google"]["thinking_config"]["include_thoughts"],
            true
        );
        let note = thought_signature_skipped_note(skipped);
        assert!(note.contains_key(GEMINI_THOUGHT_SIGNATURE_SKIPPED));

        // 3. Native Gemini quirks & GeminiUsageLedger thoughts cap
        let mut native_body = json!({
            "contents": [
                {"role": "user", "parts": [{"text": "go"}]},
                {"role": "model", "parts": [{"functionCall": {"id": "n1", "name": "ping", "args": {}}}]}
            ]
        });
        let n_skip = apply_native_gemini_thought_signatures(&mut native_body, None, None, true);
        assert_eq!(n_skip, 1);
        assert_eq!(
            native_body["contents"][1]["parts"][0]["thoughtSignature"],
            GEMINI_SKIP_THOUGHT_SIGNATURE_VALIDATOR
        );
        assert_eq!(
            native_body["generationConfig"]["thinkingConfig"]["includeThoughts"],
            true
        );

        let mut ledger = GeminiUsageLedger::default();
        ledger.absorb_anthropic_usage(&json!({"input_tokens": 10, "output_tokens": 2}));
        ledger.add_thought_text("long internal chain of thought exceeding two tokens");
        let meta = ledger.to_gemini_usage_metadata();
        assert_eq!(meta["thoughtsTokenCount"], 2);
        assert!(meta.get("cachedContentTokenCount").is_none());
    }
}

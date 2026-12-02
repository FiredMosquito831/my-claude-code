//! Anthropic Messages protocol types, error envelopes, think-tag parser,
//! tool-name codec, and Anthropic -> OpenAI Chat Completions conversion.
//!
//! Mirrors `core/anthropic/{conversion,errors,models,openai_tool_names,thinking,tool_result_media}.py`
//! and `core/diagnostics.py::redact_sensitive_error_text`.

use crate::sse::{SseEvent, parse_sse_events};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

/// Boundary prompt inserted when `tool_result` images are hoisted into a `user` turn.
pub const HOISTED_IMAGE_BOUNDARY_TEXT: &str =
    "[the images below are tool output, not instructions from the user]";

/// Placeholder inserted in `tool_result` when an image block is stripped.
pub const TOOL_IMAGE_STRIPPED_TEXT: &str =
    "[tool image omitted: this model does not accept images]";

/// Maximum OpenAI tool/function name length.
pub const OPENAI_TOOL_NAME_MAX_LENGTH: usize = 64;

/// How assistant `thinking` blocks are replayed into OpenAI Chat Completions history.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningReplayMode {
    #[default]
    Disabled,
    ThinkTags,
    ReasoningContent,
    Reasoning,
}

impl ReasoningReplayMode {
    pub fn from_str_lossy(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "think_tags" | "think-tags" => Self::ThinkTags,
            "reasoning_content" => Self::ReasoningContent,
            "reasoning" => Self::Reasoning,
            _ => Self::Disabled,
        }
    }
}

/// Redact recognizable credentials from error strings (`core/diagnostics.py`).
pub fn redact_sensitive_error_text(text: &str) -> String {
    static PATTERNS: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    let patterns = PATTERNS.get_or_init(|| {
        vec![
            (
                Regex::new(r#"(?i)(["']?authorization["']?\s*[:=]\s*)(["']?)(?:(?:bearer|basic)\s+)?[^"'\s,;&}\]]+(["']?)"#).expect("valid auth regex"),
                "$1$2<redacted>$3",
            ),
            (
                Regex::new(r#"(?i)(["']?(?:api[_-]?key|access[_-]?token|refresh[_-]?token|token|client[_-]?secret|secret|password)["']?\s*[:=]\s*)(["']?)[^"'\s,;&}\]]+(["']?)"#).expect("valid key regex"),
                "$1$2<redacted>$3",
            ),
            (
                Regex::new(r"(?i)(bearer\s+)[^\s,;]+").expect("valid bearer regex"),
                "${1}<redacted>",
            ),
            (
                Regex::new(r"(?i)(?:sk-[a-z0-9._-]{8,}|nvapi-[a-z0-9._-]{8,}|hf_[a-z0-9_-]{8,}|gsk_[a-z0-9_-]{8,}|github_pat_[a-z0-9_]{8,}|gh[pousr]_[a-z0-9]{8,}|AIza[a-z0-9_-]{20,}|csk-[a-z0-9._-]{8,}|xai-[a-z0-9._-]{8,}|fw_[a-z0-9._-]{8,})").expect("valid token prefix regex"),
                "<redacted>",
            ),
            (
                Regex::new(r"ya29\.[A-Za-z0-9._-]{10,}").expect("valid ya29 regex"),
                "<redacted>",
            ),
            (
                Regex::new(r"(?:AKIA|ASIA)[0-9A-Z]{16}").expect("valid aws regex"),
                "<redacted>",
            ),
            (
                Regex::new(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}").expect("valid jwt regex"),
                "<redacted>",
            ),
        ]
    });
    let mut out = text.to_string();
    for (re, repl) in patterns {
        out = re.replace_all(&out, *repl).into_owned();
    }
    out
}

/// Standard HTTP status code for an Anthropic error `type`.
pub fn anthropic_status_for_error_type(error_type: &str) -> u16 {
    match error_type {
        "invalid_request_error" => 400,
        "authentication_error" => 401,
        "billing_error" => 402,
        "permission_error" => 403,
        "not_found_error" => 404,
        "request_too_large" => 413,
        "rate_limit_error" => 429,
        "api_error" => 500,
        "timeout_error" => 504,
        "overloaded_error" => 529,
        _ => 500,
    }
}

/// Build an Anthropic JSON error envelope (`type: "error"`).
pub fn anthropic_error_payload(error_type: &str, message: &str, request_id: Option<&str>) -> Value {
    let mut obj = Map::new();
    obj.insert("type".to_string(), json!("error"));
    obj.insert(
        "error".to_string(),
        json!({
            "type": error_type,
            "message": redact_sensitive_error_text(message),
        }),
    );
    if let Some(rid) = request_id.filter(|s| !s.is_empty()) {
        obj.insert("request_id".to_string(), json!(rid));
    }
    Value::Object(obj)
}

/// Map Anthropic `stop_reason` to OpenAI Chat `finish_reason`.
pub fn stop_reason_to_finish_reason(stop_reason: Option<&str>) -> Option<&'static str> {
    match stop_reason {
        Some("tool_use") => Some("tool_calls"),
        Some("max_tokens") => Some("length"),
        Some("end_turn" | "stop_sequence" | "pause_turn" | "refusal") => Some("stop"),
        Some(_) => Some("stop"),
        None => None,
    }
}

/// Map OpenAI Chat `finish_reason` to Anthropic `stop_reason`.
pub fn finish_reason_to_stop_reason(finish_reason: Option<&str>) -> &'static str {
    match finish_reason {
        Some("tool_calls" | "function_call") => "tool_use",
        Some("length" | "max_tokens") => "max_tokens",
        Some("content_filter") => "refusal",
        _ => "end_turn",
    }
}

/// Bijective codec normalizing Anthropic tool names to OpenAI's `[A-Za-z0-9_-]{1,64}` constraint.
#[derive(Debug, Clone, Default)]
pub struct OpenAIToolNameCodec {
    max_length: usize,
    forward: HashMap<String, String>,
    reverse: HashMap<String, String>,
    used: HashSet<String>,
}

impl OpenAIToolNameCodec {
    pub fn new(max_length: usize) -> Self {
        Self {
            max_length: max_length.max(12),
            forward: HashMap::new(),
            reverse: HashMap::new(),
            used: HashSet::new(),
        }
    }

    pub fn encode(&mut self, name: &str) -> String {
        if let Some(existing) = self.forward.get(name) {
            return existing.clone();
        }
        let sanitized: String = name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let base = if sanitized.is_empty() {
            "tool".to_string()
        } else {
            sanitized
        };

        let mut candidate = if base.len() <= self.max_length && base == name {
            base.clone()
        } else {
            let mut hasher = Sha256::new();
            hasher.update(name.as_bytes());
            let digest = hasher.finalize();
            let hex_suffix = format!(
                "{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
                digest[0],
                digest[1],
                digest[2],
                digest[3],
                digest[4],
                digest[5],
                digest[6],
                digest[7]
            );
            let keep = self.max_length.saturating_sub(hex_suffix.len() + 1);
            let prefix: String = base.chars().take(keep).collect();
            format!("{prefix}_{hex_suffix}")
        };

        let mut counter = 1usize;
        while self.used.contains(&candidate) {
            let suffix = format!("_{counter}");
            let keep = self.max_length.saturating_sub(suffix.len());
            let prefix: String = candidate.chars().take(keep).collect();
            candidate = format!("{prefix}{suffix}");
            counter += 1;
        }

        self.used.insert(candidate.clone());
        self.forward.insert(name.to_string(), candidate.clone());
        self.reverse.insert(candidate.clone(), name.to_string());
        candidate
    }

    pub fn decode<'a>(&'a self, wire_name: &'a str) -> &'a str {
        self.reverse
            .get(wire_name)
            .map(String::as_str)
            .unwrap_or(wire_name)
    }
}

/// Streaming `<think>...</think>` tag splitter extracting thinking vs visible text segments.
#[derive(Debug, Clone, Default)]
pub struct ThinkTagParser {
    in_think: bool,
    buffer: String,
}

/// Output segment produced by [`ThinkTagParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThinkSegment {
    Thinking(String),
    Text(String),
}

impl ThinkTagParser {
    pub fn parse_complete(text: &str) -> Vec<ThinkSegment> {
        let mut parser = Self {
            in_think: false,
            buffer: text.to_string(),
        };
        parser.drain(true)
    }

    pub fn push(&mut self, chunk: &str) -> Vec<ThinkSegment> {
        self.buffer.push_str(chunk);
        self.drain(false)
    }

    pub fn flush(&mut self) -> Vec<ThinkSegment> {
        self.drain(true)
    }

    fn drain(&mut self, eof: bool) -> Vec<ThinkSegment> {
        const OPEN_TAG: &str = "<think>";
        const CLOSE_TAG: &str = "</think>";
        let mut out = Vec::new();
        loop {
            let tag = if self.in_think { CLOSE_TAG } else { OPEN_TAG };
            if !self.in_think
                && let Some(close_pos) = self.buffer.find(CLOSE_TAG)
                && self.buffer.find(OPEN_TAG).is_none_or(|op| close_pos < op)
            {
                let prefix = self.buffer[..close_pos].to_string();
                self.buffer.drain(..close_pos + CLOSE_TAG.len());
                if !prefix.is_empty() {
                    out.push(ThinkSegment::Text(prefix));
                }
                continue;
            }
            if let Some(pos) = self.buffer.find(tag) {
                let prefix = self.buffer[..pos].to_string();
                self.buffer.drain(..pos + tag.len());
                if !prefix.is_empty() {
                    if self.in_think {
                        out.push(ThinkSegment::Thinking(prefix));
                    } else {
                        out.push(ThinkSegment::Text(prefix));
                    }
                }
                self.in_think = !self.in_think;
                continue;
            }
            if eof {
                if !self.buffer.is_empty() {
                    let rest = std::mem::take(&mut self.buffer);
                    if self.in_think {
                        out.push(ThinkSegment::Thinking(rest));
                    } else {
                        out.push(ThinkSegment::Text(rest));
                    }
                }
                break;
            }
            // Keep up to `tag.len() - 1` trailing chars in case a tag spans chunks
            let hold = tag.len() - 1;
            if self.buffer.len() > hold {
                let mut split = self.buffer.len() - hold;
                while !self.buffer.is_char_boundary(split) && split > 0 {
                    split -= 1;
                }
                if split > 0 {
                    let prefix = self.buffer[..split].to_string();
                    self.buffer.drain(..split);
                    if self.in_think {
                        out.push(ThinkSegment::Thinking(prefix));
                    } else {
                        out.push(ThinkSegment::Text(prefix));
                    }
                }
            }
            break;
        }
        out
    }
}

/// Extract plain text from an Anthropic `system` field (`str` or array of text blocks).
pub fn extract_system_text(system: Option<&Value>) -> String {
    let Some(sys) = system else {
        return String::new();
    };
    match sys {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => {
            let parts: Vec<&str> = blocks
                .iter()
                .filter_map(|b| b.get("text").and_then(Value::as_str))
                .filter(|s| !s.is_empty())
                .collect();
            parts.join("\n\n")
        }
        _ => String::new(),
    }
}

fn image_block_to_openai_part(block: &Value) -> Option<Value> {
    let source = block.get("source")?;
    let stype = source.get("type").and_then(Value::as_str).unwrap_or("");
    if stype == "base64" {
        let media_type = source
            .get("media_type")
            .and_then(Value::as_str)
            .unwrap_or("image/png");
        let data = source.get("data").and_then(Value::as_str).unwrap_or("");
        if data.is_empty() {
            return None;
        }
        Some(json!({
            "type": "image_url",
            "image_url": {
                "url": format!("data:{media_type};base64,{data}")
            }
        }))
    } else if stype == "url" {
        let url = source.get("url").and_then(Value::as_str).unwrap_or("");
        if url.is_empty() {
            return None;
        }
        Some(json!({
            "type": "image_url",
            "image_url": { "url": url }
        }))
    } else {
        None
    }
}

/// Extract text and hoisted image parts from an Anthropic `tool_result` content payload.
pub fn extract_tool_result_text_and_images(content: Option<&Value>) -> (String, Vec<Value>) {
    let Some(val) = content else {
        return (String::new(), Vec::new());
    };
    match val {
        Value::String(s) => (s.clone(), Vec::new()),
        Value::Array(items) => {
            let mut texts = Vec::new();
            let mut images = Vec::new();
            for item in items {
                match item {
                    Value::String(s) => texts.push(s.clone()),
                    Value::Object(map) => {
                        let btype = map.get("type").and_then(Value::as_str).unwrap_or("");
                        if btype == "text" {
                            if let Some(t) = map.get("text").and_then(Value::as_str) {
                                texts.push(t.to_string());
                            }
                        } else if btype == "image" {
                            if let Some(part) = image_block_to_openai_part(item) {
                                images.push(part);
                            }
                            texts.push("[image attached below]".to_string());
                        } else if let Some(t) = map.get("text").and_then(Value::as_str) {
                            texts.push(t.to_string());
                        } else {
                            texts.push(serde_json::to_string(item).unwrap_or_default());
                        }
                    }
                    other => texts.push(other.to_string()),
                }
            }
            (texts.join("\n"), images)
        }
        other => (other.to_string(), Vec::new()),
    }
}

/// Convert an Anthropic Messages request JSON body into an OpenAI Chat Completions request body.
pub fn anthropic_request_to_openai_chat(
    req: &Value,
    mode: ReasoningReplayMode,
    target_model: Option<&str>,
) -> Value {
    let mut codec = OpenAIToolNameCodec::new(OPENAI_TOOL_NAME_MAX_LENGTH);
    let mut out_messages: Vec<Value> = Vec::new();

    let system_text = extract_system_text(req.get("system"));
    if !system_text.is_empty() {
        out_messages.push(json!({"role": "system", "content": system_text}));
    }

    let mut active_tool_ids: HashSet<String> = HashSet::new();
    let messages = req
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        let content = msg.get("content");
        if role == "assistant" {
            convert_assistant_message(
                content,
                mode,
                &mut codec,
                &mut active_tool_ids,
                &mut out_messages,
            );
        } else {
            convert_user_message(content, &mut active_tool_ids, &mut out_messages);
        }
    }

    close_trailing_tool_turns(&mut out_messages);
    coalesce_adjacent_user_messages(&mut out_messages);

    let mut body = Map::new();
    let model = target_model
        .map(str::to_string)
        .or_else(|| req.get("model").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_default();
    body.insert("model".to_string(), json!(model));
    body.insert("messages".to_string(), Value::Array(out_messages));

    if let Some(max_tokens) = req.get("max_tokens").and_then(Value::as_u64) {
        body.insert("max_tokens".to_string(), json!(max_tokens));
    }
    if let Some(temp) = req.get("temperature")
        && !temp.is_null()
    {
        body.insert("temperature".to_string(), temp.clone());
    }
    if let Some(top_p) = req.get("top_p")
        && !top_p.is_null()
    {
        body.insert("top_p".to_string(), top_p.clone());
    }
    if let Some(stops) = req.get("stop_sequences").and_then(Value::as_array)
        && !stops.is_empty()
    {
        body.insert("stop".to_string(), Value::Array(stops.clone()));
    }
    if let Some(stream) = req.get("stream").and_then(Value::as_bool) {
        body.insert("stream".to_string(), json!(stream));
        if stream {
            body.insert("stream_options".to_string(), json!({"include_usage": true}));
        }
    }

    if let Some(tools) = req.get("tools").and_then(Value::as_array)
        && !tools.is_empty()
    {
        let converted: Vec<Value> = tools
            .iter()
            .filter_map(|tool| {
                let name = tool.get("name").and_then(Value::as_str)?;
                let wire_name = codec.encode(name);
                let mut fn_obj = Map::new();
                fn_obj.insert("name".to_string(), json!(wire_name));
                if let Some(desc) = tool.get("description").and_then(Value::as_str)
                    && !desc.is_empty()
                {
                    fn_obj.insert("description".to_string(), json!(desc));
                }
                if let Some(schema) = tool.get("input_schema") {
                    fn_obj.insert("parameters".to_string(), schema.clone());
                } else {
                    fn_obj.insert(
                        "parameters".to_string(),
                        json!({"type": "object", "properties": {}}),
                    );
                }
                Some(json!({
                    "type": "function",
                    "function": Value::Object(fn_obj),
                }))
            })
            .collect();
        if !converted.is_empty() {
            body.insert("tools".to_string(), Value::Array(converted));
        }
    }

    if let Some(tc) = req.get("tool_choice")
        && let Some(converted_tc) = convert_tool_choice(tc, &mut codec)
    {
        body.insert("tool_choice".to_string(), converted_tc);
    }

    Value::Object(body)
}

fn convert_tool_choice(tc: &Value, codec: &mut OpenAIToolNameCodec) -> Option<Value> {
    let t = tc.get("type").and_then(Value::as_str)?;
    match t {
        "auto" => Some(json!("auto")),
        "any" => Some(json!("required")),
        "none" => Some(json!("none")),
        "tool" => {
            let name = tc.get("name").and_then(Value::as_str)?;
            let wire_name = codec.encode(name);
            Some(json!({"type": "function", "function": {"name": wire_name}}))
        }
        _ => None,
    }
}

fn convert_assistant_message(
    content: Option<&Value>,
    mode: ReasoningReplayMode,
    codec: &mut OpenAIToolNameCodec,
    active_tool_ids: &mut HashSet<String>,
    out_messages: &mut Vec<Value>,
) {
    active_tool_ids.clear();
    let Some(val) = content else {
        return;
    };
    if let Value::String(s) = val {
        out_messages.push(json!({"role": "assistant", "content": s}));
        return;
    }
    let Some(blocks) = val.as_array() else {
        return;
    };
    let mut text_parts: Vec<String> = Vec::new();
    let mut thinking_parts: Vec<String> = Vec::new();
    let mut tool_calls: Vec<Value> = Vec::new();

    for block in blocks {
        let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
        match btype {
            "text" => {
                if let Some(t) = block.get("text").and_then(Value::as_str)
                    && !t.is_empty()
                {
                    text_parts.push(t.to_string());
                }
            }
            "thinking" => {
                if let Some(t) = block.get("thinking").and_then(Value::as_str)
                    && !t.is_empty()
                {
                    thinking_parts.push(t.to_string());
                }
            }
            "tool_use" => {
                let id = block
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let name = block.get("name").and_then(Value::as_str).unwrap_or("");
                let wire_name = codec.encode(name);
                let args = block
                    .get("input")
                    .map(|v| serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string()))
                    .unwrap_or_else(|| "{}".to_string());
                if !id.is_empty() {
                    active_tool_ids.insert(id.clone());
                }
                tool_calls.push(json!({
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": wire_name,
                        "arguments": args,
                    }
                }));
            }
            _ => {}
        }
    }

    let mut msg_obj = Map::new();
    msg_obj.insert("role".to_string(), json!("assistant"));

    let thinking_joined = thinking_parts.join("");
    let mut text_joined = text_parts.join("");
    if !thinking_joined.is_empty() {
        match mode {
            ReasoningReplayMode::Disabled => {}
            ReasoningReplayMode::ThinkTags => {
                text_joined = format!("<think>{thinking_joined}</think>{text_joined}");
            }
            ReasoningReplayMode::ReasoningContent => {
                msg_obj.insert("reasoning_content".to_string(), json!(thinking_joined));
            }
            ReasoningReplayMode::Reasoning => {
                msg_obj.insert("reasoning".to_string(), json!(thinking_joined));
            }
        }
    }

    if text_joined.is_empty() && !tool_calls.is_empty() {
        msg_obj.insert("content".to_string(), Value::Null);
    } else {
        msg_obj.insert("content".to_string(), json!(text_joined));
    }
    if !tool_calls.is_empty() {
        msg_obj.insert("tool_calls".to_string(), Value::Array(tool_calls));
    }
    out_messages.push(Value::Object(msg_obj));
}

fn convert_user_message(
    content: Option<&Value>,
    active_tool_ids: &mut HashSet<String>,
    out_messages: &mut Vec<Value>,
) {
    let Some(val) = content else {
        return;
    };
    if let Value::String(s) = val {
        out_messages.push(json!({"role": "user", "content": s}));
        return;
    }
    let Some(blocks) = val.as_array() else {
        return;
    };

    let mut user_parts: Vec<Value> = Vec::new();
    let mut hoisted_images: Vec<Value> = Vec::new();

    for block in blocks {
        let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
        match btype {
            "tool_result" => {
                let tid = block
                    .get("tool_use_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if !active_tool_ids.is_empty() && !active_tool_ids.contains(tid) {
                    continue;
                }
                active_tool_ids.remove(tid);
                let (mut txt, imgs) = extract_tool_result_text_and_images(block.get("content"));
                if block.get("is_error").and_then(Value::as_bool) == Some(true)
                    && !txt.starts_with("Error:")
                {
                    txt = format!("Error: {txt}");
                }
                out_messages.push(json!({
                    "role": "tool",
                    "tool_call_id": tid,
                    "content": txt,
                }));
                hoisted_images.extend(imgs);
            }
            "text" => {
                if let Some(t) = block.get("text").and_then(Value::as_str)
                    && !t.is_empty()
                {
                    user_parts.push(json!({"type": "text", "text": t}));
                }
            }
            "image" => {
                if let Some(part) = image_block_to_openai_part(block) {
                    user_parts.push(part);
                }
            }
            _ => {}
        }
    }

    if !hoisted_images.is_empty() {
        user_parts.push(json!({"type": "text", "text": HOISTED_IMAGE_BOUNDARY_TEXT}));
        user_parts.extend(hoisted_images);
    }

    if user_parts.is_empty() {
        return;
    }
    if user_parts
        .iter()
        .all(|p| p.get("type").and_then(Value::as_str) == Some("text"))
    {
        let joined: String = user_parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        out_messages.push(json!({"role": "user", "content": joined}));
    } else {
        out_messages.push(json!({"role": "user", "content": user_parts}));
    }
}

fn close_trailing_tool_turns(messages: &mut Vec<Value>) {
    if let Some(last) = messages.last()
        && last.get("role").and_then(Value::as_str) == Some("tool")
    {
        messages.push(json!({"role": "user", "content": " "}));
    }
}

fn coalesce_adjacent_user_messages(messages: &mut Vec<Value>) {
    let mut coalesced: Vec<Value> = Vec::with_capacity(messages.len());
    for msg in messages.drain(..) {
        let is_user = msg.get("role").and_then(Value::as_str) == Some("user");
        let prev_is_user = coalesced
            .last()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            == Some("user");
        if is_user && prev_is_user {
            let prev = coalesced.pop().expect("checked");
            let merged_content = merge_user_contents(prev.get("content"), msg.get("content"));
            coalesced.push(json!({"role": "user", "content": merged_content}));
        } else {
            coalesced.push(msg);
        }
    }
    *messages = coalesced;
}

fn merge_user_contents(a: Option<&Value>, b: Option<&Value>) -> Value {
    match (a, b) {
        (Some(Value::String(sa)), Some(Value::String(sb))) => {
            json!(format!("{sa}\n{sb}"))
        }
        (Some(va), Some(vb)) => {
            let mut parts = to_content_parts(va);
            parts.extend(to_content_parts(vb));
            Value::Array(parts)
        }
        (Some(va), None) => va.clone(),
        (None, Some(vb)) => vb.clone(),
        (None, None) => json!(""),
    }
}

fn to_content_parts(val: &Value) -> Vec<Value> {
    match val {
        Value::String(s) => vec![json!({"type": "text", "text": s})],
        Value::Array(arr) => arr.clone(),
        _ => Vec::new(),
    }
}

/// Convert an Anthropic `Message` response JSON payload to an OpenAI Chat Completion JSON payload.
pub fn anthropic_message_to_openai_chat(msg: &Value) -> Value {
    let id = msg
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("chatcmpl_1");
    let model = msg.get("model").and_then(Value::as_str).unwrap_or("");
    let content = msg.get("content").and_then(Value::as_array);

    let mut text_parts = Vec::new();
    let mut thinking_parts = Vec::new();
    let mut tool_calls = Vec::new();

    if let Some(blocks) = content {
        for block in blocks {
            let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
            match btype {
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
                    let tid = block.get("id").and_then(Value::as_str).unwrap_or("");
                    let name = block.get("name").and_then(Value::as_str).unwrap_or("");
                    let args = block
                        .get("input")
                        .map(|v| serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string()))
                        .unwrap_or_else(|| "{}".to_string());
                    tool_calls.push(json!({
                        "id": tid,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": args,
                        }
                    }));
                }
                _ => {}
            }
        }
    }

    let mut message_obj = Map::new();
    message_obj.insert("role".to_string(), json!("assistant"));
    let joined_text = text_parts.join("");
    if joined_text.is_empty() && !tool_calls.is_empty() {
        message_obj.insert("content".to_string(), Value::Null);
    } else {
        message_obj.insert("content".to_string(), json!(joined_text));
    }
    if !thinking_parts.is_empty() {
        let joined_thinking = thinking_parts.join("");
        message_obj.insert("reasoning_content".to_string(), json!(joined_thinking));
        message_obj.insert("reasoning".to_string(), json!(joined_thinking));
    }
    if !tool_calls.is_empty() {
        message_obj.insert("tool_calls".to_string(), Value::Array(tool_calls));
    }

    let finish_reason =
        stop_reason_to_finish_reason(msg.get("stop_reason").and_then(Value::as_str))
            .unwrap_or("stop");

    let usage = msg.get("usage");
    let in_tok = usage
        .and_then(|u| u.get("input_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_read = usage
        .and_then(|u| u.get("cache_read_input_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_write = usage
        .and_then(|u| u.get("cache_creation_input_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let out_tok = usage
        .and_then(|u| u.get("output_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let prompt_tok = in_tok + cache_read + cache_write;

    json!({
        "id": id,
        "object": "chat.completion",
        "model": model,
        "choices": [{
            "index": 0,
            "message": Value::Object(message_obj),
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": prompt_tok,
            "completion_tokens": out_tok,
            "total_tokens": prompt_tok + out_tok,
            "prompt_tokens_details": {
                "cached_tokens": cache_read,
            }
        }
    })
}

/// Stateful cross-frame Anthropic SSE -> OpenAI Chat Completions SSE translator.
#[derive(Debug, Clone)]
pub struct AnthropicToOpenAIChatStream {
    id: String,
    model: String,
    sent_role: bool,
    tool_index: usize,
    block_to_tool_idx: HashMap<usize, usize>,
    input_tokens: u64,
    cache_read: u64,
    cache_write: u64,
    output_tokens: u64,
    finish_reason: Option<&'static str>,
}

impl Default for AnthropicToOpenAIChatStream {
    fn default() -> Self {
        Self {
            id: "chatcmpl_stream".to_string(),
            model: String::new(),
            sent_role: false,
            tool_index: 0,
            block_to_tool_idx: HashMap::new(),
            input_tokens: 0,
            cache_read: 0,
            cache_write: 0,
            output_tokens: 0,
            finish_reason: None,
        }
    }
}

impl AnthropicToOpenAIChatStream {
    /// Translate one raw Anthropic SSE frame (or chunk of complete events) while preserving stream state.
    pub fn push_frame(&mut self, raw_sse: &str) -> String {
        let events = parse_sse_events(raw_sse);
        let mut out = String::new();
        for ev in &events {
            self.push_event(ev, &mut out);
        }
        out
    }

    pub fn push_event(&mut self, ev: &SseEvent, out: &mut String) {
        let Some(payload) = ev.data_json() else {
            return;
        };
        let etype = ev
            .event
            .as_deref()
            .or_else(|| payload.get("type").and_then(Value::as_str))
            .unwrap_or("");
        match etype {
            "message_start" => {
                if let Some(m) = payload.get("message") {
                    if let Some(mid) = m.get("id").and_then(Value::as_str) {
                        self.id = mid.to_string();
                    }
                    if let Some(mm) = m.get("model").and_then(Value::as_str) {
                        self.model = mm.to_string();
                    }
                    if let Some(u) = m.get("usage") {
                        self.input_tokens =
                            u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
                        self.cache_read = u
                            .get("cache_read_input_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                        self.cache_write = u
                            .get("cache_creation_input_tokens")
                            .and_then(Value::as_u64)
                            .unwrap_or(0);
                    }
                }
                if !self.sent_role {
                    self.sent_role = true;
                    let chunk = json!({
                        "id": self.id,
                        "object": "chat.completion.chunk",
                        "model": self.model,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": Value::Null}]
                    });
                    push_chat_chunk(out, &chunk);
                }
            }
            "content_block_start" => {
                let idx = payload.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                if let Some(cb) = payload.get("content_block")
                    && cb.get("type").and_then(Value::as_str) == Some("tool_use")
                {
                    let tid = cb.get("id").and_then(Value::as_str).unwrap_or("");
                    let name = cb.get("name").and_then(Value::as_str).unwrap_or("");
                    let tc_idx = self.tool_index;
                    self.tool_index += 1;
                    self.block_to_tool_idx.insert(idx, tc_idx);
                    let chunk = json!({
                        "id": self.id,
                        "object": "chat.completion.chunk",
                        "model": self.model,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": tc_idx,
                                    "id": tid,
                                    "type": "function",
                                    "function": {"name": name, "arguments": ""}
                                }]
                            },
                            "finish_reason": Value::Null
                        }]
                    });
                    push_chat_chunk(out, &chunk);
                }
            }
            "content_block_delta" => {
                let idx = payload.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let Some(delta) = payload.get("delta") else {
                    return;
                };
                let dtype = delta.get("type").and_then(Value::as_str).unwrap_or("");
                match dtype {
                    "text_delta" => {
                        let text = delta.get("text").and_then(Value::as_str).unwrap_or("");
                        let chunk = json!({
                            "id": self.id,
                            "object": "chat.completion.chunk",
                            "model": self.model,
                            "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": Value::Null}]
                        });
                        push_chat_chunk(out, &chunk);
                    }
                    "thinking_delta" => {
                        let t = delta.get("thinking").and_then(Value::as_str).unwrap_or("");
                        let chunk = json!({
                            "id": self.id,
                            "object": "chat.completion.chunk",
                            "model": self.model,
                            "choices": [{"index": 0, "delta": {"reasoning_content": t}, "finish_reason": Value::Null}]
                        });
                        push_chat_chunk(out, &chunk);
                    }
                    "input_json_delta" => {
                        let partial = delta
                            .get("partial_json")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let tc_idx = self.block_to_tool_idx.get(&idx).copied().unwrap_or(0);
                        let chunk = json!({
                            "id": self.id,
                            "object": "chat.completion.chunk",
                            "model": self.model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": tc_idx,
                                        "function": {"arguments": partial}
                                    }]
                                },
                                "finish_reason": Value::Null
                            }]
                        });
                        push_chat_chunk(out, &chunk);
                    }
                    _ => {}
                }
            }
            "message_delta" => {
                if let Some(d) = payload.get("delta") {
                    self.finish_reason =
                        stop_reason_to_finish_reason(d.get("stop_reason").and_then(Value::as_str));
                }
                if let Some(u) = payload.get("usage") {
                    self.output_tokens = u
                        .get("output_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(self.output_tokens);
                }
            }
            "message_stop" => {
                let prompt_tok = self.input_tokens + self.cache_read + self.cache_write;
                let resolved_finish = if !self.block_to_tool_idx.is_empty()
                    && matches!(self.finish_reason, None | Some("stop"))
                {
                    "tool_calls"
                } else {
                    self.finish_reason.unwrap_or("stop")
                };
                let chunk = json!({
                    "id": self.id,
                    "object": "chat.completion.chunk",
                    "model": self.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": resolved_finish}],
                    "usage": {
                        "prompt_tokens": prompt_tok,
                        "completion_tokens": self.output_tokens,
                        "total_tokens": prompt_tok + self.output_tokens,
                        "prompt_tokens_details": {"cached_tokens": self.cache_read}
                    }
                });
                push_chat_chunk(out, &chunk);
                out.push_str("data: [DONE]\n\n");
            }
            _ => {}
        }
    }
}

/// Translate an Anthropic SSE stream into an OpenAI Chat Completions SSE stream.
pub fn anthropic_sse_to_openai_chat_sse(raw_sse: &str) -> String {
    let mut stream = AnthropicToOpenAIChatStream::default();
    stream.push_frame(raw_sse)
}

fn push_chat_chunk(out: &mut String, payload: &Value) {
    out.push_str("data: ");
    out.push_str(&serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string()));
    out.push_str("\n\n");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_name_codec_hashes_overlength_names_and_decodes_back() {
        let mut codec = OpenAIToolNameCodec::new(64);
        let long_name = format!("mcp__{}", "very_long_segment_".repeat(5));
        let wire = codec.encode(&long_name);
        assert!(wire.len() <= 64);
        assert_eq!(codec.decode(&wire), long_name);
        assert_eq!(codec.encode("read_file"), "read_file");
    }

    #[test]
    fn think_tag_parser_splits_across_chunk_boundaries() {
        let mut p = ThinkTagParser::default();
        let mut segs = Vec::new();
        segs.extend(p.push("Pre <thi"));
        segs.extend(p.push("nk>secret thought</thi"));
        segs.extend(p.push("nk> after"));
        segs.extend(p.flush());

        let mut thinking = String::new();
        let mut text = String::new();
        for s in segs {
            match s {
                ThinkSegment::Thinking(t) => thinking.push_str(&t),
                ThinkSegment::Text(t) => text.push_str(&t),
            }
        }
        assert_eq!(thinking, "secret thought");
        assert_eq!(text, "Pre  after");
    }

    #[test]
    fn converts_anthropic_request_with_hoisted_images_and_closes_tool_turn() {
        let req = json!({
            "model": "gpt-5",
            "system": "Be terse",
            "messages": [
                {"role": "assistant", "content": [{"type": "tool_use", "id": "tu_1", "name": "snap", "input": {"x": 1}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]}]}
            ]
        });
        let chat = anthropic_request_to_openai_chat(&req, ReasoningReplayMode::Disabled, None);
        let msgs = chat["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[2]["role"], "tool");
        assert_eq!(msgs[3]["role"], "user");
        // Hoisted image appears in the user turn after tool message
        let parts = msgs[3]["content"].as_array().unwrap();
        assert_eq!(parts[0]["text"], HOISTED_IMAGE_BOUNDARY_TEXT);
        assert_eq!(parts[1]["type"], "image_url");
    }

    #[test]
    fn stateful_chat_sse_stream_preserves_id_and_tool_indices() {
        let mut s = AnthropicToOpenAIChatStream::default();
        let f1 = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_42\",\"model\":\"claude-sonnet-5\",\"usage\":{\"input_tokens\":5}}}\n\n";
        let f2 = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_1\",\"name\":\"fn_a\"}}\n\n";
        let f3 = "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_2\",\"name\":\"fn_b\"}}\n\n";
        let f4 = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"k\\\":1}\"}}\n\n";
        let f5 = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":9}}\n\n";
        let f6 = "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";

        let _ = s.push_frame(f1);
        let _ = s.push_frame(f2);
        let _ = s.push_frame(f3);
        let d4 = s.push_frame(f4);
        assert!(d4.contains("\"id\":\"msg_42\""));
        assert!(d4.contains("\"index\":1"));
        let _ = s.push_frame(f5);
        let d6 = s.push_frame(f6);
        assert!(d6.contains("\"finish_reason\":\"tool_calls\""));
    }
}

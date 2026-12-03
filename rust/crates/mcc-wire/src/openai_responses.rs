//! OpenAI Responses API <-> Anthropic Messages protocol translation.
//!
//! Mirrors `core/openai_responses/{adapter,carrier,events,input,items,reasoning,stream,usage}.py`
//! and `core/openai_responses/streaming/{assembler,ledger}.py`.

use crate::anthropic::{
    HOISTED_IMAGE_BOUNDARY_TEXT, OPENAI_TOOL_NAME_MAX_LENGTH, OpenAIToolNameCodec,
    extract_system_text, extract_tool_result_text_and_images,
};
use crate::sse::{SseEvent, format_anthropic_sse, parse_sse_events};
use crate::tokens::count_text_tokens;
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

/// Prefix for Responses reasoning-carrier strings packed into thinking signatures.
pub const CARRIER_PREFIX: &str = "mcc:reasoning:v1:";

/// Maximum allowed carrier string length before rejecting as oversized.
pub const CARRIER_MAX_CHARS: usize = 32_768;

/// Resolved Responses API tool identity from an Anthropic tool name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponsesToolIdentity {
    pub kind: String,
    pub name: String,
    pub namespace: Option<String>,
}

fn sha1_hex8(bytes: &[u8]) -> String {
    let mut h0: u32 = 0x67452301;
    let mut h1: u32 = 0xEFCDAB89;
    let mut h2: u32 = 0x98BADCFE;
    let mut h3: u32 = 0x10325476;
    let mut h4: u32 = 0xC3D2E1F0;

    let bit_len = (bytes.len() as u64).wrapping_mul(8);
    let mut msg = bytes.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h0, h1, h2, h3, h4);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A827999),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDC),
                _ => (b ^ c ^ d, 0xCA62C1D6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }
    format!("{h0:08x}")
}

fn tool_name_part(value: &str) -> String {
    static INVALID_CHARS: OnceLock<Regex> = OnceLock::new();
    let re = INVALID_CHARS
        .get_or_init(|| Regex::new(r"[^A-Za-z0-9_-]+").expect("valid tool part regex"));
    let normalized = re.replace_all(value, "_");
    let trimmed = normalized.trim_matches('_');
    if trimmed.is_empty() {
        "tool".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Deterministic Anthropic tool name for a Responses tool identity (`core/openai_responses/tools.py`).
pub fn responses_tool_name_to_anthropic_name(name: &str, namespace: Option<&str>) -> String {
    let Some(ns) = namespace.filter(|s| !s.is_empty()) else {
        return name.to_string();
    };
    let combined = format!("{}__{}", tool_name_part(ns), tool_name_part(name));
    if combined.len() <= OPENAI_TOOL_NAME_MAX_LENGTH {
        return combined;
    }
    let digest = sha1_hex8(combined.as_bytes());
    let prefix_len = OPENAI_TOOL_NAME_MAX_LENGTH - digest.len() - 1;
    let prefix: String = combined.chars().take(prefix_len).collect();
    format!("{prefix}_{digest}")
}

fn custom_source(tool: &Value) -> &Value {
    tool.get("custom").filter(|v| v.is_object()).unwrap_or(tool)
}

/// Resolve original Responses `{kind, name, namespace}` from an Anthropic tool name.
pub fn responses_tool_identity_from_anthropic_name(
    tools: Option<&[Value]>,
    anthropic_name: &str,
) -> ResponsesToolIdentity {
    let Some(tool_list) = tools else {
        return ResponsesToolIdentity {
            kind: "function".to_string(),
            name: anthropic_name.to_string(),
            namespace: None,
        };
    };
    for tool in tool_list {
        let Some(tool_type) = tool.get("type").and_then(Value::as_str) else {
            continue;
        };
        if tool_type == "function" {
            let func = tool
                .get("function")
                .filter(|v| v.is_object())
                .unwrap_or(tool);
            if let Some(name) = func.get("name").and_then(Value::as_str)
                && responses_tool_name_to_anthropic_name(name, None) == anthropic_name
            {
                return ResponsesToolIdentity {
                    kind: "function".to_string(),
                    name: name.to_string(),
                    namespace: None,
                };
            }
            continue;
        }
        if tool_type == "custom" {
            let src = custom_source(tool);
            if let Some(name) = src.get("name").and_then(Value::as_str)
                && responses_tool_name_to_anthropic_name(name, None) == anthropic_name
            {
                return ResponsesToolIdentity {
                    kind: "custom".to_string(),
                    name: name.to_string(),
                    namespace: None,
                };
            }
            continue;
        }
        if tool_type != "namespace" {
            continue;
        }
        let Some(namespace) = tool.get("name").and_then(Value::as_str) else {
            continue;
        };
        let Some(nested_tools) = tool.get("tools").and_then(Value::as_array) else {
            continue;
        };
        for nested in nested_tools {
            let Some(nested_type) = nested.get("type").and_then(Value::as_str) else {
                continue;
            };
            if nested_type == "function" {
                let func = nested
                    .get("function")
                    .filter(|v| v.is_object())
                    .unwrap_or(nested);
                if let Some(name) = func.get("name").and_then(Value::as_str)
                    && responses_tool_name_to_anthropic_name(name, Some(namespace))
                        == anthropic_name
                {
                    return ResponsesToolIdentity {
                        kind: "function".to_string(),
                        name: name.to_string(),
                        namespace: Some(namespace.to_string()),
                    };
                }
            } else if nested_type == "custom" {
                let src = custom_source(nested);
                if let Some(name) = src.get("name").and_then(Value::as_str)
                    && responses_tool_name_to_anthropic_name(name, Some(namespace))
                        == anthropic_name
                {
                    return ResponsesToolIdentity {
                        kind: "custom".to_string(),
                        name: name.to_string(),
                        namespace: Some(namespace.to_string()),
                    };
                }
            }
        }
    }
    ResponsesToolIdentity {
        kind: "function".to_string(),
        name: anthropic_name.to_string(),
        namespace: None,
    }
}

fn custom_tool_input_text(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| other.to_string()),
    }
}

fn custom_tool_input_text_from_arguments(arguments: &str) -> String {
    if arguments.is_empty() {
        return String::new();
    }
    match serde_json::from_str::<Value>(arguments) {
        Ok(Value::Object(map)) => {
            if let Some(raw_input) = map.get("input") {
                match raw_input {
                    Value::String(s) => s.clone(),
                    Value::Null => {
                        if map.len() == 1 {
                            String::new()
                        } else {
                            serde_json::to_string(&map).unwrap_or_default()
                        }
                    }
                    other => custom_tool_input_text(Some(other)),
                }
            } else if map.is_empty() {
                String::new()
            } else {
                serde_json::to_string(&map).unwrap_or_default()
            }
        }
        Ok(other) => custom_tool_input_text(Some(&other)),
        Err(_) => arguments.to_string(),
    }
}

/// Encoded Responses reasoning replay carrier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReasoningCarrier {
    pub origin: String,
    pub item: Value,
}

/// Encode a `ReasoningCarrier` into `mcc:reasoning:v1:<base64url>` if within budget.
pub fn encode_reasoning_carrier(carrier: &ReasoningCarrier) -> Option<String> {
    let raw = serde_json::to_vec(carrier).ok()?;
    let encoded = format!("{CARRIER_PREFIX}{}", URL_SAFE_NO_PAD.encode(raw));
    if encoded.len() > CARRIER_MAX_CHARS {
        return None;
    }
    Some(encoded)
}

/// Decode a `mcc:reasoning:v1:<base64url>` signature carrier.
pub fn decode_reasoning_carrier(signature: &str) -> Option<ReasoningCarrier> {
    if signature.len() > CARRIER_MAX_CHARS {
        return None;
    }
    let b64 = signature.strip_prefix(CARRIER_PREFIX)?;
    let bytes = URL_SAFE_NO_PAD.decode(b64.as_bytes()).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// Usage ledger for OpenAI Responses API <-> Anthropic usage mapping.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponsesOutputLedger {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_input_tokens: u64,
    pub reasoning_tokens: u64,
    #[serde(skip)]
    cache_write_input_tokens: u64,
    #[serde(skip)]
    has_input_count: bool,
    #[serde(skip)]
    has_output_count: bool,
    #[serde(skip)]
    reasoning_tokens_estimate: u64,
}

impl ResponsesOutputLedger {
    pub fn record_responses_usage(&mut self, usage: &Value) {
        let total_in = usage
            .get("input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cached = usage
            .get("input_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .min(total_in);
        let out_tok = usage
            .get("output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let reasoning = usage
            .get("output_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .min(out_tok);
        self.cache_read_input_tokens = cached;
        self.input_tokens = total_in.saturating_sub(cached);
        self.output_tokens = out_tok;
        self.reasoning_tokens = reasoning;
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

    pub fn add_reasoning_text(&mut self, text: &str) {
        if !text.is_empty() {
            self.reasoning_tokens_estimate += count_text_tokens(text);
        }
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

    pub fn to_responses_usage(&self) -> Value {
        let total_in =
            self.input_tokens + self.cache_read_input_tokens + self.cache_write_input_tokens;
        let out_tok = self.output_tokens;
        let mut obj = Map::new();
        obj.insert("input_tokens".to_string(), json!(total_in));
        obj.insert("output_tokens".to_string(), json!(out_tok));
        obj.insert("total_tokens".to_string(), json!(total_in + out_tok));
        if self.cache_read_input_tokens > 0 {
            obj.insert(
                "input_tokens_details".to_string(),
                json!({"cached_tokens": self.cache_read_input_tokens}),
            );
        }
        let capped_reasoning = self
            .reasoning_tokens_estimate
            .max(self.reasoning_tokens)
            .min(out_tok);
        if capped_reasoning > 0 {
            obj.insert(
                "output_tokens_details".to_string(),
                json!({"reasoning_tokens": capped_reasoning}),
            );
        }
        Value::Object(obj)
    }
}

/// Convert an Anthropic Messages request into an OpenAI Responses API request body.
pub fn anthropic_request_to_openai_responses(req: &Value, target_model: Option<&str>) -> Value {
    let mut codec = OpenAIToolNameCodec::new(OPENAI_TOOL_NAME_MAX_LENGTH);
    anthropic_request_to_openai_responses_with_codec(req, target_model, &mut codec)
}

/// Convert an Anthropic Messages request into an OpenAI Responses API request body,
/// recording aliased tool names in caller-provided `codec`.
pub fn anthropic_request_to_openai_responses_with_codec(
    req: &Value,
    target_model: Option<&str>,
    codec: &mut OpenAIToolNameCodec,
) -> Value {
    let mut input_items: Vec<Value> = Vec::new();
    let mut active_tool_ids: HashSet<String> = HashSet::new();

    if let Some(messages) = req.get("messages").and_then(Value::as_array) {
        for msg in messages {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
            let content = msg.get("content");
            if role == "assistant" {
                convert_assistant_to_responses_items(
                    content,
                    codec,
                    &mut active_tool_ids,
                    &mut input_items,
                );
            } else {
                convert_user_to_responses_items(content, &mut active_tool_ids, &mut input_items);
            }
        }
    }

    let mut body = Map::new();
    let model = target_model
        .map(str::to_string)
        .or_else(|| req.get("model").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_default();
    body.insert("model".to_string(), json!(model));

    let instructions = extract_system_text(req.get("system"));
    if !instructions.is_empty() {
        body.insert("instructions".to_string(), json!(instructions));
    }
    body.insert("input".to_string(), Value::Array(input_items));

    if let Some(max_tokens) = req.get("max_tokens").and_then(Value::as_u64) {
        body.insert("max_output_tokens".to_string(), json!(max_tokens));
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
    if let Some(stream) = req.get("stream").and_then(Value::as_bool) {
        body.insert("stream".to_string(), json!(stream));
    }

    if let Some(thinking) = req.get("thinking")
        && thinking.get("type").and_then(Value::as_str) == Some("enabled")
    {
        let budget = thinking
            .get("budget_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(8192);
        let effort = if budget <= 2048 {
            "low"
        } else if budget <= 10240 {
            "medium"
        } else {
            "high"
        };
        body.insert(
            "reasoning".to_string(),
            json!({"effort": effort, "summary": "auto"}),
        );
    }

    if let Some(tools) = req.get("tools").and_then(Value::as_array)
        && !tools.is_empty()
    {
        let mapped: Vec<Value> = tools
            .iter()
            .filter_map(|t| {
                let name = t.get("name").and_then(Value::as_str)?;
                let wire_name = codec.encode(name);
                let mut obj = Map::new();
                obj.insert("type".to_string(), json!("function"));
                obj.insert("name".to_string(), json!(wire_name));
                if let Some(desc) = t.get("description").and_then(Value::as_str)
                    && !desc.is_empty()
                {
                    obj.insert("description".to_string(), json!(desc));
                }
                obj.insert(
                    "parameters".to_string(),
                    t.get("input_schema")
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                );
                Some(Value::Object(obj))
            })
            .collect();
        if !mapped.is_empty() {
            body.insert("tools".to_string(), Value::Array(mapped));
        }
    }

    if let Some(tc) = req.get("tool_choice")
        && let Some(t) = tc.get("type").and_then(Value::as_str)
    {
        let mapped = match t {
            "auto" => Some(json!("auto")),
            "any" => Some(json!("required")),
            "none" => Some(json!("none")),
            "tool" => tc
                .get("name")
                .and_then(Value::as_str)
                .map(|n| json!({"type": "function", "name": codec.encode(n)})),
            _ => None,
        };
        if let Some(m) = mapped {
            body.insert("tool_choice".to_string(), m);
        }
    }

    Value::Object(body)
}

fn convert_assistant_to_responses_items(
    content: Option<&Value>,
    codec: &mut OpenAIToolNameCodec,
    active_tool_ids: &mut HashSet<String>,
    items: &mut Vec<Value>,
) {
    active_tool_ids.clear();
    let Some(val) = content else {
        return;
    };
    if let Value::String(s) = val {
        if !s.is_empty() {
            items.push(json!({
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": s}]
            }));
        }
        return;
    }
    let Some(blocks) = val.as_array() else {
        return;
    };

    let mut msg_parts: Vec<Value> = Vec::new();
    for block in blocks {
        let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
        match btype {
            "thinking" => {
                if let Some(sig) = block.get("signature").and_then(Value::as_str)
                    && let Some(carrier) = decode_reasoning_carrier(sig)
                {
                    if !msg_parts.is_empty() {
                        items.push(json!({
                            "type": "message",
                            "role": "assistant",
                            "content": std::mem::take(&mut msg_parts)
                        }));
                    }
                    items.push(carrier.item);
                }
            }
            "text" => {
                if let Some(t) = block.get("text").and_then(Value::as_str)
                    && !t.is_empty()
                {
                    msg_parts.push(json!({"type": "output_text", "text": t}));
                }
            }
            "tool_use" => {
                if !msg_parts.is_empty() {
                    items.push(json!({
                        "type": "message",
                        "role": "assistant",
                        "content": std::mem::take(&mut msg_parts)
                    }));
                }
                let id = block.get("id").and_then(Value::as_str).unwrap_or("");
                let name = block.get("name").and_then(Value::as_str).unwrap_or("");
                let wire_name = codec.encode(name);
                let args = block
                    .get("input")
                    .map(|v| serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string()))
                    .unwrap_or_else(|| "{}".to_string());
                if !id.is_empty() {
                    active_tool_ids.insert(id.to_string());
                }
                items.push(json!({
                    "type": "function_call",
                    "call_id": id,
                    "name": wire_name,
                    "arguments": args,
                }));
            }
            _ => {}
        }
    }
    if !msg_parts.is_empty() {
        items.push(json!({
            "type": "message",
            "role": "assistant",
            "content": msg_parts
        }));
    }
}

fn convert_user_to_responses_items(
    content: Option<&Value>,
    active_tool_ids: &mut HashSet<String>,
    items: &mut Vec<Value>,
) {
    let Some(val) = content else {
        return;
    };
    if let Value::String(s) = val {
        items.push(json!({
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": s}]
        }));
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
                items.push(json!({
                    "type": "function_call_output",
                    "call_id": tid,
                    "output": txt,
                }));
                for img in imgs {
                    if let Some(url) = img
                        .get("image_url")
                        .and_then(|iu| iu.get("url"))
                        .and_then(Value::as_str)
                    {
                        hoisted_images.push(json!({"type": "input_image", "image_url": url}));
                    }
                }
            }
            "text" => {
                if let Some(t) = block.get("text").and_then(Value::as_str)
                    && !t.is_empty()
                {
                    user_parts.push(json!({"type": "input_text", "text": t}));
                }
            }
            "image" => {
                if let Some(src) = block.get("source") {
                    let stype = src.get("type").and_then(Value::as_str).unwrap_or("");
                    if stype == "base64" {
                        let media = src
                            .get("media_type")
                            .and_then(Value::as_str)
                            .unwrap_or("image/png");
                        let data = src.get("data").and_then(Value::as_str).unwrap_or("");
                        if !data.is_empty() {
                            user_parts.push(json!({
                                "type": "input_image",
                                "image_url": format!("data:{media};base64,{data}")
                            }));
                        }
                    } else if stype == "url"
                        && let Some(u) = src.get("url").and_then(Value::as_str)
                    {
                        user_parts.push(json!({"type": "input_image", "image_url": u}));
                    }
                }
            }
            _ => {}
        }
    }

    if !hoisted_images.is_empty() {
        user_parts.push(json!({"type": "input_text", "text": HOISTED_IMAGE_BOUNDARY_TEXT}));
        user_parts.extend(hoisted_images);
    }

    if !user_parts.is_empty() {
        items.push(json!({
            "type": "message",
            "role": "user",
            "content": user_parts
        }));
    }
}

#[derive(Debug, Default)]
struct PendingResponsesReasoning {
    text: Option<String>,
    items: Vec<Value>,
}

impl PendingResponsesReasoning {
    fn is_empty(&self) -> bool {
        self.text.is_none() && self.items.is_empty()
    }
}

fn combine_reasoning_strings(left: Option<String>, right: Option<String>) -> Option<String> {
    match (left, right) {
        (None, r) => r,
        (l, None) => l,
        (Some(l), Some(r)) => {
            if l.is_empty() {
                Some(r)
            } else if r.is_empty() {
                Some(l)
            } else {
                Some(format!("{l}\n\n{r}"))
            }
        }
    }
}

fn reasoning_text_from_item(item: &Value) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(summary) = item.get("summary").and_then(Value::as_array) {
        for s in summary {
            if let Some(t) = s.get("text").and_then(Value::as_str)
                && !t.is_empty()
            {
                parts.push(t.to_string());
            }
        }
    }
    if parts.is_empty()
        && let Some(content) = item.get("content").and_then(Value::as_array)
    {
        for c in content {
            if let Some(t) = c.get("text").and_then(Value::as_str)
                && !t.is_empty()
            {
                parts.push(t.to_string());
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n\n"))
    }
}

fn call_id_from_item(item: &Value) -> String {
    item.get("call_id")
        .or_else(|| item.get("id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("toolu_1")
        .to_string()
}

fn is_assistant_tool_use_only(msg: &Value) -> bool {
    msg.get("role").and_then(Value::as_str) == Some("assistant")
        && msg
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                !arr.is_empty()
                    && arr
                        .iter()
                        .all(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
            })
}

fn is_user_tool_result_only(msg: &Value) -> bool {
    msg.get("role").and_then(Value::as_str) == Some("user")
        && msg
            .get("content")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                !arr.is_empty()
                    && arr
                        .iter()
                        .all(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
            })
}

fn merge_message_reasoning(msg: &mut Value, pending: &PendingResponsesReasoning) {
    let Some(obj) = msg.as_object_mut() else {
        return;
    };
    if let Some(text) = &pending.text {
        let existing = obj
            .get("reasoning_content")
            .and_then(Value::as_str)
            .map(str::to_string);
        if let Some(merged) = combine_reasoning_strings(existing, Some(text.clone())) {
            obj.insert("reasoning_content".to_string(), json!(merged));
        }
    }
    if !pending.items.is_empty() {
        let mut combined = obj
            .get("encrypted_reasoning")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        combined.extend(pending.items.iter().cloned());
        obj.insert("encrypted_reasoning".to_string(), Value::Array(combined));
    }
}

fn flush_pending_reasoning_as_assistant(
    messages: &mut Vec<Value>,
    pending: PendingResponsesReasoning,
) {
    if pending.is_empty() {
        return;
    }
    let mut obj = Map::new();
    obj.insert("role".to_string(), json!("assistant"));
    obj.insert("content".to_string(), json!(""));
    if let Some(text) = pending.text {
        obj.insert("reasoning_content".to_string(), json!(text));
    }
    if !pending.items.is_empty() {
        obj.insert(
            "encrypted_reasoning".to_string(),
            Value::Array(pending.items),
        );
    }
    messages.push(Value::Object(obj));
}

fn flush_pending_reasoning_before_tool_output(
    messages: &mut Vec<Value>,
    pending: PendingResponsesReasoning,
) {
    if pending.is_empty() {
        return;
    }
    if let Some(last) = messages.last_mut()
        && is_assistant_tool_use_only(last)
    {
        merge_message_reasoning(last, &pending);
        return;
    }
    flush_pending_reasoning_as_assistant(messages, pending);
}

fn append_tool_use_message(
    messages: &mut Vec<Value>,
    tool_use: Value,
    pending: PendingResponsesReasoning,
) {
    if !matches!(messages.last(), Some(m) if is_assistant_tool_use_only(m)) {
        messages.push(json!({"role": "assistant", "content": []}));
    }
    if let Some(last) = messages.last_mut() {
        merge_message_reasoning(last, &pending);
        if let Some(arr) = last.get_mut("content").and_then(Value::as_array_mut) {
            arr.push(tool_use);
        }
    }
}

fn append_tool_result_message(messages: &mut Vec<Value>, tool_result: Value) {
    if !matches!(messages.last(), Some(m) if is_user_tool_result_only(m)) {
        messages.push(json!({"role": "user", "content": []}));
    }
    if let Some(last) = messages.last_mut()
        && let Some(arr) = last.get_mut("content").and_then(Value::as_array_mut)
    {
        arr.push(tool_result);
    }
}

fn convert_input_file_block(
    part: &Value,
    strict: bool,
) -> Result<Option<Value>, crate::openai_chat::ChatConversionError> {
    use crate::openai_chat::{ChatConversionError, is_http_url, parse_pdf_data_url};
    let file_data = part.get("file_data").and_then(Value::as_str).unwrap_or("");
    let file_url = part.get("file_url").and_then(Value::as_str).unwrap_or("");
    let source = if !file_data.is_empty() {
        let (media_type, data) = parse_pdf_data_url(file_data, "input_file.file_data")?;
        json!({"type": "base64", "media_type": media_type, "data": data})
    } else if !file_url.is_empty() {
        if !is_http_url(file_url) {
            if strict {
                return Err(ChatConversionError::bad_request(
                    "input_file.file_url must be an http(s) URL.",
                    Some("input"),
                ));
            }
            return Ok(None);
        }
        json!({"type": "url", "url": file_url})
    } else {
        let file_id = part.get("file_id").and_then(Value::as_str).unwrap_or("");
        if strict {
            if !file_id.is_empty() {
                return Err(ChatConversionError::bad_request(
                    format!(
                        "input_file file_id {file_id:?} is not supported: MCC has no Files API to read it from. Send the file inline as file_data (a base64 PDF data URL) or an http(s) file_url."
                    ),
                    Some("input"),
                ));
            }
            return Err(ChatConversionError::bad_request(
                "input_file needs file_data (a base64 PDF data URL) or an http(s) file_url.",
                Some("input"),
            ));
        }
        return Ok(None);
    };
    let mut block = Map::new();
    block.insert("type".to_string(), json!("document"));
    block.insert("source".to_string(), source);
    if let Some(filename) = part.get("filename").and_then(Value::as_str) {
        let trimmed = filename.trim();
        if !trimmed.is_empty() {
            block.insert("title".to_string(), json!(trimmed));
        }
    }
    Ok(Some(Value::Object(block)))
}

fn convert_input_image_block(
    part: &Value,
    strict: bool,
) -> Result<Option<Value>, crate::openai_chat::ChatConversionError> {
    use crate::openai_chat::{ChatConversionError, is_http_url};
    let iu = part.get("image_url");
    let detail = iu
        .and_then(|v| v.get("detail"))
        .or_else(|| part.get("detail"))
        .and_then(Value::as_str);
    let url = iu
        .and_then(|v| v.get("url").or(Some(v)))
        .and_then(Value::as_str)
        .unwrap_or("");
    if url.is_empty() {
        let file_id = part.get("file_id").and_then(Value::as_str).unwrap_or("");
        if strict {
            if !file_id.is_empty() {
                return Err(ChatConversionError::bad_request(
                    format!(
                        "input_image file_id {file_id:?} is not supported: MCC has no Files API to read it from. Send the image inline as image_url (a base64 data URL or an http(s) URL)."
                    ),
                    Some("input"),
                ));
            }
            return Err(ChatConversionError::bad_request(
                "input_image needs image_url: a base64 data URL or an http(s) URL.",
                Some("input"),
            ));
        }
        return Ok(None);
    }
    let mut block = if let Some(rest) = url.strip_prefix("data:") {
        let Some((meta, data)) = rest.split_once(";base64,") else {
            if strict {
                return Err(ChatConversionError::bad_request(
                    "Only base64 data URLs are supported for input_image",
                    Some("input"),
                ));
            }
            return Ok(None);
        };
        let media = if meta.is_empty() { "image/png" } else { meta };
        json!({"type": "image", "source": {"type": "base64", "media_type": media, "data": data}})
    } else if is_http_url(url) {
        json!({"type": "image", "source": {"type": "url", "url": url}})
    } else {
        if strict {
            return Err(ChatConversionError::bad_request(
                "input_image.image_url must be a base64 data URL or an http(s) URL.",
                Some("input"),
            ));
        }
        return Ok(None);
    };
    if let Some(d) = detail
        && (d == "low" || d == "high")
        && let Some(obj) = block.as_object_mut()
    {
        obj.insert("detail".to_string(), json!(d));
    }
    Ok(Some(block))
}

fn convert_responses_output_value(
    output: Option<&Value>,
    strict: bool,
) -> Result<Value, crate::openai_chat::ChatConversionError> {
    match output {
        None | Some(Value::Null) => Ok(json!("")),
        Some(Value::String(s)) => Ok(json!(s)),
        Some(Value::Array(items)) => {
            let mut blocks = Vec::new();
            let mut has_media = false;
            for item in items {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        blocks.push(json!({"type": "text", "text": s}));
                    }
                    continue;
                }
                if item.is_object() {
                    let ptype = item.get("type").and_then(Value::as_str).unwrap_or("");
                    if ptype == "input_image" {
                        if let Some(img) = convert_input_image_block(item, strict)? {
                            blocks.push(img);
                            has_media = true;
                        }
                        continue;
                    }
                    if ptype == "input_file" {
                        if let Some(doc) = convert_input_file_block(item, strict)? {
                            blocks.push(doc);
                            has_media = true;
                        }
                        continue;
                    }
                    if let Some(t) = item.get("text").and_then(Value::as_str) {
                        if !t.is_empty() {
                            blocks.push(json!({"type": "text", "text": t}));
                        }
                        continue;
                    }
                    if matches!(ptype, "input_text" | "output_text" | "text") {
                        let t = extract_part_text(item);
                        if !t.is_empty() {
                            blocks.push(json!({"type": "text", "text": t}));
                        }
                        continue;
                    }
                    blocks.push(json!({"type": "text", "text": item.to_string()}));
                    continue;
                }
                let txt = item.to_string();
                if !txt.is_empty() {
                    blocks.push(json!({"type": "text", "text": txt}));
                }
            }
            if !has_media {
                let joined = blocks
                    .iter()
                    .filter_map(|b| b.get("text").and_then(Value::as_str))
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                Ok(json!(joined))
            } else {
                Ok(Value::Array(blocks))
            }
        }
        Some(Value::Object(_)) => Ok(json!(output.map(Value::to_string).unwrap_or_default())),
        Some(other) => Ok(json!(other.to_string())),
    }
}

fn parse_responses_text_format(
    text: Option<&Value>,
) -> Result<(Option<Value>, Option<Value>), crate::openai_chat::ChatConversionError> {
    use crate::openai_chat::ChatConversionError;
    let Some(text_val) = text else {
        return Ok((None, None));
    };
    if text_val.is_null() {
        return Ok((None, None));
    }
    let Some(text_obj) = text_val.as_object() else {
        return Err(ChatConversionError::bad_request(
            "Responses text must be an object",
            Some("text"),
        ));
    };
    let Some(fmt) = text_obj.get("format") else {
        return Ok((None, None));
    };
    if fmt.is_null() {
        return Ok((None, None));
    }
    let Some(fmt_obj) = fmt.as_object() else {
        return Err(ChatConversionError::bad_request(
            "text.format must be an object",
            Some("text.format"),
        ));
    };
    let fmt_type = fmt_obj.get("type").and_then(Value::as_str).unwrap_or("");
    match fmt_type {
        "text" => Ok((Some(json!({"type": "text"})), None)),
        "json_object" => Ok((Some(json!({"type": "json_object"})), None)),
        "json_schema" => {
            let Some(schema) = fmt_obj.get("schema").and_then(Value::as_object) else {
                return Err(ChatConversionError::bad_request(
                    "text.format.schema must be an object",
                    Some("text.format"),
                ));
            };
            let schema_val = Value::Object(schema.clone());
            let mut spec = Map::new();
            spec.insert("type".to_string(), json!("json_schema"));
            spec.insert("schema".to_string(), schema_val.clone());
            if let Some(name) = fmt_obj.get("name").and_then(Value::as_str)
                && !name.is_empty()
            {
                spec.insert("name".to_string(), json!(name));
            }
            if let Some(strict) = fmt_obj.get("strict").and_then(Value::as_bool) {
                spec.insert("strict".to_string(), json!(strict));
            }
            if let Some(desc) = fmt_obj.get("description").and_then(Value::as_str)
                && !desc.is_empty()
            {
                spec.insert("description".to_string(), json!(desc));
            }
            Ok((
                Some(Value::Object(spec)),
                Some(json!({"type": "json_schema", "schema": schema_val})),
            ))
        }
        other => Err(ChatConversionError::bad_request(
            format!(
                "Unsupported text.format type: {other:?}. MCC accepts text, json_object and json_schema."
            ),
            Some("text.format"),
        )),
    }
}

fn custom_tool_description(source: &Value) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(desc) = source.get("description").and_then(Value::as_str)
        && !desc.is_empty()
    {
        parts.push(desc.to_string());
    }
    if let Some(fmt) = source.get("format").filter(|v| v.is_object()) {
        match fmt.get("type").and_then(Value::as_str) {
            Some("text") => {
                parts.push("Custom tool input format: unconstrained text.".to_string());
            }
            Some("grammar") => {
                let syntax = fmt.get("syntax").and_then(Value::as_str);
                let def = fmt.get("definition").and_then(Value::as_str);
                let mut guidance = "Custom tool input format: grammar".to_string();
                if let Some(s) = syntax
                    && !s.is_empty()
                {
                    guidance = format!("{guidance} ({s})");
                }
                if let Some(d) = def
                    && !d.is_empty()
                {
                    guidance = format!("{guidance}: {d}");
                } else {
                    guidance.push('.');
                }
                parts.push(guidance);
            }
            Some(other) if !other.is_empty() => {
                parts.push(format!("Custom tool input format: {other}."));
            }
            _ => {
                parts.push(format!("Custom tool input format: {fmt}"));
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n\n"))
    }
}

fn convert_single_responses_function_tool(tool: &Value, namespace: Option<&str>) -> Option<Value> {
    let source = tool
        .get("function")
        .filter(|v| v.is_object())
        .unwrap_or(tool);
    let name = source.get("name").and_then(Value::as_str)?;
    if name.is_empty() {
        return None;
    }
    let mut obj = Map::new();
    obj.insert(
        "name".to_string(),
        json!(responses_tool_name_to_anthropic_name(name, namespace)),
    );
    obj.insert(
        "input_schema".to_string(),
        source
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
    );
    if let Some(desc) = source.get("description").and_then(Value::as_str)
        && !desc.is_empty()
    {
        obj.insert("description".to_string(), json!(desc));
    }
    if let Some(strict) = source.get("strict").and_then(Value::as_bool) {
        obj.insert("strict".to_string(), json!(strict));
    }
    Some(Value::Object(obj))
}

fn convert_single_responses_custom_tool(tool: &Value, namespace: Option<&str>) -> Option<Value> {
    let source = custom_source(tool);
    let name = source.get("name").and_then(Value::as_str)?;
    if name.is_empty() {
        return None;
    }
    let mut obj = Map::new();
    obj.insert(
        "name".to_string(),
        json!(responses_tool_name_to_anthropic_name(name, namespace)),
    );
    obj.insert(
        "input_schema".to_string(),
        json!({
            "type": "object",
            "properties": {
                "input": {
                    "type": "string",
                    "description": "Free-form input for the custom tool."
                }
            },
            "required": ["input"]
        }),
    );
    if let Some(desc) = custom_tool_description(source) {
        obj.insert("description".to_string(), json!(desc));
    }
    Some(Value::Object(obj))
}

fn convert_responses_tools(tools: Option<&Value>) -> Vec<Value> {
    let Some(arr) = tools.and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for t in arr {
        match t.get("type").and_then(Value::as_str).unwrap_or("") {
            "function" => {
                if let Some(c) = convert_single_responses_function_tool(t, None) {
                    out.push(c);
                }
            }
            "custom" => {
                if let Some(c) = convert_single_responses_custom_tool(t, None) {
                    out.push(c);
                }
            }
            "namespace" => {
                let Some(ns) = t
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                if let Some(nested) = t.get("tools").and_then(Value::as_array) {
                    for nt in nested {
                        match nt.get("type").and_then(Value::as_str).unwrap_or("") {
                            "function" => {
                                if let Some(c) =
                                    convert_single_responses_function_tool(nt, Some(ns))
                                {
                                    out.push(c);
                                }
                            }
                            "custom" => {
                                if let Some(c) = convert_single_responses_custom_tool(nt, Some(ns))
                                {
                                    out.push(c);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn has_responses_tool_history(messages: &[Value]) -> bool {
    messages.iter().any(|m| {
        m.get("content")
            .and_then(Value::as_array)
            .is_some_and(|blocks| {
                blocks.iter().any(|b| {
                    matches!(
                        b.get("type").and_then(Value::as_str),
                        Some("tool_use" | "tool_result")
                    )
                })
            })
    })
}

fn synthesize_missing_responses_history_tools(
    messages: &[Value],
    existing: Vec<Value>,
) -> Vec<Value> {
    let mut tools = existing;
    let mut seen: HashSet<String> = tools
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str).map(str::to_string))
        .collect();
    for msg in messages {
        if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
            for b in blocks {
                if b.get("type").and_then(Value::as_str) == Some("tool_use")
                    && let Some(name) = b.get("name").and_then(Value::as_str)
                    && !name.is_empty()
                    && seen.insert(name.to_string())
                {
                    tools.push(json!({
                        "name": name,
                        "input_schema": {"type": "object", "properties": {}}
                    }));
                }
            }
        }
    }
    tools
}

fn convert_responses_tool_choice(
    raw: Option<&Value>,
    parallel_tool_calls: Option<bool>,
) -> Option<Value> {
    let base = match raw {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => match s.as_str() {
            "auto" | "none" => None,
            "required" => Some(json!({"type": "any"})),
            _ => None,
        },
        Some(Value::Object(map)) => match map.get("type").and_then(Value::as_str) {
            Some("none") => None,
            Some("required") => Some(json!({"type": "any"})),
            Some("auto") => Some(Value::Object(map.clone())),
            Some("any") => Some(Value::Object(map.clone())),
            Some("function") => {
                let ns = map.get("namespace").and_then(Value::as_str);
                map.get("name").and_then(Value::as_str).map(|n| {
                    json!({
                        "type": "tool",
                        "name": responses_tool_name_to_anthropic_name(n, ns)
                    })
                })
            }
            Some("custom") => {
                let v = Value::Object(map.clone());
                let src = custom_source(&v);
                let ns = src
                    .get("namespace")
                    .or_else(|| map.get("namespace"))
                    .and_then(Value::as_str);
                src.get("name").and_then(Value::as_str).map(|n| {
                    json!({
                        "type": "tool",
                        "name": responses_tool_name_to_anthropic_name(n, ns)
                    })
                })
            }
            Some("tool") => {
                let ns = map.get("namespace").and_then(Value::as_str);
                if let Some(n) = map.get("name").and_then(Value::as_str)
                    && !n.is_empty()
                {
                    Some(json!({
                        "type": "tool",
                        "name": responses_tool_name_to_anthropic_name(n, ns)
                    }))
                } else {
                    Some(Value::Object(map.clone()))
                }
            }
            Some(
                "web_search"
                | "web_search_2025_08_26"
                | "web_search_preview"
                | "web_search_preview_2025_03_11",
            ) => Some(json!({"type": "web_search"})),
            Some("image_generation") => Some(json!({"type": "image_generation"})),
            _ => None,
        },
        _ => None,
    };

    let forbids = raw == Some(&json!("none"))
        || raw.and_then(|v| v.get("type")).and_then(Value::as_str) == Some("none");
    if parallel_tool_calls == Some(false) && !forbids {
        let mut choice = match base {
            Some(Value::Object(m)) => m,
            _ => {
                let mut m = Map::new();
                m.insert("type".to_string(), json!("auto"));
                m
            }
        };
        choice.insert("disable_parallel_tool_use".to_string(), json!(true));
        return Some(Value::Object(choice));
    }
    base
}

fn build_responses_envelope(
    req: &Value,
    quarantined_ids: &HashSet<String>,
    dropped_orphan_ids: &HashSet<String>,
) -> Value {
    let mut env_input = Vec::new();
    match req.get("input") {
        Some(Value::String(s)) => {
            env_input.push(json!({
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": s}]
            }));
        }
        Some(Value::Array(items)) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    env_input.push(json!({
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": s}]
                    }));
                    continue;
                }
                let Some(map) = item.as_object() else {
                    continue;
                };
                let itype = map.get("type").and_then(Value::as_str);
                if matches!(itype, Some("input_text" | "output_text" | "text")) {
                    env_input.push(json!({
                        "type": "message",
                        "role": "user",
                        "content": [item.clone()]
                    }));
                    continue;
                }
                if matches!(itype, Some("function_call" | "function_call_output")) {
                    let cid = map
                        .get("call_id")
                        .or_else(|| map.get("id"))
                        .and_then(Value::as_str);
                    if let Some(cid) = cid
                        && quarantined_ids.contains(cid)
                    {
                        continue;
                    }
                }
                if matches!(
                    itype,
                    Some(
                        "function_call_output"
                            | "custom_tool_call_output"
                            | "local_shell_call_output"
                    )
                ) {
                    let cid = map
                        .get("call_id")
                        .or_else(|| map.get("id"))
                        .and_then(Value::as_str);
                    if let Some(cid) = cid
                        && dropped_orphan_ids.contains(cid)
                    {
                        continue;
                    }
                }
                let mut copied = map.clone();
                if (itype.is_none() || copied.contains_key("role")) && !copied.contains_key("type")
                {
                    copied.insert("type".to_string(), json!("message"));
                }
                env_input.push(Value::Object(copied));
            }
        }
        _ => {}
    }

    let mut env = Map::new();
    env.insert("input".to_string(), Value::Array(env_input));
    for key in [
        "instructions",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "text",
        "reasoning",
        "service_tier",
        "truncation",
        "include",
        "prompt_cache_key",
        "client_metadata",
    ] {
        if let Some(val) = req.get(key)
            && !val.is_null()
        {
            env.insert(key.to_string(), val.clone());
        }
    }
    Value::Object(env)
}

fn convert_responses_request_impl(
    req: &Value,
    strict: bool,
) -> Result<Value, crate::openai_chat::ChatConversionError> {
    use crate::openai_chat::ChatConversionError;

    let mut out_messages: Vec<Value> = Vec::new();
    let mut system_parts: Vec<String> = Vec::new();
    if let Some(inst) = req.get("instructions").and_then(Value::as_str)
        && !inst.is_empty()
    {
        system_parts.push(inst.to_string());
    }

    let has_previous_response_id = req
        .get("previous_response_id")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty());
    let mut pending = PendingResponsesReasoning::default();
    let mut quarantined_function_call_ids: HashSet<String> = HashSet::new();
    let mut emitted_call_ids: HashSet<String> = HashSet::new();
    let mut dropped_orphan_call_ids: HashSet<String> = HashSet::new();

    match req.get("input") {
        Some(Value::String(s)) => {
            out_messages.push(json!({"role": "user", "content": s}));
        }
        Some(Value::Array(items)) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    flush_pending_reasoning_as_assistant(
                        &mut out_messages,
                        std::mem::take(&mut pending),
                    );
                    out_messages.push(json!({"role": "user", "content": s}));
                    continue;
                }
                if !item.is_object() {
                    if strict {
                        return Err(ChatConversionError::bad_request(
                            "Unsupported Responses input item",
                            Some("input"),
                        ));
                    }
                    continue;
                }
                let explicit_type = item.get("type").and_then(Value::as_str);
                let has_role = item.get("role").and_then(Value::as_str).is_some();
                let itype = if explicit_type.is_none()
                    || (explicit_type != Some("reasoning")
                        && explicit_type != Some("message")
                        && has_role
                        && explicit_type.is_none())
                {
                    "message"
                } else {
                    explicit_type.unwrap_or("message")
                };
                match itype {
                    "message" => {
                        let role = item.get("role").and_then(Value::as_str).unwrap_or("user");
                        let normalized_role = if role == "developer" { "system" } else { role };
                        if normalized_role == "system" {
                            let txt = extract_responses_message_text(item.get("content"));
                            if !txt.is_empty() {
                                system_parts.push(txt);
                            }
                            continue;
                        }
                        if normalized_role != "assistant" && normalized_role != "user" {
                            if strict {
                                return Err(ChatConversionError::bad_request(
                                    format!("Unsupported Responses message role: {role:?}"),
                                    Some("input"),
                                ));
                            }
                            continue;
                        }
                        let cur_pending = std::mem::take(&mut pending);
                        let blocks = convert_responses_message_content(
                            item.get("content"),
                            normalized_role == "user",
                            strict,
                        )?;
                        let mut msg = Map::new();
                        msg.insert("role".to_string(), json!(normalized_role));
                        msg.insert("content".to_string(), blocks);
                        if normalized_role == "assistant" {
                            let mut val = Value::Object(msg);
                            if !cur_pending.is_empty() {
                                merge_message_reasoning(&mut val, &cur_pending);
                            }
                            out_messages.push(val);
                        } else {
                            flush_pending_reasoning_as_assistant(&mut out_messages, cur_pending);
                            out_messages.push(Value::Object(msg));
                        }
                    }
                    "reasoning" => {
                        let rtxt = reasoning_text_from_item(item);
                        pending.text = combine_reasoning_strings(pending.text.take(), rtxt);
                        if item
                            .get("encrypted_content")
                            .and_then(Value::as_str)
                            .is_some_and(|s| !s.is_empty())
                        {
                            pending.items.push(item.clone());
                        }
                    }
                    "function_call" | "custom_tool_call" => {
                        let cid = call_id_from_item(item);
                        let raw_name = item.get("name").and_then(Value::as_str).unwrap_or("");
                        let ns = item.get("namespace").and_then(Value::as_str);
                        let tool_name = responses_tool_name_to_anthropic_name(raw_name, ns);
                        let tool_input = if itype == "custom_tool_call" {
                            json!({"input": custom_tool_input_text(item.get("input"))})
                        } else {
                            let raw_args = item
                                .get("arguments")
                                .and_then(Value::as_str)
                                .unwrap_or("{}");
                            match serde_json::from_str::<Value>(raw_args) {
                                Ok(v) if v.is_object() => v,
                                Ok(_) | Err(_) if raw_args.trim().is_empty() => json!({}),
                                _ => {
                                    quarantined_function_call_ids.insert(cid);
                                    continue;
                                }
                            }
                        };
                        emitted_call_ids.insert(cid.clone());
                        append_tool_use_message(
                            &mut out_messages,
                            json!({
                                "type": "tool_use",
                                "id": cid,
                                "name": tool_name,
                                "input": tool_input,
                            }),
                            std::mem::take(&mut pending),
                        );
                    }
                    "local_shell_call" => {
                        let cid = call_id_from_item(item);
                        let tool_input = match item.get("action") {
                            Some(Value::Object(m)) => Value::Object(m.clone()),
                            Some(other) if !other.is_null() => json!({"action": other}),
                            _ => json!({}),
                        };
                        emitted_call_ids.insert(cid.clone());
                        append_tool_use_message(
                            &mut out_messages,
                            json!({
                                "type": "tool_use",
                                "id": cid,
                                "name": "local_shell",
                                "input": tool_input,
                            }),
                            std::mem::take(&mut pending),
                        );
                    }
                    "function_call_output"
                    | "custom_tool_call_output"
                    | "local_shell_call_output" => {
                        let cid = call_id_from_item(item);
                        if itype == "function_call_output"
                            && quarantined_function_call_ids.contains(&cid)
                        {
                            continue;
                        }
                        if !has_previous_response_id && !emitted_call_ids.contains(&cid) {
                            dropped_orphan_call_ids.insert(cid);
                            continue;
                        }
                        flush_pending_reasoning_before_tool_output(
                            &mut out_messages,
                            std::mem::take(&mut pending),
                        );
                        let output_content =
                            convert_responses_output_value(item.get("output"), strict)?;
                        append_tool_result_message(
                            &mut out_messages,
                            json!({
                                "type": "tool_result",
                                "tool_use_id": cid,
                                "content": output_content,
                            }),
                        );
                    }
                    "web_search_call" => {
                        let action_summary = item
                            .get("action")
                            .and_then(Value::as_object)
                            .map(|a| {
                                let atype =
                                    a.get("type").and_then(Value::as_str).unwrap_or("search");
                                let target = a
                                    .get("query")
                                    .or_else(|| a.get("url"))
                                    .or_else(|| a.get("pattern"))
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                format!("{atype}: {target}").trim().to_string()
                            })
                            .unwrap_or_default();
                        let note = if action_summary.is_empty() {
                            "[Prior web_search_call]".to_string()
                        } else {
                            format!("[Prior web_search_call: {action_summary}]")
                        };
                        let cur_pending = std::mem::take(&mut pending);
                        let mut val = json!({"role": "assistant", "content": note});
                        if !cur_pending.is_empty() {
                            merge_message_reasoning(&mut val, &cur_pending);
                        }
                        out_messages.push(val);
                    }
                    "image_generation_call" => {
                        let summary = item
                            .get("revised_prompt")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .unwrap_or("");
                        let note = if summary.is_empty() {
                            "[Prior image_generation_call]".to_string()
                        } else {
                            format!("[Prior image_generation_call: {summary}]")
                        };
                        let cur_pending = std::mem::take(&mut pending);
                        let mut val = json!({"role": "assistant", "content": note});
                        if !cur_pending.is_empty() {
                            merge_message_reasoning(&mut val, &cur_pending);
                        }
                        out_messages.push(val);
                    }
                    "compaction" => {
                        flush_pending_reasoning_as_assistant(
                            &mut out_messages,
                            std::mem::take(&mut pending),
                        );
                        let summary = item
                            .get("summary")
                            .or_else(|| item.get("text"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .unwrap_or("[Prior context compacted]");
                        out_messages.push(json!({"role": "assistant", "content": summary}));
                    }
                    "input_text" | "output_text" | "text" => {
                        flush_pending_reasoning_as_assistant(
                            &mut out_messages,
                            std::mem::take(&mut pending),
                        );
                        out_messages
                            .push(json!({"role": "user", "content": extract_part_text(item)}));
                    }
                    "additional_tools" | "configuration_update" => {}
                    other => {
                        if strict {
                            return Err(ChatConversionError::bad_request(
                                format!("Unsupported Responses input item type: {other:?}"),
                                Some("input"),
                            ));
                        }
                    }
                }
            }
        }
        _ => {}
    }

    flush_pending_reasoning_as_assistant(&mut out_messages, pending);

    if strict && out_messages.is_empty() {
        return Err(ChatConversionError::bad_request(
            "Responses request input must contain a message",
            Some("input"),
        ));
    }

    let model = req.get("model").and_then(Value::as_str).unwrap_or("");
    if strict && model.is_empty() {
        return Err(ChatConversionError::bad_request(
            "Responses field model must be a non-empty string",
            Some("model"),
        ));
    }

    let mut body = Map::new();
    if !model.is_empty() {
        body.insert("model".to_string(), json!(model));
    }
    if !system_parts.is_empty() {
        body.insert("system".to_string(), json!(system_parts.join("\n\n")));
    }
    body.insert("messages".to_string(), Value::Array(out_messages.clone()));
    if let Some(max_tok) = req.get("max_output_tokens").and_then(Value::as_u64) {
        body.insert("max_tokens".to_string(), json!(max_tok));
    } else if !strict {
        body.insert("max_tokens".to_string(), json!(4096));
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
    if let Some(stream) = req.get("stream").and_then(Value::as_bool) {
        body.insert("stream".to_string(), json!(stream));
    }
    if let Some(meta) = req.get("metadata")
        && !meta.is_null()
    {
        body.insert("metadata".to_string(), meta.clone());
    }

    let mut output_config = Map::new();
    if let Some(effort) = req
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(Value::as_str)
        && !effort.is_empty()
    {
        output_config.insert("effort".to_string(), json!(effort));
    }
    let (structured_spec, output_fmt) = parse_responses_text_format(req.get("text"))?;
    if let Some(spec) = structured_spec {
        body.insert("structured_output_spec".to_string(), spec);
    }
    if let Some(fmt) = output_fmt {
        output_config.insert("format".to_string(), fmt);
    }
    if !output_config.is_empty() {
        body.insert("output_config".to_string(), Value::Object(output_config));
    }

    let converted_tools = convert_responses_tools(req.get("tools"));
    let raw_tool_choice = req.get("tool_choice");
    let forbids_tools = raw_tool_choice == Some(&json!("none"))
        || raw_tool_choice
            .and_then(|v| v.get("type"))
            .and_then(Value::as_str)
            == Some("none");
    let history_has_tools = has_responses_tool_history(&out_messages);
    if forbids_tools && history_has_tools {
        let synth = synthesize_missing_responses_history_tools(&out_messages, converted_tools);
        if !synth.is_empty() {
            body.insert("tools".to_string(), Value::Array(synth));
        }
        body.insert("tool_choice".to_string(), json!({"type": "none"}));
    } else if !forbids_tools {
        let has_tools = !converted_tools.is_empty();
        if has_tools {
            body.insert("tools".to_string(), Value::Array(converted_tools));
        }
        let parallel = if has_tools {
            req.get("parallel_tool_calls").and_then(Value::as_bool)
        } else {
            None
        };
        if let Some(tc) = convert_responses_tool_choice(raw_tool_choice, parallel) {
            body.insert("tool_choice".to_string(), tc);
        }
    }

    body.insert(
        "responses_envelope".to_string(),
        build_responses_envelope(
            req,
            &quarantined_function_call_ids,
            &dropped_orphan_call_ids,
        ),
    );

    Ok(Value::Object(body))
}

/// Convert an OpenAI Responses API request payload into an Anthropic Messages request (strict validation).
pub fn try_openai_responses_request_to_anthropic(
    req: &Value,
) -> Result<Value, crate::openai_chat::ChatConversionError> {
    convert_responses_request_impl(req, true)
}

/// Convert an OpenAI Responses API request payload into an Anthropic Messages request.
pub fn openai_responses_request_to_anthropic(req: &Value) -> Value {
    convert_responses_request_impl(req, false).unwrap_or_else(|_| json!({"messages": []}))
}

fn extract_part_text(part: &Value) -> String {
    for key in ["text", "input_text", "output_text"] {
        if let Some(s) = part.get(key).and_then(Value::as_str)
            && !s.is_empty()
        {
            return s.to_string();
        }
    }
    String::new()
}

fn extract_responses_message_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| {
                let t = extract_part_text(p);
                if t.is_empty() { None } else { Some(t) }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Some(other) if other.is_object() => extract_part_text(other),
        _ => String::new(),
    }
}

fn convert_responses_message_content(
    content: Option<&Value>,
    allow_images: bool,
    strict: bool,
) -> Result<Value, crate::openai_chat::ChatConversionError> {
    match content {
        None | Some(Value::Null) => Ok(json!("")),
        Some(Value::String(s)) => Ok(json!(s)),
        Some(Value::Array(parts)) => {
            let mut blocks = Vec::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    blocks.push(json!({"type": "text", "text": s}));
                    continue;
                }
                let ptype = p.get("type").and_then(Value::as_str).unwrap_or("");
                match ptype {
                    "input_text" | "output_text" | "text" | "summary_text" => {
                        blocks.push(json!({"type": "text", "text": extract_part_text(p)}));
                    }
                    "refusal" => {
                        let txt = p
                            .get("refusal")
                            .or_else(|| p.get("text"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        blocks.push(json!({"type": "text", "text": txt}));
                    }
                    "input_image" if allow_images => {
                        if let Some(img) = convert_input_image_block(p, strict)? {
                            blocks.push(img);
                        }
                    }
                    "input_file" if allow_images => {
                        if let Some(doc) = convert_input_file_block(p, strict)? {
                            blocks.push(doc);
                        }
                    }
                    other => {
                        if strict && !other.is_empty() {
                            return Err(crate::openai_chat::ChatConversionError::bad_request(
                                format!("Unsupported Responses content part type: {other:?}"),
                                Some("input"),
                            ));
                        }
                    }
                }
            }
            Ok(Value::Array(blocks))
        }
        Some(other) if other.is_object() => {
            Ok(json!([{"type": "text", "text": extract_part_text(other)}]))
        }
        Some(_) => Ok(json!([])),
    }
}

fn resolve_responses_wire_tool_name(
    raw_name: &str,
    namespace: Option<&str>,
    codec: Option<&OpenAIToolNameCodec>,
) -> String {
    let decoded = codec.map(|c| c.decode(raw_name)).unwrap_or(raw_name);
    if let Some(ns) = namespace
        && !ns.is_empty()
    {
        let norm_ns = tool_name_part(ns);
        if !decoded.starts_with(&format!("{ns}__")) && !decoded.starts_with(&format!("{norm_ns}__"))
        {
            return responses_tool_name_to_anthropic_name(decoded, Some(ns));
        }
    }
    decoded.to_string()
}

fn responses_annotation_to_anthropic_citation(ann: &Value) -> Option<Value> {
    let ann_type = ann.get("type").and_then(Value::as_str)?;
    if !matches!(ann_type, "url_citation" | "web_search_result_location") {
        return None;
    }
    let url = ann.get("url").and_then(Value::as_str)?;
    if url.trim().is_empty() {
        return None;
    }
    let mut cit = Map::new();
    cit.insert("type".to_string(), json!("web_search_result_location"));
    cit.insert("url".to_string(), json!(url));
    if let Some(title) = ann.get("title").and_then(Value::as_str)
        && !title.is_empty()
    {
        cit.insert("title".to_string(), json!(title));
    }
    if let Some(start) = ann.get("start_index").and_then(Value::as_i64) {
        cit.insert("start_index".to_string(), json!(start));
    }
    if let Some(end) = ann.get("end_index").and_then(Value::as_i64) {
        cit.insert("end_index".to_string(), json!(end));
    }
    if let Some(cited) = ann.get("cited_text").and_then(Value::as_str)
        && !cited.is_empty()
    {
        cit.insert("cited_text".to_string(), json!(cited));
    }
    Some(Value::Object(cit))
}

fn web_search_call_to_anthropic_blocks(item: &Value) -> (String, Value, Value) {
    let ws_id = item
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("ws_1");
    let srv_id = if ws_id.starts_with("srvtoolu_") {
        ws_id.to_string()
    } else {
        format!("srvtoolu_{}", ws_id.strip_prefix("ws_").unwrap_or(ws_id))
    };
    let mut tool_input = Map::new();
    let mut results = Vec::new();
    if let Some(action) = item.get("action").and_then(Value::as_object) {
        if let Some(query) = action.get("query").and_then(Value::as_str)
            && !query.is_empty()
        {
            tool_input.insert("query".to_string(), json!(query));
        } else if let Some(url) = action.get("url").and_then(Value::as_str)
            && !url.is_empty()
        {
            tool_input.insert("url".to_string(), json!(url));
        }
        if let Some(sources) = action.get("sources").and_then(Value::as_array) {
            for src in sources {
                let Some(src_url) = src.get("url").and_then(Value::as_str) else {
                    continue;
                };
                if src_url.trim().is_empty() {
                    continue;
                }
                let title = src
                    .get("title")
                    .and_then(Value::as_str)
                    .filter(|t| !t.is_empty())
                    .unwrap_or(src_url);
                results.push(json!({
                    "type": "web_search_result",
                    "url": src_url,
                    "title": title,
                    "encrypted_content": "",
                    "page_age": Value::Null,
                }));
            }
        }
    }
    let tool_block = json!({
        "type": "server_tool_use",
        "id": srv_id,
        "name": "web_search",
        "input": Value::Object(tool_input),
    });
    let res_block = json!({
        "type": "web_search_tool_result",
        "tool_use_id": srv_id,
        "content": results,
    });
    (srv_id, tool_block, res_block)
}

/// Convert a non-streaming OpenAI Responses API JSON response into an Anthropic Message payload.
pub fn openai_responses_response_to_anthropic(resp: &Value) -> Value {
    openai_responses_response_to_anthropic_with_codec(resp, None)
}

/// Convert a non-streaming OpenAI Responses API JSON response into an Anthropic Message payload,
/// decoding aliased tool names using `codec` when provided.
pub fn openai_responses_response_to_anthropic_with_codec(
    resp: &Value,
    codec: Option<&OpenAIToolNameCodec>,
) -> Value {
    let id = resp.get("id").and_then(Value::as_str).unwrap_or("msg_resp");
    let model = resp.get("model").and_then(Value::as_str).unwrap_or("");
    let mut blocks: Vec<Value> = Vec::new();
    let mut has_tool_use = false;

    if let Some(output) = resp.get("output").and_then(Value::as_array) {
        for item in output {
            let itype = item.get("type").and_then(Value::as_str).unwrap_or("");
            match itype {
                "reasoning" => {
                    let thinking_text = reasoning_text_from_item(item).unwrap_or_default();
                    let mut tb = Map::new();
                    tb.insert("type".to_string(), json!("thinking"));
                    tb.insert("thinking".to_string(), json!(thinking_text));
                    if let Some(sig) = encode_reasoning_carrier(&ReasoningCarrier {
                        origin: "openai_responses".to_string(),
                        item: item.clone(),
                    }) {
                        tb.insert("signature".to_string(), json!(sig));
                    }
                    if !thinking_text.is_empty() || tb.contains_key("signature") {
                        blocks.push(Value::Object(tb));
                    }
                }
                "message" => {
                    if let Some(content) = item.get("content").and_then(Value::as_array) {
                        for part in content {
                            let ptype = part.get("type").and_then(Value::as_str).unwrap_or("");
                            if ptype == "output_text" || ptype == "text" {
                                if let Some(t) = part.get("text").and_then(Value::as_str)
                                    && !t.is_empty()
                                {
                                    let mut tb = Map::new();
                                    tb.insert("type".to_string(), json!("text"));
                                    tb.insert("text".to_string(), json!(t));
                                    if let Some(anns) =
                                        part.get("annotations").and_then(Value::as_array)
                                    {
                                        let citations: Vec<Value> = anns
                                            .iter()
                                            .filter_map(responses_annotation_to_anthropic_citation)
                                            .collect();
                                        if !citations.is_empty() {
                                            tb.insert(
                                                "citations".to_string(),
                                                Value::Array(citations),
                                            );
                                        }
                                    }
                                    blocks.push(Value::Object(tb));
                                }
                            } else if ptype == "refusal"
                                && let Some(r) = part.get("refusal").and_then(Value::as_str)
                            {
                                blocks.push(json!({"type": "text", "text": r}));
                            }
                        }
                    }
                }
                "function_call" => {
                    has_tool_use = true;
                    let cid = call_id_from_item(item);
                    let raw_name = item
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    let ns = item.get("namespace").and_then(Value::as_str);
                    let name = resolve_responses_wire_tool_name(raw_name, ns, codec);
                    let args_raw = item
                        .get("arguments")
                        .and_then(Value::as_str)
                        .unwrap_or("{}");
                    let input: Value =
                        serde_json::from_str(args_raw).unwrap_or_else(|_| json!({"raw": args_raw}));
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": cid,
                        "name": name,
                        "input": input,
                    }));
                }
                "custom_tool_call" => {
                    has_tool_use = true;
                    let cid = call_id_from_item(item);
                    let raw_name = item
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    let ns = item.get("namespace").and_then(Value::as_str);
                    let name = resolve_responses_wire_tool_name(raw_name, ns, codec);
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": cid,
                        "name": name,
                        "input": {"input": custom_tool_input_text(item.get("input"))},
                    }));
                }
                "web_search_call" => {
                    let (_srv_id, tool_block, res_block) =
                        web_search_call_to_anthropic_blocks(item);
                    blocks.push(tool_block);
                    blocks.push(res_block);
                }
                _ => {}
            }
        }
    }

    let status = resp
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("completed");
    let incomplete_reason = resp
        .get("incomplete_details")
        .and_then(|d| d.get("reason"))
        .and_then(Value::as_str);
    let stop_reason = if status == "incomplete" && incomplete_reason == Some("max_output_tokens") {
        "max_tokens"
    } else if has_tool_use {
        "tool_use"
    } else {
        "end_turn"
    };

    let mut ledger = ResponsesOutputLedger::default();
    if let Some(u) = resp.get("usage") {
        ledger.record_responses_usage(u);
    }

    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": ledger.to_anthropic_usage(),
    })
}

fn anthropic_citation_to_responses_annotation(cit: &Value) -> Option<Value> {
    let url = cit.get("url").and_then(Value::as_str)?;
    if url.trim().is_empty() {
        return None;
    }
    let mut ann = Map::new();
    ann.insert("type".to_string(), json!("url_citation"));
    ann.insert("url".to_string(), json!(url));
    if let Some(title) = cit.get("title").and_then(Value::as_str)
        && !title.is_empty()
    {
        ann.insert("title".to_string(), json!(title));
    }
    if let Some(start) = cit.get("start_index").and_then(Value::as_i64) {
        ann.insert("start_index".to_string(), json!(start));
    }
    if let Some(end) = cit.get("end_index").and_then(Value::as_i64) {
        ann.insert("end_index".to_string(), json!(end));
    }
    Some(Value::Object(ann))
}

/// Convert an Anthropic `Message` payload into an OpenAI Responses API JSON response.
pub fn anthropic_message_to_openai_responses(msg: &Value) -> Value {
    anthropic_message_to_openai_responses_with_tools(msg, None)
}

/// Convert an Anthropic `Message` payload into an OpenAI Responses API JSON response,
/// restoring original `custom` / `namespace` tool shapes from `tools`.
pub fn anthropic_message_to_openai_responses_with_tools(
    msg: &Value,
    tools: Option<&[Value]>,
) -> Value {
    let id = msg.get("id").and_then(Value::as_str).unwrap_or("resp_1");
    let model = msg.get("model").and_then(Value::as_str).unwrap_or("");
    let mut output: Vec<Value> = Vec::new();
    let mut text_parts: Vec<Value> = Vec::new();
    let mut ledger = ResponsesOutputLedger::default();
    if let Some(u) = msg.get("usage") {
        ledger.absorb_anthropic_usage(u);
    }

    if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
        for (idx, block) in blocks.iter().enumerate() {
            let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
            match btype {
                "thinking" => {
                    let t = block.get("thinking").and_then(Value::as_str).unwrap_or("");
                    ledger.add_reasoning_text(t);
                    let mut rs = Map::new();
                    rs.insert("id".to_string(), json!(format!("rs_{idx}")));
                    rs.insert("type".to_string(), json!("reasoning"));
                    rs.insert(
                        "summary".to_string(),
                        if t.is_empty() {
                            json!([])
                        } else {
                            json!([{"type": "summary_text", "text": t}])
                        },
                    );
                    if let Some(sig) = block.get("signature").and_then(Value::as_str)
                        && !sig.is_empty()
                    {
                        rs.insert("encrypted_content".to_string(), json!(sig));
                    }
                    output.push(Value::Object(rs));
                }
                "text" => {
                    let t = block.get("text").and_then(Value::as_str).unwrap_or("");
                    let anns: Vec<Value> = block
                        .get("citations")
                        .and_then(Value::as_array)
                        .map(|arr| {
                            arr.iter()
                                .filter_map(anthropic_citation_to_responses_annotation)
                                .collect()
                        })
                        .unwrap_or_default();
                    text_parts.push(json!({"type": "output_text", "text": t, "annotations": anns}));
                }
                "server_tool_use"
                    if block
                        .get("name")
                        .and_then(Value::as_str)
                        .is_some_and(|n| n.starts_with("web_search")) =>
                {
                    if !text_parts.is_empty() {
                        output.push(json!({
                            "id": format!("msg_out_{idx}"),
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": std::mem::take(&mut text_parts)
                        }));
                    }
                    let bid = block.get("id").and_then(Value::as_str).unwrap_or("ws_1");
                    let ws_id = format!("ws_{}", bid.strip_prefix("srvtoolu_").unwrap_or(bid));
                    let mut action = Map::new();
                    action.insert("type".to_string(), json!("search"));
                    if let Some(q) = block
                        .get("input")
                        .and_then(|i| i.get("query"))
                        .and_then(Value::as_str)
                        && !q.is_empty()
                    {
                        action.insert("query".to_string(), json!(q));
                    }
                    output.push(json!({
                        "id": ws_id,
                        "type": "web_search_call",
                        "status": "completed",
                        "action": Value::Object(action),
                    }));
                }
                "tool_use" => {
                    if !text_parts.is_empty() {
                        output.push(json!({
                            "id": format!("msg_out_{idx}"),
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": std::mem::take(&mut text_parts)
                        }));
                    }
                    let cid = block.get("id").and_then(Value::as_str).unwrap_or("call_1");
                    let raw_name = block.get("name").and_then(Value::as_str).unwrap_or("");
                    let identity = responses_tool_identity_from_anthropic_name(tools, raw_name);
                    if identity.kind == "custom" {
                        let raw_input = block.get("input");
                        let text_in = raw_input
                            .and_then(|v| v.get("input"))
                            .map(|v| custom_tool_input_text(Some(v)))
                            .unwrap_or_else(|| custom_tool_input_text(raw_input));
                        let mut item = Map::new();
                        item.insert("id".to_string(), json!(format!("ctc_{idx}")));
                        item.insert("type".to_string(), json!("custom_tool_call"));
                        item.insert("call_id".to_string(), json!(cid));
                        item.insert("name".to_string(), json!(identity.name));
                        item.insert("input".to_string(), json!(text_in));
                        item.insert("status".to_string(), json!("completed"));
                        if let Some(ns) = identity.namespace {
                            item.insert("namespace".to_string(), json!(ns));
                        }
                        output.push(Value::Object(item));
                    } else {
                        let args = block
                            .get("input")
                            .map(|v| serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string()))
                            .unwrap_or_else(|| "{}".to_string());
                        let mut item = Map::new();
                        item.insert("id".to_string(), json!(format!("fc_{idx}")));
                        item.insert("type".to_string(), json!("function_call"));
                        item.insert("call_id".to_string(), json!(cid));
                        item.insert("name".to_string(), json!(identity.name));
                        item.insert("arguments".to_string(), json!(args));
                        item.insert("status".to_string(), json!("completed"));
                        if let Some(ns) = identity.namespace {
                            item.insert("namespace".to_string(), json!(ns));
                        }
                        output.push(Value::Object(item));
                    }
                }
                _ => {}
            }
        }
    }
    if !text_parts.is_empty() {
        output.push(json!({
            "id": "msg_out_final",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": text_parts
        }));
    }

    let stop_reason = msg.get("stop_reason").and_then(Value::as_str);
    let (status, incomplete_details) = if stop_reason == Some("max_tokens") {
        ("incomplete", json!({"reason": "max_output_tokens"}))
    } else {
        ("completed", Value::Null)
    };

    json!({
        "id": id,
        "object": "response",
        "model": model,
        "status": status,
        "incomplete_details": incomplete_details,
        "output": output,
        "usage": ledger.to_responses_usage(),
    })
}

#[derive(Debug, Clone)]
struct OpenItem {
    block_index: usize,
    kind: &'static str,
    input_started: bool,
    arguments: String,
    raw_input: String,
}

impl OpenItem {
    fn new(block_index: usize, kind: &'static str) -> Self {
        Self {
            block_index,
            kind,
            input_started: false,
            arguments: String::new(),
            raw_input: String::new(),
        }
    }
}

/// Incremental OpenAI Responses API SSE -> Anthropic Messages SSE state machine.
#[derive(Debug, Clone, Default)]
pub struct ResponsesStreamAssembler {
    pub response_id: String,
    pub model: String,
    started: bool,
    finished: bool,
    next_block_index: usize,
    items_by_id: HashMap<String, OpenItem>,
    last_text_block_index: Option<usize>,
    streamed_reasoning_parts: HashSet<(String, String, i64)>,
    thinking_chars_in_block: usize,
    emitted_citations: HashSet<(usize, String, Option<i64>, Option<i64>)>,
    has_tool_use: bool,
    stop_reason: Option<String>,
    ledger: ResponsesOutputLedger,
    tool_name_codec: Option<OpenAIToolNameCodec>,
}

impl ResponsesStreamAssembler {
    pub fn new(default_model: impl Into<String>) -> Self {
        Self::with_codec(default_model, None)
    }

    pub fn with_codec(
        default_model: impl Into<String>,
        tool_name_codec: Option<OpenAIToolNameCodec>,
    ) -> Self {
        Self {
            response_id: "msg_resp".to_string(),
            model: default_model.into(),
            tool_name_codec,
            ..Self::default()
        }
    }

    pub fn set_tool_name_codec(&mut self, tool_name_codec: Option<OpenAIToolNameCodec>) {
        self.tool_name_codec = tool_name_codec;
    }

    pub fn push_event(&mut self, event_name: Option<&str>, payload: &Value) -> Vec<String> {
        let mut out = Vec::new();
        let etype = event_name
            .or_else(|| payload.get("type").and_then(Value::as_str))
            .unwrap_or("");
        match etype {
            "response.created" => {
                if let Some(resp) = payload.get("response") {
                    if let Some(id) = resp.get("id").and_then(Value::as_str) {
                        self.response_id = id.to_string();
                    }
                    if let Some(m) = resp.get("model").and_then(Value::as_str) {
                        self.model = m.to_string();
                    }
                }
                self.ensure_started(&mut out);
            }
            "response.output_item.added" => {
                self.ensure_started(&mut out);
                if let Some(item) = payload.get("item") {
                    let itype = item.get("type").and_then(Value::as_str).unwrap_or("");
                    let item_id = item
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    match itype {
                        "reasoning" => {
                            let idx = self.next_block_index;
                            self.next_block_index += 1;
                            self.thinking_chars_in_block = 0;
                            self.items_by_id
                                .insert(item_id, OpenItem::new(idx, "thinking"));
                            out.push(format_anthropic_sse(
                                "content_block_start",
                                &json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": {"type": "thinking", "thinking": ""}
                                }),
                            ));
                        }
                        "message" => {
                            let idx = self.next_block_index;
                            self.next_block_index += 1;
                            self.last_text_block_index = Some(idx);
                            self.items_by_id.insert(item_id, OpenItem::new(idx, "text"));
                            out.push(format_anthropic_sse(
                                "content_block_start",
                                &json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": {"type": "text", "text": ""}
                                }),
                            ));
                        }
                        "function_call" | "custom_tool_call" => {
                            self.has_tool_use = true;
                            let idx = self.next_block_index;
                            self.next_block_index += 1;
                            let cid = call_id_from_item(item);
                            let raw_name = item
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("unknown");
                            let ns = item.get("namespace").and_then(Value::as_str);
                            let name = resolve_responses_wire_tool_name(
                                raw_name,
                                ns,
                                self.tool_name_codec.as_ref(),
                            );
                            let kind = if itype == "custom_tool_call" {
                                "custom_tool_call"
                            } else {
                                "tool_use"
                            };
                            self.items_by_id.insert(item_id, OpenItem::new(idx, kind));
                            out.push(format_anthropic_sse(
                                "content_block_start",
                                &json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": cid,
                                        "name": name,
                                        "input": {}
                                    }
                                }),
                            ));
                        }
                        _ => {}
                    }
                }
            }
            "response.output_text.delta" => {
                self.ensure_started(&mut out);
                let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
                if !delta.is_empty()
                    && let Some(idx) = self.find_or_open_block(payload, "text", &mut out)
                {
                    self.last_text_block_index = Some(idx);
                    out.push(format_anthropic_sse(
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "text_delta", "text": delta}
                        }),
                    ));
                }
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                self.ensure_started(&mut out);
                let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
                if !delta.is_empty()
                    && let Some(idx) = self.find_or_open_block(payload, "thinking", &mut out)
                {
                    if let Some(key) = reasoning_part_key(etype, payload)
                        && self.streamed_reasoning_parts.insert(key)
                        && self.thinking_chars_in_block > 0
                    {
                        self.thinking_chars_in_block += 2;
                        out.push(format_anthropic_sse(
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "thinking_delta", "thinking": "\n\n"}
                            }),
                        ));
                    }
                    self.thinking_chars_in_block += delta.len();
                    out.push(format_anthropic_sse(
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "thinking_delta", "thinking": delta}
                        }),
                    ));
                }
            }
            "response.reasoning_summary_text.done"
            | "response.reasoning_text.done"
            | "response.reasoning_summary_part.done" => {
                self.ensure_started(&mut out);
                let done_text = reasoning_done_text(payload);
                if !done_text.is_empty()
                    && let Some(key) = reasoning_part_key(etype, payload)
                    && self.streamed_reasoning_parts.insert(key)
                    && let Some(idx) = self.find_or_open_block(payload, "thinking", &mut out)
                {
                    if self.thinking_chars_in_block > 0 {
                        self.thinking_chars_in_block += 2;
                        out.push(format_anthropic_sse(
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "thinking_delta", "thinking": "\n\n"}
                            }),
                        ));
                    }
                    self.thinking_chars_in_block += done_text.len();
                    out.push(format_anthropic_sse(
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "thinking_delta", "thinking": done_text}
                        }),
                    ));
                }
            }
            "response.output_text.annotation.added" => {
                self.ensure_started(&mut out);
                if let Some(ann) = payload.get("annotation") {
                    self.emit_citation_if_new(
                        ann,
                        payload.get("item_id").and_then(Value::as_str),
                        &mut out,
                    );
                }
            }
            "response.content_part.done" => {
                self.ensure_started(&mut out);
                if let Some(anns) = payload
                    .get("part")
                    .and_then(|p| p.get("annotations"))
                    .and_then(Value::as_array)
                {
                    let item_id = payload.get("item_id").and_then(Value::as_str);
                    for ann in anns {
                        self.emit_citation_if_new(ann, item_id, &mut out);
                    }
                }
            }
            "response.function_call_arguments.delta" => {
                self.ensure_started(&mut out);
                let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
                if !delta.is_empty()
                    && let Some(idx) = self.find_or_open_block(payload, "tool_use", &mut out)
                {
                    if let Some(item_id) = payload.get("item_id").and_then(Value::as_str)
                        && let Some(open) = self.items_by_id.get_mut(item_id)
                    {
                        open.arguments.push_str(delta);
                    }
                    out.push(format_anthropic_sse(
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "input_json_delta", "partial_json": delta}
                        }),
                    ));
                }
            }
            "response.custom_tool_call_input.delta" => {
                self.ensure_started(&mut out);
                let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
                if !delta.is_empty()
                    && let Some(item_id) = payload.get("item_id").and_then(Value::as_str)
                    && let Some(open) = self.items_by_id.get_mut(item_id)
                    && open.kind == "custom_tool_call"
                {
                    let idx = open.block_index;
                    if !open.input_started {
                        open.input_started = true;
                        out.push(format_anthropic_sse(
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "input_json_delta", "partial_json": "{\"input\":\""}
                            }),
                        ));
                    }
                    open.raw_input.push_str(delta);
                    let escaped = json_string_fragment(delta);
                    out.push(format_anthropic_sse(
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "input_json_delta", "partial_json": escaped}
                        }),
                    ));
                }
            }
            "response.output_item.done" => {
                self.ensure_started(&mut out);
                if let Some(item) = payload.get("item") {
                    let itype = item.get("type").and_then(Value::as_str).unwrap_or("");
                    if itype == "web_search_call" {
                        let (_srv_id, tool_block, res_block) =
                            web_search_call_to_anthropic_blocks(item);
                        let tool_idx = self.next_block_index;
                        self.next_block_index += 1;
                        out.push(format_anthropic_sse(
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": tool_idx,
                                "content_block": tool_block
                            }),
                        ));
                        out.push(format_anthropic_sse(
                            "content_block_stop",
                            &json!({"type": "content_block_stop", "index": tool_idx}),
                        ));
                        let res_idx = self.next_block_index;
                        self.next_block_index += 1;
                        out.push(format_anthropic_sse(
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": res_idx,
                                "content_block": res_block
                            }),
                        ));
                        out.push(format_anthropic_sse(
                            "content_block_stop",
                            &json!({"type": "content_block_stop", "index": res_idx}),
                        ));
                        return out;
                    }
                    if let Some(item_id) = item.get("id").and_then(Value::as_str)
                        && let Some(open) = self.items_by_id.remove(item_id)
                    {
                        match open.kind {
                            "thinking" => {
                                if self.thinking_chars_in_block == 0
                                    && let Some(txt) = reasoning_text_from_item(item)
                                    && !txt.is_empty()
                                {
                                    self.thinking_chars_in_block += txt.len();
                                    out.push(format_anthropic_sse(
                                        "content_block_delta",
                                        &json!({
                                            "type": "content_block_delta",
                                            "index": open.block_index,
                                            "delta": {"type": "thinking_delta", "thinking": txt}
                                        }),
                                    ));
                                }
                                if let Some(sig) = encode_reasoning_carrier(&ReasoningCarrier {
                                    origin: "openai_responses".to_string(),
                                    item: item.clone(),
                                }) {
                                    out.push(format_anthropic_sse(
                                        "content_block_delta",
                                        &json!({
                                            "type": "content_block_delta",
                                            "index": open.block_index,
                                            "delta": {"type": "signature_delta", "signature": sig}
                                        }),
                                    ));
                                }
                            }
                            "text" => {
                                self.last_text_block_index = Some(open.block_index);
                                if let Some(parts) = item.get("content").and_then(Value::as_array) {
                                    for part in parts {
                                        if let Some(anns) =
                                            part.get("annotations").and_then(Value::as_array)
                                        {
                                            for ann in anns {
                                                self.emit_citation_on_index(
                                                    ann,
                                                    open.block_index,
                                                    &mut out,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            "tool_use" => {
                                let full_args = item
                                    .get("arguments")
                                    .and_then(Value::as_str)
                                    .filter(|s| !s.is_empty())
                                    .unwrap_or_else(|| {
                                        if open.arguments.is_empty() {
                                            "{}"
                                        } else {
                                            &open.arguments
                                        }
                                    });
                                if full_args != open.arguments
                                    && (open.arguments.is_empty()
                                        || full_args.starts_with(&open.arguments))
                                {
                                    let rem = &full_args[open.arguments.len()..];
                                    if !rem.is_empty() {
                                        out.push(format_anthropic_sse(
                                            "content_block_delta",
                                            &json!({
                                                "type": "content_block_delta",
                                                "index": open.block_index,
                                                "delta": {"type": "input_json_delta", "partial_json": rem}
                                            }),
                                        ));
                                    }
                                }
                            }
                            "custom_tool_call" => {
                                let full_input = item
                                    .get("input")
                                    .and_then(Value::as_str)
                                    .unwrap_or(&open.raw_input);
                                if !open.input_started {
                                    let wrapped = crate::json_compat::dumps_python_default(
                                        &json!({"input": full_input}),
                                        false,
                                    );
                                    out.push(format_anthropic_sse(
                                        "content_block_delta",
                                        &json!({
                                            "type": "content_block_delta",
                                            "index": open.block_index,
                                            "delta": {"type": "input_json_delta", "partial_json": wrapped}
                                        }),
                                    ));
                                } else {
                                    if full_input != open.raw_input
                                        && full_input.starts_with(&open.raw_input)
                                    {
                                        let rem = &full_input[open.raw_input.len()..];
                                        if !rem.is_empty() {
                                            out.push(format_anthropic_sse(
                                                "content_block_delta",
                                                &json!({
                                                    "type": "content_block_delta",
                                                    "index": open.block_index,
                                                    "delta": {"type": "input_json_delta", "partial_json": json_string_fragment(rem)}
                                                }),
                                            ));
                                        }
                                    }
                                    out.push(format_anthropic_sse(
                                        "content_block_delta",
                                        &json!({
                                            "type": "content_block_delta",
                                            "index": open.block_index,
                                            "delta": {"type": "input_json_delta", "partial_json": "\"}"}
                                        }),
                                    ));
                                }
                            }
                            _ => {}
                        }
                        out.push(format_anthropic_sse(
                            "content_block_stop",
                            &json!({"type": "content_block_stop", "index": open.block_index}),
                        ));
                    }
                }
            }
            "response.completed" | "response.incomplete" | "response.failed" => {
                if let Some(resp) = payload.get("response") {
                    if let Some(u) = resp.get("usage") {
                        self.ledger.record_responses_usage(u);
                    }
                    let inc = resp
                        .get("incomplete_details")
                        .and_then(|d| d.get("reason"))
                        .and_then(Value::as_str);
                    if etype == "response.incomplete" && inc == Some("max_output_tokens") {
                        self.stop_reason = Some("max_tokens".to_string());
                    }
                }
                out.extend(self.finish());
            }
            _ => {}
        }
        out
    }

    pub fn finish(&mut self) -> Vec<String> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        let mut out = Vec::new();
        self.ensure_started(&mut out);

        let mut remaining: Vec<(String, OpenItem)> = self.items_by_id.drain().collect();
        remaining.sort_by_key(|(_, v)| v.block_index);
        for (_, open) in remaining {
            out.push(format_anthropic_sse(
                "content_block_stop",
                &json!({"type": "content_block_stop", "index": open.block_index}),
            ));
        }

        let stop_reason = self.stop_reason.clone().unwrap_or_else(|| {
            if self.has_tool_use {
                "tool_use".to_string()
            } else {
                "end_turn".to_string()
            }
        });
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

    fn ensure_started(&mut self, out: &mut Vec<String>) {
        if !self.started {
            self.started = true;
            out.push(format_anthropic_sse(
                "message_start",
                &json!({
                    "type": "message_start",
                    "message": {
                        "id": self.response_id,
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
    }

    fn emit_citation_if_new(&mut self, ann: &Value, item_id: Option<&str>, out: &mut Vec<String>) {
        let block_idx = item_id
            .and_then(|id| self.items_by_id.get(id))
            .map(|o| o.block_index)
            .or(self.last_text_block_index);
        if let Some(idx) = block_idx {
            self.emit_citation_on_index(ann, idx, out);
        }
    }

    fn emit_citation_on_index(&mut self, ann: &Value, block_idx: usize, out: &mut Vec<String>) {
        let Some(citation) = responses_annotation_to_anthropic_citation(ann) else {
            return;
        };
        let url = citation
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let start_idx = citation.get("start_index").and_then(Value::as_i64);
        let end_idx = citation.get("end_index").and_then(Value::as_i64);
        if !self
            .emitted_citations
            .insert((block_idx, url, start_idx, end_idx))
        {
            return;
        }
        out.push(format_anthropic_sse(
            "content_block_delta",
            &json!({
                "type": "content_block_delta",
                "index": block_idx,
                "delta": {"type": "citations_delta", "citation": citation}
            }),
        ));
    }

    fn find_or_open_block(
        &mut self,
        payload: &Value,
        kind: &'static str,
        out: &mut Vec<String>,
    ) -> Option<usize> {
        if let Some(item_id) = payload.get("item_id").and_then(Value::as_str)
            && let Some(open) = self.items_by_id.get(item_id)
        {
            return Some(open.block_index);
        }
        let item_id = payload
            .get("item_id")
            .and_then(Value::as_str)
            .unwrap_or("anon")
            .to_string();
        let idx = self.next_block_index;
        self.next_block_index += 1;
        let cb = match kind {
            "thinking" => {
                self.thinking_chars_in_block = 0;
                json!({"type": "thinking", "thinking": ""})
            }
            "tool_use" => json!({"type": "tool_use", "id": "toolu_1", "name": "", "input": {}}),
            _ => {
                self.last_text_block_index = Some(idx);
                json!({"type": "text", "text": ""})
            }
        };
        out.push(format_anthropic_sse(
            "content_block_start",
            &json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": cb
            }),
        ));
        self.items_by_id.insert(item_id, OpenItem::new(idx, kind));
        Some(idx)
    }
}

fn json_string_fragment(delta: &str) -> String {
    let encoded =
        crate::json_compat::dumps_python_default(&Value::String(delta.to_string()), false);
    if encoded.len() >= 2 {
        encoded[1..encoded.len() - 1].to_string()
    } else {
        String::new()
    }
}

fn reasoning_part_key(event_type: &str, event: &Value) -> Option<(String, String, i64)> {
    let item_id = event.get("item_id").and_then(Value::as_str)?;
    let kind = if event_type.contains("reasoning_text") {
        "text"
    } else {
        "summary"
    };
    let index_key = if kind == "text" {
        "content_index"
    } else {
        "summary_index"
    };
    let idx = event.get(index_key).and_then(Value::as_i64).unwrap_or(0);
    Some((kind.to_string(), item_id.to_string(), idx))
}

fn reasoning_done_text(event: &Value) -> String {
    if let Some(t) = event.get("text").and_then(Value::as_str)
        && !t.is_empty()
    {
        return t.to_string();
    }
    event
        .get("part")
        .and_then(|p| p.get("text"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

/// Convert a full OpenAI Responses API SSE stream into Anthropic Messages SSE frames.
pub fn openai_responses_sse_to_anthropic_sse(raw_sse: &str) -> String {
    openai_responses_sse_to_anthropic_sse_with_codec(raw_sse, None)
}

/// Convert a full OpenAI Responses API SSE stream into Anthropic Messages SSE frames,
/// decoding aliased tool names using `codec` when provided.
pub fn openai_responses_sse_to_anthropic_sse_with_codec(
    raw_sse: &str,
    codec: Option<OpenAIToolNameCodec>,
) -> String {
    let mut asm = ResponsesStreamAssembler::with_codec("", codec);
    let mut frames = Vec::new();
    for ev in parse_sse_events(raw_sse) {
        if let Some(payload) = ev.data_json() {
            frames.extend(asm.push_event(ev.event.as_deref(), &payload));
        }
    }
    frames.extend(asm.finish());
    frames.concat()
}

/// Stateful cross-frame Anthropic SSE -> OpenAI Responses API SSE translator.
#[derive(Debug, Clone, Default)]
pub struct AnthropicToOpenAIResponsesStream {
    state: Box<AnthropicToOpenAIResponsesStreamState>,
}

impl AnthropicToOpenAIResponsesStream {
    pub fn with_tools(tools: Vec<Value>) -> Self {
        let mut s = Self::default();
        s.state.tools = Some(tools);
        s
    }

    pub fn set_tools(&mut self, tools: Option<Vec<Value>>) {
        self.state.tools = tools;
    }

    /// Translate one raw Anthropic SSE frame (or chunk of events) while preserving stream state.
    pub fn push_frame(&mut self, raw_sse: &str) -> String {
        self.state.push_frame(raw_sse)
    }

    pub fn push_event(&mut self, ev: &SseEvent, out: &mut String) {
        self.state.push_event(ev, out);
    }
}

#[derive(Debug, Clone)]
struct AnthropicToOpenAIResponsesStreamState {
    response_id: String,
    model: String,
    ledger: ResponsesOutputLedger,
    tools: Option<Vec<Value>>,
    block_kinds: HashMap<usize, String>,
    block_text: HashMap<usize, String>,
    block_tool: HashMap<usize, (String, ResponsesToolIdentity)>,
    block_signatures: HashMap<usize, String>,
    block_annotations: HashMap<usize, Vec<Value>>,
    output_items: Vec<Value>,
}

impl Default for AnthropicToOpenAIResponsesStreamState {
    fn default() -> Self {
        Self {
            response_id: "resp_stream".to_string(),
            model: String::new(),
            ledger: ResponsesOutputLedger::default(),
            tools: None,
            block_kinds: HashMap::new(),
            block_text: HashMap::new(),
            block_tool: HashMap::new(),
            block_signatures: HashMap::new(),
            block_annotations: HashMap::new(),
            output_items: Vec::new(),
        }
    }
}

impl AnthropicToOpenAIResponsesStreamState {
    fn push_frame(&mut self, raw_sse: &str) -> String {
        let events = parse_sse_events(raw_sse);
        let mut out = String::new();
        for ev in &events {
            self.push_event(ev, &mut out);
        }
        out
    }

    fn push_event(&mut self, ev: &SseEvent, out: &mut String) {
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
                    if let Some(id) = m.get("id").and_then(Value::as_str) {
                        self.response_id = id.to_string();
                    }
                    if let Some(mm) = m.get("model").and_then(Value::as_str) {
                        self.model = mm.to_string();
                    }
                }
                self.ledger.record_anthropic_message_start(&payload);
                let created_resp = json!({
                    "id": self.response_id,
                    "object": "response",
                    "model": self.model,
                    "status": "in_progress"
                });
                push_resp_event(
                    out,
                    "response.created",
                    &json!({"type": "response.created", "response": created_resp}),
                );
                push_resp_event(
                    out,
                    "response.in_progress",
                    &json!({
                        "type": "response.in_progress",
                        "response": {
                            "id": self.response_id,
                            "object": "response",
                            "model": self.model,
                            "status": "in_progress"
                        }
                    }),
                );
            }
            "content_block_start" => {
                let idx = payload.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                if let Some(cb) = payload.get("content_block") {
                    let btype = cb.get("type").and_then(Value::as_str).unwrap_or("");
                    self.block_kinds.insert(idx, btype.to_string());
                    self.block_text.insert(idx, String::new());
                    let item = match btype {
                        "thinking" => {
                            json!({"id": format!("item_{idx}"), "type": "reasoning", "summary": []})
                        }
                        "tool_use" => {
                            let call_id = cb
                                .get("id")
                                .and_then(Value::as_str)
                                .unwrap_or("call_1")
                                .to_string();
                            let raw_name = cb.get("name").and_then(Value::as_str).unwrap_or("");
                            let identity = responses_tool_identity_from_anthropic_name(
                                self.tools.as_deref(),
                                raw_name,
                            );
                            self.block_tool
                                .insert(idx, (call_id.clone(), identity.clone()));
                            let mut obj = Map::new();
                            obj.insert("id".to_string(), json!(format!("item_{idx}")));
                            obj.insert("call_id".to_string(), json!(call_id));
                            obj.insert("name".to_string(), json!(identity.name));
                            if let Some(ns) = identity.namespace {
                                obj.insert("namespace".to_string(), json!(ns));
                            }
                            if identity.kind == "custom" {
                                obj.insert("type".to_string(), json!("custom_tool_call"));
                                obj.insert("input".to_string(), json!(""));
                            } else {
                                obj.insert("type".to_string(), json!("function_call"));
                                obj.insert("arguments".to_string(), json!(""));
                            }
                            Value::Object(obj)
                        }
                        "server_tool_use"
                            if cb
                                .get("name")
                                .and_then(Value::as_str)
                                .is_some_and(|n| n.starts_with("web_search")) =>
                        {
                            let bid = cb.get("id").and_then(Value::as_str).unwrap_or("ws_1");
                            let ws_id =
                                format!("ws_{}", bid.strip_prefix("srvtoolu_").unwrap_or(bid));
                            self.block_tool.insert(
                                idx,
                                (
                                    ws_id.clone(),
                                    ResponsesToolIdentity {
                                        kind: "web_search_call".to_string(),
                                        name: "web_search".to_string(),
                                        namespace: None,
                                    },
                                ),
                            );
                            json!({"id": ws_id, "type": "web_search_call", "status": "in_progress"})
                        }
                        _ => {
                            json!({"id": format!("item_{idx}"), "type": "message", "role": "assistant", "content": []})
                        }
                    };
                    push_resp_event(
                        out,
                        "response.output_item.added",
                        &json!({"type": "response.output_item.added", "output_index": idx, "item": item}),
                    );
                    if btype == "server_tool_use"
                        && let Some((ws_id, _)) = self.block_tool.get(&idx)
                    {
                        push_resp_event(
                            out,
                            "response.web_search_call.in_progress",
                            &json!({"type": "response.web_search_call.in_progress", "item_id": ws_id, "output_index": idx}),
                        );
                        push_resp_event(
                            out,
                            "response.web_search_call.searching",
                            &json!({"type": "response.web_search_call.searching", "item_id": ws_id, "output_index": idx}),
                        );
                    } else if !matches!(btype, "thinking" | "tool_use" | "server_tool_use") {
                        push_resp_event(
                            out,
                            "response.content_part.added",
                            &json!({
                                "type": "response.content_part.added",
                                "item_id": format!("item_{idx}"),
                                "output_index": idx,
                                "content_index": 0,
                                "part": {"type": "output_text", "text": "", "annotations": []}
                            }),
                        );
                    }
                }
            }
            "content_block_delta" => {
                let idx = payload.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let item_id = format!("item_{idx}");
                if let Some(delta) = payload.get("delta") {
                    match delta.get("type").and_then(Value::as_str).unwrap_or("") {
                        "text_delta" => {
                            let t = delta.get("text").and_then(Value::as_str).unwrap_or("");
                            self.block_text.entry(idx).or_default().push_str(t);
                            push_resp_event(
                                out,
                                "response.output_text.delta",
                                &json!({"type": "response.output_text.delta", "item_id": item_id, "output_index": idx, "content_index": 0, "delta": t}),
                            );
                        }
                        "thinking_delta" => {
                            let t = delta.get("thinking").and_then(Value::as_str).unwrap_or("");
                            self.ledger.add_reasoning_text(t);
                            self.block_text.entry(idx).or_default().push_str(t);
                            push_resp_event(
                                out,
                                "response.reasoning_summary_text.delta",
                                &json!({"type": "response.reasoning_summary_text.delta", "item_id": item_id, "output_index": idx, "delta": t}),
                            );
                        }
                        "signature_delta" => {
                            let sig = delta.get("signature").and_then(Value::as_str).unwrap_or("");
                            if !sig.is_empty() {
                                self.block_signatures.entry(idx).or_default().push_str(sig);
                            }
                        }
                        "citations_delta" => {
                            if let Some(cit) = delta.get("citation")
                                && let Some(ann) = anthropic_citation_to_responses_annotation(cit)
                            {
                                let list = self.block_annotations.entry(idx).or_default();
                                let ann_index = list.len();
                                list.push(ann.clone());
                                push_resp_event(
                                    out,
                                    "response.output_text.annotation.added",
                                    &json!({
                                        "type": "response.output_text.annotation.added",
                                        "item_id": item_id,
                                        "output_index": idx,
                                        "content_index": 0,
                                        "annotation_index": ann_index,
                                        "annotation": ann
                                    }),
                                );
                            }
                        }
                        "input_json_delta" => {
                            let p = delta
                                .get("partial_json")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            self.block_text.entry(idx).or_default().push_str(p);
                            let tool_kind = self
                                .block_tool
                                .get(&idx)
                                .map(|(_, id)| id.kind.as_str())
                                .unwrap_or("function");
                            if tool_kind == "function" {
                                push_resp_event(
                                    out,
                                    "response.function_call_arguments.delta",
                                    &json!({"type": "response.function_call_arguments.delta", "item_id": item_id, "output_index": idx, "delta": p}),
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
            "content_block_stop" => {
                let idx = payload.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let item_id = format!("item_{idx}");
                let kind = self
                    .block_kinds
                    .get(&idx)
                    .map(String::as_str)
                    .unwrap_or("text");
                let text = self.block_text.get(&idx).cloned().unwrap_or_default();
                let item = match kind {
                    "thinking" => {
                        let mut rs = Map::new();
                        rs.insert("id".to_string(), json!(item_id));
                        rs.insert("type".to_string(), json!("reasoning"));
                        rs.insert(
                            "summary".to_string(),
                            if text.is_empty() {
                                json!([])
                            } else {
                                json!([{"type": "summary_text", "text": text}])
                            },
                        );
                        rs.insert("status".to_string(), json!("completed"));
                        if let Some(sig) = self.block_signatures.get(&idx)
                            && sig.starts_with(CARRIER_PREFIX)
                        {
                            rs.insert("encrypted_content".to_string(), json!(sig));
                        }
                        Value::Object(rs)
                    }
                    "tool_use" => {
                        let (call_id, identity) =
                            self.block_tool.get(&idx).cloned().unwrap_or_else(|| {
                                (
                                    "call_1".to_string(),
                                    ResponsesToolIdentity {
                                        kind: "function".to_string(),
                                        name: String::new(),
                                        namespace: None,
                                    },
                                )
                            });
                        if identity.kind == "custom" {
                            let input_text = custom_tool_input_text_from_arguments(&text);
                            if !input_text.is_empty() {
                                push_resp_event(
                                    out,
                                    "response.custom_tool_call_input.delta",
                                    &json!({
                                        "type": "response.custom_tool_call_input.delta",
                                        "item_id": item_id,
                                        "output_index": idx,
                                        "delta": input_text
                                    }),
                                );
                            }
                            push_resp_event(
                                out,
                                "response.custom_tool_call_input.done",
                                &json!({
                                    "type": "response.custom_tool_call_input.done",
                                    "item_id": item_id,
                                    "output_index": idx,
                                    "input": input_text
                                }),
                            );
                            let mut obj = Map::new();
                            obj.insert("id".to_string(), json!(item_id));
                            obj.insert("type".to_string(), json!("custom_tool_call"));
                            obj.insert("call_id".to_string(), json!(call_id));
                            obj.insert("name".to_string(), json!(identity.name));
                            obj.insert("input".to_string(), json!(input_text));
                            obj.insert("status".to_string(), json!("completed"));
                            if let Some(ns) = identity.namespace {
                                obj.insert("namespace".to_string(), json!(ns));
                            }
                            Value::Object(obj)
                        } else {
                            push_resp_event(
                                out,
                                "response.function_call_arguments.done",
                                &json!({
                                    "type": "response.function_call_arguments.done",
                                    "item_id": item_id,
                                    "output_index": idx,
                                    "arguments": text
                                }),
                            );
                            let mut obj = Map::new();
                            obj.insert("id".to_string(), json!(item_id));
                            obj.insert("type".to_string(), json!("function_call"));
                            obj.insert("call_id".to_string(), json!(call_id));
                            obj.insert("name".to_string(), json!(identity.name));
                            obj.insert("arguments".to_string(), json!(text));
                            obj.insert("status".to_string(), json!("completed"));
                            if let Some(ns) = identity.namespace {
                                obj.insert("namespace".to_string(), json!(ns));
                            }
                            Value::Object(obj)
                        }
                    }
                    "server_tool_use" => {
                        let (ws_id, _) = self.block_tool.get(&idx).cloned().unwrap_or_else(|| {
                            (
                                format!("ws_{idx}"),
                                ResponsesToolIdentity {
                                    kind: "web_search_call".to_string(),
                                    name: "web_search".to_string(),
                                    namespace: None,
                                },
                            )
                        });
                        let mut action = Map::new();
                        action.insert("type".to_string(), json!("search"));
                        if let Ok(Value::Object(parsed)) = serde_json::from_str::<Value>(&text)
                            && let Some(q) = parsed.get("query").and_then(Value::as_str)
                            && !q.is_empty()
                        {
                            action.insert("query".to_string(), json!(q));
                        }
                        push_resp_event(
                            out,
                            "response.web_search_call.completed",
                            &json!({"type": "response.web_search_call.completed", "item_id": ws_id, "output_index": idx}),
                        );
                        json!({
                            "id": ws_id,
                            "type": "web_search_call",
                            "status": "completed",
                            "action": Value::Object(action)
                        })
                    }
                    _ => {
                        let anns = self
                            .block_annotations
                            .get(&idx)
                            .cloned()
                            .unwrap_or_default();
                        push_resp_event(
                            out,
                            "response.output_text.done",
                            &json!({
                                "type": "response.output_text.done",
                                "item_id": item_id,
                                "output_index": idx,
                                "content_index": 0,
                                "text": text
                            }),
                        );
                        let part =
                            json!({"type": "output_text", "text": text, "annotations": anns});
                        push_resp_event(
                            out,
                            "response.content_part.done",
                            &json!({
                                "type": "response.content_part.done",
                                "item_id": item_id,
                                "output_index": idx,
                                "content_index": 0,
                                "part": part
                            }),
                        );
                        json!({
                            "id": item_id,
                            "type": "message",
                            "role": "assistant",
                            "content": [part],
                            "status": "completed"
                        })
                    }
                };
                self.output_items.push(item.clone());
                push_resp_event(
                    out,
                    "response.output_item.done",
                    &json!({"type": "response.output_item.done", "output_index": idx, "item": item}),
                );
            }
            "message_delta" => {
                self.ledger.record_anthropic_usage_delta(&payload);
            }
            "message_stop" => {
                push_resp_event(
                    out,
                    "response.completed",
                    &json!({
                        "type": "response.completed",
                        "response": {
                            "id": self.response_id,
                            "object": "response",
                            "model": self.model,
                            "status": "completed",
                            "output": self.output_items,
                            "usage": self.ledger.to_responses_usage()
                        }
                    }),
                );
            }
            "error" => {
                push_resp_event(out, "error", &payload);
            }
            _ => {}
        }
    }
}

/// Convert an Anthropic SSE stream into an OpenAI Responses API SSE stream.
pub fn anthropic_sse_to_openai_responses_sse(raw_sse: &str) -> String {
    anthropic_sse_to_openai_responses_sse_with_tools(raw_sse, None)
}

/// Convert an Anthropic SSE stream into an OpenAI Responses API SSE stream,
/// restoring original `custom` / `namespace` tool identities from `tools`.
pub fn anthropic_sse_to_openai_responses_sse_with_tools(
    raw_sse: &str,
    tools: Option<Vec<Value>>,
) -> String {
    let mut stream = AnthropicToOpenAIResponsesStream::default();
    stream.set_tools(tools);
    stream.push_frame(raw_sse)
}

fn push_resp_event(out: &mut String, event_type: &str, payload: &Value) {
    out.push_str("event: ");
    out.push_str(event_type);
    out.push('\n');
    out.push_str("data: ");
    out.push_str(&serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string()));
    out.push_str("\n\n");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sse::aggregate_anthropic_sse_to_message;

    #[test]
    fn reasoning_carrier_round_trips_and_enforces_size_limit() {
        let carrier = ReasoningCarrier {
            origin: "openai_responses".to_string(),
            item: json!({"id": "rs_1", "type": "reasoning", "encrypted_content": "abc"}),
        };
        let sig = encode_reasoning_carrier(&carrier).unwrap();
        assert!(sig.starts_with(CARRIER_PREFIX));
        let dec = decode_reasoning_carrier(&sig).unwrap();
        assert_eq!(dec, carrier);
        assert!(decode_reasoning_carrier(&"x".repeat(CARRIER_MAX_CHARS + 1)).is_none());
    }

    #[test]
    fn responses_sse_translates_to_anthropic_and_back() {
        let resp_sse = concat!(
            "event: response.created\ndata: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-5\"}}\n\n",
            "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"item\":{\"id\":\"rs_1\",\"type\":\"reasoning\"}}\n\n",
            "event: response.reasoning_summary_text.delta\ndata: {\"type\":\"response.reasoning_summary_text.delta\",\"item_id\":\"rs_1\",\"delta\":\"think\"}\n\n",
            "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"item\":{\"id\":\"rs_1\",\"type\":\"reasoning\"}}\n\n",
            "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"item\":{\"id\":\"msg_1\",\"type\":\"message\"}}\n\n",
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"delta\":\"hello\"}\n\n",
            "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"item\":{\"id\":\"msg_1\",\"type\":\"message\"}}\n\n",
            "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"ping\"}}\n\n",
            "event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"delta\":\"{\\\"n\\\":1}\"}\n\n",
            "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"ping\"}}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\",\"usage\":{\"input_tokens\":50,\"input_tokens_details\":{\"cached_tokens\":10},\"output_tokens\":20}}}\n\n"
        );
        let anth_sse = openai_responses_sse_to_anthropic_sse(resp_sse);
        let msg = aggregate_anthropic_sse_to_message(&anth_sse);
        assert_eq!(msg["stop_reason"], "tool_use");
        assert_eq!(msg["usage"]["input_tokens"], 40);
        assert_eq!(msg["usage"]["cache_read_input_tokens"], 10);
        assert_eq!(msg["content"][1]["text"], "hello");
        assert_eq!(msg["content"][2]["input"]["n"], 1);

        let re_resp = anthropic_sse_to_openai_responses_sse(&anth_sse);
        assert!(re_resp.contains("event: response.completed"));
    }

    #[test]
    fn handles_local_shell_custom_tool_web_search_citations_and_codec_decoding() {
        let long_name = format!(
            "mcp__github__create_extremely_verbose_pull_request_review_{}",
            "detail_".repeat(5)
        );
        let mut codec = OpenAIToolNameCodec::from_names([long_name.as_str()], 64);
        let wire_name = codec.encode(&long_name);

        let req = json!({
            "model": "gpt-5",
            "input": [
                {"type": "local_shell_call", "call_id": "sh_1", "action": {"type": "exec", "command": ["ls"]}},
                {"type": "local_shell_call_output", "call_id": "sh_1", "output": "a.rs"},
                {"type": "custom_tool_call", "call_id": "ct_1", "name": "apply_patch", "input": "*** Begin Patch"},
                {"type": "custom_tool_call_output", "call_id": "ct_1", "output": "patched"},
                {"type": "function_call_output", "call_id": "orphan_1", "output": "should be dropped"},
                {"type": "web_search_call", "action": {"type": "search", "query": "rust 2024"}},
                {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "Check PDF"},
                    {"type": "input_file", "filename": "f.pdf", "file_data": "data:application/pdf;base64,JVBERi0="}
                ]}
            ],
            "tools": [
                {"type": "custom", "name": "apply_patch", "format": {"type": "text"}},
                {"type": "namespace", "name": "git", "tools": [{"type": "function", "name": "status"}]}
            ],
            "parallel_tool_calls": false
        });
        let anth = try_openai_responses_request_to_anthropic(&req).unwrap();
        let msgs = anth["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["content"][0]["name"], "local_shell");
        assert_eq!(msgs[1]["content"][0]["tool_use_id"], "sh_1");
        assert_eq!(msgs[2]["content"][0]["name"], "apply_patch");
        assert_eq!(msgs[2]["content"][0]["input"]["input"], "*** Begin Patch");
        assert_eq!(msgs[3]["content"][0]["tool_use_id"], "ct_1");
        // Orphan output dropped: message 4 is web_search_call note
        assert!(
            msgs[4]["content"]
                .as_str()
                .unwrap()
                .contains("Prior web_search_call: search: rust 2024")
        );
        assert_eq!(msgs[5]["content"][1]["type"], "document");
        assert_eq!(anth["tools"][1]["name"], "git__status");
        assert_eq!(anth["tool_choice"]["disable_parallel_tool_use"], true);

        // Non-streaming response decoding with codec + custom_tool_call + web_search_call + annotations
        let resp = json!({
            "id": "resp_x",
            "model": "gpt-5",
            "status": "completed",
            "output": [
                {"type": "web_search_call", "id": "ws_99", "status": "completed", "action": {"type": "search", "query": "rust", "sources": [{"url": "https://rust-lang.org", "title": "Rust"}]}},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "See Rust.", "annotations": [{"type": "url_citation", "url": "https://rust-lang.org", "title": "Rust", "start_index": 4, "end_index": 8}]}]},
                {"type": "function_call", "call_id": "c_alias", "name": wire_name, "arguments": "{\"k\":1}"},
                {"type": "custom_tool_call", "call_id": "c_custom", "name": "apply_patch", "input": "patch-body"}
            ],
            "usage": {"input_tokens": 30, "input_tokens_details": {"cached_tokens": 5}, "output_tokens": 12}
        });
        let anth_resp = openai_responses_response_to_anthropic_with_codec(&resp, Some(&codec));
        let blocks = anth_resp["content"].as_array().unwrap();
        assert_eq!(blocks[0]["type"], "server_tool_use");
        assert_eq!(blocks[1]["type"], "web_search_tool_result");
        assert_eq!(
            blocks[2]["citations"][0]["type"],
            "web_search_result_location"
        );
        assert_eq!(blocks[3]["name"], long_name);
        assert_eq!(blocks[4]["name"], "apply_patch");
        assert_eq!(blocks[4]["input"]["input"], "patch-body");

        // Streaming SSE decoding + custom tool + web_search_call + url_citation
        let sse = format!(
            "event: response.created\ndata: {{\"type\":\"response.created\",\"response\":{{\"id\":\"resp_s\",\"model\":\"gpt-5\"}}}}\n\n\
             event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"item\":{{\"id\":\"msg_1\",\"type\":\"message\"}}}}\n\n\
             event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"delta\":\"Look.\"}}\n\n\
             event: response.output_text.annotation.added\ndata: {{\"type\":\"response.output_text.annotation.added\",\"item_id\":\"msg_1\",\"annotation\":{{\"type\":\"url_citation\",\"url\":\"https://example.org\",\"title\":\"Ex\"}}}}\n\n\
             event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"item\":{{\"id\":\"msg_1\",\"type\":\"message\"}}}}\n\n\
             event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"item\":{{\"id\":\"ws_1\",\"type\":\"web_search_call\",\"action\":{{\"type\":\"search\",\"query\":\"q\"}}}}}}\n\n\
             event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"item\":{{\"id\":\"fc_a\",\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"{wire_name}\"}}}}\n\n\
             event: response.function_call_arguments.delta\ndata: {{\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_a\",\"delta\":\"{{\\\"v\\\":2}}\"}}\n\n\
             event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"item\":{{\"id\":\"fc_a\",\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"{wire_name}\",\"arguments\":\"{{\\\"v\\\":2}}\"}}}}\n\n\
             event: response.output_item.added\ndata: {{\"type\":\"response.output_item.added\",\"item\":{{\"id\":\"ct_a\",\"type\":\"custom_tool_call\",\"call_id\":\"c2\",\"name\":\"apply_patch\"}}}}\n\n\
             event: response.custom_tool_call_input.delta\ndata: {{\"type\":\"response.custom_tool_call_input.delta\",\"item_id\":\"ct_a\",\"delta\":\"line1\\n\"}}\n\n\
             event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"item\":{{\"id\":\"ct_a\",\"type\":\"custom_tool_call\",\"call_id\":\"c2\",\"name\":\"apply_patch\",\"input\":\"line1\\nline2\"}}}}\n\n\
             event: response.completed\ndata: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"resp_s\",\"status\":\"completed\",\"usage\":{{\"input_tokens\":20,\"output_tokens\":10}}}}}}\n\n"
        );
        let anth_sse = openai_responses_sse_to_anthropic_sse_with_codec(&sse, Some(codec));
        let agg = aggregate_anthropic_sse_to_message(&anth_sse);
        assert_eq!(
            agg["content"][0]["citations"][0]["url"],
            "https://example.org"
        );
        assert_eq!(agg["content"][1]["type"], "server_tool_use");
        assert_eq!(agg["content"][2]["type"], "web_search_tool_result");
        assert_eq!(agg["content"][3]["name"], long_name);
        assert_eq!(agg["content"][4]["name"], "apply_patch");
        assert_eq!(agg["content"][4]["input"]["input"], "line1\nline2");
    }
}

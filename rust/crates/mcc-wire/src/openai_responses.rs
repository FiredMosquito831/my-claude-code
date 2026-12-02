//! OpenAI Responses API <-> Anthropic Messages protocol translation.
//!
//! Mirrors `core/openai_responses/{adapter,carrier,events,input,items,reasoning,stream,usage}.py`
//! and `core/openai_responses/streaming/{assembler,ledger}.py`.

use crate::anthropic::{
    HOISTED_IMAGE_BOUNDARY_TEXT, OPENAI_TOOL_NAME_MAX_LENGTH, OpenAIToolNameCodec,
    extract_system_text, extract_tool_result_text_and_images,
};
use crate::sse::{SseEvent, format_anthropic_sse, parse_sse_events};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};

/// Prefix for Responses reasoning-carrier strings packed into thinking signatures.
pub const CARRIER_PREFIX: &str = "mcc:reasoning:v1:";

/// Maximum allowed carrier string length before rejecting as oversized.
pub const CARRIER_MAX_CHARS: usize = 32_768;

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

/// Usage ledger for OpenAI Responses API -> Anthropic usage mapping.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponsesOutputLedger {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_input_tokens: u64,
    pub reasoning_tokens: u64,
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
}

/// Convert an Anthropic Messages request into an OpenAI Responses API request body.
pub fn anthropic_request_to_openai_responses(req: &Value, target_model: Option<&str>) -> Value {
    let mut codec = OpenAIToolNameCodec::new(OPENAI_TOOL_NAME_MAX_LENGTH);
    let mut input_items: Vec<Value> = Vec::new();
    let mut active_tool_ids: HashSet<String> = HashSet::new();

    if let Some(messages) = req.get("messages").and_then(Value::as_array) {
        for msg in messages {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
            let content = msg.get("content");
            if role == "assistant" {
                convert_assistant_to_responses_items(
                    content,
                    &mut codec,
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

/// Convert an OpenAI Responses API request payload into an Anthropic Messages request.
pub fn openai_responses_request_to_anthropic(req: &Value) -> Value {
    let mut out_messages: Vec<Value> = Vec::new();
    let mut system_parts: Vec<String> = Vec::new();
    if let Some(inst) = req.get("instructions").and_then(Value::as_str)
        && !inst.is_empty()
    {
        system_parts.push(inst.to_string());
    }

    match req.get("input") {
        Some(Value::String(s)) => {
            out_messages.push(json!({"role": "user", "content": s}));
        }
        Some(Value::Array(items)) => {
            for item in items {
                let itype = item
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("message");
                match itype {
                    "message" => {
                        let role = item.get("role").and_then(Value::as_str).unwrap_or("user");
                        if role == "system" || role == "developer" {
                            let txt = extract_responses_message_text(item.get("content"));
                            if !txt.is_empty() {
                                system_parts.push(txt);
                            }
                            continue;
                        }
                        let blocks = convert_responses_message_content(item.get("content"));
                        if !blocks.is_empty() {
                            if role == "assistant" {
                                append_role_blocks(&mut out_messages, "assistant", blocks);
                            } else {
                                append_role_blocks(&mut out_messages, "user", blocks);
                            }
                        }
                    }
                    "function_call" => {
                        let cid = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .unwrap_or("toolu_1");
                        let name = item.get("name").and_then(Value::as_str).unwrap_or("");
                        let raw_args = item
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("{}");
                        let input: Value =
                            serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));
                        append_role_blocks(
                            &mut out_messages,
                            "assistant",
                            vec![
                                json!({"type": "tool_use", "id": cid, "name": name, "input": input}),
                            ],
                        );
                    }
                    "function_call_output" => {
                        let cid = item.get("call_id").and_then(Value::as_str).unwrap_or("");
                        let output = item
                            .get("output")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .or_else(|| item.get("output").map(|v| v.to_string()))
                            .unwrap_or_default();
                        append_role_blocks(
                            &mut out_messages,
                            "user",
                            vec![
                                json!({"type": "tool_result", "tool_use_id": cid, "content": output}),
                            ],
                        );
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }

    let mut body = Map::new();
    if let Some(model) = req.get("model").and_then(Value::as_str) {
        body.insert("model".to_string(), json!(model));
    }
    if !system_parts.is_empty() {
        body.insert("system".to_string(), json!(system_parts.join("\n\n")));
    }
    body.insert("messages".to_string(), Value::Array(out_messages));
    body.insert(
        "max_tokens".to_string(),
        json!(
            req.get("max_output_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(4096)
        ),
    );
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
    if let Some(tools) = req.get("tools").and_then(Value::as_array) {
        let converted: Vec<Value> = tools
            .iter()
            .filter_map(|t| {
                if t.get("type").and_then(Value::as_str) != Some("function") {
                    return None;
                }
                let name = t.get("name").and_then(Value::as_str)?;
                let mut obj = Map::new();
                obj.insert("name".to_string(), json!(name));
                if let Some(desc) = t.get("description").and_then(Value::as_str) {
                    obj.insert("description".to_string(), json!(desc));
                }
                obj.insert(
                    "input_schema".to_string(),
                    t.get("parameters")
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
                );
                Some(Value::Object(obj))
            })
            .collect();
        if !converted.is_empty() {
            body.insert("tools".to_string(), Value::Array(converted));
        }
    }

    Value::Object(body)
}

fn extract_responses_message_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

fn convert_responses_message_content(content: Option<&Value>) -> Vec<Value> {
    match content {
        Some(Value::String(s)) => vec![json!({"type": "text", "text": s})],
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| {
                let ptype = p.get("type").and_then(Value::as_str).unwrap_or("");
                match ptype {
                    "input_text" | "output_text" | "text" => Some(json!({
                        "type": "text",
                        "text": p.get("text").and_then(Value::as_str).unwrap_or("")
                    })),
                    "input_image" => {
                        let url = p.get("image_url").and_then(Value::as_str).unwrap_or("");
                        if let Some(rest) = url.strip_prefix("data:")
                            && let Some((meta, data)) = rest.split_once(";base64,")
                        {
                            return Some(json!({
                                "type": "image",
                                "source": {"type": "base64", "media_type": meta, "data": data}
                            }));
                        }
                        if !url.is_empty() {
                            return Some(json!({
                                "type": "image",
                                "source": {"type": "url", "url": url}
                            }));
                        }
                        None
                    }
                    _ => None,
                }
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn append_role_blocks(messages: &mut Vec<Value>, role: &str, blocks: Vec<Value>) {
    if let Some(last) = messages.last_mut()
        && last.get("role").and_then(Value::as_str) == Some(role)
        && let Some(arr) = last.get_mut("content").and_then(Value::as_array_mut)
    {
        arr.extend(blocks);
        return;
    }
    messages.push(json!({"role": role, "content": blocks}));
}

/// Convert a non-streaming OpenAI Responses API JSON response into an Anthropic Message payload.
pub fn openai_responses_response_to_anthropic(resp: &Value) -> Value {
    let id = resp.get("id").and_then(Value::as_str).unwrap_or("msg_resp");
    let model = resp.get("model").and_then(Value::as_str).unwrap_or("");
    let mut blocks: Vec<Value> = Vec::new();
    let mut has_tool_use = false;

    if let Some(output) = resp.get("output").and_then(Value::as_array) {
        for item in output {
            let itype = item.get("type").and_then(Value::as_str).unwrap_or("");
            match itype {
                "reasoning" => {
                    let mut thinking_text = String::new();
                    if let Some(summary) = item.get("summary").and_then(Value::as_array) {
                        for s in summary {
                            if let Some(t) = s.get("text").and_then(Value::as_str) {
                                thinking_text.push_str(t);
                            }
                        }
                    } else if let Some(content) = item.get("content").and_then(Value::as_array) {
                        for c in content {
                            if let Some(t) = c.get("text").and_then(Value::as_str) {
                                thinking_text.push_str(t);
                            }
                        }
                    }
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
                                    blocks.push(json!({"type": "text", "text": t}));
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
                    let cid = item
                        .get("call_id")
                        .or_else(|| item.get("id"))
                        .and_then(Value::as_str)
                        .unwrap_or("toolu_1");
                    let name = item.get("name").and_then(Value::as_str).unwrap_or("");
                    let args_raw = item
                        .get("arguments")
                        .and_then(Value::as_str)
                        .unwrap_or("{}");
                    let input: Value = serde_json::from_str(args_raw).unwrap_or_else(|_| json!({}));
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": cid,
                        "name": name,
                        "input": input,
                    }));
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

/// Convert an Anthropic `Message` payload into an OpenAI Responses API JSON response.
pub fn anthropic_message_to_openai_responses(msg: &Value) -> Value {
    let id = msg.get("id").and_then(Value::as_str).unwrap_or("resp_1");
    let model = msg.get("model").and_then(Value::as_str).unwrap_or("");
    let mut output: Vec<Value> = Vec::new();
    let mut text_parts: Vec<Value> = Vec::new();

    if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
        for (idx, block) in blocks.iter().enumerate() {
            let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
            match btype {
                "thinking" => {
                    let t = block.get("thinking").and_then(Value::as_str).unwrap_or("");
                    output.push(json!({
                        "id": format!("rs_{idx}"),
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": t}]
                    }));
                }
                "text" => {
                    let t = block.get("text").and_then(Value::as_str).unwrap_or("");
                    text_parts.push(json!({"type": "output_text", "text": t, "annotations": []}));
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
                    let name = block.get("name").and_then(Value::as_str).unwrap_or("");
                    let args = block
                        .get("input")
                        .map(|v| serde_json::to_string(v).unwrap_or_else(|_| "{}".to_string()))
                        .unwrap_or_else(|| "{}".to_string());
                    output.push(json!({
                        "id": format!("fc_{idx}"),
                        "type": "function_call",
                        "call_id": cid,
                        "name": name,
                        "arguments": args,
                        "status": "completed"
                    }));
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

    let usage = msg.get("usage");
    let in_tok = usage
        .and_then(|u| u.get("input_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cache_read = usage
        .and_then(|u| u.get("cache_read_input_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let out_tok = usage
        .and_then(|u| u.get("output_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let total_in = in_tok + cache_read;

    json!({
        "id": id,
        "object": "response",
        "model": model,
        "status": status,
        "incomplete_details": incomplete_details,
        "output": output,
        "usage": {
            "input_tokens": total_in,
            "input_tokens_details": {"cached_tokens": cache_read},
            "output_tokens": out_tok,
            "total_tokens": total_in + out_tok,
        }
    })
}

#[derive(Debug, Clone)]
struct OpenItem {
    block_index: usize,
    kind: &'static str,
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
    has_tool_use: bool,
    stop_reason: Option<String>,
    ledger: ResponsesOutputLedger,
}

impl ResponsesStreamAssembler {
    pub fn new(default_model: impl Into<String>) -> Self {
        Self {
            response_id: "msg_resp".to_string(),
            model: default_model.into(),
            ..Self::default()
        }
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
                            self.items_by_id.insert(
                                item_id,
                                OpenItem {
                                    block_index: idx,
                                    kind: "thinking",
                                },
                            );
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
                            self.items_by_id.insert(
                                item_id,
                                OpenItem {
                                    block_index: idx,
                                    kind: "text",
                                },
                            );
                            out.push(format_anthropic_sse(
                                "content_block_start",
                                &json!({
                                    "type": "content_block_start",
                                    "index": idx,
                                    "content_block": {"type": "text", "text": ""}
                                }),
                            ));
                        }
                        "function_call" => {
                            self.has_tool_use = true;
                            let idx = self.next_block_index;
                            self.next_block_index += 1;
                            let cid = item
                                .get("call_id")
                                .or_else(|| item.get("id"))
                                .and_then(Value::as_str)
                                .unwrap_or("toolu_1");
                            let name = item.get("name").and_then(Value::as_str).unwrap_or("");
                            self.items_by_id.insert(
                                item_id,
                                OpenItem {
                                    block_index: idx,
                                    kind: "tool_use",
                                },
                            );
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
            "response.function_call_arguments.delta" => {
                self.ensure_started(&mut out);
                let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
                if !delta.is_empty()
                    && let Some(idx) = self.find_or_open_block(payload, "tool_use", &mut out)
                {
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
            "response.output_item.done" => {
                if let Some(item) = payload.get("item")
                    && let Some(item_id) = item.get("id").and_then(Value::as_str)
                    && let Some(open) = self.items_by_id.remove(item_id)
                {
                    if open.kind == "thinking"
                        && let Some(sig) = encode_reasoning_carrier(&ReasoningCarrier {
                            origin: "openai_responses".to_string(),
                            item: item.clone(),
                        })
                    {
                        out.push(format_anthropic_sse(
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": open.block_index,
                                "delta": {"type": "signature_delta", "signature": sig}
                            }),
                        ));
                    }
                    out.push(format_anthropic_sse(
                        "content_block_stop",
                        &json!({"type": "content_block_stop", "index": open.block_index}),
                    ));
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
            "thinking" => json!({"type": "thinking", "thinking": ""}),
            "tool_use" => json!({"type": "tool_use", "id": "toolu_1", "name": "", "input": {}}),
            _ => json!({"type": "text", "text": ""}),
        };
        out.push(format_anthropic_sse(
            "content_block_start",
            &json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": cb
            }),
        ));
        self.items_by_id.insert(
            item_id,
            OpenItem {
                block_index: idx,
                kind,
            },
        );
        Some(idx)
    }
}

/// Convert a full OpenAI Responses API SSE stream into Anthropic Messages SSE frames.
pub fn openai_responses_sse_to_anthropic_sse(raw_sse: &str) -> String {
    let mut asm = ResponsesStreamAssembler::new("");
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
#[derive(Debug, Clone)]
pub struct AnthropicToOpenAIResponsesStream {
    response_id: String,
    model: String,
    input_tokens: u64,
    cache_read: u64,
    output_tokens: u64,
    block_kinds: HashMap<usize, String>,
    block_text: HashMap<usize, String>,
    block_tool: HashMap<usize, (String, String)>,
    output_items: Vec<Value>,
}

impl Default for AnthropicToOpenAIResponsesStream {
    fn default() -> Self {
        Self {
            response_id: "resp_stream".to_string(),
            model: String::new(),
            input_tokens: 0,
            cache_read: 0,
            output_tokens: 0,
            block_kinds: HashMap::new(),
            block_text: HashMap::new(),
            block_tool: HashMap::new(),
            output_items: Vec::new(),
        }
    }
}

impl AnthropicToOpenAIResponsesStream {
    /// Translate one raw Anthropic SSE frame (or chunk of events) while preserving stream state.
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
                    if let Some(id) = m.get("id").and_then(Value::as_str) {
                        self.response_id = id.to_string();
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
                    }
                }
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
                            let name = cb
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            self.block_tool.insert(idx, (call_id.clone(), name.clone()));
                            json!({
                                "id": format!("item_{idx}"),
                                "type": "function_call",
                                "call_id": call_id,
                                "name": name,
                                "arguments": ""
                            })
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
                    if !matches!(btype, "thinking" | "tool_use") {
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
                            self.block_text.entry(idx).or_default().push_str(t);
                            push_resp_event(
                                out,
                                "response.reasoning_summary_text.delta",
                                &json!({"type": "response.reasoning_summary_text.delta", "item_id": item_id, "output_index": idx, "delta": t}),
                            );
                        }
                        "input_json_delta" => {
                            let p = delta
                                .get("partial_json")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            self.block_text.entry(idx).or_default().push_str(p);
                            push_resp_event(
                                out,
                                "response.function_call_arguments.delta",
                                &json!({"type": "response.function_call_arguments.delta", "item_id": item_id, "output_index": idx, "delta": p}),
                            );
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
                    "thinking" => json!({
                        "id": item_id,
                        "type": "reasoning",
                        "summary": if text.is_empty() { json!([]) } else { json!([{"type": "summary_text", "text": text}]) },
                        "status": "completed"
                    }),
                    "tool_use" => {
                        let (call_id, name) = self
                            .block_tool
                            .get(&idx)
                            .cloned()
                            .unwrap_or_else(|| ("call_1".to_string(), String::new()));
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
                        json!({
                            "id": item_id,
                            "type": "function_call",
                            "call_id": call_id,
                            "name": name,
                            "arguments": text,
                            "status": "completed"
                        })
                    }
                    _ => {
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
                        let part = json!({"type": "output_text", "text": text, "annotations": []});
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
                if let Some(u) = payload.get("usage") {
                    self.output_tokens = u
                        .get("output_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(self.output_tokens);
                }
            }
            "message_stop" => {
                let total_in = self.input_tokens + self.cache_read;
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
                            "usage": {
                                "input_tokens": total_in,
                                "input_tokens_details": {"cached_tokens": self.cache_read},
                                "output_tokens": self.output_tokens,
                                "total_tokens": total_in + self.output_tokens
                            }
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
    let mut stream = AnthropicToOpenAIResponsesStream::default();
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
}

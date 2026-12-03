//! OpenAI Chat Completions <-> Anthropic Messages protocol translation.
//!
//! Mirrors `core/openai_chat_completions/{adapter,input,completion,stream,assembler,usage}.py`
//! and `core/openai_common/usage.py`.

use crate::anthropic::{
    OpenAIToolNameCodec, ThinkSegment, ThinkTagParser, finish_reason_to_stop_reason,
};
use crate::openai_responses::CARRIER_PREFIX;
use crate::sse::{format_anthropic_sse, parse_sse_events};
use crate::tokens::count_text_tokens;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};

/// 400 validation / conversion error from OpenAI Chat Completions ingress.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatConversionError {
    pub message: String,
    pub param: Option<String>,
    pub status: u16,
}

impl ChatConversionError {
    pub fn bad_request(message: impl Into<String>, param: Option<&str>) -> Self {
        Self {
            message: message.into(),
            param: param.map(str::to_string),
            status: 400,
        }
    }

    pub fn to_openai_error_payload(&self) -> Value {
        json!({
            "error": {
                "message": self.message,
                "type": "invalid_request_error",
                "param": self.param,
                "code": Value::Null,
            }
        })
    }
}

impl std::fmt::Display for ChatConversionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ChatConversionError {}

/// Carrier vs foreign counts for `reasoning_details` entries on an assistant turn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReasoningDetailsCounts {
    pub carrier_count: usize,
    pub other_count: usize,
}

/// Classify `reasoning_details` entries into `mcc:reasoning:v1:` carriers vs other entries.
pub fn classify_reasoning_details(details: &Value) -> ReasoningDetailsCounts {
    let mut counts = ReasoningDetailsCounts::default();
    let Some(arr) = details.as_array() else {
        return counts;
    };
    for entry in arr {
        let is_carrier = entry
            .get("data")
            .and_then(Value::as_str)
            .is_some_and(|d| d.starts_with(CARRIER_PREFIX));
        if is_carrier {
            counts.carrier_count += 1;
        } else {
            counts.other_count += 1;
        }
    }
    counts
}

/// Usage tracker for OpenAI Chat Completions <-> Anthropic Messages usage mapping.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatUsageLedger {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_input_tokens: u64,
    pub cache_creation_input_tokens: u64,
    pub reasoning_tokens: u64,
    #[serde(skip)]
    has_input_count: bool,
    #[serde(skip)]
    has_output_count: bool,
    #[serde(skip)]
    reasoning_tokens_estimate: u64,
}

impl ChatUsageLedger {
    pub fn record_openai_usage(&mut self, usage: &Value) {
        let prompt_tokens = usage
            .get("prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let completion_tokens = usage
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cached = usage
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .min(prompt_tokens);
        let cache_write = usage
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cache_write_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let reasoning = usage
            .get("completion_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .min(completion_tokens);

        self.cache_read_input_tokens = cached;
        self.cache_creation_input_tokens = cache_write;
        self.input_tokens = prompt_tokens.saturating_sub(cached + cache_write);
        self.output_tokens = completion_tokens;
        self.reasoning_tokens = reasoning;
        self.has_input_count = true;
        self.has_output_count = true;
    }

    /// Seed counts reported up front by an Anthropic `message_start` event.
    pub fn record_anthropic_message_start(&mut self, data: &Value) {
        if let Some(usage) = data.get("message").and_then(|m| m.get("usage")) {
            self.absorb_anthropic_usage(usage);
        }
    }

    /// Absorb counts reported by an Anthropic `message_delta` event.
    pub fn record_anthropic_usage_delta(&mut self, data: &Value) {
        if let Some(usage) = data.get("usage") {
            self.absorb_anthropic_usage(usage);
        }
    }

    /// Absorb an Anthropic `usage` object using Python `ChatUsageLedger.absorb` semantics.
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
            self.cache_creation_input_tokens = cache_write;
        }
    }

    /// Estimate and accumulate reasoning tokens from streamed/assembled thinking text.
    pub fn add_reasoning_text(&mut self, text: &str) {
        if !text.is_empty() {
            self.reasoning_tokens_estimate += count_text_tokens(text);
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
        if self.cache_creation_input_tokens > 0 {
            obj.insert(
                "cache_creation_input_tokens".to_string(),
                json!(self.cache_creation_input_tokens),
            );
        }
        Value::Object(obj)
    }

    /// Render OpenAI Chat `usage` object matching `core/openai_chat_completions/usage.py`.
    pub fn to_openai_usage(&self) -> Value {
        let prompt_tokens =
            self.input_tokens + self.cache_read_input_tokens + self.cache_creation_input_tokens;
        let completion_tokens = self.output_tokens;
        let mut obj = Map::new();
        obj.insert("prompt_tokens".to_string(), json!(prompt_tokens));
        obj.insert("completion_tokens".to_string(), json!(completion_tokens));
        obj.insert(
            "total_tokens".to_string(),
            json!(prompt_tokens + completion_tokens),
        );
        if self.cache_read_input_tokens > 0 {
            obj.insert(
                "prompt_tokens_details".to_string(),
                json!({"cached_tokens": self.cache_read_input_tokens}),
            );
        }
        let reasoning_tokens = self
            .reasoning_tokens_estimate
            .max(self.reasoning_tokens)
            .min(completion_tokens);
        if reasoning_tokens > 0 {
            obj.insert(
                "completion_tokens_details".to_string(),
                json!({"reasoning_tokens": reasoning_tokens}),
            );
        }
        Value::Object(obj)
    }
}

/// Validate OpenAI Chat `response_format` into `(structured_output_spec, output_config_format)`.
pub fn parse_chat_response_format(
    response_format: Option<&Value>,
) -> Result<(Option<Value>, Option<Value>), ChatConversionError> {
    let Some(rf) = response_format else {
        return Ok((None, None));
    };
    if rf.is_null() {
        return Ok((None, None));
    }
    let Some(map) = rf.as_object() else {
        return Err(ChatConversionError::bad_request(
            "response_format must be an object",
            Some("response_format"),
        ));
    };
    let Some(fmt_val) = map.get("type") else {
        return Ok((None, None));
    };
    if fmt_val.is_null() {
        return Ok((None, None));
    }
    let Some(fmt_type) = fmt_val.as_str() else {
        return Err(ChatConversionError::bad_request(
            format!(
                "Unsupported response_format type: {fmt_val}. MCC accepts text, json_object and json_schema."
            ),
            Some("response_format"),
        ));
    };
    match fmt_type {
        "text" => Ok((Some(json!({"type": "text"})), None)),
        "json_object" => Ok((Some(json!({"type": "json_object"})), None)),
        "json_schema" => {
            let Some(holder) = map.get("json_schema").and_then(Value::as_object) else {
                return Err(ChatConversionError::bad_request(
                    "response_format.json_schema must be an object",
                    Some("response_format"),
                ));
            };
            let Some(schema) = holder.get("schema").and_then(Value::as_object) else {
                return Err(ChatConversionError::bad_request(
                    "response_format.json_schema.schema must be an object",
                    Some("response_format"),
                ));
            };
            let schema_val = Value::Object(schema.clone());
            let mut spec = Map::new();
            spec.insert("type".to_string(), json!("json_schema"));
            spec.insert("schema".to_string(), schema_val.clone());
            if let Some(name) = holder.get("name").and_then(Value::as_str)
                && !name.is_empty()
            {
                spec.insert("name".to_string(), json!(name));
            }
            if let Some(strict) = holder.get("strict").and_then(Value::as_bool) {
                spec.insert("strict".to_string(), json!(strict));
            }
            if let Some(desc) = holder.get("description").and_then(Value::as_str)
                && !desc.is_empty()
            {
                spec.insert("description".to_string(), json!(desc));
            }
            let output_format = json!({
                "type": "json_schema",
                "schema": schema_val,
            });
            Ok((Some(Value::Object(spec)), Some(output_format)))
        }
        other => Err(ChatConversionError::bad_request(
            format!(
                "Unsupported response_format type: {other:?}. MCC accepts text, json_object and json_schema."
            ),
            Some("response_format"),
        )),
    }
}

/// Convert an OpenAI Chat Completions request payload into an Anthropic Messages request payload.
pub fn openai_chat_request_to_anthropic(req: &Value) -> Value {
    openai_chat_request_to_anthropic_inner(req, false)
        .unwrap_or_else(|err| err.to_openai_error_payload())
}

/// Validate and convert an OpenAI Chat Completions request payload into an Anthropic Messages payload.
pub fn try_openai_chat_request_to_anthropic(req: &Value) -> Result<Value, ChatConversionError> {
    openai_chat_request_to_anthropic_inner(req, true)
}

fn openai_chat_request_to_anthropic_inner(
    req: &Value,
    strict: bool,
) -> Result<Value, ChatConversionError> {
    if let Some(n_val) = req.get("n")
        && !n_val.is_null()
        && n_val.as_i64() != Some(1)
    {
        return Err(ChatConversionError::bad_request(
            "MCC serves one choice per request; n must be 1 or omitted.",
            Some("n"),
        ));
    }

    let mut system_parts: Vec<String> = Vec::new();
    let mut out_messages: Vec<Value> = Vec::new();
    let mut pending_tool_ids: HashSet<String> = HashSet::new();
    let mut reasoning_details_by_message: Map<String, Value> = Map::new();

    if let Some(messages) = req.get("messages").and_then(Value::as_array) {
        for msg in messages {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
            match role {
                "system" | "developer" => {
                    let text = extract_openai_text_strict(msg.get("content"), strict)?;
                    if !text.is_empty() {
                        system_parts.push(text);
                    }
                }
                "assistant" => {
                    let mut blocks = Vec::new();
                    let rc_opt = msg
                        .get("reasoning_content")
                        .or_else(|| msg.get("reasoning"))
                        .and_then(Value::as_str);
                    if let Some(rc) = rc_opt
                        && !rc.is_empty()
                    {
                        blocks.push(json!({"type": "thinking", "thinking": rc}));
                    }
                    let converted = convert_openai_content_parts(msg.get("content"), true, strict)?;
                    match converted {
                        ConvertedContent::Text(txt) => {
                            if !txt.is_empty() {
                                blocks.push(json!({"type": "text", "text": txt}));
                            }
                        }
                        ConvertedContent::Blocks(part_blocks) => {
                            blocks.extend(part_blocks);
                        }
                    }
                    if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                        for tc in tcs {
                            let id = tc.get("id").and_then(Value::as_str).unwrap_or("");
                            if strict && id.is_empty() {
                                return Err(ChatConversionError::bad_request(
                                    "tool_calls[].id is required",
                                    Some("messages"),
                                ));
                            }
                            let eff_id = if id.is_empty() { "call_1" } else { id };
                            let func = tc.get("function").unwrap_or(tc);
                            let name = func.get("name").and_then(Value::as_str).unwrap_or("");
                            if strict && name.is_empty() {
                                return Err(ChatConversionError::bad_request(
                                    "tool_calls[].function.name must be a non-empty string",
                                    Some("messages"),
                                ));
                            }
                            let input: Value = match func.get("arguments") {
                                Some(Value::String(raw_args)) if !raw_args.trim().is_empty() => {
                                    serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}))
                                }
                                Some(Value::Object(obj)) => Value::Object(obj.clone()),
                                _ => json!({}),
                            };
                            pending_tool_ids.insert(eff_id.to_string());
                            blocks.push(json!({
                                "type": "tool_use",
                                "id": eff_id,
                                "name": name,
                                "input": input,
                            }));
                        }
                    }
                    if !blocks.is_empty() || rc_opt.is_some_and(|s| !s.is_empty()) {
                        let mut amsg = Map::new();
                        amsg.insert("role".to_string(), json!("assistant"));
                        amsg.insert("content".to_string(), Value::Array(blocks));
                        if let Some(rc) = rc_opt {
                            amsg.insert("reasoning_content".to_string(), json!(rc));
                        }
                        let msg_idx = out_messages.len();
                        out_messages.push(Value::Object(amsg));
                        if let Some(details) =
                            msg.get("reasoning_details").and_then(Value::as_array)
                        {
                            let copied: Vec<Value> =
                                details.iter().filter(|d| d.is_object()).cloned().collect();
                            if !copied.is_empty() {
                                reasoning_details_by_message
                                    .insert(msg_idx.to_string(), Value::Array(copied));
                            }
                        }
                    }
                }
                "tool" => {
                    let call_id = msg
                        .get("tool_call_id")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if strict && call_id.is_empty() {
                        return Err(ChatConversionError::bad_request(
                            "A tool message requires tool_call_id",
                            Some("messages"),
                        ));
                    }
                    if !strict || pending_tool_ids.contains(call_id) {
                        pending_tool_ids.remove(call_id);
                        let content = convert_tool_result_content(msg.get("content"), strict)?;
                        let block = json!({
                            "type": "tool_result",
                            "tool_use_id": call_id,
                            "content": content,
                        });
                        append_tool_result_or_push(&mut out_messages, block);
                    }
                }
                "user" => {
                    let converted =
                        convert_openai_content_parts(msg.get("content"), false, strict)?;
                    match converted {
                        ConvertedContent::Text(s) => {
                            out_messages.push(json!({"role": "user", "content": s}));
                        }
                        ConvertedContent::Blocks(blocks) => {
                            out_messages.push(json!({"role": "user", "content": blocks}));
                        }
                    }
                }
                other => {
                    if strict {
                        return Err(ChatConversionError::bad_request(
                            format!("Unsupported message role: {other:?}"),
                            Some("messages"),
                        ));
                    }
                    let blocks = convert_openai_user_content(msg.get("content"));
                    for b in blocks {
                        append_to_last_user_or_push(&mut out_messages, b);
                    }
                }
            }
        }
    }

    let (structured_spec, output_fmt) = parse_chat_response_format(req.get("response_format"))?;

    if strict && out_messages.is_empty() {
        return Err(ChatConversionError::bad_request(
            "messages must contain at least one user or assistant turn",
            Some("messages"),
        ));
    }

    let model = req.get("model").and_then(Value::as_str).unwrap_or("");
    if strict && model.trim().is_empty() {
        return Err(ChatConversionError::bad_request(
            "model must be a non-empty string",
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

    let max_tokens = req
        .get("max_completion_tokens")
        .or_else(|| req.get("max_tokens"))
        .and_then(Value::as_u64);
    if let Some(mt) = max_tokens {
        body.insert("max_tokens".to_string(), json!(mt));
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
    if let Some(stop) = req.get("stop")
        && !stop.is_null()
    {
        match stop {
            Value::String(s) if !s.is_empty() => {
                body.insert("stop_sequences".to_string(), json!([s]));
            }
            Value::Array(arr) => {
                let strs: Vec<Value> = arr
                    .iter()
                    .filter_map(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(|s| json!(s))
                    .collect();
                if !strs.is_empty() {
                    body.insert("stop_sequences".to_string(), Value::Array(strs));
                }
            }
            Value::String(_) => {}
            _ if strict => {
                return Err(ChatConversionError::bad_request(
                    "stop must be a string or a list of strings",
                    Some("stop"),
                ));
            }
            _ => {}
        }
    }

    let mut meta = req
        .get("metadata")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if let Some(user_str) = req.get("user").and_then(Value::as_str)
        && !user_str.is_empty()
    {
        meta.entry("user_id".to_string())
            .or_insert_with(|| json!(user_str));
    }
    if !meta.is_empty() {
        body.insert("metadata".to_string(), Value::Object(meta));
    }

    let mut output_config = Map::new();
    if let Some(effort) = extract_chat_reasoning_effort(req) {
        output_config.insert("effort".to_string(), json!(effort));
    } else if let Some(max_tok) = req
        .get("reasoning")
        .and_then(|r| r.get("max_tokens"))
        .and_then(Value::as_u64)
        && max_tok > 0
    {
        body.insert(
            "thinking".to_string(),
            json!({"type": "enabled", "budget_tokens": max_tok}),
        );
    }

    if let Some(spec) = structured_spec {
        body.insert("structured_output_spec".to_string(), spec);
    }
    if let Some(fmt) = output_fmt {
        output_config.insert("format".to_string(), fmt);
    }
    if !output_config.is_empty() {
        body.insert("output_config".to_string(), Value::Object(output_config));
    }

    let converted_tools: Vec<Value> = req
        .get("tools")
        .and_then(Value::as_array)
        .map(|tools| {
            tools
                .iter()
                .filter_map(|t| {
                    let func = t.get("function")?;
                    let name = func.get("name").and_then(Value::as_str)?;
                    let mut tool_obj = Map::new();
                    tool_obj.insert("name".to_string(), json!(name));
                    if let Some(desc) = func.get("description").and_then(Value::as_str) {
                        tool_obj.insert("description".to_string(), json!(desc));
                    }
                    let schema = func
                        .get("parameters")
                        .cloned()
                        .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
                    tool_obj.insert("input_schema".to_string(), schema);
                    if let Some(strict_flag) = func.get("strict").and_then(Value::as_bool) {
                        tool_obj.insert("strict".to_string(), json!(strict_flag));
                    }
                    Some(Value::Object(tool_obj))
                })
                .collect()
        })
        .unwrap_or_default();

    let raw_tc = req.get("tool_choice");
    let forbids_tools = raw_tc.is_some_and(|tc| {
        tc.as_str() == Some("none") || tc.get("type").and_then(Value::as_str) == Some("none")
    });
    let history_has_tools = out_messages.iter().any(|m| {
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
    });

    if forbids_tools && history_has_tools {
        body.insert(
            "tools".to_string(),
            Value::Array(synthesize_missing_history_tools(
                &out_messages,
                &converted_tools,
            )),
        );
        body.insert("tool_choice".to_string(), json!({"type": "none"}));
    } else if !converted_tools.is_empty() && !forbids_tools {
        body.insert("tools".to_string(), Value::Array(converted_tools));
        let parallel_tool_calls = req.get("parallel_tool_calls").and_then(Value::as_bool);
        let mut mapped = convert_chat_tool_choice(raw_tc);
        if parallel_tool_calls == Some(false) {
            let base = mapped.take().unwrap_or_else(|| json!({"type": "auto"}));
            if let Some(mut obj) = base.as_object().cloned() {
                obj.insert("disable_parallel_tool_use".to_string(), json!(true));
                mapped = Some(Value::Object(obj));
            }
        }
        if let Some(m) = mapped {
            body.insert("tool_choice".to_string(), m);
        }
    }

    let envelope = build_chat_envelope(req, &reasoning_details_by_message);
    if !envelope.is_empty() {
        body.insert("chat_envelope".to_string(), Value::Object(envelope));
    }

    Ok(Value::Object(body))
}

fn extract_chat_reasoning_effort(req: &Value) -> Option<String> {
    if let Some(effort) = req.get("reasoning_effort").and_then(Value::as_str) {
        let trimmed = effort.trim().to_ascii_lowercase();
        if !trimmed.is_empty() {
            return Some(trimmed);
        }
    }
    if let Some(effort) = req
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(Value::as_str)
    {
        let trimmed = effort.trim().to_ascii_lowercase();
        if !trimmed.is_empty() {
            return Some(trimmed);
        }
    }
    None
}

fn convert_chat_tool_choice(raw_tc: Option<&Value>) -> Option<Value> {
    let tc = raw_tc?;
    match tc {
        Value::String(s) => match s.as_str() {
            "auto" => Some(json!({"type": "auto"})),
            "required" => Some(json!({"type": "any"})),
            "none" => Some(json!({"type": "none"})),
            _ => None,
        },
        Value::Object(map) => map
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .map(|name| json!({"type": "tool", "name": name})),
        _ => None,
    }
}

fn synthesize_missing_history_tools(messages: &[Value], tools: &[Value]) -> Vec<Value> {
    let mut result: Vec<Value> = tools.to_vec();
    let mut seen: HashSet<String> = result
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .map(str::to_string)
        .collect();
    for msg in messages {
        if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
            for b in blocks {
                if b.get("type").and_then(Value::as_str) == Some("tool_use")
                    && let Some(name) = b.get("name").and_then(Value::as_str)
                    && !name.is_empty()
                    && seen.insert(name.to_string())
                {
                    result.push(json!({
                        "name": name,
                        "input_schema": {"type": "object", "properties": {}},
                    }));
                }
            }
        }
    }
    result
}

fn build_chat_envelope(
    req: &Value,
    reasoning_details_by_message: &Map<String, Value>,
) -> Map<String, Value> {
    let mut env = Map::new();
    for key in [
        "seed",
        "frequency_penalty",
        "presence_penalty",
        "logprobs",
        "top_logprobs",
        "store",
    ] {
        if let Some(v) = req.get(key)
            && !v.is_null()
        {
            env.insert(key.to_string(), v.clone());
        }
    }
    for key in ["service_tier", "prompt_cache_key"] {
        if let Some(s) = req.get(key).and_then(Value::as_str)
            && !s.is_empty()
        {
            env.insert(key.to_string(), json!(s));
        }
    }
    if let Some(ptc) = req.get("parallel_tool_calls").and_then(Value::as_bool) {
        env.insert("parallel_tool_calls".to_string(), json!(ptc));
    }
    if !reasoning_details_by_message.is_empty() {
        env.insert(
            "reasoning_details_by_message".to_string(),
            Value::Object(reasoning_details_by_message.clone()),
        );
    }
    env
}

enum ConvertedContent {
    Text(String),
    Blocks(Vec<Value>),
}

pub(crate) fn is_http_url(url: &str) -> bool {
    let lower = url.trim().to_ascii_lowercase();
    lower.starts_with("http://") || lower.starts_with("https://")
}

pub(crate) fn parse_pdf_data_url(
    url: &str,
    error_context: &str,
) -> Result<(String, String), ChatConversionError> {
    let Some(rest) = url.strip_prefix("data:") else {
        return Err(ChatConversionError::bad_request(
            format!("{error_context} must be a data:application/pdf;base64,... URL"),
            Some("messages"),
        ));
    };
    let Some((header, data)) = rest.split_once(',') else {
        return Err(ChatConversionError::bad_request(
            format!("{error_context} is a malformed data URL"),
            Some("messages"),
        ));
    };
    let Some(media_raw) = header.strip_suffix(";base64") else {
        return Err(ChatConversionError::bad_request(
            format!("Only base64 data URLs are supported for {error_context}"),
            Some("messages"),
        ));
    };
    let media_type = media_raw.trim().to_ascii_lowercase();
    if media_type != "application/pdf" {
        return Err(ChatConversionError::bad_request(
            format!(
                "Unsupported document media type {media_type:?} in {error_context}; MCC accepts application/pdf."
            ),
            Some("messages"),
        ));
    }
    if data.is_empty() || STANDARD.decode(data.as_bytes()).is_err() {
        return Err(ChatConversionError::bad_request(
            format!("{error_context} data URL payload is not valid base64"),
            Some("messages"),
        ));
    }
    Ok((media_type, data.to_string()))
}

fn parse_image_part(part: &Value, strict: bool) -> Result<Option<Value>, ChatConversionError> {
    let iu = part.get("image_url");
    let url = iu
        .and_then(|v| v.get("url").or(Some(v)))
        .and_then(Value::as_str)
        .unwrap_or("");
    if url.is_empty() {
        if strict {
            return Err(ChatConversionError::bad_request(
                "image_url.url must be a non-empty string",
                Some("messages"),
            ));
        }
        return Ok(None);
    }
    let detail = iu
        .and_then(|v| v.get("detail"))
        .or_else(|| part.get("detail"))
        .and_then(Value::as_str);

    let mut block = if let Some(rest) = url.strip_prefix("data:") {
        let Some((header, data)) = rest.split_once(',') else {
            if strict {
                return Err(ChatConversionError::bad_request(
                    "image_url.url is a malformed data URL",
                    Some("messages"),
                ));
            }
            return Ok(None);
        };
        let Some(media_raw) = header.strip_suffix(";base64") else {
            if strict {
                return Err(ChatConversionError::bad_request(
                    "Only base64 data URLs are supported for image_url",
                    Some("messages"),
                ));
            }
            return Ok(None);
        };
        let media = if media_raw.is_empty() {
            "image/png"
        } else {
            media_raw
        };
        if strict && STANDARD.decode(data.as_bytes()).is_err() {
            return Err(ChatConversionError::bad_request(
                "image_url data URL payload is not valid base64",
                Some("messages"),
            ));
        }
        let mut obj = Map::new();
        obj.insert("type".to_string(), json!("image"));
        obj.insert(
            "source".to_string(),
            json!({"type": "base64", "media_type": media, "data": data}),
        );
        obj
    } else if is_http_url(url) {
        let mut obj = Map::new();
        obj.insert("type".to_string(), json!("image"));
        obj.insert("source".to_string(), json!({"type": "url", "url": url}));
        obj
    } else if strict {
        return Err(ChatConversionError::bad_request(
            "image_url.url must be a base64 data URL or an http(s) URL",
            Some("messages"),
        ));
    } else {
        return Ok(None);
    };

    if let Some(d) = detail
        && (d == "low" || d == "high")
    {
        block.insert("detail".to_string(), json!(d));
    }
    Ok(Some(Value::Object(block)))
}

fn parse_file_part(part: &Value, strict: bool) -> Result<Option<Value>, ChatConversionError> {
    let Some(file_obj) = part.get("file").and_then(Value::as_object) else {
        if strict {
            return Err(ChatConversionError::bad_request(
                "file content part requires a file object",
                Some("messages"),
            ));
        }
        return Ok(None);
    };
    let source = if let Some(file_data) = file_obj
        .get("file_data")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        match parse_pdf_data_url(file_data, "file.file_data") {
            Ok((media_type, data)) => {
                json!({"type": "base64", "media_type": media_type, "data": data})
            }
            Err(e) if strict => return Err(e),
            Err(_) => return Ok(None),
        }
    } else if let Some(file_url) = file_obj
        .get("file_url")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        if !is_http_url(file_url) {
            if strict {
                return Err(ChatConversionError::bad_request(
                    "file.file_url must be an http(s) URL",
                    Some("messages"),
                ));
            }
            return Ok(None);
        }
        json!({"type": "url", "url": file_url})
    } else {
        if strict {
            if let Some(file_id) = file_obj
                .get("file_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                return Err(ChatConversionError::bad_request(
                    format!(
                        "file_id {file_id:?} is not supported: MCC has no Files API to read it from. Send the file inline as file.file_data or an http(s) file.file_url."
                    ),
                    Some("messages"),
                ));
            }
            return Err(ChatConversionError::bad_request(
                "file requires file.file_data (a base64 PDF data URL) or an http(s) file.file_url",
                Some("messages"),
            ));
        }
        return Ok(None);
    };
    let mut block = Map::new();
    block.insert("type".to_string(), json!("document"));
    block.insert("source".to_string(), source);
    if let Some(filename) = file_obj
        .get("filename")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        block.insert("title".to_string(), json!(filename));
    }
    Ok(Some(Value::Object(block)))
}

fn convert_openai_content_parts(
    content: Option<&Value>,
    allow_empty: bool,
    strict: bool,
) -> Result<ConvertedContent, ChatConversionError> {
    let Some(c) = content else {
        if allow_empty || !strict {
            return Ok(ConvertedContent::Text(String::new()));
        }
        return Err(ChatConversionError::bad_request(
            "message content must not be null",
            Some("messages"),
        ));
    };
    match c {
        Value::Null => {
            if allow_empty || !strict {
                Ok(ConvertedContent::Text(String::new()))
            } else {
                Err(ChatConversionError::bad_request(
                    "message content must not be null",
                    Some("messages"),
                ))
            }
        }
        Value::String(s) => Ok(ConvertedContent::Text(s.clone())),
        Value::Array(parts) => {
            let mut blocks = Vec::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    blocks.push(json!({"type": "text", "text": s}));
                    continue;
                }
                if !p.is_object() {
                    if strict {
                        return Err(ChatConversionError::bad_request(
                            "Unsupported content part",
                            Some("messages"),
                        ));
                    }
                    continue;
                }
                let ptype = p.get("type").and_then(Value::as_str).unwrap_or("");
                match ptype {
                    "text" | "input_text" | "output_text" => {
                        let t = p.get("text").and_then(Value::as_str).unwrap_or("");
                        blocks.push(json!({"type": "text", "text": t}));
                    }
                    "refusal" => {
                        let r = p.get("refusal").and_then(Value::as_str).unwrap_or("");
                        blocks.push(json!({"type": "text", "text": r}));
                    }
                    "image_url" => {
                        if let Some(img) = parse_image_part(p, strict)? {
                            blocks.push(img);
                        }
                    }
                    "file" => {
                        if let Some(doc) = parse_file_part(p, strict)? {
                            blocks.push(doc);
                        }
                    }
                    other => {
                        if strict {
                            return Err(ChatConversionError::bad_request(
                                format!(
                                    "Unsupported content part type: {other:?}. MCC accepts text, image_url, and file parts on /v1/chat/completions."
                                ),
                                Some("messages"),
                            ));
                        }
                    }
                }
            }
            Ok(ConvertedContent::Blocks(blocks))
        }
        _ => {
            if strict {
                Err(ChatConversionError::bad_request(
                    "Unsupported message content",
                    Some("messages"),
                ))
            } else {
                Ok(ConvertedContent::Text(String::new()))
            }
        }
    }
}

fn extract_openai_text_strict(
    content: Option<&Value>,
    strict: bool,
) -> Result<String, ChatConversionError> {
    match convert_openai_content_parts(content, true, strict)? {
        ConvertedContent::Text(s) => Ok(s),
        ConvertedContent::Blocks(blocks) => Ok(blocks
            .into_iter()
            .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|b| b.get("text").and_then(Value::as_str).map(str::to_string))
            .collect::<Vec<_>>()
            .join("\n")),
    }
}

fn convert_tool_result_content(
    content: Option<&Value>,
    strict: bool,
) -> Result<Value, ChatConversionError> {
    match convert_openai_content_parts(content, true, strict)? {
        ConvertedContent::Text(s) => Ok(json!(s)),
        ConvertedContent::Blocks(blocks) => {
            let has_media = blocks.iter().any(|b| {
                matches!(
                    b.get("type").and_then(Value::as_str),
                    Some("image" | "document")
                )
            });
            if !has_media {
                let joined = blocks
                    .into_iter()
                    .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                    .filter_map(|b| b.get("text").and_then(Value::as_str).map(str::to_string))
                    .collect::<Vec<_>>()
                    .join("\n");
                Ok(json!(joined))
            } else {
                Ok(Value::Array(blocks))
            }
        }
    }
}

fn append_tool_result_or_push(messages: &mut Vec<Value>, block: Value) {
    if let Some(last) = messages.last_mut()
        && last.get("role").and_then(Value::as_str) == Some("user")
        && let Some(arr) = last.get_mut("content").and_then(Value::as_array_mut)
        && !arr.is_empty()
        && arr
            .iter()
            .all(|existing| existing.get("type").and_then(Value::as_str) == Some("tool_result"))
    {
        arr.push(block);
        return;
    }
    messages.push(json!({"role": "user", "content": [block]}));
}

fn convert_openai_user_content(content: Option<&Value>) -> Vec<Value> {
    match convert_openai_content_parts(content, true, false) {
        Ok(ConvertedContent::Text(s)) => vec![json!({"type": "text", "text": s})],
        Ok(ConvertedContent::Blocks(b)) => b,
        Err(_) => Vec::new(),
    }
}

fn append_to_last_user_or_push(messages: &mut Vec<Value>, block: Value) {
    if let Some(last) = messages.last_mut()
        && last.get("role").and_then(Value::as_str) == Some("user")
        && let Some(arr) = last.get_mut("content").and_then(Value::as_array_mut)
    {
        arr.push(block);
        return;
    }
    messages.push(json!({"role": "user", "content": [block]}));
}

/// Convert a non-streaming OpenAI Chat Completion JSON response into an Anthropic Message payload.
pub fn openai_chat_response_to_anthropic(resp: &Value) -> Value {
    openai_chat_response_to_anthropic_with_codec(resp, None)
}

/// Convert a non-streaming OpenAI Chat Completion JSON response into an Anthropic Message payload,
/// decoding any aliased tool names using `codec`.
pub fn openai_chat_response_to_anthropic_with_codec(
    resp: &Value,
    codec: Option<&OpenAIToolNameCodec>,
) -> Value {
    let id = resp.get("id").and_then(Value::as_str).unwrap_or("msg_chat");
    let model = resp.get("model").and_then(Value::as_str).unwrap_or("");
    let choice = resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first());

    let mut content_blocks: Vec<Value> = Vec::new();
    let mut finish_reason: Option<&str> = None;

    if let Some(ch) = choice {
        finish_reason = ch.get("finish_reason").and_then(Value::as_str);
        if let Some(msg) = ch.get("message") {
            if let Some(rc) = msg
                .get("reasoning_content")
                .or_else(|| msg.get("reasoning"))
                .and_then(Value::as_str)
                && !rc.is_empty()
            {
                content_blocks.push(json!({"type": "thinking", "thinking": rc}));
            }
            if let Some(text) = msg.get("content").and_then(Value::as_str)
                && !text.is_empty()
            {
                for seg in ThinkTagParser::parse_complete(text) {
                    match seg {
                        ThinkSegment::Thinking(t) => {
                            content_blocks.push(json!({"type": "thinking", "thinking": t}));
                        }
                        ThinkSegment::Text(t) => {
                            content_blocks.push(json!({"type": "text", "text": t}));
                        }
                    }
                }
            }
            if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    let tid = tc.get("id").and_then(Value::as_str).unwrap_or("toolu_1");
                    let func = tc.get("function");
                    let raw_name = func
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let name = codec.map_or(raw_name, |c| c.decode(raw_name));
                    let args_raw = func
                        .and_then(|f| f.get("arguments"))
                        .and_then(Value::as_str)
                        .unwrap_or("{}");
                    let input: Value = serde_json::from_str(args_raw).unwrap_or_else(|_| json!({}));
                    let mut tb = Map::new();
                    tb.insert("type".to_string(), json!("tool_use"));
                    tb.insert("id".to_string(), json!(tid));
                    tb.insert("name".to_string(), json!(name));
                    tb.insert("input".to_string(), input);
                    if let Some(extra) = tc.get("extra_content").and_then(Value::as_object)
                        && !extra.is_empty()
                    {
                        tb.insert("extra_content".to_string(), Value::Object(extra.clone()));
                    }
                    content_blocks.push(Value::Object(tb));
                }
            }
        }
    }

    let mut usage_ledger = ChatUsageLedger::default();
    if let Some(u) = resp.get("usage") {
        usage_ledger.record_openai_usage(u);
    }
    let has_tool_use = content_blocks
        .iter()
        .any(|b| b.get("type").and_then(Value::as_str) == Some("tool_use"));
    let stop_reason = if has_tool_use && matches!(finish_reason, None | Some("stop")) {
        "tool_use"
    } else {
        finish_reason_to_stop_reason(finish_reason)
    };

    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": usage_ledger.to_anthropic_usage(),
    })
}

/// Incremental OpenAI Chat Completions SSE -> Anthropic Messages SSE state machine.
#[derive(Debug, Clone, Default)]
pub struct ChatCompletionsStreamAssembler {
    pub message_id: String,
    pub model: String,
    started: bool,
    finished: bool,
    next_block_index: usize,
    active_block_kind: Option<&'static str>,
    active_block_index: Option<usize>,
    open_tool_blocks: Vec<usize>,
    tool_block_by_tc_index: HashMap<usize, usize>,
    finish_reason: Option<String>,
    usage: ChatUsageLedger,
    think_parser: ThinkTagParser,
    tool_name_codec: Option<OpenAIToolNameCodec>,
}

impl ChatCompletionsStreamAssembler {
    pub fn new(default_model: impl Into<String>) -> Self {
        Self::with_codec(default_model, None)
    }

    /// Construct a stream assembler that restores aliased tool names using `codec`.
    pub fn with_codec(
        default_model: impl Into<String>,
        codec: Option<OpenAIToolNameCodec>,
    ) -> Self {
        Self {
            message_id: "msg_stream".to_string(),
            model: default_model.into(),
            tool_name_codec: codec,
            ..Self::default()
        }
    }

    /// Install or replace the tool-name codec used to decode streamed tool names.
    pub fn set_tool_name_codec(&mut self, codec: OpenAIToolNameCodec) {
        self.tool_name_codec = Some(codec);
    }

    /// Consume one parsed OpenAI Chat JSON chunk and emit zero or more Anthropic SSE frames.
    pub fn push_chunk(&mut self, chunk: &Value) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(id) = chunk.get("id").and_then(Value::as_str)
            && !id.is_empty()
        {
            self.message_id = id.to_string();
        }
        if let Some(m) = chunk.get("model").and_then(Value::as_str)
            && !m.is_empty()
        {
            self.model = m.to_string();
        }
        if let Some(u) = chunk.get("usage")
            && !u.is_null()
        {
            self.usage.record_openai_usage(u);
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
                        "usage": {"input_tokens": self.usage.input_tokens, "output_tokens": 0}
                    }
                }),
            ));
        }

        if let Some(choice) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
        {
            if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                self.finish_reason = Some(fr.to_string());
            }
            if let Some(delta) = choice.get("delta") {
                if let Some(rc) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                    && !rc.is_empty()
                {
                    self.emit_thinking(rc, &mut out);
                }
                if let Some(text) = delta.get("content").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    let segs = self.think_parser.push(text);
                    for seg in segs {
                        match seg {
                            ThinkSegment::Thinking(t) => self.emit_thinking(&t, &mut out),
                            ThinkSegment::Text(t) => self.emit_text(&t, &mut out),
                        }
                    }
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        let tc_idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                        if !self.tool_block_by_tc_index.contains_key(&tc_idx) {
                            let segs = self.think_parser.flush();
                            for seg in segs {
                                match seg {
                                    ThinkSegment::Thinking(t) => self.emit_thinking(&t, &mut out),
                                    ThinkSegment::Text(t) => self.emit_text(&t, &mut out),
                                }
                            }
                            if self.active_block_kind != Some("tool_use") {
                                self.close_active_block(&mut out);
                            }
                            let block_idx = self.next_block_index;
                            self.next_block_index += 1;
                            self.tool_block_by_tc_index.insert(tc_idx, block_idx);
                            self.open_tool_blocks.push(block_idx);
                            let tid = tc.get("id").and_then(Value::as_str).unwrap_or("toolu_1");
                            let raw_name = tc
                                .get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let name = self
                                .tool_name_codec
                                .as_ref()
                                .map_or(raw_name, |c| c.decode(raw_name));
                            let mut cb = Map::new();
                            cb.insert("type".to_string(), json!("tool_use"));
                            cb.insert("id".to_string(), json!(tid));
                            cb.insert("name".to_string(), json!(name));
                            cb.insert("input".to_string(), json!({}));
                            if let Some(extra) = tc.get("extra_content").and_then(Value::as_object)
                                && !extra.is_empty()
                            {
                                cb.insert(
                                    "extra_content".to_string(),
                                    Value::Object(extra.clone()),
                                );
                            }
                            out.push(format_anthropic_sse(
                                "content_block_start",
                                &json!({
                                    "type": "content_block_start",
                                    "index": block_idx,
                                    "content_block": Value::Object(cb),
                                }),
                            ));
                            self.active_block_kind = Some("tool_use");
                            self.active_block_index = None;
                        }
                        if let Some(args) = tc
                            .get("function")
                            .and_then(|f| f.get("arguments"))
                            .and_then(Value::as_str)
                            && !args.is_empty()
                        {
                            let block_idx = self.tool_block_by_tc_index[&tc_idx];
                            out.push(format_anthropic_sse(
                                "content_block_delta",
                                &json!({
                                    "type": "content_block_delta",
                                    "index": block_idx,
                                    "delta": {
                                        "type": "input_json_delta",
                                        "partial_json": args
                                    }
                                }),
                            ));
                        }
                    }
                }
            }
        }
        out
    }

    /// Finalize the stream and emit closing `content_block_stop`, `message_delta`, `message_stop`.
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
        let segs = self.think_parser.flush();
        for seg in segs {
            match seg {
                ThinkSegment::Thinking(t) => self.emit_thinking(&t, &mut out),
                ThinkSegment::Text(t) => self.emit_text(&t, &mut out),
            }
        }
        self.close_active_block(&mut out);

        let stop_reason = if !self.tool_block_by_tc_index.is_empty()
            && matches!(self.finish_reason.as_deref(), None | Some("stop"))
        {
            "tool_use"
        } else {
            finish_reason_to_stop_reason(self.finish_reason.as_deref())
        };
        out.push(format_anthropic_sse(
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": Value::Null
                },
                "usage": self.usage.to_anthropic_usage()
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
        for idx in self.open_tool_blocks.drain(..) {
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

/// Translate an entire OpenAI Chat Completions SSE stream into Anthropic Messages SSE frames.
pub fn openai_chat_sse_to_anthropic_sse(raw_sse: &str) -> String {
    openai_chat_sse_to_anthropic_sse_with_codec(raw_sse, None)
}

/// Translate an entire OpenAI Chat Completions SSE stream into Anthropic Messages SSE frames,
/// decoding aliased tool names using `codec`.
pub fn openai_chat_sse_to_anthropic_sse_with_codec(
    raw_sse: &str,
    codec: Option<OpenAIToolNameCodec>,
) -> String {
    let mut asm = ChatCompletionsStreamAssembler::with_codec("", codec);
    let mut frames = Vec::new();
    for ev in parse_sse_events(raw_sse) {
        if ev.data.trim() == "[DONE]" {
            frames.extend(asm.finish());
            break;
        }
        if let Some(chunk) = ev.data_json() {
            frames.extend(asm.push_chunk(&chunk));
        }
    }
    frames.extend(asm.finish());
    frames.concat()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anthropic::{anthropic_message_to_openai_chat, anthropic_sse_to_openai_chat_sse};
    use crate::sse::aggregate_anthropic_sse_to_message;

    #[test]
    fn round_trips_response_and_sse_between_anthropic_and_openai_chat() {
        let msg = json!({
            "id": "msg_99",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5",
            "content": [
                {"type": "thinking", "thinking": "pondering"},
                {"type": "text", "text": "Done!"},
                {"type": "tool_use", "id": "tu_7", "name": "lookup", "input": {"k": "v"}}
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 100, "cache_read_input_tokens": 40, "output_tokens": 25}
        });
        let chat = anthropic_message_to_openai_chat(&msg);
        let back = openai_chat_response_to_anthropic(&chat);
        assert_eq!(back["stop_reason"], "tool_use");
        assert_eq!(back["usage"]["input_tokens"], 100);
        assert_eq!(back["usage"]["cache_read_input_tokens"], 40);
        assert_eq!(back["content"][2]["name"], "lookup");

        let chat_sse = concat!(
            "data: {\"id\":\"c1\",\"model\":\"m1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"plan\"}}]}\n\n",
            "data: {\"id\":\"c1\",\"model\":\"m1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi\"}}]}\n\n",
            "data: {\"id\":\"c1\",\"model\":\"m1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get\",\"arguments\":\"{\\\"x\\\":1}\"}}]}}]}\n\n",
            "data: {\"id\":\"c1\",\"model\":\"m1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5}}\n\n",
            "data: [DONE]\n\n"
        );
        let anth_sse = openai_chat_sse_to_anthropic_sse(chat_sse);
        let agg = aggregate_anthropic_sse_to_message(&anth_sse);
        assert_eq!(agg["stop_reason"], "tool_use");
        assert_eq!(agg["content"][0]["thinking"], "plan");
        assert_eq!(agg["content"][1]["text"], "Hi");
        assert_eq!(agg["content"][2]["input"]["x"], 1);

        let re_chat = anthropic_sse_to_openai_chat_sse(&anth_sse);
        assert!(re_chat.contains("data: [DONE]"));
        assert!(re_chat.contains("\"finish_reason\":\"tool_calls\""));
    }

    #[test]
    fn decodes_aliased_tool_names_on_response_and_sse_and_validates_request() {
        let long_name = format!(
            "mcp__playwright__browser_take_very_detailed_screenshot_{}",
            "extra_".repeat(6)
        );
        let mut codec = OpenAIToolNameCodec::from_names([long_name.as_str()], 64);
        assert!(codec.has_aliases());
        let wire_name = codec.encode(&long_name);
        assert_ne!(wire_name, long_name);

        let chat_resp = json!({
            "id": "chatcmpl_1",
            "model": "gpt-5",
            "choices": [{
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": wire_name, "arguments": "{\"fullPage\":true}"}
                    }]
                }
            }],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4}
        });
        let anth_resp = openai_chat_response_to_anthropic_with_codec(&chat_resp, Some(&codec));
        assert_eq!(anth_resp["content"][0]["name"], long_name);

        let chat_sse = format!(
            "data: {{\"id\":\"c_alias\",\"model\":\"gpt-5\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"tool_calls\":[{{\"index\":0,\"id\":\"call_2\",\"type\":\"function\",\"function\":{{\"name\":\"{wire_name}\",\"arguments\":\"{{\\\"x\\\":1}}\"}}}}]}}}}]}}\n\n\
             data: {{\"id\":\"c_alias\",\"model\":\"gpt-5\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"tool_calls\"}}],\"usage\":{{\"prompt_tokens\":10,\"completion_tokens\":3}}}}\n\n\
             data: [DONE]\n\n"
        );
        let anth_sse = openai_chat_sse_to_anthropic_sse_with_codec(&chat_sse, Some(codec));
        let agg = aggregate_anthropic_sse_to_message(&anth_sse);
        assert_eq!(agg["content"][0]["name"], long_name);
        assert_eq!(agg["content"][0]["input"]["x"], 1);

        // n != 1 rejected with 400
        let bad_n =
            json!({"model": "gpt-5", "n": 2, "messages": [{"role": "user", "content": "hi"}]});
        let err = try_openai_chat_request_to_anthropic(&bad_n).unwrap_err();
        assert_eq!(err.status, 400);
        assert_eq!(err.param.as_deref(), Some("n"));

        // response_format, parallel_tool_calls, service_tier, prompt_cache_key, PDF file
        let rich_req = json!({
            "model": "gpt-5",
            "n": 1,
            "parallel_tool_calls": false,
            "service_tier": "priority",
            "prompt_cache_key": "sess-9",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "out",
                    "strict": true,
                    "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}
                }
            },
            "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Check"},
                    {"type": "file", "file": {"filename": "doc.pdf", "file_data": "data:application/pdf;base64,JVBERi0="}}
                ]
            }]
        });
        let parsed = try_openai_chat_request_to_anthropic(&rich_req).unwrap();
        assert_eq!(parsed["structured_output_spec"]["type"], "json_schema");
        assert_eq!(parsed["output_config"]["format"]["type"], "json_schema");
        assert_eq!(parsed["tool_choice"]["disable_parallel_tool_use"], true);
        assert_eq!(parsed["chat_envelope"]["service_tier"], "priority");
        assert_eq!(parsed["chat_envelope"]["prompt_cache_key"], "sess-9");
        assert_eq!(parsed["messages"][0]["content"][1]["type"], "document");
        assert_eq!(parsed["messages"][0]["content"][1]["title"], "doc.pdf");
    }

    #[test]
    fn chat_usage_ledger_caps_reasoning_tokens_at_completion_tokens() {
        let mut ledger = ChatUsageLedger::default();
        ledger.absorb_anthropic_usage(&json!({
            "input_tokens": 50,
            "cache_read_input_tokens": 20,
            "output_tokens": 3
        }));
        ledger.add_reasoning_text("This is a very long reasoning chain with many tokens inside it");
        let usage = ledger.to_openai_usage();
        assert_eq!(usage["prompt_tokens"], 70);
        assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 20);
        assert_eq!(usage["completion_tokens"], 3);
        assert_eq!(usage["completion_tokens_details"]["reasoning_tokens"], 3);
    }
}

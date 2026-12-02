//! OpenAI Chat Completions <-> Anthropic Messages protocol translation.
//!
//! Mirrors `core/openai_chat_completions/{adapter,input,completion,stream,assembler,usage}.py`
//! and `core/openai_common/usage.py`.

use crate::anthropic::{ThinkSegment, ThinkTagParser, finish_reason_to_stop_reason};
use crate::sse::{format_anthropic_sse, parse_sse_events};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::HashMap;

/// Usage tracker for OpenAI Chat Completions -> Anthropic Messages usage mapping.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatUsageLedger {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_input_tokens: u64,
    pub cache_creation_input_tokens: u64,
    pub reasoning_tokens: u64,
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
}

/// Convert an OpenAI Chat Completions request payload into an Anthropic Messages request payload.
pub fn openai_chat_request_to_anthropic(req: &Value) -> Value {
    let mut system_parts: Vec<String> = Vec::new();
    let mut out_messages: Vec<Value> = Vec::new();

    if let Some(messages) = req.get("messages").and_then(Value::as_array) {
        for msg in messages {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
            match role {
                "system" | "developer" => {
                    let text = extract_openai_text(msg.get("content"));
                    if !text.is_empty() {
                        system_parts.push(text);
                    }
                }
                "assistant" => {
                    let mut blocks = Vec::new();
                    if let Some(rc) = msg
                        .get("reasoning_content")
                        .or_else(|| msg.get("reasoning"))
                        .and_then(Value::as_str)
                        && !rc.is_empty()
                    {
                        blocks.push(json!({"type": "thinking", "thinking": rc}));
                    }
                    let txt = extract_openai_text(msg.get("content"));
                    if !txt.is_empty() {
                        blocks.push(json!({"type": "text", "text": txt}));
                    }
                    if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                        for tc in tcs {
                            let id = tc.get("id").and_then(Value::as_str).unwrap_or("call_1");
                            let func = tc.get("function");
                            let name = func
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let raw_args = func
                                .and_then(|f| f.get("arguments"))
                                .and_then(Value::as_str)
                                .unwrap_or("{}");
                            let input: Value =
                                serde_json::from_str(raw_args).unwrap_or_else(|_| json!({}));
                            blocks.push(json!({
                                "type": "tool_use",
                                "id": id,
                                "name": name,
                                "input": input,
                            }));
                        }
                    }
                    if !blocks.is_empty() {
                        out_messages.push(json!({"role": "assistant", "content": blocks}));
                    }
                }
                "tool" => {
                    let call_id = msg
                        .get("tool_call_id")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let txt = extract_openai_text(msg.get("content"));
                    let block = json!({
                        "type": "tool_result",
                        "tool_use_id": call_id,
                        "content": txt,
                    });
                    append_to_last_user_or_push(&mut out_messages, block);
                }
                _ => {
                    let blocks = convert_openai_user_content(msg.get("content"));
                    if !blocks.is_empty() {
                        for b in blocks {
                            append_to_last_user_or_push(&mut out_messages, b);
                        }
                    }
                }
            }
        }
    }

    let mut body = Map::new();
    if let Some(model) = req.get("model").and_then(Value::as_str) {
        body.insert("model".to_string(), json!(model));
    }
    if !system_parts.is_empty() {
        body.insert("system".to_string(), json!(system_parts.join("\n\n")));
    }
    body.insert("messages".to_string(), Value::Array(out_messages));

    let max_tokens = req
        .get("max_completion_tokens")
        .or_else(|| req.get("max_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(4096);
    body.insert("max_tokens".to_string(), json!(max_tokens));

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
    if let Some(stop) = req.get("stop") {
        match stop {
            Value::String(s) => {
                body.insert("stop_sequences".to_string(), json!([s]));
            }
            Value::Array(arr) if !arr.is_empty() => {
                body.insert("stop_sequences".to_string(), Value::Array(arr.clone()));
            }
            _ => {}
        }
    }

    if let Some(tools) = req.get("tools").and_then(Value::as_array) {
        let converted: Vec<Value> = tools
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
                Some(Value::Object(tool_obj))
            })
            .collect();
        if !converted.is_empty() {
            body.insert("tools".to_string(), Value::Array(converted));
        }
    }

    if let Some(tc) = req.get("tool_choice") {
        let mapped = match tc {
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
        };
        if let Some(m) = mapped {
            body.insert("tool_choice".to_string(), m);
        }
    }

    Value::Object(body)
}

fn extract_openai_text(content: Option<&Value>) -> String {
    let Some(c) = content else {
        return String::new();
    };
    match c {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| {
                if p.get("type").and_then(Value::as_str) == Some("text") {
                    p.get("text").and_then(Value::as_str)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

fn convert_openai_user_content(content: Option<&Value>) -> Vec<Value> {
    let Some(c) = content else {
        return Vec::new();
    };
    match c {
        Value::String(s) => vec![json!({"type": "text", "text": s})],
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| {
                let ptype = p.get("type").and_then(Value::as_str).unwrap_or("");
                match ptype {
                    "text" => Some(json!({
                        "type": "text",
                        "text": p.get("text").and_then(Value::as_str).unwrap_or("")
                    })),
                    "image_url" => {
                        let url = p
                            .get("image_url")
                            .and_then(|iu| iu.get("url"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        if let Some(rest) = url.strip_prefix("data:")
                            && let Some((meta, data)) = rest.split_once(";base64,")
                        {
                            return Some(json!({
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": meta,
                                    "data": data,
                                }
                            }));
                        }
                        if !url.is_empty() {
                            return Some(json!({
                                "type": "image",
                                "source": {
                                    "type": "url",
                                    "url": url,
                                }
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
                    let name = func
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let args_raw = func
                        .and_then(|f| f.get("arguments"))
                        .and_then(Value::as_str)
                        .unwrap_or("{}");
                    let input: Value = serde_json::from_str(args_raw).unwrap_or_else(|_| json!({}));
                    content_blocks.push(json!({
                        "type": "tool_use",
                        "id": tid,
                        "name": name,
                        "input": input,
                    }));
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
}

impl ChatCompletionsStreamAssembler {
    pub fn new(default_model: impl Into<String>) -> Self {
        Self {
            message_id: "msg_stream".to_string(),
            model: default_model.into(),
            ..Self::default()
        }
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
                            let name = tc
                                .get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            out.push(format_anthropic_sse(
                                "content_block_start",
                                &json!({
                                    "type": "content_block_start",
                                    "index": block_idx,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": tid,
                                        "name": name,
                                        "input": {}
                                    }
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
    let mut asm = ChatCompletionsStreamAssembler::new("");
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
}

//! SSE codec, Anthropic SSE stream ledger, and message aggregation.
//!
//! Mirrors `core/anthropic/sse_aggregation.py`, `core/anthropic/stream_contracts.py`,
//! and `core/anthropic/streaming/{emitter,ledger}.py`.

use crate::json_compat::dumps_python_default;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// A single parsed or serialized Server-Sent Event frame.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SseEvent {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub event: Option<String>,
    #[serde(default)]
    pub data: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub comment: Option<String>,
}

impl SseEvent {
    /// Construct a standard SSE event with `event:` and JSON `data:`.
    pub fn json_event(event_type: impl Into<String>, payload: &Value) -> Self {
        Self {
            event: Some(event_type.into()),
            data: serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string()),
            ..Self::default()
        }
    }

    /// Construct a Python-formatted SSE event (`event: <t>\ndata: <json>\n\n` with default separators).
    pub fn python_json_event(event_type: impl Into<String>, payload: &Value) -> Self {
        Self {
            event: Some(event_type.into()),
            data: dumps_python_default(payload, false),
            ..Self::default()
        }
    }

    /// Parse `data` as JSON if valid.
    pub fn data_json(&self) -> Option<Value> {
        let trimmed = self.data.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return None;
        }
        serde_json::from_str(trimmed).ok()
    }
}

/// Serialize one SSE frame in standard `event:` / `data:` wire format.
pub fn serialize_sse_event(ev: &SseEvent) -> String {
    let mut out = String::new();
    if let Some(comment) = &ev.comment {
        for line in comment.split('\n') {
            out.push_str(": ");
            out.push_str(line);
            out.push('\n');
        }
        if ev.event.is_none() && ev.data.is_empty() && ev.id.is_none() && ev.retry.is_none() {
            out.push('\n');
            return out;
        }
    }
    if let Some(id) = &ev.id {
        out.push_str("id: ");
        out.push_str(id);
        out.push('\n');
    }
    if let Some(retry) = ev.retry {
        out.push_str("retry: ");
        out.push_str(&retry.to_string());
        out.push('\n');
    }
    if let Some(event) = &ev.event {
        out.push_str("event: ");
        out.push_str(event);
        out.push('\n');
    }
    if !ev.data.is_empty() || ev.event.is_some() {
        for line in ev.data.split('\n') {
            out.push_str("data: ");
            out.push_str(line);
            out.push('\n');
        }
    }
    out.push('\n');
    out
}

/// Format an Anthropic SSE frame from an event type and JSON payload.
pub fn format_anthropic_sse(event_type: &str, payload: &Value) -> String {
    format!(
        "event: {event_type}\ndata: {}\n\n",
        serde_json::to_string(payload).unwrap_or_else(|_| "{}".to_string())
    )
}

/// Parse complete SSE frames from a raw text buffer.
pub fn parse_sse_events(raw: &str) -> Vec<SseEvent> {
    let mut parser = IncrementalSseParser::default();
    let mut out = parser.push(raw);
    if let Some(tail) = parser.finish() {
        out.push(tail);
    }
    out
}

/// Incremental SSE line-chunk parser that buffers incomplete trailing blocks.
#[derive(Debug, Default, Clone)]
pub struct IncrementalSseParser {
    buffer: String,
    current_event: Option<String>,
    current_data: Vec<String>,
    current_id: Option<String>,
    current_retry: Option<u64>,
    current_comments: Vec<String>,
    has_fields: bool,
}

impl IncrementalSseParser {
    /// Feed a chunk of UTF-8 SSE text and yield all completed frames.
    pub fn push(&mut self, chunk: &str) -> Vec<SseEvent> {
        self.buffer.push_str(chunk);
        let mut events = Vec::new();
        while let Some(nl_pos) = self.buffer.find('\n') {
            let mut line = self.buffer[..nl_pos].to_string();
            self.buffer.drain(..=nl_pos);
            if line.ends_with('\r') {
                line.pop();
            }
            if let Some(ev) = self.process_line(&line) {
                events.push(ev);
            }
        }
        events
    }

    /// Flush any pending buffered line / event at EOF.
    pub fn finish(&mut self) -> Option<SseEvent> {
        if !self.buffer.is_empty() {
            let mut line = std::mem::take(&mut self.buffer);
            if line.ends_with('\r') {
                line.pop();
            }
            if let Some(ev) = self.process_line(&line) {
                return Some(ev);
            }
        }
        self.dispatch_current()
    }

    fn process_line(&mut self, line: &str) -> Option<SseEvent> {
        if line.is_empty() {
            return self.dispatch_current();
        }
        self.has_fields = true;
        if let Some(comment) = line.strip_prefix(':') {
            self.current_comments
                .push(comment.strip_prefix(' ').unwrap_or(comment).to_string());
            return None;
        }
        let (field, val) = match line.split_once(':') {
            Some((f, rest)) => (f, rest.strip_prefix(' ').unwrap_or(rest)),
            None => (line, ""),
        };
        match field {
            "event" => self.current_event = Some(val.to_string()),
            "data" => self.current_data.push(val.to_string()),
            "id" => self.current_id = Some(val.to_string()),
            "retry" => {
                if let Ok(ms) = val.trim().parse::<u64>() {
                    self.current_retry = Some(ms);
                }
            }
            _ => {}
        }
        None
    }

    fn dispatch_current(&mut self) -> Option<SseEvent> {
        if !self.has_fields {
            return None;
        }
        self.has_fields = false;
        let event = self.current_event.take();
        let data = std::mem::take(&mut self.current_data).join("\n");
        let id = self.current_id.take();
        let retry = self.current_retry.take();
        let comments = std::mem::take(&mut self.current_comments);
        let comment = if comments.is_empty() {
            None
        } else {
            Some(comments.join("\n"))
        };
        Some(SseEvent {
            event,
            data,
            id,
            retry,
            comment,
        })
    }
}

/// Convenience helper for chunked SSE parsing.
pub fn parse_sse_line_chunk(parser: &mut IncrementalSseParser, chunk: &str) -> Vec<SseEvent> {
    parser.push(chunk)
}

#[derive(Debug, Clone)]
enum BlockAccumulator {
    Text {
        text: String,
        citations: Vec<Value>,
    },
    Thinking {
        thinking: String,
        signature: String,
    },
    RedactedThinking(String),
    ToolUse {
        block_type: String,
        id: String,
        name: String,
        partial_json: String,
        initial_input: Option<Value>,
    },
    Raw(Value),
}

/// Accumulates Anthropic SSE events into a complete Anthropic `Message` payload.
#[derive(Debug, Clone, Default)]
pub struct AnthropicStreamLedger {
    pub message_id: String,
    pub model: String,
    pub role: String,
    pub stop_reason: Option<String>,
    pub stop_sequence: Option<String>,
    pub usage: Map<String, Value>,
    pub error: Option<Value>,
    pub saw_message_start: bool,
    pub saw_message_delta: bool,
    pub saw_message_stop: bool,
    blocks: Vec<Option<BlockAccumulator>>,
}

impl AnthropicStreamLedger {
    pub fn new() -> Self {
        Self {
            role: "assistant".to_string(),
            ..Self::default()
        }
    }

    /// Apply one parsed `SseEvent` to the ledger.
    pub fn feed_event(&mut self, ev: &SseEvent) {
        let Some(payload) = ev.data_json() else {
            return;
        };
        let event_name = ev
            .event
            .as_deref()
            .or_else(|| payload.get("type").and_then(Value::as_str))
            .unwrap_or("");
        match event_name {
            "message_start" => {
                self.saw_message_start = true;
                if let Some(msg) = payload.get("message").and_then(Value::as_object) {
                    if let Some(id) = msg.get("id").and_then(Value::as_str) {
                        self.message_id = id.to_string();
                    }
                    if let Some(model) = msg.get("model").and_then(Value::as_str) {
                        self.model = model.to_string();
                    }
                    if let Some(role) = msg.get("role").and_then(Value::as_str) {
                        self.role = role.to_string();
                    }
                    if let Some(usage) = msg.get("usage").and_then(Value::as_object) {
                        for (k, v) in usage {
                            self.usage.insert(k.clone(), v.clone());
                        }
                    }
                }
            }
            "content_block_start" => {
                let idx = payload.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                while self.blocks.len() <= idx {
                    self.blocks.push(None);
                }
                if let Some(block) = payload.get("content_block") {
                    let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
                    let acc = match btype {
                        "text" => {
                            let citations = block
                                .get("citations")
                                .and_then(Value::as_array)
                                .cloned()
                                .unwrap_or_default();
                            BlockAccumulator::Text {
                                text: block
                                    .get("text")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                                citations,
                            }
                        }
                        "thinking" => BlockAccumulator::Thinking {
                            thinking: block
                                .get("thinking")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string(),
                            signature: block
                                .get("signature")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string(),
                        },
                        "redacted_thinking" => BlockAccumulator::RedactedThinking(
                            block
                                .get("data")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string(),
                        ),
                        "tool_use" | "server_tool_use" => {
                            let id = block
                                .get("id")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let name = block
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let initial_input = block.get("input").cloned();
                            BlockAccumulator::ToolUse {
                                block_type: btype.to_string(),
                                id,
                                name,
                                partial_json: String::new(),
                                initial_input,
                            }
                        }
                        _ => BlockAccumulator::Raw(block.clone()),
                    };
                    self.blocks[idx] = Some(acc);
                }
            }
            "content_block_delta" => {
                let idx = payload.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                while self.blocks.len() <= idx {
                    self.blocks.push(None);
                }
                let Some(delta) = payload.get("delta") else {
                    return;
                };
                let dtype = delta.get("type").and_then(Value::as_str).unwrap_or("");
                match dtype {
                    "text_delta" => {
                        let text = delta.get("text").and_then(Value::as_str).unwrap_or("");
                        match &mut self.blocks[idx] {
                            Some(BlockAccumulator::Text { text: existing, .. }) => {
                                existing.push_str(text);
                            }
                            _ => {
                                self.blocks[idx] = Some(BlockAccumulator::Text {
                                    text: text.to_string(),
                                    citations: Vec::new(),
                                });
                            }
                        }
                    }
                    "citations_delta" => {
                        if let Some(citation) = delta.get("citation").filter(|v| v.is_object()) {
                            match &mut self.blocks[idx] {
                                Some(BlockAccumulator::Text { citations, .. }) => {
                                    citations.push(citation.clone());
                                }
                                _ => {
                                    self.blocks[idx] = Some(BlockAccumulator::Text {
                                        text: String::new(),
                                        citations: vec![citation.clone()],
                                    });
                                }
                            }
                        }
                    }
                    "thinking_delta" => {
                        let t = delta.get("thinking").and_then(Value::as_str).unwrap_or("");
                        match &mut self.blocks[idx] {
                            Some(BlockAccumulator::Thinking { thinking, .. }) => {
                                thinking.push_str(t)
                            }
                            _ => {
                                self.blocks[idx] = Some(BlockAccumulator::Thinking {
                                    thinking: t.to_string(),
                                    signature: String::new(),
                                });
                            }
                        }
                    }
                    "signature_delta" => {
                        let sig = delta.get("signature").and_then(Value::as_str).unwrap_or("");
                        match &mut self.blocks[idx] {
                            Some(BlockAccumulator::Thinking { signature, .. }) => {
                                signature.push_str(sig)
                            }
                            _ => {
                                self.blocks[idx] = Some(BlockAccumulator::Thinking {
                                    thinking: String::new(),
                                    signature: sig.to_string(),
                                });
                            }
                        }
                    }
                    "input_json_delta" => {
                        let partial = delta
                            .get("partial_json")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        if let Some(BlockAccumulator::ToolUse { partial_json, .. }) =
                            &mut self.blocks[idx]
                        {
                            partial_json.push_str(partial);
                        }
                    }
                    _ => {}
                }
            }
            "message_delta" => {
                self.saw_message_delta = true;
                if let Some(delta) = payload.get("delta").and_then(Value::as_object) {
                    if let Some(sr) = delta.get("stop_reason").and_then(Value::as_str) {
                        self.stop_reason = Some(sr.to_string());
                    }
                    if let Some(ss) = delta.get("stop_sequence")
                        && !ss.is_null()
                    {
                        self.stop_sequence = ss.as_str().map(str::to_string);
                    }
                }
                if let Some(usage) = payload.get("usage").and_then(Value::as_object) {
                    for (k, v) in usage {
                        self.usage.insert(k.clone(), v.clone());
                    }
                }
            }
            "message_stop" => {
                self.saw_message_stop = true;
            }
            "error" => {
                let err_val = payload
                    .get("error")
                    .filter(|v| v.is_object())
                    .cloned()
                    .unwrap_or_else(|| json!({"type": "api_error", "message": "provider error"}));
                self.error = Some(err_val);
            }
            _ => {}
        }
    }

    /// Build the aggregated Anthropic `Message` JSON object.
    pub fn to_message(&self) -> Value {
        let mut content = Vec::new();
        for slot in &self.blocks {
            let Some(acc) = slot else { continue };
            match acc {
                BlockAccumulator::Text { text, citations } => {
                    let mut obj = Map::new();
                    obj.insert("type".to_string(), json!("text"));
                    obj.insert("text".to_string(), json!(text));
                    if !citations.is_empty() {
                        obj.insert("citations".to_string(), Value::Array(citations.clone()));
                    }
                    content.push(Value::Object(obj));
                }
                BlockAccumulator::Thinking {
                    thinking,
                    signature,
                } => {
                    let mut obj = Map::new();
                    obj.insert("type".to_string(), json!("thinking"));
                    obj.insert("thinking".to_string(), json!(thinking));
                    if !signature.is_empty() {
                        obj.insert("signature".to_string(), json!(signature));
                    }
                    content.push(Value::Object(obj));
                }
                BlockAccumulator::RedactedThinking(data) => {
                    content.push(json!({"type": "redacted_thinking", "data": data}));
                }
                BlockAccumulator::ToolUse {
                    block_type,
                    id,
                    name,
                    partial_json,
                    initial_input,
                } => {
                    let input = if partial_json.trim().is_empty() {
                        initial_input.clone().unwrap_or_else(|| json!({}))
                    } else {
                        serde_json::from_str(partial_json).unwrap_or_else(|_| json!({}))
                    };
                    content.push(json!({
                        "type": block_type,
                        "id": id,
                        "name": name,
                        "input": input,
                    }));
                }
                BlockAccumulator::Raw(val) => content.push(val.clone()),
            }
        }
        let mut usage_obj = Map::new();
        if !self.usage.contains_key("input_tokens") {
            usage_obj.insert("input_tokens".to_string(), json!(0));
        }
        if !self.usage.contains_key("output_tokens") {
            usage_obj.insert("output_tokens".to_string(), json!(0));
        }
        for (k, v) in &self.usage {
            usage_obj.insert(k.clone(), v.clone());
        }
        let model = if self.model.is_empty() {
            "unknown".to_string()
        } else {
            self.model.clone()
        };
        json!({
            "id": if self.message_id.is_empty() { "msg_stream".to_string() } else { self.message_id.clone() },
            "type": "message",
            "role": if self.role.is_empty() { "assistant".to_string() } else { self.role.clone() },
            "model": model,
            "content": content,
            "stop_reason": self.stop_reason,
            "stop_sequence": self.stop_sequence,
            "usage": Value::Object(usage_obj),
        })
    }
}

/// Aggregate raw Anthropic SSE frames into a complete `Message` JSON object.
pub fn aggregate_anthropic_sse_to_message(raw_sse: &str) -> Value {
    let mut ledger = AnthropicStreamLedger::new();
    for ev in parse_sse_events(raw_sse) {
        ledger.feed_event(&ev);
    }
    ledger.to_message()
}

/// Tracks whether a downstream stream has already emitted committed bytes (`IV.8` barrier).
#[derive(Debug, Clone, Default)]
pub struct CommittedStreamTracker {
    pub committed: bool,
    pub bytes_emitted: usize,
    pub events_emitted: usize,
    pub last_event_type: Option<String>,
}

impl CommittedStreamTracker {
    pub fn record_emitted(&mut self, frame: &str, event_type: Option<&str>) {
        if !frame.is_empty() {
            self.committed = true;
            self.bytes_emitted += frame.len();
            self.events_emitted += 1;
            if let Some(et) = event_type {
                self.last_event_type = Some(et.to_string());
            }
        }
    }

    pub fn can_fallback(&self) -> bool {
        !self.committed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_sse_events_and_aggregates_message() {
        let frames = [
            format_anthropic_sse(
                "message_start",
                &json!({"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5", "content": [], "usage": {"input_tokens": 10, "output_tokens": 0}}}),
            ),
            format_anthropic_sse(
                "content_block_start",
                &json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            ),
            format_anthropic_sse(
                "content_block_delta",
                &json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello "}}),
            ),
            format_anthropic_sse(
                "content_block_delta",
                &json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "world!"}}),
            ),
            format_anthropic_sse(
                "content_block_stop",
                &json!({"type": "content_block_stop", "index": 0}),
            ),
            format_anthropic_sse(
                "message_delta",
                &json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}}),
            ),
            format_anthropic_sse("message_stop", &json!({"type": "message_stop"})),
        ];
        let joined = frames.concat();
        let parsed = parse_sse_events(&joined);
        assert_eq!(parsed.len(), 7);
        let msg = aggregate_anthropic_sse_to_message(&joined);
        assert_eq!(msg["id"], "msg_1");
        assert_eq!(msg["content"][0]["text"], "Hello world!");
        assert_eq!(msg["stop_reason"], "end_turn");
        assert_eq!(msg["usage"]["output_tokens"], 3);
    }

    #[test]
    fn ledger_preserves_citations_server_tool_use_error_and_unknown_model() {
        let frames = [
            format_anthropic_sse(
                "content_block_start",
                &json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            ),
            format_anthropic_sse(
                "content_block_delta",
                &json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Cited."}}),
            ),
            format_anthropic_sse(
                "content_block_delta",
                &json!({"type": "content_block_delta", "index": 0, "delta": {"type": "citations_delta", "citation": {"url": "https://example.com"}}}),
            ),
            format_anthropic_sse(
                "content_block_start",
                &json!({"type": "content_block_start", "index": 1, "content_block": {"type": "server_tool_use", "id": "srv_1", "name": "web_search"}}),
            ),
            format_anthropic_sse(
                "content_block_delta",
                &json!({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"q\":\"rust\"}"}}),
            ),
            format_anthropic_sse(
                "error",
                &json!({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}),
            ),
        ];
        let joined = frames.concat();
        let mut ledger = AnthropicStreamLedger::new();
        for ev in parse_sse_events(&joined) {
            ledger.feed_event(&ev);
        }
        let msg = ledger.to_message();
        assert_eq!(msg["model"], "unknown");
        assert_eq!(
            msg["content"][0]["citations"][0]["url"],
            "https://example.com"
        );
        assert_eq!(msg["content"][1]["type"], "server_tool_use");
        assert_eq!(msg["content"][1]["input"]["q"], "rust");
        assert_eq!(
            ledger
                .error
                .as_ref()
                .and_then(|e| e.get("type"))
                .and_then(Value::as_str),
            Some("overloaded_error")
        );
    }
}

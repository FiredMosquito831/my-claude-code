//! Request-shape optimizations and tool-result trimming mirroring Python
//! `api/detection.py`, `api/optimization_handlers.py`, and
//! `core/anthropic/tool_result_trimming.py`.

use std::collections::{HashMap, HashSet};

use mcc_core::snapshot::SettingsSnapshot;
use serde_json::{Value, json};

pub const TITLE_GENERATION_SKIP_TEXT: &str = "Conversation";
pub const SUGGESTION_MODE_SKIP_TEXT: &str = "";
pub const PROBE_AUTO_RESPONSE_TEXT: &str = "OK";
const PROBE_MAX_TOKENS: u64 = 32;
const TRIMMABLE_TOOLS: [&str; 3] = ["Read", "Grep", "Glob"];
pub const TRIM_MARKER_OPEN: &str = "[[ my-claude-code TRIMMED THIS TOOL RESULT:";

/// Summary of an early synthetic optimization reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EarlyOptimization {
    TitleGenerationSkip,
    SuggestionModeSkip,
    ProbeAutoResponse,
}

impl EarlyOptimization {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TitleGenerationSkip => "title_generation_skip",
            Self::SuggestionModeSkip => "suggestion_mode_skip",
            Self::ProbeAutoResponse => "probe_auto_response",
        }
    }

    pub fn text(self) -> &'static str {
        match self {
            Self::TitleGenerationSkip => TITLE_GENERATION_SKIP_TEXT,
            Self::SuggestionModeSkip => SUGGESTION_MODE_SKIP_TEXT,
            Self::ProbeAutoResponse => PROBE_AUTO_RESPONSE_TEXT,
        }
    }
}

/// Summary of tool-result trimming on one canonical Anthropic request body.
#[derive(Debug, Clone, Default)]
pub struct ToolTrimSummary {
    pub applied: bool,
    pub chars_before: usize,
    pub chars_after: usize,
}

impl ToolTrimSummary {
    pub fn tokens_saved_est(&self) -> i64 {
        if self.chars_before <= self.chars_after {
            return 0;
        }
        ((self.chars_before - self.chars_after) / 4) as i64
    }
}

fn extract_content_text(content: Option<&Value>) -> String {
    let Some(val) = content else {
        return String::new();
    };
    if let Some(s) = val.as_str() {
        return s.to_string();
    }
    let Some(arr) = val.as_array() else {
        return String::new();
    };
    let mut parts = Vec::new();
    for item in arr {
        if let Some(s) = item.as_str() {
            parts.push(s.to_string());
        } else if item.get("type").and_then(Value::as_str) == Some("text")
            && let Some(t) = item.get("text").and_then(Value::as_str)
        {
            parts.push(t.to_string());
        }
    }
    parts.join("")
}

fn request_system_text(canonical_anthropic: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(sys) = canonical_anthropic.get("system") {
        let txt = extract_content_text(Some(sys));
        if !txt.is_empty() {
            parts.push(txt);
        }
    }
    if let Some(msgs) = canonical_anthropic
        .get("messages")
        .and_then(Value::as_array)
    {
        for msg in msgs {
            if msg.get("role").and_then(Value::as_str) == Some("system") {
                let txt = extract_content_text(msg.get("content"));
                if !txt.is_empty() {
                    parts.push(txt);
                }
            }
        }
    }
    parts.join("\n")
}

fn has_tools(canonical_anthropic: &Value) -> bool {
    canonical_anthropic
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|t| !t.is_empty())
}

/// Detect conversation title generation requests (`api/detection.py`).
pub fn is_title_generation_request(canonical_anthropic: &Value) -> bool {
    if has_tools(canonical_anthropic) {
        return false;
    }
    let lower = request_system_text(canonical_anthropic).to_ascii_lowercase();
    if !lower.contains("title") {
        return false;
    }
    lower.contains("sentence-case title")
        || (lower.contains("return json")
            && lower.contains("field")
            && (lower.contains("coding session") || lower.contains("this session")))
}

/// Detect suggestion-mode requests (`api/detection.py`).
pub fn is_suggestion_mode_request(canonical_anthropic: &Value) -> bool {
    let Some(msgs) = canonical_anthropic
        .get("messages")
        .and_then(Value::as_array)
    else {
        return false;
    };
    let last_user = msgs
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"));
    let Some(msg) = last_user else {
        return false;
    };
    extract_content_text(msg.get("content")).contains("[SUGGESTION MODE:")
}

/// Detect tiny "Say OK" client reachability probes (`api/detection.py`).
pub fn is_model_routing_probe_request(canonical_anthropic: &Value) -> bool {
    if has_tools(canonical_anthropic) || canonical_anthropic.get("system").is_some() {
        return false;
    }
    if canonical_anthropic
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return false;
    }
    let Some(max_toks) = canonical_anthropic
        .get("max_tokens")
        .and_then(Value::as_u64)
    else {
        return false;
    };
    if max_toks > PROBE_MAX_TOKENS {
        return false;
    }
    let Some(msgs) = canonical_anthropic
        .get("messages")
        .and_then(Value::as_array)
    else {
        return false;
    };
    if msgs.len() != 1 || msgs[0].get("role").and_then(Value::as_str) != Some("user") {
        return false;
    }
    let text = extract_content_text(msgs[0].get("content"))
        .trim()
        .to_ascii_lowercase();
    text == "say ok" || text == "say ok."
}

/// Check which early local optimization applies according to `SettingsSnapshot`.
pub fn detect_early_optimization(
    canonical_anthropic: &Value,
    settings: &SettingsSnapshot,
) -> Option<EarlyOptimization> {
    if settings.enable_title_generation_skip && is_title_generation_request(canonical_anthropic) {
        return Some(EarlyOptimization::TitleGenerationSkip);
    }
    if settings.enable_suggestion_mode_skip && is_suggestion_mode_request(canonical_anthropic) {
        return Some(EarlyOptimization::SuggestionModeSkip);
    }
    if settings.enable_probe_auto_response && is_model_routing_probe_request(canonical_anthropic) {
        return Some(EarlyOptimization::ProbeAutoResponse);
    }
    None
}

/// Build an Anthropic `Message` JSON object for an early optimization response.
pub fn build_optimization_anthropic_message(model: &str, text: &str, id: &str) -> Value {
    let content = if text.is_empty() {
        json!([])
    } else {
        json!([{ "type": "text", "text": text }])
    };
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": "end_turn",
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": 0,
            "output_tokens": 0,
        }
    })
}

/// Build SSE frames representing a complete Anthropic response for streaming early optimizations.
pub fn build_optimization_anthropic_sse(model: &str, text: &str, id: &str) -> Vec<String> {
    let mut frames = Vec::with_capacity(6);
    frames.push(mcc_wire::sse::format_anthropic_sse(
        "message_start",
        &json!({
            "type": "message_start",
            "message": {
                "id": id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "usage": { "input_tokens": 0, "output_tokens": 0 }
            }
        }),
    ));
    if !text.is_empty() {
        frames.push(mcc_wire::sse::format_anthropic_sse(
            "content_block_start",
            &json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": { "type": "text", "text": "" }
            }),
        ));
        frames.push(mcc_wire::sse::format_anthropic_sse(
            "content_block_delta",
            &json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "text_delta", "text": text }
            }),
        ));
        frames.push(mcc_wire::sse::format_anthropic_sse(
            "content_block_stop",
            &json!({
                "type": "content_block_stop",
                "index": 0
            }),
        ));
    }
    frames.push(mcc_wire::sse::format_anthropic_sse(
        "message_delta",
        &json!({
            "type": "message_delta",
            "delta": { "stop_reason": "end_turn", "stop_sequence": Value::Null },
            "usage": { "output_tokens": 0 }
        }),
    ));
    frames.push(mcc_wire::sse::format_anthropic_sse(
        "message_stop",
        &json!({ "type": "message_stop" }),
    ));
    frames
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TrimMode {
    Off,
    Observe,
    On,
}

impl TrimMode {
    fn from_str_lossy(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "on" => Self::On,
            "observe" => Self::Observe,
            _ => Self::Off,
        }
    }
}

fn mode_for_tool(tool: &str, settings: &SettingsSnapshot) -> TrimMode {
    if !settings.enable_tool_result_trimming {
        return TrimMode::Off;
    }
    match tool {
        "Read" => TrimMode::from_str_lossy(&settings.tool_result_trim_read),
        "Grep" => TrimMode::from_str_lossy(&settings.tool_result_trim_grep),
        "Glob" => TrimMode::from_str_lossy(&settings.tool_result_trim_glob),
        _ => TrimMode::Off,
    }
}

fn trim_text_body(
    text: &str,
    tool: &str,
    threshold_chars: usize,
    keep_head_chars: usize,
    keep_tail_chars: usize,
) -> Option<String> {
    let char_count = text.chars().count();
    if threshold_chars == 0 || char_count <= threshold_chars {
        return None;
    }
    let byte_offsets: Vec<usize> = text
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(text.len()))
        .collect();
    let head_byte = snap_forward(text, byte_offsets[keep_head_chars.min(char_count)]);
    let tail_char_target = char_count.saturating_sub(keep_tail_chars);
    let tail_byte = snap_back(text, byte_offsets[tail_char_target.min(char_count)]);
    if tail_byte <= head_byte {
        return None;
    }

    let removed_chars = text[head_byte..tail_byte].chars().count();
    let head_slice = &text[..head_byte];
    let tail_slice = &text[tail_byte..];
    let span = describe_span(
        head_slice,
        tail_slice,
        head_slice.chars().count(),
        char_count - tail_slice.chars().count(),
    );
    let marker = format!(
        "\n\n{TRIM_MARKER_OPEN} {removed_chars} of {char_count} characters were removed from the middle of this {tool} result ({span}). The elision was made by the my-claude-code proxy, NOT by the {tool} tool, and NOT by the file being short. You have NOT seen the removed content: do not describe, summarise, quote, or draw any conclusion about it. Re-run {tool} over the omitted range if you need it. ]]\n\n"
    );
    let result = format!("{head_slice}{marker}{tail_slice}");
    if result.chars().count() >= char_count {
        return None;
    }
    Some(result)
}

fn snap_forward(text: &str, index: usize) -> usize {
    if index == 0 || index >= text.len() {
        return index.min(text.len());
    }
    match text[index..].find('\n') {
        Some(rel) => index + rel + 1,
        None => index,
    }
}

fn snap_back(text: &str, index: usize) -> usize {
    if index >= text.len() {
        return text.len();
    }
    match text[..index].rfind('\n') {
        Some(pos) => pos + 1,
        None => index,
    }
}

fn parse_leading_line_number(line: &str) -> Option<u64> {
    let trimmed = line.trim_start();
    let tab_pos = trimmed.find('\t')?;
    let num_str = &trimmed[..tab_pos];
    if num_str.is_empty() || !num_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    num_str.parse::<u64>().ok()
}

fn describe_span(head: &str, tail: &str, head_end: usize, tail_start: usize) -> String {
    let first_gone = head
        .lines()
        .rev()
        .find_map(parse_leading_line_number)
        .map(|n| n + 1);
    let last_gone = tail
        .lines()
        .find_map(parse_leading_line_number)
        .map(|n| n.saturating_sub(1));
    if let (Some(f), Some(l)) = (first_gone, last_gone)
        && l > f
    {
        return format!("lines {f} to {l}");
    }
    format!("characters {head_end} to {tail_start}")
}

enum TextLocation {
    StringContent,
    ArrayIndex(usize),
    NestedTextObject(usize),
}

fn find_largest_editable_text(block: &Value) -> Option<(TextLocation, String)> {
    let content = block.get("content")?;
    if let Some(s) = content.as_str() {
        return Some((TextLocation::StringContent, s.to_string()));
    }
    let arr = content.as_array()?;
    let mut best: Option<(TextLocation, String)> = None;
    for (idx, item) in arr.iter().enumerate() {
        let candidate = if let Some(s) = item.as_str() {
            Some((TextLocation::ArrayIndex(idx), s.to_string()))
        } else if item.get("type").and_then(Value::as_str) == Some("text")
            && let Some(t) = item.get("text").and_then(Value::as_str)
        {
            Some((TextLocation::NestedTextObject(idx), t.to_string()))
        } else {
            None
        };
        if let Some((loc, txt)) = candidate
            && best.as_ref().is_none_or(|(_, b)| txt.len() > b.len())
        {
            best = Some((loc, txt));
        }
    }
    best
}

/// Apply `core/anthropic/tool_result_trimming.py` in-place to a canonical Anthropic body.
pub fn apply_tool_result_trimming(
    canonical_anthropic: &mut Value,
    settings: &SettingsSnapshot,
) -> Option<ToolTrimSummary> {
    if !settings.enable_tool_result_trimming {
        return None;
    }
    let all_off = TRIMMABLE_TOOLS
        .iter()
        .all(|t| mode_for_tool(t, settings) == TrimMode::Off);
    if all_off {
        return None;
    }

    let msgs = canonical_anthropic
        .get_mut("messages")
        .and_then(Value::as_array_mut)?;

    let mut id_to_tool: HashMap<String, String> = HashMap::new();
    let mut conflicting: HashSet<String> = HashSet::new();
    for msg in msgs.iter() {
        let Some(blocks) = msg.get("content").and_then(Value::as_array) else {
            continue;
        };
        for block in blocks {
            if block.get("type").and_then(Value::as_str) != Some("tool_use") {
                continue;
            }
            let Some(name) = block.get("name").and_then(Value::as_str) else {
                continue;
            };
            let Some(id) = block.get("id").and_then(Value::as_str) else {
                continue;
            };
            if name.is_empty() || id.is_empty() {
                continue;
            }
            if let Some(prev) = id_to_tool.get(id)
                && prev != name
            {
                conflicting.insert(id.to_string());
            }
            id_to_tool.insert(id.to_string(), name.to_string());
        }
    }
    id_to_tool
        .retain(|id, name| TRIMMABLE_TOOLS.contains(&name.as_str()) && !conflicting.contains(id));
    if id_to_tool.is_empty() {
        return None;
    }

    let mut candidates: Vec<(usize, usize, String, TextLocation, String)> = Vec::new();
    for (m_idx, msg) in msgs.iter().enumerate() {
        let Some(blocks) = msg.get("content").and_then(Value::as_array) else {
            continue;
        };
        for (b_idx, block) in blocks.iter().enumerate() {
            if block.get("type").and_then(Value::as_str) != Some("tool_result") {
                continue;
            }
            if block
                .get("is_error")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                continue;
            }
            let Some(tu_id) = block.get("tool_use_id").and_then(Value::as_str) else {
                continue;
            };
            let Some(tool) = id_to_tool.get(tu_id) else {
                continue;
            };
            if let Some((loc, txt)) = find_largest_editable_text(block) {
                candidates.push((m_idx, b_idx, tool.clone(), loc, txt));
            }
        }
    }

    let protected = settings.tool_result_trim_protect_recent_results;
    let actionable_len = candidates.len().saturating_sub(protected);
    if actionable_len == 0 {
        return None;
    }

    let mut summary = ToolTrimSummary::default();
    let mut any_outcome = false;
    for (m_idx, b_idx, tool, loc, txt) in candidates.into_iter().take(actionable_len) {
        let mode = mode_for_tool(&tool, settings);
        if mode == TrimMode::Off {
            continue;
        }
        let Some(trimmed) = trim_text_body(
            &txt,
            &tool,
            settings.tool_result_trim_threshold_chars,
            settings.tool_result_trim_keep_head_chars,
            settings.tool_result_trim_keep_tail_chars,
        ) else {
            continue;
        };
        any_outcome = true;
        summary.chars_before += txt.chars().count();
        summary.chars_after += trimmed.chars().count();
        if mode == TrimMode::On {
            summary.applied = true;
            if let Some(block) = msgs
                .get_mut(m_idx)
                .and_then(|m| m.get_mut("content"))
                .and_then(Value::as_array_mut)
                .and_then(|arr| arr.get_mut(b_idx))
            {
                match loc {
                    TextLocation::StringContent => {
                        if let Some(obj) = block.as_object_mut() {
                            obj.insert("content".to_string(), Value::String(trimmed));
                        }
                    }
                    TextLocation::ArrayIndex(i) => {
                        if let Some(arr) = block.get_mut("content").and_then(Value::as_array_mut)
                            && let Some(slot) = arr.get_mut(i)
                        {
                            *slot = Value::String(trimmed);
                        }
                    }
                    TextLocation::NestedTextObject(i) => {
                        if let Some(arr) = block.get_mut("content").and_then(Value::as_array_mut)
                            && let Some(obj) = arr.get_mut(i).and_then(Value::as_object_mut)
                        {
                            obj.insert("text".to_string(), Value::String(trimmed));
                        }
                    }
                }
            }
        }
    }

    any_outcome.then_some(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_optimizations_and_trims_old_read_result() {
        let title_req = json!({
            "system": "Please output a sentence-case title for this session.",
            "messages": [{"role": "user", "content": "hi"}]
        });
        assert!(is_title_generation_request(&title_req));

        let suggestion_req = json!({
            "messages": [
                {"role": "user", "content": "first"},
                {"role": "user", "content": "[SUGGESTION MODE: foo]"}
            ]
        });
        assert!(is_suggestion_mode_request(&suggestion_req));

        let probe_req = json!({
            "max_tokens": 16,
            "stream": false,
            "messages": [{"role": "user", "content": "Say OK"}]
        });
        assert!(is_model_routing_probe_request(&probe_req));

        let big_body = "line1\n".repeat(400);
        let mut req = json!({
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "Read", "input": {}},
                        {"type": "tool_use", "id": "t2", "name": "Read", "input": {}}
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": big_body},
                        {"type": "tool_result", "tool_use_id": "t2", "content": big_body}
                    ]
                }
            ]
        });
        let settings = SettingsSnapshot {
            enable_tool_result_trimming: true,
            tool_result_trim_read: "on".to_string(),
            tool_result_trim_threshold_chars: 500,
            tool_result_trim_keep_head_chars: 100,
            tool_result_trim_keep_tail_chars: 100,
            tool_result_trim_protect_recent_results: 1,
            ..SettingsSnapshot::default()
        };
        let report = apply_tool_result_trimming(&mut req, &settings).expect("trimmed old read");
        assert!(report.applied);
        assert!(report.chars_after < report.chars_before);
        let first = req["messages"][1]["content"][0]["content"]
            .as_str()
            .unwrap();
        let second = req["messages"][1]["content"][1]["content"]
            .as_str()
            .unwrap();
        assert!(first.contains(TRIM_MARKER_OPEN));
        assert!(!second.contains(TRIM_MARKER_OPEN));
    }
}

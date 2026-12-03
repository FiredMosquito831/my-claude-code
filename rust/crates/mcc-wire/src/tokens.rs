//! Exact BPE token counter (`cl100k_base`) matching `core/token_encoder.py`
//! and `core/anthropic/tokens.py`.

use crate::image_tokens::{ImageTokenFamily, estimate_image_tokens_from_block};
use crate::json_compat::{dumps_python_ascii, dumps_python_default};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::OnceLock;
use tiktoken_rs::{CoreBPE, cl100k_base};

static CL100K_ENCODER: OnceLock<Option<CoreBPE>> = OnceLock::new();

fn encoder() -> Option<&'static CoreBPE> {
    CL100K_ENCODER.get_or_init(|| cl100k_base().ok()).as_ref()
}

/// Fast character heuristic (`len / 4` with floor 1 for non-empty strings).
pub fn estimate_text_tokens(text: &str) -> u64 {
    if text.is_empty() {
        return 0;
    }
    ((text.chars().count() as u64) / 4).max(1)
}

/// Exact `cl100k_base` BPE token count (matching `disallowed_special=()` in Python).
pub fn count_text_tokens(text: &str) -> u64 {
    if text.is_empty() {
        return 0;
    }
    if let Some(bpe) = encoder() {
        return bpe.encode_ordinary(text).len() as u64;
    }
    estimate_text_tokens(text)
}

/// Input payload for `get_token_count`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenCountRequest {
    #[serde(default)]
    pub messages: Vec<Value>,
    #[serde(default)]
    pub system: Option<Value>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default, alias = "image_token_family")]
    pub image_family: ImageTokenFamily,
}

fn is_visual_block(val: &Value) -> bool {
    matches!(
        val.get("type").and_then(Value::as_str),
        Some("image" | "document")
    )
}

fn count_content_block(block: &Value, family: ImageTokenFamily) -> u64 {
    let Some(map) = block.as_object() else {
        return count_text_tokens(&dumps_python_ascii(block, false));
    };
    let block_type = map.get("type").and_then(Value::as_str).unwrap_or("");
    match block_type {
        "text" => count_text_tokens(map.get("text").and_then(Value::as_str).unwrap_or("")),
        "thinking" => count_text_tokens(map.get("thinking").and_then(Value::as_str).unwrap_or("")),
        "redacted_thinking" => {
            count_text_tokens(map.get("data").and_then(Value::as_str).unwrap_or(""))
        }
        "image" | "document" => estimate_image_tokens_from_block(block, family),
        "tool_use" => {
            let name = map.get("name").and_then(Value::as_str).unwrap_or("");
            let id = map.get("id").and_then(Value::as_str).unwrap_or("");
            let input_json = map
                .get("input")
                .map(|v| dumps_python_ascii(v, false))
                .unwrap_or_else(|| "{}".to_string());
            15 + count_text_tokens(name) + count_text_tokens(&input_json) + count_text_tokens(id)
        }
        "server_tool_use" | "web_search_tool_result" | "web_fetch_tool_result" => {
            12 + count_text_tokens(&dumps_python_default(block, false))
        }
        "tool_result" => {
            let mut sum = 8;
            if let Some(tid) = map.get("tool_use_id").and_then(Value::as_str) {
                sum += count_text_tokens(tid);
            }
            if let Some(raw) = map.get("content") {
                match raw {
                    Value::String(s) => sum += count_text_tokens(s),
                    Value::Array(items) => {
                        let mut remainder: Vec<Value> = Vec::new();
                        let mut media: Vec<&Value> = Vec::new();
                        for item in items {
                            if is_visual_block(item) {
                                media.push(item);
                            } else {
                                remainder.push(item.clone());
                            }
                        }
                        let rem_val = Value::Array(remainder);
                        sum += count_text_tokens(&dumps_python_ascii(&rem_val, false));
                        for m in media {
                            sum += estimate_image_tokens_from_block(m, family);
                        }
                    }
                    other if is_visual_block(other) => {
                        sum += count_text_tokens("[]");
                        sum += estimate_image_tokens_from_block(other, family);
                    }
                    other => sum += count_text_tokens(&dumps_python_ascii(other, false)),
                }
            }
            sum
        }
        _ => count_text_tokens(&dumps_python_ascii(block, false)),
    }
}

/// Count tokens for an Anthropic-shaped request (system + messages + tools), floored at 1.
pub fn get_token_count(
    messages: &[Value],
    system: Option<&Value>,
    tools: Option<&[Value]>,
    image_family: ImageTokenFamily,
) -> u64 {
    let mut total_tokens: u64 = 0;

    if let Some(sys) = system {
        match sys {
            Value::String(s) if !s.is_empty() => {
                total_tokens += count_text_tokens(s) + 4;
            }
            Value::Array(blocks) if !blocks.is_empty() => {
                for block in blocks {
                    if let Some(text) = block.get("text").and_then(Value::as_str)
                        && !text.is_empty()
                    {
                        total_tokens += count_text_tokens(text);
                    }
                }
                total_tokens += 4;
            }
            _ => {}
        }
    }

    for msg in messages {
        total_tokens += 4;
        if let Some(content) = msg.get("content") {
            match content {
                Value::String(s) => total_tokens += count_text_tokens(s),
                Value::Array(blocks) => {
                    for block in blocks {
                        total_tokens += count_content_block(block, image_family);
                    }
                }
                _ => {}
            }
        }
    }

    if let Some(tool_list) = tools {
        for tool in tool_list {
            total_tokens += 5;
            let name = tool.get("name").and_then(Value::as_str).unwrap_or("");
            let desc = tool
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("");
            let schema_json = tool
                .get("input_schema")
                .map(|s| dumps_python_ascii(s, false))
                .unwrap_or_else(|| "{}".to_string());
            let tool_str = format!("{name}{desc}{schema_json}");
            total_tokens += count_text_tokens(&tool_str);
        }
    }

    total_tokens.max(1)
}

/// Count tokens for an Anthropic-shaped request using an optional string `image_token_family`.
pub fn get_token_count_with_family_name(
    messages: &[Value],
    system: Option<&Value>,
    tools: Option<&[Value]>,
    image_token_family: Option<&str>,
) -> u64 {
    let family = image_token_family
        .map(ImageTokenFamily::from_str_lossy)
        .unwrap_or(ImageTokenFamily::Anthropic);
    get_token_count(messages, system, tools, family)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn counts_text_and_messages_consistently() {
        assert_eq!(count_text_tokens(""), 0);
        assert_eq!(count_text_tokens("hello world"), 2);
        // Special tokens should be treated as ordinary text, never panic
        assert!(count_text_tokens("<|endoftext|>") >= 3);

        let sys = json!("You are helpful.");
        let msgs = vec![json!({"role": "user", "content": "Say hi"})];
        let count = get_token_count(&msgs, Some(&sys), None, ImageTokenFamily::Anthropic);
        assert_eq!(count, 4 + 4 + 4 + 2);

        // Multi-block system adds +4 ONCE for the whole system field, not per block
        let multi_sys = json!([
            {"type": "text", "text": "hello"},
            {"type": "text", "text": "world"},
            {"type": "text", "text": "foo"}
        ]);
        let sys_only = get_token_count(&[], Some(&multi_sys), None, ImageTokenFamily::Anthropic);
        assert_eq!(sys_only, 1 + 1 + 1 + 4);

        // server_tool_use preserves UTF-8 (ensure_ascii=False parity) and string family alias works
        let unicode_srv = vec![json!({
            "role": "assistant",
            "content": [{"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {"query": "café 日本語"}}]
        })];
        let c1 = get_token_count_with_family_name(&unicode_srv, None, None, Some("openai"));
        let parsed: TokenCountRequest = serde_json::from_value(json!({
            "messages": unicode_srv,
            "image_token_family": "openai"
        }))
        .unwrap();
        assert_eq!(parsed.image_family, ImageTokenFamily::OpenAITile);
        assert_eq!(
            c1,
            get_token_count(&parsed.messages, None, None, parsed.image_family)
        );
    }
}

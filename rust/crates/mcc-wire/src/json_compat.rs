//! Python `json.dumps` compatibility formatter for exact token and wire parity.
//!
//! Python's default `json.dumps(val, ensure_ascii=False)` uses `", "` and `": "`
//! separators rather than `serde_json::to_string`'s compact `","` and `":"`.
//! Token counters (`count_text_tokens(json.dumps(...))`) hash/BPE-encode the exact
//! serialized string, so preserving those separators is required for 1:1 parity.

use serde_json::Value;
use std::collections::BTreeMap;

/// Serialize a `serde_json::Value` using Python's default `(", ", ": ")` separators.
pub fn dumps_python_default(value: &Value, sort_keys: bool) -> String {
    let mut out = String::new();
    write_value(value, &mut out, sort_keys, false);
    out
}

/// Serialize a `serde_json::Value` matching `json.dumps(..., ensure_ascii=True)`.
pub fn dumps_python_ascii(value: &Value, sort_keys: bool) -> String {
    let mut out = String::new();
    write_value(value, &mut out, sort_keys, true);
    out
}

fn push_json_str(s: &str, out: &mut String, ensure_ascii: bool) {
    if !ensure_ascii || s.is_ascii() {
        if let Ok(encoded) = serde_json::to_string(s) {
            out.push_str(&encoded);
        } else {
            out.push_str("\"\"");
        }
        return;
    }
    out.push('"');
    for ch in s.chars() {
        if ch.is_ascii() {
            let mut single = [0u8; 4];
            let sub = ch.encode_utf8(&mut single);
            if let Ok(enc) = serde_json::to_string(sub) {
                out.push_str(&enc[1..enc.len() - 1]);
            }
        } else {
            let mut buf = [0u16; 2];
            for unit in ch.encode_utf16(&mut buf) {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{unit:04x}");
            }
        }
    }
    out.push('"');
}

fn write_value(value: &Value, out: &mut String, sort_keys: bool, ensure_ascii: bool) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => push_json_str(s, out, ensure_ascii),
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                write_value(item, out, sort_keys, ensure_ascii);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            if sort_keys {
                let sorted: BTreeMap<&String, &Value> = map.iter().collect();
                for (idx, (k, v)) in sorted.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    push_json_str(k, out, ensure_ascii);
                    out.push_str(": ");
                    write_value(v, out, sort_keys, ensure_ascii);
                }
            } else {
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    push_json_str(k, out, ensure_ascii);
                    out.push_str(": ");
                    write_value(v, out, sort_keys, ensure_ascii);
                }
            }
            out.push('}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn matches_python_default_separators() {
        let v = json!({"a": 1, "b": [2, "x"]});
        assert_eq!(dumps_python_default(&v, true), r#"{"a": 1, "b": [2, "x"]}"#);
    }
}

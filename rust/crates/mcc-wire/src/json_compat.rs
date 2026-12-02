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
    write_value(value, &mut out, sort_keys);
    out
}

fn write_value(value: &Value, out: &mut String, sort_keys: bool) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            if let Ok(encoded) = serde_json::to_string(s) {
                out.push_str(&encoded);
            } else {
                out.push_str("\"\"");
            }
        }
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                write_value(item, out, sort_keys);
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
                    if let Ok(encoded_key) = serde_json::to_string(k) {
                        out.push_str(&encoded_key);
                    }
                    out.push_str(": ");
                    write_value(v, out, sort_keys);
                }
            } else {
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    if let Ok(encoded_key) = serde_json::to_string(k) {
                        out.push_str(&encoded_key);
                    }
                    out.push_str(": ");
                    write_value(v, out, sort_keys);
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

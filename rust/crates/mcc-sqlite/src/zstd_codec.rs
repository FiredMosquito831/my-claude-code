use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{Cursor, Read, Write};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::schema::{
    BODY_COMPRESSION_LEVEL, CHUNK_CHECK_BYTES, CHUNK_ENVELOPE_V1, VALUE_DIGEST_BYTES,
    WIRE_ENVELOPE_V1,
};

pub const INPUT_FIELDS: [(&str, &str); 1] = [("i", "input_text")];
pub const REST_FIELDS: [(&str, &str); 3] = [
    ("o", "output_text"),
    ("t", "thinking_text"),
    ("c", "tool_calls"),
];

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct BodyFields {
    pub input_text: Option<String>,
    pub output_text: Option<String>,
    pub thinking_text: Option<String>,
    pub tool_calls: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireBodyStored {
    Text(String),
    Blob(Vec<u8>),
}

/// Encode an unsigned integer as LEB128 varint (7 bits per byte, low bits first).
pub fn encode_varint(mut value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let byte = (value & 0x7F) as u8;
        value >>= 7;
        if value != 0 {
            out.push(byte | 0x80);
        } else {
            out.push(byte);
            return out;
        }
    }
}

/// Decode an unsigned LEB128 varint starting at `offset`, returning `(value, next_offset)`.
pub fn decode_varint(data: &[u8], mut offset: usize) -> Result<(u64, usize)> {
    let mut value: u64 = 0;
    let mut shift: u32 = 0;
    loop {
        if offset >= data.len() || shift > 63 {
            bail!("truncated varint");
        }
        let byte = data[offset];
        offset += 1;
        value |= ((byte & 0x7F) as u64) << shift;
        if (byte & 0x80) == 0 {
            return Ok((value, offset));
        }
        shift += 7;
    }
}

/// Serialize a JSON string matching Python `json.dumps(..., ensure_ascii=True)`.
fn push_python_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if c.is_ascii() => out.push(c),
            c => {
                let code = c as u32;
                if code <= 0xFFFF {
                    let _ = write!(out, "\\u{code:04x}");
                } else {
                    let mut buf = [0u16; 2];
                    for unit in c.encode_utf16(&mut buf) {
                        let _ = write!(out, "\\u{unit:04x}");
                    }
                }
            }
        }
    }
    out.push('"');
}

/// Serialize a JSON value matching Python `json.dumps(val, separators=(",", ":"), ensure_ascii=True)`.
pub fn to_python_ascii_json(value: &Value) -> String {
    let mut out = String::new();
    write_python_json(&mut out, value);
    out
}

fn write_python_json(out: &mut String, value: &Value) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => push_python_json_string(out, s),
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_python_json(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (idx, (k, v)) in map.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                push_python_json_string(out, k);
                out.push(':');
                write_python_json(out, v);
            }
            out.push('}');
        }
    }
}

/// Pack named body fields into compact JSON bytes (`pack_fields` parity).
/// Preserves the exact field order `fields` and uses Python `ensure_ascii=True` escaping.
pub fn pack_fields(fields: &[(&str, Value)]) -> Option<Vec<u8>> {
    if fields.is_empty() {
        return None;
    }
    let mut out = String::from("{");
    let mut first = true;
    for (short_key, val) in fields {
        if val.is_null() {
            continue;
        }
        if !first {
            out.push(',');
        }
        first = false;
        push_python_json_string(&mut out, short_key);
        out.push(':');
        write_python_json(&mut out, val);
    }
    out.push('}');
    if out == "{}" {
        None
    } else {
        Some(out.into_bytes())
    }
}

/// Pack only the prompt (`{"i": input_text}`) into bytes if present.
pub fn pack_input_blob(input_text: Option<&str>) -> Option<Vec<u8>> {
    input_text.and_then(|text| pack_fields(&[("i", Value::String(text.to_string()))]))
}

/// Pack the non-prompt fields (`"o"`, `"t"`, `"c"`) into bytes if any are present.
pub fn pack_rest_blob(
    output_text: Option<&str>,
    thinking_text: Option<&str>,
    tool_calls: Option<&Value>,
) -> Option<Vec<u8>> {
    let mut entries = Vec::with_capacity(3);
    if let Some(out) = output_text {
        entries.push(("o", Value::String(out.to_string())));
    }
    if let Some(think) = thinking_text {
        entries.push(("t", Value::String(think.to_string())));
    }
    if let Some(calls) = tool_calls {
        entries.push(("c", calls.clone()));
    }
    pack_fields(&entries)
}

/// Unpack a stored JSON body blob (`unpack_bodies` parity), tolerant of corrupt input.
pub fn unpack_bodies(raw: &[u8]) -> BodyFields {
    let Ok(text) = std::str::from_utf8(raw) else {
        return BodyFields::default();
    };
    let Ok(Value::Object(map)) = serde_json::from_str::<Value>(text) else {
        return BodyFields::default();
    };
    BodyFields {
        input_text: map
            .get("i")
            .and_then(|v| v.as_str().map(ToString::to_string)),
        output_text: map
            .get("o")
            .and_then(|v| v.as_str().map(ToString::to_string)),
        thinking_text: map
            .get("t")
            .and_then(|v| v.as_str().map(ToString::to_string)),
        tool_calls: map.get("c").cloned(),
    }
}

/// Merge a `rest` BodyFields and `input` BodyFields (prompt wins on `i` collision).
pub fn merge_body_fields(rest: BodyFields, input: BodyFields) -> BodyFields {
    BodyFields {
        input_text: input.input_text.or(rest.input_text),
        output_text: input.output_text.or(rest.output_text),
        thinking_text: input.thinking_text.or(rest.thinking_text),
        tool_calls: input.tool_calls.or(rest.tool_calls),
    }
}

/// Compress bytes using Zstd, optionally with a raw Zstd dictionary.
pub fn compress_zstd(data: &[u8], level: i32, dict: Option<&[u8]>) -> Result<Vec<u8>> {
    let out = Vec::new();
    let mut encoder = match dict {
        Some(d) => zstd::stream::Encoder::with_dictionary(out, level, d)
            .context("create zstd dict encoder")?,
        None => zstd::stream::Encoder::new(out, level).context("create zstd encoder")?,
    };
    encoder.write_all(data).context("zstd write")?;
    encoder.finish().context("zstd finish")
}

/// Decompress bytes using Zstd, optionally with a raw Zstd dictionary.
pub fn decompress_zstd(data: &[u8], dict: Option<&[u8]>) -> Result<Vec<u8>> {
    let cursor = Cursor::new(data);
    let mut out = Vec::new();
    match dict {
        Some(d) => {
            let mut decoder = zstd::stream::Decoder::with_dictionary(cursor, d)
                .context("create zstd dict decoder")?;
            decoder.read_to_end(&mut out).context("zstd dict read")?;
        }
        None => {
            let mut decoder = zstd::stream::Decoder::new(cursor).context("create zstd decoder")?;
            decoder.read_to_end(&mut out).context("zstd read")?;
        }
    }
    Ok(out)
}

/// Train a Zstd dictionary from samples (`zstd::dict::from_samples`).
pub fn train_dictionary(samples: &[&[u8]], dict_size: usize) -> Result<Vec<u8>> {
    if samples.is_empty() {
        bail!("cannot train zstd dictionary from zero samples");
    }
    zstd::dict::from_samples(samples, dict_size).context("zstd dictionary training failed")
}

/// Encode a wire snapshot payload (`_WIRE_ENVELOPE_V1 = 1` + varint(dict_id) + zstd_frame),
/// returning plain Text if compression does not shrink the UTF-8 byte length.
pub fn encode_wire_body(
    text: &str,
    dict_id: u64,
    dict_bytes: Option<&[u8]>,
    level: Option<i32>,
    compress: bool,
) -> Result<WireBodyStored> {
    if !compress {
        return Ok(WireBodyStored::Text(text.to_string()));
    }
    let raw = text.as_bytes();
    let zstd_level = level.unwrap_or(BODY_COMPRESSION_LEVEL);
    let active_dict = if dict_id > 0 { dict_bytes } else { None };
    let frame = compress_zstd(raw, zstd_level, active_dict)?;
    let mut envelope = Vec::with_capacity(1 + 10 + frame.len());
    envelope.push(WIRE_ENVELOPE_V1);
    envelope.extend_from_slice(&encode_varint(dict_id));
    envelope.extend_from_slice(&frame);
    if envelope.len() < raw.len() {
        Ok(WireBodyStored::Blob(envelope))
    } else {
        Ok(WireBodyStored::Text(text.to_string()))
    }
}

/// Parse a `_WIRE_ENVELOPE_V1` envelope into `(dict_id, zstd_frame_slice)`.
pub fn parse_wire_envelope(data: &[u8]) -> Result<(u64, &[u8])> {
    if data.first().copied() != Some(WIRE_ENVELOPE_V1) {
        bail!("unknown wire snapshot envelope");
    }
    let (dict_id, offset) = decode_varint(data, 1)?;
    Ok((dict_id, &data[offset..]))
}

/// Compute the 8-byte little-endian `(crc32, len & 0xffffffff)` check trailer for chunked prompts.
pub fn chunk_check(text: &[u8]) -> [u8; CHUNK_CHECK_BYTES] {
    let crc = crc32fast::hash(text);
    let len = (text.len() as u64 & 0xFFFF_FFFF) as u32;
    let mut out = [0u8; CHUNK_CHECK_BYTES];
    out[0..4].copy_from_slice(&crc.to_le_bytes());
    out[4..8].copy_from_slice(&len.to_le_bytes());
    out
}

/// Encode a chunked prompt envelope (`_CHUNK_ENVELOPE_V1 = 0xC1`).
pub fn encode_chunk_envelope(chunk_ids: &[u64], text: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + 8 + chunk_ids.len() * 3 + CHUNK_CHECK_BYTES);
    out.push(CHUNK_ENVELOPE_V1);
    out.extend_from_slice(&encode_varint(chunk_ids.len() as u64));
    for &id in chunk_ids {
        out.extend_from_slice(&encode_varint(id));
    }
    out.extend_from_slice(&chunk_check(text));
    out
}

/// Decode a chunked prompt envelope into `(chunk_ids, check_8_bytes)`.
pub fn decode_chunk_envelope(data: &[u8]) -> Result<(Vec<u64>, [u8; CHUNK_CHECK_BYTES])> {
    if data.len() < CHUNK_CHECK_BYTES + 2 {
        bail!("chunk envelope too short");
    }
    let end = data.len() - CHUNK_CHECK_BYTES;
    if data[0] != CHUNK_ENVELOPE_V1 {
        bail!("unknown chunk envelope");
    }
    let (count, mut offset) = decode_varint(data, 1)?;
    if offset > end {
        bail!("chunk envelope varint overflow");
    }
    let mut ids = Vec::with_capacity((count as usize).min(4096));
    while offset < end {
        let (chunk_id, next) = decode_varint(data, offset)?;
        if next > end {
            bail!("chunk envelope varint crosses trailer");
        }
        ids.push(chunk_id);
        offset = next;
    }
    if ids.len() as u64 != count {
        bail!(
            "chunk envelope has wrong chunk count: expected {count}, got {}",
            ids.len()
        );
    }
    let mut check = [0u8; CHUNK_CHECK_BYTES];
    check.copy_from_slice(&data[end..]);
    Ok((ids, check))
}

/// Hex SHA-256 of bytes (`hashlib.sha256(b).hexdigest()`).
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Raw 32-byte SHA-256 of bytes.
pub fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(bytes);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// First 8 bytes of SHA-256 for `request_values` / `attempt_skip_sets` digest column.
pub fn value_digest(text: &str) -> [u8; VALUE_DIGEST_BYTES] {
    let digest = Sha256::digest(text.as_bytes());
    let mut out = [0u8; VALUE_DIGEST_BYTES];
    out.copy_from_slice(&digest[..VALUE_DIGEST_BYTES]);
    out
}

/// Canonicalize a tool definition matching `core/tool_catalogue.py::canonical_tool_definition`.
pub fn canonical_tool_definition(tool: &Value) -> Option<String> {
    let Value::Object(map) = tool else {
        return None;
    };
    let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
    for (k, v) in map {
        if k == "cache_control" {
            continue;
        }
        sorted.insert(k.clone(), canonical_sort_value(v));
    }
    let obj = Value::Object(Map::from_iter(sorted));
    Some(serde_json::to_string(&obj).unwrap_or_default())
}

fn canonical_sort_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut sorted = Map::new();
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for k in keys {
                if let Some(v) = map.get(k) {
                    sorted.insert(k.clone(), canonical_sort_value(v));
                }
            }
            Value::Object(sorted)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical_sort_value).collect()),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varint_roundtrip() {
        for v in [0u64, 1, 127, 128, 16383, 16384, 1_000_000, u64::MAX] {
            let enc = encode_varint(v);
            let (dec, next) = decode_varint(&enc, 0).expect("decode varint");
            assert_eq!(dec, v);
            assert_eq!(next, enc.len());
        }
    }

    #[test]
    fn pack_and_unpack_bodies_ascii_parity() {
        let input = pack_input_blob(Some("Hello café — 🚀")).expect("packed");
        let text = std::str::from_utf8(&input).expect("ascii");
        assert!(text.starts_with(r#"{"i":"Hello caf\u00e9 \u2014 \ud83d\ude80""#));
        let unpacked = unpack_bodies(&input);
        assert_eq!(unpacked.input_text.as_deref(), Some("Hello café — 🚀"));
    }

    #[test]
    fn zstd_dict_roundtrip_and_wire_envelope() {
        let samples_owned: Vec<Vec<u8>> = (0..64)
            .map(|i| {
                format!(
                    r#"{{"model":"claude-sonnet-4-5","max_tokens":1024,"system":"You are a helpful coding assistant working in workspace #{i}","messages":[{{"role":"user","content":"Inspect file src/main.rs line {i}"}}]}}"#
                )
                .into_bytes()
            })
            .collect();
        let sample_refs: Vec<&[u8]> = samples_owned.iter().map(Vec::as_slice).collect();
        let dict = train_dictionary(&sample_refs, 8 * 1024).expect("train dict");
        let payload = std::str::from_utf8(&samples_owned[0]).expect("utf8");
        let stored = encode_wire_body(payload, 3, Some(&dict), Some(9), true).expect("encode");
        let WireBodyStored::Blob(blob) = stored else {
            panic!("expected compressed wire blob");
        };
        let (dict_id, frame) = parse_wire_envelope(&blob).expect("parse envelope");
        assert_eq!(dict_id, 3);
        let decoded = decompress_zstd(frame, Some(&dict)).expect("decompress");
        assert_eq!(decoded, payload.as_bytes());
    }

    #[test]
    fn chunk_envelope_roundtrip() {
        let text = b"line 1\nline 2\nline 3\n";
        let env = encode_chunk_envelope(&[10, 200, 3000], text);
        assert_eq!(env[0], CHUNK_ENVELOPE_V1);
        let (ids, check) = decode_chunk_envelope(&env).expect("decode chunk env");
        assert_eq!(ids, vec![10, 200, 3000]);
        assert_eq!(check, chunk_check(text));
    }
}

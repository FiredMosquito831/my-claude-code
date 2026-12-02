//! Upstream HTTP/SOCKS client pool, ChatGPT Zstd compression, and corrupt-gzip error parity.
//!
//! Mirrors `providers/http.py:143-207` and `providers/chatgpt_oauth/provider.py:198`.

use std::collections::HashMap;
use std::io::Read as _;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result};
use flate2::read::{DeflateDecoder, GzDecoder, ZlibDecoder};
use serde_json::{Map, Value};

/// Conditional `Content-Encoding: zstd` threshold (`768 KiB`) for ChatGPT OAuth (`providers/chatgpt_oauth/provider.py:198`).
pub const CHATGPT_OAUTH_ZSTD_THRESHOLD_BYTES: usize = 786_432;

/// Zstd compression level (`3`) matching Python `providers/chatgpt_oauth/provider.py:199`.
pub const CHATGPT_OAUTH_ZSTD_LEVEL: i32 = 3;

/// Maximum raw bytes preserved when a `>=400` response body cannot be decoded (`providers/http.py:60`).
pub const ERROR_BODY_RAW_MAX_BYTES: usize = 4096;

/// Hex head byte cap for recorded response head (`providers/http.py:80`).
const HEAD_BODY_HEX_BYTES: usize = 128;

/// Maximum header string length recorded in `ResponseHeadRecord` (`providers/http.py:84`).
const HEAD_VALUE_MAX_CHARS: usize = 200;

const HEAD_HEADERS: [(&str, &str); 8] = [
    ("content_type", "content-type"),
    ("content_encoding", "content-encoding"),
    ("content_length", "content-length"),
    ("transfer_encoding", "transfer-encoding"),
    ("server", "server"),
    ("cf_ray", "cf-ray"),
    ("cf_placement", "cf-placement"),
    ("retry_after", "retry-after"),
];

type ClientCacheKey = (Option<String>, u64, u64);
type ClientCacheMap = HashMap<ClientCacheKey, reqwest::Client>;

/// Pooled `reqwest::Client` cache supporting direct + `http://`, `https://`, `socks5://`, `socks5h://` proxies.
#[derive(Clone)]
pub struct UpstreamClientPool {
    clients: Arc<Mutex<ClientCacheMap>>,
}

impl Default for UpstreamClientPool {
    fn default() -> Self {
        Self::new()
    }
}

impl UpstreamClientPool {
    pub fn new() -> Self {
        Self {
            clients: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn client_for_proxy(&self, proxy_url: Option<&str>) -> Result<reqwest::Client> {
        self.client_for_proxy_with_timeouts(proxy_url, 15.0, 120.0)
    }

    pub fn client_for_proxy_with_timeouts(
        &self,
        proxy_url: Option<&str>,
        connect_timeout_s: f64,
        read_timeout_s: f64,
    ) -> Result<reqwest::Client> {
        let normalized_url = proxy_url
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let connect_ms = ((connect_timeout_s.max(0.5)) * 1000.0).round() as u64;
        let read_ms = if read_timeout_s > 0.0 {
            (read_timeout_s * 1000.0).round() as u64
        } else {
            0
        };
        let key = (normalized_url.clone(), connect_ms, read_ms);
        {
            let guard = self.clients.lock().expect("proxy client cache lock");
            if let Some(existing) = guard.get(&key) {
                return Ok(existing.clone());
            }
        }
        let client =
            build_client(normalized_url.as_deref(), connect_ms, read_ms).with_context(|| {
                format!(
                    "building reqwest client for proxy {:?}",
                    normalized_url.as_deref().unwrap_or("direct")
                )
            })?;
        let mut guard = self.clients.lock().expect("proxy client cache lock");
        Ok(guard.entry(key).or_insert_with(|| client).clone())
    }
}

fn build_client(
    proxy_url: Option<&str>,
    connect_timeout_ms: u64,
    read_timeout_ms: u64,
) -> Result<reqwest::Client> {
    let mut builder = reqwest::Client::builder()
        .use_rustls_tls()
        .connect_timeout(Duration::from_millis(connect_timeout_ms))
        .pool_idle_timeout(Duration::from_secs(60));
    if read_timeout_ms > 0 {
        builder = builder.read_timeout(Duration::from_millis(read_timeout_ms));
    }
    if let Some(url) = proxy_url {
        let proxy =
            reqwest::Proxy::all(url).with_context(|| format!("invalid proxy URL '{url}'"))?;
        builder = builder.proxy(proxy);
    } else {
        builder = builder.no_proxy();
    }
    builder.build().context("failed to build reqwest client")
}

/// Serialize `body` to compact JSON, compressing with Zstd level 3 when `force_zstd` or `>= 768 KiB`.
pub fn encode_chatgpt_request_body(body: &Value, force_zstd: bool) -> Result<(Vec<u8>, bool)> {
    let raw = serde_json::to_vec(body).context("serializing ChatGPT request JSON")?;
    if force_zstd || raw.len() >= CHATGPT_OAUTH_ZSTD_THRESHOLD_BYTES {
        let compressed = zstd::bulk::compress(&raw, CHATGPT_OAUTH_ZSTD_LEVEL)
            .context("compressing ChatGPT request body with zstd level 3")?;
        return Ok((compressed, true));
    }
    Ok((raw, false))
}

/// Decoded or safely-preserved `>=400` upstream error body (`providers/http.py:88-207`).
#[derive(Debug, Clone)]
pub struct UpstreamErrorBody {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub content: Vec<u8>,
    pub decoded: bool,
    pub head: Option<Value>,
    pub raw: Vec<u8>,
}

fn truncate_head_value(raw: &str) -> String {
    if raw.chars().count() <= HEAD_VALUE_MAX_CHARS {
        return raw.to_string();
    }
    let truncated: String = raw.chars().take(HEAD_VALUE_MAX_CHARS).collect();
    format!("{truncated}…")
}

fn hex_prefix(bytes: &[u8], max_bytes: usize) -> String {
    let slice = &bytes[..bytes.len().min(max_bytes)];
    let mut out = String::with_capacity(slice.len() * 2);
    for b in slice {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// Build allow-listed response head record matching `providers/http.py::response_head_record`.
pub fn response_head_record(
    status_code: u16,
    headers: &[(String, String)],
    raw: &[u8],
    decode_error: Option<&str>,
) -> Value {
    let mut record = Map::new();
    record.insert("status".to_string(), Value::from(status_code));
    for (field_name, header_name) in HEAD_HEADERS {
        if let Some((_, val)) = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(header_name))
            && !val.is_empty()
        {
            record.insert(
                field_name.to_string(),
                Value::from(truncate_head_value(val)),
            );
        }
    }
    if !raw.is_empty() {
        record.insert(
            "body_head_hex".to_string(),
            Value::from(hex_prefix(raw, HEAD_BODY_HEX_BYTES)),
        );
        record.insert("body_bytes".to_string(), Value::from(raw.len()));
    }
    if let Some(err) = decode_error
        && !err.is_empty()
    {
        record.insert(
            "decode_error".to_string(),
            Value::from(truncate_head_value(err)),
        );
    }
    Value::Object(record)
}

/// Filter out `content-encoding` and `content-length` while preserving all other headers.
pub fn error_response_headers(headers: &[(String, String)]) -> Vec<(String, String)> {
    headers
        .iter()
        .filter(|(k, _)| {
            !k.eq_ignore_ascii_case("content-encoding") && !k.eq_ignore_ascii_case("content-length")
        })
        .cloned()
        .collect()
}

/// Decode compressed wire bytes (`gzip`, `x-gzip`, `deflate`, `zstd`) or return raw bytes for `identity`.
pub fn decode_wire_bytes(raw: &[u8], content_encoding: Option<&str>) -> Result<Vec<u8>, String> {
    let Some(enc_raw) = content_encoding else {
        return Ok(raw.to_vec());
    };
    let mut current = raw.to_vec();
    for encoding in enc_raw
        .split(',')
        .rev()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        match encoding.to_ascii_lowercase().as_str() {
            "identity" => {}
            "gzip" | "x-gzip" => {
                let mut decoder = GzDecoder::new(current.as_slice());
                let mut out = Vec::new();
                decoder
                    .read_to_end(&mut out)
                    .map_err(|e| format!("gzip decode failed: {e}"))?;
                current = out;
            }
            "deflate" => {
                let mut zlib = ZlibDecoder::new(current.as_slice());
                let mut out = Vec::new();
                if zlib.read_to_end(&mut out).is_ok() {
                    current = out;
                } else {
                    let mut raw_deflate = DeflateDecoder::new(current.as_slice());
                    let mut out2 = Vec::new();
                    raw_deflate
                        .read_to_end(&mut out2)
                        .map_err(|e| format!("deflate decode failed: {e}"))?;
                    current = out2;
                }
            }
            "zstd" => {
                let decoded = zstd::stream::decode_all(current.as_slice())
                    .map_err(|e| format!("zstd decode failed: {e}"))?;
                current = decoded;
            }
            other => {
                return Err(format!("unsupported Content-Encoding '{other}'"));
            }
        }
    }
    Ok(current)
}

/// Read an upstream `>=400` response body raw-first so corrupt `Content-Encoding` NEVER drops status/headers.
pub async fn read_upstream_error_body(resp: reqwest::Response) -> UpstreamErrorBody {
    let status = resp.status().as_u16();
    let raw_headers: Vec<(String, String)> = resp
        .headers()
        .iter()
        .filter_map(|(k, v)| {
            v.to_str()
                .ok()
                .map(|val| (k.as_str().to_string(), val.to_string()))
        })
        .collect();
    let content_encoding = raw_headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-encoding"))
        .map(|(_, v)| v.as_str());

    let raw = match resp.bytes().await {
        Ok(bytes) => bytes.to_vec(),
        Err(err) => {
            let msg = format!("wire read failed: {err}");
            return UpstreamErrorBody {
                status,
                headers: error_response_headers(&raw_headers),
                content: msg.clone().into_bytes(),
                decoded: false,
                head: Some(response_head_record(status, &raw_headers, &[], Some(&msg))),
                raw: Vec::new(),
            };
        }
    };

    match decode_wire_bytes(&raw, content_encoding) {
        Ok(decoded) => UpstreamErrorBody {
            status,
            headers: error_response_headers(&raw_headers),
            content: decoded,
            decoded: true,
            head: None,
            raw,
        },
        Err(decode_err) => {
            let capped_raw = raw[..raw.len().min(ERROR_BODY_RAW_MAX_BYTES)].to_vec();
            let head = response_head_record(status, &raw_headers, &raw, Some(&decode_err));
            UpstreamErrorBody {
                status,
                headers: error_response_headers(&raw_headers),
                content: capped_raw,
                decoded: false,
                head: Some(head),
                raw,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use serde_json::json;
    use std::io::Write as _;

    #[test]
    fn chatgpt_zstd_threshold_matches_python() {
        let small = json!({"model": "gpt-5", "input": "hello"});
        let (bytes_small, compressed_small) =
            encode_chatgpt_request_body(&small, false).expect("encode small");
        assert!(!compressed_small);
        assert!(bytes_small.len() < CHATGPT_OAUTH_ZSTD_THRESHOLD_BYTES);

        let big_text = "a".repeat(CHATGPT_OAUTH_ZSTD_THRESHOLD_BYTES + 100);
        let big = json!({"model": "gpt-5", "input": big_text});
        let (bytes_big, compressed_big) =
            encode_chatgpt_request_body(&big, false).expect("encode big");
        assert!(compressed_big);
        assert!(bytes_big.len() < big_text.len());
        let round_trip = zstd::stream::decode_all(bytes_big.as_slice()).expect("decode zstd");
        let parsed: Value = serde_json::from_slice(&round_trip).expect("valid json");
        assert_eq!(parsed["model"], "gpt-5");
    }

    #[test]
    fn decodes_valid_gzip_and_preserves_corrupt_gzip_head() {
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(br#"{"error":"rate_limit"}"#).unwrap();
        let gz = enc.finish().unwrap();
        let ok = decode_wire_bytes(&gz, Some("gzip")).expect("valid gzip");
        assert_eq!(ok, br#"{"error":"rate_limit"}"#);

        let plaintext_err = br#"{"error":{"message":"bad model"}}"#;
        let err = decode_wire_bytes(plaintext_err, Some("gzip")).unwrap_err();
        assert!(err.contains("gzip decode failed"));
        let headers = vec![
            ("content-encoding".to_string(), "gzip".to_string()),
            ("cf-ray".to_string(), "8abc123-OTP".to_string()),
            ("retry-after".to_string(), "12".to_string()),
        ];
        let head = response_head_record(400, &headers, plaintext_err, Some(&err));
        assert_eq!(head["status"], 400);
        assert_eq!(head["cf_ray"], "8abc123-OTP");
        assert_eq!(head["retry_after"], "12");
        assert!(
            head["body_head_hex"]
                .as_str()
                .unwrap()
                .starts_with("7b226572726f7222")
        );
        let filtered = error_response_headers(&headers);
        assert!(filtered.iter().any(|(k, _)| k == "cf-ray"));
        assert!(!filtered.iter().any(|(k, _)| k == "content-encoding"));
    }
}

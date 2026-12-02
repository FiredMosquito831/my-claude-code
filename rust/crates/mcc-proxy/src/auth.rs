//! Inbound proxy authentication and loopback admin access checks.
//!
//! Mirrors `api/dependencies.py::require_proxy_auth`, `api/app.py::http_exception_handler`,
//! and `api/admin_routes.py::require_loopback_admin`.

use std::net::SocketAddr;

use axum::Json;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const PROXY_FORWARDING_HEADERS: [&str; 11] = [
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-real-ip",
    "true-client-ip",
    "tailscale-user-login",
    "tailscale-user-name",
    "cf-connecting-ip",
    "cf-ray",
    "via",
];

/// Result of failing inbound proxy authentication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthFailure {
    Missing,
    Invalid,
}

impl AuthFailure {
    pub fn detail(self) -> &'static str {
        match self {
            Self::Missing => "Missing proxy authentication token",
            Self::Invalid => "Invalid proxy authentication token",
        }
    }

    /// Build a `401` JSON response matching Python's surface-specific error envelopes.
    pub fn into_response_for_path(self, path: &str, request_id: &str) -> Response {
        let detail = self.detail();
        let body = if path.starts_with("/v1beta/") || path.starts_with("/v1beta:") {
            json!({
                "error": {
                    "code": 401,
                    "message": detail,
                    "status": "UNAUTHENTICATED",
                }
            })
        } else if is_openai_http_error_surface(path) {
            json!({
                "error": {
                    "message": detail,
                    "type": "authentication_error",
                }
            })
        } else {
            json!({ "detail": detail })
        };

        let mut resp = (StatusCode::UNAUTHORIZED, Json(body)).into_response();
        if let Ok(val) = request_id.parse::<axum::http::HeaderValue>() {
            resp.headers_mut().insert("request-id", val.clone());
            resp.headers_mut().insert("x-request-id", val);
        }
        if is_openai_http_error_surface(path)
            && let Ok(val) = "Bearer".parse()
        {
            resp.headers_mut().insert("www-authenticate", val);
        }
        resp
    }
}

fn is_openai_http_error_surface(path: &str) -> bool {
    path.starts_with("/v1/images")
        || path.starts_with("/v1/audio")
        || path.starts_with("/v1/videos")
        || path == "/v1/websearch"
        || path.starts_with("/v1/websearch/")
}

/// Extract presented proxy token in exact `api/dependencies.py` precedence:
/// `Authorization: Bearer <tok>` > `x-api-key` > `x-goog-api-key` > `?key=<tok>`.
pub fn extract_presented_token(headers: &HeaderMap, query: Option<&str>) -> Option<String> {
    if let Some(auth_val) = headers.get("authorization").and_then(|v| v.to_str().ok())
        && !auth_val.is_empty()
    {
        let trimmed = auth_val.trim();
        let mut split = trimmed.splitn(2, char::is_whitespace);
        let scheme = split.next().unwrap_or("");
        let rest = split.next().map(str::trim);
        if scheme.eq_ignore_ascii_case("bearer")
            && let Some(token) = rest
        {
            return Some(token.to_string());
        }
        return Some(String::new());
    }

    if let Some(api_key) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        return Some(api_key.trim().to_string());
    }

    if let Some(goog_key) = headers.get("x-goog-api-key").and_then(|v| v.to_str().ok()) {
        return Some(goog_key.trim().to_string());
    }

    if let Some(q) = query
        && let Some(key_val) = extract_query_param(q, "key")
    {
        return Some(key_val.trim().to_string());
    }

    None
}

fn extract_query_param(query: &str, name: &str) -> Option<String> {
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k_raw, v_raw) = pair.split_once('=').unwrap_or((pair, ""));
        let k = percent_decode(k_raw);
        if k == name {
            return Some(percent_decode(v_raw));
        }
    }
    None
}

fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(h), Some(l)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2])) {
                    out.push((h << 4) | l);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Compute lowercase hex SHA-256 of `token`.
pub fn sha256_hex_lowercase(token: &str) -> String {
    let digest = Sha256::digest(token.as_bytes());
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Verify presented inbound token against `ServerSnapshot.inbound_auth_token_sha256`.
pub fn verify_proxy_auth(
    expected_sha256: Option<&str>,
    headers: &HeaderMap,
    query: Option<&str>,
) -> Result<(), AuthFailure> {
    let Some(expected_hex) = expected_sha256.filter(|s| !s.is_empty()) else {
        return Ok(());
    };

    let Some(presented) = extract_presented_token(headers, query) else {
        return Err(AuthFailure::Missing);
    };
    if presented.is_empty() {
        return Err(AuthFailure::Invalid);
    }

    let presented_hex = sha256_hex_lowercase(&presented);
    if constant_time_eq(
        presented_hex.as_bytes(),
        expected_hex.to_ascii_lowercase().as_bytes(),
    ) {
        Ok(())
    } else {
        Err(AuthFailure::Invalid)
    }
}

/// Verify that a request to `/admin` or `/admin/*` originates directly from loopback.
pub fn require_loopback_admin(
    peer: Option<SocketAddr>,
    headers: &HeaderMap,
) -> Result<(), (StatusCode, Json<Value>)> {
    for header in PROXY_FORWARDING_HEADERS {
        if headers.contains_key(header) {
            return Err((
                StatusCode::FORBIDDEN,
                Json(json!({ "detail": "Admin UI is local-only and rejects proxied requests" })),
            ));
        }
    }

    let is_loopback_peer = peer
        .map(|addr| addr.ip().to_canonical().is_loopback())
        .unwrap_or(false);
    if !is_loopback_peer {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({ "detail": "Admin UI is local-only" })),
        ));
    }

    if let Some(origin) = headers.get("origin").and_then(|v| v.to_str().ok())
        && !origin.is_empty()
        && !origin_is_local(origin)
    {
        return Err((
            StatusCode::FORBIDDEN,
            Json(json!({ "detail": "Admin UI is local-only" })),
        ));
    }

    Ok(())
}

fn origin_is_local(origin: &str) -> bool {
    let Some((_, after_scheme)) = origin.split_once("://") else {
        return false;
    };
    let authority = after_scheme.split('/').next().unwrap_or("");
    let host = if let Some(stripped) = authority.strip_prefix('[') {
        stripped.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    let normalized = host.trim().to_ascii_lowercase();
    if normalized == "localhost" {
        return true;
    }
    normalized
        .parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.to_canonical().is_loopback())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn extracts_tokens_in_exact_precedence() {
        let mut headers = HeaderMap::new();
        headers.insert("x-api-key", HeaderValue::from_static("api-key-tok"));
        headers.insert("x-goog-api-key", HeaderValue::from_static("goog-tok"));
        assert_eq!(
            extract_presented_token(&headers, Some("key=query-tok")).as_deref(),
            Some("api-key-tok")
        );

        headers.insert(
            "authorization",
            HeaderValue::from_static("Bearer bearer-tok"),
        );
        assert_eq!(
            extract_presented_token(&headers, Some("key=query-tok")).as_deref(),
            Some("bearer-tok")
        );

        // Non-bearer authorization returns empty string -> Invalid (not Missing)
        headers.insert("authorization", HeaderValue::from_static("Basic xyz"));
        assert_eq!(
            extract_presented_token(&headers, Some("key=query-tok")).as_deref(),
            Some("")
        );

        // Empty authorization falls through to x-api-key
        headers.insert("authorization", HeaderValue::from_static(""));
        assert_eq!(
            extract_presented_token(&headers, Some("key=query-tok")).as_deref(),
            Some("api-key-tok")
        );

        headers.remove("authorization");
        headers.remove("x-api-key");
        assert_eq!(
            extract_presented_token(&headers, Some("key=query-tok")).as_deref(),
            Some("goog-tok")
        );

        headers.remove("x-goog-api-key");
        assert_eq!(
            extract_presented_token(&headers, Some("foo=1&key=query%2Dtok")).as_deref(),
            Some("query-tok")
        );
        assert_eq!(extract_presented_token(&headers, None), None);
    }

    #[test]
    fn verifies_digest_constant_time() {
        let digest = sha256_hex_lowercase("secret-123");
        let mut headers = HeaderMap::new();
        assert_eq!(
            verify_proxy_auth(Some(&digest), &headers, None),
            Err(AuthFailure::Missing)
        );
        headers.insert("x-api-key", HeaderValue::from_static("wrong"));
        assert_eq!(
            verify_proxy_auth(Some(&digest), &headers, None),
            Err(AuthFailure::Invalid)
        );
        headers.insert("x-api-key", HeaderValue::from_static("secret-123"));
        assert_eq!(verify_proxy_auth(Some(&digest), &headers, None), Ok(()));
        assert_eq!(verify_proxy_auth(None, &HeaderMap::new(), None), Ok(()));
    }

    #[test]
    fn loopback_admin_rejects_proxy_headers_and_remote_ips() {
        let lo: SocketAddr = "127.0.0.1:12345".parse().unwrap();
        let remote: SocketAddr = "192.168.1.50:12345".parse().unwrap();
        let mut headers = HeaderMap::new();
        assert!(require_loopback_admin(Some(lo), &headers).is_ok());
        assert!(require_loopback_admin(Some(remote), &headers).is_err());

        headers.insert("x-forwarded-for", HeaderValue::from_static("127.0.0.1"));
        assert!(require_loopback_admin(Some(lo), &headers).is_err());
    }
}

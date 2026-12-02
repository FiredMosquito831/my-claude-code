//! Concurrent strict-TLS proxy checker (`application/proxy_check.py`, `config/proxy_chains.py`).
//!
//! NEVER weakens TLS verification (`danger_accept_invalid_certs` is strictly forbidden).
//! `TLS_INTERCEPTED` is detected exclusively via standard certificate verification failure.

use std::collections::HashMap;
use std::error::Error as StdError;
use std::io::ErrorKind;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::net::TcpStream;
use tokio::sync::Semaphore;
use tokio::time::timeout;
use url::Url;

use crate::proxy_fetch::mask_proxy_label;
use crate::tor_control::now_iso_utc;

pub const PROXY_CHECK_TIMEOUT_SECONDS: f64 = 10.0;
pub const PROXY_CHECK_MAX_CONCURRENCY: usize = 4;
pub const PROXY_CLOSE_TIMEOUT_SECONDS: f64 = 1.0;
pub const CHECK_BUDGET_MARGIN_SECONDS: f64 = 5.0;
pub const EXIT_IP_MAX_CHARS: usize = 64;
pub const EXIT_IP_PROVIDER_TRACE: &str = "provider";
pub const TRACE_PATH: &str = "/cdn-cgi/trace";
pub const HTTPS_DEFAULT_PORT: u16 = 443;

pub const CHECK_DEPTH_TLS: &str = "tls";
pub const CHECK_DEPTH_REQUEST: &str = "request";

pub const TLS_STRICT: &str = "strict";
pub const TLS_UNKNOWN: &str = "unknown";
pub const TLS_INTERCEPTED: &str = "intercepted";

pub const FAILURE_REFUSED: &str = "refused";
pub const FAILURE_CONNECT_TIMEOUT: &str = "connect_timeout";
pub const FAILURE_TUNNEL: &str = "tunnel";
pub const FAILURE_TLS_TIMEOUT: &str = "tls_timeout";
pub const FAILURE_OTHER: &str = "other";

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ExitIdentity {
    pub ip: String,
    pub country: String,
    pub asn: String,
    pub warp: String,
    pub via: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProxyCheckRecord {
    pub at: String,
    pub ok: bool,
    pub latency_ms: Option<u64>,
    pub tls: String,
    pub detail: String,
    pub exit_ip: String,
    pub depth: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub connect_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tunnel_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tls_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_byte_ms: Option<u64>,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub failure: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tries: Option<u32>,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub state: String,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub exit_country: String,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub exit_asn: String,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub exit_warp: String,
    #[serde(skip_serializing_if = "String::is_empty", default)]
    pub exit_via: String,
}

impl ProxyCheckRecord {
    pub fn intercepted(&self) -> bool {
        self.tls == TLS_INTERCEPTED
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProxyCheckOutcome {
    pub url: String,
    pub label: String,
    pub record: ProxyCheckRecord,
}

pub fn is_provider_trace(setting: &str) -> bool {
    setting.trim().eq_ignore_ascii_case(EXIT_IP_PROVIDER_TRACE)
}

pub fn exit_check_url(setting: &str, destination: &str) -> String {
    let value = setting.trim();
    if value.is_empty() {
        return String::new();
    }
    if !is_provider_trace(value) {
        return value.to_string();
    }
    let Ok(parsed) = Url::parse(destination.trim()) else {
        return String::new();
    };
    let scheme = parsed.scheme();
    if scheme != "https" && scheme != "http" {
        return String::new();
    }
    let Some(host) = parsed.host_str() else {
        return String::new();
    };
    match parsed.port() {
        Some(port) => format!("{scheme}://{host}:{port}{TRACE_PATH}"),
        None => format!("{scheme}://{host}{TRACE_PATH}"),
    }
}

fn short_field(raw: &str) -> String {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed.chars().take(EXIT_IP_MAX_CHARS).collect()
}

fn json_scalar_field(val: Option<&Value>) -> String {
    let Some(v) = val else {
        return String::new();
    };
    if v.is_boolean() {
        return String::new();
    }
    if let Some(s) = v.as_str() {
        return short_field(s);
    }
    if let Some(n) = v.as_i64() {
        return short_field(&n.to_string());
    }
    if let Some(n) = v.as_u64() {
        return short_field(&n.to_string());
    }
    if let Some(n) = v.as_f64() {
        return short_field(&n.to_string());
    }
    String::new()
}

fn parse_trace_fields(body: &str) -> Option<HashMap<String, String>> {
    let mut fields = HashMap::new();
    for line in body.lines() {
        let text = line.trim();
        if text.is_empty() {
            continue;
        }
        let (key, value) = text.split_once('=')?;
        if key.is_empty() || key.contains(' ') {
            return None;
        }
        fields.insert(key.trim().to_ascii_lowercase(), value.trim().to_string());
    }
    if fields.get("ip").is_some_and(|ip| !ip.is_empty()) {
        Some(fields)
    } else {
        None
    }
}

pub fn parse_exit_answer(body: &str, trace_only: bool) -> ExitIdentity {
    let text = body.trim();
    if let Some(trace) = parse_trace_fields(text) {
        return ExitIdentity {
            ip: short_field(trace.get("ip").map_or("", String::as_str)),
            country: short_field(trace.get("loc").map_or("", String::as_str)),
            asn: String::new(),
            warp: short_field(trace.get("warp").map_or("", String::as_str)).to_ascii_lowercase(),
            via: String::new(),
        };
    }
    if trace_only {
        return ExitIdentity::default();
    }
    if text.starts_with('{')
        && let Ok(Value::Object(map)) = serde_json::from_str::<Value>(text)
    {
        let ip = json_scalar_field(map.get("ip"));
        if !ip.is_empty() {
            let country = ["country_code", "countryCode", "country"]
                .iter()
                .map(|k| json_scalar_field(map.get(*k)))
                .find(|s| !s.is_empty())
                .unwrap_or_default();
            let asn = ["asn", "org"]
                .iter()
                .map(|k| json_scalar_field(map.get(*k)))
                .find(|s| !s.is_empty())
                .unwrap_or_default();
            return ExitIdentity {
                ip,
                country,
                asn,
                warp: String::new(),
                via: String::new(),
            };
        }
    }
    ExitIdentity {
        ip: text.chars().take(EXIT_IP_MAX_CHARS).collect(),
        ..ExitIdentity::default()
    }
}

pub fn host_and_port(proxy_url: &str) -> Option<(String, u16)> {
    let parsed = Url::parse(proxy_url.trim()).ok()?;
    let host = parsed.host_str()?.to_string();
    let clean_host = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(&host)
        .to_string();
    if clean_host.is_empty() {
        return None;
    }
    if let Some(port) = parsed.port() {
        return Some((clean_host, port));
    }
    let default_port = match parsed.scheme().to_ascii_lowercase().as_str() {
        "socks5" | "socks5h" => 1080,
        "https" => 443,
        _ => 80,
    };
    Some((clean_host, default_port))
}

fn is_connection_refused(err: &std::io::Error) -> bool {
    err.kind() == ErrorKind::ConnectionRefused || err.raw_os_error() == Some(10061)
}

fn collect_error_chain(err: &dyn StdError) -> String {
    let mut parts = Vec::new();
    let mut current: Option<&dyn StdError> = Some(err);
    let mut depth = 0;
    while let Some(e) = current {
        if depth >= 16 {
            break;
        }
        parts.push(e.to_string());
        current = e.source();
        depth += 1;
    }
    parts.join(" | ")
}

fn is_certificate_failure_text(chain_lower: &str) -> bool {
    chain_lower.contains("invalid peer certificate")
        || chain_lower.contains("certificate verify failed")
        || chain_lower.contains("certificate_verify_failed")
        || chain_lower.contains("self-signed certificate")
        || chain_lower.contains("self signed certificate")
        || chain_lower.contains("unknownissuer")
        || chain_lower.contains("unknown issuer")
        || chain_lower.contains("notvalidforname")
        || chain_lower.contains("not valid for name")
        || chain_lower.contains("badcertificate")
        || chain_lower.contains("bad certificate")
        || (chain_lower.contains("certificate")
            && (chain_lower.contains("invalid")
                || chain_lower.contains("untrusted")
                || chain_lower.contains("expired")
                || chain_lower.contains("revoked")))
}

fn is_tunnel_failure_text(chain_lower: &str) -> bool {
    chain_lower.contains("unsuccessful tunnel")
        || chain_lower.contains("proxy authentication")
        || chain_lower.contains("proxy error")
        || chain_lower.contains("socks")
        || chain_lower.contains("tunnel")
}

fn is_timeout_error(err: &reqwest::Error, chain_lower: &str) -> bool {
    err.is_timeout()
        || chain_lower.contains("timed out")
        || chain_lower.contains("deadline has elapsed")
        || chain_lower.contains("timeout")
}

/// Build a strict-TLS `reqwest::Client` routed through `proxy_url`.
/// NEVER calls `danger_accept_invalid_certs`. Honours `SSL_CERT_FILE` when set.
fn build_proxied_client(
    proxy_url: &str,
    timeout_secs: f64,
    follow_redirects: bool,
) -> Result<reqwest::Client, reqwest::Error> {
    let dur = Duration::from_secs_f64(timeout_secs.max(0.1));
    let redirect = if follow_redirects {
        reqwest::redirect::Policy::default()
    } else {
        reqwest::redirect::Policy::none()
    };

    let mut builder = reqwest::Client::builder()
        .use_rustls_tls()
        .no_gzip()
        .no_deflate()
        .no_brotli()
        .redirect(redirect)
        .connect_timeout(dur)
        .timeout(dur)
        .proxy(reqwest::Proxy::all(proxy_url)?);

    if let Ok(cert_file) = std::env::var("SSL_CERT_FILE") {
        let trimmed = cert_file.trim();
        if !trimmed.is_empty()
            && let Ok(pem_bytes) = std::fs::read(trimmed)
        {
            if let Ok(certs) = reqwest::Certificate::from_pem_bundle(&pem_bytes) {
                for cert in certs {
                    builder = builder.add_root_certificate(cert);
                }
            } else if let Ok(cert) = reqwest::Certificate::from_pem(&pem_bytes) {
                builder = builder.add_root_certificate(cert);
            }
        }
    }

    builder.build()
}

async fn fetch_exit_identity(
    proxy_url: &str,
    exit_url: &str,
    timeout_secs: f64,
    trace: bool,
) -> ExitIdentity {
    let via = if trace {
        EXIT_IP_PROVIDER_TRACE.to_string()
    } else {
        String::new()
    };
    if exit_url.is_empty() {
        return ExitIdentity {
            via,
            ..ExitIdentity::default()
        };
    }

    let Ok(client) = build_proxied_client(proxy_url, timeout_secs, !trace) else {
        return ExitIdentity {
            via,
            ..ExitIdentity::default()
        };
    };

    let dur = Duration::from_secs_f64(timeout_secs.max(0.1));
    let Ok(Ok(resp)) = timeout(dur, client.get(exit_url).send()).await else {
        return ExitIdentity {
            via,
            ..ExitIdentity::default()
        };
    };
    if !resp.status().is_success() {
        return ExitIdentity {
            via,
            ..ExitIdentity::default()
        };
    }
    let Ok(Ok(body)) = timeout(dur, resp.text()).await else {
        return ExitIdentity {
            via,
            ..ExitIdentity::default()
        };
    };
    let mut parsed = parse_exit_answer(&body, trace);
    parsed.via = via;
    parsed
}

/// Run the check against one proxy address and return its verdict.
pub async fn check_proxy(
    proxy_url: &str,
    destination: &str,
    timeout_secs: f64,
    connect_timeout_secs: Option<f64>,
    exit_ip_url: &str,
) -> ProxyCheckRecord {
    let proven = CHECK_DEPTH_REQUEST.to_string();
    let Some((host, port)) = host_and_port(proxy_url) else {
        return ProxyCheckRecord {
            at: now_iso_utc(),
            ok: false,
            latency_ms: None,
            tls: TLS_UNKNOWN.to_string(),
            detail: "not a usable proxy address".to_string(),
            exit_ip: String::new(),
            depth: proven,
            connect_ms: None,
            tunnel_ms: None,
            tls_ms: None,
            first_byte_ms: None,
            failure: FAILURE_OTHER.to_string(),
            tries: None,
            state: String::new(),
            exit_country: String::new(),
            exit_asn: String::new(),
            exit_warp: String::new(),
            exit_via: String::new(),
        };
    };

    let dial_secs = connect_timeout_secs.unwrap_or(timeout_secs).max(0.1);
    let dial_dur = Duration::from_secs_f64(dial_secs);

    // Step 1: TCP connect reachability check to proxy host:port
    let dial_start = Instant::now();
    let tcp_res = timeout(dial_dur, TcpStream::connect((host.as_str(), port))).await;
    let connect_ms = match tcp_res {
        Ok(Ok(stream)) => {
            drop(stream);
            dial_start.elapsed().as_millis() as u64
        }
        Err(_) => {
            return ProxyCheckRecord {
                at: now_iso_utc(),
                ok: false,
                latency_ms: None,
                tls: TLS_UNKNOWN.to_string(),
                detail: format!("no answer from {host}:{port} within {dial_secs:.0}s"),
                exit_ip: String::new(),
                depth: proven,
                connect_ms: None,
                tunnel_ms: None,
                tls_ms: None,
                first_byte_ms: None,
                failure: FAILURE_CONNECT_TIMEOUT.to_string(),
                tries: None,
                state: String::new(),
                exit_country: String::new(),
                exit_asn: String::new(),
                exit_warp: String::new(),
                exit_via: String::new(),
            };
        }
        Ok(Err(io_err)) => {
            let (detail, failure) = if is_connection_refused(&io_err) {
                (
                    format!("{host}:{port} refused the connection: {io_err}"),
                    FAILURE_REFUSED,
                )
            } else {
                (
                    format!("{host}:{port} could not be reached: {io_err}"),
                    FAILURE_OTHER,
                )
            };
            return ProxyCheckRecord {
                at: now_iso_utc(),
                ok: false,
                latency_ms: None,
                tls: TLS_UNKNOWN.to_string(),
                detail,
                exit_ip: String::new(),
                depth: proven,
                connect_ms: None,
                tunnel_ms: None,
                tls_ms: None,
                first_byte_ms: None,
                failure: failure.to_string(),
                tries: None,
                state: String::new(),
                exit_country: String::new(),
                exit_asn: String::new(),
                exit_warp: String::new(),
                exit_via: String::new(),
            };
        }
    };

    // Step 2: Proxied HTTPS strict-TLS probe via reqwest
    let leg_secs = timeout_secs.max(0.1);
    let leg_dur = Duration::from_secs_f64(leg_secs);
    let probe_start = Instant::now();

    let client = match build_proxied_client(proxy_url, leg_secs, false) {
        Ok(c) => c,
        Err(err) => {
            let elapsed = probe_start.elapsed().as_millis() as u64;
            return ProxyCheckRecord {
                at: now_iso_utc(),
                ok: false,
                latency_ms: Some(elapsed),
                tls: TLS_UNKNOWN.to_string(),
                detail: format!("could not build proxy client: {err}"),
                exit_ip: String::new(),
                depth: proven,
                connect_ms: Some(connect_ms),
                tunnel_ms: None,
                tls_ms: None,
                first_byte_ms: None,
                failure: FAILURE_OTHER.to_string(),
                tries: None,
                state: String::new(),
                exit_country: String::new(),
                exit_asn: String::new(),
                exit_warp: String::new(),
                exit_via: String::new(),
            };
        }
    };

    let head_res = timeout(leg_dur, client.head(destination).send()).await;
    let elapsed = probe_start.elapsed().as_millis() as u64;

    match head_res {
        Ok(Ok(_resp)) => {
            let trace = is_provider_trace(exit_ip_url);
            let resolved_exit = exit_check_url(exit_ip_url, destination);
            let identity = if !resolved_exit.is_empty() {
                fetch_exit_identity(proxy_url, &resolved_exit, leg_secs, trace).await
            } else {
                ExitIdentity::default()
            };
            ProxyCheckRecord {
                at: now_iso_utc(),
                ok: true,
                latency_ms: Some(elapsed),
                tls: TLS_STRICT.to_string(),
                detail: String::new(),
                exit_ip: identity.ip,
                depth: proven,
                connect_ms: Some(connect_ms),
                tunnel_ms: None,
                tls_ms: None,
                first_byte_ms: Some(elapsed),
                failure: String::new(),
                tries: None,
                state: String::new(),
                exit_country: identity.country,
                exit_asn: identity.asn,
                exit_warp: identity.warp,
                exit_via: identity.via,
            }
        }
        Err(_) => ProxyCheckRecord {
            at: now_iso_utc(),
            ok: false,
            latency_ms: Some(elapsed),
            tls: TLS_UNKNOWN.to_string(),
            detail: "the proxy did not answer in time".to_string(),
            exit_ip: String::new(),
            depth: proven,
            connect_ms: Some(connect_ms),
            tunnel_ms: None,
            tls_ms: None,
            first_byte_ms: None,
            failure: FAILURE_TLS_TIMEOUT.to_string(),
            tries: None,
            state: String::new(),
            exit_country: String::new(),
            exit_asn: String::new(),
            exit_warp: String::new(),
            exit_via: String::new(),
        },
        Ok(Err(err)) => {
            let chain = collect_error_chain(&err);
            let chain_lower = chain.to_ascii_lowercase();
            if is_certificate_failure_text(&chain_lower) {
                return ProxyCheckRecord {
                    at: now_iso_utc(),
                    ok: false,
                    latency_ms: Some(elapsed),
                    tls: TLS_INTERCEPTED.to_string(),
                    detail:
                        "this proxy breaks certificate validation -- MCC will not route through it"
                            .to_string(),
                    exit_ip: String::new(),
                    depth: proven,
                    connect_ms: Some(connect_ms),
                    tunnel_ms: None,
                    tls_ms: None,
                    first_byte_ms: None,
                    failure: String::new(),
                    tries: None,
                    state: String::new(),
                    exit_country: String::new(),
                    exit_asn: String::new(),
                    exit_warp: String::new(),
                    exit_via: String::new(),
                };
            }

            let (failure, detail) = if is_tunnel_failure_text(&chain_lower) {
                (
                    FAILURE_TUNNEL,
                    format!("the proxy refused the tunnel: {chain}"),
                )
            } else if is_timeout_error(&err, &chain_lower) {
                (
                    FAILURE_TLS_TIMEOUT,
                    "the proxy did not answer in time".to_string(),
                )
            } else {
                (
                    FAILURE_OTHER,
                    format!("could not reach the destination through this proxy: {chain}"),
                )
            };

            ProxyCheckRecord {
                at: now_iso_utc(),
                ok: false,
                latency_ms: Some(elapsed),
                tls: TLS_UNKNOWN.to_string(),
                detail,
                exit_ip: String::new(),
                depth: proven,
                connect_ms: Some(connect_ms),
                tunnel_ms: None,
                tls_ms: None,
                first_byte_ms: None,
                failure: failure.to_string(),
                tries: None,
                state: String::new(),
                exit_country: String::new(),
                exit_asn: String::new(),
                exit_warp: String::new(),
                exit_via: String::new(),
            }
        }
    }
}

/// Check a batch of proxy URLs concurrently using a bounded `tokio::sync::Semaphore`.
pub async fn check_proxies(
    proxy_urls: &[String],
    destination: &str,
    timeout_secs: f64,
    connect_timeout_secs: Option<f64>,
    max_concurrency: usize,
    exit_ip_url: &str,
) -> Vec<ProxyCheckOutcome> {
    let limit = max_concurrency.max(1);
    let semaphore = Arc::new(Semaphore::new(limit));
    let dest = Arc::new(destination.to_string());
    let exit_url = Arc::new(exit_ip_url.to_string());

    let mut handles = Vec::with_capacity(proxy_urls.len());
    for (idx, url) in proxy_urls.iter().enumerate() {
        let sem = semaphore.clone();
        let u = url.clone();
        let d = dest.clone();
        let ex = exit_url.clone();
        handles.push(tokio::spawn(async move {
            let _permit = sem.acquire_owned().await.expect("semaphore closed");
            let label = mask_proxy_label(&u);
            let record = check_proxy(&u, &d, timeout_secs, connect_timeout_secs, &ex).await;
            (
                idx,
                ProxyCheckOutcome {
                    url: u,
                    label,
                    record,
                },
            )
        }));
    }

    let mut ordered: Vec<Option<ProxyCheckOutcome>> = vec![None; proxy_urls.len()];
    for h in handles {
        if let Ok((idx, outcome)) = h.await {
            ordered[idx] = Some(outcome);
        }
    }
    ordered.into_iter().flatten().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn exit_answer_parsers_match_python() {
        let trace = "fl=123f45\nh=opencode.ai\nip=104.28.1.2\nloc=NL\nwarp=ON\n";
        let id = parse_exit_answer(trace, true);
        assert_eq!(id.ip, "104.28.1.2");
        assert_eq!(id.country, "NL");
        assert_eq!(id.warp, "on");

        let json_body =
            r#"{"ip":"198.51.100.9","country":"Netherlands","country_code":"NL","asn":64501}"#;
        let jid = parse_exit_answer(json_body, false);
        assert_eq!(jid.ip, "198.51.100.9");
        assert_eq!(jid.country, "NL");
        assert_eq!(jid.asn, "64501");

        let long_text = "x".repeat(200);
        let tid = parse_exit_answer(&long_text, false);
        assert_eq!(tid.ip.len(), EXIT_IP_MAX_CHARS);
    }

    #[test]
    fn exit_check_url_resolves_provider_and_strips_userinfo() {
        assert_eq!(
            exit_check_url("provider", "https://user:pw@api.example.com:8443/v1"),
            "https://api.example.com:8443/cdn-cgi/trace"
        );
        assert_eq!(exit_check_url("", "https://opencode.ai/zen/v1"), "");
    }

    #[tokio::test]
    async fn closed_port_is_classified_as_refused() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let rec = check_proxy(
            &format!("http://127.0.0.1:{port}"),
            "https://127.0.0.1:443",
            5.0,
            Some(5.0),
            "",
        )
        .await;
        assert!(!rec.ok);
        assert_eq!(rec.tls, TLS_UNKNOWN);
        assert_eq!(rec.failure, FAILURE_REFUSED);
        assert!(rec.detail.contains("refused the connection"));
    }

    #[tokio::test]
    async fn tunnel_rejection_407_is_classified_as_tunnel() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    if n > 0 {
                        let _ = sock
                            .write_all(b"HTTP/1.1 407 Proxy Authentication Required\r\nContent-Length: 0\r\n\r\n")
                            .await;
                    }
                });
            }
        });

        let rec = check_proxy(
            &format!("http://127.0.0.1:{port}"),
            "https://127.0.0.1:9443",
            3.0,
            Some(2.0),
            "",
        )
        .await;
        assert!(!rec.ok);
        assert_eq!(rec.tls, TLS_UNKNOWN);
        assert_eq!(rec.failure, FAILURE_TUNNEL);

        server.abort();
    }

    #[tokio::test]
    async fn stalling_proxy_is_classified_as_tls_timeout() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = [0u8; 1024];
                    let _ = sock.read(&mut buf).await;
                    tokio::time::sleep(Duration::from_secs(5)).await;
                });
            }
        });

        let rec = check_proxy(
            &format!("http://127.0.0.1:{port}"),
            "https://127.0.0.1:9443",
            0.35,
            Some(0.35),
            "",
        )
        .await;
        assert!(!rec.ok);
        assert_eq!(rec.tls, TLS_UNKNOWN);
        assert_eq!(rec.failure, FAILURE_TLS_TIMEOUT);

        server.abort();
    }
}

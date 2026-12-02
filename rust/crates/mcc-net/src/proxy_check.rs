//! Concurrent strict-TLS proxy checker (`application/proxy_check.py`, `config/proxy_chains.py`).
//!
//! NEVER weakens TLS verification (`danger_accept_invalid_certs` is strictly forbidden).
//! `TLS_INTERCEPTED` is detected exclusively via standard certificate verification failure.

use std::collections::{HashMap, HashSet};
use std::error::Error as StdError;
use std::io::ErrorKind;
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64_STANDARD;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, ServerName};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::Semaphore;
use tokio::time::timeout;
use tokio_rustls::TlsConnector;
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

fn env_cert_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let mut seen = HashSet::new();
    if let Ok(cert_file) = std::env::var("SSL_CERT_FILE") {
        let trimmed = cert_file.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() && seen.insert(p.clone()) {
                paths.push(p);
            }
        }
    }
    if let Ok(cert_dir) = std::env::var("SSL_CERT_DIR") {
        for dir in std::env::split_paths(&cert_dir) {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            let mut dir_files: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|ent| ent.path()))
                .filter(|p| {
                    p.is_file()
                        && p.extension().and_then(|s| s.to_str()).is_some_and(|ext| {
                            matches!(ext.to_ascii_lowercase().as_str(), "pem" | "crt" | "cer")
                        })
                })
                .collect();
            dir_files.sort();
            for p in dir_files {
                if seen.insert(p.clone()) {
                    paths.push(p);
                }
            }
        }
    }
    paths
}

fn build_tls_connector() -> Result<TlsConnector, String> {
    let mut roots = rustls::RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    for cert_path in env_cert_paths() {
        let Ok(pem_bytes) = std::fs::read(&cert_path) else {
            continue;
        };
        for item in CertificateDer::pem_slice_iter(&pem_bytes).flatten() {
            let _ = roots.add(item);
        }
    }
    let mut config = rustls::ClientConfig::builder()
        .with_root_certificates(roots)
        .with_no_client_auth();
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(TlsConnector::from(Arc::new(config)))
}

fn destination_host_port(destination: &str) -> Option<(String, u16)> {
    let parsed = Url::parse(destination.trim()).ok()?;
    let host = parsed.host_str()?.to_string();
    let clean = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(&host)
        .to_string();
    if clean.is_empty() {
        return None;
    }
    let port = parsed.port_or_known_default().unwrap_or(HTTPS_DEFAULT_PORT);
    Some((clean, port))
}

fn normalise_depth(depth: &str) -> &'static str {
    if depth.trim().eq_ignore_ascii_case(CHECK_DEPTH_TLS) {
        CHECK_DEPTH_TLS
    } else {
        CHECK_DEPTH_REQUEST
    }
}

/// Build a strict-TLS `reqwest::Client` routed through `proxy_url`.
/// NEVER calls `danger_accept_invalid_certs`. Honours `SSL_CERT_FILE` and `SSL_CERT_DIR`.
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

    for cert_path in env_cert_paths() {
        if let Ok(pem_bytes) = std::fs::read(&cert_path) {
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

async fn open_http_connect_tunnel(
    stream: &mut TcpStream,
    dest_host: &str,
    dest_port: u16,
    userinfo: Option<(&str, &str)>,
) -> Result<(), String> {
    let target = if dest_host.contains(':') {
        format!("[{dest_host}]:{dest_port}")
    } else {
        format!("{dest_host}:{dest_port}")
    };
    let mut req = format!("CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n");
    if let Some((user, pass)) = userinfo {
        let token = B64_STANDARD.encode(format!("{user}:{pass}").as_bytes());
        req.push_str(&format!("Proxy-Authorization: Basic {token}\r\n"));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .await
        .map_err(|e| format!("failed to write HTTP CONNECT: {e}"))?;

    let mut buf = Vec::with_capacity(512);
    let mut chunk = [0u8; 512];
    loop {
        let n = stream
            .read(&mut chunk)
            .await
            .map_err(|e| format!("failed reading HTTP CONNECT reply: {e}"))?;
        if n == 0 {
            return Err("proxy closed connection before answering CONNECT".to_string());
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
        if buf.len() >= 16_384 {
            return Err("HTTP CONNECT reply exceeded 16 KiB".to_string());
        }
    }
    let header_str = String::from_utf8_lossy(&buf);
    let status_line = header_str.lines().next().unwrap_or("");
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok());
    match code {
        Some(200..=299) => Ok(()),
        Some(other) => Err(format!("HTTP {other} from CONNECT ({status_line})")),
        None => Err(format!("malformed HTTP CONNECT status line: {status_line}")),
    }
}

async fn open_socks5_tunnel(
    stream: &mut TcpStream,
    dest_host: &str,
    dest_port: u16,
    userinfo: Option<(&str, &str)>,
) -> Result<(), String> {
    let greeting: Vec<u8> = if userinfo.is_some() {
        vec![0x05, 0x02, 0x00, 0x02]
    } else {
        vec![0x05, 0x01, 0x00]
    };
    stream
        .write_all(&greeting)
        .await
        .map_err(|e| format!("SOCKS5 greeting failed: {e}"))?;
    let mut choice = [0u8; 2];
    stream
        .read_exact(&mut choice)
        .await
        .map_err(|e| format!("SOCKS5 greeting reply failed: {e}"))?;
    if choice[0] != 0x05 {
        return Err(format!("unexpected SOCKS version {}", choice[0]));
    }
    match choice[1] {
        0x00 => {}
        0x02 => {
            let Some((user, pass)) = userinfo else {
                return Err("SOCKS5 requested auth without credentials".to_string());
            };
            let u = user.as_bytes();
            let p = pass.as_bytes();
            if u.len() > 255 || p.len() > 255 {
                return Err("SOCKS5 credentials exceed 255 bytes".to_string());
            }
            let mut auth = Vec::with_capacity(3 + u.len() + p.len());
            auth.push(0x01);
            auth.push(u.len() as u8);
            auth.extend_from_slice(u);
            auth.push(p.len() as u8);
            auth.extend_from_slice(p);
            stream
                .write_all(&auth)
                .await
                .map_err(|e| format!("SOCKS5 auth write failed: {e}"))?;
            let mut auth_resp = [0u8; 2];
            stream
                .read_exact(&mut auth_resp)
                .await
                .map_err(|e| format!("SOCKS5 auth reply failed: {e}"))?;
            if auth_resp[1] != 0x00 {
                return Err("SOCKS5 username/password authentication rejected".to_string());
            }
        }
        other => {
            return Err(format!("SOCKS5 rejected authentication method {other:#x}"));
        }
    }

    let mut req = Vec::with_capacity(8 + dest_host.len());
    req.extend_from_slice(&[0x05, 0x01, 0x00]);
    match dest_host.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => {
            req.push(0x01);
            req.extend_from_slice(&v4.octets());
        }
        Ok(IpAddr::V6(v6)) => {
            req.push(0x04);
            req.extend_from_slice(&v6.octets());
        }
        Err(_) => {
            let hb = dest_host.as_bytes();
            if hb.len() > 255 {
                return Err("destination hostname exceeds 255 bytes".to_string());
            }
            req.push(0x03);
            req.push(hb.len() as u8);
            req.extend_from_slice(hb);
        }
    }
    req.extend_from_slice(&dest_port.to_be_bytes());
    stream
        .write_all(&req)
        .await
        .map_err(|e| format!("SOCKS5 CONNECT write failed: {e}"))?;

    let mut hdr = [0u8; 4];
    stream
        .read_exact(&mut hdr)
        .await
        .map_err(|e| format!("SOCKS5 CONNECT reply failed: {e}"))?;
    if hdr[0] != 0x05 {
        return Err(format!("unexpected SOCKS5 reply version {}", hdr[0]));
    }
    if hdr[1] != 0x00 {
        return Err(format!("SOCKS5 CONNECT rejected with code {:#x}", hdr[1]));
    }
    let extra_len = match hdr[3] {
        0x01 => 6,
        0x04 => 18,
        0x03 => {
            let mut len_buf = [0u8; 1];
            stream
                .read_exact(&mut len_buf)
                .await
                .map_err(|e| format!("SOCKS5 bound domain length read failed: {e}"))?;
            usize::from(len_buf[0]) + 2
        }
        other => return Err(format!("unknown SOCKS5 bound address type {other:#x}")),
    };
    let mut discard = vec![0u8; extra_len];
    stream
        .read_exact(&mut discard)
        .await
        .map_err(|e| format!("SOCKS5 bound address read failed: {e}"))?;
    Ok(())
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

/// Run the check against one proxy address using the default `"request"` depth.
pub async fn check_proxy(
    proxy_url: &str,
    destination: &str,
    timeout_secs: f64,
    connect_timeout_secs: Option<f64>,
    exit_ip_url: &str,
) -> ProxyCheckRecord {
    check_proxy_with_depth(
        proxy_url,
        destination,
        timeout_secs,
        connect_timeout_secs,
        exit_ip_url,
        CHECK_DEPTH_REQUEST,
    )
    .await
}

/// Run the check against one proxy address (`"tls"` or `"request"` depth) and return its verdict.
pub async fn check_proxy_with_depth(
    proxy_url: &str,
    destination: &str,
    timeout_secs: f64,
    connect_timeout_secs: Option<f64>,
    exit_ip_url: &str,
    depth: &str,
) -> ProxyCheckRecord {
    let proven_str = normalise_depth(depth);
    let tls_only = proven_str == CHECK_DEPTH_TLS;
    let proven = proven_str.to_string();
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
    let leg_secs = timeout_secs.max(0.1);
    let leg_dur = Duration::from_secs_f64(leg_secs);

    // Step 1: TCP connect reachability check to proxy host:port
    let dial_start = Instant::now();
    let tcp_res = timeout(dial_dur, TcpStream::connect((host.as_str(), port))).await;
    let (mut tcp_stream, connect_ms) = match tcp_res {
        Ok(Ok(stream)) => (Some(stream), dial_start.elapsed().as_millis() as u64),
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

    if tls_only {
        let mut stream = tcp_stream.take().expect("tcp_stream present");
        let parsed_proxy = Url::parse(proxy_url.trim()).ok();
        let scheme = parsed_proxy
            .as_ref()
            .map(|u| u.scheme().to_ascii_lowercase())
            .unwrap_or_default();
        let userinfo = parsed_proxy.as_ref().and_then(|u| {
            let user = u.username();
            if user.is_empty() && u.password().is_none() {
                None
            } else {
                Some((user, u.password().unwrap_or("")))
            }
        });
        let Some((dest_host, dest_port)) = destination_host_port(destination) else {
            return ProxyCheckRecord {
                at: now_iso_utc(),
                ok: false,
                latency_ms: Some(0),
                tls: TLS_UNKNOWN.to_string(),
                detail: "not a usable destination URL".to_string(),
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
        };

        let probe_start = Instant::now();
        let tunnel_res = match scheme.as_str() {
            "http" | "https" => {
                timeout(
                    leg_dur,
                    open_http_connect_tunnel(&mut stream, &dest_host, dest_port, userinfo),
                )
                .await
            }
            "socks5" | "socks5h" => {
                timeout(
                    leg_dur,
                    open_socks5_tunnel(&mut stream, &dest_host, dest_port, userinfo),
                )
                .await
            }
            other => {
                return ProxyCheckRecord {
                    at: now_iso_utc(),
                    ok: false,
                    latency_ms: Some(probe_start.elapsed().as_millis() as u64),
                    tls: TLS_UNKNOWN.to_string(),
                    detail: format!("MCC does not speak {other} to a proxy"),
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
        let tunnel_ms = match tunnel_res {
            Ok(Ok(())) => probe_start.elapsed().as_millis() as u64,
            Ok(Err(msg)) => {
                return ProxyCheckRecord {
                    at: now_iso_utc(),
                    ok: false,
                    latency_ms: Some(probe_start.elapsed().as_millis() as u64),
                    tls: TLS_UNKNOWN.to_string(),
                    detail: format!("the proxy refused the tunnel: {msg}"),
                    exit_ip: String::new(),
                    depth: proven,
                    connect_ms: Some(connect_ms),
                    tunnel_ms: None,
                    tls_ms: None,
                    first_byte_ms: None,
                    failure: FAILURE_TUNNEL.to_string(),
                    tries: None,
                    state: String::new(),
                    exit_country: String::new(),
                    exit_asn: String::new(),
                    exit_warp: String::new(),
                    exit_via: String::new(),
                };
            }
            Err(_) => {
                return ProxyCheckRecord {
                    at: now_iso_utc(),
                    ok: false,
                    latency_ms: Some(probe_start.elapsed().as_millis() as u64),
                    tls: TLS_UNKNOWN.to_string(),
                    detail: "the proxy did not answer the tunnel in time".to_string(),
                    exit_ip: String::new(),
                    depth: proven,
                    connect_ms: Some(connect_ms),
                    tunnel_ms: None,
                    tls_ms: None,
                    first_byte_ms: None,
                    failure: FAILURE_TUNNEL.to_string(),
                    tries: None,
                    state: String::new(),
                    exit_country: String::new(),
                    exit_asn: String::new(),
                    exit_warp: String::new(),
                    exit_via: String::new(),
                };
            }
        };

        let connector = match build_tls_connector() {
            Ok(c) => c,
            Err(err) => {
                return ProxyCheckRecord {
                    at: now_iso_utc(),
                    ok: false,
                    latency_ms: Some(probe_start.elapsed().as_millis() as u64),
                    tls: TLS_UNKNOWN.to_string(),
                    detail: format!("could not build TLS connector: {err}"),
                    exit_ip: String::new(),
                    depth: proven,
                    connect_ms: Some(connect_ms),
                    tunnel_ms: Some(tunnel_ms),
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
        let Ok(server_name) = ServerName::try_from(dest_host.clone()) else {
            return ProxyCheckRecord {
                at: now_iso_utc(),
                ok: false,
                latency_ms: Some(probe_start.elapsed().as_millis() as u64),
                tls: TLS_UNKNOWN.to_string(),
                detail: "not a usable TLS server name".to_string(),
                exit_ip: String::new(),
                depth: proven,
                connect_ms: Some(connect_ms),
                tunnel_ms: Some(tunnel_ms),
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

        let tls_start = Instant::now();
        let tls_res = timeout(leg_dur, connector.connect(server_name, stream)).await;
        let elapsed = probe_start.elapsed().as_millis() as u64;
        return match tls_res {
            Ok(Ok(_tls_stream)) => {
                let tls_ms = tls_start.elapsed().as_millis() as u64;
                let trace = is_provider_trace(exit_ip_url);
                let resolved_exit = exit_check_url(exit_ip_url, destination);
                let identity = if !resolved_exit.is_empty() && !trace {
                    fetch_exit_identity(proxy_url, &resolved_exit, leg_secs, false).await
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
                    tunnel_ms: Some(tunnel_ms),
                    tls_ms: Some(tls_ms),
                    first_byte_ms: None,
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
                tunnel_ms: Some(tunnel_ms),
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
                    ProxyCheckRecord {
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
                        tunnel_ms: Some(tunnel_ms),
                        tls_ms: None,
                        first_byte_ms: None,
                        failure: String::new(),
                        tries: None,
                        state: String::new(),
                        exit_country: String::new(),
                        exit_asn: String::new(),
                        exit_warp: String::new(),
                        exit_via: String::new(),
                    }
                } else {
                    ProxyCheckRecord {
                        at: now_iso_utc(),
                        ok: false,
                        latency_ms: Some(elapsed),
                        tls: TLS_UNKNOWN.to_string(),
                        detail: format!(
                            "could not reach the destination through this proxy: {chain}"
                        ),
                        exit_ip: String::new(),
                        depth: proven,
                        connect_ms: Some(connect_ms),
                        tunnel_ms: Some(tunnel_ms),
                        tls_ms: None,
                        first_byte_ms: None,
                        failure: FAILURE_OTHER.to_string(),
                        tries: None,
                        state: String::new(),
                        exit_country: String::new(),
                        exit_asn: String::new(),
                        exit_warp: String::new(),
                        exit_via: String::new(),
                    }
                }
            }
        };
    }

    drop(tcp_stream.take());

    // Step 2: Proxied HTTPS strict-TLS probe via reqwest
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
            failure: FAILURE_OTHER.to_string(),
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

/// Check a batch of proxy URLs concurrently using `"request"` depth.
pub async fn check_proxies(
    proxy_urls: &[String],
    destination: &str,
    timeout_secs: f64,
    connect_timeout_secs: Option<f64>,
    max_concurrency: usize,
    exit_ip_url: &str,
) -> Vec<ProxyCheckOutcome> {
    check_proxies_with_depth(
        proxy_urls,
        destination,
        timeout_secs,
        connect_timeout_secs,
        max_concurrency,
        exit_ip_url,
        CHECK_DEPTH_REQUEST,
    )
    .await
}

/// Check a batch of proxy URLs concurrently with explicit `"tls"` or `"request"` depth.
pub async fn check_proxies_with_depth(
    proxy_urls: &[String],
    destination: &str,
    timeout_secs: f64,
    connect_timeout_secs: Option<f64>,
    max_concurrency: usize,
    exit_ip_url: &str,
    depth: &str,
) -> Vec<ProxyCheckOutcome> {
    let limit = max_concurrency.max(1);
    let semaphore = Arc::new(Semaphore::new(limit));
    let dest = Arc::new(destination.to_string());
    let exit_url = Arc::new(exit_ip_url.to_string());
    let depth_owned = Arc::new(normalise_depth(depth).to_string());

    let mut handles = Vec::with_capacity(proxy_urls.len());
    for (idx, url) in proxy_urls.iter().enumerate() {
        let sem = semaphore.clone();
        let u = url.clone();
        let d = dest.clone();
        let ex = exit_url.clone();
        let dep = depth_owned.clone();
        handles.push(tokio::spawn(async move {
            let _permit = sem.acquire_owned().await.expect("semaphore closed");
            let label = mask_proxy_label(&u);
            let record =
                check_proxy_with_depth(&u, &d, timeout_secs, connect_timeout_secs, &ex, &dep).await;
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
    async fn stalling_proxy_is_classified_as_tls_timeout_at_tls_depth_and_other_at_request_depth() {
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
                    if n > 0 && buf[..n].starts_with(b"CONNECT ") {
                        let _ = sock
                            .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                            .await;
                    }
                    tokio::time::sleep(Duration::from_secs(5)).await;
                });
            }
        });

        let tls_rec = check_proxy_with_depth(
            &format!("http://127.0.0.1:{port}"),
            "https://127.0.0.1:9443",
            0.35,
            Some(0.35),
            "",
            CHECK_DEPTH_TLS,
        )
        .await;
        assert!(!tls_rec.ok);
        assert_eq!(tls_rec.depth, CHECK_DEPTH_TLS);
        assert_eq!(tls_rec.tls, TLS_UNKNOWN);
        assert_eq!(tls_rec.failure, FAILURE_TLS_TIMEOUT);
        assert!(tls_rec.tunnel_ms.is_some());

        let req_rec = check_proxy(
            &format!("http://127.0.0.1:{port}"),
            "https://127.0.0.1:9443",
            0.35,
            Some(0.35),
            "",
        )
        .await;
        assert!(!req_rec.ok);
        assert_eq!(req_rec.depth, CHECK_DEPTH_REQUEST);
        assert_eq!(req_rec.tls, TLS_UNKNOWN);
        assert_eq!(req_rec.failure, FAILURE_OTHER);

        server.abort();
    }
}

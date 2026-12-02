//! Proxy feed & candidate parsers, deduplication, ranking, and label masking
//! (`config/proxy_feeds.py`, `config/credentials.py`, `application/proxy_ingest.py`, `application/proxy_fetch.py`).

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

pub const FEED_MAX_BYTES: usize = 6 * 1024 * 1024;
pub const FEED_MAX_ENDPOINTS: usize = 300;
pub const LINES_DEFAULT_PROTOCOL: &str = "http";
pub const PROXY_FETCH_TEST_CONCURRENCY_MIN: usize = 4;
pub const PROXY_FETCH_TEST_CONCURRENCY_MAX: usize = 500;
pub const FETCH_CONCURRENCY_MODE_FIXED: &str = "fixed";
pub const FETCH_CONCURRENCY_MODE_PERCENT: &str = "percent";

pub const PROXY_URL_SCHEMES: &[&str] = &["http", "https", "socks5", "socks5h"];
pub const FEED_PROTOCOLS: &[&str] = &["http", "https", "socks5"];

/// Name a proxy by `host:port`, with any `user:pass` and scheme removed
/// (`config/credentials.py:mask_proxy_label`).
pub fn mask_proxy_label(raw_url: &str) -> String {
    let candidate = raw_url.trim();
    if candidate.is_empty() {
        return String::new();
    }
    let Some((_, after_scheme)) = candidate.split_once("://") else {
        return String::new();
    };
    let authority_end = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let authority = &after_scheme[..authority_end];
    let hostport = authority.rsplit_once('@').map_or(authority, |(_, hp)| hp);
    if hostport.is_empty() {
        return String::new();
    }

    let (host, port_opt) = if let Some(rest) = hostport.strip_prefix('[') {
        let Some((v6_host, after_bracket)) = rest.split_once(']') else {
            return String::new();
        };
        if v6_host.is_empty() {
            return String::new();
        }
        let port = if after_bracket.is_empty() {
            None
        } else if let Some(p_str) = after_bracket.strip_prefix(':') {
            match parse_urlsplit_port(p_str) {
                Ok(p) => p,
                Err(()) => return String::new(),
            }
        } else {
            return String::new();
        };
        (v6_host.to_ascii_lowercase(), port)
    } else if let Some((h, p_str)) = hostport.rsplit_once(':') {
        let port = match parse_urlsplit_port(p_str) {
            Ok(p) => p,
            Err(()) => return String::new(),
        };
        (h.to_ascii_lowercase(), port)
    } else {
        (hostport.to_ascii_lowercase(), None)
    };

    if host.is_empty() || host.contains([' ', '\t', '\r', '\n']) {
        return String::new();
    }
    match port_opt {
        Some(p) if p > 0 => format!("{host}:{p}"),
        _ => host,
    }
}

fn parse_urlsplit_port(raw: &str) -> Result<Option<u16>, ()> {
    if raw.is_empty() {
        return Ok(None);
    }
    if !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(());
    }
    let val: u32 = raw.parse().map_err(|_| ())?;
    if val > 65535 {
        return Err(());
    }
    Ok(Some(val as u16))
}

/// Whether `raw_url` is a proxy URL MCC will dial (`http`, `https`, `socks5`, `socks5h`).
pub fn is_valid_proxy_url(raw_url: &str) -> bool {
    let candidate = raw_url.trim();
    if candidate.is_empty() {
        return false;
    }
    let Some((scheme, _)) = candidate.split_once("://") else {
        return false;
    };
    let scheme_lower = scheme.to_ascii_lowercase();
    if !PROXY_URL_SCHEMES.contains(&scheme_lower.as_str()) {
        return false;
    }
    !mask_proxy_label(candidate).is_empty()
}

/// Derived catalogue id for an `ip:port` (`application/proxy_ingest.py:candidate_id`).
pub fn candidate_id(address: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(address.as_bytes());
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        hex.push_str(&format!("{b:02x}"));
    }
    format!("px_{}", &hex[..10])
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeedEndpoint {
    pub protocol: String,
    pub ip: String,
    pub port: u16,
    pub country: String,
    pub anonymity: String,
    pub https_ok: bool,
    pub latency_ms: Option<u64>,
    pub uptime_pct: Option<f64>,
    pub last_checked: String,
    pub asn: String,
    pub written_scheme: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub userinfo: String,
}

impl FeedEndpoint {
    pub fn address(&self) -> String {
        if self.ip.contains(':') && !self.ip.starts_with('[') {
            format!("[{}]:{}", self.ip, self.port)
        } else {
            format!("{}:{}", self.ip, self.port)
        }
    }

    pub fn dial_url(&self) -> String {
        let scheme = if self.protocol == "socks5" {
            "socks5h"
        } else if self.protocol == "https" && self.written_scheme != "https" {
            "http"
        } else {
            self.protocol.as_str()
        };
        if self.userinfo.is_empty() {
            format!("{scheme}://{}", self.address())
        } else {
            format!("{scheme}://{}@{}", self.userinfo, self.address())
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedProxyCandidate {
    pub id: String,
    pub url: String,
    pub address: String,
    pub label: String,
    pub protocol: String,
    pub country: String,
    pub anonymity: String,
    pub https_ok: bool,
    pub latency_ms: Option<u64>,
    pub uptime_pct: Option<f64>,
    pub last_checked: String,
    pub asn: String,
}

impl From<&FeedEndpoint> for ParsedProxyCandidate {
    fn from(ep: &FeedEndpoint) -> Self {
        let url = ep.dial_url();
        let address = ep.address();
        Self {
            id: candidate_id(&address),
            label: mask_proxy_label(&url),
            url,
            address,
            protocol: ep.protocol.clone(),
            country: ep.country.clone(),
            anonymity: ep.anonymity.clone(),
            https_ok: ep.https_ok,
            latency_ms: ep.latency_ms,
            uptime_pct: ep.uptime_pct,
            last_checked: ep.last_checked.clone(),
            asn: ep.asn.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergedCandidate {
    pub endpoint: FeedEndpoint,
    pub sources: Vec<String>,
}

impl MergedCandidate {
    fn absorb(&mut self, other: &FeedEndpoint, feed_id: &str) {
        if !self.sources.iter().any(|s| s == feed_id) {
            self.sources.push(feed_id.to_string());
        }
        if self.endpoint.country.is_empty() && !other.country.is_empty() {
            self.endpoint.country = other.country.clone();
        }
        if self.endpoint.anonymity.is_empty() && !other.anonymity.is_empty() {
            self.endpoint.anonymity = other.anonymity.clone();
        }
        self.endpoint.https_ok = self.endpoint.https_ok || other.https_ok;
        self.endpoint.latency_ms = match (self.endpoint.latency_ms, other.latency_ms) {
            (None, r) => r,
            (Some(l), None) => Some(l),
            (Some(l), Some(r)) => Some(l.min(r)),
        };
        self.endpoint.uptime_pct = match (self.endpoint.uptime_pct, other.uptime_pct) {
            (None, r) => r,
            (Some(l), None) => Some(l),
            (Some(l), Some(r)) => Some(l.max(r)),
        };
        if self.endpoint.last_checked.is_empty() && !other.last_checked.is_empty() {
            self.endpoint.last_checked = other.last_checked.clone();
        }
        if self.endpoint.asn.is_empty() && !other.asn.is_empty() {
            self.endpoint.asn = other.asn.clone();
        }
    }
}

pub fn merge_candidates(harvest: &[(&str, Vec<FeedEndpoint>)]) -> Vec<MergedCandidate> {
    let mut table: HashMap<String, usize> = HashMap::new();
    let mut merged: Vec<MergedCandidate> = Vec::new();
    for (feed_id, endpoints) in harvest {
        for ep in endpoints {
            let key = ep.address();
            if let Some(&idx) = table.get(&key) {
                merged[idx].absorb(ep, feed_id);
            } else {
                table.insert(key, merged.len());
                merged.push(MergedCandidate {
                    endpoint: ep.clone(),
                    sources: vec![(*feed_id).to_string()],
                });
            }
        }
    }
    merged
}

pub fn rank_candidates(mut items: Vec<MergedCandidate>) -> Vec<MergedCandidate> {
    items.sort_by(|a, b| {
        let key = |item: &MergedCandidate| {
            let ep = &item.endpoint;
            let anonymity: i32 = match ep.anonymity.as_str() {
                "elite" => 2,
                "anonymous" => 1,
                _ => 0,
            };
            (
                -(item.sources.len() as isize),
                if ep.https_ok { 0 } else { 1 },
                -anonymity,
                -(ep.uptime_pct.unwrap_or(0.0)),
                ep.latency_ms.unwrap_or(1_000_000),
            )
        };
        let ka = key(a);
        let kb = key(b);
        ka.0.cmp(&kb.0)
            .then_with(|| ka.1.cmp(&kb.1))
            .then_with(|| ka.2.cmp(&kb.2))
            .then_with(|| ka.3.total_cmp(&kb.3))
            .then_with(|| ka.4.cmp(&kb.4))
    });
    items
}

fn normalise_protocol(raw: Option<&str>) -> String {
    let text = raw.unwrap_or("").trim().to_ascii_lowercase();
    if text == "socks5h" || text == "socks5" {
        return "socks5".to_string();
    }
    if FEED_PROTOCOLS.contains(&text.as_str()) {
        text
    } else {
        String::new()
    }
}

fn first_protocol(val: Option<&Value>) -> String {
    let Some(v) = val else {
        return String::new();
    };
    if let Some(s) = v.as_str() {
        return normalise_protocol(Some(s));
    }
    let Some(arr) = v.as_array() else {
        return String::new();
    };
    let found: Vec<String> = arr
        .iter()
        .filter_map(|item| item.as_str())
        .map(|s| normalise_protocol(Some(s)))
        .collect();
    for wanted in ["socks5", "https", "http"] {
        if found.iter().any(|p| p == wanted) {
            return wanted.to_string();
        }
    }
    String::new()
}

fn normalise_ip(raw: Option<&str>) -> String {
    let text = raw.unwrap_or("").trim();
    if text.is_empty() || text.contains('/') || text.contains(' ') {
        return String::new();
    }
    text.to_string()
}

fn parse_port_val(val: Option<&Value>) -> Option<u16> {
    let v = val?;
    if let Some(n) = v.as_u64() {
        return if (1..=65535).contains(&n) {
            Some(n as u16)
        } else {
            None
        };
    }
    if let Some(s) = v.as_str() {
        let p = s.trim().parse::<u16>().ok()?;
        return if p >= 1 { Some(p) } else { None };
    }
    None
}

fn normalise_anonymity(val: Option<&Value>) -> String {
    let text = val
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if matches!(text.as_str(), "elite" | "anonymous" | "transparent") {
        text
    } else {
        String::new()
    }
}

fn parse_number_val(val: Option<&Value>) -> Option<f64> {
    let v = val?;
    if v.is_boolean() {
        return None;
    }
    if let Some(n) = v.as_f64() {
        return Some(n);
    }
    if let Some(s) = v.as_str() {
        return s.trim().parse::<f64>().ok();
    }
    None
}

fn parse_latency(val: Option<&Value>) -> Option<u64> {
    let ms = parse_number_val(val)?;
    if (0.0..600_000.0).contains(&ms) {
        Some(ms as u64)
    } else {
        None
    }
}

fn parse_uptime(val: Option<&Value>) -> Option<f64> {
    let pct = parse_number_val(val)?;
    if (0.0..=100.0).contains(&pct) {
        Some((pct * 10.0).round() / 10.0)
    } else {
        None
    }
}

fn str_field(val: Option<&Value>) -> String {
    val.and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string()
}

fn json_rows(text: &str, key: Option<&str>) -> Vec<serde_json::Map<String, Value>> {
    let Ok(mut doc) = serde_json::from_str::<Value>(text) else {
        return Vec::new();
    };
    if let Some(k) = key
        && let Some(obj) = doc.as_object_mut()
    {
        doc = obj.remove(k).unwrap_or(Value::Null);
    }
    let Some(arr) = doc.as_array() else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|item| item.as_object().cloned())
        .collect()
}

pub fn parse_proxyscrape(text: &str) -> Vec<FeedEndpoint> {
    let mut found = Vec::new();
    for row in json_rows(text, Some("proxies")) {
        if row.get("alive").and_then(|v| v.as_bool()) == Some(false) {
            continue;
        }
        let protocol = normalise_protocol(row.get("protocol").and_then(|v| v.as_str()));
        let ip = normalise_ip(row.get("ip").and_then(|v| v.as_str()));
        let Some(port) = parse_port_val(row.get("port")) else {
            continue;
        };
        if protocol.is_empty() || ip.is_empty() {
            continue;
        }
        let ip_data = row.get("ip_data").and_then(|v| v.as_object());
        let country = ip_data
            .and_then(|d| d.get("countryCode"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_ascii_uppercase();
        let asn = ip_data
            .and_then(|d| d.get("as"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        found.push(FeedEndpoint {
            protocol,
            ip,
            port,
            country,
            anonymity: normalise_anonymity(row.get("anonymity")),
            https_ok: row.get("ssl").and_then(|v| v.as_bool()).unwrap_or(false),
            latency_ms: parse_latency(row.get("timeout")),
            uptime_pct: parse_uptime(row.get("uptime")),
            last_checked: String::new(),
            asn,
            written_scheme: String::new(),
            userinfo: String::new(),
        });
        if found.len() >= FEED_MAX_ENDPOINTS {
            break;
        }
    }
    found
}

pub fn parse_hproxy(text: &str) -> Vec<FeedEndpoint> {
    let mut found = Vec::new();
    for row in json_rows(text, None) {
        if row.get("alive").and_then(|v| v.as_bool()) == Some(false) {
            continue;
        }
        let protocol = first_protocol(row.get("protocols"));
        let ip = normalise_ip(row.get("ip").and_then(|v| v.as_str()));
        let Some(port) = parse_port_val(row.get("port")) else {
            continue;
        };
        if protocol.is_empty() || ip.is_empty() {
            continue;
        }
        let https_ok = matches!(protocol.as_str(), "https" | "socks5");
        found.push(FeedEndpoint {
            protocol,
            ip,
            port,
            country: str_field(row.get("country")).to_ascii_uppercase(),
            anonymity: normalise_anonymity(row.get("anonymity")),
            https_ok,
            latency_ms: parse_latency(row.get("latency_ms")),
            uptime_pct: parse_uptime(row.get("uptime_pct")),
            last_checked: String::new(),
            asn: String::new(),
            written_scheme: String::new(),
            userinfo: String::new(),
        });
        if found.len() >= FEED_MAX_ENDPOINTS {
            break;
        }
    }
    found
}

pub fn parse_databay(text: &str) -> Vec<FeedEndpoint> {
    let mut found = Vec::new();
    for row in json_rows(text, Some("data")) {
        let protocol = normalise_protocol(row.get("protocol").and_then(|v| v.as_str()));
        let ip = normalise_ip(row.get("ip").and_then(|v| v.as_str()));
        let Some(port) = parse_port_val(row.get("port")) else {
            continue;
        };
        if protocol.is_empty() || ip.is_empty() {
            continue;
        }
        found.push(FeedEndpoint {
            protocol,
            ip,
            port,
            country: str_field(row.get("iso")).to_ascii_uppercase(),
            anonymity: normalise_anonymity(row.get("anonymity")),
            https_ok: row.get("ssl").and_then(|v| v.as_bool()).unwrap_or(false),
            latency_ms: parse_latency(row.get("latency")),
            uptime_pct: parse_uptime(row.get("uptime")),
            last_checked: str_field(row.get("lastChecked")),
            asn: String::new(),
            written_scheme: String::new(),
            userinfo: String::new(),
        });
        if found.len() >= FEED_MAX_ENDPOINTS {
            break;
        }
    }
    found
}

pub fn parse_proxifly(text: &str) -> Vec<FeedEndpoint> {
    let mut found = Vec::new();
    for row in json_rows(text, None) {
        let protocol = normalise_protocol(row.get("protocol").and_then(|v| v.as_str()));
        let ip = normalise_ip(row.get("ip").and_then(|v| v.as_str()));
        let Some(port) = parse_port_val(row.get("port")) else {
            continue;
        };
        if protocol.is_empty() || ip.is_empty() {
            continue;
        }
        let geo = row.get("geolocation").and_then(|v| v.as_object());
        let country = geo
            .and_then(|g| g.get("country"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_ascii_uppercase();
        found.push(FeedEndpoint {
            protocol,
            ip,
            port,
            country,
            anonymity: normalise_anonymity(row.get("anonymity")),
            https_ok: row.get("https").and_then(|v| v.as_bool()).unwrap_or(false),
            latency_ms: None,
            uptime_pct: None,
            last_checked: String::new(),
            asn: String::new(),
            written_scheme: String::new(),
            userinfo: String::new(),
        });
        if found.len() >= FEED_MAX_ENDPOINTS {
            break;
        }
    }
    found
}

pub fn parse_monosans(text: &str) -> Vec<FeedEndpoint> {
    let mut found = Vec::new();
    for row in json_rows(text, None) {
        let protocol = normalise_protocol(row.get("protocol").and_then(|v| v.as_str()));
        let ip = normalise_ip(row.get("host").and_then(|v| v.as_str()));
        let Some(port) = parse_port_val(row.get("port")) else {
            continue;
        };
        if protocol.is_empty() || ip.is_empty() {
            continue;
        }
        let country = row
            .get("geolocation")
            .and_then(|g| g.get("country"))
            .and_then(|c| c.get("names"))
            .and_then(|n| n.get("en"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let asn = row
            .get("asn")
            .and_then(|a| a.get("autonomous_system_organization"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let timeout_ms = row
            .get("timeout")
            .and_then(|v| if v.is_boolean() { None } else { v.as_f64() })
            .and_then(|secs| {
                let ms = secs * 1000.0;
                if (0.0..600_000.0).contains(&ms) {
                    Some(ms as u64)
                } else {
                    None
                }
            });
        let https_ok = matches!(protocol.as_str(), "https" | "socks5");
        found.push(FeedEndpoint {
            protocol,
            ip,
            port,
            country,
            anonymity: String::new(),
            https_ok,
            latency_ms: timeout_ms,
            uptime_pct: None,
            last_checked: String::new(),
            asn,
            written_scheme: String::new(),
            userinfo: String::new(),
        });
        if found.len() >= FEED_MAX_ENDPOINTS {
            break;
        }
    }
    found
}

pub fn parse_geonode(text: &str) -> Vec<FeedEndpoint> {
    let mut found = Vec::new();
    for row in json_rows(text, Some("data")) {
        let protocol = first_protocol(row.get("protocols"));
        let ip = normalise_ip(row.get("ip").and_then(|v| v.as_str()));
        let Some(port) = parse_port_val(row.get("port")) else {
            continue;
        };
        if protocol.is_empty() || ip.is_empty() {
            continue;
        }
        let https_ok = matches!(protocol.as_str(), "https" | "socks5");
        found.push(FeedEndpoint {
            protocol,
            ip,
            port,
            country: str_field(row.get("country")).to_ascii_uppercase(),
            anonymity: normalise_anonymity(row.get("anonymityLevel")),
            https_ok,
            latency_ms: parse_latency(row.get("latency")),
            uptime_pct: parse_uptime(row.get("upTime")),
            last_checked: String::new(),
            asn: str_field(row.get("asn")),
            written_scheme: String::new(),
            userinfo: String::new(),
        });
        if found.len() >= FEED_MAX_ENDPOINTS {
            break;
        }
    }
    found
}

/// Parse one line (`scheme://[user:pass@]host:port`, `user:pass@host:port`, `host:port`, `[v6]:port`).
pub fn parse_proxy_line(raw: &str, default_scheme: &str) -> Option<FeedEndpoint> {
    let mut line = raw.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }

    let default_proto = normalise_protocol(Some(default_scheme));
    let mut protocol = default_proto.clone();
    let mut written_scheme = String::new();
    if let Some((scheme_raw, rest)) = line.split_once("://") {
        let scheme_lower = scheme_raw.trim().to_ascii_lowercase();
        let parsed_proto = normalise_protocol(Some(&scheme_lower));
        if parsed_proto.is_empty() {
            // Explicit unsupported scheme such as socks4:// is dropped.
            return None;
        }
        written_scheme = scheme_lower;
        protocol = parsed_proto;
        line = rest.trim();
    }
    if protocol.is_empty() {
        return None;
    }

    // Strip any trailing path/query if someone passed `http://1.2.3.4:8080/`
    let authority = line.split(['/', '?', '#']).next().unwrap_or("").trim();
    let (userinfo, hostport) = match authority.rsplit_once('@') {
        Some((u, hp)) => (u.trim().to_string(), hp.trim()),
        None => (String::new(), authority),
    };

    let (host, port_str) = if let Some(rest) = hostport.strip_prefix('[') {
        let (v6, after) = rest.split_once(']')?;
        let port_str = after.strip_prefix(':')?;
        (v6.trim(), port_str.trim())
    } else {
        let (h, p) = hostport.rsplit_once(':')?;
        (h.trim(), p.trim())
    };

    let ip = normalise_ip(Some(host));
    if ip.is_empty() {
        return None;
    }
    let port: u16 = port_str.parse().ok()?;
    if port == 0 {
        return None;
    }

    Some(FeedEndpoint {
        protocol,
        ip,
        port,
        country: String::new(),
        anonymity: String::new(),
        https_ok: written_scheme == "https",
        latency_ms: None,
        uptime_pct: None,
        last_checked: String::new(),
        asn: String::new(),
        written_scheme,
        userinfo,
    })
}

pub fn parse_lines(text: &str, assume_protocol: &str) -> Vec<FeedEndpoint> {
    parse_lines_with_options(text, assume_protocol, false, "")
}

pub fn parse_lines_with_options(
    text: &str,
    assume_protocol: &str,
    assume_https_ok: bool,
    assume_anonymity: &str,
) -> Vec<FeedEndpoint> {
    let clean_anonymity = {
        let low = assume_anonymity.trim().to_ascii_lowercase();
        if matches!(low.as_str(), "elite" | "anonymous" | "transparent") {
            low
        } else {
            String::new()
        }
    };
    let mut found = Vec::new();
    for raw in text.lines() {
        if let Some(mut ep) = parse_proxy_line(raw, assume_protocol) {
            if assume_https_ok {
                ep.https_ok = true;
            }
            if ep.anonymity.is_empty() && !clean_anonymity.is_empty() {
                ep.anonymity = clean_anonymity.clone();
            }
            found.push(ep);
            if found.len() >= FEED_MAX_ENDPOINTS {
                break;
            }
        }
    }
    found
}

/// Parse mixed text or JSON proxy candidates into deduplicated `ParsedProxyCandidate`s.
pub fn parse_proxy_candidates(text: &str, default_scheme: &str) -> Vec<ParsedProxyCandidate> {
    let trimmed = text.trim();
    let mut endpoints: Vec<FeedEndpoint> = Vec::new();

    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            endpoints = parse_json_candidates(&val, text, default_scheme);
        }
    } else {
        for raw in text.lines() {
            if let Some(ep) = parse_proxy_line(raw, default_scheme) {
                endpoints.push(ep);
                if endpoints.len() >= FEED_MAX_ENDPOINTS {
                    break;
                }
            }
        }
    }

    let mut seen_urls = HashSet::new();
    let mut out = Vec::new();
    for ep in &endpoints {
        let cand = ParsedProxyCandidate::from(ep);
        if is_valid_proxy_url(&cand.url) && seen_urls.insert(cand.url.clone()) {
            out.push(cand);
        }
    }
    out
}

fn parse_json_candidates(val: &Value, raw_text: &str, default_scheme: &str) -> Vec<FeedEndpoint> {
    // Try specific known feed schemas first, matching Python's order of richness.
    if val.get("proxies").is_some() {
        let res = parse_proxyscrape(raw_text);
        if !res.is_empty() {
            return res;
        }
    }
    if val.get("data").is_some() {
        let geonode = parse_geonode(raw_text);
        if !geonode.is_empty() {
            return geonode;
        }
        let databay = parse_databay(raw_text);
        if !databay.is_empty() {
            return databay;
        }
    }
    if let Some(arr) = val.as_array() {
        // Distinguish hproxy vs proxifly vs monosans vs generic list of strings/objects
        let has_protocols = arr.iter().any(|r| r.get("protocols").is_some());
        if has_protocols {
            let hproxy = parse_hproxy(raw_text);
            if !hproxy.is_empty() {
                return hproxy;
            }
        }
        let has_host_key = arr
            .iter()
            .any(|r| r.get("host").is_some() && r.get("ip").is_none());
        if has_host_key {
            let monosans = parse_monosans(raw_text);
            if !monosans.is_empty() {
                return monosans;
            }
        }
        let has_generic_fields = arr.iter().any(|r| {
            r.as_object().is_some_and(|obj| {
                obj.get("url").is_some()
                    || obj.get("scheme").is_some()
                    || obj.get("username").is_some()
                    || obj.get("password").is_some()
                    || obj.get("latency_ms").is_some()
                    || obj.get("uptime_pct").is_some()
                    || obj.get("ssl").is_some()
            })
        });
        if !has_generic_fields {
            let proxifly = parse_proxifly(raw_text);
            if !proxifly.is_empty() {
                return proxifly;
            }
        }

        // Generic JSON array of strings or `{url}` / `{ip|host, port, protocol|scheme, username, password}` objects
        let mut generic = Vec::new();
        for item in arr {
            if let Some(s) = item.as_str() {
                if let Some(ep) = parse_proxy_line(s, default_scheme) {
                    generic.push(ep);
                }
            } else if let Some(obj) = item.as_object() {
                if let Some(url_str) = obj.get("url").and_then(|v| v.as_str())
                    && let Some(ep) = parse_proxy_line(url_str, default_scheme)
                {
                    generic.push(ep);
                    if generic.len() >= FEED_MAX_ENDPOINTS {
                        break;
                    }
                    continue;
                }
                let host = obj
                    .get("ip")
                    .or_else(|| obj.get("host"))
                    .and_then(|v| v.as_str());
                let Some(port) = parse_port_val(obj.get("port")) else {
                    continue;
                };
                let ip = normalise_ip(host);
                if ip.is_empty() {
                    continue;
                }
                let scheme_raw = obj
                    .get("protocol")
                    .or_else(|| obj.get("scheme"))
                    .and_then(|v| v.as_str())
                    .unwrap_or(default_scheme);
                let protocol = normalise_protocol(Some(scheme_raw));
                if protocol.is_empty() {
                    continue;
                }
                let username = str_field(obj.get("username"));
                let password = str_field(obj.get("password"));
                let userinfo = if !username.is_empty() {
                    if password.is_empty() {
                        username
                    } else {
                        format!("{username}:{password}")
                    }
                } else {
                    String::new()
                };
                let written_scheme = scheme_raw.trim().to_ascii_lowercase();
                generic.push(FeedEndpoint {
                    protocol,
                    ip,
                    port,
                    country: str_field(obj.get("country")).to_ascii_uppercase(),
                    anonymity: normalise_anonymity(obj.get("anonymity")),
                    https_ok: obj
                        .get("https")
                        .or_else(|| obj.get("ssl"))
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false),
                    latency_ms: parse_latency(obj.get("latency_ms").or_else(|| obj.get("latency"))),
                    uptime_pct: parse_uptime(obj.get("uptime_pct").or_else(|| obj.get("uptime"))),
                    last_checked: str_field(obj.get("lastChecked")),
                    asn: str_field(obj.get("asn")),
                    written_scheme,
                    userinfo,
                });
            }
            if generic.len() >= FEED_MAX_ENDPOINTS {
                break;
            }
        }
        return generic;
    }

    if let Some(obj) = val.as_object()
        && let Some(url_str) = obj.get("url").and_then(|v| v.as_str())
        && let Some(ep) = parse_proxy_line(url_str, default_scheme)
    {
        return vec![ep];
    }

    Vec::new()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedConcurrency {
    pub value: usize,
    pub mode: String,
    pub requested: isize,
    pub offered: usize,
    pub note: String,
}

fn clamp_concurrency(value: isize, floor: usize) -> usize {
    let min_val = floor.max(1) as isize;
    let max_val = PROXY_FETCH_TEST_CONCURRENCY_MAX as isize;
    value.clamp(min_val, max_val) as usize
}

pub fn resolve_fetch_concurrency(
    requested: isize,
    mode: &str,
    offered: usize,
) -> ResolvedConcurrency {
    let chosen = {
        let lower = mode.trim().to_ascii_lowercase();
        if lower.is_empty() {
            FETCH_CONCURRENCY_MODE_FIXED.to_string()
        } else {
            lower
        }
    };

    if chosen != FETCH_CONCURRENCY_MODE_FIXED && chosen != FETCH_CONCURRENCY_MODE_PERCENT {
        return ResolvedConcurrency {
            value: clamp_concurrency(requested, 1),
            mode: FETCH_CONCURRENCY_MODE_FIXED.to_string(),
            requested,
            offered,
            note: format!(
                "PROXY_FETCH_CONCURRENCY_MODE is set to {mode:?}, which is not one of {}, {}. \
                 The number was read as a fixed count of addresses.",
                FETCH_CONCURRENCY_MODE_FIXED, FETCH_CONCURRENCY_MODE_PERCENT
            ),
        };
    }

    if chosen == FETCH_CONCURRENCY_MODE_FIXED {
        return ResolvedConcurrency {
            value: clamp_concurrency(requested, 1),
            mode: chosen,
            requested,
            offered,
            note: String::new(),
        };
    }

    if !(1..=100).contains(&requested) {
        let clamped = clamp_concurrency(requested, 1);
        return ResolvedConcurrency {
            value: clamped,
            mode: FETCH_CONCURRENCY_MODE_FIXED.to_string(),
            requested,
            offered,
            note: format!(
                "PROXY_FETCH_TEST_CONCURRENCY is {requested}, and in percent mode it has to be \
                 between 1 and 100. It was read as a fixed count of addresses for this pass: \
                 {clamped} at a time."
            ),
        };
    }

    let computed = ((offered as f64) * (requested as f64) / 100.0 + 0.5) as isize;
    ResolvedConcurrency {
        value: clamp_concurrency(computed, PROXY_FETCH_TEST_CONCURRENCY_MIN),
        mode: chosen,
        requested,
        offered,
        note: String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_proxy_label_strips_scheme_and_userinfo() {
        assert_eq!(
            mask_proxy_label("socks5h://user:secret@203.0.113.7:1080"),
            "203.0.113.7:1080"
        );
        assert_eq!(mask_proxy_label("http://1.2.3.4:80"), "1.2.3.4:80");
        assert_eq!(mask_proxy_label("https://proxy.internal"), "proxy.internal");
        assert_eq!(mask_proxy_label("http://[::1]:8080"), "::1:8080");
        assert_eq!(mask_proxy_label("not-a-url"), "");
        assert_eq!(mask_proxy_label("http://1.2.3.4:99999"), "");
    }

    #[test]
    fn parse_mixed_lines_deduplicates_and_drops_socks4() {
        let raw = "\
# comment
10.0.0.1:8080
alice:s3cr3t@10.0.0.2:3128
socks5://10.0.0.3:1080
socks5h://10.0.0.3:1080
https://10.0.0.4:8443
socks4://10.0.0.5:1080
";
        let parsed = parse_proxy_candidates(raw, "http");
        let urls: Vec<&str> = parsed.iter().map(|c| c.url.as_str()).collect();
        assert_eq!(
            urls,
            vec![
                "http://10.0.0.1:8080",
                "http://alice:s3cr3t@10.0.0.2:3128",
                "socks5h://10.0.0.3:1080",
                "https://10.0.0.4:8443",
            ]
        );
        assert_eq!(parsed[1].label, "10.0.0.2:3128");
    }

    #[test]
    fn parse_all_json_feed_formats() {
        let proxyscrape = r#"{"proxies":[{"alive":true,"ip":"45.86.229.39","port":11000,"protocol":"socks5","anonymity":"elite","ssl":true,"timeout":261.4,"uptime":13.79,"ip_data":{"countryCode":"ES","as":"AS62005"}},{"alive":false,"ip":"1.1.1.1","port":80,"protocol":"http"}]}"#;
        let ps = parse_proxy_candidates(proxyscrape, "http");
        assert_eq!(ps.len(), 1);
        assert_eq!(ps[0].url, "socks5h://45.86.229.39:11000");
        assert_eq!(ps[0].country, "ES");

        let monosans = r#"[{"protocol":"http","host":"5.129.254.51","port":8888,"timeout":0.17,"asn":{"autonomous_system_organization":"Timeweb"},"geolocation":{"country":{"names":{"en":"Russia"}}}}]"#;
        let ms = parse_proxy_candidates(monosans, "http");
        assert_eq!(ms.len(), 1);
        assert_eq!(ms[0].url, "http://5.129.254.51:8888");
        assert_eq!(ms[0].latency_ms, Some(170));
        assert_eq!(ms[0].country, "Russia");
    }

    #[test]
    fn generic_json_preserves_credentials_and_respects_feed_cap() {
        let generic = r#"[{"ip":"198.51.100.10","port":8080,"protocol":"http","username":"alice","password":"secret","latency_ms":42,"uptime_pct":98.5}]"#;
        let cands = parse_proxy_candidates(generic, "http");
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].url, "http://alice:secret@198.51.100.10:8080");
        assert_eq!(cands[0].latency_ms, Some(42));
        assert_eq!(cands[0].uptime_pct, Some(98.5));

        let mut many_lines = String::new();
        for i in 1..=(FEED_MAX_ENDPOINTS + 25) {
            let b3 = (i >> 8) & 0xff;
            let b4 = i & 0xff;
            many_lines.push_str(&format!("10.{b3}.{b4}.1:8080\n"));
        }
        assert_eq!(
            parse_proxy_candidates(&many_lines, "http").len(),
            FEED_MAX_ENDPOINTS
        );

        let lines_eps = parse_lines_with_options("10.0.0.1:8080\n", "http", true, "elite");
        assert_eq!(lines_eps.len(), 1);
        assert!(lines_eps[0].https_ok);
        assert_eq!(lines_eps[0].anonymity, "elite");
    }
}

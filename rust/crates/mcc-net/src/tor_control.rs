//! Loopback-only Tor ControlPort client (`application/tor_control.py` & `tor_source.py`).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hmac::{Hmac, Mac};
use rand::Rng;
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::time::timeout;

type HmacSha256 = Hmac<Sha256>;

pub const LOCAL_HOST: &str = "127.0.0.1";
pub const TOR_CONTROL_TIMEOUT_SECONDS: f64 = 10.0;
pub const NEWNYM_INTERVAL_SECONDS: f64 = 10.0;
pub const COOKIE_LENGTH: usize = 32;
const NONCE_LENGTH: usize = 32;
pub const SERVER_KEY: &[u8] = b"Tor safe cookie authentication server-to-controller hash";
pub const CLIENT_KEY: &[u8] = b"Tor safe cookie authentication controller-to-server hash";
const MAX_REPLY_LINES: usize = 512;
const QUOTE_LIMIT: usize = 160;

pub const METHOD_SAFECOOKIE: &str = "SAFECOOKIE";
pub const METHOD_COOKIE: &str = "COOKIE";
pub const METHOD_PASSWORD: &str = "HASHEDPASSWORD";
pub const METHOD_NULL: &str = "NULL";

pub const TOR_AUTH_COOKIE: &str = "cookie";
pub const TOR_AUTH_PASSWORD: &str = "password";
pub const TOR_AUTH_NULL: &str = "null";

/// Error returned by Tor control operations. Never carries a cookie, nonce, password, or command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TorControlError(pub String);

impl fmt::Display for TorControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TorControlError {}

/// One control-port reply: status code and lines of text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reply {
    pub status: u16,
    pub lines: Vec<String>,
}

impl Reply {
    pub fn text(&self) -> String {
        self.lines
            .iter()
            .map(|line| line.replace('\n', " "))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Parsed `PROTOCOLINFO 1` response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProtocolInfo {
    pub methods: BTreeSet<String>,
    pub cookie_file: String,
    pub version: String,
}

/// Status reading returned by `read_tor_status` (matches Python `TorReading.as_payload`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TorReading {
    pub at: String,
    pub ok: bool,
    pub sentence: String,
    pub version: String,
    pub auth_method: String,
    pub circuit_established: Option<bool>,
    pub bootstrap: Option<u32>,
    pub socks_listeners: Option<Vec<u16>>,
}

/// Outcome returned by `send_newnym` (matches Python `NewnymOutcome`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NewnymOutcome {
    pub action: String,
    pub accepted: bool,
    pub sentence: String,
    pub wait_seconds: u64,
    pub refused_locally: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reading: Option<TorReading>,
}

pub fn now_iso_utc() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_unix_iso_utc(secs)
}

pub fn format_unix_iso_utc(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;

    // Howard Hinnant's civil-from-days algorithm
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn format_py_g(value: f64) -> String {
    if (value - value.round()).abs() < 1e-9 {
        format!("{}", value.round() as i64)
    } else {
        format!("{value}")
    }
}

fn quote_limit(text: &str) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars: Vec<char> = collapsed.chars().collect();
    if chars.len() <= QUOTE_LIMIT {
        collapsed
    } else {
        let mut prefix: String = chars.into_iter().take(QUOTE_LIMIT - 1).collect();
        prefix.push('…');
        prefix
    }
}

/// Decode a Tor control-spec QuotedString (or bare word) at the start of `text`.
pub fn unquote(text: &str) -> (String, String) {
    if !text.starts_with('"') {
        return match text.split_once(' ') {
            Some((val, rest)) => (val.to_string(), rest.to_string()),
            None => (text.to_string(), String::new()),
        };
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut index = 1;
    while index < chars.len() {
        let ch = chars[index];
        if ch == '"' {
            let rest: String = chars[index + 1..].iter().collect();
            return (out, rest.trim_start().to_string());
        }
        if ch == '\\' && index + 1 < chars.len() {
            let following = chars[index + 1];
            if ('0'..='7').contains(&following) {
                let mut oct = String::new();
                for offset in 1..=3 {
                    if let Some(&c) = chars.get(index + offset)
                        && ('0'..='7').contains(&c)
                    {
                        oct.push(c);
                    } else {
                        break;
                    }
                }
                if let Ok(code) = u32::from_str_radix(&oct, 8)
                    && let Some(decoded) = char::from_u32(code)
                {
                    out.push(decoded);
                    index += 1 + oct.len();
                    continue;
                }
            }
            match following {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            }
            index += 2;
            continue;
        }
        out.push(ch);
        index += 1;
    }
    (out, String::new())
}

fn quoted_values(text: &str) -> Vec<String> {
    let mut values = Vec::new();
    let mut rest = text.trim().to_string();
    while !rest.is_empty() {
        let (value, next_rest) = unquote(&rest);
        if !value.is_empty() {
            values.push(value);
        }
        rest = next_rest.trim().to_string();
    }
    values
}

pub fn parse_protocol_info(reply: &Reply) -> ProtocolInfo {
    let methods_re = Regex::new(r"METHODS=([A-Za-z0-9_,]+)").expect("valid regex");
    let mut methods = BTreeSet::new();
    let mut cookie_file = String::new();
    let mut version = String::new();

    for line in &reply.lines {
        if line.starts_with("AUTH ") {
            if let Some(caps) = methods_re.captures(line)
                && let Some(matched) = caps.get(1)
            {
                for item in matched.as_str().split(',') {
                    if !item.is_empty() {
                        methods.insert(item.to_ascii_uppercase());
                    }
                }
            }
            if let Some(pos) = line.find("COOKIEFILE=") {
                let (decoded, _) = unquote(&line[pos + "COOKIEFILE=".len()..]);
                cookie_file = decoded;
            }
        } else if line.starts_with("VERSION ")
            && let Some(pos) = line.find("Tor=")
        {
            let (decoded, _) = unquote(&line[pos + "Tor=".len()..]);
            version = decoded;
        }
    }

    ProtocolInfo {
        methods,
        cookie_file,
        version,
    }
}

pub fn read_cookie_file_sync(path: &str) -> Result<Vec<u8>, TorControlError> {
    let cookie_path = Path::new(path);
    let meta = std::fs::metadata(cookie_path).map_err(|err| {
        TorControlError(format!(
            "MCC could not read the cookie file tor names ({path}): {}. \
             If tor runs as another user or inside WSL, use a control password instead.",
            io_error_kind_name(&err)
        ))
    })?;
    let size = meta.len();
    if size != COOKIE_LENGTH as u64 {
        return Err(TorControlError(format!(
            "The cookie file tor names ({path}) is {size} bytes, not {COOKIE_LENGTH}, \
             so MCC does not use it."
        )));
    }
    let data = std::fs::read(cookie_path).map_err(|err| {
        TorControlError(format!(
            "MCC could not read the cookie file tor names ({path}): {}. \
             If tor runs as another user or inside WSL, use a control password instead.",
            io_error_kind_name(&err)
        ))
    })?;
    if data.len() != COOKIE_LENGTH {
        return Err(TorControlError(format!(
            "The cookie file tor names ({path}) changed while it was read."
        )));
    }
    Ok(data)
}

fn io_error_kind_name(err: &std::io::Error) -> &'static str {
    match err.kind() {
        std::io::ErrorKind::NotFound => "FileNotFoundError",
        std::io::ErrorKind::PermissionDenied => "PermissionError",
        _ => "OSError",
    }
}

fn hex_encode_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

fn hex_decode(hex: &str) -> Option<Vec<u8>> {
    if hex.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    let bytes = hex.as_bytes();
    for pair in bytes.chunks_exact(2) {
        let s = std::str::from_utf8(pair).ok()?;
        let val = u8::from_str_radix(s, 16).ok()?;
        out.push(val);
    }
    Some(out)
}

/// One authenticated-or-not connection to `127.0.0.1:<control port>`.
pub struct TorControl {
    reader: BufReader<OwnedReadHalf>,
    writer: OwnedWriteHalf,
    port: u16,
    timeout_dur: Duration,
    timeout_secs: f64,
}

impl TorControl {
    /// Connect strictly to `127.0.0.1:<port>`. Host is never configurable.
    pub async fn connect(port: u16, timeout_secs: f64) -> Result<Self, TorControlError> {
        let dur = Duration::from_secs_f64(timeout_secs.max(0.05));
        let addr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port));
        let stream = match timeout(dur, TcpStream::connect(addr)).await {
            Ok(Ok(s)) => s,
            Ok(Err(_)) => {
                return Err(TorControlError(format!(
                    "Nothing answers on {LOCAL_HOST}:{port}. Is tor running with \
                     ControlPort {LOCAL_HOST}:{port} in its torrc?"
                )));
            }
            Err(_) => {
                return Err(TorControlError(format!(
                    "{LOCAL_HOST}:{port} did not accept a connection within {} s.",
                    format_py_g(timeout_secs)
                )));
            }
        };
        let (read_half, write_half) = stream.into_split();
        Ok(Self {
            reader: BufReader::new(read_half),
            writer: write_half,
            port,
            timeout_dur: dur,
            timeout_secs,
        })
    }

    async fn read_line(&mut self) -> Result<String, TorControlError> {
        let mut buf = Vec::new();
        let read_res = timeout(self.timeout_dur, self.reader.read_until(b'\n', &mut buf)).await;
        match read_res {
            Err(_) => Err(TorControlError(format!(
                "{LOCAL_HOST}:{} stopped answering for {} s.",
                self.port,
                format_py_g(self.timeout_secs)
            ))),
            Ok(Err(err)) => Err(TorControlError(format!(
                "{LOCAL_HOST}:{} broke off the conversation ({}).",
                self.port,
                io_error_kind_name(&err)
            ))),
            Ok(Ok(0)) => Err(TorControlError(format!(
                "{LOCAL_HOST}:{} closed the connection.",
                self.port
            ))),
            Ok(Ok(_)) => {
                let text = String::from_utf8_lossy(&buf);
                Ok(text.trim_end_matches(['\r', '\n']).to_string())
            }
        }
    }

    pub async fn read_reply(&mut self) -> Result<Reply, TorControlError> {
        let mut lines = Vec::new();
        while lines.len() < MAX_REPLY_LINES {
            let line = self.read_line().await?;
            let bytes = line.as_bytes();
            if bytes.len() < 4
                || !bytes[0..3].iter().all(|b| b.is_ascii_digit())
                || !matches!(bytes[3], b'-' | b' ' | b'+')
            {
                return Err(TorControlError(format!(
                    "{LOCAL_HOST}:{} does not answer like a tor control port.",
                    self.port
                )));
            }
            let status: u16 = line[..3].parse().map_err(|_| {
                TorControlError(format!(
                    "{LOCAL_HOST}:{} does not answer like a tor control port.",
                    self.port
                ))
            })?;
            let separator = bytes[3] as char;
            let text = &line[4..];
            if status / 100 == 6 {
                // Asynchronous event; skip it.
                continue;
            }
            if separator == '+' {
                let mut block = vec![text.to_string()];
                while block.len() < MAX_REPLY_LINES {
                    let data = self.read_line().await?;
                    if data == "." {
                        break;
                    }
                    if let Some(stripped) = data.strip_prefix("..") {
                        block.push(format!(".{stripped}"));
                    } else {
                        block.push(data);
                    }
                }
                lines.push(block.join("\n"));
                continue;
            }
            lines.push(text.to_string());
            if separator == ' ' {
                return Ok(Reply { status, lines });
            }
        }
        Err(TorControlError(format!(
            "{LOCAL_HOST}:{} sent a reply too long for a tor control port.",
            self.port
        )))
    }

    pub async fn send(&mut self, command: &str) -> Result<Reply, TorControlError> {
        let mut wire = Vec::with_capacity(command.len() + 2);
        wire.extend_from_slice(command.as_bytes());
        wire.extend_from_slice(b"\r\n");

        let write_res = timeout(self.timeout_dur, async {
            self.writer.write_all(&wire).await?;
            self.writer.flush().await
        })
        .await;

        match write_res {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                return Err(TorControlError(format!(
                    "{LOCAL_HOST}:{} could not be written to ({}).",
                    self.port,
                    io_error_kind_name(&err)
                )));
            }
            Err(_) => {
                return Err(TorControlError(format!(
                    "{LOCAL_HOST}:{} could not be written to (TimeoutError).",
                    self.port
                )));
            }
        }
        self.read_reply().await
    }

    pub async fn protocol_info(&mut self) -> Result<ProtocolInfo, TorControlError> {
        let reply = self.send("PROTOCOLINFO 1").await?;
        if reply.status != 250 {
            return Err(TorControlError(format!(
                "PROTOCOLINFO was refused ({} {}).",
                reply.status,
                quote_limit(&reply.text())
            )));
        }
        Ok(parse_protocol_info(&reply))
    }

    async fn authenticate_raw(
        &mut self,
        argument: &str,
        what: &str,
    ) -> Result<(), TorControlError> {
        let cmd = if argument.is_empty() {
            "AUTHENTICATE".to_string()
        } else {
            format!("AUTHENTICATE {argument}")
        };
        let reply = self.send(&cmd).await?;
        if reply.status != 250 {
            return Err(TorControlError(format!(
                "Tor refused {what} ({} {}).",
                reply.status,
                quote_limit(&reply.text())
            )));
        }
        Ok(())
    }

    pub async fn authenticate(
        &mut self,
        info: &ProtocolInfo,
        auth: &str,
        password: &str,
    ) -> Result<&'static str, TorControlError> {
        let methods = &info.methods;
        let offered = if methods.is_empty() {
            "nothing".to_string()
        } else {
            methods.iter().cloned().collect::<Vec<_>>().join(", ")
        };

        if auth == TOR_AUTH_PASSWORD {
            if methods.contains(METHOD_PASSWORD) {
                if password.is_empty() {
                    return Err(TorControlError(
                        "No control password is stored.".to_string(),
                    ));
                }
                let hex_pw = hex_encode_lower(password.as_bytes());
                self.authenticate_raw(&hex_pw, "the control password")
                    .await?;
                return Ok(METHOD_PASSWORD);
            }
            if methods.contains(METHOD_NULL) {
                self.authenticate_raw("", "an open login").await?;
                return Ok(METHOD_NULL);
            }
            return Err(TorControlError(format!(
                "This tor does not take a control password (it offers {offered}). \
                 Choose the cookie file instead, or add HashedControlPassword to its torrc."
            )));
        }

        if auth == TOR_AUTH_NULL {
            if methods.contains(METHOD_NULL) {
                self.authenticate_raw("", "an open login").await?;
                return Ok(METHOD_NULL);
            }
            return Err(TorControlError(format!(
                "This tor does not allow NULL login (it offers {offered})."
            )));
        }

        if methods.contains(METHOD_SAFECOOKIE) && !info.cookie_file.is_empty() {
            self.safecookie(&info.cookie_file).await?;
            return Ok(METHOD_SAFECOOKIE);
        }
        if methods.contains(METHOD_COOKIE) && !info.cookie_file.is_empty() {
            let cookie = read_cookie_file_sync(&info.cookie_file)?;
            let hex_cookie = hex_encode_lower(&cookie);
            self.authenticate_raw(&hex_cookie, "the cookie").await?;
            return Ok(METHOD_COOKIE);
        }
        if methods.contains(METHOD_NULL) {
            self.authenticate_raw("", "an open login").await?;
            return Ok(METHOD_NULL);
        }
        if methods.contains(METHOD_PASSWORD) {
            return Err(TorControlError(
                "This tor asks for a control password: choose the control \
                 password and type it."
                    .to_string(),
            ));
        }
        Err(TorControlError(format!(
            "This tor offers no login MCC speaks (it offers {offered})."
        )))
    }

    async fn safecookie(&mut self, cookie_file: &str) -> Result<(), TorControlError> {
        let cookie = read_cookie_file_sync(cookie_file)?;
        let mut client_nonce = [0u8; NONCE_LENGTH];
        rand::rng().fill_bytes(&mut client_nonce);

        let reply = self
            .send(&format!(
                "AUTHCHALLENGE SAFECOOKIE {}",
                hex_encode_lower(&client_nonce)
            ))
            .await?;
        if reply.status != 250 {
            return Err(TorControlError(format!(
                "Tor refused the cookie challenge ({} {}).",
                reply.status,
                quote_limit(&reply.text())
            )));
        }

        let text = reply.text();
        let hash_re = Regex::new(r"SERVERHASH=([0-9A-Fa-f]{64})").expect("valid regex");
        let nonce_re = Regex::new(r"SERVERNONCE=([0-9A-Fa-f]{64})").expect("valid regex");

        let server_hash_hex = hash_re
            .captures(&text)
            .and_then(|c| c.get(1))
            .map(|m| m.as_str());
        let server_nonce_hex = nonce_re
            .captures(&text)
            .and_then(|c| c.get(1))
            .map(|m| m.as_str());

        let (Some(server_hash_hex), Some(server_nonce_hex)) = (server_hash_hex, server_nonce_hex)
        else {
            return Err(TorControlError(
                "The cookie challenge's answer is not what tor sends.".to_string(),
            ));
        };

        let server_hash = hex_decode(server_hash_hex).ok_or_else(|| {
            TorControlError("The cookie challenge's answer is not what tor sends.".to_string())
        })?;
        let server_nonce = hex_decode(server_nonce_hex).ok_or_else(|| {
            TorControlError("The cookie challenge's answer is not what tor sends.".to_string())
        })?;

        let mut message =
            Vec::with_capacity(cookie.len() + client_nonce.len() + server_nonce.len());
        message.extend_from_slice(&cookie);
        message.extend_from_slice(&client_nonce);
        message.extend_from_slice(&server_nonce);

        let mut server_mac = HmacSha256::new_from_slice(SERVER_KEY).expect("valid HMAC key");
        server_mac.update(&message);
        let expected_server_hash = server_mac.finalize().into_bytes();

        if !bool::from(expected_server_hash.as_slice().ct_eq(&server_hash)) {
            return Err(TorControlError(
                "What answers on the control port could not prove it knows \
                 tor's cookie, so MCC sent nothing more: the cookie file is \
                 not this tor's, or what answers is not tor."
                    .to_string(),
            ));
        }

        let mut client_mac = HmacSha256::new_from_slice(CLIENT_KEY).expect("valid HMAC key");
        client_mac.update(&message);
        let client_hash = hex_encode_lower(&client_mac.finalize().into_bytes());
        self.authenticate_raw(&client_hash, "the cookie").await
    }

    pub async fn getinfo(&mut self, key: &str) -> Result<Option<String>, TorControlError> {
        let reply = self.send(&format!("GETINFO {key}")).await?;
        if reply.status == 552 {
            return Ok(None);
        }
        if reply.status != 250 {
            return Err(TorControlError(format!(
                "GETINFO {key} was refused ({} {}).",
                reply.status,
                quote_limit(&reply.text())
            )));
        }
        for line in &reply.lines {
            if let Some((name, value)) = line.split_once('=')
                && name == key
            {
                let trimmed = value.strip_prefix('\n').unwrap_or(value);
                return Ok(Some(trimmed.to_string()));
            }
        }
        Ok(None)
    }

    pub async fn signal_newnym(&mut self) -> Result<(), TorControlError> {
        let reply = self.send("SIGNAL NEWNYM").await?;
        if reply.status != 250 {
            return Err(TorControlError(format!(
                "Tor refused the new identity ({} {}).",
                reply.status,
                quote_limit(&reply.text())
            )));
        }
        Ok(())
    }

    pub async fn close(mut self) {
        let _ = timeout(Duration::from_secs(1), async {
            let _ = self.writer.write_all(b"QUIT\r\n").await;
            let _ = self.writer.flush().await;
            let mut buf = Vec::new();
            let _ = self.reader.read_until(b'\n', &mut buf).await;
            let _ = self.writer.shutdown().await;
        })
        .await;
    }
}

fn parse_listener_ports(value: Option<&str>) -> Option<Vec<u16>> {
    let text = value?;
    let mut ports = Vec::new();
    for item in quoted_values(text) {
        if let Some((_, port_str)) = item.rsplit_once(':')
            && !port_str.is_empty()
            && port_str.bytes().all(|b| b.is_ascii_digit())
            && let Ok(port) = port_str.parse::<u16>()
        {
            ports.push(port);
        }
    }
    Some(ports)
}

fn parse_bootstrap(value: Option<&str>) -> Option<u32> {
    let text = value?;
    let re = Regex::new(r"PROGRESS=(\d+)").expect("valid regex");
    re.captures(text)
        .and_then(|c| c.get(1))
        .and_then(|m| m.as_str().parse::<u32>().ok())
}

fn parse_circuit(value: Option<&str>) -> Option<bool> {
    value.map(|v| v.trim() == "1")
}

struct TorStatusFields {
    circuit_established: Option<bool>,
    bootstrap: Option<u32>,
    socks_listeners: Option<Vec<u16>>,
}

async fn status_on(control: &mut TorControl) -> Result<TorStatusFields, TorControlError> {
    let circuit = parse_circuit(
        control
            .getinfo("status/circuit-established")
            .await?
            .as_deref(),
    );
    let bootstrap = parse_bootstrap(control.getinfo("status/bootstrap-phase").await?.as_deref());
    let listeners = parse_listener_ports(control.getinfo("net/listeners/socks").await?.as_deref());
    Ok(TorStatusFields {
        circuit_established: circuit,
        bootstrap,
        socks_listeners: listeners,
    })
}

fn status_sentence(version: &str, method: &str, status: &TorStatusFields) -> String {
    let mut parts = vec![if version.is_empty() {
        "Tor answers".to_string()
    } else {
        format!("Tor {version}")
    }];

    match status.circuit_established {
        Some(true) => parts.push("circuit established".to_string()),
        Some(false) => {
            if let Some(pct) = status.bootstrap {
                parts.push(format!("no circuit yet (bootstrapped {pct}%)"));
            } else {
                parts.push("no circuit yet".to_string());
            }
        }
        None => {}
    }

    let auth_part = match method {
        METHOD_SAFECOOKIE => "logged in with the cookie (SAFECOOKIE)",
        METHOD_COOKIE => "logged in with the cookie",
        METHOD_PASSWORD => "logged in with the control password",
        METHOD_NULL => {
            "the control port has no login -- anything on this computer can steer this tor"
        }
        _ => "logged in",
    };
    parts.push(auth_part.to_string());
    format!("{}.", parts.join(" · "))
}

/// Log in to `127.0.0.1:<control_port>` and read Tor status. Never panics or leaks secrets.
pub async fn read_tor_status(
    control_port: u16,
    auth: &str,
    password: &str,
    timeout_secs: f64,
) -> TorReading {
    let mut control = match TorControl::connect(control_port, timeout_secs).await {
        Ok(c) => c,
        Err(err) => {
            return TorReading {
                at: now_iso_utc(),
                ok: false,
                sentence: err.0,
                version: String::new(),
                auth_method: String::new(),
                circuit_established: None,
                bootstrap: None,
                socks_listeners: None,
            };
        }
    };

    let res = async {
        let info = control.protocol_info().await?;
        let method = control.authenticate(&info, auth, password).await?;
        let status = status_on(&mut control).await?;
        Ok::<_, TorControlError>((info, method, status))
    }
    .await;

    control.close().await;

    match res {
        Ok((info, method, status)) => TorReading {
            at: now_iso_utc(),
            ok: true,
            sentence: status_sentence(&info.version, method, &status),
            version: info.version,
            auth_method: method.to_string(),
            circuit_established: status.circuit_established,
            bootstrap: status.bootstrap,
            socks_listeners: status.socks_listeners,
        },
        Err(err) => TorReading {
            at: now_iso_utc(),
            ok: false,
            sentence: err.0,
            version: String::new(),
            auth_method: String::new(),
            circuit_established: None,
            bootstrap: None,
            socks_listeners: None,
        },
    }
}

/// Local rate-limit guard for `SIGNAL NEWNYM` (10 seconds per control port).
#[derive(Debug, Clone)]
pub struct NewnymGuard {
    interval: f64,
    inner: Arc<Mutex<NewnymGuardState>>,
}

#[derive(Debug, Default)]
struct NewnymGuardState {
    accepted: HashMap<u16, (Instant, String)>,
    sending: HashSet<u16>,
}

impl Default for NewnymGuard {
    fn default() -> Self {
        Self::new(NEWNYM_INTERVAL_SECONDS)
    }
}

impl NewnymGuard {
    pub fn new(interval: f64) -> Self {
        Self {
            interval,
            inner: Arc::new(Mutex::new(NewnymGuardState::default())),
        }
    }

    pub fn interval(&self) -> f64 {
        self.interval
    }

    pub fn wait_seconds(&self, port: u16) -> u64 {
        let guard = self.inner.lock().expect("newnym lock poisoned");
        self.wait_seconds_locked(&guard, port, Instant::now())
    }

    fn wait_seconds_locked(&self, state: &NewnymGuardState, port: u16, now: Instant) -> u64 {
        if state.sending.contains(&port) {
            return self.interval.ceil() as u64;
        }
        let Some((last_instant, _)) = state.accepted.get(&port) else {
            return 0;
        };
        let elapsed = now.duration_since(*last_instant).as_secs_f64();
        let left = self.interval - elapsed;
        if left <= 0.0 { 0 } else { left.ceil() as u64 }
    }

    pub fn last_at(&self, port: u16) -> String {
        let guard = self.inner.lock().expect("newnym lock poisoned");
        guard
            .accepted
            .get(&port)
            .map(|(_, at)| at.clone())
            .unwrap_or_default()
    }

    pub fn reserve(&self, port: u16) -> u64 {
        let mut guard = self.inner.lock().expect("newnym lock poisoned");
        let wait = self.wait_seconds_locked(&guard, port, Instant::now());
        if wait == 0 {
            guard.sending.insert(port);
        }
        wait
    }

    pub fn accepted(&self, port: u16) {
        let mut guard = self.inner.lock().expect("newnym lock poisoned");
        guard.sending.remove(&port);
        guard.accepted.insert(port, (Instant::now(), now_iso_utc()));
    }

    pub fn release(&self, port: u16) {
        let mut guard = self.inner.lock().expect("newnym lock poisoned");
        guard.sending.remove(&port);
    }

    pub fn clear(&self) {
        let mut guard = self.inner.lock().expect("newnym lock poisoned");
        guard.accepted.clear();
        guard.sending.clear();
    }
}

/// Ask Tor at `127.0.0.1:<control_port>` for new circuits (`SIGNAL NEWNYM`),
/// guarded locally by `NewnymGuard`.
pub async fn send_newnym(
    control_port: u16,
    auth: &str,
    password: &str,
    guard: &NewnymGuard,
    timeout_secs: f64,
) -> NewnymOutcome {
    let wait = guard.reserve(control_port);
    if wait > 0 {
        return NewnymOutcome {
            action: "newnym".to_string(),
            accepted: false,
            sentence: format!(
                "Tor allows one new identity per {} seconds: try again in {wait} s. Nothing was sent.",
                format_py_g(NEWNYM_INTERVAL_SECONDS)
            ),
            wait_seconds: wait,
            refused_locally: true,
            reading: None,
        };
    }

    let mut control = match TorControl::connect(control_port, timeout_secs).await {
        Ok(c) => c,
        Err(err) => {
            guard.release(control_port);
            return NewnymOutcome {
                action: "newnym".to_string(),
                accepted: false,
                sentence: err.0,
                wait_seconds: 0,
                refused_locally: false,
                reading: None,
            };
        }
    };

    let res = async {
        let info = control.protocol_info().await?;
        let method = control.authenticate(&info, auth, password).await?;
        control.signal_newnym().await?;
        guard.accepted(control_port);
        let status = match status_on(&mut control).await {
            Ok(s) => s,
            Err(_) => TorStatusFields {
                circuit_established: None,
                bootstrap: None,
                socks_listeners: None,
            },
        };
        Ok::<_, TorControlError>((info, method, status))
    }
    .await;

    control.close().await;

    match res {
        Ok((info, method, status)) => {
            let reading = TorReading {
                at: now_iso_utc(),
                ok: true,
                sentence: status_sentence(&info.version, method, &status),
                version: info.version,
                auth_method: method.to_string(),
                circuit_established: status.circuit_established,
                bootstrap: status.bootstrap,
                socks_listeners: status.socks_listeners,
            };
            NewnymOutcome {
                action: "newnym".to_string(),
                accepted: true,
                wait_seconds: guard.interval().ceil() as u64,
                refused_locally: false,
                sentence: "Tor accepted: new requests on every one of its SOCKS ports get new \
                           circuits, so new exits. A connection still open keeps its exit \
                           until it closes."
                    .to_string(),
                reading: Some(reading),
            }
        }
        Err(err) => {
            guard.release(control_port);
            NewnymOutcome {
                action: "newnym".to_string(),
                accepted: false,
                sentence: err.0,
                wait_seconds: 0,
                refused_locally: false,
                reading: None,
            }
        }
    }
}

/// Derived catalogue id for a Tor SOCKS port (`application/tor_source.py`).
pub fn tor_offer_id(source_id: &str, port: u16) -> String {
    let mut hasher = Sha256::new();
    hasher.update(format!("{source_id}:socks5:{port}").as_bytes());
    let digest = hex_encode_lower(&hasher.finalize());
    format!("px_{}", &digest[..10])
}

/// Display label for a Tor SOCKS port (`application/tor_source.py`).
pub fn tor_label(port: u16) -> String {
    format!("Tor · {LOCAL_HOST}:{port}")
}

/// Dialable `socks5h://` URL for a Tor SOCKS port (`application/tor_source.py`).
pub fn tor_url(port: u16) -> String {
    format!("socks5h://{LOCAL_HOST}:{port}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    #[test]
    fn protocolinfo_decodes_windows_cookie_path() {
        let reply = Reply {
            status: 250,
            lines: vec![
                "PROTOCOLINFO 1".to_string(),
                r#"AUTH METHODS=COOKIE,SAFECOOKIE,HASHEDPASSWORD COOKIEFILE="C:\\Users\\me\\AppData\\Roaming\\tor\\control_auth_cookie""#.to_string(),
                r#"VERSION Tor="0.4.8.13""#.to_string(),
                "OK".to_string(),
            ],
        };
        let info = parse_protocol_info(&reply);
        assert!(info.methods.contains("COOKIE"));
        assert!(info.methods.contains("SAFECOOKIE"));
        assert!(info.methods.contains("HASHEDPASSWORD"));
        assert_eq!(
            info.cookie_file,
            r"C:\Users\me\AppData\Roaming\tor\control_auth_cookie"
        );
        assert_eq!(info.version, "0.4.8.13");
    }

    #[test]
    fn tor_source_helpers_match_python() {
        assert_eq!(tor_label(9050), "Tor · 127.0.0.1:9050");
        assert_eq!(tor_url(9050), "socks5h://127.0.0.1:9050");
        let id = tor_offer_id("src_tor", 9050);
        assert!(id.starts_with("px_"));
        assert_eq!(id.len(), 13);
    }

    async fn spawn_mock_tor(
        cookie_path: Option<String>,
        methods: &'static str,
        cookie_bytes: [u8; 32],
        lie_about_cookie: bool,
        password: Option<&'static str>,
    ) -> (u16, Arc<Mutex<Vec<String>>>, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_clone = seen.clone();

        let handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let seen_conn = seen_clone.clone();
                let cpath = cookie_path.clone();
                tokio::spawn(async move {
                    let (r, mut w) = stream.into_split();
                    let mut reader = BufReader::new(r);
                    let mut authed = false;
                    let mut safecookie_msg: Option<Vec<u8>> = None;
                    let mut line = String::new();
                    loop {
                        line.clear();
                        let Ok(n) = reader.read_line(&mut line).await else {
                            break;
                        };
                        if n == 0 {
                            break;
                        }
                        let trimmed = line.trim_end_matches(['\r', '\n']).to_string();
                        seen_conn.lock().unwrap().push(trimmed.clone());
                        let (verb, rest) = trimmed.split_once(' ').unwrap_or((&trimmed, ""));
                        let verb_upper = verb.to_ascii_uppercase();
                        if verb_upper == "QUIT" {
                            let _ = w.write_all(b"250 closing connection\r\n").await;
                            break;
                        } else if verb_upper == "PROTOCOLINFO" {
                            let escaped = cpath
                                .as_deref()
                                .unwrap_or("")
                                .replace('\\', "\\\\")
                                .replace('"', "\\\"");
                            let auth_line = if cpath.is_some() {
                                format!("250-AUTH METHODS={methods} COOKIEFILE=\"{escaped}\"\r\n")
                            } else {
                                format!("250-AUTH METHODS={methods}\r\n")
                            };
                            let resp = format!(
                                "250-PROTOCOLINFO 1\r\n{auth_line}250-VERSION Tor=\"0.4.8.13\"\r\n250 OK\r\n"
                            );
                            let _ = w.write_all(resp.as_bytes()).await;
                        } else if verb_upper == "AUTHCHALLENGE" {
                            let (_, nonce_hex) = rest.split_once(' ').unwrap_or(("", ""));
                            let client_nonce = hex_decode(nonce_hex.trim()).unwrap();
                            let server_nonce = [0xABu8; 32];
                            let mut msg = Vec::new();
                            msg.extend_from_slice(&cookie_bytes);
                            msg.extend_from_slice(&client_nonce);
                            msg.extend_from_slice(&server_nonce);
                            let mut mac = HmacSha256::new_from_slice(SERVER_KEY).unwrap();
                            mac.update(&msg);
                            let mut shash = mac.finalize().into_bytes().to_vec();
                            if lie_about_cookie {
                                shash = vec![0u8; 32];
                            }
                            safecookie_msg = Some(msg);
                            let resp = format!(
                                "250 AUTHCHALLENGE SERVERHASH={} SERVERNONCE={}\r\n",
                                hex_encode_lower(&shash).to_ascii_uppercase(),
                                hex_encode_lower(&server_nonce).to_ascii_uppercase()
                            );
                            let _ = w.write_all(resp.as_bytes()).await;
                        } else if verb_upper == "AUTHENTICATE" {
                            let ok = if let Some(msg) = safecookie_msg.take() {
                                let mut mac = HmacSha256::new_from_slice(CLIENT_KEY).unwrap();
                                mac.update(&msg);
                                let expected = hex_encode_lower(&mac.finalize().into_bytes());
                                rest.trim().eq_ignore_ascii_case(&expected)
                            } else if rest.trim().is_empty() {
                                methods.contains("NULL")
                            } else if let Some(pw) = password {
                                rest.trim() == hex_encode_lower(pw.as_bytes())
                            } else {
                                rest.trim() == hex_encode_lower(&cookie_bytes)
                            };
                            if ok {
                                authed = true;
                                let _ = w.write_all(b"250 OK\r\n").await;
                            } else {
                                let _ = w
                                    .write_all(b"515 Authentication failed: wrong credentials.\r\n")
                                    .await;
                                break;
                            }
                        } else if !authed {
                            let _ = w.write_all(b"514 Authentication required.\r\n").await;
                            break;
                        } else if verb_upper == "GETINFO" {
                            let key = rest.trim();
                            let reply = match key {
                                "status/circuit-established" => {
                                    "250-status/circuit-established=1\r\n250 OK\r\n".to_string()
                                }
                                "status/bootstrap-phase" => {
                                    "250-status/bootstrap-phase=NOTICE BOOTSTRAP PROGRESS=100 TAG=done SUMMARY=\"Done\"\r\n250 OK\r\n".to_string()
                                }
                                "net/listeners/socks" => {
                                    "250+net/listeners/socks=\r\n\"127.0.0.1:19250\" \"127.0.0.1:19251\"\r\n.\r\n250 OK\r\n".to_string()
                                }
                                _ => format!("552 Unrecognized key \"{key}\"\r\n"),
                            };
                            let _ = w.write_all(reply.as_bytes()).await;
                        } else if verb_upper == "SIGNAL"
                            && rest.trim().eq_ignore_ascii_case("NEWNYM")
                        {
                            let _ = w.write_all(b"250 OK\r\n").await;
                        }
                    }
                });
            }
        });
        (port, seen, handle)
    }

    #[tokio::test]
    async fn safecookie_auth_getinfo_and_newnym_guard() {
        let dir = std::env::temp_dir().join(format!("mcc-tor-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let cookie_file = dir.join("control_auth_cookie");
        let cookie_bytes = [0x42u8; 32];
        std::fs::write(&cookie_file, cookie_bytes).unwrap();

        let (port, seen, server) = spawn_mock_tor(
            Some(cookie_file.to_string_lossy().into_owned()),
            "COOKIE,SAFECOOKIE",
            cookie_bytes,
            false,
            None,
        )
        .await;

        let reading = read_tor_status(port, TOR_AUTH_COOKIE, "", 5.0).await;
        assert!(reading.ok, "{}", reading.sentence);
        assert_eq!(reading.auth_method, METHOD_SAFECOOKIE);
        assert_eq!(reading.version, "0.4.8.13");
        assert_eq!(reading.circuit_established, Some(true));
        assert_eq!(reading.bootstrap, Some(100));
        assert_eq!(reading.socks_listeners, Some(vec![19250, 19251]));

        let cookie_hex = hex_encode_lower(&cookie_bytes);
        assert!(!reading.sentence.contains(&cookie_hex));
        for cmd in seen.lock().unwrap().iter() {
            assert!(!cmd.to_ascii_lowercase().contains(&cookie_hex));
        }

        let guard = NewnymGuard::new(10.0);
        let first = send_newnym(port, TOR_AUTH_COOKIE, "", &guard, 5.0).await;
        assert!(first.accepted, "{}", first.sentence);
        assert!(!first.refused_locally);

        let second = send_newnym(port, TOR_AUTH_COOKIE, "", &guard, 5.0).await;
        assert!(!second.accepted);
        assert!(second.refused_locally);
        assert!(second.wait_seconds > 0 && second.wait_seconds <= 10);

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn safecookie_rejects_lying_server_without_sending_authenticate() {
        let dir = std::env::temp_dir().join(format!("mcc-tor-lie-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let cookie_file = dir.join("control_auth_cookie");
        let cookie_bytes = [0x77u8; 32];
        std::fs::write(&cookie_file, cookie_bytes).unwrap();

        let (port, seen, server) = spawn_mock_tor(
            Some(cookie_file.to_string_lossy().into_owned()),
            "COOKIE,SAFECOOKIE",
            cookie_bytes,
            true,
            None,
        )
        .await;

        let reading = read_tor_status(port, TOR_AUTH_COOKIE, "", 5.0).await;
        assert!(!reading.ok);
        assert!(
            reading
                .sentence
                .contains("could not prove it knows tor's cookie")
        );
        assert!(
            !seen
                .lock()
                .unwrap()
                .iter()
                .any(|c| c.starts_with("AUTHENTICATE"))
        );

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn password_auth_sends_hex_and_never_leaks_secret() {
        let (port, seen, server) =
            spawn_mock_tor(None, "HASHEDPASSWORD", [0u8; 32], false, Some("s3cr3t-pw")).await;

        let bad = read_tor_status(port, TOR_AUTH_PASSWORD, "wrong-pw", 5.0).await;
        assert!(!bad.ok);
        assert!(!bad.sentence.contains("wrong-pw"));

        let good = read_tor_status(port, TOR_AUTH_PASSWORD, "s3cr3t-pw", 5.0).await;
        assert!(good.ok, "{}", good.sentence);
        assert_eq!(good.auth_method, METHOD_PASSWORD);
        assert!(!good.sentence.contains("s3cr3t-pw"));
        assert!(
            seen.lock()
                .unwrap()
                .iter()
                .any(|c| c == &format!("AUTHENTICATE {}", hex_encode_lower(b"s3cr3t-pw")))
        );

        server.abort();
    }
}

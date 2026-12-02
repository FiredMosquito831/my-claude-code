//! GUI-free core primitives for My Claude Code (`mcc-core`).
//!
//! This crate intentionally carries zero GUI, Tauri, WebView, or OS-SDK
//! dependencies so the workspace builds and runs unit tests quickly on
//! headless Linux and Windows runners.

use std::collections::HashSet;
use std::fmt;

pub mod dotenv;
pub mod lockfile;
pub mod net;
pub mod owner_only;
pub mod process;
pub mod snapshot;

/// Crate version reported by Cargo metadata.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Version of the `RuntimeSnapshot` wire schema exchanged between Python and Rust.
pub const RUNTIME_SNAPSHOT_SCHEMA_VERSION: u32 = 1;

/// Canonical health probe path.
pub const HEALTH_PATH: &str = "/health";

/// Exact JSON body returned by `GET /health` when the server is ready.
pub const HEALTH_OK_BODY: &str = r#"{"status":"healthy"}"#;

/// HTTP response header carrying the serving process PID on `/health`.
pub const SERVER_PID_HEADER: &str = "x-mcc-pid";

/// Default production listening port (`:8082`).
pub const DEFAULT_PROD_PORT: u16 = 8082;

/// Default isolated test listening port (`:8083`).
pub const DEFAULT_ISOLATED_PORT: u16 = 8083;

/// Default production proxy-runner loopback port range.
pub const DEFAULT_PROD_PROXY_RUNNER_PORTS: &str = "41000-41999";

/// Default isolated test proxy-runner loopback port range.
pub const DEFAULT_ISOLATED_PROXY_RUNNER_PORTS: &str = "42000-42999";

/// Default offset added to `REMOTE_PORT` when cloning a `.env` into an isolated environment.
pub const DEFAULT_REMOTE_PORT_OFFSET: u16 = 100;

/// Environment variable selecting the Rust data-plane gateway (`0` or `1`).
pub const RUST_DATA_PLANE_ENV: &str = "MCC_RUST_DATA_PLANE";

/// Environment variable overriding the MCC configuration directory.
pub const CONFIG_DIR_ENV: &str = "MCC_CONFIG_DIR";

/// Environment variable guarding shared external OAuth credential write-back.
pub const OAUTH_SHARED_WRITE_BACK_ENV: &str = "MCC_OAUTH_SHARED_WRITE_BACK";

/// Errors raised while validating or transforming runtime isolation config.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IsolationConfigError {
    /// A port or port range string could not be parsed.
    InvalidPortRange(String),
    /// A port value or offset fell outside `1..=65535`.
    PortOutOfRange(String),
}

impl fmt::Display for IsolationConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPortRange(raw) => {
                write!(f, "invalid port range '{raw}' (expected start-end)")
            }
            Self::PortOutOfRange(raw) => {
                write!(f, "port out of valid range 1..=65535: '{raw}'")
            }
        }
    }
}

impl std::error::Error for IsolationConfigError {}

/// Parses an inclusive `<start>-<end>` TCP port range.
pub fn parse_port_range(raw: &str) -> Result<(u16, u16), IsolationConfigError> {
    let trimmed = raw.trim();
    let Some((start_raw, end_raw)) = trimmed.split_once('-') else {
        return Err(IsolationConfigError::InvalidPortRange(trimmed.to_string()));
    };
    let start: u16 = start_raw
        .trim()
        .parse()
        .map_err(|_| IsolationConfigError::InvalidPortRange(trimmed.to_string()))?;
    let end: u16 = end_raw
        .trim()
        .parse()
        .map_err(|_| IsolationConfigError::InvalidPortRange(trimmed.to_string()))?;
    if start == 0 || start > end {
        return Err(IsolationConfigError::InvalidPortRange(trimmed.to_string()));
    }
    Ok((start, end))
}

/// Returns whether `MCC_RUST_DATA_PLANE` enables the Rust data plane.
pub fn is_rust_data_plane_enabled(raw: Option<&str>) -> bool {
    let Some(value) = raw else {
        return false;
    };
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Computes an isolated `REMOTE_PORT` by adding `offset` when `raw` is non-empty.
pub fn offset_remote_port(raw: &str, offset: u16) -> Result<Option<u16>, IsolationConfigError> {
    let trimmed = strip_dotenv_quotes(raw.trim());
    if trimmed.is_empty() {
        return Ok(None);
    }
    let parsed: u16 = trimmed
        .parse()
        .map_err(|_| IsolationConfigError::PortOutOfRange(trimmed.to_string()))?;
    if parsed == 0 {
        return Err(IsolationConfigError::PortOutOfRange(trimmed.to_string()));
    }
    let shifted = parsed
        .checked_add(offset)
        .ok_or_else(|| IsolationConfigError::PortOutOfRange(trimmed.to_string()))?;
    Ok(Some(shifted))
}

/// Configuration applied when cloning a `.env` file into an isolated test directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeIsolationConfig {
    /// Listening port for the isolated server (e.g. `8083`).
    pub port: u16,
    /// Dedicated loopback port range for proxy runners (e.g. `42000-42999`).
    pub proxy_runner_ports: String,
    /// Offset added to a non-empty `REMOTE_PORT` if `remote_port_override` is `None`.
    pub remote_port_offset: u16,
    /// Explicit replacement for `REMOTE_PORT` when set.
    pub remote_port_override: Option<u16>,
    /// Whether shared OAuth write-back is permitted (`false` in isolated test runs).
    pub oauth_shared_write_back: bool,
}

impl Default for RuntimeIsolationConfig {
    fn default() -> Self {
        Self {
            port: DEFAULT_ISOLATED_PORT,
            proxy_runner_ports: DEFAULT_ISOLATED_PROXY_RUNNER_PORTS.to_string(),
            remote_port_offset: DEFAULT_REMOTE_PORT_OFFSET,
            remote_port_override: None,
            oauth_shared_write_back: false,
        }
    }
}

impl RuntimeIsolationConfig {
    /// Builds an isolation config targeting a specific test port.
    pub fn for_test_port(port: u16) -> Self {
        Self {
            port,
            ..Self::default()
        }
    }

    /// Rewrites an existing `.env` document for isolated execution while preserving
    /// comments, blank lines, ordering, and all unrelated keys/credentials.
    pub fn rewrite_dotenv(&self, input: &str) -> Result<String, IsolationConfigError> {
        if self.port == 0 {
            return Err(IsolationConfigError::PortOutOfRange(self.port.to_string()));
        }
        parse_port_range(&self.proxy_runner_ports)?;

        let write_back_flag = if self.oauth_shared_write_back {
            "1"
        } else {
            "0"
        };
        let line_ending = if input.contains("\r\n") { "\r\n" } else { "\n" };

        let mut seen = HashSet::new();
        let mut out_lines: Vec<String> = Vec::new();

        for raw_line in input.lines() {
            let trimmed = raw_line.trim_start();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                out_lines.push(raw_line.to_string());
                continue;
            }
            let Some((key_part, val_part)) = raw_line.split_once('=') else {
                out_lines.push(raw_line.to_string());
                continue;
            };
            let key = key_part.trim();
            match key {
                "PORT" => {
                    seen.insert("PORT");
                    out_lines.push(format!("PORT={}", self.port));
                }
                "PROXY_RUNNER_PORTS" => {
                    seen.insert("PROXY_RUNNER_PORTS");
                    out_lines.push(format!("PROXY_RUNNER_PORTS={}", self.proxy_runner_ports));
                }
                "REMOTE_PORT" => {
                    seen.insert("REMOTE_PORT");
                    if let Some(explicit) = self.remote_port_override {
                        out_lines.push(format!("REMOTE_PORT={explicit}"));
                    } else if let Some(shifted) =
                        offset_remote_port(val_part, self.remote_port_offset)?
                    {
                        out_lines.push(format!("REMOTE_PORT={shifted}"));
                    } else {
                        out_lines.push(raw_line.to_string());
                    }
                }
                OAUTH_SHARED_WRITE_BACK_ENV => {
                    seen.insert(OAUTH_SHARED_WRITE_BACK_ENV);
                    out_lines.push(format!("{OAUTH_SHARED_WRITE_BACK_ENV}={write_back_flag}"));
                }
                "ANTHROPIC_OAUTH_WRITE_BACK" => {
                    seen.insert("ANTHROPIC_OAUTH_WRITE_BACK");
                    out_lines.push(format!("ANTHROPIC_OAUTH_WRITE_BACK={write_back_flag}"));
                }
                "CHATGPT_OAUTH_WRITE_BACK" => {
                    seen.insert("CHATGPT_OAUTH_WRITE_BACK");
                    out_lines.push(format!("CHATGPT_OAUTH_WRITE_BACK={write_back_flag}"));
                }
                _ => out_lines.push(raw_line.to_string()),
            }
        }

        if !seen.contains("PORT") {
            out_lines.push(format!("PORT={}", self.port));
        }
        if !seen.contains("PROXY_RUNNER_PORTS") {
            out_lines.push(format!("PROXY_RUNNER_PORTS={}", self.proxy_runner_ports));
        }
        if !seen.contains("REMOTE_PORT")
            && let Some(explicit) = self.remote_port_override
        {
            out_lines.push(format!("REMOTE_PORT={explicit}"));
        }
        if !seen.contains(OAUTH_SHARED_WRITE_BACK_ENV) {
            out_lines.push(format!("{OAUTH_SHARED_WRITE_BACK_ENV}={write_back_flag}"));
        }
        if !seen.contains("ANTHROPIC_OAUTH_WRITE_BACK") {
            out_lines.push(format!("ANTHROPIC_OAUTH_WRITE_BACK={write_back_flag}"));
        }
        if !seen.contains("CHATGPT_OAUTH_WRITE_BACK") {
            out_lines.push(format!("CHATGPT_OAUTH_WRITE_BACK={write_back_flag}"));
        }

        let mut joined = out_lines.join(line_ending);
        if !joined.is_empty() {
            joined.push_str(line_ending);
        }
        Ok(joined)
    }
}

fn strip_dotenv_quotes(value: &str) -> &str {
    if value.len() >= 2
        && ((value.starts_with('"') && value.ends_with('"'))
            || (value.starts_with('\'') && value.ends_with('\'')))
    {
        return &value[1..value.len() - 1];
    }
    value
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_migration_contract() {
        assert_eq!(RUNTIME_SNAPSHOT_SCHEMA_VERSION, 1);
        assert_eq!(HEALTH_PATH, "/health");
        assert_eq!(HEALTH_OK_BODY, r#"{"status":"healthy"}"#);
        assert_eq!(SERVER_PID_HEADER, "x-mcc-pid");
        assert_eq!(DEFAULT_PROD_PORT, 8082);
        assert_eq!(DEFAULT_ISOLATED_PORT, 8083);
        assert_eq!(DEFAULT_PROD_PROXY_RUNNER_PORTS, "41000-41999");
        assert_eq!(DEFAULT_ISOLATED_PROXY_RUNNER_PORTS, "42000-42999");
        assert!(!CRATE_VERSION.is_empty());
    }

    #[test]
    fn parse_port_range_accepts_valid_and_rejects_invalid() {
        assert_eq!(parse_port_range("42000-42999"), Ok((42000, 42999)));
        assert_eq!(parse_port_range(" 8083 - 8083 "), Ok((8083, 8083)));
        assert!(parse_port_range("0-100").is_err());
        assert!(parse_port_range("42999-42000").is_err());
        assert!(parse_port_range("not-a-range").is_err());
    }

    #[test]
    fn rust_data_plane_flag_parses_truthy_values() {
        assert!(!is_rust_data_plane_enabled(None));
        assert!(!is_rust_data_plane_enabled(Some("0")));
        assert!(!is_rust_data_plane_enabled(Some("false")));
        assert!(is_rust_data_plane_enabled(Some("1")));
        assert!(is_rust_data_plane_enabled(Some(" TRUE ")));
        assert!(is_rust_data_plane_enabled(Some("yes")));
        assert!(is_rust_data_plane_enabled(Some("On")));
    }

    #[test]
    fn rewrite_dotenv_updates_isolation_keys_and_preserves_secrets() {
        let source = "\
# Production config
PORT=8082
MODEL=nvidia_nim/test-model
NVIDIA_NIM_API_KEY=nvapi-secret-123
PROXY_RUNNER_PORTS=41000-41999
REMOTE_PORT=9010
ANTHROPIC_OAUTH_WRITE_BACK=1
";
        let config = RuntimeIsolationConfig::default();
        let rewritten = config
            .rewrite_dotenv(source)
            .expect("rewrite_dotenv should succeed");

        assert!(rewritten.contains("# Production config\n"));
        assert!(rewritten.contains("PORT=8083\n"));
        assert!(rewritten.contains("MODEL=nvidia_nim/test-model\n"));
        assert!(rewritten.contains("NVIDIA_NIM_API_KEY=nvapi-secret-123\n"));
        assert!(rewritten.contains("PROXY_RUNNER_PORTS=42000-42999\n"));
        assert!(rewritten.contains("REMOTE_PORT=9110\n"));
        assert!(rewritten.contains("MCC_OAUTH_SHARED_WRITE_BACK=0\n"));
        assert!(rewritten.contains("ANTHROPIC_OAUTH_WRITE_BACK=0\n"));
        assert!(rewritten.contains("CHATGPT_OAUTH_WRITE_BACK=0\n"));
    }

    #[test]
    fn rewrite_dotenv_leaves_empty_remote_port_untouched() {
        let source = "PORT=8082\nREMOTE_PORT=\n";
        let config = RuntimeIsolationConfig::for_test_port(18603);
        let rewritten = config
            .rewrite_dotenv(source)
            .expect("empty REMOTE_PORT should remain untouched");

        assert!(rewritten.contains("PORT=18603\n"));
        assert!(rewritten.contains("REMOTE_PORT=\n"));
        assert!(rewritten.contains("PROXY_RUNNER_PORTS=42000-42999\n"));
    }

    #[test]
    fn offset_remote_port_rejects_overflow() {
        assert_eq!(offset_remote_port("9000", 100), Ok(Some(9100)));
        assert_eq!(offset_remote_port("\"\"", 100), Ok(None));
        assert!(offset_remote_port("65500", 100).is_err());
    }
}

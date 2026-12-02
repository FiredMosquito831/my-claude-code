use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// Sentinel value sent when `ANTHROPIC_AUTH_TOKEN` is empty (`config.proxy_auth`).
pub const PROXY_NO_AUTH_SENTINEL: &str = "fcc-no-auth";

/// Default `CLAUDE_CODE_AUTO_COMPACT_WINDOW` (`cli.claude_env`).
pub const CLAUDE_CODE_AUTO_COMPACT_WINDOW: &str = "190000";

/// Attribution header name (`core.client_fingerprint.HARNESS_HEADER`).
pub const HARNESS_HEADER: &str = "x-mcc-harness";

/// Resolved launcher configuration and environment directives.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchEnvResolution {
    pub agent: String,
    pub config_dir: String,
    pub env_files: Vec<String>,
    pub host: String,
    pub port: u16,
    pub proxy_root_url: String,
    pub auth_token: String,
    pub enable_web_server_tools: bool,
    pub set: HashMap<String, String>,
    pub unset: Vec<String>,
    pub unset_prefixes: Vec<String>,
}

/// Returns the user's home directory from `HOME` / `USERPROFILE`.
pub fn home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        env::var_os("USERPROFILE")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                let drive = env::var("HOMEDRIVE").ok()?;
                let path = env::var("HOMEPATH").ok()?;
                Some(PathBuf::from(format!("{drive}{path}")))
            })
            .or_else(|| {
                env::var_os("HOME")
                    .filter(|v| !v.is_empty())
                    .map(PathBuf::from)
            })
    }
    #[cfg(not(windows))]
    {
        env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }
}

/// Expands leading `~` or `~/` using `home_dir()`.
pub fn expand_tilde(raw: &str) -> PathBuf {
    if raw == "~"
        && let Some(home) = home_dir()
    {
        return home;
    }
    if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\"))
        && let Some(home) = home_dir()
    {
        return home.join(rest);
    }
    PathBuf::from(raw)
}

/// Resolves the MCC config directory (`MCC_CONFIG_DIR` -> `~/.mcc` -> `~/.fcc` -> `~/.mcc`).
pub fn resolve_config_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(dir) = explicit {
        return dir.to_path_buf();
    }
    if let Ok(override_dir) = env::var(crate::CONFIG_DIR_ENV) {
        let trimmed = override_dir.trim();
        if !trimmed.is_empty() {
            return expand_tilde(trimmed);
        }
    }
    if let Some(home) = home_dir() {
        let current = home.join(".mcc");
        if current.is_dir() {
            return current;
        }
        let legacy = home.join(".fcc");
        if legacy.is_dir() {
            return legacy;
        }
        return current;
    }
    PathBuf::from(".mcc")
}

/// Returns the `.env` files in low-to-high precedence order (`config.env_files.settings_env_files`).
pub fn settings_env_files(config_dir: &Path) -> Vec<PathBuf> {
    let mut files = vec![PathBuf::from(".env"), config_dir.join(".env")];
    if let Ok(explicit) = env::var("MCC_ENV_FILE") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            files.push(PathBuf::from(trimmed));
        }
    }
    files
}

/// Parses a `.env` file into key/value pairs using python-dotenv-compatible quoting rules.
pub fn parse_dotenv_str(content: &str) -> HashMap<String, String> {
    let mut values = HashMap::new();
    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let line = trimmed
            .strip_prefix("export ")
            .unwrap_or(trimmed)
            .trim_start();
        let Some((key_raw, val_raw)) = line.split_once('=') else {
            continue;
        };
        let key = key_raw.trim();
        if key.is_empty() {
            continue;
        }
        let val = parse_dotenv_value(val_raw.trim_start());
        values.insert(key.to_string(), val);
    }
    values
}

fn parse_dotenv_value(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix('"') {
        let mut out = String::new();
        let mut chars = rest.chars();
        while let Some(ch) = chars.next() {
            if ch == '"' {
                break;
            }
            if ch == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => break,
                }
            } else {
                out.push(ch);
            }
        }
        return out;
    }
    if let Some(rest) = raw.strip_prefix('\'') {
        if let Some(end) = rest.find('\'') {
            return rest[..end].to_string();
        }
        return rest.to_string();
    }
    // Unquoted value: strip trailing `# comment` preceded by whitespace.
    let mut end = raw.len();
    let bytes = raw.as_bytes();
    for idx in 0..bytes.len() {
        if bytes[idx] == b'#' && (idx == 0 || bytes[idx - 1].is_ascii_whitespace()) {
            end = idx;
            break;
        }
    }
    raw[..end].trim_end().to_string()
}

/// Maps bind host to browser/client loopback host (`config.server_urls.local_browser_host`).
pub fn local_browser_host(host: &str) -> String {
    let mut h = host.trim();
    if h.is_empty() || matches!(h, "0.0.0.0" | "::" | "[::]") {
        h = "127.0.0.1";
    }
    if h.contains(':') && !h.starts_with('[') {
        format!("[{h}]")
    } else {
        h.to_string()
    }
}

/// Computes `proxy_root_url` (`config.server_urls.local_proxy_root_url`).
pub fn local_proxy_root_url(host: &str, port: u16) -> String {
    format!("http://{}:{port}", local_browser_host(host))
}

fn parse_bool_setting(raw: &str, default: bool) -> bool {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" | "t" | "y" => true,
        "0" | "false" | "no" | "off" | "f" | "n" => false,
        _ => default,
    }
}

fn append_harness_header(
    existing: Option<&str>,
    header_name: &str,
    harness_id: &str,
    sep: &str,
) -> String {
    let line = format!("{header_name}: {harness_id}");
    let raw = existing.unwrap_or("").trim();
    if raw.is_empty() {
        return line;
    }
    let already = raw
        .split(['\n', '\r', ','])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .any(|entry| {
            entry
                .split_once(':')
                .is_some_and(|(k, _)| k.trim().eq_ignore_ascii_case(header_name))
        });
    if already {
        raw.to_string()
    } else {
        format!("{raw}{sep}{line}")
    }
}

/// Resolves `.env` + process environment for launching `agent` (`mcc-cli launch-env`).
pub fn resolve_launch_env(
    agent: &str,
    explicit_config_dir: Option<&Path>,
    discover_models: bool,
) -> LaunchEnvResolution {
    let config_dir = resolve_config_dir(explicit_config_dir);
    let env_files = settings_env_files(&config_dir);

    let mut dotenv_merged: HashMap<String, String> = HashMap::new();
    let mut loaded_files: Vec<String> = Vec::new();
    for path in &env_files {
        if path.is_file()
            && let Ok(text) = fs::read_to_string(path)
        {
            loaded_files.push(path.to_string_lossy().into_owned());
            for (k, v) in parse_dotenv_str(&text) {
                dotenv_merged.insert(k, v);
            }
        }
    }

    let get_setting = |key: &str| -> Option<String> {
        env::var(key)
            .ok()
            .or_else(|| dotenv_merged.get(key).cloned())
    };

    let host = get_setting("HOST").unwrap_or_else(|| "127.0.0.1".to_string());
    let port = get_setting("PORT")
        .and_then(|s| s.trim().parse::<u16>().ok())
        .filter(|&p| p > 0)
        .unwrap_or(crate::DEFAULT_PROD_PORT);

    // Match `Settings.prefer_dotenv_anthropic_auth_token`: explicit .env overrides shell env.
    let raw_token = dotenv_merged
        .get("ANTHROPIC_AUTH_TOKEN")
        .cloned()
        .or_else(|| env::var("ANTHROPIC_AUTH_TOKEN").ok())
        .unwrap_or_default();
    let auth_token = if raw_token.trim().is_empty() {
        PROXY_NO_AUTH_SENTINEL.to_string()
    } else {
        raw_token.trim().to_string()
    };

    let enable_web_server_tools = get_setting("ENABLE_WEB_SERVER_TOOLS")
        .map(|raw| parse_bool_setting(&raw, true))
        .unwrap_or(true);

    let proxy_root_url = local_proxy_root_url(&host, port);
    let mut set = HashMap::new();
    let mut unset = Vec::new();
    let mut unset_prefixes = Vec::new();

    match agent.trim().to_ascii_lowercase().as_str() {
        "claude" => {
            set.insert("ANTHROPIC_BASE_URL".to_string(), proxy_root_url.clone());
            set.insert("ANTHROPIC_AUTH_TOKEN".to_string(), auth_token.clone());
            if enable_web_server_tools {
                set.insert("ENABLE_WEB_SERVER_TOOLS".to_string(), "true".to_string());
            }
            if discover_models {
                set.insert(
                    "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY".to_string(),
                    "1".to_string(),
                );
            }
            set.insert(
                "ANTHROPIC_CUSTOM_HEADERS".to_string(),
                append_harness_header(
                    get_setting("ANTHROPIC_CUSTOM_HEADERS").as_deref(),
                    HARNESS_HEADER,
                    "claude",
                    "\n",
                ),
            );
        }
        "claude-old" | "claude_legacy" => {
            unset_prefixes.push("ANTHROPIC_".to_string());
            unset.push("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC".to_string());
            set.insert("ANTHROPIC_BASE_URL".to_string(), proxy_root_url.clone());
            set.insert("ANTHROPIC_AUTH_TOKEN".to_string(), auth_token.clone());
            set.insert(
                "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY".to_string(),
                "1".to_string(),
            );
            set.insert(
                "CLAUDE_CODE_AUTO_COMPACT_WINDOW".to_string(),
                CLAUDE_CODE_AUTO_COMPACT_WINDOW.to_string(),
            );
            set.insert("DISABLE_AUTOUPDATER".to_string(), "1".to_string());
            set.insert("DISABLE_FEEDBACK_COMMAND".to_string(), "1".to_string());
            set.insert("DISABLE_ERROR_REPORTING".to_string(), "1".to_string());
            set.insert("DISABLE_TELEMETRY".to_string(), "1".to_string());
            set.insert(
                "ANTHROPIC_CUSTOM_HEADERS".to_string(),
                append_harness_header(
                    get_setting("ANTHROPIC_CUSTOM_HEADERS").as_deref(),
                    HARNESS_HEADER,
                    "claude",
                    "\n",
                ),
            );
        }
        "codex" => {
            unset_prefixes.push("OPENAI_".to_string());
            for key in [
                "CODEX_API_KEY",
                "CODEX_INTERNAL_ORIGINATOR_OVERRIDE",
                "CODEX_PERMISSION_PROFILE",
                "CODEX_SHELL",
                "CODEX_THREAD_ID",
                "MCC_CODEX_API_KEY",
            ] {
                unset.push(key.to_string());
            }
            set.insert("MCC_CODEX_API_KEY".to_string(), auth_token.clone());
        }
        "pi" => {
            unset_prefixes.push("MCC_PI_".to_string());
            set.insert("MCC_PI_BASE_URL".to_string(), proxy_root_url.clone());
            set.insert("MCC_PI_API_KEY".to_string(), auth_token.clone());
        }
        "gemini" => {
            for key in [
                "GEMINI_API_KEY",
                "GOOGLE_GEMINI_BASE_URL",
                "GEMINI_CLI_SYSTEM_SETTINGS_PATH",
                "GEMINI_MODEL",
                "GOOGLE_API_KEY",
                "GOOGLE_GENAI_USE_GCA",
                "GOOGLE_GENAI_USE_VERTEXAI",
                "GOOGLE_GENAI_API_VERSION",
                "GOOGLE_VERTEX_BASE_URL",
            ] {
                unset.push(key.to_string());
            }
            set.insert("GOOGLE_GEMINI_BASE_URL".to_string(), proxy_root_url.clone());
            set.insert("GEMINI_API_KEY".to_string(), auth_token.clone());
            set.insert(
                "GEMINI_CLI_CUSTOM_HEADERS".to_string(),
                append_harness_header(
                    get_setting("GEMINI_CLI_CUSTOM_HEADERS").as_deref(),
                    HARNESS_HEADER,
                    "gemini",
                    ", ",
                ),
            );
        }
        _ => {
            set.insert("MCC_PROXY_URL".to_string(), proxy_root_url.clone());
            set.insert("MCC_PROXY_TOKEN".to_string(), auth_token.clone());
        }
    }

    LaunchEnvResolution {
        agent: agent.to_string(),
        config_dir: config_dir.to_string_lossy().into_owned(),
        env_files: loaded_files,
        host,
        port,
        proxy_root_url,
        auth_token,
        enable_web_server_tools,
        set,
        unset,
        unset_prefixes,
    }
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    #[test]
    fn dotenv_parsing_and_launch_env_resolution() {
        let parsed = parse_dotenv_str(
            "# comment\nHOST=0.0.0.0\nPORT=\"8083\" # inline\nexport ANTHROPIC_AUTH_TOKEN='tok-123'\n",
        );
        assert_eq!(parsed.get("HOST").map(String::as_str), Some("0.0.0.0"));
        assert_eq!(parsed.get("PORT").map(String::as_str), Some("8083"));
        assert_eq!(
            parsed.get("ANTHROPIC_AUTH_TOKEN").map(String::as_str),
            Some("tok-123")
        );
        assert_eq!(
            local_proxy_root_url("0.0.0.0", 8083),
            "http://127.0.0.1:8083"
        );
        assert_eq!(local_proxy_root_url("::1", 8083), "http://[::1]:8083");

        let uniq = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("mcc-dotenv-test-{uniq}"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join(".env"),
            "HOST=0.0.0.0\nPORT=18083\nANTHROPIC_AUTH_TOKEN=secret-xyz\nENABLE_WEB_SERVER_TOOLS=true\n",
        )
        .unwrap();

        let res = resolve_launch_env("claude", Some(&dir), true);
        assert_eq!(res.proxy_root_url, "http://127.0.0.1:18083");
        assert_eq!(res.auth_token, "secret-xyz");
        assert_eq!(
            res.set.get("ANTHROPIC_BASE_URL").map(String::as_str),
            Some("http://127.0.0.1:18083")
        );
        assert_eq!(
            res.set.get("ENABLE_WEB_SERVER_TOOLS").map(String::as_str),
            Some("true")
        );
        assert_eq!(
            res.set
                .get("CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY")
                .map(String::as_str),
            Some("1")
        );

        let _ = fs::remove_dir_all(&dir);
    }
}

use std::collections::HashMap;
use std::env;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::process::ExitCode;
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use mcc_core::dotenv::{local_browser_host, resolve_launch_env};
use mcc_core::lockfile::{
    LockError, LockTiming, REFRESH_LOCK_TIMING, acquire_sync, lock_dir_for, try_acquire,
};
use mcc_core::net::{listening_endpoints, lookup_port_owner};
use mcc_core::owner_only::{windows_owner_only, write_owner_only_bytes};
use mcc_core::process::{
    TERMINATE_GRACE_SECONDS, identify_process, mcc_server_chains, process_is_alive, scan_processes,
    stop_process,
};
use mcc_core::snapshot::{RedactedSnapshotSummary, RuntimeSnapshot};
use mcc_net::proxy_check::PROXY_CHECK_TIMEOUT_SECONDS;
use mcc_net::proxy_fetch::{
    ParsedProxyCandidate, is_valid_proxy_url, parse_databay, parse_geonode, parse_hproxy,
    parse_lines, parse_monosans, parse_proxifly, parse_proxy_candidates, parse_proxyscrape,
};
use mcc_net::tor_control::{
    NewnymGuard, TOR_AUTH_COOKIE, TOR_CONTROL_TIMEOUT_SECONDS, read_tor_status, send_newnym,
};
use mcc_net::wireproxy::{
    RunnerTunnel, WireproxyRenderOptions, creation_token, parse_wireguard_file,
    render_wireproxy_config,
};
use mcc_route::{
    OutputTokenLimits, PromptCacheLifetimeChoice, ReasoningControl, ReasoningDialect,
    ReasoningEffort, RecoveryContext, RouteRequest, adapt_reasoning_policy,
    choose_prompt_cache_lifetime, classify_recovery_complaint, prompt_cache_family_for_surface,
    resolve_max_output_tokens, resolve_prompt_cache_ask, resolve_route_plan_with_harness,
};
use mcc_sqlite::export::{ExportFormat, ExportScope, export_from_store};
use mcc_sqlite::search::{
    RequestSearchStore, SearchIndexStats, SearchSupport, check_search_support,
    extract_search_units, search_index_path,
};
use mcc_sqlite::store::{DictKind, QueryFilter, RequestLogStore, RequestRecord};
use mcc_sqlite::zstd_codec::pack_input_blob;
use mcc_wire::anthropic::{
    OPENAI_TOOL_NAME_MAX_LENGTH, OpenAIToolNameCodec, ReasoningReplayMode,
    anthropic_message_to_openai_chat, anthropic_request_to_openai_chat,
    anthropic_sse_to_openai_chat_sse,
};
use mcc_wire::gemini::{
    anthropic_message_to_gemini, anthropic_request_to_gemini, anthropic_sse_to_gemini_sse,
    gemini_request_to_anthropic, gemini_response_to_anthropic, gemini_sse_to_anthropic_sse,
};
use mcc_wire::openai_chat::{
    openai_chat_request_to_anthropic, openai_chat_response_to_anthropic_with_codec,
    openai_chat_sse_to_anthropic_sse_with_codec, try_openai_chat_request_to_anthropic,
};
use mcc_wire::openai_responses::{
    anthropic_message_to_openai_responses_with_tools, anthropic_request_to_openai_responses,
    anthropic_sse_to_openai_responses_sse_with_tools, openai_responses_request_to_anthropic,
    openai_responses_response_to_anthropic_with_codec,
    openai_responses_sse_to_anthropic_sse_with_codec, try_openai_responses_request_to_anthropic,
};
use mcc_wire::{
    ImageTokenFamily, TokenCountRequest, count_text_tokens, estimate_text_tokens, get_token_count,
    parse_sse_events, sse::aggregate_anthropic_sse_to_message,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

mod mcp_cmd;
mod media_cmd;
mod remote_cmd;

#[derive(Serialize)]
struct ProcessAliveOutput {
    pid: u32,
    alive: bool,
}

#[derive(Serialize)]
struct StopProcessOutput {
    pid: u32,
    stopped: bool,
}

#[derive(Serialize)]
struct OwnerOnlyOutput {
    path: String,
    restricted: bool,
}

#[derive(Serialize)]
struct LockTestOutput {
    lock_path: String,
    acquired: bool,
    waited: bool,
    compromised: bool,
    busy: bool,
    released: bool,
}

#[derive(Serialize)]
struct HealthProbeOutput {
    ok: bool,
    status_code: Option<u16>,
    headers: HashMap<String, String>,
    body: String,
    error: Option<String>,
}

#[derive(Serialize)]
struct VersionOutput {
    name: &'static str,
    version: &'static str,
    core_version: &'static str,
}

#[derive(Serialize)]
struct SnapshotValidateOutput {
    valid: bool,
    path: String,
    summary: RedactedSnapshotSummary,
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("mcc-cli error: {err:#}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode> {
    let args: Vec<String> = env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        print_usage();
        return Ok(ExitCode::from(2));
    };
    let rest = &args[1..];

    match cmd {
        "scan-processes" => {
            let _json = has_flag(rest, "--json");
            let processes = scan_processes();
            println!("{}", serde_json::to_string(&processes)?);
            Ok(ExitCode::SUCCESS)
        }
        "server-chains" => {
            let _json = has_flag(rest, "--json");
            let processes = scan_processes();
            let chains = mcc_server_chains(&processes);
            println!("{}", serde_json::to_string(&chains)?);
            Ok(ExitCode::SUCCESS)
        }
        "listening-endpoints" => {
            let _json = has_flag(rest, "--json");
            let endpoints = listening_endpoints();
            println!("{}", serde_json::to_string(&endpoints)?);
            Ok(ExitCode::SUCCESS)
        }
        "port-owner" => {
            let port: u16 = require_value(rest, "--port")?
                .parse()
                .context("invalid --port value")?;
            let timeout = optional_value(rest, "--timeout")
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(2.0);
            let _json = has_flag(rest, "--json");
            let lookup = lookup_port_owner(port, timeout);
            println!("{}", serde_json::to_string(&lookup)?);
            Ok(ExitCode::SUCCESS)
        }
        "identify-process" => {
            let pid: u32 = require_value(rest, "--pid")?
                .parse()
                .context("invalid --pid value")?;
            let _json = has_flag(rest, "--json");
            let identity = identify_process(pid);
            println!("{}", serde_json::to_string(&identity)?);
            Ok(ExitCode::SUCCESS)
        }
        "process-alive" => {
            let pid: u32 = require_value(rest, "--pid")?
                .parse()
                .context("invalid --pid value")?;
            let _json = has_flag(rest, "--json");
            let out = ProcessAliveOutput {
                pid,
                alive: process_is_alive(pid),
            };
            println!("{}", serde_json::to_string(&out)?);
            Ok(ExitCode::SUCCESS)
        }
        "stop-process" => {
            let pid: u32 = require_value(rest, "--pid")?
                .parse()
                .context("invalid --pid value")?;
            let grace = optional_value(rest, "--grace")
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(TERMINATE_GRACE_SECONDS);
            let _json = has_flag(rest, "--json");
            let out = StopProcessOutput {
                pid,
                stopped: stop_process(pid, grace),
            };
            println!("{}", serde_json::to_string(&out)?);
            Ok(ExitCode::SUCCESS)
        }
        "owner-only-write" => {
            let path = PathBuf::from(require_value(rest, "--path")?);
            let content = if has_flag(rest, "--stdin") {
                let mut buf = Vec::new();
                io::stdin()
                    .read_to_end(&mut buf)
                    .context("reading stdin for owner-only-write")?;
                buf
            } else if let Some(text) = optional_value(rest, "--content") {
                text.into_bytes()
            } else {
                Vec::new()
            };
            let restricted = write_owner_only_bytes(&path, &content)
                .with_context(|| format!("writing owner-only file {}", path.display()))?;
            let out = OwnerOnlyOutput {
                path: path.to_string_lossy().into_owned(),
                restricted,
            };
            println!("{}", serde_json::to_string(&out)?);
            Ok(ExitCode::SUCCESS)
        }
        "owner-only-apply" => {
            let path = PathBuf::from(require_value(rest, "--path")?);
            let restricted = windows_owner_only(&path);
            let out = OwnerOnlyOutput {
                path: path.to_string_lossy().into_owned(),
                restricted,
            };
            println!("{}", serde_json::to_string(&out)?);
            Ok(ExitCode::SUCCESS)
        }
        "lock-test" => run_lock_test(rest),
        "health-probe" => {
            let port: u16 = require_value(rest, "--port")?
                .parse()
                .context("invalid --port value")?;
            let host = optional_value(rest, "--host").unwrap_or_else(|| "127.0.0.1".to_string());
            let timeout = optional_value(rest, "--timeout")
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(1.5);
            let probe = probe_health(&host, port, timeout);
            println!("{}", serde_json::to_string(&probe)?);
            if probe.ok || has_flag(rest, "--json") {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::from(1))
            }
        }
        "launch-env" => {
            let agent = optional_value(rest, "--agent").unwrap_or_else(|| "claude".to_string());
            let config_dir = optional_value(rest, "--config-dir").map(PathBuf::from);
            let discover_models = has_flag(rest, "--discover-models");
            let resolution = resolve_launch_env(&agent, config_dir.as_deref(), discover_models);
            println!("{}", serde_json::to_string(&resolution)?);
            Ok(ExitCode::SUCCESS)
        }
        "snapshot-validate" => {
            let path = PathBuf::from(require_value(rest, "--path")?);
            let snapshot = RuntimeSnapshot::read_from_file(&path)
                .with_context(|| format!("reading runtime snapshot {}", path.display()))?;
            snapshot
                .validate()
                .with_context(|| format!("validating runtime snapshot {}", path.display()))?;
            let summary = snapshot.redacted_summary();
            if has_flag(rest, "--json") {
                let out = SnapshotValidateOutput {
                    valid: true,
                    path: path.to_string_lossy().into_owned(),
                    summary,
                };
                println!("{}", serde_json::to_string(&out)?);
            } else {
                println!(
                    "valid runtime snapshot: schema_version={} generation_id={} port={} providers={}",
                    summary.schema_version,
                    summary.generation_id,
                    summary.port,
                    summary.provider_count
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        "wire-translate" => run_wire_translate(rest),
        "count-tokens" => run_count_tokens(rest),
        "route-plan" => run_route_plan(rest),
        "recovery-classify" => run_recovery_classify(rest),
        "db-inspect" => run_db_inspect(rest),
        "db-write-sample" => run_db_write_sample(rest),
        "db-search" => run_db_search(rest),
        "db-export" => run_db_export(rest),
        "net-parse-proxies" => run_net_parse_proxies(rest),
        "net-check-proxies" => run_net_check_proxies(rest),
        "net-tor-probe" => run_net_tor_probe(rest),
        "net-wireproxy-render" => run_net_wireproxy_render(rest),
        "media-inspect-image" => media_cmd::run_media_inspect_image(rest),
        "media-translate-request" => media_cmd::run_media_translate_request(rest),
        "media-translate-response" => media_cmd::run_media_translate_response(rest),
        "media-classify-refusal" => media_cmd::run_media_classify_refusal(rest),
        "media-video-job" => media_cmd::run_media_video_job(rest),
        "media-endpoint-ladder" => media_cmd::run_media_endpoint_ladder(rest),
        "remote-qr" => remote_cmd::run_remote_qr(rest),
        "remote-store-inspect" => remote_cmd::run_remote_store_inspect(rest),
        "remote-store-roundtrip" => remote_cmd::run_remote_store_roundtrip(rest),
        "remote-pty-run" => remote_cmd::run_remote_pty_run(rest),
        "remote-hub-event" => remote_cmd::run_remote_hub_event(rest),
        "remote-notify-build" => remote_cmd::run_remote_notify_build(rest),
        "mcp-list-tools" => mcp_cmd::run_mcp_list_tools(rest),
        "mcp-rpc" => mcp_cmd::run_mcp_rpc(rest),
        "mcp-format-output" => mcp_cmd::run_mcp_format_output(rest),
        "version" | "--version" | "-V" => {
            let payload = VersionOutput {
                name: env!("CARGO_PKG_NAME"),
                version: env!("CARGO_PKG_VERSION"),
                core_version: mcc_core::CRATE_VERSION,
            };
            if has_flag(rest, "--json") {
                println!("{}", serde_json::to_string(&payload)?);
            } else {
                println!(
                    "{} {} (mcc-core {})",
                    payload.name, payload.version, payload.core_version
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        "--help" | "-h" | "help" => {
            print_usage();
            Ok(ExitCode::SUCCESS)
        }
        other => {
            bail!("unknown subcommand '{other}'");
        }
    }
}

fn run_lock_test(args: &[String]) -> Result<ExitCode> {
    let target = PathBuf::from(require_value(args, "--path")?);
    let lock_path = if target
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e == "lock")
    {
        target
    } else {
        lock_dir_for(&target)
    };
    let stale_seconds = optional_value(args, "--stale")
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(REFRESH_LOCK_TIMING.stale_seconds);
    let retries = optional_value(args, "--retries")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0);
    let hold_ms = optional_value(args, "--hold-ms")
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(0);
    let touch = has_flag(args, "--touch");
    let non_blocking = has_flag(args, "--try");
    let keep_locked = has_flag(args, "--keep-locked");

    let timing = LockTiming {
        stale_seconds,
        retries,
        retry_min_seconds: 0.05,
        retry_max_seconds: 0.1,
        liveness_seconds: 0.0,
        ..REFRESH_LOCK_TIMING
    };

    let held_opt = if non_blocking {
        try_acquire(&lock_path, &timing)?
    } else {
        match acquire_sync(&lock_path, &timing) {
            Ok(held) => Some(held),
            Err(LockError::Busy(_)) => None,
            Err(LockError::Io(err)) => return Err(err.into()),
        }
    };

    let Some(mut held) = held_opt else {
        let out = LockTestOutput {
            lock_path: lock_path.to_string_lossy().into_owned(),
            acquired: false,
            waited: false,
            compromised: false,
            busy: true,
            released: false,
        };
        println!("{}", serde_json::to_string(&out)?);
        return Ok(ExitCode::from(1));
    };

    if hold_ms > 0 {
        thread::sleep(Duration::from_millis(hold_ms));
    }
    if touch {
        held.touch();
    }
    let compromised = held.compromised;
    let waited = held.waited;
    let released = if keep_locked {
        false
    } else {
        held.release();
        true
    };

    let out = LockTestOutput {
        lock_path: lock_path.to_string_lossy().into_owned(),
        acquired: true,
        waited,
        compromised,
        busy: false,
        released,
    };
    println!("{}", serde_json::to_string(&out)?);
    Ok(ExitCode::SUCCESS)
}

fn probe_health(host: &str, port: u16, timeout_secs: f64) -> HealthProbeOutput {
    let connect_host = local_browser_host(host);
    let stripped_host = connect_host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(&connect_host);
    let timeout = Duration::from_secs_f64(timeout_secs.max(0.1));

    let addr: SocketAddr = match (stripped_host, port).to_socket_addrs() {
        Ok(mut iter) => match iter.next() {
            Some(found) => found,
            None => {
                return HealthProbeOutput {
                    ok: false,
                    status_code: None,
                    headers: HashMap::new(),
                    body: String::new(),
                    error: Some(format!("could not resolve {connect_host}:{port}")),
                };
            }
        },
        Err(err) => {
            return HealthProbeOutput {
                ok: false,
                status_code: None,
                headers: HashMap::new(),
                body: String::new(),
                error: Some(err.to_string()),
            };
        }
    };

    let mut stream = match TcpStream::connect_timeout(&addr, timeout) {
        Ok(s) => s,
        Err(err) => {
            return HealthProbeOutput {
                ok: false,
                status_code: None,
                headers: HashMap::new(),
                body: String::new(),
                error: Some(err.to_string()),
            };
        }
    };
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let req = format!(
        "GET {} HTTP/1.1\r\nHost: {connect_host}:{port}\r\nConnection: close\r\n\r\n",
        mcc_core::HEALTH_PATH
    );
    if let Err(err) = stream.write_all(req.as_bytes()) {
        return HealthProbeOutput {
            ok: false,
            status_code: None,
            headers: HashMap::new(),
            body: String::new(),
            error: Some(err.to_string()),
        };
    }

    let mut raw = Vec::new();
    let mut chunk = [0u8; 2048];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&chunk[..n]);
                if raw.len() >= 16384 {
                    break;
                }
            }
            Err(err) => {
                if raw.is_empty() {
                    return HealthProbeOutput {
                        ok: false,
                        status_code: None,
                        headers: HashMap::new(),
                        body: String::new(),
                        error: Some(err.to_string()),
                    };
                }
                break;
            }
        }
    }

    let text = String::from_utf8_lossy(&raw);
    let (head, body_part) = text
        .split_once("\r\n\r\n")
        .or_else(|| text.split_once("\n\n"))
        .unwrap_or((text.as_ref(), ""));

    let mut lines = head.lines();
    let status_line = lines.next().unwrap_or("");
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok());

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let body_bytes = body_part.as_bytes();
    let bounded = &body_bytes[..body_bytes.len().min(1024)];
    let body = String::from_utf8_lossy(bounded).into_owned();

    match status_code {
        Some(code) if (200..300).contains(&code) => HealthProbeOutput {
            ok: true,
            status_code: Some(code),
            headers,
            body,
            error: None,
        },
        Some(code) => HealthProbeOutput {
            ok: false,
            status_code: Some(code),
            headers,
            body,
            error: Some(format!("returned HTTP {code}")),
        },
        None => HealthProbeOutput {
            ok: false,
            status_code: None,
            headers,
            body,
            error: Some("invalid HTTP response".to_string()),
        },
    }
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn optional_value(args: &[String], flag: &str) -> Option<String> {
    let prefix = format!("{flag}=");
    for (idx, arg) in args.iter().enumerate() {
        if let Some(rest) = arg.strip_prefix(&prefix) {
            return Some(rest.to_string());
        }
        if arg == flag
            && let Some(next) = args.get(idx + 1)
        {
            return Some(next.clone());
        }
    }
    None
}

fn require_value(args: &[String], flag: &str) -> Result<String> {
    optional_value(args, flag).with_context(|| format!("missing required argument {flag}"))
}

fn print_usage() {
    eprintln!(
        "Usage: mcc-cli <subcommand> [options]
Subcommands:
  scan-processes --json
  server-chains --json
  listening-endpoints --json
  port-owner --port <P> [--timeout <S>] --json
  identify-process --pid <PID> --json
  process-alive --pid <PID> --json
  stop-process --pid <PID> [--grace <S>] --json
  owner-only-write --path <P> [--stdin | --content <TEXT>]
  owner-only-apply --path <P>
  lock-test --path <P> [--stale <S>] [--retries <N>] [--hold-ms <MS>] [--touch] [--try] [--keep-locked]
  health-probe --port <P> [--host <H>] [--timeout <S>] [--json]
  launch-env --agent <NAME> [--config-dir <DIR>] [--discover-models] [--json]
  snapshot-validate --path <FILE> [--json]
  wire-translate --from <PROTO> --to <PROTO> --kind <request|response|sse> --stdin
  count-tokens --stdin [--family <FAMILY>]
  route-plan --snapshot <FILE> --tier <TIER> [--stdin]
  recovery-classify --stdin
  db-inspect --db <PATH> [--search-db <PATH>] [--limit <N>] [--json]
  db-write-sample --db <PATH> --stdin [--json]
  db-search --db <PATH> --query <TEXT> [--search-db <PATH>] [--limit <N>] [--json]
  db-export --db <PATH> --format <xlsx|json|csv> --out <PATH> [--scope <requests|attempts|websearch>] [--fields <LIST>] [--limit <N>] [--json]
  net-parse-proxies [--input <PATH|->] [--stdin] [--default-scheme <SCHEME>] [--format <FORMAT>]
  net-check-proxies [--input <PATH|->] [--stdin] [--destination <URL>] [--proxy <URL>...] [--timeout <S>] [--connect-timeout <S>] [--concurrency <N>] [--exit-ip-url <URL>]
  net-tor-probe [--input <PATH|->] [--stdin] [--port <P>] [--auth <cookie|password|null>] [--password <PW>] [--timeout <S>] [--newnym] [--newnym-count <N>]
  net-wireproxy-render [--input <PATH|->] [--stdin] [--filename <NAME>] [--source-id <ID>] [--socks-port <P>] [--username <U>] [--password <P>] [--http-port <P>] [--parse-only] [--creation-token-pid <PID>]
  media-inspect-image [--input <PATH|->] [--stdin]
  media-translate-request [--input <PATH|->] [--stdin]
  media-translate-response [--input <PATH|->] [--stdin]
  media-classify-refusal [--input <PATH|->] [--stdin]
  media-video-job [--input <PATH|->] [--stdin]
  media-endpoint-ladder [--input <PATH|->] [--stdin]
  remote-qr (--url <URL> | --input <PATH|-> | --stdin) [--quiet-zone <N>] [--module-px <N>]
  remote-store-inspect --db <PATH> [--session-id <ID>] [--since-seq <N>] [--limit <N>]
  remote-store-roundtrip --db <PATH> [--input <PATH|->] [--stdin]
  remote-pty-run [--input <PATH|->] [--stdin]
  remote-hub-event [--input <PATH|->] [--stdin]
  remote-notify-build [--input <PATH|->] [--stdin]
  mcp-list-tools [--kind media|websearch|all] [--catalogue <PATH|->] [--input <PATH|->] [--stdin]
  mcp-rpc [--kind media|websearch] [--catalogue <PATH|->] [--http-enabled <true|false>] [--http-status] [--input <PATH|->] [--stdin]
  mcp-format-output [--input <PATH|->] [--stdin]
  version [--json]"
    );
}

#[derive(Deserialize, Default)]
struct RoutePlanStdin {
    #[serde(default)]
    harness: Option<String>,
    #[serde(default)]
    model_overrides: HashMap<String, String>,
    #[serde(default)]
    requested_max_tokens: Option<u64>,
    #[serde(default)]
    limits: Option<OutputTokenLimits>,
    #[serde(default)]
    reasoning_control: Option<ReasoningControl>,
    #[serde(default)]
    reasoning_dialect: Option<ReasoningDialect>,
    #[serde(default)]
    supported_efforts: Option<Vec<ReasoningEffort>>,
    #[serde(default)]
    rejected_efforts: Vec<ReasoningEffort>,
    #[serde(default)]
    reasoning_field_rejected: bool,
    #[serde(default)]
    wire_protocol: Option<String>,
    #[serde(default)]
    model_override_ttl: Option<String>,
    #[serde(default)]
    provider_override_ttl: Option<String>,
    #[serde(default)]
    tier_ttl: Option<String>,
    #[serde(default)]
    global_ttl: Option<String>,
    #[serde(default)]
    refused_ttls: Vec<String>,
}

fn read_stdin_string() -> Result<String> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    Ok(input)
}

fn run_wire_translate(args: &[String]) -> Result<ExitCode> {
    if !has_flag(args, "--stdin") {
        bail!("wire-translate requires --stdin");
    }
    let from = require_value(args, "--from")?.to_ascii_lowercase();
    let to = require_value(args, "--to")?.to_ascii_lowercase();
    let kind = require_value(args, "--kind")?.to_ascii_lowercase();
    let raw = read_stdin_string()?;

    let replay = optional_value(args, "--reasoning-replay")
        .map(|s| ReasoningReplayMode::from_str_lossy(&s))
        .unwrap_or(ReasoningReplayMode::Disabled);
    let target_model = optional_value(args, "--model");
    let strict = has_flag(args, "--strict");
    let tool_codec: Option<OpenAIToolNameCodec> = optional_value(args, "--tool-names-json")
        .map(|raw_names| {
            let names: Vec<String> =
                serde_json::from_str(&raw_names).context("parse --tool-names-json")?;
            let refs: Vec<&str> = names.iter().map(String::as_str).collect();
            Ok::<OpenAIToolNameCodec, anyhow::Error>(OpenAIToolNameCodec::from_names(
                refs,
                OPENAI_TOOL_NAME_MAX_LENGTH,
            ))
        })
        .transpose()?;
    let responses_tools: Option<Vec<Value>> = optional_value(args, "--tools-json")
        .map(|raw_tools| serde_json::from_str(&raw_tools).context("parse --tools-json"))
        .transpose()?;

    match kind.as_str() {
        "request" => {
            let input: Value = serde_json::from_str(&raw).context("parse input request JSON")?;
            let canonical = match from.as_str() {
                "anthropic" => input,
                "openai_chat" => {
                    if strict {
                        match try_openai_chat_request_to_anthropic(&input) {
                            Ok(v) => v,
                            Err(err) => {
                                println!(
                                    "{}",
                                    serde_json::to_string(&err.to_openai_error_payload())?
                                );
                                return Ok(ExitCode::from(2));
                            }
                        }
                    } else {
                        openai_chat_request_to_anthropic(&input)
                    }
                }
                "openai_responses" => {
                    if strict {
                        match try_openai_responses_request_to_anthropic(&input) {
                            Ok(v) => v,
                            Err(err) => {
                                println!(
                                    "{}",
                                    serde_json::to_string(&err.to_openai_error_payload())?
                                );
                                return Ok(ExitCode::from(2));
                            }
                        }
                    } else {
                        openai_responses_request_to_anthropic(&input)
                    }
                }
                "gemini" => gemini_request_to_anthropic(
                    &input,
                    target_model.as_deref().unwrap_or("gemini-2.5-pro"),
                ),
                other => bail!("unsupported --from protocol '{other}'"),
            };
            let translated = match to.as_str() {
                "anthropic" => canonical,
                "openai_chat" => {
                    anthropic_request_to_openai_chat(&canonical, replay, target_model.as_deref())
                }
                "openai_responses" => {
                    anthropic_request_to_openai_responses(&canonical, target_model.as_deref())
                }
                "gemini" => anthropic_request_to_gemini(&canonical),
                other => bail!("unsupported --to protocol '{other}'"),
            };
            println!("{}", serde_json::to_string(&translated)?);
        }
        "response" => {
            let input: Value = serde_json::from_str(&raw).context("parse input response JSON")?;
            let canonical = match from.as_str() {
                "anthropic" => input,
                "openai_chat" => {
                    openai_chat_response_to_anthropic_with_codec(&input, tool_codec.as_ref())
                }
                "openai_responses" => {
                    openai_responses_response_to_anthropic_with_codec(&input, tool_codec.as_ref())
                }
                "gemini" => gemini_response_to_anthropic(
                    &input,
                    target_model.as_deref().unwrap_or("gemini-2.5-pro"),
                ),
                other => bail!("unsupported --from protocol '{other}'"),
            };
            let translated = match to.as_str() {
                "anthropic" => canonical,
                "openai_chat" => anthropic_message_to_openai_chat(&canonical),
                "openai_responses" => anthropic_message_to_openai_responses_with_tools(
                    &canonical,
                    responses_tools.as_deref(),
                ),
                "gemini" => anthropic_message_to_gemini(&canonical),
                other => bail!("unsupported --to protocol '{other}'"),
            };
            println!("{}", serde_json::to_string(&translated)?);
        }
        "sse" => {
            let anth_sse = match from.as_str() {
                "anthropic" => raw,
                "openai_chat" => {
                    openai_chat_sse_to_anthropic_sse_with_codec(&raw, tool_codec.clone())
                }
                "openai_responses" => {
                    openai_responses_sse_to_anthropic_sse_with_codec(&raw, tool_codec.clone())
                }
                "gemini" => gemini_sse_to_anthropic_sse(&raw),
                other => bail!("unsupported --from protocol '{other}'"),
            };
            let target_sse = match to.as_str() {
                "anthropic" => anth_sse.clone(),
                "openai_chat" => anthropic_sse_to_openai_chat_sse(&anth_sse),
                "openai_responses" => {
                    anthropic_sse_to_openai_responses_sse_with_tools(&anth_sse, responses_tools)
                }
                "gemini" => anthropic_sse_to_gemini_sse(&anth_sse),
                other => bail!("unsupported --to protocol '{other}'"),
            };
            let message = aggregate_anthropic_sse_to_message(&anth_sse);
            let events = parse_sse_events(&target_sse);
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "sse": target_sse,
                    "events": events,
                    "message": message,
                }))?
            );
        }
        other => bail!("unsupported --kind '{other}'"),
    }
    Ok(ExitCode::SUCCESS)
}

fn run_count_tokens(args: &[String]) -> Result<ExitCode> {
    if !has_flag(args, "--stdin") {
        bail!("count-tokens requires --stdin");
    }
    let raw = read_stdin_string()?;
    let payload: Value = serde_json::from_str(&raw).context("parse count-tokens JSON")?;

    if let Some(text) = payload.get("text").and_then(Value::as_str) {
        println!(
            "{}",
            serde_json::to_string(&serde_json::json!({
                "text_tokens": count_text_tokens(text),
                "estimate_tokens": estimate_text_tokens(text),
            }))?
        );
        return Ok(ExitCode::SUCCESS);
    }

    let mut req: TokenCountRequest =
        serde_json::from_value(payload).context("decode TokenCountRequest")?;
    if let Some(fam_flag) = optional_value(args, "--family") {
        req.image_family = ImageTokenFamily::from_str_lossy(&fam_flag);
    }
    let count = get_token_count(
        &req.messages,
        req.system.as_ref(),
        req.tools.as_deref(),
        req.image_family,
    );
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "input_tokens": count,
            "image_family": req.image_family.as_str(),
        }))?
    );
    Ok(ExitCode::SUCCESS)
}

fn run_route_plan(args: &[String]) -> Result<ExitCode> {
    let snap_path = PathBuf::from(require_value(args, "--snapshot")?);
    let tier = require_value(args, "--tier")?;
    let snap_raw = std::fs::read_to_string(&snap_path)
        .with_context(|| format!("read {}", snap_path.display()))?;
    let snapshot: RuntimeSnapshot =
        serde_json::from_str(&snap_raw).context("parse RuntimeSnapshot JSON")?;
    snapshot.validate().context("validate RuntimeSnapshot")?;

    let extra: RoutePlanStdin = if has_flag(args, "--stdin") {
        let raw = read_stdin_string()?;
        if raw.trim().is_empty() {
            RoutePlanStdin::default()
        } else {
            serde_json::from_str(&raw).context("parse route-plan stdin JSON")?
        }
    } else {
        RoutePlanStdin::default()
    };

    let harness = optional_value(args, "--harness").or_else(|| extra.harness.clone());
    let plan = resolve_route_plan_with_harness(
        &snapshot,
        &RouteRequest {
            tier_or_model: tier,
            model_overrides: extra.model_overrides,
        },
        harness.as_deref(),
    );

    let limits = extra.limits.unwrap_or_default();
    let max_output_tokens = resolve_max_output_tokens(extra.requested_max_tokens, &limits);
    let rejected_efforts = extra.rejected_efforts.into_iter().collect();
    let control = extra.reasoning_control.unwrap_or_default();
    let dialect = extra.reasoning_dialect.unwrap_or(ReasoningDialect::None);
    let reasoning = adapt_reasoning_policy(
        &control,
        dialect,
        extra.supported_efforts.as_deref(),
        &rejected_efforts,
        extra.reasoning_field_rejected,
        max_output_tokens,
    );

    let prompt_cache: Option<PromptCacheLifetimeChoice> =
        if let Some(primary) = plan.active_candidates.first() {
            let surface = extra.wire_protocol.as_deref().unwrap_or("openai_chat");
            if let Some(fam) =
                prompt_cache_family_for_surface(surface, &primary.provider_id, &primary.model_id)
            {
                resolve_prompt_cache_ask(
                    extra.model_override_ttl.as_deref(),
                    extra.provider_override_ttl.as_deref(),
                    extra.tier_ttl.as_deref(),
                    extra.global_ttl.as_deref(),
                    &fam,
                )
                .map(|ask| {
                    let refused = extra.refused_ttls.iter().cloned().collect();
                    choose_prompt_cache_lifetime(ask, &fam, &refused)
                })
            } else {
                None
            }
        } else {
            None
        };

    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "plan": plan,
            "max_output_tokens": max_output_tokens,
            "reasoning": reasoning,
            "prompt_cache": prompt_cache,
        }))?
    );
    Ok(ExitCode::SUCCESS)
}

fn run_recovery_classify(args: &[String]) -> Result<ExitCode> {
    if !has_flag(args, "--stdin") {
        bail!("recovery-classify requires --stdin");
    }
    let raw = read_stdin_string()?;
    let ctx: RecoveryContext = serde_json::from_str(&raw).context("parse RecoveryContext JSON")?;
    let outcome = classify_recovery_complaint(&ctx);
    println!("{}", serde_json::to_string(&outcome)?);
    Ok(ExitCode::SUCCESS)
}

#[derive(Serialize)]
struct DbInspectOutput {
    schema: mcc_sqlite::store::SchemaInventory,
    summary: mcc_sqlite::store::SummaryStats,
    totals: Vec<mcc_sqlite::store::TotalsBucket>,
    recent_requests: Vec<mcc_sqlite::store::RequestRow>,
    search_support: SearchSupport,
    search_index: Option<SearchIndexStats>,
}

fn run_db_inspect(args: &[String]) -> Result<ExitCode> {
    let db_path = PathBuf::from(require_value(args, "--db")?);
    let search_db = optional_value(args, "--search-db").map(PathBuf::from);
    let limit = optional_value(args, "--limit")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(50);

    let store = RequestLogStore::open_read_only_with_search(&db_path, search_db.as_deref())?;
    let schema = store.schema_inventory()?;
    let summary = store.summary_stats(None, None)?;
    let totals = store.totals_rows()?;
    let recent_requests = store.list_requests(&QueryFilter {
        limit,
        ..QueryFilter::default()
    })?;
    let search_support = check_search_support();
    let effective_search = store.search_db_path();
    let search_index = if effective_search.is_file() {
        Some(RequestSearchStore::open_read_only(effective_search)?.stats()?)
    } else {
        None
    };

    let out = DbInspectOutput {
        schema,
        summary,
        totals,
        recent_requests,
        search_support,
        search_index,
    };
    println!("{}", serde_json::to_string(&out)?);
    Ok(ExitCode::SUCCESS)
}

#[derive(Deserialize)]
#[serde(untagged)]
enum WriteSampleStdin {
    Batch {
        records: Vec<RequestRecord>,
        #[serde(default = "default_true")]
        compress_bodies: bool,
        #[serde(default)]
        train_dicts: Vec<DictKind>,
        #[serde(default)]
        index_search: bool,
    },
    Single(Box<RequestRecord>),
}

fn default_true() -> bool {
    true
}

fn run_db_write_sample(args: &[String]) -> Result<ExitCode> {
    if !has_flag(args, "--stdin") {
        bail!("db-write-sample requires --stdin");
    }
    let db_path = PathBuf::from(require_value(args, "--db")?);
    let raw = read_stdin_string()?;
    let parsed: WriteSampleStdin =
        serde_json::from_str(&raw).context("parse db-write-sample stdin JSON")?;
    let (records, compress_bodies, train_dicts, index_search) = match parsed {
        WriteSampleStdin::Batch {
            records,
            compress_bodies,
            train_dicts,
            index_search,
        } => (records, compress_bodies, train_dicts, index_search),
        WriteSampleStdin::Single(rec) => (vec![*rec], true, Vec::new(), false),
    };

    let store = RequestLogStore::open_with_options(&db_path, compress_bodies, false)?;
    let written = store.insert_batch(&records)?;

    let mut trained_dicts = HashMap::new();
    for kind in train_dicts {
        if let Some(id) = store.train_dictionary(kind, 1024)? {
            trained_dicts.insert(kind.as_str().to_string(), id);
        }
    }

    let mut indexed_blobs = 0usize;
    let mut indexed_chunks = 0usize;
    if index_search {
        let mut search = RequestSearchStore::open_for_log(&db_path)?;
        let mut units = Vec::new();
        for rec in &records {
            if let Some(packed) = pack_input_blob(rec.input_text.as_deref())
                && let Some(u) = extract_search_units(&packed)
            {
                units.push(u);
            }
        }
        let (b, c) = search.add_blobs(&units)?;
        indexed_blobs = b;
        indexed_chunks = c;
    }

    let totals = store.totals_rows()?;
    let summary = store.summary_stats(None, None)?;
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "db": db_path.to_string_lossy(),
            "written": written,
            "trained_dicts": trained_dicts,
            "indexed_blobs": indexed_blobs,
            "indexed_chunks": indexed_chunks,
            "totals": totals,
            "summary": summary,
        }))?
    );
    Ok(ExitCode::SUCCESS)
}

fn run_db_search(args: &[String]) -> Result<ExitCode> {
    let db_path = PathBuf::from(require_value(args, "--db")?);
    let query = require_value(args, "--query")?;
    let explicit_search = optional_value(args, "--search-db").map(PathBuf::from);
    let limit = optional_value(args, "--limit")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(50);

    let is_search_file = db_path
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.ends_with("-search"));

    let search_path = if let Some(p) = explicit_search {
        p
    } else if is_search_file {
        db_path.clone()
    } else {
        search_index_path(&db_path)
    };

    let search_store = RequestSearchStore::open_read_only(&search_path)?;
    let search_result = search_store.search(&query, limit)?;

    let requests = if is_search_file {
        Vec::new()
    } else {
        let log_store = RequestLogStore::open_read_only_with_search(&db_path, Some(&search_path))?;
        log_store.search_requests(&query, limit)?
    };

    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "query": query,
            "search_db": search_path.to_string_lossy(),
            "search": search_result,
            "requests": requests,
        }))?
    );
    Ok(ExitCode::SUCCESS)
}

fn run_db_export(args: &[String]) -> Result<ExitCode> {
    let db_path = PathBuf::from(require_value(args, "--db")?);
    let format = ExportFormat::parse(&require_value(args, "--format")?)?;
    let out_path = PathBuf::from(require_value(args, "--out")?);
    let scope = optional_value(args, "--scope")
        .map(|s| ExportScope::parse(&s))
        .transpose()?
        .unwrap_or(ExportScope::Requests);
    let fields: Vec<String> = optional_value(args, "--fields")
        .map(|raw| {
            raw.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let limit = optional_value(args, "--limit")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(500);
    let search_db = optional_value(args, "--search-db").map(PathBuf::from);

    let store = RequestLogStore::open_read_only_with_search(&db_path, search_db.as_deref())?;
    let filter = QueryFilter {
        limit,
        ..QueryFilter::default()
    };
    let (row_count, byte_count, columns) =
        export_from_store(&store, scope, format, &fields, &filter, &out_path)?;

    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "db": db_path.to_string_lossy(),
            "out": out_path.to_string_lossy(),
            "format": format,
            "scope": scope,
            "rows": row_count,
            "bytes": byte_count,
            "columns": columns,
        }))?
    );
    Ok(ExitCode::SUCCESS)
}

fn all_values(args: &[String], flag: &str) -> Vec<String> {
    let prefix = format!("{flag}=");
    let mut values = Vec::new();
    let mut idx = 0;
    while idx < args.len() {
        let arg = &args[idx];
        if let Some(rest) = arg.strip_prefix(&prefix) {
            values.push(rest.to_string());
        } else if arg == flag
            && let Some(next) = args.get(idx + 1)
        {
            values.push(next.clone());
            idx += 1;
        }
        idx += 1;
    }
    values
}

fn read_input_arg_or_stdin(args: &[String]) -> Result<Option<String>> {
    if let Some(path) = optional_value(args, "--input") {
        if path == "-" {
            return Ok(Some(read_stdin_string()?));
        }
        let content =
            std::fs::read_to_string(&path).with_context(|| format!("reading input file {path}"))?;
        return Ok(Some(content));
    }
    if has_flag(args, "--stdin") {
        return Ok(Some(read_stdin_string()?));
    }
    Ok(None)
}

fn run_net_parse_proxies(args: &[String]) -> Result<ExitCode> {
    let raw = read_input_arg_or_stdin(args)?
        .context("net-parse-proxies requires --input <PATH|-> or --stdin")?;
    let default_scheme =
        optional_value(args, "--default-scheme").unwrap_or_else(|| "http".to_string());
    let format = optional_value(args, "--format")
        .unwrap_or_else(|| "auto".to_string())
        .to_ascii_lowercase();

    let candidates: Vec<ParsedProxyCandidate> = match format.as_str() {
        "" | "auto" => parse_proxy_candidates(&raw, &default_scheme),
        other => {
            let endpoints = match other {
                "proxyscrape" => parse_proxyscrape(&raw),
                "hproxy" => parse_hproxy(&raw),
                "databay" => parse_databay(&raw),
                "proxifly" => parse_proxifly(&raw),
                "monosans" => parse_monosans(&raw),
                "geonode" => parse_geonode(&raw),
                "lines" => parse_lines(&raw, &default_scheme),
                unknown => bail!("unsupported proxy format '{unknown}'"),
            };
            let mut seen = std::collections::HashSet::new();
            let mut out = Vec::with_capacity(endpoints.len());
            for ep in &endpoints {
                let cand = ParsedProxyCandidate::from(ep);
                if is_valid_proxy_url(&cand.url) && seen.insert(cand.url.clone()) {
                    out.push(cand);
                }
            }
            out
        }
    };

    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "count": candidates.len(),
            "candidates": candidates,
        }))?
    );
    Ok(ExitCode::SUCCESS)
}

#[derive(Deserialize, Default)]
struct NetCheckStdin {
    #[serde(default)]
    proxies: Vec<String>,
    #[serde(default)]
    destination: String,
    #[serde(default)]
    timeout_secs: Option<f64>,
    #[serde(default)]
    connect_timeout_secs: Option<f64>,
    #[serde(default)]
    max_concurrency: Option<usize>,
    #[serde(default)]
    exit_ip_url: Option<String>,
    #[serde(default)]
    depth: Option<String>,
}

fn run_net_check_proxies(args: &[String]) -> Result<ExitCode> {
    let mut spec = if let Some(raw) = read_input_arg_or_stdin(args)? {
        if raw.trim().starts_with('[') {
            let proxies: Vec<String> =
                serde_json::from_str(&raw).context("parse net-check-proxies array JSON")?;
            NetCheckStdin {
                proxies,
                ..NetCheckStdin::default()
            }
        } else {
            serde_json::from_str(&raw).context("parse net-check-proxies stdin JSON")?
        }
    } else {
        NetCheckStdin::default()
    };

    let cli_proxies = all_values(args, "--proxy");
    if !cli_proxies.is_empty() {
        spec.proxies.extend(cli_proxies);
    }
    if let Some(dest) = optional_value(args, "--destination") {
        spec.destination = dest;
    }
    if spec.destination.trim().is_empty() {
        bail!("net-check-proxies requires --destination <URL>");
    }

    let timeout_secs = optional_value(args, "--timeout")
        .and_then(|v| v.parse::<f64>().ok())
        .or(spec.timeout_secs)
        .unwrap_or(PROXY_CHECK_TIMEOUT_SECONDS);
    let connect_timeout_secs = optional_value(args, "--connect-timeout")
        .and_then(|v| v.parse::<f64>().ok())
        .or(spec.connect_timeout_secs);
    let max_concurrency = optional_value(args, "--concurrency")
        .and_then(|v| v.parse::<usize>().ok())
        .or(spec.max_concurrency)
        .unwrap_or(4);
    let exit_ip_url = optional_value(args, "--exit-ip-url")
        .or(spec.exit_ip_url)
        .unwrap_or_default();
    let depth = optional_value(args, "--depth")
        .or(spec.depth)
        .unwrap_or_else(|| mcc_net::proxy_check::CHECK_DEPTH_REQUEST.to_string());

    let rt = tokio::runtime::Runtime::new().context("create tokio runtime")?;
    let results = rt.block_on(mcc_net::proxy_check::check_proxies_with_depth(
        &spec.proxies,
        &spec.destination,
        timeout_secs,
        connect_timeout_secs,
        max_concurrency,
        &exit_ip_url,
        &depth,
    ));

    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "destination": spec.destination,
            "count": results.len(),
            "results": results,
        }))?
    );
    Ok(ExitCode::SUCCESS)
}

#[derive(Deserialize, Default)]
struct NetTorStdin {
    #[serde(default)]
    port: Option<u16>,
    #[serde(default)]
    auth: Option<String>,
    #[serde(default)]
    password: Option<String>,
    #[serde(default)]
    timeout: Option<f64>,
    #[serde(default)]
    newnym: bool,
    #[serde(default)]
    newnym_count: Option<usize>,
}

fn run_net_tor_probe(args: &[String]) -> Result<ExitCode> {
    let spec = if let Some(raw) = read_input_arg_or_stdin(args)? {
        serde_json::from_str::<NetTorStdin>(&raw).context("parse net-tor-probe stdin JSON")?
    } else {
        NetTorStdin::default()
    };

    let port = optional_value(args, "--port")
        .and_then(|v| v.parse::<u16>().ok())
        .or(spec.port)
        .context("net-tor-probe requires --port <PORT>")?;
    let auth = optional_value(args, "--auth")
        .or(spec.auth)
        .unwrap_or_else(|| TOR_AUTH_COOKIE.to_string());
    let password = optional_value(args, "--password")
        .or(spec.password)
        .unwrap_or_default();
    let timeout_secs = optional_value(args, "--timeout")
        .and_then(|v| v.parse::<f64>().ok())
        .or(spec.timeout)
        .unwrap_or(TOR_CONTROL_TIMEOUT_SECONDS);
    let newnym_count = optional_value(args, "--newnym-count")
        .and_then(|v| v.parse::<usize>().ok())
        .or(spec.newnym_count);
    let do_newnym = has_flag(args, "--newnym") || spec.newnym || newnym_count.is_some();

    let rt = tokio::runtime::Runtime::new().context("create tokio runtime")?;
    if do_newnym {
        let count = newnym_count.unwrap_or(1);
        let guard = NewnymGuard::default();
        if newnym_count.is_some() {
            let outcomes = rt.block_on(async {
                let mut list = Vec::with_capacity(count);
                for _ in 0..count {
                    list.push(send_newnym(port, &auth, &password, &guard, timeout_secs).await);
                }
                list
            });
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "outcomes": outcomes,
                }))?
            );
        } else {
            let outcome = rt.block_on(send_newnym(port, &auth, &password, &guard, timeout_secs));
            println!("{}", serde_json::to_string(&outcome)?);
        }
    } else {
        let reading = rt.block_on(read_tor_status(port, &auth, &password, timeout_secs));
        println!("{}", serde_json::to_string(&reading)?);
    }

    Ok(ExitCode::SUCCESS)
}

#[derive(Deserialize)]
struct NetWireproxyStdin {
    conf: String,
    #[serde(default)]
    filename: String,
    #[serde(default = "default_source_id")]
    source_id: String,
    #[serde(default = "default_socks_port")]
    socks_port: u16,
    #[serde(default = "default_wireproxy_user")]
    username: String,
    #[serde(default = "default_wireproxy_pass")]
    password: String,
    #[serde(default)]
    http_port: Option<u16>,
    #[serde(default)]
    tunnels: Vec<RunnerTunnel>,
    #[serde(default)]
    parse_only: bool,
}

fn default_source_id() -> String {
    "src_runner".to_string()
}

fn default_socks_port() -> u16 {
    41000
}

fn default_wireproxy_user() -> String {
    "mcc-local".to_string()
}

fn default_wireproxy_pass() -> String {
    "mcc-local-pass".to_string()
}

fn parse_tunnel_flag(raw: &str) -> Result<RunnerTunnel> {
    let parts: Vec<&str> = raw.splitn(3, ':').collect();
    if parts.len() != 3 {
        bail!("invalid --tunnel '{raw}' (expected local_port:host:port)");
    }
    let local_port: u16 = parts[0].parse().context("invalid tunnel local_port")?;
    let host = parts[1].trim().to_string();
    let port: u16 = parts[2].parse().context("invalid tunnel target port")?;
    Ok(RunnerTunnel {
        local_port,
        host,
        port,
    })
}

fn run_net_wireproxy_render(args: &[String]) -> Result<ExitCode> {
    if let Some(pid_raw) = optional_value(args, "--creation-token-pid") {
        let pid: u32 = pid_raw
            .parse()
            .context("invalid --creation-token-pid value")?;
        println!(
            "{}",
            serde_json::to_string(&serde_json::json!({
                "pid": pid,
                "token": creation_token(pid),
            }))?
        );
        return Ok(ExitCode::SUCCESS);
    }

    let raw = read_input_arg_or_stdin(args)?
        .context("net-wireproxy-render requires --input <PATH|-> or --stdin")?;

    let (conf, filename, mut opts, mut parse_only) = if raw.trim_start().starts_with('{') {
        let parsed: NetWireproxyStdin =
            serde_json::from_str(&raw).context("parse net-wireproxy-render stdin JSON")?;
        let opts = WireproxyRenderOptions {
            source_id: parsed.source_id,
            socks_port: parsed.socks_port,
            username: parsed.username,
            password: parsed.password,
            http_port: parsed.http_port,
            tunnels: parsed.tunnels,
        };
        (parsed.conf, parsed.filename, opts, parsed.parse_only)
    } else {
        (
            raw,
            String::new(),
            WireproxyRenderOptions {
                source_id: default_source_id(),
                socks_port: default_socks_port(),
                username: default_wireproxy_user(),
                password: default_wireproxy_pass(),
                http_port: None,
                tunnels: Vec::new(),
            },
            false,
        )
    };

    let filename = optional_value(args, "--filename").unwrap_or(filename);
    if let Some(src) = optional_value(args, "--source-id") {
        opts.source_id = src;
    }
    if let Some(sp) = optional_value(args, "--socks-port") {
        opts.socks_port = sp.parse().context("invalid --socks-port")?;
    }
    if let Some(u) = optional_value(args, "--username") {
        opts.username = u;
    }
    if let Some(p) = optional_value(args, "--password") {
        opts.password = p;
    }
    if let Some(hp) = optional_value(args, "--http-port") {
        opts.http_port = Some(hp.parse().context("invalid --http-port")?);
    }
    for t in all_values(args, "--tunnel") {
        opts.tunnels.push(parse_tunnel_flag(&t)?);
    }
    if has_flag(args, "--parse-only") {
        parse_only = true;
    }

    let imported = match parse_wireguard_file(&conf, &filename) {
        Ok(imp) => imp,
        Err(err) => {
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "ok": false,
                    "error": err.0,
                }))?
            );
            return Ok(ExitCode::from(1));
        }
    };

    let is_warp = imported.profile.is_warp();
    let check_alive = imported.profile.check_alive();

    if parse_only {
        println!(
            "{}",
            serde_json::to_string(&serde_json::json!({
                "ok": true,
                "name": imported.name,
                "vendor": imported.vendor,
                "notes": imported.notes,
                "profile": imported.profile,
                "is_warp": is_warp,
                "check_alive": check_alive,
            }))?
        );
        return Ok(ExitCode::SUCCESS);
    }

    let toml = match render_wireproxy_config(&imported.profile, &opts) {
        Ok(rendered) => rendered,
        Err(err) => {
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "ok": false,
                    "error": err.0,
                }))?
            );
            return Ok(ExitCode::from(1));
        }
    };

    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({
            "ok": true,
            "name": imported.name,
            "vendor": imported.vendor,
            "notes": imported.notes,
            "profile": imported.profile,
            "is_warp": is_warp,
            "check_alive": check_alive,
            "toml": toml,
        }))?
    );
    Ok(ExitCode::SUCCESS)
}

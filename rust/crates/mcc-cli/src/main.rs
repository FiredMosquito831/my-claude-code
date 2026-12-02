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
use serde::Serialize;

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
  version [--json]"
    );
}

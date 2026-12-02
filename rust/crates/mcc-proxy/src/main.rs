//! `mcc-proxy` binary entrypoint.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use mcc_proxy::{ProxyConfig, run_proxy_server};

fn main() -> ExitCode {
    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("mcc-proxy runtime init error: {err}");
            return ExitCode::from(2);
        }
    };
    match rt.block_on(async_main()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("mcc-proxy error: {err:#}");
            ExitCode::from(2)
        }
    }
}

async fn async_main() -> Result<()> {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    if raw_args.iter().any(|a| a == "--version" || a == "-V") {
        println!(
            "{} {} (mcc-core {})",
            env!("CARGO_PKG_NAME"),
            env!("CARGO_PKG_VERSION"),
            mcc_core::CRATE_VERSION
        );
        return Ok(());
    }
    if raw_args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return Ok(());
    }

    let config = parse_args(&raw_args)?;
    run_proxy_server(config).await
}

fn parse_args(raw_args: &[String]) -> Result<ProxyConfig> {
    let mut cfg = ProxyConfig::default();
    if let Ok(env_host) = env::var("HOST")
        && !env_host.trim().is_empty()
    {
        cfg.host = env_host.trim().to_string();
    }
    if let Ok(env_port) = env::var("PORT")
        && let Ok(parsed) = env_port.trim().parse::<u16>()
        && parsed > 0
    {
        cfg.port = parsed;
    }
    if let Ok(snap_env) = env::var("MCC_RUNTIME_SNAPSHOT_PATH")
        && !snap_env.trim().is_empty()
    {
        cfg.snapshot_path = Some(PathBuf::from(snap_env.trim()));
    }

    let mut i = 0;
    while i < raw_args.len() {
        let arg = raw_args[i].as_str();
        match arg {
            "--" => {
                cfg.spawn_backend_args = raw_args[i + 1..].to_vec();
                break;
            }
            "--host" => {
                i += 1;
                cfg.host = raw_args
                    .get(i)
                    .cloned()
                    .context("missing value for --host")?;
            }
            "--port" => {
                i += 1;
                let raw = raw_args.get(i).context("missing value for --port")?;
                cfg.port = raw.parse::<u16>().context("invalid --port value")?;
            }
            "--snapshot" => {
                i += 1;
                cfg.snapshot_path = Some(PathBuf::from(
                    raw_args.get(i).context("missing value for --snapshot")?,
                ));
            }
            "--backend-url" => {
                i += 1;
                cfg.backend_url = Some(
                    raw_args
                        .get(i)
                        .cloned()
                        .context("missing value for --backend-url")?,
                );
            }
            "--spawn-backend" => {
                i += 1;
                cfg.spawn_backend = Some(PathBuf::from(
                    raw_args
                        .get(i)
                        .context("missing value for --spawn-backend")?,
                ));
            }
            "--backend-port" => {
                i += 1;
                let raw = raw_args
                    .get(i)
                    .context("missing value for --backend-port")?;
                cfg.backend_port = Some(raw.parse::<u16>().context("invalid --backend-port")?);
            }
            "--static-dir" => {
                i += 1;
                cfg.static_dir = Some(PathBuf::from(
                    raw_args.get(i).context("missing value for --static-dir")?,
                ));
            }
            "--db-path" => {
                i += 1;
                cfg.db_path = Some(PathBuf::from(
                    raw_args.get(i).context("missing value for --db-path")?,
                ));
            }
            other => {
                bail!("unknown argument '{other}'");
            }
        }
        i += 1;
    }

    if cfg.snapshot_path.is_none()
        && let Ok(cfg_dir) = env::var(mcc_core::CONFIG_DIR_ENV)
        && !cfg_dir.trim().is_empty()
    {
        cfg.snapshot_path = Some(PathBuf::from(cfg_dir.trim()).join("runtime_snapshot.json"));
    }

    if cfg.static_dir.is_none() {
        let default_static = PathBuf::from("src/my_claude_code/api/admin_static");
        if default_static.is_dir() {
            cfg.static_dir = Some(default_static);
        }
    }

    Ok(cfg)
}

fn print_usage() {
    println!(
        "mcc-proxy {} — Native Rust HTTP/SSE gateway for My Claude Code\n\
         \n\
         USAGE:\n\
           mcc-proxy [OPTIONS] [-- BACKEND_ARGS...]\n\
         \n\
         OPTIONS:\n\
           --host <HOST>              Bind host (default: 127.0.0.1)\n\
           --port <PORT>              Bind port (default: 8083)\n\
           --snapshot <PATH>          Path to runtime_snapshot.json\n\
           --backend-url <URL>        Reverse-proxy fallback URL\n\
           --spawn-backend <EXE>      Spawn & supervise internal Python backend\n\
           --backend-port <PORT>      Explicit port for spawned backend (default: ephemeral)\n\
           --static-dir <DIR>         Static admin assets directory\n\
           --db-path <PATH>           SQLite requests.db path\n\
           --version, -V              Print version\n\
           --help, -h                 Print help",
        env!("CARGO_PKG_VERSION")
    );
}

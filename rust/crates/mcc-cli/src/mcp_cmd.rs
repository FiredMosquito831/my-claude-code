use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use mcc_mcp::outputs::{
    audio_block, call_tool_error, call_tool_result, embedded_resource_blob_block,
    embedded_resource_text_block, extension_for, format_images_output, format_ocr_output,
    format_speech_output, format_transcript_output, format_webfetch_output,
    format_websearch_output, named, numbered_name, resolve_target, resource_link_block,
    save_new_file, sniff_image_type,
};
use mcc_mcp::server::McpServer;
use mcc_mcp::tools::{
    derive_tools, derive_tools_from_str, tool_definitions, tool_list_bytes,
    websearch_tool_definitions,
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{has_flag, optional_value};

fn read_mcp_input(args: &[String], cmd: &str) -> Result<String> {
    if let Some(path) = optional_value(args, "--input") {
        if path == "-" {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            return Ok(buf);
        }
        return fs::read_to_string(&path).with_context(|| format!("reading {path} for {cmd}"));
    }
    if has_flag(args, "--stdin") {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf)?;
        return Ok(buf);
    }
    bail!("{cmd} requires --input <PATH|-> or --stdin")
}

fn read_optional_catalogue_raw(args: &[String]) -> Result<Option<String>> {
    let raw = if let Some(path) = optional_value(args, "--catalogue") {
        if path == "-" {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            Some(buf)
        } else {
            Some(fs::read_to_string(&path).with_context(|| format!("reading --catalogue {path}"))?)
        }
    } else if let Some(path) = optional_value(args, "--input") {
        if path == "-" {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            Some(buf)
        } else {
            Some(fs::read_to_string(&path).with_context(|| format!("reading --input {path}"))?)
        }
    } else if has_flag(args, "--stdin") {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf)?;
        Some(buf)
    } else {
        None
    };

    Ok(raw.filter(|text| !text.trim().is_empty()))
}

pub fn run_mcp_list_tools(args: &[String]) -> Result<ExitCode> {
    let kind = optional_value(args, "--kind").unwrap_or_else(|| "all".to_string());
    let raw_catalogue = read_optional_catalogue_raw(args)?;

    let derive_media = || -> Result<Vec<mcc_mcp::tools::MediaTool>> {
        match raw_catalogue.as_deref() {
            Some(text) => derive_tools_from_str(text).context("parse catalogue JSON"),
            None => Ok(derive_tools(None)),
        }
    };

    match kind.as_str() {
        "media" => {
            let media_tools = derive_media()?;
            let defs = tool_definitions(&media_tools);
            let bytes = tool_list_bytes(&media_tools);
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "kind": "media",
                    "tools": defs,
                    "tool_bytes": bytes,
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "websearch" => {
            let defs = websearch_tool_definitions();
            let bytes = serde_json::to_string(&defs).map(|s| s.len()).unwrap_or(0);
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "kind": "websearch",
                    "tools": defs,
                    "tool_bytes": bytes,
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "all" => {
            let media_tools = derive_media()?;
            let media_defs = tool_definitions(&media_tools);
            let websearch_defs = websearch_tool_definitions();
            let mut combined = media_defs.clone();
            combined.extend(websearch_defs.clone());
            let bytes = serde_json::to_string(&combined)
                .map(|s| s.len())
                .unwrap_or(0);
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "kind": "all",
                    "media_tools": media_defs,
                    "websearch_tools": websearch_defs,
                    "tools": combined,
                    "tool_bytes": bytes,
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        other => bail!("invalid --kind '{other}' (expected media, websearch, or all)"),
    }
}

pub fn run_mcp_rpc(args: &[String]) -> Result<ExitCode> {
    let kind = optional_value(args, "--kind").unwrap_or_else(|| "websearch".to_string());
    let server_version = optional_value(args, "--version").unwrap_or_else(|| "0.1.0".to_string());
    let http_enabled = optional_value(args, "--http-enabled")
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        })
        .unwrap_or(true);

    let server = match kind.as_str() {
        "media" => match optional_value(args, "--catalogue") {
            Some(path) => {
                let text = fs::read_to_string(&path).with_context(|| format!("reading {path}"))?;
                McpServer::media_from_str(&text, server_version).context("parse catalogue JSON")?
            }
            None => McpServer::media(None, server_version),
        },
        "websearch" => McpServer::websearch(server_version, http_enabled),
        other => bail!("invalid --kind '{other}' (expected media or websearch)"),
    };

    let raw = read_mcp_input(args, "mcp-rpc")?;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("build tokio runtime for mcp-rpc")?;

    let include_status = has_flag(args, "--http-status");
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        let outcome = rt.block_on(server.handle_raw_bytes(raw.as_bytes()));
        emit_rpc_outcome(&outcome.payload, outcome.status_code, include_status)?;
        return Ok(ExitCode::SUCCESS);
    }

    for line in raw.lines() {
        let line_trimmed = line.trim();
        if line_trimmed.is_empty() {
            continue;
        }
        let outcome = rt.block_on(server.handle_raw_bytes(line_trimmed.as_bytes()));
        emit_rpc_outcome(&outcome.payload, outcome.status_code, include_status)?;
    }

    Ok(ExitCode::SUCCESS)
}

fn emit_rpc_outcome(payload: &Option<Value>, status_code: u16, include_status: bool) -> Result<()> {
    if include_status {
        println!(
            "{}",
            serde_json::to_string(&json!({
                "status_code": status_code,
                "payload": payload,
            }))?
        );
        return Ok(());
    }
    if let Some(resp) = payload {
        println!("{}", serde_json::to_string(resp)?);
    }
    Ok(())
}

#[derive(Deserialize)]
struct FormatOutputInput {
    kind: String,
    #[serde(default)]
    operation: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    items: Vec<Value>,
    #[serde(default)]
    paths: Vec<String>,
    #[serde(default)]
    read_paths: Vec<String>,
    #[serde(default = "default_true")]
    inline_images: bool,
    #[serde(default)]
    save_dir: Option<String>,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    save_to: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    content_type: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    audio_b64: Option<String>,
    #[serde(default)]
    warning: Option<String>,
    #[serde(default)]
    provider: Option<String>,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    answer: Option<String>,
    #[serde(default)]
    results: Vec<Value>,
    #[serde(default)]
    digest: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    media_type: Option<String>,
    #[serde(default)]
    extractor: Option<String>,
    #[serde(default)]
    truncated: bool,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    schema: Option<Value>,
    #[serde(default)]
    uri: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    mime_type: Option<String>,
    #[serde(default)]
    data_b64: Option<String>,
    #[serde(default)]
    index: usize,
    #[serde(default)]
    file_kind: Option<String>,
}

fn default_true() -> bool {
    true
}

pub fn run_mcp_format_output(args: &[String]) -> Result<ExitCode> {
    let raw = read_mcp_input(args, "mcp-format-output")?;
    let input: FormatOutputInput =
        serde_json::from_str(&raw).context("parse mcp-format-output input")?;

    let out = match input.kind.as_str() {
        "images" | "image" => {
            let mut saved_paths = input.paths;
            if let Some(ref save_dir) = input.save_dir {
                let default_dir = PathBuf::from(save_dir);
                let cwd = input
                    .cwd
                    .as_deref()
                    .map(PathBuf::from)
                    .unwrap_or_else(|| default_dir.clone());
                let (folder, asked) = resolve_target(input.save_to.as_deref(), &default_dir, &cwd);
                for item in &input.items {
                    let Some(encoded) = item.get("b64_json").and_then(Value::as_str) else {
                        continue;
                    };
                    if encoded.is_empty() {
                        continue;
                    }
                    let bytes = STANDARD
                        .decode(encoded.trim())
                        .context("decode image b64_json")?;
                    let mime = sniff_image_type(&bytes);
                    let filename = named(
                        asked.as_deref(),
                        extension_for(mime),
                        "image",
                        saved_paths.len(),
                    );
                    let written = save_new_file(&bytes, &folder, &filename)?;
                    saved_paths.push(written.to_string_lossy().into_owned());
                }
            }
            let op = if input.operation.is_empty() {
                "image_generate"
            } else {
                input.operation.as_str()
            };
            format_images_output(
                op,
                &input.items,
                &saved_paths,
                &input.read_paths,
                input.model.as_deref(),
                input.inline_images,
            )
        }
        "speech" => {
            let saved_path = if let (Some(save_dir), Some(audio_b64)) =
                (input.save_dir.as_deref(), input.audio_b64.as_deref())
            {
                let default_dir = PathBuf::from(save_dir);
                let cwd = input
                    .cwd
                    .as_deref()
                    .map(PathBuf::from)
                    .unwrap_or_else(|| default_dir.clone());
                let (folder, asked) = resolve_target(input.save_to.as_deref(), &default_dir, &cwd);
                let bytes = STANDARD
                    .decode(audio_b64.trim())
                    .context("decode audio_b64")?;
                let ext = extension_for(input.content_type.as_deref().unwrap_or("audio/mpeg"));
                let filename = named(asked.as_deref(), ext, "speech", 0);
                save_new_file(&bytes, &folder, &filename)?
                    .to_string_lossy()
                    .into_owned()
            } else {
                input.path.unwrap_or_default()
            };
            let op = if input.operation.is_empty() {
                "speech"
            } else {
                input.operation.as_str()
            };
            format_speech_output(op, &saved_path, input.model.as_deref())
        }
        "transcript" | "transcription" | "translate" => {
            let op = if input.operation.is_empty() {
                "transcribe"
            } else {
                input.operation.as_str()
            };
            format_transcript_output(
                op,
                input.content_type.as_deref().unwrap_or("application/json"),
                input.text.as_deref().unwrap_or(""),
                input.model.as_deref(),
            )
        }
        "ocr" => {
            let op = if input.operation.is_empty() {
                "ocr"
            } else {
                input.operation.as_str()
            };
            format_ocr_output(
                op,
                input.text.as_deref().unwrap_or(""),
                &input.paths,
                input.model.as_deref(),
                input.warning.as_deref(),
            )
        }
        "websearch" | "web_search" | "search_docs" => format_websearch_output(
            input.provider.as_deref(),
            input.query.as_deref().unwrap_or(""),
            input.answer.as_deref(),
            &input.results,
            input.digest.as_deref().unwrap_or(""),
        ),
        "webfetch" | "web_fetch" => format_webfetch_output(
            input.url.as_deref().unwrap_or(""),
            input.title.as_deref().unwrap_or(""),
            input.media_type.as_deref().unwrap_or("text/plain"),
            input.extractor.as_deref().unwrap_or("basic"),
            input.truncated,
            input.content.as_deref().unwrap_or(""),
        ),
        "error" => call_tool_error(
            input.reason.as_deref().unwrap_or("error"),
            input.schema.as_ref(),
        ),
        "audio" => call_tool_result(
            vec![audio_block(
                input.data_b64.as_deref().unwrap_or(""),
                input.mime_type.as_deref().unwrap_or("audio/mpeg"),
            )],
            None,
            false,
        ),
        "resource_link" => call_tool_result(
            vec![resource_link_block(
                input.uri.as_deref().unwrap_or(""),
                input.name.as_deref().unwrap_or(""),
                input.mime_type.as_deref(),
            )],
            None,
            false,
        ),
        "resource" => {
            let block = if let Some(b64) = input.data_b64.as_deref() {
                embedded_resource_blob_block(
                    input.uri.as_deref().unwrap_or(""),
                    b64,
                    input.mime_type.as_deref(),
                )
            } else {
                embedded_resource_text_block(
                    input.uri.as_deref().unwrap_or(""),
                    input.text.as_deref().unwrap_or(""),
                    input.mime_type.as_deref(),
                )
            };
            call_tool_result(vec![block], None, false)
        }
        "outputs_helpers" => {
            let raw_bytes = input
                .data_b64
                .as_deref()
                .map(|b| STANDARD.decode(b.trim()))
                .transpose()
                .context("decode data_b64")?
                .unwrap_or_default();
            let sniffed = sniff_image_type(&raw_bytes);
            let ext = extension_for(input.content_type.as_deref().unwrap_or(""));
            let target =
                if let (Some(def), Some(cwd)) = (input.save_dir.as_deref(), input.cwd.as_deref()) {
                    let (folder, asked) = resolve_target(
                        input.save_to.as_deref(),
                        &PathBuf::from(def),
                        &PathBuf::from(cwd),
                    );
                    Some(json!({
                        "folder": folder.to_string_lossy(),
                        "asked": asked,
                    }))
                } else {
                    None
                };
            let named_out = named(
                input.name.as_deref(),
                if ext.is_empty() { ".png" } else { ext },
                input.file_kind.as_deref().unwrap_or("image"),
                input.index,
            );
            let numbered = input
                .name
                .as_deref()
                .map(|n| numbered_name(n, input.index.max(1)));
            json!({
                "sniff_image_type": sniffed,
                "extension_for": ext,
                "resolve_target": target,
                "named": named_out,
                "numbered_name": numbered,
            })
        }
        other => bail!("unknown mcp-format-output kind '{other}'"),
    };

    println!("{}", serde_json::to_string(&out)?);
    Ok(ExitCode::SUCCESS)
}

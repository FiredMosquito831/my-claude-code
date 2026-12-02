//! Output file persistence, MIME/extension helpers, session log, and MCP content blocks.
//!
//! 100% parity with `src/my_claude_code/mcp_media/outputs.py` and the MCP
//! response block shapes in `mcp_media/server.py` and `api/websearch_mcp_routes.py`.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

pub const MAX_INLINE_IMAGES: usize = 2;

/// Sniff an image MIME type from magic bytes (`"image/png"` fallback).
pub fn sniff_image_type(data: &[u8]) -> &'static str {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        return "image/png";
    }
    if data.starts_with(b"\xff\xd8\xff") {
        return "image/jpeg";
    }
    if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        return "image/gif";
    }
    if data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        return "image/webp";
    }
    "image/png"
}

/// Map a Content-Type header value to a file extension (`".bin"` fallback).
pub fn extension_for(content_type: &str) -> &'static str {
    let base = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match base.as_str() {
        "image/png" => ".png",
        "image/jpeg" => ".jpg",
        "image/webp" => ".webp",
        "image/gif" => ".gif",
        "audio/mpeg" | "audio/mp3" => ".mp3",
        "audio/wav" | "audio/x-wav" | "audio/wave" => ".wav",
        "audio/ogg" => ".ogg",
        "audio/opus" => ".opus",
        "audio/aac" => ".aac",
        "audio/flac" => ".flac",
        "audio/pcm" | "audio/l16" => ".pcm",
        "video/mp4" => ".mp4",
        "video/webm" => ".webm",
        "video/quicktime" => ".mov",
        "text/markdown" => ".md",
        "text/plain" => ".txt",
        "text/html" => ".html",
        "application/json" => ".json",
        "application/pdf" => ".pdf",
        _ => ".bin",
    }
}

/// Strip Windows `\\?\` verbatim prefix from `fs::canonicalize` so paths match Python `Path.resolve()`.
pub fn clean_resolved_path(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let text = path.to_string_lossy();
        if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = text.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp);
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// Resolve `(folder, asked_filename)` from an optional `save_to` argument.
pub fn resolve_target(
    save_to: Option<&str>,
    default_dir: &Path,
    cwd: &Path,
) -> (PathBuf, Option<String>) {
    let Some(raw) = save_to.map(str::trim).filter(|s| !s.is_empty()) else {
        return (default_dir.to_path_buf(), None);
    };
    let mut path = PathBuf::from(raw);
    if !path.is_absolute() {
        path = cwd.join(&path);
    }
    if path.is_dir()
        || raw.ends_with('/')
        || raw.ends_with('\\')
        || path.extension().is_none_or(|e| e.is_empty())
    {
        return (path, None);
    }
    let parent = path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| cwd.to_path_buf());
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned());
    (parent, name)
}

/// Insert `-{number}` before the last extension (`kite.png`, 1 -> `kite-1.png`).
pub fn numbered_name(name: &str, number: usize) -> String {
    match name.rsplit_once('.') {
        Some((stem, suffix)) => format!("{stem}-{number}.{suffix}"),
        None => format!("{name}-{number}"),
    }
}

/// Exclusively write `data` to a new file under `folder`, appending `-1`, `-2`, ... on collision.
pub fn save_new_file(data: &[u8], folder: &Path, name: &str) -> std::io::Result<PathBuf> {
    fs::create_dir_all(folder)?;
    let mut number = 0usize;
    loop {
        let filename = if number == 0 {
            name.to_string()
        } else {
            numbered_name(name, number)
        };
        let candidate = folder.join(filename);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(mut handle) => {
                handle.write_all(data)?;
                let resolved = fs::canonicalize(&candidate).unwrap_or(candidate);
                return Ok(clean_resolved_path(resolved));
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                number += 1;
            }
            Err(err) => return Err(err),
        }
    }
}

fn utc_components_from_unix(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400) as u32;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    // Howard Hinnant's civil-from-days algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m, d, hour, min, sec)
}

#[cfg(windows)]
fn local_components_now() -> Option<(i64, u32, u32, u32, u32, u32)> {
    use windows_sys::Win32::Foundation::SYSTEMTIME;
    use windows_sys::Win32::System::SystemInformation::GetLocalTime;
    let mut st: SYSTEMTIME = unsafe { std::mem::zeroed() };
    unsafe {
        GetLocalTime(&mut st);
    }
    Some((
        i64::from(st.wYear),
        u32::from(st.wMonth),
        u32::from(st.wDay),
        u32::from(st.wHour),
        u32::from(st.wMinute),
        u32::from(st.wSecond),
    ))
}

#[cfg(unix)]
fn local_components_now() -> Option<(i64, u32, u32, u32, u32, u32)> {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as libc::time_t)
        .ok()?;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let res = unsafe { libc::localtime_r(&secs, &mut tm) };
    if res.is_null() {
        return None;
    }
    Some((
        i64::from(tm.tm_year) + 1900,
        u32::try_from(tm.tm_mon + 1).unwrap_or(1),
        u32::try_from(tm.tm_mday).unwrap_or(1),
        u32::try_from(tm.tm_hour).unwrap_or(0),
        u32::try_from(tm.tm_min).unwrap_or(0),
        u32::try_from(tm.tm_sec).unwrap_or(0),
    ))
}

#[cfg(not(any(windows, unix)))]
fn local_components_now() -> Option<(i64, u32, u32, u32, u32, u32)> {
    None
}

fn current_stamp_ymd_hms() -> (String, String) {
    let (year, month, day, hour, min, sec) = local_components_now().unwrap_or_else(|| {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        utc_components_from_unix(secs)
    });
    (
        format!("{year:04}{month:02}{day:02}-{hour:02}{min:02}{sec:02}"),
        format!("{hour:02}:{min:02}:{sec:02}"),
    )
}

/// Default file name: `mcc-{kind}-{YYYYMMDD-HHMMSS}[-(index+1)]{extension}`.
pub fn default_name(kind: &str, extension: &str, index: usize) -> String {
    let (stamp, _) = current_stamp_ymd_hms();
    let suffix = if index > 0 {
        format!("-{}", index + 1)
    } else {
        String::new()
    };
    format!("mcc-{kind}-{stamp}{suffix}{extension}")
}

/// Requested file name (numbered after the first), or a generated default name.
pub fn named(asked: Option<&str>, extension: &str, kind: &str, index: usize) -> String {
    match asked {
        None => default_name(kind, extension, index),
        Some(raw) if index == 0 => raw.to_string(),
        Some(raw) => numbered_name(raw, index),
    }
}

/// Format an absolute path with native separators without verbatim `\\?\`.
pub fn describe_folder(path: &Path) -> String {
    let resolved = fs::canonicalize(path)
        .map(clean_resolved_path)
        .unwrap_or_else(|_| normalize_lexical(path));
    resolved.to_string_lossy().into_owned()
}

/// One finished MCP tool call recorded for `media_status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionResult {
    pub tool: String,
    pub finished_at: String,
    pub summary: String,
    pub paths: Vec<String>,
    pub error: bool,
    pub after_app_stopped_waiting: bool,
}

/// Thread-safe session log of completed calls and active video job rails.
#[derive(Debug, Default)]
pub struct SessionLog {
    results: Mutex<Vec<SessionResult>>,
    video_jobs: Mutex<BTreeMap<String, String>>,
}

impl SessionLog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(
        &self,
        tool: &str,
        summary: &str,
        paths: &[String],
        error: bool,
        after_app_stopped_waiting: bool,
    ) -> SessionResult {
        let (_, hms) = current_stamp_ymd_hms();
        let entry = SessionResult {
            tool: tool.to_string(),
            finished_at: hms,
            summary: summary.to_string(),
            paths: paths.to_vec(),
            error,
            after_app_stopped_waiting,
        };
        if let Ok(mut guard) = self.results.lock() {
            guard.push(entry.clone());
        }
        entry
    }

    pub fn snapshot(&self) -> Vec<SessionResult> {
        self.results
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    pub fn record_video_job(&self, job_id: &str, rail: &str) {
        if let Ok(mut guard) = self.video_jobs.lock() {
            guard.insert(job_id.to_string(), rail.to_string());
        }
    }

    pub fn remove_video_job(&self, job_id: &str) {
        if let Ok(mut guard) = self.video_jobs.lock() {
            guard.remove(job_id);
        }
    }

    pub fn video_jobs_snapshot(&self) -> BTreeMap<String, String> {
        self.video_jobs
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }
}

/// Build an MCP `TextContent` block.
pub fn text_block(text: &str) -> Value {
    json!({
        "type": "text",
        "text": text,
    })
}

/// Build an MCP `ImageContent` block.
pub fn image_block(data_b64: &str, mime_type: &str) -> Value {
    json!({
        "type": "image",
        "data": data_b64,
        "mimeType": mime_type,
    })
}

/// Build an MCP `AudioContent` block.
pub fn audio_block(data_b64: &str, mime_type: &str) -> Value {
    json!({
        "type": "audio",
        "data": data_b64,
        "mimeType": mime_type,
    })
}

/// Build an MCP `ResourceLink` block.
pub fn resource_link_block(uri: &str, name: &str, mime_type: Option<&str>) -> Value {
    let mut obj = Map::new();
    obj.insert(
        "type".to_string(),
        Value::String("resource_link".to_string()),
    );
    obj.insert("uri".to_string(), Value::String(uri.to_string()));
    obj.insert("name".to_string(), Value::String(name.to_string()));
    if let Some(mime) = mime_type.filter(|s| !s.is_empty()) {
        obj.insert("mimeType".to_string(), Value::String(mime.to_string()));
    }
    Value::Object(obj)
}

/// Build an MCP `EmbeddedResource` block carrying text.
pub fn embedded_resource_text_block(uri: &str, text: &str, mime_type: Option<&str>) -> Value {
    let mut res = Map::new();
    res.insert("uri".to_string(), Value::String(uri.to_string()));
    res.insert("text".to_string(), Value::String(text.to_string()));
    if let Some(mime) = mime_type.filter(|s| !s.is_empty()) {
        res.insert("mimeType".to_string(), Value::String(mime.to_string()));
    }
    json!({
        "type": "resource",
        "resource": Value::Object(res),
    })
}

/// Build an MCP `EmbeddedResource` block carrying base64 binary data.
pub fn embedded_resource_blob_block(uri: &str, blob_b64: &str, mime_type: Option<&str>) -> Value {
    let mut res = Map::new();
    res.insert("uri".to_string(), Value::String(uri.to_string()));
    res.insert("blob".to_string(), Value::String(blob_b64.to_string()));
    if let Some(mime) = mime_type.filter(|s| !s.is_empty()) {
        res.insert("mimeType".to_string(), Value::String(mime.to_string()));
    }
    json!({
        "type": "resource",
        "resource": Value::Object(res),
    })
}

/// Build an MCP `CallToolResult` envelope.
pub fn call_tool_result(
    content: Vec<Value>,
    structured_content: Option<Value>,
    is_error: bool,
) -> Value {
    let mut obj = Map::new();
    obj.insert("content".to_string(), Value::Array(content));
    if let Some(structured) = structured_content {
        obj.insert("structuredContent".to_string(), structured);
    }
    obj.insert("isError".to_string(), Value::Bool(is_error));
    Value::Object(obj)
}

/// Build a single-text MCP `CallToolResult`.
pub fn text_result(text: &str, is_error: bool, structured_content: Option<Value>) -> Value {
    call_tool_result(vec![text_block(text)], structured_content, is_error)
}

/// Format JSON with sorted keys and Python `json.dumps(..., sort_keys=True)` spacing.
pub fn to_python_sorted_json(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string()),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(to_python_sorted_json).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let parts: Vec<String> = keys
                .into_iter()
                .map(|k| {
                    let k_json = serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string());
                    let v_json = to_python_sorted_json(&map[k]);
                    format!("{k_json}: {v_json}")
                })
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

/// Safe MCP `isError=true` block matching `websearch_mcp_routes.py:_call_tool_error`.
pub fn call_tool_error(reason: &str, schema: Option<&Value>) -> Value {
    match schema {
        Some(s) => {
            let schema_json = to_python_sorted_json(s);
            let text = format!("{reason} Expected inputSchema: {schema_json}");
            text_result(
                &text,
                true,
                Some(json!({
                    "error": reason,
                    "inputSchema": s,
                })),
            )
        }
        None => text_result(reason, true, Some(json!({ "error": reason }))),
    }
}

/// Format image generation/edit/variation output blocks matching `mcp_media/server.py:_images`.
pub fn format_images_output(
    operation: &str,
    items: &[Value],
    paths: &[String],
    read_paths: &[String],
    model: Option<&str>,
    inline_images: bool,
) -> Value {
    let mut pictures: Vec<Value> = Vec::new();
    let mut notes: Vec<String> = Vec::new();

    for (index, item) in items.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let encoded = obj.get("b64_json").and_then(Value::as_str).unwrap_or("");
        if encoded.is_empty() {
            notes.push(format!(
                "Picture {} came back without its bytes.",
                index + 1
            ));
            continue;
        }
        let mime = STANDARD
            .decode(encoded.trim())
            .map(|bytes| sniff_image_type(&bytes))
            .unwrap_or("image/png");
        pictures.push(image_block(encoded, mime));
        if let Some(revised) = obj
            .get("revised_prompt")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            notes.push(format!("Revised prompt: {revised}"));
        }
    }

    if paths.is_empty() && pictures.is_empty() {
        let mut all_parts = vec!["MCC answered, but with no picture to save.".to_string()];
        all_parts.extend(notes);
        return text_result(&all_parts.join(" "), true, None);
    }

    let saved_count = paths.len();
    let inline_pictures: Vec<Value> = if !inline_images {
        notes.push("Inline image previews disabled (MCC_MCP_INLINE_IMAGES=0).".to_string());
        Vec::new()
    } else if pictures.len() > MAX_INLINE_IMAGES {
        notes.push(format!(
            "Showing first {MAX_INLINE_IMAGES} of {saved_count} images inline to preserve context; all {saved_count} saved on disk."
        ));
        pictures.into_iter().take(MAX_INLINE_IMAGES).collect()
    } else {
        pictures
    };

    let mut lines = vec![format!("Saved {saved_count} picture(s):")];
    lines.extend(paths.iter().cloned());
    if !read_paths.is_empty() {
        lines.push(format!("Read: {}", read_paths.join(", ")));
    }
    lines.extend(notes);

    let mut structured = Map::new();
    structured.insert(
        "operation".to_string(),
        Value::String(operation.to_string()),
    );
    structured.insert(
        "paths".to_string(),
        Value::Array(paths.iter().cloned().map(Value::String).collect()),
    );
    structured.insert("saved_count".to_string(), json!(saved_count));
    if let Some(m) = model.filter(|s| !s.is_empty()) {
        structured.insert("model".to_string(), Value::String(m.to_string()));
    }

    let mut content = vec![text_block(&lines.join("\n"))];
    content.extend(inline_pictures);
    call_tool_result(content, Some(Value::Object(structured)), false)
}

/// Format speech synthesis output matching `mcp_media/server.py:_speech`.
pub fn format_speech_output(operation: &str, path: &str, model: Option<&str>) -> Value {
    let mut structured = Map::new();
    structured.insert(
        "operation".to_string(),
        Value::String(operation.to_string()),
    );
    structured.insert("paths".to_string(), json!([path]));
    structured.insert("saved_count".to_string(), json!(1));
    if let Some(m) = model.filter(|s| !s.is_empty()) {
        structured.insert("model".to_string(), Value::String(m.to_string()));
    }
    text_result(
        &format!("Saved the speech: {path}"),
        false,
        Some(Value::Object(structured)),
    )
}

/// Format transcription/translation output matching `mcp_media/server.py:_transcript`.
pub fn format_transcript_output(
    operation: &str,
    content_type: &str,
    raw_text: &str,
    model: Option<&str>,
) -> Value {
    let mut text = raw_text.to_string();
    if content_type.contains("json")
        && let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(raw_text)
        && obj
            .keys()
            .all(|k| matches!(k.as_str(), "text" | "usage" | "logprobs"))
    {
        text = obj
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
    }
    let mut structured = Map::new();
    structured.insert(
        "operation".to_string(),
        Value::String(operation.to_string()),
    );
    structured.insert("text".to_string(), Value::String(text.clone()));
    if let Some(m) = model.filter(|s| !s.is_empty()) {
        structured.insert("model".to_string(), Value::String(m.to_string()));
    }
    text_result(&text, false, Some(Value::Object(structured)))
}

/// Format OCR output matching `mcp_media/server.py:_ocr_document`.
pub fn format_ocr_output(
    operation: &str,
    text: &str,
    saved_paths: &[String],
    model: Option<&str>,
    warning: Option<&str>,
) -> Value {
    let mut structured = Map::new();
    structured.insert(
        "operation".to_string(),
        Value::String(operation.to_string()),
    );
    structured.insert("text".to_string(), Value::String(text.to_string()));
    structured.insert(
        "paths".to_string(),
        Value::Array(saved_paths.iter().cloned().map(Value::String).collect()),
    );
    structured.insert("saved_count".to_string(), json!(saved_paths.len()));
    if let Some(m) = model.filter(|s| !s.is_empty()) {
        structured.insert("model".to_string(), Value::String(m.to_string()));
    }
    if let Some(w) = warning.filter(|s| !s.is_empty()) {
        structured.insert("warning".to_string(), Value::String(w.to_string()));
    }

    let mut prefix_parts: Vec<String> = Vec::new();
    if let Some(w) = warning.filter(|s| !s.is_empty()) {
        prefix_parts.push(w.to_string());
    }
    if !saved_paths.is_empty() {
        prefix_parts.push(format!("Saved OCR output:\n{}", saved_paths.join("\n")));
    }

    let final_text = if prefix_parts.is_empty() {
        text.to_string()
    } else {
        prefix_parts.push(text.to_string());
        prefix_parts.join("\n\n")
    };

    text_result(&final_text, false, Some(Value::Object(structured)))
}

/// Format `web_search` / `search_docs` output matching `websearch_mcp_routes.py`.
pub fn format_websearch_output(
    provider: Option<&str>,
    query: &str,
    answer: Option<&str>,
    results: &[Value],
    digest: &str,
) -> Value {
    let structured = json!({
        "provider": provider,
        "query": query,
        "answer": answer,
        "results": results,
    });
    text_result(digest, false, Some(structured))
}

/// Format `web_fetch` output matching `websearch_mcp_routes.py`.
pub fn format_webfetch_output(
    url: &str,
    title: &str,
    media_type: &str,
    extractor: &str,
    truncated: bool,
    content: &str,
) -> Value {
    let text_out = format!("Title: {title}\nURL: {url}\n\n{content}");
    let structured = json!({
        "url": url,
        "title": title,
        "media_type": media_type,
        "extractor": extractor,
        "truncated": truncated,
        "content": content,
    });
    text_result(&text_out, false, Some(structured))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trailing_dot_save_to_treated_as_folder() {
        let cwd = Path::new("/work");
        let default_dir = Path::new("/out");
        let (folder, asked) = resolve_target(Some("foo."), default_dir, cwd);
        assert_eq!(folder, Path::new("/work/foo."));
        assert_eq!(asked, None);
    }
}

//! Media wire-payload translation, response normalization, and multipart encoding.
//!
//! 100% parity with:
//! - `core/openai_images.py`, `core/openai_speech.py`, `core/openai_transcriptions.py`, `core/openai_videos.py`
//! - `core/gemini_native_media.py`, `core/gemini_api/media.py`
//! - `core/mistral_media.py`, `core/openrouter_media.py`, `core/chatgpt_oauth_media.py`, `core/ocr_media.py`
//! - `core/media_outputs.py`, `core/media_store.py`
//! - `providers/media/multipart.py`, `providers/media/translation.py`, `providers/media/adapters.py`
//!
//! Note on Riva gRPC (`Q3`): NVIDIA NIM Riva gRPC streaming (`nim_riva_grpc`) remains
//! Python-side where `nvidia-riva-client` / protobuf gRPC streaming is required;
//! `build_request_body` computes exact `not_forwarded` fields and metadata without
//! altering rails, capability ladders, or non-gRPC adapters.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::alphabet::STANDARD as STANDARD_ALPHABET;
use base64::engine::general_purpose::STANDARD;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use rand::Rng as _;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::image::{
    parse_media_type, pcm_mime_type, pcm_seconds, pcm_to_wav, sniff_image_mime, wav_seconds,
    wav_to_pcm,
};
use crate::rails::{
    MEDIA_ENCODING_JSON, MEDIA_ENCODING_MULTIPART, MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_VARIATION, MEDIA_OPERATION_OCR, MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_TRANSLATE, MEDIA_OPERATION_VIDEO_CREATE, MEDIA_OPERATION_VIDEO_EDIT,
    MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE, MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
    MEDIA_SHAPE_GEMINI_NATIVE_OCR, MEDIA_SHAPE_GEMINI_PREDICT_IMAGE, MEDIA_SHAPE_GEMINI_TRANSCRIBE,
    MEDIA_SHAPE_GEMINI_TRANSLATE, MEDIA_SHAPE_GEMINI_TTS, MEDIA_SHAPE_GEMINI_VEO_LRO,
    MEDIA_SHAPE_MISTRAL_IMAGE_TOOL, MEDIA_SHAPE_MISTRAL_OCR, MEDIA_SHAPE_NIM_RIVA_GRPC,
    MEDIA_SHAPE_OPENAI_IMAGES, MEDIA_SHAPE_OPENAI_SPEECH, MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS,
    MEDIA_SHAPE_OPENAI_VIDEOS, MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE, MEDIA_SHAPE_VISION_OCR_CHAT,
    MISTRAL_IMAGE_TOOL_TYPE, MediaSurface,
};

pub const DEFAULT_OCR_PROMPT: &str = "Extract all text and structure from this document or image verbatim as Markdown. Return only the extracted content without commentary.";

pub const TRANSCRIBE_INSTRUCTION: &str = "Transcribe the speech in this audio exactly as spoken. Answer with the transcript only, with no introduction or commentary.";

pub const TRANSLATE_INSTRUCTION: &str = "Translate the speech in this audio accurately into English text. Answer with the English translation only, with no introduction or commentary.";

pub const CODEX_BASE_INSTRUCTIONS: &str = "You are Codex, a coding agent. Help the user understand, modify, test, and review code in their workspace. Follow the user's instructions, use tools when needed, and communicate concise progress and verification.";

pub const PREDICT_LONG_RUNNING_RESPONSE_TYPE: &str =
    "type.googleapis.com/google.ai.generativelanguage.v1beta.PredictLongRunningResponse";
pub const FAILED_JOB_CODE: i64 = 13;

pub const STATUS_QUEUED: &str = "queued";
pub const STATUS_IN_PROGRESS: &str = "in_progress";
pub const STATUS_COMPLETED: &str = "completed";
pub const STATUS_FAILED: &str = "failed";

pub const CHATGPT_OAUTH_IMAGE_TOOL_OPTIONS: &[&str] = &[
    "size",
    "quality",
    "background",
    "output_format",
    "moderation",
];

const MISTRAL_OCR_OPTIONAL_FIELDS: &[&str] = &[
    "pages",
    "include_image_base64",
    "image_limit",
    "image_min_size",
    "document_annotation_format",
    "bbox_annotation_format",
    "table_format",
    "extract_header",
    "extract_footer",
];

const ANSWER_FIELDS: &[&str] = &["size", "quality", "background", "output_format"];
const MISTRAL_FILE_KEYS: &[&str] = &["file_id", "fileId", "file", "id"];
const MISTRAL_INLINE_KEYS: &[&str] = &["b64_json", "b64", "image_base64", "base64"];
const MISTRAL_URL_KEYS: &[&str] = &["url", "image_url", "download_url"];

static DATA_URI_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?s)^\s*data:(?P<mime>[A-Za-z0-9.+/-]+)?(?:;[A-Za-z0-9.=+-]+)*;base64,(?P<data>.+)\s*$",
    )
    .expect("valid data uri regex")
});
static FILE_ID_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z0-9_-]{6,}$").expect("valid file id regex"));
static FILE_PATH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"/files/([A-Za-z0-9_-]{6,})(?:/content)?(?:[?#]|$|\s|"|')"#)
        .expect("valid file path regex")
});
static SIZE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$").expect("valid size regex"));
static ASPECT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)\s*$").expect("valid aspect regex")
});

// ---------------------------------------------------------------------------
// Base64 & Hashing Helpers
// ---------------------------------------------------------------------------

pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

pub fn extension_for(mime: Option<&str>) -> &'static str {
    let base = mime
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match base.as_str() {
        "image/png" => "png",
        "image/jpeg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "audio/mpeg" => "mp3",
        "audio/wav" | "audio/x-wav" | "audio/wave" => "wav",
        "audio/opus" => "opus",
        "audio/pcm" | "audio/l16" => "pcm",
        "audio/ogg" => "ogg",
        "audio/flac" => "flac",
        "audio/aac" => "aac",
        "video/mp4" => "mp4",
        "video/webm" => "webm",
        _ => "bin",
    }
}

pub fn media_file_path(root: &str, sha256: &str, mime: Option<&str>) -> String {
    let prefix = if sha256.len() >= 2 {
        &sha256[..2]
    } else {
        sha256
    };
    let ext = extension_for(mime);
    format!(
        "{}/{}/{}.{}",
        root.trim_end_matches(['/', '\\']),
        prefix,
        sha256,
        ext
    )
}

/// Lenient base64 decode matching Python's `base64.b64decode(data, validate=False)`.
pub fn decode_b64_lenient(raw: &str) -> Option<Vec<u8>> {
    static LENIENT_ENGINE: LazyLock<GeneralPurpose> = LazyLock::new(|| {
        GeneralPurpose::new(
            &STANDARD_ALPHABET,
            GeneralPurposeConfig::new()
                .with_decode_allow_trailing_bits(true)
                .with_decode_padding_mode(DecodePaddingMode::Indifferent),
        )
    });
    let filtered: String = raw
        .bytes()
        .filter(|b| b.is_ascii_alphanumeric() || *b == b'+' || *b == b'/')
        .map(|b| b as char)
        .collect();
    if filtered.is_empty() {
        return Some(Vec::new());
    }
    let rem = filtered.len() % 4;
    let usable_len = if rem == 1 {
        filtered.len() - 1
    } else {
        filtered.len()
    };
    LENIENT_ENGINE.decode(&filtered[..usable_len]).ok()
}

/// Strict base64 decode (ignoring whitespace) matching `base64.b64decode(cleaned, validate=True)`.
pub fn decode_b64_strict(raw: &str) -> Option<Vec<u8>> {
    let cleaned: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    if cleaned.is_empty() {
        return None;
    }
    let decoded = STANDARD.decode(cleaned.as_bytes()).ok()?;
    if decoded.is_empty() {
        return None;
    }
    Some(decoded)
}

pub fn clean_b64_strict(raw: &str) -> Option<String> {
    let cleaned: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    if cleaned.is_empty() {
        return None;
    }
    let decoded = STANDARD.decode(cleaned.as_bytes()).ok()?;
    if decoded.is_empty() {
        return None;
    }
    Some(cleaned)
}

pub fn encode_b64(bytes: &[u8]) -> String {
    STANDARD.encode(bytes)
}

// ---------------------------------------------------------------------------
// MediaOutputs & GeneratedMedia (`core/media_outputs.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeneratedMedia {
    pub sha256: String,
    pub mime: Option<String>,
    pub bytes_len: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_b64: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct MediaOutputs {
    pub count: usize,
    pub items: Vec<GeneratedMedia>,
    pub usage: Option<Map<String, Value>>,
    pub audio_seconds: Option<f64>,
    pub text: Option<String>,
    pub input_audio_seconds: Option<f64>,
    pub not_forwarded: Vec<String>,
    pub adaptations: Vec<String>,
    pub media_surface: Option<String>,
    pub media_surface_source: Option<String>,
    pub pages: Option<usize>,
    pub bytes_total: Option<usize>,
    pub first_sha: Option<String>,
}

impl MediaOutputs {
    fn finalize(mut self) -> Self {
        self.bytes_total = if self.items.is_empty() {
            None
        } else {
            Some(self.items.iter().map(|i| i.bytes_len).sum())
        };
        self.first_sha = self.items.first().map(|i| i.sha256.clone());
        self
    }
}

pub fn sse_error_frame(message: &str, error_type: &str) -> Vec<u8> {
    let payload = json!({
        "type": "error",
        "error": {
            "message": message,
            "type": error_type,
        }
    });
    format!("event: error\ndata: {}\n\n", payload).into_bytes()
}

// ---------------------------------------------------------------------------
// JSON Value Helpers
// ---------------------------------------------------------------------------

fn json_int(val: &Value) -> Option<i64> {
    match val {
        Value::Number(n) => n.as_i64(),
        _ => None,
    }
}

fn json_f64(val: &Value) -> Option<f64> {
    match val {
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

fn json_num_or_str(val: &Value) -> Option<f64> {
    match val {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
}

fn json_nonempty_str(val: &Value) -> Option<String> {
    val.as_str()
        .filter(|s| !s.trim().is_empty())
        .map(ToString::to_string)
}

fn pick<'a>(map: &'a Map<String, Value>, names: &[&str]) -> Option<&'a Value> {
    for name in names {
        if let Some(v) = map.get(*name) {
            return Some(v);
        }
    }
    None
}

fn base_content_type(ct: Option<&str>) -> Option<String> {
    let raw = ct?.trim();
    if raw.is_empty() {
        return None;
    }
    let head = raw.split(';').next()?.trim().to_ascii_lowercase();
    if head.is_empty() { None } else { Some(head) }
}

fn copy_usage_with_openai_aliases(raw: &Map<String, Value>) -> Map<String, Value> {
    let mut usage = raw.clone();
    for (src, dst) in [
        ("prompt_tokens", "input_tokens"),
        ("completion_tokens", "output_tokens"),
    ] {
        if let Some(v) = raw.get(src).and_then(json_int) {
            usage.entry(dst).or_insert_with(|| Value::from(v));
        }
    }
    usage
}

// ---------------------------------------------------------------------------
// OpenAI Images (`core/openai_images.py`)
// ---------------------------------------------------------------------------

fn decode_generated_image(item: &Value, include_data: bool) -> Option<GeneratedMedia> {
    let obj = item.as_object()?;
    let encoded = obj.get("b64_json").and_then(Value::as_str)?;
    if encoded.is_empty() {
        return None;
    }
    let data = decode_b64_lenient(encoded)?;
    Some(GeneratedMedia {
        sha256: sha256_hex(&data),
        mime: sniff_image_mime(&data).map(ToString::to_string),
        bytes_len: data.len(),
        data_b64: include_data.then(|| encode_b64(&data)),
    })
}

pub fn parse_images_response(body: &[u8]) -> MediaOutputs {
    let Ok(Value::Object(payload)) = serde_json::from_slice::<Value>(body) else {
        return MediaOutputs::default().finalize();
    };
    let usage = payload.get("usage").and_then(Value::as_object).cloned();
    let Some(items) = payload.get("data").and_then(Value::as_array) else {
        return MediaOutputs {
            usage,
            ..MediaOutputs::default()
        }
        .finalize();
    };
    let images: Vec<GeneratedMedia> = items
        .iter()
        .filter_map(|it| decode_generated_image(it, false))
        .collect();
    MediaOutputs {
        count: items.len(),
        items: images,
        usage,
        ..MediaOutputs::default()
    }
    .finalize()
}

pub fn url_only_images(body: &[u8]) -> Vec<(usize, String)> {
    let Ok(Value::Object(payload)) = serde_json::from_slice::<Value>(body) else {
        return Vec::new();
    };
    let Some(items) = payload.get("data").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            continue;
        };
        if obj
            .get("b64_json")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty())
        {
            continue;
        }
        if let Some(url) = obj
            .get("url")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            found.push((idx, url.to_string()));
        }
    }
    found
}

pub fn inline_image_urls(
    body: &[u8],
    fetched: &HashMap<usize, Vec<u8>>,
) -> Result<Vec<u8>, String> {
    let mut payload: Value =
        serde_json::from_slice(body).map_err(|e| format!("invalid JSON: {e}"))?;
    let items = payload
        .get_mut("data")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| "missing data array".to_string())?;
    for (pos, raw_bytes) in fetched {
        if let Some(slot) = items.get_mut(*pos)
            && let Some(obj) = slot.as_object_mut()
        {
            obj.remove("url");
            obj.insert("b64_json".to_string(), Value::String(encode_b64(raw_bytes)));
        }
    }
    serde_json::to_vec(&payload).map_err(|e| format!("serialize error: {e}"))
}

pub fn images_answer_events(body: &[u8], edit: bool) -> Option<Vec<u8>> {
    let Ok(Value::Object(payload)) = serde_json::from_slice::<Value>(body) else {
        return None;
    };
    let items = payload.get("data").and_then(Value::as_array)?;
    if items.is_empty() {
        return None;
    }
    let kind = if edit {
        "image_edit.completed"
    } else {
        "image_generation.completed"
    };
    let usage = payload.get("usage").and_then(Value::as_object);
    let created = payload.get("created").and_then(json_int);
    let mut out = Vec::new();
    for (pos, item) in items.iter().enumerate() {
        let obj = item.as_object()?;
        let mut event = Map::new();
        event.insert("type".to_string(), Value::String(kind.to_string()));
        for (k, v) in obj {
            if k != "type" {
                event.insert(k.clone(), v.clone());
            }
        }
        if let Some(c) = created {
            event.insert("created_at".to_string(), Value::from(c));
        }
        for field in ANSWER_FIELDS {
            if let Some(v) = payload.get(*field) {
                event.insert((*field).to_string(), v.clone());
            }
        }
        if let Some(u) = usage
            && pos + 1 == items.len()
        {
            event.insert("usage".to_string(), Value::Object(u.clone()));
        }
        let line = format!(
            "event: {kind}\ndata: {}\n\n",
            serde_json::to_string(&Value::Object(event)).ok()?
        );
        out.extend_from_slice(line.as_bytes());
    }
    Some(out)
}

pub fn parse_images_stream(frames: &[u8]) -> MediaOutputs {
    let text = String::from_utf8_lossy(frames);
    let mut images = Vec::new();
    let mut count = 0usize;
    let mut usage: Option<Map<String, Value>> = None;
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("data:") else {
            continue;
        };
        let Ok(Value::Object(event)) = serde_json::from_str::<Value>(rest.trim()) else {
            continue;
        };
        let kind = event.get("type").and_then(Value::as_str).unwrap_or("");
        if !kind.ends_with(".completed") {
            continue;
        }
        count += 1;
        if let Some(img) = decode_generated_image(&Value::Object(event.clone()), false) {
            images.push(img);
        }
        if let Some(u) = event.get("usage").and_then(Value::as_object) {
            usage = Some(u.clone());
        }
    }
    MediaOutputs {
        count,
        items: images,
        usage,
        ..MediaOutputs::default()
    }
    .finalize()
}

// ---------------------------------------------------------------------------
// OpenAI Speech (`core/openai_speech.py`)
// ---------------------------------------------------------------------------

fn is_wav_mime(mime: Option<&str>) -> bool {
    matches!(
        mime,
        Some("audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave")
    )
}

pub fn parse_speech_response(body: &[u8], content_type: Option<&str>) -> MediaOutputs {
    if body.is_empty() {
        return MediaOutputs::default().finalize();
    }
    let mime = base_content_type(content_type);
    let seconds = if is_wav_mime(mime.as_deref()) || body.starts_with(b"RIFF") {
        wav_seconds(body)
    } else {
        None
    };
    MediaOutputs {
        count: 1,
        items: vec![GeneratedMedia {
            sha256: sha256_hex(body),
            mime,
            bytes_len: body.len(),
            data_b64: None,
        }],
        audio_seconds: seconds,
        ..MediaOutputs::default()
    }
    .finalize()
}

pub fn speech_answer_events(body: &[u8], usage: Option<&Map<String, Value>>) -> Vec<u8> {
    let delta = json!({
        "type": "speech.audio.delta",
        "audio": encode_b64(body),
    });
    let mut done = Map::new();
    done.insert(
        "type".to_string(),
        Value::String("speech.audio.done".to_string()),
    );
    if let Some(u) = usage
        && !u.is_empty()
    {
        done.insert("usage".to_string(), Value::Object(u.clone()));
    }
    let mut out = Vec::new();
    out.extend_from_slice(format!("event: speech.audio.delta\ndata: {}\n\n", delta).as_bytes());
    out.extend_from_slice(
        format!(
            "event: speech.audio.done\ndata: {}\n\n",
            Value::Object(done)
        )
        .as_bytes(),
    );
    out
}

pub fn parse_speech_stream(frames: &[u8]) -> MediaOutputs {
    let text = String::from_utf8_lossy(frames);
    let mut usage: Option<Map<String, Value>> = None;
    let mut done = false;
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("data:") else {
            continue;
        };
        let Ok(Value::Object(event)) = serde_json::from_str::<Value>(rest.trim()) else {
            continue;
        };
        let kind = event.get("type").and_then(Value::as_str).unwrap_or("");
        if !kind.ends_with(".done") {
            continue;
        }
        done = true;
        if let Some(u) = event.get("usage").and_then(Value::as_object) {
            usage = Some(u.clone());
        }
    }
    MediaOutputs {
        count: usize::from(done),
        usage,
        ..MediaOutputs::default()
    }
    .finalize()
}

// ---------------------------------------------------------------------------
// OpenAI Transcriptions (`core/openai_transcriptions.py`)
// ---------------------------------------------------------------------------

fn transcription_seconds(
    payload: &Map<String, Value>,
    usage: Option<&Map<String, Value>>,
) -> Option<f64> {
    if let Some(u) = usage
        && u.get("type").and_then(Value::as_str) == Some("duration")
        && let Some(secs) = u.get("seconds").and_then(json_f64)
    {
        return Some(secs);
    }
    payload.get("duration").and_then(json_f64)
}

pub fn parse_transcription_response(body: &[u8], content_type: Option<&str>) -> MediaOutputs {
    let kind = base_content_type(content_type).unwrap_or_default();
    if (kind == "application/json" || body.starts_with(b"{"))
        && let Ok(Value::Object(payload)) = serde_json::from_slice::<Value>(body)
    {
        let usage = payload.get("usage").and_then(Value::as_object).cloned();
        let text = payload
            .get("text")
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let input_audio_seconds = transcription_seconds(&payload, usage.as_ref());
        return MediaOutputs {
            count: 1,
            usage,
            text,
            input_audio_seconds,
            ..MediaOutputs::default()
        }
        .finalize();
    }
    let text = std::str::from_utf8(body).ok().map(ToString::to_string);
    MediaOutputs {
        count: 1,
        text,
        ..MediaOutputs::default()
    }
    .finalize()
}

pub fn parse_transcription_stream(frames: &[u8]) -> MediaOutputs {
    let raw = String::from_utf8_lossy(frames);
    let mut text: Option<String> = None;
    let mut usage: Option<Map<String, Value>> = None;
    let mut deltas: Vec<String> = Vec::new();
    for line in raw.lines() {
        let Some(rest) = line.strip_prefix("data:") else {
            continue;
        };
        let Ok(Value::Object(event)) = serde_json::from_str::<Value>(rest.trim()) else {
            continue;
        };
        let kind = event.get("type").and_then(Value::as_str).unwrap_or("");
        if kind.ends_with(".delta")
            && let Some(delta) = event.get("delta").and_then(Value::as_str)
        {
            deltas.push(delta.to_string());
        }
        if kind.ends_with(".done") {
            if let Some(t) = event.get("text").and_then(Value::as_str) {
                text = Some(t.to_string());
            }
            if let Some(u) = event.get("usage").and_then(Value::as_object) {
                usage = Some(u.clone());
            }
        }
    }
    if text.is_none() && !deltas.is_empty() {
        text = Some(deltas.concat());
    }
    let empty_map = Map::new();
    let input_audio_seconds = transcription_seconds(&empty_map, usage.as_ref());
    MediaOutputs {
        count: usize::from(text.is_some()),
        usage,
        text,
        input_audio_seconds,
        ..MediaOutputs::default()
    }
    .finalize()
}

// ---------------------------------------------------------------------------
// OpenAI Videos (`core/openai_videos.py`)
// ---------------------------------------------------------------------------

pub fn normalise_status(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "pending" | "queued" | "submitted" => STATUS_QUEUED.to_string(),
        "processing" | "running" | "in_progress" => STATUS_IN_PROGRESS.to_string(),
        "completed" | "succeeded" | "success" => STATUS_COMPLETED.to_string(),
        "failed" | "error" | "cancelled" | "canceled" | "expired" => STATUS_FAILED.to_string(),
        _ => raw.to_string(),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpstreamJob {
    pub id: Option<String>,
    pub status_raw: Option<String>,
    pub status: Option<String>,
    pub progress: Option<i64>,
    pub seconds: Option<f64>,
    pub size: Option<String>,
    pub error_message: Option<String>,
    pub result_url: Option<String>,
    pub usage: Option<Map<String, Value>>,
    pub created_at: Option<i64>,
    pub completed_at: Option<i64>,
    pub expires_at: Option<i64>,
}

fn job_error_message(val: &Value) -> Option<String> {
    if let Some(s) = json_nonempty_str(val) {
        return Some(s);
    }
    let obj = val.as_object()?;
    if let Some(msg) = obj.get("message").and_then(json_nonempty_str) {
        return Some(msg);
    }
    obj.get("code").map(|code| match code {
        Value::String(s) => format!("error code {s}"),
        Value::Number(n) => format!("error code {n}"),
        other => format!("error code {other}"),
    })
}

fn job_result_url(data: &Map<String, Value>) -> Option<String> {
    if let Some(direct) = data.get("url").and_then(json_nonempty_str) {
        return Some(direct);
    }
    if let Some(video) = data.get("video").and_then(Value::as_object)
        && let Some(u) = video.get("url").and_then(json_nonempty_str)
    {
        return Some(u);
    }
    if let Some(urls) = data.get("unsigned_urls").and_then(Value::as_array) {
        for u in urls {
            if let Some(s) = json_nonempty_str(u) {
                return Some(s);
            }
        }
    }
    for holder in ["outputs", "content"] {
        if let Some(nested) = data.get(holder).and_then(Value::as_object)
            && let Some(u) = nested.get("video_url").and_then(json_nonempty_str)
        {
            return Some(u);
        }
    }
    if let Some(resp) = data.get("response").and_then(Value::as_object) {
        if let Some(gen_video) = resp
            .get("generateVideoResponse")
            .or_else(|| resp.get("generate_video_response"))
            .and_then(Value::as_object)
            && let Some(samples) = gen_video
                .get("generatedSamples")
                .or_else(|| gen_video.get("generated_samples"))
                .and_then(Value::as_array)
        {
            for sample in samples {
                if let Some(sv) = sample
                    .as_object()
                    .and_then(|s| s.get("video"))
                    .and_then(Value::as_object)
                    && let Some(uri) = sv
                        .get("uri")
                        .and_then(json_nonempty_str)
                        .or_else(|| sv.get("url").and_then(json_nonempty_str))
                {
                    return Some(uri);
                }
            }
        }
        if let Some(videos) = resp.get("videos").and_then(Value::as_array) {
            for entry in videos {
                if let Some(e) = entry.as_object()
                    && let Some(uri) = e
                        .get("uri")
                        .and_then(json_nonempty_str)
                        .or_else(|| e.get("gcsUri").and_then(json_nonempty_str))
                        .or_else(|| e.get("url").and_then(json_nonempty_str))
                {
                    return Some(uri);
                }
            }
        }
    }
    None
}

pub fn parse_job(body: &[u8]) -> Option<UpstreamJob> {
    let Value::Object(data) = serde_json::from_slice::<Value>(body).ok()? else {
        return None;
    };
    let mut status_raw = data.get("status").and_then(json_nonempty_str);
    let mut status = status_raw.as_deref().map(normalise_status);
    let mut progress_value = data.get("progress").and_then(json_num_or_str);
    if progress_value.is_none()
        && let Some(meta) = data.get("metadata").and_then(Value::as_object)
    {
        progress_value = meta.get("progress").and_then(json_num_or_str);
    }
    let error_message = data.get("error").and_then(job_error_message);
    if status.is_none()
        && let Some(done) = data.get("done").and_then(Value::as_bool)
    {
        if done {
            let has_err =
                data.get("error").is_some_and(|v| !v.is_null()) || error_message.is_some();
            if has_err {
                status_raw = Some("failed".to_string());
                status = Some(STATUS_FAILED.to_string());
            } else {
                status_raw = Some("completed".to_string());
                status = Some(STATUS_COMPLETED.to_string());
            }
        } else {
            status_raw = Some("in_progress".to_string());
            status = Some(STATUS_IN_PROGRESS.to_string());
        }
    }
    let mut progress = progress_value.map(|v| (v as i64).clamp(0, 100));
    if status.as_deref() == Some(STATUS_COMPLETED) {
        progress = Some(100);
    }
    let mut seconds = None;
    for key in ["seconds", "duration", "duration_seconds"] {
        if let Some(v) = data.get(key).and_then(json_num_or_str) {
            seconds = Some(v);
            break;
        }
    }
    let identifier = data
        .get("id")
        .and_then(json_nonempty_str)
        .or_else(|| data.get("name").and_then(json_nonempty_str))
        .map(|s| s.trim().to_string());

    let epoch = |key: &str| -> Option<i64> {
        match data.get(key) {
            Some(Value::Number(n)) => n.as_f64().map(|f| f as i64),
            _ => None,
        }
    };

    Some(UpstreamJob {
        id: identifier,
        status_raw,
        status,
        progress,
        seconds,
        size: data.get("size").and_then(json_nonempty_str),
        error_message,
        result_url: job_result_url(&data),
        usage: data.get("usage").and_then(Value::as_object).cloned(),
        created_at: epoch("created_at"),
        completed_at: epoch("completed_at"),
        expires_at: epoch("expires_at"),
    })
}

pub fn seconds_text(seconds: f64) -> String {
    if seconds.fract() == 0.0 && seconds.is_finite() {
        format!("{}", seconds as i64)
    } else {
        format!("{seconds}")
    }
}

pub fn video_object(job: &Map<String, Value>, upstream: Option<&UpstreamJob>) -> Value {
    let status = upstream
        .and_then(|u| u.status.clone())
        .or_else(|| job.get("status").and_then(json_nonempty_str))
        .unwrap_or_else(|| STATUS_QUEUED.to_string());
    let progress = upstream
        .and_then(|u| u.progress)
        .or_else(|| job.get("progress").and_then(json_int))
        .unwrap_or(if status == STATUS_COMPLETED { 100 } else { 0 });
    let model = job
        .get("requested_model")
        .and_then(json_nonempty_str)
        .unwrap_or_else(|| {
            let prov = job.get("provider").and_then(Value::as_str).unwrap_or("");
            let mdl = job.get("model").and_then(Value::as_str).unwrap_or("");
            format!("{prov}/{mdl}")
        });
    let mut video = Map::new();
    video.insert(
        "id".to_string(),
        job.get("job_id").cloned().unwrap_or(Value::Null),
    );
    video.insert("object".to_string(), Value::String("video".to_string()));
    video.insert("model".to_string(), Value::String(model));
    video.insert("status".to_string(), Value::String(status.clone()));
    video.insert("progress".to_string(), Value::from(progress));
    video.insert(
        "created_at".to_string(),
        Value::from(job.get("created_at").and_then(json_f64).unwrap_or(0.0) as i64),
    );
    let completed_at = upstream
        .and_then(|u| u.completed_at)
        .or_else(|| job.get("completed_at").and_then(json_f64).map(|f| f as i64));
    if let Some(c) = completed_at {
        video.insert("completed_at".to_string(), Value::from(c));
    }
    if let Some(exp) = upstream.and_then(|u| u.expires_at) {
        video.insert("expires_at".to_string(), Value::from(exp));
    }
    let seconds = upstream
        .and_then(|u| u.seconds)
        .or_else(|| job.get("seconds").and_then(json_f64));
    if let Some(secs) = seconds {
        video.insert("seconds".to_string(), Value::String(seconds_text(secs)));
    }
    let size = upstream
        .and_then(|u| u.size.clone())
        .or_else(|| job.get("size").and_then(json_nonempty_str));
    if let Some(sz) = size {
        video.insert("size".to_string(), Value::String(sz));
    }
    if let Some(prompt) = job.get("prompt").and_then(json_nonempty_str) {
        video.insert("prompt".to_string(), Value::String(prompt));
    }
    if status == STATUS_FAILED {
        let message = upstream
            .and_then(|u| u.error_message.clone())
            .or_else(|| job.get("error").and_then(json_nonempty_str));
        let raw = upstream
            .and_then(|u| u.status_raw.clone())
            .or_else(|| job.get("status_raw").and_then(json_nonempty_str))
            .unwrap_or_else(|| STATUS_FAILED.to_string());
        video.insert(
            "error".to_string(),
            json!({
                "code": raw,
                "message": message.unwrap_or_else(|| format!("The provider reported the video as {raw}.")),
            }),
        );
    } else {
        video.insert("error".to_string(), Value::Null);
    }
    Value::Object(video)
}

// ---------------------------------------------------------------------------
// Gemini Native Media (`core/gemini_native_media.py`, `core/gemini_api/media.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeminiMediaAnswer {
    pub body_b64: Option<String>,
    pub body_json: Option<Value>,
    pub body_text: Option<String>,
    pub content_type: String,
    pub usage: Option<Map<String, Value>>,
    pub audio_seconds: Option<f64>,
    pub text: Option<String>,
}

pub fn transcribe_instruction(language: Option<&str>) -> String {
    match language.map(str::trim).filter(|s| !s.is_empty()) {
        Some(lang) => format!("{TRANSCRIBE_INSTRUCTION} The speech is in {lang}."),
        None => TRANSCRIBE_INSTRUCTION.to_string(),
    }
}

pub fn speech_request(text: &str, voice: Option<&str>) -> Value {
    let mut generation = Map::new();
    generation.insert("responseModalities".to_string(), json!(["AUDIO"]));
    if let Some(v) = voice {
        generation.insert(
            "speechConfig".to_string(),
            json!({
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": v,
                    }
                }
            }),
        );
    }
    json!({
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": generation,
    })
}

pub fn transcribe_request(instruction: &str, mime_type: &str, audio: &[u8]) -> Value {
    json!({
        "contents": [{
            "parts": [
                {"text": instruction},
                {
                    "inlineData": {
                        "mimeType": mime_type,
                        "data": encode_b64(audio),
                    }
                }
            ]
        }]
    })
}

pub fn translate_request(mime_type: &str, audio: &[u8]) -> Value {
    transcribe_request(TRANSLATE_INSTRUCTION, mime_type, audio)
}

pub fn image_generate_request(
    prompt: &str,
    aspect_ratio: Option<&str>,
    image_size: Option<&str>,
    input_images: &[(&str, &[u8])],
) -> Value {
    let mut parts = vec![json!({"text": prompt})];
    for (mime, bytes) in input_images {
        let effective_mime = if mime.is_empty() { "image/png" } else { mime };
        parts.push(json!({
            "inlineData": {
                "mimeType": effective_mime,
                "data": encode_b64(bytes),
            }
        }));
    }
    let mut generation = Map::new();
    generation.insert("responseModalities".to_string(), json!(["IMAGE"]));
    let mut image_config = Map::new();
    if let Some(ar) = aspect_ratio.map(str::trim).filter(|s| !s.is_empty()) {
        image_config.insert("aspectRatio".to_string(), Value::String(ar.to_string()));
    }
    if let Some(sz) = image_size.map(str::trim).filter(|s| !s.is_empty()) {
        image_config.insert("imageSize".to_string(), Value::String(sz.to_string()));
    }
    if !image_config.is_empty() {
        generation.insert("imageConfig".to_string(), Value::Object(image_config));
    }
    json!({
        "contents": [{"parts": parts}],
        "generationConfig": generation,
    })
}

pub fn image_predict_request(prompt: &str, n: Option<i64>, aspect_ratio: Option<&str>) -> Value {
    let mut body = Map::new();
    body.insert("instances".to_string(), json!([{"prompt": prompt}]));
    let mut params = Map::new();
    if let Some(count) = n.filter(|c| *c > 0) {
        params.insert("sampleCount".to_string(), Value::from(count));
    }
    if let Some(ar) = aspect_ratio.map(str::trim).filter(|s| !s.is_empty()) {
        params.insert("aspectRatio".to_string(), Value::String(ar.to_string()));
    }
    if !params.is_empty() {
        body.insert("parameters".to_string(), Value::Object(params));
    }
    Value::Object(body)
}

pub fn veo_lro_request(
    prompt: &str,
    params: Option<&Map<String, Value>>,
    input_image: Option<(&str, &[u8])>,
) -> Value {
    let mut instance = Map::new();
    instance.insert("prompt".to_string(), Value::String(prompt.to_string()));
    if let Some((mime, bytes)) = input_image {
        let effective_mime = if mime.is_empty() { "image/png" } else { mime };
        instance.insert(
            "image".to_string(),
            json!({
                "bytesBase64Encoded": encode_b64(bytes),
                "mimeType": effective_mime,
            }),
        );
    }
    let mut body = Map::new();
    body.insert("instances".to_string(), json!([Value::Object(instance)]));
    if let Some(p) = params
        && !p.is_empty()
    {
        body.insert("parameters".to_string(), Value::Object(p.clone()));
    }
    Value::Object(body)
}

pub fn gemini_token_usage(payload: &Map<String, Value>) -> Option<Map<String, Value>> {
    let metadata =
        pick(payload, &["usageMetadata", "usage_metadata"]).and_then(Value::as_object)?;
    let prompt = pick(metadata, &["promptTokenCount", "prompt_token_count"]).and_then(json_int);
    let output = pick(
        metadata,
        &["candidatesTokenCount", "candidates_token_count"],
    )
    .and_then(json_int);
    let mut total = pick(metadata, &["totalTokenCount", "total_token_count"]).and_then(json_int);
    if total.is_none()
        && let (Some(p), Some(o)) = (prompt, output)
    {
        total = Some(p + o);
    }
    if prompt.is_none() && output.is_none() && total.is_none() {
        return None;
    }
    let mut usage = Map::new();
    usage.insert("type".to_string(), Value::String("tokens".to_string()));
    if let Some(p) = prompt {
        usage.insert("input_tokens".to_string(), Value::from(p));
    }
    if let Some(o) = output {
        usage.insert("output_tokens".to_string(), Value::from(o));
    }
    if let Some(t) = total {
        usage.insert("total_tokens".to_string(), Value::from(t));
    }
    Some(usage)
}

fn gemini_modality_audio_tokens(metadata: &Map<String, Value>, names: &[&str]) -> Option<i64> {
    let details = pick(metadata, names).and_then(Value::as_array)?;
    let mut found: Option<i64> = None;
    for item in details {
        let Some(entry) = item.as_object() else {
            continue;
        };
        let modality = entry
            .get("modality")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_uppercase();
        if modality != "AUDIO" {
            continue;
        }
        if let Some(count) = pick(entry, &["tokenCount", "token_count"]).and_then(json_int) {
            found = Some(found.unwrap_or(0) + count);
        }
    }
    found
}

pub fn gemini_measured_usage(payload: &Map<String, Value>) -> Option<Map<String, Value>> {
    let mut usage = gemini_token_usage(payload)?;
    let metadata =
        pick(payload, &["usageMetadata", "usage_metadata"]).and_then(Value::as_object)?;
    if let Some(audio_in) =
        gemini_modality_audio_tokens(metadata, &["promptTokensDetails", "prompt_tokens_details"])
    {
        usage.insert(
            "input_token_details".to_string(),
            json!({"audio_tokens": audio_in}),
        );
    }
    if let Some(audio_out) = gemini_modality_audio_tokens(
        metadata,
        &["candidatesTokensDetails", "candidates_tokens_details"],
    ) {
        usage.insert(
            "output_token_details".to_string(),
            json!({"audio_tokens": audio_out}),
        );
    }
    Some(usage)
}

fn gemini_parts(payload: &Map<String, Value>) -> Vec<Map<String, Value>> {
    let Some(candidates) = payload.get("candidates").and_then(Value::as_array) else {
        return Vec::new();
    };
    let Some(first) = candidates.first().and_then(Value::as_object) else {
        return Vec::new();
    };
    let Some(parts) = first
        .get("content")
        .and_then(Value::as_object)
        .and_then(|c| c.get("parts"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    parts
        .iter()
        .filter_map(|p| p.as_object().cloned())
        .collect()
}

pub fn gemini_speech_answer(raw: &[u8], named: Option<&str>) -> Result<GeminiMediaAnswer, String> {
    let Ok(Value::Object(payload)) = serde_json::from_slice::<Value>(raw) else {
        return Err("with a body that is not a JSON object".to_string());
    };
    let usage = gemini_measured_usage(&payload);
    let parts = gemini_parts(&payload);
    let mut found_audio: Option<(Vec<u8>, String)> = None;
    for part in &parts {
        let Some(inline) = pick(part, &["inlineData", "inline_data"]).and_then(Value::as_object)
        else {
            continue;
        };
        let Some(mime) = pick(inline, &["mimeType", "mime_type"]).and_then(Value::as_str) else {
            continue;
        };
        if !mime.trim().to_ascii_lowercase().starts_with("audio/") {
            continue;
        }
        let Some(data_str) = inline.get("data").and_then(Value::as_str) else {
            continue;
        };
        if data_str.is_empty() {
            continue;
        }
        if let Some(decoded) = decode_b64_lenient(data_str)
            && !decoded.is_empty()
        {
            found_audio = Some((decoded, mime.trim().to_string()));
            break;
        }
    }
    let Some((data, mime)) = found_audio else {
        return Err("without audio".to_string());
    };
    let (base, params) = parse_media_type(&mime);
    let is_pcm = matches!(base.as_str(), "audio/l16" | "audio/pcm");
    let is_wav = matches!(
        base.as_str(),
        "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave"
    ) || data.starts_with(b"RIFF");
    let rate = params
        .get("rate")
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|r| *r > 0);
    let channels = params
        .get("channels")
        .and_then(|s| s.parse::<u16>().ok())
        .filter(|c| *c > 0)
        .unwrap_or(1);
    let seconds = if is_pcm {
        rate.map(|r| pcm_seconds(data.len(), r, channels))
    } else {
        None
    };

    if named == Some("wav") {
        if is_wav {
            return Ok(GeminiMediaAnswer {
                body_b64: Some(encode_b64(&data)),
                body_json: None,
                body_text: None,
                content_type: "audio/wav".to_string(),
                usage,
                audio_seconds: None,
                text: None,
            });
        }
        if !is_pcm {
            return Err(format!("with {base} audio, not the wav asked for"));
        }
        let Some(r) = rate else {
            return Err("raw PCM without its sample rate; it cannot be framed as wav".to_string());
        };
        let framed = pcm_to_wav(&data, r, channels);
        return Ok(GeminiMediaAnswer {
            body_b64: Some(encode_b64(&framed)),
            body_json: None,
            body_text: None,
            content_type: "audio/wav".to_string(),
            usage,
            audio_seconds: None,
            text: None,
        });
    }
    if named == Some("pcm") {
        if is_pcm {
            return Ok(GeminiMediaAnswer {
                body_b64: Some(encode_b64(&data)),
                body_json: None,
                body_text: None,
                content_type: mime,
                usage,
                audio_seconds: seconds,
                text: None,
            });
        }
        if !is_wav {
            return Err(format!("with {base} audio, not the pcm asked for"));
        }
        let (samples, wav_rate, wav_channels) = wav_to_pcm(&data)?;
        let secs = pcm_seconds(samples.len(), wav_rate, wav_channels);
        return Ok(GeminiMediaAnswer {
            body_b64: Some(encode_b64(&samples)),
            body_json: None,
            body_text: None,
            content_type: pcm_mime_type(wav_rate, wav_channels),
            usage,
            audio_seconds: Some(secs),
            text: None,
        });
    }
    Ok(GeminiMediaAnswer {
        body_b64: Some(encode_b64(&data)),
        body_json: None,
        body_text: None,
        content_type: mime,
        usage,
        audio_seconds: seconds,
        text: None,
    })
}

pub fn gemini_transcript_answer(
    raw: &[u8],
    named: Option<&str>,
) -> Result<GeminiMediaAnswer, String> {
    let Ok(Value::Object(payload)) = serde_json::from_slice::<Value>(raw) else {
        return Err("with a body that is not a JSON object".to_string());
    };
    let usage = gemini_token_usage(&payload);
    let measured = gemini_measured_usage(&payload);
    let texts: Vec<String> = gemini_parts(&payload)
        .into_iter()
        .filter(|part| {
            !part
                .get("thought")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        })
        .filter_map(|part| {
            part.get("text")
                .and_then(Value::as_str)
                .map(ToString::to_string)
        })
        .collect();
    if texts.is_empty() {
        return Err("without a transcript".to_string());
    }
    let joined = texts.concat();
    if named == Some("text") {
        return Ok(GeminiMediaAnswer {
            body_b64: None,
            body_json: None,
            body_text: Some(joined),
            content_type: "text/plain; charset=utf-8".to_string(),
            usage: measured,
            audio_seconds: None,
            text: None,
        });
    }
    let mut answer = Map::new();
    answer.insert("text".to_string(), Value::String(joined));
    if let Some(u) = usage {
        answer.insert("usage".to_string(), Value::Object(u));
    }
    Ok(GeminiMediaAnswer {
        body_b64: None,
        body_json: Some(Value::Object(answer)),
        body_text: None,
        content_type: "application/json".to_string(),
        usage: measured,
        audio_seconds: None,
        text: None,
    })
}

pub fn gemini_generate_content_image_answer(
    raw: &[u8],
    created: Option<i64>,
) -> Result<GeminiMediaAnswer, String> {
    let Ok(Value::Object(payload)) = serde_json::from_slice::<Value>(raw) else {
        return Err("with a body that is not a JSON object".to_string());
    };
    let parts = gemini_parts(&payload);
    let mut images: Vec<String> = Vec::new();
    for part in &parts {
        if part
            .get("thought")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            continue;
        }
        let Some(inline) = pick(part, &["inlineData", "inline_data"]).and_then(Value::as_object)
        else {
            continue;
        };
        if let Some(mime) = pick(inline, &["mimeType", "mime_type"]).and_then(Value::as_str)
            && !mime.trim().is_empty()
            && !mime.trim().to_ascii_lowercase().starts_with("image/")
        {
            continue;
        }
        let Some(data) = inline.get("data").and_then(Value::as_str) else {
            continue;
        };
        let trimmed = data.trim();
        if trimmed.is_empty() {
            continue;
        }
        if decode_b64_lenient(trimmed).is_some_and(|d| !d.is_empty()) {
            images.push(trimmed.to_string());
        }
    }
    if images.is_empty() {
        return Err("without an image".to_string());
    }
    let texts: Vec<String> = parts
        .iter()
        .filter(|p| !p.get("thought").and_then(Value::as_bool).unwrap_or(false))
        .filter_map(|p| {
            p.get("text")
                .and_then(Value::as_str)
                .map(ToString::to_string)
        })
        .collect();
    let prose = texts.concat();
    let prose_trimmed = prose.trim().to_string();
    let mut out = Map::new();
    out.insert("created".to_string(), Value::from(created.unwrap_or(0)));
    out.insert(
        "data".to_string(),
        Value::Array(
            images
                .into_iter()
                .map(|b64| json!({"b64_json": b64}))
                .collect(),
        ),
    );
    if let Some(usage) = gemini_token_usage(&payload) {
        out.insert("usage".to_string(), Value::Object(usage));
    }
    Ok(GeminiMediaAnswer {
        body_b64: None,
        body_json: Some(Value::Object(out)),
        body_text: None,
        content_type: "application/json".to_string(),
        usage: gemini_measured_usage(&payload),
        audio_seconds: None,
        text: (!prose_trimmed.is_empty()).then_some(prose_trimmed),
    })
}

pub fn gemini_predict_image_answer(
    raw: &[u8],
    created: Option<i64>,
) -> Result<GeminiMediaAnswer, String> {
    let Ok(Value::Object(payload)) = serde_json::from_slice::<Value>(raw) else {
        return Err("with a body that is not a JSON object".to_string());
    };
    let Some(predictions) = payload.get("predictions").and_then(Value::as_array) else {
        return Err("without predictions".to_string());
    };
    let mut items = Vec::new();
    for entry in predictions {
        let Some(obj) = entry.as_object() else {
            continue;
        };
        let Some(encoded) = pick(
            obj,
            &["bytesBase64Encoded", "bytes_base64_encoded", "b64_json"],
        )
        .and_then(Value::as_str) else {
            continue;
        };
        let trimmed = encoded.trim();
        if trimmed.is_empty() {
            continue;
        }
        if decode_b64_lenient(trimmed).is_some_and(|d| !d.is_empty()) {
            items.push(json!({"b64_json": trimmed}));
        }
    }
    if items.is_empty() {
        return Err("without an image".to_string());
    }
    let mut out = Map::new();
    out.insert("created".to_string(), Value::from(created.unwrap_or(0)));
    out.insert("data".to_string(), Value::Array(items));
    if let Some(usage) = gemini_token_usage(&payload) {
        out.insert("usage".to_string(), Value::Object(usage));
    }
    Ok(GeminiMediaAnswer {
        body_b64: None,
        body_json: Some(Value::Object(out)),
        body_text: None,
        content_type: "application/json".to_string(),
        usage: gemini_measured_usage(&payload),
        audio_seconds: None,
        text: None,
    })
}

pub fn parse_gemini_image_answer(
    raw: &[u8],
    shape: &str,
    created: Option<i64>,
) -> Result<GeminiMediaAnswer, String> {
    if shape.to_ascii_lowercase().contains("predict") {
        gemini_predict_image_answer(raw, created)
    } else {
        gemini_generate_content_image_answer(raw, created)
    }
}

pub fn gemini_operation_name(job_id: &str) -> String {
    format!("operations/{job_id}")
}

pub fn file_id_for_job(job_id: &str) -> String {
    job_id.replace('_', "")
}

pub fn job_id_for_file(file_ref: &str) -> Option<String> {
    let tail = file_ref.rsplit("files/").next()?;
    let (name, method) = tail.split_once(':')?;
    if method != "download" {
        return None;
    }
    if name.starts_with("video_")
        && name.len() == 38
        && name[6..]
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    {
        return Some(name.to_string());
    }
    if name.starts_with("video")
        && name.len() == 37
        && name[5..]
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
    {
        return Some(format!("video_{}", &name[5..]));
    }
    None
}

pub fn gemini_operation(job: &Map<String, Value>, download_uri: &str) -> Value {
    let job_id = job.get("job_id").and_then(Value::as_str).unwrap_or("");
    let name = gemini_operation_name(job_id);
    let status = job.get("status").and_then(Value::as_str);
    if status == Some(STATUS_COMPLETED) {
        return json!({
            "name": name,
            "done": true,
            "response": {
                "@type": PREDICT_LONG_RUNNING_RESPONSE_TYPE,
                "generateVideoResponse": {
                    "generatedSamples": [{"video": {"uri": download_uri}}]
                }
            }
        });
    }
    if status == Some(STATUS_FAILED) {
        let msg = job
            .get("error")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("The video job failed.");
        return json!({
            "name": name,
            "done": true,
            "error": {
                "code": FAILED_JOB_CODE,
                "message": msg,
            }
        });
    }
    let mut metadata = Map::new();
    if let Some(p) = job.get("progress").and_then(json_int) {
        metadata.insert("progress".to_string(), Value::from(p));
    }
    json!({
        "name": name,
        "done": false,
        "metadata": metadata,
    })
}

// ---------------------------------------------------------------------------
// Mistral Media (`core/mistral_media.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MistralImageAnswer {
    pub file_id: Option<String>,
    pub inline_bytes_b64: Option<String>,
    pub url: Option<String>,
    pub text: Option<String>,
    pub usage: Option<Map<String, Value>>,
    pub created: Option<i64>,
}

pub fn mistral_image_tool_request(prompt: &str, model: &str, tool_type: &str) -> Value {
    json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "tools": [{"type": tool_type}],
        "stream": false,
    })
}

fn mistral_file_path_in(text: &str) -> Option<String> {
    FILE_PATH_RE
        .captures(text)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
}

fn mistral_bare_id(text: &str) -> Option<String> {
    let stripped = text.trim().trim_matches(|c| c == '"' || c == '\'');
    FILE_ID_RE.is_match(stripped).then(|| stripped.to_string())
}

fn mistral_file_id_in(value: &Value) -> Option<String> {
    if let Some(s) = value.as_str() {
        let stripped = s.trim();
        if stripped.is_empty() {
            return None;
        }
        if stripped.starts_with('{') || stripped.starts_with('[') {
            if let Ok(parsed) = serde_json::from_str::<Value>(stripped) {
                return mistral_file_id_in(&parsed);
            }
            return mistral_file_path_in(stripped);
        }
        return mistral_file_path_in(stripped).or_else(|| mistral_bare_id(stripped));
    }
    let obj = value.as_object()?;
    for key in MISTRAL_FILE_KEYS {
        if let Some(named) = obj
            .get(*key)
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            return mistral_file_path_in(named).or_else(|| mistral_bare_id(named));
        }
    }
    for item in obj.values() {
        if item.is_object() {
            if let Some(nested) = mistral_file_id_in(item) {
                return Some(nested);
            }
        } else if let Some(s) = item.as_str()
            && let Some(path) = mistral_file_path_in(s)
        {
            return Some(path);
        }
    }
    None
}

fn mistral_first_inline(candidates: &[Option<&Value>]) -> Option<Vec<u8>> {
    for candidate in candidates.iter().flatten() {
        let Some(obj) = candidate.as_object() else {
            continue;
        };
        for key in MISTRAL_INLINE_KEYS {
            if let Some(raw) = obj.get(*key).and_then(Value::as_str)
                && !raw.is_empty()
                && let Some(decoded) = decode_b64_lenient(raw)
                && !decoded.is_empty()
            {
                return Some(decoded);
            }
        }
    }
    None
}

fn mistral_first_url(candidates: &[Option<&Value>]) -> Option<String> {
    for candidate in candidates.iter().flatten() {
        let Some(obj) = candidate.as_object() else {
            continue;
        };
        for key in MISTRAL_URL_KEYS {
            if let Some(val) = obj.get(*key).and_then(Value::as_str)
                && (val.starts_with("http://") || val.starts_with("https://"))
            {
                return Some(val.to_string());
            }
        }
    }
    None
}

fn chat_prose_of(content: Option<&Value>) -> String {
    let Some(val) = content else {
        return String::new();
    };
    if let Some(s) = val.as_str() {
        return s.to_string();
    }
    let Some(arr) = val.as_array() else {
        return String::new();
    };
    let mut parts = Vec::new();
    for item in arr {
        if let Some(t) = item
            .as_object()
            .and_then(|o| o.get("text"))
            .and_then(Value::as_str)
            && !t.is_empty()
        {
            parts.push(t);
        }
    }
    parts.concat()
}

pub fn parse_mistral_image_tool_answer(raw: &[u8]) -> Result<MistralImageAnswer, String> {
    let Ok(Value::Object(payload)) = serde_json::from_slice::<Value>(raw) else {
        return Err("with a body that is not a JSON object".to_string());
    };
    let message_val = payload
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(Value::as_object)
        .and_then(|c| c.get("message"));
    let empty_obj = Value::Object(Map::new());
    let message_obj = message_val
        .and_then(Value::as_object)
        .unwrap_or_else(|| empty_obj.as_object().expect("empty map"));
    let msg_as_val = Value::Object(message_obj.clone());

    let calls: Vec<&Map<String, Value>> = message_obj
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_object).collect())
        .unwrap_or_default();
    let call_vals: Vec<Value> = calls.iter().map(|c| Value::Object((*c).clone())).collect();
    let content = message_obj.get("content");

    let mut candidate_refs: Vec<Option<&Value>> = vec![Some(&msg_as_val), content];
    for cv in &call_vals {
        candidate_refs.push(Some(cv));
    }
    let mut inline = mistral_first_inline(&candidate_refs);
    if inline.is_none() {
        for call in &calls {
            let args = call
                .get("function")
                .and_then(Value::as_object)
                .and_then(|f| f.get("arguments"));
            if let Some(arg_val) = args {
                if arg_val.is_object() {
                    inline = mistral_first_inline(&[Some(arg_val)]);
                } else if let Some(s) = arg_val.as_str()
                    && s.trim().starts_with('{')
                    && let Ok(parsed) = serde_json::from_str::<Value>(s.trim())
                {
                    inline = mistral_first_inline(&[Some(&parsed)]);
                }
                if inline.is_some() {
                    break;
                }
            }
        }
    }
    let url = mistral_first_url(&candidate_refs);

    let mut file_id: Option<String> = None;
    for call in &calls {
        if let Some(args) = call
            .get("function")
            .and_then(Value::as_object)
            .and_then(|f| f.get("arguments"))
            && let Some(fid) = mistral_file_id_in(args)
        {
            file_id = Some(fid);
            break;
        }
    }
    if file_id.is_none() {
        for key in MISTRAL_FILE_KEYS {
            if let Some(named) = message_obj
                .get(*key)
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                && let Some(fid) = mistral_file_path_in(named).or_else(|| mistral_bare_id(named))
            {
                file_id = Some(fid);
                break;
            }
        }
    }
    if file_id.is_none()
        && let Some(cstr) = content.and_then(Value::as_str)
    {
        file_id = mistral_file_path_in(cstr);
    }

    let prose = chat_prose_of(content);
    let text = (!prose.trim().is_empty()).then(|| prose.trim().to_string());
    if inline.is_none() && file_id.is_none() && url.is_none() {
        return Err("without an image".to_string());
    }
    let usage = payload
        .get("usage")
        .and_then(Value::as_object)
        .map(copy_usage_with_openai_aliases);
    let created = payload.get("created").and_then(json_int);

    Ok(MistralImageAnswer {
        file_id,
        inline_bytes_b64: inline.as_deref().map(encode_b64),
        url,
        text,
        usage,
        created,
    })
}

pub fn mistral_images_answer(created: i64, data: &[u8], url: Option<&str>) -> Value {
    let item = if !data.is_empty() {
        json!({"b64_json": encode_b64(data)})
    } else {
        json!({"url": url.unwrap_or("")})
    };
    json!({"created": created, "data": [item]})
}

// ---------------------------------------------------------------------------
// OpenRouter Media (`core/openrouter_media.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenRouterImageAnswer {
    pub body_json: Value,
    pub content_type: String,
    pub usage: Option<Map<String, Value>>,
    pub text: Option<String>,
}

pub fn openrouter_chat_image_request(
    prompt: &str,
    model: &str,
    image_data_uris: &[String],
    aspect_ratio: Option<&str>,
    image_size: Option<&str>,
) -> Value {
    let content = if image_data_uris.is_empty() {
        Value::String(prompt.to_string())
    } else {
        let mut arr = vec![json!({"type": "text", "text": prompt})];
        for uri in image_data_uris {
            arr.push(json!({"type": "image_url", "image_url": {"url": uri}}));
        }
        Value::Array(arr)
    };
    let mut payload = Map::new();
    payload.insert("model".to_string(), Value::String(model.to_string()));
    payload.insert(
        "messages".to_string(),
        json!([{"role": "user", "content": content}]),
    );
    payload.insert("modalities".to_string(), json!(["image", "text"]));
    payload.insert("stream".to_string(), Value::Bool(false));
    let mut image_config = Map::new();
    if let Some(ar) = aspect_ratio.map(str::trim).filter(|s| !s.is_empty()) {
        image_config.insert("aspect_ratio".to_string(), Value::String(ar.to_string()));
    }
    if let Some(sz) = image_size.map(str::trim).filter(|s| !s.is_empty()) {
        image_config.insert("image_size".to_string(), Value::String(sz.to_string()));
    }
    if !image_config.is_empty() {
        payload.insert("image_config".to_string(), Value::Object(image_config));
    }
    Value::Object(payload)
}

fn openrouter_b64_item(raw: &str) -> Option<Value> {
    let cleaned: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    if cleaned.is_empty() {
        return None;
    }
    let decoded = decode_b64_lenient(&cleaned)?;
    if decoded.is_empty() {
        return None;
    }
    Some(json!({"b64_json": cleaned}))
}

fn openrouter_item_from_ref(value: &Value) -> Option<Value> {
    if let Some(s) = value.as_str() {
        let stripped = s.trim();
        if stripped.is_empty() {
            return None;
        }
        if let Some(caps) = DATA_URI_RE.captures(stripped) {
            return caps
                .name("data")
                .and_then(|m| openrouter_b64_item(m.as_str()));
        }
        if stripped.starts_with("https://") || stripped.starts_with("http://") {
            return Some(json!({"url": stripped}));
        }
        if let Some(item) = openrouter_b64_item(stripped)
            && let Some(b64) = item.get("b64_json").and_then(Value::as_str)
            && let Some(raw) = decode_b64_lenient(b64)
            && sniff_image_mime(&raw).is_some()
        {
            return Some(item);
        }
        return None;
    }
    let entry = value.as_object()?;
    for key in ["b64_json", "b64", "image_base64", "base64", "data"] {
        if let Some(val) = entry
            .get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            && let Some(item) = openrouter_b64_item(val)
        {
            return Some(item);
        }
    }
    if let Some(img_url) = entry.get("image_url") {
        if img_url.is_string() {
            return openrouter_item_from_ref(img_url);
        }
        if let Some(obj) = img_url.as_object()
            && let Some(u) = obj.get("url").filter(|v| v.is_string())
        {
            return openrouter_item_from_ref(u);
        }
    }
    if let Some(u) = entry.get("url").filter(|v| v.is_string()) {
        return openrouter_item_from_ref(u);
    }
    None
}

pub fn parse_openrouter_image_answer(
    raw: &[u8],
    created: Option<i64>,
) -> Result<OpenRouterImageAnswer, String> {
    let Ok(Value::Object(payload)) = serde_json::from_slice::<Value>(raw) else {
        return Err("with a body that is not a JSON object".to_string());
    };
    let empty_map = Map::new();
    let message = payload
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(Value::as_object)
        .and_then(|c| c.get("message"))
        .and_then(Value::as_object)
        .unwrap_or(&empty_map);

    let mut items = Vec::new();
    if let Some(raw_images) = message.get("images").and_then(Value::as_array) {
        for entry in raw_images {
            if let Some(item) = openrouter_item_from_ref(entry) {
                items.push(item);
            }
        }
    }
    let content = message.get("content");
    if items.is_empty()
        && let Some(parts) = content.and_then(Value::as_array)
    {
        for part in parts {
            let Some(pmap) = part.as_object() else {
                continue;
            };
            if pmap.get("type").and_then(Value::as_str) == Some("text") {
                continue;
            }
            if let Some(item) = openrouter_item_from_ref(part) {
                items.push(item);
            }
        }
    }
    if items.is_empty() {
        return Err("without an image".to_string());
    }
    let usage = payload
        .get("usage")
        .and_then(Value::as_object)
        .map(copy_usage_with_openai_aliases);
    let effective_created = created
        .or_else(|| payload.get("created").and_then(json_int))
        .unwrap_or(0);
    let mut out = Map::new();
    out.insert("created".to_string(), Value::from(effective_created));
    out.insert("data".to_string(), Value::Array(items));
    if let Some(u) = &usage {
        out.insert("usage".to_string(), Value::Object(u.clone()));
    }
    let prose = chat_prose_of(content);
    let text = (!prose.trim().is_empty()).then(|| prose.trim().to_string());
    Ok(OpenRouterImageAnswer {
        body_json: Value::Object(out),
        content_type: "application/json".to_string(),
        usage,
        text,
    })
}

// ---------------------------------------------------------------------------
// ChatGPT OAuth Media (`core/chatgpt_oauth_media.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatGPTOAuthImageAnswer {
    pub body_json: Value,
    pub content_type: String,
    pub usage: Option<Map<String, Value>>,
    pub text: Option<String>,
}

pub fn chatgpt_oauth_image_request(
    prompt: &str,
    model: &str,
    instructions: &str,
    image_urls: &[String],
    tool_options: Option<&Map<String, Value>>,
) -> Value {
    let mut tool = Map::new();
    tool.insert(
        "type".to_string(),
        Value::String("image_generation".to_string()),
    );
    if let Some(opts) = tool_options {
        for key in CHATGPT_OAUTH_IMAGE_TOOL_OPTIONS {
            if let Some(val) = opts.get(*key).and_then(Value::as_str)
                && !val.trim().is_empty()
            {
                tool.insert((*key).to_string(), Value::String(val.trim().to_string()));
            }
        }
    }
    let mut content = vec![json!({"type": "input_text", "text": prompt})];
    for url in image_urls {
        let trimmed = url.trim();
        if !trimmed.is_empty() {
            content.push(json!({"type": "input_image", "image_url": trimmed}));
        }
    }
    json!({
        "model": model,
        "store": false,
        "stream": true,
        "instructions": instructions,
        "tools": [Value::Object(tool)],
        "tool_choice": {"type": "image_generation"},
        "input": [{"role": "user", "content": content}],
    })
}

fn codex_error_message(event: &Map<String, Value>) -> String {
    if let Some(err) = event.get("error") {
        if let Some(obj) = err.as_object() {
            if let Some(msg) = obj.get("message").and_then(json_nonempty_str) {
                return msg.trim().to_string();
            }
            if let Some(code) = obj.get("code").and_then(json_nonempty_str) {
                return code.trim().to_string();
            }
        } else if let Some(s) = err.as_str()
            && !s.trim().is_empty()
        {
            return s.trim().to_string();
        }
    }
    if let Some(msg) = event.get("message").and_then(json_nonempty_str) {
        return msg.trim().to_string();
    }
    String::new()
}

fn codex_usage(resp: &Map<String, Value>) -> Option<Map<String, Value>> {
    let block = resp.get("usage").and_then(Value::as_object)?;
    let mut usage = block.clone();
    if let (Some(in_tok), Some(out_tok)) = (
        block.get("input_tokens").and_then(json_int),
        block.get("output_tokens").and_then(json_int),
    ) && block.get("total_tokens").and_then(json_int).is_none()
    {
        usage.insert("total_tokens".to_string(), Value::from(in_tok + out_tok));
    }
    Some(usage)
}

fn record_codex_image_item(
    items_by_id: &mut HashMap<String, Map<String, Value>>,
    item_order: &mut Vec<String>,
    item: &Map<String, Value>,
    fallback_key: String,
) {
    let key = item
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or(fallback_key);
    if let Some(existing) = items_by_id.get_mut(&key) {
        for (k, v) in item {
            if !v.is_null() && v.as_str() != Some("") {
                existing.insert(k.clone(), v.clone());
            }
        }
    } else {
        item_order.push(key.clone());
        items_by_id.insert(key, item.clone());
    }
}

pub fn parse_chatgpt_oauth_image_answer(
    raw: &[u8],
    created: Option<i64>,
) -> Result<ChatGPTOAuthImageAnswer, String> {
    let text_raw = String::from_utf8_lossy(raw);
    let mut events = Vec::new();
    for line in text_raw.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let payload = rest.trim();
        if payload.is_empty() {
            continue;
        }
        if payload == "[DONE]" {
            break;
        }
        if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(payload) {
            events.push(obj);
        }
    }

    let mut items_by_id: HashMap<String, Map<String, Value>> = HashMap::new();
    let mut item_order: Vec<String> = Vec::new();
    let mut text_parts: Vec<String> = Vec::new();
    let mut usage: Option<Map<String, Value>> = None;
    let mut response_created: Option<i64> = None;
    let mut terminal_status: Option<&'static str> = None;

    for event in &events {
        let event_type = event.get("type").and_then(Value::as_str).unwrap_or("");
        if event_type == "error" {
            let detail = codex_error_message(event);
            if detail.is_empty() {
                return Err("with an upstream error".to_string());
            }
            return Err(format!("with an upstream error: {detail}"));
        }
        if event_type == "response.output_item.done" {
            let Some(item) = event.get("item").and_then(Value::as_object) else {
                continue;
            };
            match item.get("type").and_then(Value::as_str) {
                Some("image_generation_call") => {
                    let fb = format!("__done_{}", item_order.len());
                    record_codex_image_item(&mut items_by_id, &mut item_order, item, fb);
                }
                Some("message") => {
                    let msg_text = chat_prose_of(item.get("content"));
                    if !msg_text.is_empty() {
                        text_parts.push(msg_text);
                    }
                }
                _ => {}
            }
            continue;
        }
        if event_type == "response.output_text.done" {
            if let Some(done_text) = event.get("text").and_then(Value::as_str)
                && !done_text.is_empty()
                && text_parts.is_empty()
            {
                text_parts.push(done_text.to_string());
            }
            continue;
        }
        if matches!(
            event_type,
            "response.completed" | "response.done" | "response.failed" | "response.incomplete"
        ) {
            let resp = event
                .get("response")
                .and_then(Value::as_object)
                .unwrap_or(event);
            let status_lower = resp
                .get("status")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .unwrap_or_default();
            if event_type == "response.failed" || status_lower == "failed" {
                let mut detail = codex_error_message(resp);
                if detail.is_empty() {
                    detail = codex_error_message(event);
                }
                if detail.is_empty() {
                    return Err("with a failed response".to_string());
                }
                return Err(format!("with a failed response: {detail}"));
            }
            if event_type == "response.incomplete" || status_lower == "incomplete" {
                terminal_status = Some("incomplete");
            }
            if let Some(rc) = resp.get("created_at").and_then(json_int) {
                response_created = Some(rc);
            }
            if let Some(u) = codex_usage(resp) {
                usage = Some(u);
            }
            if let Some(output) = resp.get("output").and_then(Value::as_array) {
                for (idx, raw_item) in output.iter().enumerate() {
                    let Some(item) = raw_item.as_object() else {
                        continue;
                    };
                    match item.get("type").and_then(Value::as_str) {
                        Some("image_generation_call") => {
                            record_codex_image_item(
                                &mut items_by_id,
                                &mut item_order,
                                item,
                                format!("__out_{idx}"),
                            );
                        }
                        Some("message") if text_parts.is_empty() => {
                            let msg_text = chat_prose_of(item.get("content"));
                            if !msg_text.is_empty() {
                                text_parts.push(msg_text);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let mut data_items = Vec::new();
    let mut top_meta: Map<String, Value> = Map::new();
    for key in &item_order {
        let Some(item) = items_by_id.get(key) else {
            continue;
        };
        if item
            .get("status")
            .and_then(Value::as_str)
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("failed"))
        {
            continue;
        }
        let Some(cleaned) = item
            .get("result")
            .and_then(Value::as_str)
            .and_then(clean_b64_strict)
        else {
            continue;
        };
        let mut entry = Map::new();
        entry.insert("b64_json".to_string(), Value::String(cleaned));
        if let Some(revised) = item
            .get("revised_prompt")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            entry.insert(
                "revised_prompt".to_string(),
                Value::String(revised.to_string()),
            );
        }
        data_items.push(Value::Object(entry));
        for meta_key in ANSWER_FIELDS {
            if !top_meta.contains_key(*meta_key)
                && let Some(meta_val) = item
                    .get(*meta_key)
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            {
                top_meta.insert((*meta_key).to_string(), Value::String(meta_val.to_string()));
            }
        }
    }

    let joined_text = text_parts
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    let text_trimmed = joined_text.trim().to_string();
    let text_opt = (!text_trimmed.is_empty()).then_some(text_trimmed);

    if data_items.is_empty() {
        if terminal_status == Some("incomplete") {
            return Err("ended incomplete without an image".to_string());
        }
        if let Some(t) = text_opt {
            let snippet: String = t.chars().take(200).collect();
            return Err(format!("without an image ({snippet})"));
        }
        return Err("without an image".to_string());
    }

    let now_epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let effective_created = created.or(response_created).unwrap_or(now_epoch);
    let mut out = Map::new();
    out.insert("created".to_string(), Value::from(effective_created));
    out.insert("data".to_string(), Value::Array(data_items));
    for (k, v) in top_meta {
        out.insert(k, v);
    }
    if let Some(u) = &usage {
        out.insert("usage".to_string(), Value::Object(u.clone()));
    }
    Ok(ChatGPTOAuthImageAnswer {
        body_json: Value::Object(out),
        content_type: "application/json".to_string(),
        usage,
        text: text_opt,
    })
}

// ---------------------------------------------------------------------------
// OCR Media (`core/ocr_media.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrMediaAnswer {
    pub body_json: Value,
    pub content_type: String,
    pub text: Option<String>,
    pub usage: Option<Map<String, Value>>,
    pub pages_processed: Option<usize>,
}

fn is_image_uri(uri: &str) -> bool {
    let lowered = uri.trim().to_ascii_lowercase();
    if lowered.starts_with("data:image/") {
        return true;
    }
    let path_part = lowered
        .split('?')
        .next()
        .unwrap_or("")
        .split('#')
        .next()
        .unwrap_or("");
    [".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff"]
        .iter()
        .any(|ext| path_part.ends_with(ext))
}

fn is_pdf_uri(uri: &str) -> bool {
    let lowered = uri.trim().to_ascii_lowercase();
    if lowered.starts_with("data:application/pdf") {
        return true;
    }
    let path_part = lowered
        .split('?')
        .next()
        .unwrap_or("")
        .split('#')
        .next()
        .unwrap_or("");
    path_part.ends_with(".pdf")
}

fn extract_ocr_source_url(body: &Map<String, Value>) -> Option<String> {
    if let Some(doc) = body.get("document") {
        if let Some(s) = json_nonempty_str(doc) {
            return Some(s.trim().to_string());
        }
        if let Some(doc_obj) = doc.as_object() {
            for key in ["document_url", "image_url", "file_url", "url"] {
                if let Some(val) = doc_obj.get(key) {
                    if let Some(s) = json_nonempty_str(val) {
                        return Some(s.trim().to_string());
                    }
                    if let Some(nested) = val
                        .as_object()
                        .and_then(|o| o.get("url"))
                        .and_then(json_nonempty_str)
                    {
                        return Some(nested.trim().to_string());
                    }
                }
            }
        }
    }
    for key in ["document_url", "file_url"] {
        if let Some(s) = body.get(key).and_then(json_nonempty_str) {
            return Some(s.trim().to_string());
        }
    }
    if let Some(img_url) = body.get("image_url") {
        if let Some(s) = json_nonempty_str(img_url) {
            return Some(s.trim().to_string());
        }
        if let Some(nested) = img_url
            .as_object()
            .and_then(|o| o.get("url"))
            .and_then(json_nonempty_str)
        {
            return Some(nested.trim().to_string());
        }
    }
    None
}

pub fn mistral_ocr_request(
    body: &Map<String, Value>,
    model: &str,
    data_uri: Option<&str>,
) -> Value {
    let document = if let Some(uri) = data_uri {
        if uri.trim().to_ascii_lowercase().starts_with("data:image/") {
            json!({"type": "image_url", "image_url": uri})
        } else {
            json!({"type": "document_url", "document_url": uri})
        }
    } else if let Some(raw_doc) = body.get("document").and_then(Value::as_object)
        && raw_doc
            .get("type")
            .is_some_and(|v| !v.is_null() && v.as_str() != Some(""))
    {
        Value::Object(raw_doc.clone())
    } else if let Some(url) = extract_ocr_source_url(body) {
        if body.get("image_url").is_some_and(|v| !v.is_null()) || is_image_uri(&url) {
            json!({"type": "image_url", "image_url": url})
        } else {
            json!({"type": "document_url", "document_url": url})
        }
    } else {
        json!({})
    };

    let mut payload = Map::new();
    payload.insert("model".to_string(), Value::String(model.to_string()));
    payload.insert("document".to_string(), document);
    for key in MISTRAL_OCR_OPTIONAL_FIELDS {
        if let Some(v) = body.get(*key)
            && !v.is_null()
        {
            payload.insert((*key).to_string(), v.clone());
        }
    }
    Value::Object(payload)
}

pub fn parse_mistral_ocr_answer(raw: &[u8]) -> Result<OcrMediaAnswer, String> {
    let Ok(Value::Object(payload)) = serde_json::from_slice::<Value>(raw) else {
        return Err("with a body that is not a JSON object".to_string());
    };
    let Some(raw_pages) = payload.get("pages").and_then(Value::as_array) else {
        return Err("without OCR pages".to_string());
    };
    let mut pages = Vec::new();
    let mut markdowns = Vec::new();
    for (idx, entry) in raw_pages.iter().enumerate() {
        let Some(page) = entry.as_object() else {
            continue;
        };
        let index = page.get("index").and_then(json_int).unwrap_or(idx as i64);
        let md_text = page
            .get("markdown")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mut normalized = Map::new();
        normalized.insert("index".to_string(), Value::from(index));
        normalized.insert("markdown".to_string(), Value::String(md_text.clone()));
        for extra in ["images", "dimensions"] {
            if let Some(v) = page.get(extra) {
                normalized.insert(extra.to_string(), v.clone());
            }
        }
        pages.push(Value::Object(normalized));
        if !md_text.trim().is_empty() {
            markdowns.push(md_text);
        }
    }
    if pages.is_empty() {
        return Err("without OCR pages".to_string());
    }
    let text = markdowns.join("\n\n");
    let pages_processed = payload
        .get("usage_info")
        .and_then(Value::as_object)
        .and_then(|u| u.get("pages_processed"))
        .and_then(json_int)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(pages.len());
    let usage = payload
        .get("usage")
        .and_then(Value::as_object)
        .map(copy_usage_with_openai_aliases);

    let mut out = Map::new();
    out.insert("object".to_string(), Value::String("ocr".to_string()));
    out.insert("pages".to_string(), Value::Array(pages));
    out.insert("text".to_string(), Value::String(text.clone()));
    if let Some(model) = payload
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        out.insert("model".to_string(), Value::String(model.to_string()));
    }
    if let Some(ui) = payload.get("usage_info").filter(|v| !v.is_null()) {
        out.insert("usage_info".to_string(), ui.clone());
    }
    if let Some(u) = &usage {
        out.insert("usage".to_string(), Value::Object(u.clone()));
    }
    Ok(OcrMediaAnswer {
        body_json: Value::Object(out),
        content_type: "application/json".to_string(),
        text: Some(text),
        usage,
        pages_processed: Some(pages_processed),
    })
}

pub fn gemini_ocr_request(
    body: &Map<String, Value>,
    data: Option<&[u8]>,
    mime_type: Option<&str>,
    url: Option<&str>,
) -> Value {
    let instruction = body
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_OCR_PROMPT);
    let mut parts = Vec::new();
    if let Some(raw_bytes) = data {
        parts.push(json!({
            "inlineData": {
                "mimeType": mime_type.unwrap_or("application/pdf"),
                "data": encode_b64(raw_bytes),
            }
        }));
    } else if let Some(source_url) = url
        .map(ToString::to_string)
        .or_else(|| extract_ocr_source_url(body))
    {
        if let Some(caps) = DATA_URI_RE.captures(&source_url) {
            let uri_mime = caps
                .name("mime")
                .map(|m| m.as_str())
                .or(mime_type)
                .unwrap_or("application/pdf");
            let uri_data: String = caps
                .name("data")
                .map(|m| m.as_str().chars().filter(|c| !c.is_whitespace()).collect())
                .unwrap_or_default();
            parts.push(json!({
                "inlineData": {
                    "mimeType": uri_mime,
                    "data": uri_data,
                }
            }));
        } else {
            let inferred_mime = mime_type.unwrap_or(if is_image_uri(&source_url) {
                "image/png"
            } else {
                "application/pdf"
            });
            parts.push(json!({
                "fileData": {
                    "mimeType": inferred_mime,
                    "fileUri": source_url,
                }
            }));
        }
    }
    parts.push(json!({"text": instruction}));

    let mut payload = Map::new();
    payload.insert("contents".to_string(), json!([{"parts": parts}]));
    let mut generation = Map::new();
    if body
        .get("output_format")
        .and_then(Value::as_str)
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("json"))
    {
        generation.insert(
            "responseMimeType".to_string(),
            Value::String("application/json".to_string()),
        );
    }
    if let Some(schema) = body.get("response_schema").and_then(Value::as_object) {
        generation.insert("responseSchema".to_string(), Value::Object(schema.clone()));
    }
    if !generation.is_empty() {
        payload.insert("generationConfig".to_string(), Value::Object(generation));
    }
    Value::Object(payload)
}

pub fn parse_gemini_ocr_answer(raw: &[u8]) -> Result<OcrMediaAnswer, String> {
    let Ok(Value::Object(payload)) = serde_json::from_slice::<Value>(raw) else {
        return Err("with a body that is not a JSON object".to_string());
    };
    let texts: Vec<String> = gemini_parts(&payload)
        .into_iter()
        .filter_map(|p| {
            p.get("text")
                .and_then(Value::as_str)
                .map(ToString::to_string)
        })
        .collect();
    let text = texts.concat().trim().to_string();
    if text.is_empty() {
        return Err("without OCR text".to_string());
    }
    let usage = gemini_token_usage(&payload);
    let mut out = Map::new();
    out.insert("object".to_string(), Value::String("ocr".to_string()));
    out.insert("pages".to_string(), json!([{"index": 0, "markdown": text}]));
    out.insert("text".to_string(), Value::String(text.clone()));
    if let Some(u) = &usage {
        out.insert("usage".to_string(), Value::Object(u.clone()));
    }
    Ok(OcrMediaAnswer {
        body_json: Value::Object(out),
        content_type: "application/json".to_string(),
        text: Some(text),
        usage,
        pages_processed: Some(1),
    })
}

pub fn vision_chat_ocr_request(
    body: &Map<String, Value>,
    model: &str,
    data_uri: Option<&str>,
    url: Option<&str>,
    filename: &str,
) -> Value {
    let instruction = body
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_OCR_PROMPT);
    let source = data_uri
        .map(ToString::to_string)
        .or_else(|| url.map(ToString::to_string))
        .or_else(|| extract_ocr_source_url(body));
    let mut content = vec![json!({"type": "text", "text": instruction})];
    if let Some(src) = source {
        if is_pdf_uri(&src) {
            content.push(json!({
                "type": "file",
                "file": {
                    "filename": filename,
                    "file_data": src,
                }
            }));
        } else {
            content.push(json!({
                "type": "image_url",
                "image_url": {"url": src},
            }));
        }
    }
    let mut payload = Map::new();
    payload.insert("model".to_string(), Value::String(model.to_string()));
    payload.insert(
        "messages".to_string(),
        json!([{"role": "user", "content": content}]),
    );
    payload.insert("stream".to_string(), Value::Bool(false));
    if body
        .get("output_format")
        .and_then(Value::as_str)
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("json"))
    {
        payload.insert(
            "response_format".to_string(),
            json!({"type": "json_object"}),
        );
    }
    Value::Object(payload)
}

pub fn parse_vision_chat_ocr_answer(raw: &[u8]) -> Result<OcrMediaAnswer, String> {
    let Ok(Value::Object(payload)) = serde_json::from_slice::<Value>(raw) else {
        return Err("with a body that is not a JSON object".to_string());
    };
    let text = payload
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .and_then(Value::as_object)
        .and_then(|c| c.get("message"))
        .and_then(Value::as_object)
        .map(|m| chat_prose_of(m.get("content")).trim().to_string())
        .unwrap_or_default();
    if text.is_empty() {
        return Err("without OCR text".to_string());
    }
    let usage = payload
        .get("usage")
        .and_then(Value::as_object)
        .map(copy_usage_with_openai_aliases);
    let mut out = Map::new();
    out.insert("object".to_string(), Value::String("ocr".to_string()));
    out.insert("pages".to_string(), json!([{"index": 0, "markdown": text}]));
    out.insert("text".to_string(), Value::String(text.clone()));
    if let Some(u) = &usage {
        out.insert("usage".to_string(), Value::Object(u.clone()));
    }
    Ok(OcrMediaAnswer {
        body_json: Value::Object(out),
        content_type: "application/json".to_string(),
        text: Some(text),
        usage,
        pages_processed: Some(1),
    })
}

// ---------------------------------------------------------------------------
// Translation & Size/Aspect Bijection (`providers/media/translation.py`)
// ---------------------------------------------------------------------------

pub fn exact_size_to_aspect(norm_size: &str) -> Option<&'static str> {
    match norm_size {
        "1024x1024" => Some("1:1"),
        "1792x1024" | "1280x720" | "1920x1080" => Some("16:9"),
        "1024x1792" | "720x1280" | "1080x1920" => Some("9:16"),
        "1536x1024" => Some("3:2"),
        "1024x1536" => Some("2:3"),
        _ => None,
    }
}

pub fn exact_size_to_resolution(norm_size: &str) -> Option<&'static str> {
    match norm_size {
        "1280x720" | "720x1280" => Some("720p"),
        "1920x1080" | "1080x1920" => Some("1080p"),
        _ => None,
    }
}

pub fn aspect_to_default_size(aspect: &str) -> Option<&'static str> {
    match aspect {
        "1:1" => Some("1024x1024"),
        "16:9" => Some("1792x1024"),
        "9:16" => Some("1024x1792"),
        "3:2" => Some("1536x1024"),
        "2:3" => Some("1024x1536"),
        _ => None,
    }
}

fn exact_aspect_resolution_to_size(aspect: &str, res_norm: &str) -> Option<&'static str> {
    match (aspect, res_norm) {
        ("16:9", "720p") => Some("1280x720"),
        ("9:16", "720p") => Some("720x1280"),
        ("16:9", "1080p") => Some("1920x1080"),
        ("9:16", "1080p") => Some("1080x1920"),
        _ => None,
    }
}

const APPROX_ASPECT_CANDIDATES: &[(&str, f64)] = &[
    ("1:1", 1.0),
    ("16:9", 16.0 / 9.0),
    ("9:16", 9.0 / 16.0),
    ("3:2", 3.0 / 2.0),
    ("2:3", 2.0 / 3.0),
];

fn nearest_aspect(ratio: f64) -> &'static str {
    APPROX_ASPECT_CANDIDATES
        .iter()
        .min_by(|a, b| {
            let da = (ratio / a.1).ln().abs();
            let db = (ratio / b.1).ln().abs();
            da.total_cmp(&db)
        })
        .map(|item| item.0)
        .unwrap_or("1:1")
}

fn nearest_aspect_for_size(raw_size: &str) -> Option<&'static str> {
    let caps = SIZE_RE.captures(raw_size)?;
    let w: f64 = caps.get(1)?.as_str().parse().ok()?;
    let h: f64 = caps.get(2)?.as_str().parse().ok()?;
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    Some(nearest_aspect(w / h))
}

fn nearest_aspect_from_ratio(raw_aspect: &str) -> Option<&'static str> {
    let caps = ASPECT_RE.captures(raw_aspect)?;
    let w: f64 = caps.get(1)?.as_str().parse().ok()?;
    let h: f64 = caps.get(2)?.as_str().parse().ok()?;
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    Some(nearest_aspect(w / h))
}

pub fn translate_size_and_aspect(
    body: &Map<String, Value>,
    target_fields: &[&str],
    approximate: bool,
) -> (Map<String, Value>, Vec<String>, Vec<String>) {
    let targets: HashSet<&str> = target_fields.iter().copied().collect();
    let mut out = body.clone();
    let mut adaptations = Vec::new();
    let mut not_forwarded = Vec::new();

    if let Some(raw_size) = out
        .get("size")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(ToString::to_string)
        && !targets.contains("size")
        && targets.contains("aspect_ratio")
    {
        out.remove("size");
        let cleaned = raw_size.trim().to_string();
        let norm = cleaned.to_ascii_lowercase();
        if let Some(aspect) = exact_size_to_aspect(&norm) {
            if !out.contains_key("aspect_ratio") {
                out.insert(
                    "aspect_ratio".to_string(),
                    Value::String(aspect.to_string()),
                );
                adaptations.push(format!("size({cleaned})->aspect_ratio({aspect})"));
            }
            if let Some(res) = exact_size_to_resolution(&norm)
                && targets.contains("resolution")
                && !out.contains_key("resolution")
            {
                out.insert("resolution".to_string(), Value::String(res.to_string()));
                adaptations.push(format!("size({cleaned})->resolution({res})"));
            }
        } else if approximate {
            if let Some(nearest) = nearest_aspect_for_size(&cleaned) {
                if !out.contains_key("aspect_ratio") {
                    out.insert(
                        "aspect_ratio".to_string(),
                        Value::String(nearest.to_string()),
                    );
                    adaptations.push(format!("approx:size({cleaned})->aspect_ratio({nearest})"));
                }
            } else {
                not_forwarded.push("size".to_string());
            }
        } else {
            not_forwarded.push("size".to_string());
        }
    }

    if let Some(raw_aspect) = out
        .get("aspect_ratio")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(ToString::to_string)
        && !targets.contains("aspect_ratio")
        && targets.contains("size")
    {
        out.remove("aspect_ratio");
        let cleaned = raw_aspect.trim().to_string();
        let raw_res = if !targets.contains("resolution") {
            out.remove("resolution")
        } else {
            None
        };
        let res_norm = raw_res
            .as_ref()
            .and_then(Value::as_str)
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        let mapped = if !res_norm.is_empty() {
            exact_aspect_resolution_to_size(&cleaned, &res_norm)
        } else {
            None
        }
        .or_else(|| aspect_to_default_size(&cleaned));

        if let Some(sz) = mapped {
            if !out.contains_key("size") {
                out.insert("size".to_string(), Value::String(sz.to_string()));
                adaptations.push(format!("aspect_ratio({cleaned})->size({sz})"));
            }
        } else if approximate {
            if let Some(nearest) = nearest_aspect_from_ratio(&cleaned)
                && let Some(sz) = aspect_to_default_size(nearest)
            {
                if !out.contains_key("size") {
                    out.insert("size".to_string(), Value::String(sz.to_string()));
                    adaptations.push(format!("approx:aspect_ratio({cleaned})->size({sz})"));
                }
            } else {
                not_forwarded.push("aspect_ratio".to_string());
                if raw_res.is_some() {
                    not_forwarded.push("resolution".to_string());
                }
            }
        } else {
            not_forwarded.push("aspect_ratio".to_string());
            if raw_res.is_some() {
                not_forwarded.push("resolution".to_string());
            }
        }
    }

    (out, adaptations, not_forwarded)
}

pub fn extract_image_url(entry: &Value) -> Option<String> {
    if let Some(s) = entry.as_str() {
        return Some(s.to_string());
    }
    let obj = entry.as_object()?;
    if let Some(img_url) = obj.get("image_url") {
        if let Some(s) = img_url.as_str() {
            return Some(s.to_string());
        }
        if let Some(u) = img_url
            .as_object()
            .and_then(|o| o.get("url"))
            .and_then(Value::as_str)
        {
            return Some(u.to_string());
        }
    }
    obj.get("url")
        .and_then(Value::as_str)
        .map(ToString::to_string)
}

pub fn has_decodable_data_uris(body: &Map<String, Value>) -> bool {
    let Some(images) = body.get("images").and_then(Value::as_array) else {
        return false;
    };
    images
        .iter()
        .any(|entry| extract_image_url(entry).is_some_and(|u| DATA_URI_RE.is_match(&u)))
}

pub fn is_upload_translatable_operation(op: &str) -> bool {
    matches!(
        op,
        MEDIA_OPERATION_IMAGE_EDIT
            | MEDIA_OPERATION_IMAGE_VARIATION
            | MEDIA_OPERATION_VIDEO_CREATE
            | MEDIA_OPERATION_VIDEO_EDIT
            | MEDIA_OPERATION_TRANSCRIBE
            | MEDIA_OPERATION_TRANSLATE
            | MEDIA_OPERATION_OCR
    )
}

// ---------------------------------------------------------------------------
// Multipart Spec & Body Builder (`providers/media/multipart.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaUploadInput {
    pub field: String,
    pub filename: String,
    pub content_type: String,
    pub data_b64: String,
}

impl MediaUploadInput {
    pub fn decoded_bytes(&self) -> Vec<u8> {
        decode_b64_lenient(&self.data_b64).unwrap_or_default()
    }

    pub fn data_uri(&self) -> String {
        let raw = self.decoded_bytes();
        let mime = if self.content_type.is_empty() {
            "application/octet-stream"
        } else {
            &self.content_type
        };
        format!("data:{mime};base64,{}", encode_b64(&raw))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultipartField {
    pub name: String,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultipartFilePart {
    pub field: String,
    pub filename: String,
    pub content_type: String,
    pub size: usize,
    pub sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_b64: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultipartSpec {
    pub boundary: String,
    pub content_type: String,
    pub content_length: usize,
    pub fields: Vec<MultipartField>,
    pub files: Vec<MultipartFilePart>,
}

pub fn quote_multipart_param(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "%22")
        .replace('\r', "%0D")
        .replace('\n', "%0A")
}

fn generate_boundary() -> String {
    let mut bytes = [0u8; 16];
    rand::rng().fill_bytes(&mut bytes);
    let mut s = String::with_capacity(32);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

fn field_head(boundary: &str, name: &str) -> Vec<u8> {
    format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"{}\"\r\n\r\n",
        quote_multipart_param(name)
    )
    .into_bytes()
}

fn file_head(boundary: &str, field: &str, filename: &str, content_type: &str) -> Vec<u8> {
    let ct = if content_type.is_empty() {
        "application/octet-stream"
    } else {
        content_type
    };
    format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"{}\"; filename=\"{}\"\r\nContent-Type: {ct}\r\n\r\n",
        quote_multipart_param(field),
        quote_multipart_param(filename),
    )
    .into_bytes()
}

fn tail_bytes(boundary: &str) -> Vec<u8> {
    format!("--{boundary}--\r\n").into_bytes()
}

pub fn build_multipart_spec(
    fields: Vec<MultipartField>,
    uploads: &[MediaUploadInput],
    boundary_override: Option<&str>,
) -> MultipartSpec {
    let boundary = boundary_override
        .map(ToString::to_string)
        .unwrap_or_else(generate_boundary);
    let mut total = tail_bytes(&boundary).len();
    for f in &fields {
        total += field_head(&boundary, &f.name).len() + f.value.len() + 2;
    }
    let mut files = Vec::with_capacity(uploads.len());
    for u in uploads {
        let raw = u.decoded_bytes();
        let ct = if u.content_type.is_empty() {
            "application/octet-stream".to_string()
        } else {
            u.content_type.clone()
        };
        total += file_head(&boundary, &u.field, &u.filename, &ct).len() + raw.len() + 2;
        files.push(MultipartFilePart {
            field: u.field.clone(),
            filename: u.filename.clone(),
            content_type: ct,
            size: raw.len(),
            sha256: sha256_hex(&raw),
            data_b64: Some(encode_b64(&raw)),
        });
    }
    MultipartSpec {
        content_type: format!("multipart/form-data; boundary={boundary}"),
        boundary,
        content_length: total,
        fields,
        files,
    }
}

pub fn render_multipart_body(spec: &MultipartSpec) -> Vec<u8> {
    let mut out = Vec::with_capacity(spec.content_length);
    for f in &spec.fields {
        out.extend_from_slice(&field_head(&spec.boundary, &f.name));
        out.extend_from_slice(f.value.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    for file in &spec.files {
        out.extend_from_slice(&file_head(
            &spec.boundary,
            &file.field,
            &file.filename,
            &file.content_type,
        ));
        if let Some(b64) = &file.data_b64 {
            out.extend_from_slice(&decode_b64_lenient(b64).unwrap_or_default());
        }
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(&tail_bytes(&spec.boundary));
    out
}

fn data_uris_to_uploads(images_list: &[Value]) -> Vec<MediaUploadInput> {
    let mut uploads = Vec::new();
    for (idx, entry) in images_list.iter().enumerate() {
        let Some(url) = extract_image_url(entry) else {
            continue;
        };
        let Some(caps) = DATA_URI_RE.captures(&url) else {
            continue;
        };
        let mime = caps
            .name("mime")
            .map(|m| m.as_str().trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "application/octet-stream".to_string());
        let payload = caps.name("data").map(|m| m.as_str()).unwrap_or("");
        let raw = decode_b64_strict(payload)
            .or_else(|| decode_b64_lenient(payload))
            .unwrap_or_default();
        let ext = match mime.as_str() {
            "image/png" => "png",
            "image/jpeg" => "jpg",
            "image/webp" => "webp",
            "image/gif" => "gif",
            "audio/mpeg" => "mp3",
            "audio/wav" => "wav",
            "audio/ogg" => "ogg",
            "video/mp4" => "mp4",
            "application/pdf" => "pdf",
            _ => "bin",
        };
        uploads.push(MediaUploadInput {
            field: "image".to_string(),
            filename: format!("image_{idx}.{ext}"),
            content_type: mime,
            data_b64: encode_b64(&raw),
        });
    }
    uploads
}

// ---------------------------------------------------------------------------
// Adapter Request Body Builder (`providers/media/adapters.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdapterRequestInput {
    pub operation: String,
    pub provider_model: String,
    #[serde(default)]
    pub body: Map<String, Value>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub uploads: Vec<MediaUploadInput>,
    #[serde(default)]
    pub multipart: bool,
    #[serde(default)]
    pub encoding_override: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct WireBody {
    pub json: Option<Value>,
    pub multipart: Option<MultipartSpec>,
    pub not_forwarded: Vec<String>,
    pub adaptations: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transport_note: Option<String>,
}

fn form_value_str(val: &Value) -> String {
    match val {
        Value::Bool(true) => "true".to_string(),
        Value::Bool(false) => "false".to_string(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn from_form_value(val: &Value) -> Value {
    match val {
        Value::Array(arr) => Value::Array(arr.iter().map(from_form_value).collect()),
        Value::String(s) => {
            if !s.is_empty() && s.is_ascii() && s.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(n) = s.parse::<i64>() {
                    return Value::from(n);
                }
            }
            if s.eq_ignore_ascii_case("true") {
                return Value::Bool(true);
            }
            if s.eq_ignore_ascii_case("false") {
                return Value::Bool(false);
            }
            Value::String(s.clone())
        }
        other => other.clone(),
    }
}

fn openai_multipart(
    req: &AdapterRequestInput,
    renames: &HashMap<String, String>,
    uploads_override: Option<&[MediaUploadInput]>,
    skip_fields: &HashSet<&str>,
    boundary_override: Option<&str>,
) -> MultipartSpec {
    let mut fields = vec![MultipartField {
        name: "model".to_string(),
        value: req.provider_model.clone(),
    }];
    for (name, value) in &req.body {
        if name == "model" || name == "stream" || skip_fields.contains(name.as_str()) {
            continue;
        }
        let wire_name = renames.get(name).cloned().unwrap_or_else(|| name.clone());
        if let Some(arr) = value.as_array() {
            for item in arr {
                fields.push(MultipartField {
                    name: wire_name.clone(),
                    value: form_value_str(item),
                });
            }
        } else {
            fields.push(MultipartField {
                name: wire_name,
                value: form_value_str(value),
            });
        }
    }
    if req.stream {
        fields.push(MultipartField {
            name: "stream".to_string(),
            value: "true".to_string(),
        });
    }
    let uploads = uploads_override.unwrap_or(&req.uploads);
    build_multipart_spec(fields, uploads, boundary_override)
}

fn prompt_text(req: &AdapterRequestInput) -> String {
    if let Some(p) = req
        .body
        .get("prompt")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        return p.to_string();
    }
    if req.operation == MEDIA_OPERATION_IMAGE_VARIATION {
        return "Create a variation of this image.".to_string();
    }
    String::new()
}

fn image_config_fields(body: &Map<String, Value>) -> (Option<String>, Option<String>) {
    let empty = Map::new();
    let cfg = body
        .get("image_config")
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    let aspect = body
        .get("aspect_ratio")
        .or_else(|| cfg.get("aspect_ratio"))
        .or_else(|| cfg.get("aspectRatio"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    let img_size = body
        .get("image_size")
        .or_else(|| cfg.get("image_size"))
        .or_else(|| cfg.get("imageSize"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    (aspect, img_size)
}

fn collect_not_forwarded(
    body: &Map<String, Value>,
    used: &[&str],
    extra: Vec<String>,
) -> Vec<String> {
    let used_set: HashSet<&str> = used.iter().copied().collect();
    let mut notes = extra;
    for name in body.keys() {
        if !used_set.contains(name.as_str()) && !notes.contains(name) {
            notes.push(name.clone());
        }
    }
    notes
}

fn parse_ocr_pages_form(val: &Value) -> Option<Value> {
    if let Some(arr) = val.as_array() {
        let mut parsed = Vec::new();
        for item in arr {
            if let Some(n) = json_int(item) {
                parsed.push(Value::from(n));
            } else if let Some(s) = item.as_str()
                && s.trim().chars().all(|c| c.is_ascii_digit())
                && !s.trim().is_empty()
                && let Ok(n) = s.trim().parse::<i64>()
            {
                parsed.push(Value::from(n));
            } else {
                return Some(val.clone());
            }
        }
        return Some(Value::Array(parsed));
    }
    let Some(s) = val.as_str() else {
        return Some(val.clone());
    };
    let stripped = s.trim();
    if stripped.is_empty() {
        return None;
    }
    if stripped.starts_with('[')
        && let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(stripped)
    {
        return Some(Value::Array(arr));
    }
    let parts: Vec<&str> = stripped
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    if !parts.is_empty() && parts.iter().all(|p| p.chars().all(|c| c.is_ascii_digit())) {
        let nums: Vec<Value> = parts
            .iter()
            .filter_map(|p| p.parse::<i64>().ok().map(Value::from))
            .collect();
        return Some(Value::Array(nums));
    }
    Some(val.clone())
}

/// Build the provider wire request body for `surface` and `req`.
pub fn build_request_body(
    surface: &MediaSurface,
    req: &AdapterRequestInput,
    encoding_override: Option<&str>,
    approximate_mapping: bool,
    boundary_override: Option<&str>,
) -> Result<WireBody, String> {
    let effective_encoding = encoding_override
        .or(req.encoding_override.as_deref())
        .or(surface.encoding.as_deref());
    let renames: HashMap<String, String> = surface.renames.iter().cloned().collect();

    match surface.shape.as_str() {
        MEDIA_SHAPE_OPENAI_IMAGES => {
            let build_json_body = || -> (Map<String, Value>, Vec<String>, Vec<String>) {
                let mut raw_body = req.body.clone();
                let mut adaptations = Vec::new();
                let mut not_forwarded = Vec::new();
                if renames.get("size").map(String::as_str) == Some("aspect_ratio") {
                    (raw_body, adaptations, not_forwarded) = translate_size_and_aspect(
                        &raw_body,
                        &["aspect_ratio", "resolution"],
                        approximate_mapping,
                    );
                } else if renames.get("aspect_ratio").map(String::as_str) == Some("size") {
                    (raw_body, adaptations, not_forwarded) =
                        translate_size_and_aspect(&raw_body, &["size"], approximate_mapping);
                }
                let mut body = if renames.is_empty() {
                    raw_body
                } else {
                    raw_body
                        .into_iter()
                        .map(|(k, v)| (renames.get(&k).cloned().unwrap_or(k), v))
                        .collect()
                };
                body.insert(
                    "model".to_string(),
                    Value::String(req.provider_model.clone()),
                );
                if req.stream {
                    body.insert("stream".to_string(), Value::Bool(true));
                } else {
                    body.remove("stream");
                }
                (body, adaptations, not_forwarded)
            };

            if !req.uploads.is_empty() {
                if effective_encoding == Some(MEDIA_ENCODING_JSON) {
                    let (mut body, mut adaptations, not_forwarded) = build_json_body();
                    if !body.contains_key("images") {
                        let uris: Vec<Value> = req
                            .uploads
                            .iter()
                            .map(|u| json!({"type": "image_url", "image_url": {"url": u.data_uri()}}))
                            .collect();
                        body.insert("images".to_string(), Value::Array(uris));
                    }
                    adaptations.push("encoding:multipart->json".to_string());
                    return Ok(WireBody {
                        json: Some(Value::Object(body)),
                        not_forwarded,
                        adaptations,
                        ..WireBody::default()
                    });
                }
                return Ok(WireBody {
                    multipart: Some(openai_multipart(
                        req,
                        &renames,
                        None,
                        &HashSet::new(),
                        boundary_override,
                    )),
                    ..WireBody::default()
                });
            }
            if effective_encoding == Some(MEDIA_ENCODING_MULTIPART)
                || (effective_encoding != Some(MEDIA_ENCODING_JSON) && req.multipart)
            {
                if has_decodable_data_uris(&req.body)
                    && let Some(arr) = req.body.get("images").and_then(Value::as_array)
                {
                    let decoded = data_uris_to_uploads(arr);
                    if !decoded.is_empty() {
                        let skip = HashSet::from(["images"]);
                        return Ok(WireBody {
                            multipart: Some(openai_multipart(
                                req,
                                &renames,
                                Some(&decoded),
                                &skip,
                                boundary_override,
                            )),
                            adaptations: vec!["encoding:json->multipart".to_string()],
                            ..WireBody::default()
                        });
                    }
                }
                let adaptations = if !req.multipart {
                    vec!["encoding:json->multipart".to_string()]
                } else {
                    Vec::new()
                };
                return Ok(WireBody {
                    multipart: Some(openai_multipart(
                        req,
                        &renames,
                        None,
                        &HashSet::new(),
                        boundary_override,
                    )),
                    adaptations,
                    ..WireBody::default()
                });
            }
            let (body, mut adaptations, not_forwarded) = build_json_body();
            if req.multipart && effective_encoding == Some(MEDIA_ENCODING_JSON) {
                adaptations.push("encoding:multipart->json".to_string());
            }
            Ok(WireBody {
                json: Some(Value::Object(body)),
                not_forwarded,
                adaptations,
                ..WireBody::default()
            })
        }
        MEDIA_SHAPE_OPENAI_SPEECH => {
            if effective_encoding == Some(MEDIA_ENCODING_MULTIPART) {
                return Ok(WireBody {
                    multipart: Some(openai_multipart(
                        req,
                        &HashMap::new(),
                        None,
                        &HashSet::new(),
                        boundary_override,
                    )),
                    adaptations: vec!["encoding:json->multipart".to_string()],
                    ..WireBody::default()
                });
            }
            let mut body = req.body.clone();
            body.insert(
                "model".to_string(),
                Value::String(req.provider_model.clone()),
            );
            Ok(WireBody {
                json: Some(Value::Object(body)),
                ..WireBody::default()
            })
        }
        MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS => {
            if effective_encoding == Some(MEDIA_ENCODING_JSON) {
                let mut body: Map<String, Value> = req
                    .body
                    .iter()
                    .filter(|(k, _)| *k != "model" && *k != "stream")
                    .map(|(k, v)| {
                        (
                            renames.get(k).cloned().unwrap_or_else(|| k.clone()),
                            v.clone(),
                        )
                    })
                    .collect();
                let mut adaptations = Vec::new();
                if !req.uploads.is_empty() {
                    for u in &req.uploads {
                        let fname = renames
                            .get(&u.field)
                            .cloned()
                            .unwrap_or_else(|| u.field.clone());
                        body.entry(fname)
                            .or_insert_with(|| Value::String(u.data_uri()));
                    }
                    adaptations.push("encoding:multipart->json".to_string());
                } else if req.multipart {
                    adaptations.push("encoding:multipart->json".to_string());
                }
                body.insert(
                    "model".to_string(),
                    Value::String(req.provider_model.clone()),
                );
                return Ok(WireBody {
                    json: Some(Value::Object(body)),
                    adaptations,
                    ..WireBody::default()
                });
            }
            Ok(WireBody {
                multipart: Some(openai_multipart(
                    req,
                    &renames,
                    None,
                    &HashSet::new(),
                    boundary_override,
                )),
                ..WireBody::default()
            })
        }
        MEDIA_SHAPE_OPENAI_VIDEOS => {
            let form = !req.uploads.is_empty() || req.multipart;
            if effective_encoding == Some(MEDIA_ENCODING_JSON) {
                let mut body = Map::new();
                for (name, value) in &req.body {
                    if name == "model" || name == "stream" {
                        continue;
                    }
                    let converted = if form && name != "prompt" && name != "model" {
                        from_form_value(value)
                    } else {
                        value.clone()
                    };
                    let key = renames.get(name).cloned().unwrap_or_else(|| name.clone());
                    body.insert(key, converted);
                }
                let mut adaptations = Vec::new();
                if !req.uploads.is_empty() {
                    for u in &req.uploads {
                        let fname = renames
                            .get(&u.field)
                            .cloned()
                            .unwrap_or_else(|| u.field.clone());
                        body.entry(fname)
                            .or_insert_with(|| Value::String(u.data_uri()));
                    }
                    adaptations.push("encoding:multipart->json".to_string());
                } else if form {
                    adaptations.push("encoding:multipart->json".to_string());
                }
                body.insert(
                    "model".to_string(),
                    Value::String(req.provider_model.clone()),
                );
                return Ok(WireBody {
                    json: Some(Value::Object(body)),
                    adaptations,
                    ..WireBody::default()
                });
            }
            if effective_encoding == Some(MEDIA_ENCODING_MULTIPART) || form {
                let adaptations = if effective_encoding == Some(MEDIA_ENCODING_MULTIPART) && !form {
                    vec!["encoding:json->multipart".to_string()]
                } else {
                    Vec::new()
                };
                return Ok(WireBody {
                    multipart: Some(openai_multipart(
                        req,
                        &renames,
                        None,
                        &HashSet::new(),
                        boundary_override,
                    )),
                    adaptations,
                    ..WireBody::default()
                });
            }
            let mut body: Map<String, Value> = req
                .body
                .iter()
                .filter(|(k, _)| *k != "model" && *k != "stream")
                .map(|(k, v)| {
                    (
                        renames.get(k).cloned().unwrap_or_else(|| k.clone()),
                        v.clone(),
                    )
                })
                .collect();
            body.insert(
                "model".to_string(),
                Value::String(req.provider_model.clone()),
            );
            Ok(WireBody {
                json: Some(Value::Object(body)),
                ..WireBody::default()
            })
        }
        MEDIA_SHAPE_GEMINI_TTS => {
            let text = req.body.get("input").and_then(Value::as_str).unwrap_or("");
            let voice = req.body.get("voice").and_then(Value::as_str);
            let forwarded = voice.filter(|v| {
                !v.is_empty()
                    && surface
                        .voices
                        .as_ref()
                        .is_none_or(|list| list.iter().any(|item| item == v))
            });
            let notes: Vec<String> = req
                .body
                .keys()
                .filter(|k| {
                    !(matches!(k.as_str(), "input" | "response_format" | "stream_format")
                        || (*k == "voice" && forwarded.is_some()))
                })
                .cloned()
                .collect();
            Ok(WireBody {
                json: Some(speech_request(text, forwarded)),
                not_forwarded: notes,
                ..WireBody::default()
            })
        }
        MEDIA_SHAPE_GEMINI_TRANSCRIBE => {
            let audio = req
                .uploads
                .iter()
                .find(|u| u.field == "file")
                .or_else(|| req.uploads.first())
                .ok_or_else(|| "missing audio upload for gemini_transcribe".to_string())?;
            let lang_val = req.body.get("language");
            let named = lang_val
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            let mut notes: Vec<String> = req
                .body
                .keys()
                .filter(|k| !matches!(k.as_str(), "language" | "response_format" | "stream"))
                .cloned()
                .collect();
            if lang_val.is_some_and(|v| !v.is_null()) && named.is_empty() {
                notes.push("language".to_string());
            }
            for u in &req.uploads {
                if !std::ptr::eq(u, audio) {
                    notes.push(u.field.clone());
                }
            }
            let raw_bytes = audio.decoded_bytes();
            let mime = if audio.content_type.is_empty() {
                "application/octet-stream"
            } else {
                &audio.content_type
            };
            Ok(WireBody {
                json: Some(transcribe_request(
                    &transcribe_instruction((!named.is_empty()).then_some(named)),
                    mime,
                    &raw_bytes,
                )),
                not_forwarded: notes,
                ..WireBody::default()
            })
        }
        MEDIA_SHAPE_GEMINI_TRANSLATE => {
            let audio = req
                .uploads
                .iter()
                .find(|u| u.field == "file")
                .or_else(|| req.uploads.first())
                .ok_or_else(|| "missing audio upload for gemini_translate".to_string())?;
            let mut notes: Vec<String> = req
                .body
                .keys()
                .filter(|k| k.as_str() != "response_format")
                .cloned()
                .collect();
            for u in &req.uploads {
                if !std::ptr::eq(u, audio) {
                    notes.push(u.field.clone());
                }
            }
            let raw_bytes = audio.decoded_bytes();
            let mime = if audio.content_type.is_empty() {
                "application/octet-stream"
            } else {
                &audio.content_type
            };
            Ok(WireBody {
                json: Some(translate_request(mime, &raw_bytes)),
                not_forwarded: notes,
                ..WireBody::default()
            })
        }
        MEDIA_SHAPE_NIM_RIVA_GRPC => {
            let notes: Vec<String> = req
                .body
                .keys()
                .filter(|k| !matches!(k.as_str(), "language" | "response_format" | "stream"))
                .cloned()
                .collect();
            Ok(WireBody {
                json: None,
                multipart: None,
                not_forwarded: notes,
                adaptations: Vec::new(),
                transport_note: Some(
                    "Riva gRPC streaming remains Python-side (nvidia-riva-client protobuf gRPC)"
                        .to_string(),
                ),
            })
        }
        MEDIA_SHAPE_MISTRAL_IMAGE_TOOL => {
            let prompt = req.body.get("prompt").and_then(Value::as_str).unwrap_or("");
            let notes: Vec<String> = req
                .body
                .keys()
                .filter(|k| k.as_str() != "prompt")
                .cloned()
                .collect();
            Ok(WireBody {
                json: Some(mistral_image_tool_request(
                    prompt,
                    &req.provider_model,
                    MISTRAL_IMAGE_TOOL_TYPE,
                )),
                not_forwarded: notes,
                ..WireBody::default()
            })
        }
        MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE => {
            let mut image_uris = Vec::new();
            let mut notes = Vec::new();
            let mut adaptations = Vec::new();
            for u in &req.uploads {
                if u.field.starts_with("mask") {
                    if !notes.contains(&"mask".to_string()) {
                        notes.push("mask".to_string());
                    }
                    continue;
                }
                if u.field.starts_with("image") {
                    image_uris.push(u.data_uri());
                    if !adaptations.contains(&"encoding:multipart->json".to_string()) {
                        adaptations.push("encoding:multipart->json".to_string());
                    }
                } else if !notes.contains(&u.field) {
                    notes.push(u.field.clone());
                }
            }
            if let Some(raw_images) = req.body.get("images").and_then(Value::as_array) {
                for entry in raw_images {
                    if let Some(u) = extract_image_url(entry)
                        && !u.trim().is_empty()
                    {
                        image_uris.push(u.trim().to_string());
                    }
                }
            }
            if image_uris.is_empty()
                && let Some(single) = req.body.get("image")
                && let Some(u) = extract_image_url(single)
                && !u.trim().is_empty()
            {
                image_uris.push(u.trim().to_string());
            }
            let mut tool_options = Map::new();
            for key in CHATGPT_OAUTH_IMAGE_TOOL_OPTIONS {
                if let Some(val) = req.body.get(*key) {
                    if let Some(s) = val.as_str().filter(|s| !s.trim().is_empty()) {
                        tool_options
                            .insert((*key).to_string(), Value::String(s.trim().to_string()));
                    } else if !notes.contains(&(*key).to_string()) {
                        notes.push((*key).to_string());
                    }
                }
            }
            let used = [
                "prompt",
                "size",
                "quality",
                "background",
                "output_format",
                "moderation",
                "image",
                "images",
            ];
            let notes = collect_not_forwarded(&req.body, &used, notes);
            Ok(WireBody {
                json: Some(chatgpt_oauth_image_request(
                    &prompt_text(req),
                    &req.provider_model,
                    CODEX_BASE_INSTRUCTIONS,
                    &image_uris,
                    Some(&tool_options),
                )),
                not_forwarded: notes,
                adaptations,
                ..WireBody::default()
            })
        }
        MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE => {
            let mut raw_body = req.body.clone();
            let (cfg_aspect, image_size) = image_config_fields(&raw_body);
            if let Some(ca) = cfg_aspect
                && !raw_body.contains_key("aspect_ratio")
            {
                raw_body.insert("aspect_ratio".to_string(), Value::String(ca));
            }
            let (translated, adaptations, size_nf) = translate_size_and_aspect(
                &raw_body,
                &["aspect_ratio", "resolution"],
                approximate_mapping,
            );
            let aspect_str = translated
                .get("aspect_ratio")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let mut uris = Vec::new();
            for u in &req.uploads {
                uris.push(u.data_uri());
            }
            if let Some(raw_images) = req.body.get("images").and_then(Value::as_array) {
                for entry in raw_images {
                    if let Some(u) = extract_image_url(entry)
                        && !u.trim().is_empty()
                    {
                        uris.push(u.trim().to_string());
                    }
                }
            }
            if uris.is_empty()
                && let Some(single) = req.body.get("image")
                && let Some(u) = extract_image_url(single)
                && !u.trim().is_empty()
            {
                uris.push(u.trim().to_string());
            }
            let notes = collect_not_forwarded(
                &req.body,
                &[
                    "prompt",
                    "size",
                    "aspect_ratio",
                    "image_size",
                    "image_config",
                    "images",
                    "image",
                ],
                size_nf,
            );
            Ok(WireBody {
                json: Some(openrouter_chat_image_request(
                    &prompt_text(req),
                    &req.provider_model,
                    &uris,
                    aspect_str.as_deref(),
                    image_size.as_deref(),
                )),
                not_forwarded: notes,
                adaptations,
                ..WireBody::default()
            })
        }
        MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE => {
            let mut raw_body = req.body.clone();
            let (cfg_aspect, image_size) = image_config_fields(&raw_body);
            if let Some(ca) = cfg_aspect
                && !raw_body.contains_key("aspect_ratio")
            {
                raw_body.insert("aspect_ratio".to_string(), Value::String(ca));
            }
            let (translated, adaptations, size_nf) =
                translate_size_and_aspect(&raw_body, &["aspect_ratio"], approximate_mapping);
            let aspect_str = translated
                .get("aspect_ratio")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let owned_images: Vec<(String, Vec<u8>)> = if !req.uploads.is_empty() {
                req.uploads
                    .iter()
                    .map(|u| {
                        (
                            if u.content_type.is_empty() {
                                "image/png".to_string()
                            } else {
                                u.content_type.clone()
                            },
                            u.decoded_bytes(),
                        )
                    })
                    .collect()
            } else if has_decodable_data_uris(&req.body) {
                let arr = req
                    .body
                    .get("images")
                    .and_then(Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                data_uris_to_uploads(arr)
                    .into_iter()
                    .map(|u| (u.content_type.clone(), u.decoded_bytes()))
                    .collect()
            } else {
                Vec::new()
            };
            let image_refs: Vec<(&str, &[u8])> = owned_images
                .iter()
                .map(|(m, b)| (m.as_str(), b.as_slice()))
                .collect();
            let notes = collect_not_forwarded(
                &req.body,
                &[
                    "prompt",
                    "size",
                    "aspect_ratio",
                    "image_size",
                    "image_config",
                    "images",
                    "image",
                ],
                size_nf,
            );
            Ok(WireBody {
                json: Some(image_generate_request(
                    &prompt_text(req),
                    aspect_str.as_deref(),
                    image_size.as_deref(),
                    &image_refs,
                )),
                not_forwarded: notes,
                adaptations,
                ..WireBody::default()
            })
        }
        MEDIA_SHAPE_GEMINI_PREDICT_IMAGE => {
            let mut raw_body = req.body.clone();
            let (cfg_aspect, _) = image_config_fields(&raw_body);
            if let Some(ca) = cfg_aspect
                && !raw_body.contains_key("aspect_ratio")
            {
                raw_body.insert("aspect_ratio".to_string(), Value::String(ca));
            }
            let (translated, adaptations, size_nf) =
                translate_size_and_aspect(&raw_body, &["aspect_ratio"], approximate_mapping);
            let aspect_str = translated
                .get("aspect_ratio")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string);
            let n = raw_body
                .get("n")
                .and_then(|v| {
                    json_int(v).or_else(|| {
                        v.as_str()
                            .map(str::trim)
                            .filter(|s| s.chars().all(|c| c.is_ascii_digit()) && !s.is_empty())
                            .and_then(|s| s.parse::<i64>().ok())
                    })
                })
                .filter(|x| *x > 0);
            let notes = collect_not_forwarded(
                &req.body,
                &["prompt", "n", "size", "aspect_ratio", "image_config"],
                size_nf,
            );
            Ok(WireBody {
                json: Some(image_predict_request(
                    &prompt_text(req),
                    n,
                    aspect_str.as_deref(),
                )),
                not_forwarded: notes,
                adaptations,
                ..WireBody::default()
            })
        }
        MEDIA_SHAPE_GEMINI_VEO_LRO => {
            let (translated, adaptations, size_nf) = translate_size_and_aspect(
                &req.body,
                &["aspect_ratio", "resolution"],
                approximate_mapping,
            );
            let mut params = Map::new();
            if let Some(sv) = translated
                .get("seconds")
                .filter(|v| !v.is_null() && !v.is_boolean())
            {
                if let Some(f) = json_num_or_str(sv) {
                    if f.fract() == 0.0 && f.is_finite() {
                        params.insert("durationSeconds".to_string(), Value::from(f as i64));
                    } else {
                        params.insert("durationSeconds".to_string(), Value::from(f));
                    }
                }
            }
            if let Some(ar) = translated
                .get("aspect_ratio")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                params.insert("aspectRatio".to_string(), Value::String(ar.to_string()));
            }
            if let Some(res) = translated
                .get("resolution")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                params.insert("resolution".to_string(), Value::String(res.to_string()));
            }
            if let Some(np) = translated
                .get("negative_prompt")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                params.insert("negativePrompt".to_string(), Value::String(np.to_string()));
            }
            if let Some(seed_val) = translated
                .get("seed")
                .filter(|v| !v.is_null() && !v.is_boolean())
            {
                if let Some(n) = json_int(seed_val) {
                    params.insert("seed".to_string(), Value::from(n));
                } else if let Some(s) = seed_val
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()))
                    && let Ok(n) = s.parse::<i64>()
                {
                    params.insert("seed".to_string(), Value::from(n));
                }
            }
            let owned_image: Option<(String, Vec<u8>)> = if let Some(u) = req.uploads.first() {
                Some((
                    if u.content_type.is_empty() {
                        "image/png".to_string()
                    } else {
                        u.content_type.clone()
                    },
                    u.decoded_bytes(),
                ))
            } else if let Some(ref_val) = req.body.get("input_reference").filter(|v| !v.is_null()) {
                data_uris_to_uploads(std::slice::from_ref(ref_val))
                    .into_iter()
                    .next()
                    .map(|u| (u.content_type.clone(), u.decoded_bytes()))
            } else {
                None
            };
            let notes = collect_not_forwarded(
                &req.body,
                &[
                    "prompt",
                    "seconds",
                    "size",
                    "aspect_ratio",
                    "resolution",
                    "negative_prompt",
                    "seed",
                    "input_reference",
                    "video",
                ],
                size_nf,
            );
            Ok(WireBody {
                json: Some(veo_lro_request(
                    &prompt_text(req),
                    (!params.is_empty()).then_some(&params),
                    owned_image
                        .as_ref()
                        .map(|(m, b)| (m.as_str(), b.as_slice())),
                )),
                not_forwarded: notes,
                adaptations,
                ..WireBody::default()
            })
        }
        MEDIA_SHAPE_MISTRAL_OCR => {
            let mut raw_body = req.body.clone();
            if req.multipart || !req.uploads.is_empty() {
                if let Some(pages_val) = raw_body.get("pages").cloned() {
                    match parse_ocr_pages_form(&pages_val) {
                        Some(parsed) => {
                            raw_body.insert("pages".to_string(), parsed);
                        }
                        None => {
                            raw_body.remove("pages");
                        }
                    }
                }
                if let Some(inc) = raw_body.get("include_image_base64").cloned() {
                    raw_body.insert("include_image_base64".to_string(), from_form_value(&inc));
                }
            }
            let data_uri = req.uploads.first().map(MediaUploadInput::data_uri);
            let adaptations = if !req.uploads.is_empty() {
                vec!["encoding:multipart->json".to_string()]
            } else {
                Vec::new()
            };
            let notes = collect_not_forwarded(
                &raw_body,
                &[
                    "file",
                    "document",
                    "document_url",
                    "image_url",
                    "pages",
                    "include_image_base64",
                ],
                Vec::new(),
            );
            Ok(WireBody {
                json: Some(mistral_ocr_request(
                    &raw_body,
                    &req.provider_model,
                    data_uri.as_deref(),
                )),
                not_forwarded: notes,
                adaptations,
                ..WireBody::default()
            })
        }
        MEDIA_SHAPE_GEMINI_NATIVE_OCR => {
            let (mime, bytes) = if let Some(u) = req.uploads.first() {
                (
                    Some(if u.content_type.is_empty() {
                        "image/png".to_string()
                    } else {
                        u.content_type.clone()
                    }),
                    Some(u.decoded_bytes()),
                )
            } else {
                (None, None)
            };
            let adaptations = if !req.uploads.is_empty() {
                vec!["encoding:multipart->json".to_string()]
            } else {
                Vec::new()
            };
            let notes = collect_not_forwarded(
                &req.body,
                &[
                    "file",
                    "document",
                    "document_url",
                    "image_url",
                    "prompt",
                    "output_format",
                ],
                Vec::new(),
            );
            Ok(WireBody {
                json: Some(gemini_ocr_request(
                    &req.body,
                    bytes.as_deref(),
                    mime.as_deref(),
                    None,
                )),
                not_forwarded: notes,
                adaptations,
                ..WireBody::default()
            })
        }
        MEDIA_SHAPE_VISION_OCR_CHAT => {
            let (data_uri, filename) = if let Some(u) = req.uploads.first() {
                (
                    Some(u.data_uri()),
                    if u.filename.is_empty() {
                        "document.pdf".to_string()
                    } else {
                        u.filename.clone()
                    },
                )
            } else {
                (None, "document.pdf".to_string())
            };
            let adaptations = if !req.uploads.is_empty() {
                vec!["encoding:multipart->json".to_string()]
            } else {
                Vec::new()
            };
            let notes = collect_not_forwarded(
                &req.body,
                &[
                    "file",
                    "document",
                    "document_url",
                    "image_url",
                    "prompt",
                    "output_format",
                ],
                Vec::new(),
            );
            Ok(WireBody {
                json: Some(vision_chat_ocr_request(
                    &req.body,
                    &req.provider_model,
                    data_uri.as_deref(),
                    None,
                    &filename,
                )),
                not_forwarded: notes,
                adaptations,
                ..WireBody::default()
            })
        }
        other => Err(format!("unknown media shape '{other}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_normalisation_parity() {
        assert_eq!(normalise_status("pending"), "queued");
        assert_eq!(normalise_status("submitted"), "queued");
        assert_eq!(normalise_status("processing"), "in_progress");
        assert_eq!(normalise_status("running"), "in_progress");
        assert_eq!(normalise_status("succeeded"), "completed");
        assert_eq!(normalise_status("cancelled"), "failed");
        assert_eq!(normalise_status("custom_state"), "custom_state");
    }

    #[test]
    fn multipart_content_length_matches_rendered_bytes() {
        let fields = vec![
            MultipartField {
                name: "model".to_string(),
                value: "gpt-image-1".to_string(),
            },
            MultipartField {
                name: "prompt".to_string(),
                value: "draw a cat".to_string(),
            },
        ];
        let uploads = vec![MediaUploadInput {
            field: "image".to_string(),
            filename: "cat\".png".to_string(),
            content_type: "image/png".to_string(),
            data_b64: encode_b64(b"\x89PNG\r\n\x1a\n1234"),
        }];
        let spec = build_multipart_spec(fields, &uploads, Some("deadbeefboundary"));
        let rendered = render_multipart_body(&spec);
        assert_eq!(spec.content_length, rendered.len());
    }

    #[test]
    fn lenient_base64_chatgpt_created_fallback_and_ocr_negative_guard() {
        // Non-canonical trailing bits ('AQ==' vs 'AR==') still decode like Python validate=False.
        assert_eq!(decode_b64_lenient("AR=="), Some(vec![1]));

        let b64 = STANDARD.encode(b"\x89PNG\r\n\x1a\n1234");
        let sse = format!(
            "data: {{\"type\":\"response.completed\",\"response\":{{\"status\":\"completed\",\"output\":[{{\"type\":\"image_generation_call\",\"result\":\"{b64}\"}}]}}}}\n\n"
        );
        let ans = parse_chatgpt_oauth_image_answer(sse.as_bytes(), None).unwrap();
        let created = ans.body_json["created"].as_i64().unwrap_or(0);
        assert!(created > 1_700_000_000);

        let ocr_body = json!({
            "pages": [{"markdown": "hello"}],
            "usage_info": {"pages_processed": -5}
        })
        .to_string();
        let ocr = parse_mistral_ocr_answer(ocr_body.as_bytes()).unwrap();
        assert_eq!(ocr.pages_processed, Some(1));
    }
}

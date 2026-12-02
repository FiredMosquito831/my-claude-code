//! Media parameter refusal parsing, intra-attempt recovery ladder, safe refusal
//! classification without improper credential benching, and video job polling state machine.
//!
//! 100% parity with:
//! - `providers/media/param_refusal.py`
//! - `providers/media/recovery.py`
//! - `providers/media/refusal.py`
//! - `api/media_video_routes.py` & `mcp_media/server.py` (video job polling & content routing)
//!
//! Strictly IV.6-compliant: zero model-name comparisons or vendor literals.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::payloads::{
    STATUS_COMPLETED, STATUS_FAILED, UpstreamJob, aspect_to_default_size, exact_size_to_aspect,
    gemini_operation, is_upload_translatable_operation, parse_job, translate_size_and_aspect,
    video_object,
};
use crate::rails::{
    FACT_MEDIA_ENCODING_REFUSED, FACT_MEDIA_ENDPOINT_REFUSED, FACT_MEDIA_PARAM_ENUM,
    FACT_MEDIA_PARAM_REFUSED, MEDIA_ENCODING_JSON, MEDIA_ENCODING_MULTIPART,
    MEDIA_OPERATION_VIDEO_CONTENT, MEDIA_SHAPE_OPENAI_IMAGES, MEDIA_SHAPE_OPENAI_SPEECH,
    MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS, MEDIA_SHAPE_OPENAI_VIDEOS, MediaOperationOverride,
    MediaOverridesDocument, MediaSurface, ResolvedMediaEndpointLadder, effective_media_override,
    fallback_operation_for, surface_key, surfaces_for,
};

pub const REQUIRED: &str = "required";
pub const REFUSED: &str = "refused";

const MAX_BODY_BYTES: usize = 64 * 1024;

pub const LOSSLESS_STRIPPABLE_PARAMS: &[&str] = &["response_format"];

pub const OPTIONAL_STRIPPABLE_PARAMS: &[&str] = &[
    "response_format",
    "style",
    "quality",
    "n",
    "partial_images",
    "image_config",
    "user",
    "stream_options",
    "negative_prompt",
    "moderation",
    "background",
    "output_compression",
];

pub const CORE_PROTECTED_PARAMS: &[&str] = &[
    "model",
    "prompt",
    "input",
    "file",
    "image",
    "images",
    "document",
    "document_url",
    "image_url",
    "mask",
];

pub fn is_passthrough_shape(shape: &str) -> bool {
    matches!(
        shape,
        MEDIA_SHAPE_OPENAI_IMAGES
            | MEDIA_SHAPE_OPENAI_SPEECH
            | MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS
            | MEDIA_SHAPE_OPENAI_VIDEOS
    )
}

static STRUCTURED_FIELD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$").expect("structured field regex"));
static REQUIRED_WORDS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\brequired\b|\bmissing\b|\bmandatory\b").expect("req words"));
static REFUSED_WORDS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\bnot\s+(?:supported|allowed|permitted|accepted|recogni[sz]ed)\b|\bunsupported\b|\bunknown\b|\bunrecogni[sz]ed\b|\bunexpected\b|\bextra\b|\bforbidden\b",
    )
    .expect("refused words")
});

static SENTENCE_REQUIRED_1: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"^\s*['"`]?(?P<field>[a-z_][a-z0-9_]{0,63})['"`]?\s+(?:is|are)\s+(?:a\s+)?required\b"#,
    )
    .expect("sentence req 1")
});
static SENTENCE_REQUIRED_2: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)\bmissing\s+(?:the\s+)?required\s+(?:parameter|field|argument|property)s?\s*:?\s*['"`]?(?P<field>[a-z_][a-z0-9_]{0,63})['"`]?"#,
    )
    .expect("sentence req 2")
});
static SENTENCE_REFUSED_1: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"^\s*['"`]?(?P<field>[a-z_][a-z0-9_]{0,63})['"`]?\s+(?:is|are)\s+not\s+(?:supported|allowed|permitted|accepted)\b"#,
    )
    .expect("sentence ref 1")
});
static SENTENCE_REFUSED_2: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)\b(?:unsupported|unknown|unrecogni[sz]ed|unexpected)\s+(?:request\s+)?(?:parameter|field|argument|property)s?(?:\s+supplied)?\s*:?\s*['"`]?(?P<field>[a-z_][a-z0-9_]{0,63})['"`]?"#,
    )
    .expect("sentence ref 2")
});

static ENUM_PATTERN_1: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:must|should)\s+be\s+one\s+of\s*:?\s*(?P<values>[^\n.;]+)")
        .expect("enum pat 1")
});
static ENUM_PATTERN_2: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(?:expected|allowed|supported|valid)\s+(?:one\s+of\s*:?\s*|(?:values|options|sizes|durations|formats)\s*(?:are|:)\s*)(?P<values>[^\n.;]+)",
    )
    .expect("enum pat 2")
});
static ENUM_PATTERN_3: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)^\s*['"`]?(?P<field>[a-z_][a-z0-9_]{0,63})['"`]?\s+(?:must|should)\s+be\s+(?P<values>(?:['"`]?[A-Za-z0-9_.:/-]+['"`]?(?:\s*(?:,|or|\|)\s*)+)+['"`]?[A-Za-z0-9_.:/-]+['"`]?)"#,
    )
    .expect("enum pat 3")
});
static SENTENCE_ENUM_FIELD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"^\s*['"`]?(?P<field>[a-z_][a-z0-9_]{0,63})['"`]?\s+(?:must|should|can|expected|is)\b"#,
    )
    .expect("sentence enum field")
});
static TRAILING_PAREN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s*\([^)]*\)\s*$").expect("trailing paren"));
static ENUM_SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\s*(?:,|\||\bor\b)\s*").expect("enum split"));

static SURFACE_SHAPED_TEXT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)use\s+(?::?(?:generatecontent|predictlongrunning|predict)\b|/[\w/:-]+)|not\s+supported\s+(?:on|for)\s+(?:this\s+endpoint|/\S+)|(?:wrong|invalid|unsupported|unknown)\s+(?:endpoint|path|url|route|method)|method\s+not\s+allowed|unrecogni[sz]ed\s+request\s+url|does\s+not\s+support\s+(?:this\s+endpoint|/[\w/:-]+)",
    )
    .expect("surface shaped")
});

static MULTIPART_REFUSED_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)multipart(?:/form-data)?\s+(?:is\s+)?not\s+(?:supported|accepted|allowed)|does\s+not\s+support\s+multipart(?:/form-data)?|unsupported\s+(?:content[- ]type|media\s+type).*multipart|(?:only\s+supports?|expects?|expected|must\s+(?:be|use)|requires?|need(?:s)?|please\s+send)\s+(?:a\s+)?(?:content[- ]type[:=\s]+)?application/json|(?:content[- ]type|media\s+type)\s+(?:must\s+be|should\s+be|is)\s+application/json|(?:please\s+)?send\s+(?:a\s+)?json\s+(?:request\s+)?body|json\s+(?:body|payload)\s+(?:is\s+)?required",
    )
    .expect("multipart refused")
});
static JSON_REFUSED_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(?:application/json|json(?:\s+body)?)\s+(?:is\s+)?not\s+(?:supported|accepted|allowed)|does\s+not\s+support\s+(?:application/json|json\s+(?:body|payload|requests?))|unsupported\s+(?:content[- ]type|media\s+type).*(?:application/json|\bjson\b)|(?:only\s+supports?|expects?|expected|must\s+(?:be|use)|requires?|need(?:s)?|please\s+send)\s+(?:a\s+)?(?:content[- ]type[:=\s]+)?multipart/form-data|(?:content[- ]type|media\s+type)\s+(?:must\s+be|should\s+be|is)\s+multipart/form-data|multipart/form-data\s+(?:(?:body|payload)\s+)?(?:is\s+)?required|(?:please\s+)?send\s+(?:a\s+)?multipart(?:/form-data)?\s+(?:request\s+)?body",
    )
    .expect("json refused")
});
static JSON_SYNTAX_ERROR_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(?:invalid\s+json|json\s+decode\s+error|malformed\s+json|unexpected\s+token|json\s+parse\s+error|expecting\s+value)\b",
    )
    .expect("json syntax err")
});

// ---------------------------------------------------------------------------
// Parameter Refusal Parsing (`providers/media/param_refusal.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamRefusal {
    pub direction: String,
    pub field: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamEnumRefusal {
    pub field: String,
    pub allowed: Vec<String>,
    pub message: String,
}

struct Said {
    param: String,
    message: String,
    kind_word: String,
}

fn trim_str(val: Option<&Value>) -> String {
    val.and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or("")
        .to_string()
}

fn extract_statements(document: &Value) -> Vec<Said> {
    let Some(doc) = document.as_object() else {
        return Vec::new();
    };
    let mut said = Vec::new();
    if let Some(error) = doc.get("error") {
        if let Some(err_obj) = error.as_object() {
            said.push(Said {
                param: trim_str(err_obj.get("param")),
                message: trim_str(err_obj.get("message")),
                kind_word: String::new(),
            });
        } else if let Some(s) = error.as_str() {
            said.push(Said {
                param: String::new(),
                message: s.trim().to_string(),
                kind_word: String::new(),
            });
        }
    }
    let mut param = trim_str(doc.get("param"));
    if param.is_empty()
        && let Some(data_obj) = doc.get("data").and_then(Value::as_object)
    {
        param = trim_str(data_obj.get("param"));
    }
    let message = trim_str(doc.get("message"));
    if !param.is_empty() || !message.is_empty() {
        said.push(Said {
            param,
            message,
            kind_word: String::new(),
        });
    }
    if let Some(detail) = doc.get("detail") {
        if let Some(entries) = detail.as_array() {
            for entry in entries {
                let Some(eobj) = entry.as_object() else {
                    continue;
                };
                if let Some(loc) = eobj.get("loc").and_then(Value::as_array)
                    && !loc.is_empty()
                    && let Some(last) = loc.last().and_then(Value::as_str)
                {
                    let valid_prefix =
                        loc.len() == 1 || (loc.len() == 2 && loc[0].as_str() == Some("body"));
                    if valid_prefix {
                        said.push(Said {
                            param: last.to_string(),
                            message: trim_str(eobj.get("msg")),
                            kind_word: trim_str(eobj.get("type")),
                        });
                    }
                }
            }
        } else if let Some(s) = detail.as_str() {
            said.push(Said {
                param: String::new(),
                message: s.trim().to_string(),
                kind_word: String::new(),
            });
        }
    }
    said
}

fn statement_direction(said: &Said) -> Option<(&'static str, String)> {
    if !said.param.is_empty() {
        if !STRUCTURED_FIELD_RE.is_match(&said.param) {
            return None;
        }
        if matches!(said.kind_word.as_str(), "missing" | "value_error.missing") {
            return Some((REQUIRED, said.param.clone()));
        }
        if matches!(
            said.kind_word.as_str(),
            "extra_forbidden" | "value_error.extra"
        ) {
            return Some((REFUSED, said.param.clone()));
        }
        if !said.kind_word.is_empty() {
            return None;
        }
        if REQUIRED_WORDS_RE.is_match(&said.message) {
            return Some((REQUIRED, said.param.clone()));
        }
        if REFUSED_WORDS_RE.is_match(&said.message) {
            return Some((REFUSED, said.param.clone()));
        }
        return None;
    }
    for pat in [&*SENTENCE_REQUIRED_1, &*SENTENCE_REQUIRED_2] {
        if let Some(caps) = pat.captures(&said.message)
            && let Some(f) = caps.name("field")
        {
            return Some((REQUIRED, f.as_str().to_string()));
        }
    }
    for pat in [&*SENTENCE_REFUSED_1, &*SENTENCE_REFUSED_2] {
        if let Some(caps) = pat.captures(&said.message)
            && let Some(f) = caps.name("field")
        {
            return Some((REFUSED, f.as_str().to_string()));
        }
    }
    None
}

pub fn param_refusals(
    status_code: u16,
    content: &[u8],
    sent: &HashSet<String>,
    renames: &HashMap<String, String>,
) -> Vec<ParamRefusal> {
    if !(400..500).contains(&status_code)
        || matches!(status_code, 401 | 402 | 403 | 404 | 407 | 408 | 429)
    {
        return Vec::new();
    }
    if content.is_empty() || content.len() > MAX_BODY_BYTES {
        return Vec::new();
    }
    let Ok(document) = serde_json::from_slice::<Value>(content) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    let mut seen = HashSet::new();
    for said in extract_statements(&document) {
        let Some((direction, wire_field)) = statement_direction(&said) else {
            continue;
        };
        let field = renames.get(&wire_field).cloned().unwrap_or(wire_field);
        if field == "model" {
            continue;
        }
        if direction == REFUSED && !sent.contains(&field) {
            continue;
        }
        if direction == REQUIRED && sent.contains(&field) {
            continue;
        }
        let key = (direction.to_string(), field.clone());
        if !seen.insert(key) {
            continue;
        }
        let msg = if said.message.is_empty() {
            said.param
        } else {
            said.message
        };
        found.push(ParamRefusal {
            direction: direction.to_string(),
            field,
            message: msg,
        });
    }
    found
}

fn split_enum_tokens(raw_values: &str) -> Vec<String> {
    let stripped = raw_values
        .trim()
        .trim_matches(|c| matches!(c, '[' | ']' | '(' | ')'));
    let no_paren = TRAILING_PAREN_RE.replace(stripped, "");
    let cleaned = no_paren.trim();
    if cleaned.is_empty() {
        return Vec::new();
    }
    let mut tokens = Vec::new();
    for part in ENUM_SPLIT_RE.split(cleaned) {
        let token = part
            .trim()
            .trim_matches(|c| matches!(c, '`' | '\'' | '"' | '.' | ',' | ';' | ':' | ' '));
        if token.is_empty() || token.len() > 64 || token.contains(' ') {
            continue;
        }
        let owned = token.to_string();
        if !tokens.contains(&owned) {
            tokens.push(owned);
        }
    }
    if tokens.len() >= 2 {
        tokens
    } else {
        Vec::new()
    }
}

pub fn parse_param_enum_refusal(
    status_code: u16,
    content: &[u8],
    sent: &HashSet<String>,
    renames: &HashMap<String, String>,
    require_sent: bool,
) -> Vec<ParamEnumRefusal> {
    if status_code != 400 && status_code != 422 {
        return Vec::new();
    }
    if content.is_empty() || content.len() > MAX_BODY_BYTES {
        return Vec::new();
    }
    let Ok(document) = serde_json::from_slice::<Value>(content) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    let mut seen = HashSet::new();
    for said in extract_statements(&document) {
        if said.message.is_empty() {
            continue;
        }
        let mut wire_field = if STRUCTURED_FIELD_RE.is_match(&said.param) {
            said.param.clone()
        } else {
            String::new()
        };
        if wire_field.is_empty()
            && let Some(caps) = SENTENCE_ENUM_FIELD_RE.captures(&said.message)
            && let Some(f) = caps.name("field")
        {
            wire_field = f.as_str().to_string();
        }
        if wire_field.is_empty() {
            continue;
        }
        let field = renames.get(&wire_field).cloned().unwrap_or(wire_field);
        if field == "model" || seen.contains(&field) {
            continue;
        }
        if require_sent && !sent.contains(&field) {
            continue;
        }
        let mut allowed = Vec::new();
        for pat in [&*ENUM_PATTERN_1, &*ENUM_PATTERN_2, &*ENUM_PATTERN_3] {
            if let Some(caps) = pat.captures(&said.message)
                && let Some(vals) = caps.name("values")
            {
                allowed = split_enum_tokens(vals.as_str());
                if !allowed.is_empty() {
                    break;
                }
            }
        }
        if allowed.is_empty() {
            continue;
        }
        seen.insert(field.clone());
        found.push(ParamEnumRefusal {
            field,
            allowed,
            message: said.message,
        });
    }
    found
}

pub fn is_media_surface_shaped_failure(status_code: u16, content: &[u8]) -> bool {
    if matches!(status_code, 404 | 405 | 501) {
        return true;
    }
    if !matches!(status_code, 400 | 422 | 500) {
        return false;
    }
    if content.is_empty() || content.len() > MAX_BODY_BYTES {
        return false;
    }
    let text = String::from_utf8_lossy(content);
    SURFACE_SHAPED_TEXT_RE.is_match(&text)
}

pub fn is_media_encoding_refusal(
    status_code: u16,
    content: &[u8],
    sent_encoding: Option<&str>,
) -> Option<&'static str> {
    if !matches!(status_code, 400 | 415 | 422) {
        return None;
    }
    let bounded = &content[..content.len().min(MAX_BODY_BYTES)];
    let text = String::from_utf8_lossy(bounded);
    if status_code != 415 && JSON_SYNTAX_ERROR_RE.is_match(&text) {
        return None;
    }
    if matches!(sent_encoding, None | Some("multipart")) && MULTIPART_REFUSED_RE.is_match(&text) {
        return Some("multipart");
    }
    if matches!(sent_encoding, None | Some("json")) && JSON_REFUSED_RE.is_match(&text) {
        return Some("json");
    }
    if status_code == 415 {
        return match sent_encoding {
            Some("multipart") => Some("multipart"),
            Some("json") => Some("json"),
            _ => None,
        };
    }
    None
}

// ---------------------------------------------------------------------------
// Safe Recovery Verdict & Preflight / Intra-attempt Recovery (`providers/media/recovery.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LearnedFactAction {
    pub fact_kind: String,
    pub value: Value,
    pub detail: String,
    pub evidence: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaRecoveryStep {
    pub kind: String,
    pub surface: MediaSurface,
    pub body: Map<String, Value>,
    pub encoding_override: Option<String>,
    pub adaptations: Vec<String>,
    pub learned_facts: Vec<LearnedFactAction>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaRefusalClassification {
    pub refusals: Vec<ParamRefusal>,
    pub enum_refusals: Vec<ParamEnumRefusal>,
    pub surface_shaped: bool,
    pub encoding_refused: Option<String>,
    pub verdict: String,
    pub should_bench_credential: bool,
    pub recovery_step: Option<MediaRecoveryStep>,
}

fn nearest_enum_value(current: &Value, allowed: &[String]) -> Option<String> {
    if allowed.is_empty() {
        return None;
    }
    let current_str = match current {
        Value::String(s) => s.trim().to_string(),
        other => other.to_string(),
    };
    for candidate in allowed {
        if candidate.eq_ignore_ascii_case(&current_str) {
            return Some(candidate.clone());
        }
    }
    if let Ok(current_num) = current_str.parse::<f64>() {
        let mut best: Option<(f64, &String)> = None;
        for candidate in allowed {
            if let Ok(c_num) = candidate.parse::<f64>() {
                let diff = (c_num - current_num).abs();
                if best.is_none_or(|(b_diff, _)| diff < b_diff) {
                    best = Some((diff, candidate));
                }
            }
        }
        if let Some((_, b)) = best {
            return Some(b.clone());
        }
    }
    allowed.first().cloned()
}

fn is_core_protected(field: &str) -> bool {
    CORE_PROTECTED_PARAMS.contains(&field)
}

fn is_optional_strippable(field: &str) -> bool {
    OPTIONAL_STRIPPABLE_PARAMS.contains(&field)
}

fn collect_param_facts(
    learned_facts: &[Value],
    provider_id: &str,
    model_id: &str,
    model_ref: &str,
    operation: &str,
) -> (
    HashSet<String>,
    HashMap<String, Vec<String>>,
    HashSet<String>,
) {
    let fp = provider_id.trim().to_lowercase();
    let fm = model_id.trim().to_lowercase();
    let fr = model_ref.trim().to_lowercase();
    let op_prefix = format!("{operation}:");

    let mut refused_fields = HashSet::new();
    let mut enums = HashMap::new();
    let mut refused_encodings = HashSet::new();

    for fact in learned_facts {
        let Some(fobj) = fact.as_object() else {
            continue;
        };
        if fobj
            .get("retired")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            || fobj.get("stale").and_then(Value::as_bool).unwrap_or(false)
        {
            continue;
        }
        let fact_provider = fobj
            .get("provider_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if !fp.is_empty() && fact_provider.to_lowercase() != fp {
            continue;
        }
        let fact_model = fobj
            .get("model_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let ffm = fact_model.to_lowercase();
        if fact_model != "*" && ffm != fm && ffm != fr {
            continue;
        }
        let kind = fobj
            .get("fact_kind")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let detail = fobj
            .get("detail")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let Some(item) = detail.strip_prefix(&op_prefix).map(str::trim) else {
            continue;
        };
        if item.is_empty() {
            continue;
        }
        let val = fobj.get("value");
        let truthy = val.is_some_and(|v| match v {
            Value::Bool(b) => *b,
            Value::Null => false,
            Value::Number(n) => n.as_f64() != Some(0.0),
            Value::String(s) => !s.is_empty(),
            Value::Array(a) => !a.is_empty(),
            Value::Object(o) => !o.is_empty(),
        });
        if kind == FACT_MEDIA_PARAM_REFUSED && truthy {
            refused_fields.insert(item.to_string());
        } else if kind == FACT_MEDIA_PARAM_ENUM
            && let Some(arr) = val.and_then(Value::as_array)
        {
            let vals: Vec<String> = arr
                .iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect();
            if !vals.is_empty() {
                enums.insert(item.to_string(), vals);
            }
        } else if kind == FACT_MEDIA_ENCODING_REFUSED && truthy {
            refused_encodings.insert(item.to_string());
        }
    }

    (refused_fields, enums, refused_encodings)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreflightResult {
    pub body: Map<String, Value>,
    pub encoding_override: Option<String>,
    pub adaptations: Vec<String>,
}

pub struct MediaPreflightInput<'a> {
    pub provider_id: &'a str,
    pub model_id: &'a str,
    pub model_ref: &'a str,
    pub operation: &'a str,
    pub body_in: &'a Map<String, Value>,
    pub has_uploads: bool,
    pub multipart: bool,
    pub initial_encoding_override: Option<&'a str>,
    pub surface: &'a MediaSurface,
    pub mode: &'a str,
    pub approximate_mapping: bool,
    pub learned_facts: &'a [Value],
    pub overrides_doc: Option<&'a MediaOverridesDocument>,
    pub direct_override: Option<&'a MediaOperationOverride>,
}

pub fn apply_media_preflight(input: &MediaPreflightInput<'_>) -> PreflightResult {
    let provider_id = input.provider_id;
    let model_id = input.model_id;
    let model_ref = input.model_ref;
    let operation = input.operation;
    let body_in = input.body_in;
    let has_uploads = input.has_uploads;
    let multipart = input.multipart;
    let initial_encoding_override = input.initial_encoding_override;
    let surface = input.surface;
    let mode = input.mode;
    let approximate_mapping = input.approximate_mapping;
    let learned_facts = input.learned_facts;
    let overrides_doc = input.overrides_doc;
    let direct_override = input.direct_override;
    let mut body = body_in.clone();
    let mut adaptations = Vec::new();
    let fallback_op = fallback_operation_for(operation);

    let (resolved_override, fallback_override) = if let Some(ov) = direct_override {
        (Some(ov.clone()), None)
    } else if let Some(doc) = overrides_doc {
        let r = effective_media_override(Some(doc), model_ref, operation);
        let fb = if let Some(fb_op) = fallback_op
            && surface.operation == fb_op
        {
            Some(effective_media_override(Some(doc), model_ref, fb_op))
        } else {
            None
        };
        (Some(r), fb)
    } else {
        (None, None)
    };

    if let Some(ov) = &resolved_override
        && !ov.is_empty()
    {
        for unset_key in &ov.unset_params {
            if !is_core_protected(unset_key) && body.contains_key(unset_key) {
                body.remove(unset_key);
                adaptations.push(format!("override:unset:{unset_key}"));
            }
        }
        for (def_key, def_val) in &ov.param_defaults {
            if !is_core_protected(def_key) && !body.contains_key(def_key) {
                body.insert(def_key.clone(), def_val.clone());
                adaptations.push(format!("override:default:{def_key}"));
            }
        }
    }

    let explicit_encoding = resolved_override
        .as_ref()
        .and_then(|o| o.encoding.clone())
        .or_else(|| fallback_override.as_ref().and_then(|o| o.encoding.clone()));

    let mut encoding_override = initial_encoding_override.map(ToString::to_string);
    if let Some(exp) = &explicit_encoding {
        encoding_override = Some(exp.clone());
        adaptations.push(format!("override:encoding:{exp}"));
    }

    if mode != "off" && is_passthrough_shape(&surface.shape) {
        let (refused_fields, enums, mut refused_encodings) =
            collect_param_facts(learned_facts, provider_id, model_id, model_ref, operation);
        if refused_encodings.is_empty()
            && let Some(fb_op) = fallback_op
            && surface.operation == fb_op
        {
            let (_, _, fb_enc) =
                collect_param_facts(learned_facts, provider_id, model_id, model_ref, fb_op);
            refused_encodings = fb_enc;
        }
        if explicit_encoding.is_none() && !refused_encodings.is_empty() {
            let client_is_form = has_uploads || multipart;
            if refused_encodings.contains(MEDIA_ENCODING_MULTIPART)
                && !refused_encodings.contains(MEDIA_ENCODING_JSON)
            {
                encoding_override = Some(MEDIA_ENCODING_JSON.to_string());
                if client_is_form {
                    adaptations.push("encoding:multipart->json".to_string());
                }
            } else if refused_encodings.contains(MEDIA_ENCODING_JSON)
                && !refused_encodings.contains(MEDIA_ENCODING_MULTIPART)
            {
                encoding_override = Some(MEDIA_ENCODING_MULTIPART.to_string());
                if !client_is_form {
                    adaptations.push("encoding:json->multipart".to_string());
                }
            }
        }
        if refused_fields.contains("response_format")
            && body.get("response_format").and_then(Value::as_str) == Some("b64_json")
        {
            body.remove("response_format");
            adaptations.push("stripped:response_format(b64_json)".to_string());
        }

        if refused_fields.contains("size")
            && let Some(raw_size) = body.get("size").and_then(Value::as_str)
        {
            let norm = raw_size.trim().to_ascii_lowercase();
            if exact_size_to_aspect(&norm).is_some() || approximate_mapping {
                let (new_body, size_adapt, _) = translate_size_and_aspect(
                    &body,
                    &["aspect_ratio", "resolution"],
                    approximate_mapping,
                );
                body = new_body;
                adaptations.extend(size_adapt);
            }
        } else if refused_fields.contains("aspect_ratio")
            && let Some(raw_aspect) = body.get("aspect_ratio").and_then(Value::as_str)
        {
            let trimmed = raw_aspect.trim();
            if aspect_to_default_size(trimmed).is_some() || approximate_mapping {
                let (new_body, aspect_adapt, _) =
                    translate_size_and_aspect(&body, &["size"], approximate_mapping);
                body = new_body;
                adaptations.extend(aspect_adapt);
            }
        }

        if mode == "strip_optional" {
            let mut sorted_refused: Vec<&String> = refused_fields.iter().collect();
            sorted_refused.sort();
            for fname in sorted_refused {
                if is_optional_strippable(fname)
                    && !is_core_protected(fname)
                    && body.contains_key(fname)
                {
                    body.remove(fname);
                    adaptations.push(format!("stripped:{fname}"));
                }
            }
            if approximate_mapping {
                for (fname, allowed) in &enums {
                    if is_core_protected(fname) || !body.contains_key(fname) {
                        continue;
                    }
                    let current = body.get(fname).expect("checked contains_key").clone();
                    let cur_str = match &current {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    if allowed.contains(&cur_str) {
                        continue;
                    }
                    if let Some(clamped) = nearest_enum_value(&current, allowed)
                        && clamped != cur_str
                    {
                        let new_val = if current.is_i64()
                            && clamped.chars().all(|c| c.is_ascii_digit())
                            && let Ok(n) = clamped.parse::<i64>()
                        {
                            Value::from(n)
                        } else {
                            Value::String(clamped.clone())
                        };
                        body.insert(fname.clone(), new_val);
                        adaptations.push(format!("clamped:{fname}({cur_str}->{clamped})"));
                    }
                }
            }
        }
    }

    PreflightResult {
        body,
        encoding_override,
        adaptations,
    }
}

fn surface_supports_request_basic(
    surface: &MediaSurface,
    operation: &str,
    stream: bool,
    has_uploads: bool,
    body: &Map<String, Value>,
) -> bool {
    if stream && !surface.stream {
        return false;
    }
    if has_uploads
        && surface.encoding.as_deref() == Some(MEDIA_ENCODING_JSON)
        && !is_upload_translatable_operation(operation)
    {
        return false;
    }
    if let Some(fmts) = &surface.formats
        && let Some(named) = body.get("response_format").and_then(Value::as_str)
        && !named.is_empty()
    {
        return fmts.iter().any(|f| f == named);
    }
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassifyRefusalInput {
    pub status_code: u16,
    pub body: String,
    #[serde(default)]
    pub operation: String,
    #[serde(default)]
    pub sent_fields: Vec<String>,
    #[serde(default)]
    pub renames: HashMap<String, String>,
    #[serde(default)]
    pub sent_encoding: Option<String>,
    #[serde(default = "default_true")]
    pub require_sent: bool,
    #[serde(default)]
    pub surface: Option<MediaSurface>,
    #[serde(default)]
    pub candidate_ladder: Option<ResolvedMediaEndpointLadder>,
    #[serde(default)]
    pub tried_shapes: Vec<(String, String, String)>,
    #[serde(default = "default_lossless")]
    pub mode: String,
    #[serde(default)]
    pub approximate_mapping: bool,
    #[serde(default)]
    pub current_body: Option<Map<String, Value>>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub has_uploads: bool,
    #[serde(default)]
    pub is_pinned: bool,
    #[serde(default)]
    pub tried_encodings: Vec<String>,
    #[serde(default)]
    pub tried_param_retry: bool,
}

fn default_true() -> bool {
    true
}

fn default_lossless() -> String {
    "lossless".to_string()
}

pub fn classify_and_plan_refusal(input: &ClassifyRefusalInput) -> MediaRefusalClassification {
    let content = input.body.as_bytes();
    let mut sent_set: HashSet<String> = input.sent_fields.iter().cloned().collect();
    if let Some(cb) = &input.current_body {
        for k in cb.keys() {
            sent_set.insert(k.clone());
        }
        sent_set.insert("model".to_string());
    }
    let renames_back: HashMap<String, String> = if !input.renames.is_empty() {
        input.renames.clone()
    } else if let Some(s) = &input.surface {
        s.renames
            .iter()
            .map(|(client, wire)| (wire.clone(), client.clone()))
            .collect()
    } else {
        HashMap::new()
    };

    let refusals = param_refusals(input.status_code, content, &sent_set, &renames_back);
    let enum_refusals = parse_param_enum_refusal(
        input.status_code,
        content,
        &sent_set,
        &renames_back,
        input.require_sent,
    );
    let surface_shaped = is_media_surface_shaped_failure(input.status_code, content);
    let encoding_refused =
        is_media_encoding_refusal(input.status_code, content, input.sent_encoding.as_deref())
            .map(ToString::to_string);

    let mut recovery_step: Option<MediaRecoveryStep> = None;
    if let (Some(surface), Some(current_body)) = (&input.surface, &input.current_body) {
        let tried_set: HashSet<(String, String, String)> =
            input.tried_shapes.iter().cloned().collect();
        let tried_enc_set: HashSet<&str> =
            input.tried_encodings.iter().map(String::as_str).collect();
        let evidence: String =
            String::from_utf8_lossy(&content[..content.len().min(400)]).into_owned();

        // 1) Wrong-endpoint ladder step
        if !input.is_pinned
            && let Some(ladder) = &input.candidate_ladder
            && ladder.candidates.len() > 1
            && surface_shaped
        {
            for cand in &ladder.candidates {
                let ident = (
                    surface_key(&cand.surface).to_string(),
                    cand.surface.shape.clone(),
                    cand.surface.path.clone(),
                );
                if tried_set.contains(&ident) {
                    continue;
                }
                if !surface_supports_request_basic(
                    &cand.surface,
                    &input.operation,
                    input.stream,
                    input.has_uploads,
                    current_body,
                ) {
                    continue;
                }
                recovery_step = Some(MediaRecoveryStep {
                    kind: "endpoint".to_string(),
                    surface: cand.surface.clone(),
                    body: current_body.clone(),
                    encoding_override: None,
                    adaptations: vec![format!(
                        "endpoint:{}->{}",
                        surface_key(surface),
                        surface_key(&cand.surface)
                    )],
                    learned_facts: vec![LearnedFactAction {
                        fact_kind: FACT_MEDIA_ENDPOINT_REFUSED.to_string(),
                        value: Value::Bool(true),
                        detail: format!("{}:{}", input.operation, surface_key(surface)),
                        evidence: evidence.clone(),
                    }],
                });
                break;
            }
        }

        // 2) Multipart <-> JSON encoding refusal retry
        if recovery_step.is_none()
            && is_passthrough_shape(&surface.shape)
            && let Some(ref_enc) = &encoding_refused
        {
            let can_encode_json =
                !input.has_uploads || is_upload_translatable_operation(&input.operation);
            if ref_enc == MEDIA_ENCODING_MULTIPART
                && !tried_enc_set.contains(MEDIA_ENCODING_JSON)
                && can_encode_json
            {
                recovery_step = Some(MediaRecoveryStep {
                    kind: "encoding".to_string(),
                    surface: surface.clone(),
                    body: current_body.clone(),
                    encoding_override: Some(MEDIA_ENCODING_JSON.to_string()),
                    adaptations: vec!["encoding:multipart->json".to_string()],
                    learned_facts: vec![LearnedFactAction {
                        fact_kind: FACT_MEDIA_ENCODING_REFUSED.to_string(),
                        value: Value::Bool(true),
                        detail: format!("{}:multipart", input.operation),
                        evidence: evidence.clone(),
                    }],
                });
            } else if ref_enc == MEDIA_ENCODING_JSON
                && !tried_enc_set.contains(MEDIA_ENCODING_MULTIPART)
                && is_upload_translatable_operation(&input.operation)
            {
                recovery_step = Some(MediaRecoveryStep {
                    kind: "encoding".to_string(),
                    surface: surface.clone(),
                    body: current_body.clone(),
                    encoding_override: Some(MEDIA_ENCODING_MULTIPART.to_string()),
                    adaptations: vec!["encoding:json->multipart".to_string()],
                    learned_facts: vec![LearnedFactAction {
                        fact_kind: FACT_MEDIA_ENCODING_REFUSED.to_string(),
                        value: Value::Bool(true),
                        detail: format!("{}:json", input.operation),
                        evidence,
                    }],
                });
            }
        }

        // 3) Parameter refusal recovery
        if recovery_step.is_none()
            && !input.tried_param_retry
            && input.mode != "off"
            && is_passthrough_shape(&surface.shape)
            && (!refusals.is_empty() || !enum_refusals.is_empty())
        {
            let refused_map: HashMap<&str, &str> = refusals
                .iter()
                .filter(|r| r.direction == REFUSED)
                .map(|r| (r.field.as_str(), r.message.as_str()))
                .collect();

            if let Some(msg) = refused_map.get("response_format")
                && current_body.get("response_format").and_then(Value::as_str) == Some("b64_json")
            {
                let mut new_body = current_body.clone();
                new_body.remove("response_format");
                recovery_step = Some(MediaRecoveryStep {
                    kind: "param".to_string(),
                    surface: surface.clone(),
                    body: new_body,
                    encoding_override: None,
                    adaptations: vec!["stripped:response_format(b64_json)".to_string()],
                    learned_facts: vec![LearnedFactAction {
                        fact_kind: FACT_MEDIA_PARAM_REFUSED.to_string(),
                        value: Value::Bool(true),
                        detail: format!("{}:response_format", input.operation),
                        evidence: (*msg).to_string(),
                    }],
                });
            } else if let Some(msg) = refused_map.get("size")
                && let Some(raw_size) = current_body.get("size").and_then(Value::as_str)
            {
                let norm = raw_size.trim().to_ascii_lowercase();
                if exact_size_to_aspect(&norm).is_some() || input.approximate_mapping {
                    let (new_body, size_adapt, _) = translate_size_and_aspect(
                        current_body,
                        &["aspect_ratio", "resolution"],
                        input.approximate_mapping,
                    );
                    if !size_adapt.is_empty() {
                        recovery_step = Some(MediaRecoveryStep {
                            kind: "param".to_string(),
                            surface: surface.clone(),
                            body: new_body,
                            encoding_override: None,
                            adaptations: size_adapt,
                            learned_facts: vec![LearnedFactAction {
                                fact_kind: FACT_MEDIA_PARAM_REFUSED.to_string(),
                                value: Value::Bool(true),
                                detail: format!("{}:size", input.operation),
                                evidence: (*msg).to_string(),
                            }],
                        });
                    }
                }
            } else if let Some(msg) = refused_map.get("aspect_ratio")
                && let Some(raw_aspect) = current_body.get("aspect_ratio").and_then(Value::as_str)
            {
                let trimmed = raw_aspect.trim();
                if aspect_to_default_size(trimmed).is_some() || input.approximate_mapping {
                    let (new_body, aspect_adapt, _) = translate_size_and_aspect(
                        current_body,
                        &["size"],
                        input.approximate_mapping,
                    );
                    if !aspect_adapt.is_empty() {
                        recovery_step = Some(MediaRecoveryStep {
                            kind: "param".to_string(),
                            surface: surface.clone(),
                            body: new_body,
                            encoding_override: None,
                            adaptations: aspect_adapt,
                            learned_facts: vec![LearnedFactAction {
                                fact_kind: FACT_MEDIA_PARAM_REFUSED.to_string(),
                                value: Value::Bool(true),
                                detail: format!("{}:aspect_ratio", input.operation),
                                evidence: (*msg).to_string(),
                            }],
                        });
                    }
                }
            }

            if recovery_step.is_none() && input.mode == "strip_optional" {
                let mut strippable: Vec<(&str, &str)> = refused_map
                    .iter()
                    .filter(|(field, _)| {
                        is_optional_strippable(field)
                            && !is_core_protected(field)
                            && current_body.contains_key(**field)
                    })
                    .map(|(f, m)| (*f, *m))
                    .collect();
                strippable.sort_by_key(|(f, _)| *f);
                if !strippable.is_empty() {
                    let mut new_body = current_body.clone();
                    let mut adaptations = Vec::new();
                    let mut facts = Vec::new();
                    for (field, msg) in strippable {
                        new_body.remove(field);
                        adaptations.push(format!("stripped:{field}"));
                        facts.push(LearnedFactAction {
                            fact_kind: FACT_MEDIA_PARAM_REFUSED.to_string(),
                            value: Value::Bool(true),
                            detail: format!("{}:{field}", input.operation),
                            evidence: msg.to_string(),
                        });
                    }
                    recovery_step = Some(MediaRecoveryStep {
                        kind: "param".to_string(),
                        surface: surface.clone(),
                        body: new_body,
                        encoding_override: None,
                        adaptations,
                        learned_facts: facts,
                    });
                } else if input.approximate_mapping && !enum_refusals.is_empty() {
                    for er in &enum_refusals {
                        if is_core_protected(&er.field) || !current_body.contains_key(&er.field) {
                            continue;
                        }
                        let current = current_body.get(&er.field).expect("checked").clone();
                        let cur_str = match &current {
                            Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        if let Some(clamped) = nearest_enum_value(&current, &er.allowed)
                            && clamped != cur_str
                        {
                            let mut new_body = current_body.clone();
                            let new_val = if current.is_i64()
                                && clamped.chars().all(|c| c.is_ascii_digit())
                                && let Ok(n) = clamped.parse::<i64>()
                            {
                                Value::from(n)
                            } else {
                                Value::String(clamped.clone())
                            };
                            new_body.insert(er.field.clone(), new_val);
                            recovery_step = Some(MediaRecoveryStep {
                                kind: "param".to_string(),
                                surface: surface.clone(),
                                body: new_body,
                                encoding_override: None,
                                adaptations: vec![format!(
                                    "clamped:{}({cur_str}->{clamped})",
                                    er.field
                                )],
                                learned_facts: vec![LearnedFactAction {
                                    fact_kind: FACT_MEDIA_PARAM_ENUM.to_string(),
                                    value: Value::Array(
                                        er.allowed.iter().cloned().map(Value::String).collect(),
                                    ),
                                    detail: format!("{}:{}", input.operation, er.field),
                                    evidence: er.message.clone(),
                                }],
                            });
                            break;
                        }
                    }
                }
            }
        }
    }

    // Safe verdict & credential benching guard:
    // Parameter, enum, encoding, and surface-shape refusals are NEVER credential failures.
    let is_request_or_shape_refusal = surface_shaped
        || encoding_refused.is_some()
        || !refusals.is_empty()
        || !enum_refusals.is_empty()
        || matches!(input.status_code, 400 | 404 | 405 | 415 | 422 | 501);

    let should_bench_credential =
        !is_request_or_shape_refusal && matches!(input.status_code, 401 | 402 | 403 | 429);

    let verdict = if surface_shaped {
        "endpoint_fallback"
    } else if encoding_refused.is_some() {
        "encoding_fallback"
    } else if !refusals.is_empty() || !enum_refusals.is_empty() {
        if recovery_step.is_some() {
            "param_recovery"
        } else {
            "param_refusal_unrecovered"
        }
    } else if matches!(input.status_code, 401 | 402 | 403 | 429) {
        "auth_or_quota"
    } else if (400..500).contains(&input.status_code) {
        "non_retryable_client_error"
    } else {
        "retryable_upstream"
    };

    MediaRefusalClassification {
        refusals,
        enum_refusals,
        surface_shaped,
        encoding_refused,
        verdict: verdict.to_string(),
        should_bench_credential,
        recovery_step,
    }
}

// ---------------------------------------------------------------------------
// Video Job Polling State Machine (`api/media_video_routes.py`, `mcp_media/server.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoJobEvalInput {
    pub stored_job: Map<String, Value>,
    #[serde(default)]
    pub upstream_body: Option<String>,
    #[serde(default)]
    pub provider_surfaces: Vec<MediaSurface>,
    #[serde(default)]
    pub job_dialect: Option<String>,
    #[serde(default)]
    pub download_uri: Option<String>,
    #[serde(default)]
    pub now_epoch: f64,
    #[serde(default)]
    pub elapsed_wait_seconds: f64,
    #[serde(default)]
    pub wait_seconds: f64,
    #[serde(default = "default_poll_interval")]
    pub poll_interval_seconds: f64,
    #[serde(default)]
    pub backoff_multiplier: Option<f64>,
    #[serde(default)]
    pub max_poll_interval_seconds: Option<f64>,
    #[serde(default)]
    pub attempt: u32,
}

fn default_poll_interval() -> f64 {
    5.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoJobEvalOutput {
    pub upstream: Option<UpstreamJob>,
    pub changes: Map<String, Value>,
    pub updated_job: Map<String, Value>,
    pub video_object: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gemini_operation: Option<Value>,
    pub status: String,
    pub is_terminal: bool,
    pub poll_action: String,
    pub next_poll_after_seconds: Option<f64>,
    pub remaining_wait_seconds: f64,
    pub content_strategy: String,
    pub content_surface_path: Option<String>,
    pub result_url: Option<String>,
}

fn compute_job_changes(
    job: &Map<String, Value>,
    upstream: &UpstreamJob,
    now_epoch: f64,
) -> Map<String, Value> {
    let mut changes = Map::new();
    changes.insert("updated_at".to_string(), Value::from(now_epoch));
    if let Some(sr) = &upstream.status_raw {
        changes.insert("status_raw".to_string(), Value::String(sr.clone()));
        if let Some(st) = &upstream.status {
            changes.insert("status".to_string(), Value::String(st.clone()));
        }
    }
    if let Some(p) = upstream.progress {
        changes.insert("progress".to_string(), Value::from(p));
    }
    if let Some(s) = upstream.seconds {
        changes.insert("seconds".to_string(), Value::from(s));
    }
    if let Some(sz) = &upstream.size
        && !sz.is_empty()
    {
        changes.insert("size".to_string(), Value::String(sz.clone()));
    }
    if let Some(err) = &upstream.error_message
        && !err.is_empty()
    {
        changes.insert("error".to_string(), Value::String(err.clone()));
    }
    if let Some(u) = &upstream.usage
        && let Ok(serialized) = serde_json::to_string(u)
    {
        changes.insert("usage_json".to_string(), Value::String(serialized));
    }
    if upstream.status.as_deref() == Some(STATUS_COMPLETED)
        && job.get("completed_at").is_none_or(Value::is_null)
    {
        let comp = upstream
            .completed_at
            .map(|c| c as f64)
            .filter(|c| *c != 0.0)
            .unwrap_or(now_epoch);
        changes.insert("completed_at".to_string(), Value::from(comp));
    }
    changes
}

fn select_content_surfaces(
    surfaces: &[MediaSurface],
    job_dialect: Option<&str>,
) -> (Option<MediaSurface>, Option<MediaSurface>) {
    let candidates = surfaces_for(surfaces, MEDIA_OPERATION_VIDEO_CONTENT);
    let selected = if let Some(dialect) = job_dialect.filter(|s| !s.is_empty()) {
        candidates
            .into_iter()
            .find(|c| c.shape == dialect || c.surface_id.as_deref() == Some(dialect))
    } else {
        candidates.into_iter().next()
    };
    match selected {
        Some(s) if s.only_without_url => (None, Some(s)),
        Some(s) => (Some(s), None),
        None => (None, None),
    }
}

pub fn evaluate_video_job(input: &VideoJobEvalInput) -> Result<VideoJobEvalOutput, String> {
    let upstream = if let Some(raw) = &input.upstream_body {
        let parsed = parse_job(raw.as_bytes())
            .ok_or_else(|| "upstream video status body is not a JSON object".to_string())?;
        Some(parsed)
    } else {
        None
    };

    let changes = if let Some(up) = &upstream {
        compute_job_changes(&input.stored_job, up, input.now_epoch)
    } else {
        Map::new()
    };

    let mut updated_job = input.stored_job.clone();
    for (k, v) in &changes {
        updated_job.insert(k.clone(), v.clone());
    }

    let status = updated_job
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("queued")
        .to_string();
    let is_terminal = matches!(status.as_str(), STATUS_COMPLETED | STATUS_FAILED);

    let remaining = (input.wait_seconds - input.elapsed_wait_seconds).max(0.0);
    let base_interval = input.poll_interval_seconds.clamp(1.0, 15.0);
    let computed_interval = if let Some(mult) = input.backoff_multiplier.filter(|m| *m > 1.0) {
        let raw = base_interval * mult.powi(input.attempt as i32);
        let cap = input
            .max_poll_interval_seconds
            .unwrap_or(60.0)
            .max(base_interval);
        raw.min(cap)
    } else {
        base_interval
    };

    let (poll_action, next_poll_after_seconds) = if status == STATUS_COMPLETED {
        ("complete".to_string(), None)
    } else if status == STATUS_FAILED {
        ("failed".to_string(), None)
    } else if input.wait_seconds <= 0.0 || remaining <= 0.0 {
        ("timeout".to_string(), Some(computed_interval))
    } else {
        ("poll".to_string(), Some(computed_interval.min(remaining)))
    };

    let (declared_content, fallback_content) =
        select_content_surfaces(&input.provider_surfaces, input.job_dialect.as_deref());
    let result_url = upstream.as_ref().and_then(|u| u.result_url.clone());

    let (content_strategy, content_surface_path) = if status != STATUS_COMPLETED {
        ("conflict_not_ready".to_string(), None)
    } else if let Some(decl) = declared_content {
        ("use_declared_content".to_string(), Some(decl.path))
    } else if let Some(url) = &result_url {
        ("use_result_url".to_string(), Some(url.clone()))
    } else if let Some(fb) = fallback_content {
        ("use_fallback_content".to_string(), Some(fb.path))
    } else {
        ("conflict_no_address".to_string(), None)
    };

    let video_obj = video_object(&updated_job, upstream.as_ref());
    let gemini_op = input
        .download_uri
        .as_deref()
        .map(|uri| gemini_operation(&updated_job, uri));

    Ok(VideoJobEvalOutput {
        upstream,
        changes,
        updated_job,
        video_object: video_obj,
        gemini_operation: gemini_op,
        status,
        is_terminal,
        poll_action,
        next_poll_after_seconds,
        remaining_wait_seconds: remaining,
        content_strategy,
        content_surface_path,
        result_url,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn param_refusal_parity_and_no_bench() {
        let body = br#"{"error":{"message":"image_config is not supported","param":""}}"#;
        let out = classify_and_plan_refusal(&ClassifyRefusalInput {
            status_code: 400,
            body: String::from_utf8_lossy(body).into_owned(),
            operation: "image_generate".to_string(),
            sent_fields: vec!["image_config".to_string(), "prompt".to_string()],
            renames: HashMap::new(),
            sent_encoding: None,
            require_sent: true,
            surface: None,
            candidate_ladder: None,
            tried_shapes: Vec::new(),
            mode: "lossless".to_string(),
            approximate_mapping: false,
            current_body: None,
            stream: false,
            has_uploads: false,
            is_pinned: false,
            tried_encodings: Vec::new(),
            tried_param_retry: false,
        });
        assert_eq!(out.refusals.len(), 1);
        assert_eq!(out.refusals[0].direction, "refused");
        assert_eq!(out.refusals[0].field, "image_config");
        assert!(!out.should_bench_credential);
    }

    #[test]
    fn video_job_polling_state_machine() {
        let mut stored = Map::new();
        stored.insert(
            "job_id".to_string(),
            Value::String("video_1234".to_string()),
        );
        stored.insert("provider".to_string(), Value::String("prov".to_string()));
        stored.insert("model".to_string(), Value::String("m1".to_string()));
        stored.insert("status".to_string(), Value::String("queued".to_string()));
        stored.insert("created_at".to_string(), Value::from(1000));

        let eval = evaluate_video_job(&VideoJobEvalInput {
            stored_job: stored,
            upstream_body: Some(r#"{"id":"up_1","status":"processing","progress":42}"#.to_string()),
            provider_surfaces: Vec::new(),
            job_dialect: None,
            download_uri: None,
            now_epoch: 1010.0,
            elapsed_wait_seconds: 5.0,
            wait_seconds: 30.0,
            poll_interval_seconds: 5.0,
            backoff_multiplier: None,
            max_poll_interval_seconds: None,
            attempt: 1,
        })
        .expect("eval ok");
        assert_eq!(eval.status, "in_progress");
        assert_eq!(eval.poll_action, "poll");
        assert_eq!(eval.next_poll_after_seconds, Some(5.0));
        assert!(!eval.is_terminal);
    }
}

//! Media rails, surface definitions, capability profile resolution, endpoint ladder,
//! and pinned job routing metadata.
//!
//! 100% parity with:
//! - `config/media_surfaces.py`
//! - `config/media_overrides.py`
//! - `application/media/{request.py, rails.py, capabilities.py, endpoint_ladder.py}`
//! - `providers/media/jobs.py` (`PinnedMediaClient` routing metadata)
//!
//! Strictly IV.6-compliant: zero model-name comparisons or vendor literals.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use url::Url;

pub const MEDIA_OPERATION_IMAGE_GENERATE: &str = "image_generate";
pub const MEDIA_OPERATION_IMAGE_EDIT: &str = "image_edit";
pub const MEDIA_OPERATION_IMAGE_VARIATION: &str = "image_variation";
pub const MEDIA_OPERATION_SPEECH: &str = "speech";
pub const MEDIA_OPERATION_TRANSCRIBE: &str = "transcribe";
pub const MEDIA_OPERATION_TRANSLATE: &str = "translate";
pub const MEDIA_OPERATION_VIDEO_CREATE: &str = "video_create";
pub const MEDIA_OPERATION_VIDEO_EDIT: &str = "video_edit";
pub const MEDIA_OPERATION_VIDEO_RETRIEVE: &str = "video_retrieve";
pub const MEDIA_OPERATION_VIDEO_CONTENT: &str = "video_content";
pub const MEDIA_OPERATION_VIDEO_DELETE: &str = "video_delete";
pub const MEDIA_OPERATION_OCR: &str = "ocr";

pub const MEDIA_SHAPE_OPENAI_IMAGES: &str = "openai_images";
pub const MEDIA_SHAPE_OPENAI_SPEECH: &str = "openai_speech";
pub const MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS: &str = "openai_transcriptions";
pub const MEDIA_SHAPE_OPENAI_VIDEOS: &str = "openai_videos";
pub const MEDIA_SHAPE_GEMINI_TTS: &str = "gemini_tts";
pub const MEDIA_SHAPE_GEMINI_TRANSCRIBE: &str = "gemini_transcribe";
pub const MEDIA_SHAPE_MISTRAL_IMAGE_TOOL: &str = "mistral_image_tool";
pub const MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE: &str = "openrouter_chat_image";
pub const MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE: &str = "gemini_generate_content_image";
pub const MEDIA_SHAPE_GEMINI_PREDICT_IMAGE: &str = "gemini_predict_image";
pub const MEDIA_SHAPE_GEMINI_VEO_LRO: &str = "gemini_veo_lro";
pub const MEDIA_SHAPE_MISTRAL_OCR: &str = "mistral_ocr";
pub const MEDIA_SHAPE_GEMINI_NATIVE_OCR: &str = "gemini_native_ocr";
pub const MEDIA_SHAPE_VISION_OCR_CHAT: &str = "vision_ocr_chat_fallback";
pub const MEDIA_SHAPE_NIM_RIVA_GRPC: &str = "nim_riva_grpc";
pub const MEDIA_SHAPE_GEMINI_TRANSLATE: &str = "gemini_translate";
pub const MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE: &str = "chatgpt_oauth_responses_image";

pub const MEDIA_ENCODING_JSON: &str = "json";
pub const MEDIA_ENCODING_MULTIPART: &str = "multipart";

pub const MISTRAL_IMAGE_TOOL_TYPE: &str = "image_generation";

pub const SOURCE_OPERATOR: &str = "operator";
pub const SOURCE_LEARNED: &str = "learned";
pub const SOURCE_MEASURED: &str = "measured";
pub const SOURCE_PROVIDER_LIST: &str = "provider_list";
pub const SOURCE_OPENROUTER_LIVE: &str = "openrouter_live";
pub const SOURCE_MODELS_DEV: &str = "models_dev";
pub const SOURCE_LITELLM: &str = "litellm";
pub const SOURCE_PROVIDER_DEFAULT: &str = "provider_default";

pub const FACT_MEDIA_PARAM_REQUIRED: &str = "media_param_required";
pub const FACT_MEDIA_PARAM_REFUSED: &str = "media_param_refused";
pub const FACT_MEDIA_PARAM_ENUM: &str = "media_param_enum";
pub const FACT_MEDIA_ENCODING_REFUSED: &str = "media_encoding_refused";
pub const FACT_MEDIA_ENDPOINT_SURFACE: &str = "media_endpoint_surface";
pub const FACT_MEDIA_ENDPOINT_REFUSED: &str = "media_endpoint_refused";

const ALL_MEDIA_OPERATIONS: &[&str] = &[
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_VARIATION,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_TRANSLATE,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_EDIT,
    MEDIA_OPERATION_VIDEO_RETRIEVE,
    MEDIA_OPERATION_VIDEO_CONTENT,
    MEDIA_OPERATION_VIDEO_DELETE,
    MEDIA_OPERATION_OCR,
];

const CAPABILITY_OPERATIONS: &[&str] = &[
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_TRANSLATE,
    MEDIA_OPERATION_OCR,
];

const SYNC_OPERATIONS: &[&str] = &[
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_TRANSLATE,
    MEDIA_OPERATION_OCR,
];

// ---------------------------------------------------------------------------
// MediaSurface & URL/Path Helpers (`config/media_surfaces.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaSurface {
    pub operation: String,
    pub shape: String,
    pub path: String,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub formats: Option<Vec<String>>,
    #[serde(default)]
    pub encoding: Option<String>,
    #[serde(default)]
    pub renames: Vec<(String, String)>,
    #[serde(default)]
    pub query: Vec<String>,
    #[serde(default)]
    pub auth_header: Option<String>,
    #[serde(default)]
    pub voices: Option<Vec<String>>,
    #[serde(default)]
    pub only_without_url: bool,
    #[serde(default)]
    pub surface_id: Option<String>,
}

impl MediaSurface {
    pub fn key(&self) -> &str {
        self.surface_id.as_deref().unwrap_or(&self.shape)
    }

    pub fn keys(&self) -> HashSet<String> {
        let mut set = HashSet::new();
        set.insert(self.key().to_string());
        set.insert(self.shape.clone());
        if let Some(sid) = &self.surface_id {
            set.insert(sid.clone());
        }
        set
    }
}

pub fn surface_key(surface: &MediaSurface) -> &str {
    surface.key()
}

pub fn fallback_operation_for(operation: &str) -> Option<&'static str> {
    match operation {
        MEDIA_OPERATION_IMAGE_VARIATION => Some(MEDIA_OPERATION_IMAGE_EDIT),
        MEDIA_OPERATION_VIDEO_EDIT => Some(MEDIA_OPERATION_VIDEO_CREATE),
        _ => None,
    }
}

pub fn surfaces_for(surfaces: &[MediaSurface], operation: &str) -> Vec<MediaSurface> {
    surfaces
        .iter()
        .filter(|s| s.operation == operation)
        .cloned()
        .collect()
}

pub fn effective_surfaces_for(surfaces: &[MediaSurface], operation: &str) -> Vec<MediaSurface> {
    let direct = surfaces_for(surfaces, operation);
    if !direct.is_empty() {
        return direct;
    }
    if let Some(fb) = fallback_operation_for(operation) {
        return surfaces_for(surfaces, fb);
    }
    Vec::new()
}

pub fn surface_for(surfaces: &[MediaSurface], operation: &str) -> Option<MediaSurface> {
    surfaces.iter().find(|s| s.operation == operation).cloned()
}

fn is_unreserved_url_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'~')
}

pub fn url_quote(raw: &str, safe_slash: bool) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.as_bytes() {
        if is_unreserved_url_byte(*b) || (safe_slash && *b == b'/') {
            out.push(*b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

pub fn job_path(path: &str, job_id: &str) -> String {
    if path.contains("{raw_id}") {
        let cleaned = job_id.trim_start_matches('/');
        return path.replace("{raw_id}", &url_quote(cleaned, true));
    }
    if path.ends_with("/v1beta/{id}") {
        let cleaned = job_id.trim_start_matches('/');
        if cleaned.contains('/') {
            return path.replace("{id}", &url_quote(cleaned, true));
        }
        return path.replace("{id}", &format!("operations/{}", url_quote(cleaned, false)));
    }
    if path.ends_with("operations/{id}") {
        let mut cleaned = job_id.trim_start_matches('/');
        if let Some(stripped) = cleaned.strip_prefix("operations/") {
            cleaned = stripped;
        }
        return path.replace("{id}", &url_quote(cleaned, true));
    }
    if path.ends_with("files/{id}:download") {
        let mut cleaned = job_id.trim_start_matches('/');
        if let Some(stripped) = cleaned.strip_prefix("files/") {
            cleaned = stripped;
        }
        return path.replace("{id}", &url_quote(cleaned, false));
    }
    path.replace("{id}", &url_quote(job_id, false))
}

pub fn model_path(path: &str, model: &str) -> String {
    path.replace("{model}", &url_quote(model, false))
}

pub fn media_url(base_url: &str, path: &str) -> String {
    if path.starts_with("https://") || path.starts_with("http://") {
        return path.to_string();
    }
    format!(
        "{}/{}",
        base_url.trim_end_matches('/'),
        path.trim_start_matches('/')
    )
}

pub fn same_host(url_a: &str, url_b: &str) -> bool {
    let host_of = |raw: &str| -> String {
        Url::parse(raw)
            .ok()
            .and_then(|u| u.host_str().map(|h| h.to_ascii_lowercase()))
            .unwrap_or_default()
    };
    let h = host_of(url_a);
    !h.is_empty() && h == host_of(url_b)
}

// ---------------------------------------------------------------------------
// Media Rails & Router (`application/media/request.py`, `rails.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MediaRail {
    Image,
    Tts,
    Asr,
    Video,
    Ocr,
}

impl MediaRail {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Tts => "tts",
            Self::Asr => "asr",
            Self::Video => "video",
            Self::Ocr => "ocr",
        }
    }

    pub fn from_str_lossy(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "image" => Some(Self::Image),
            "tts" => Some(Self::Tts),
            "asr" => Some(Self::Asr),
            "video" => Some(Self::Video),
            "ocr" => Some(Self::Ocr),
            _ => None,
        }
    }

    pub fn all() -> &'static [Self] {
        &[Self::Image, Self::Tts, Self::Asr, Self::Video, Self::Ocr]
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaRailSettings {
    pub label: &'static str,
    pub model_attr: &'static str,
    pub model_env: &'static str,
    pub fallbacks_attr: &'static str,
    pub fallbacks_env: &'static str,
    pub paused_attr: &'static str,
    pub paused_env: &'static str,
}

pub fn rail_settings(rail: MediaRail) -> MediaRailSettings {
    match rail {
        MediaRail::Image => MediaRailSettings {
            label: "Image",
            model_attr: "model_image",
            model_env: "MODEL_IMAGE",
            fallbacks_attr: "model_image_fallbacks",
            fallbacks_env: "MODEL_IMAGE_FALLBACKS",
            paused_attr: "model_image_paused",
            paused_env: "MODEL_IMAGE_PAUSED",
        },
        MediaRail::Tts => MediaRailSettings {
            label: "Speech",
            model_attr: "model_tts",
            model_env: "MODEL_TTS",
            fallbacks_attr: "model_tts_fallbacks",
            fallbacks_env: "MODEL_TTS_FALLBACKS",
            paused_attr: "model_tts_paused",
            paused_env: "MODEL_TTS_PAUSED",
        },
        MediaRail::Asr => MediaRailSettings {
            label: "Transcription",
            model_attr: "model_asr",
            model_env: "MODEL_ASR",
            fallbacks_attr: "model_asr_fallbacks",
            fallbacks_env: "MODEL_ASR_FALLBACKS",
            paused_attr: "model_asr_paused",
            paused_env: "MODEL_ASR_PAUSED",
        },
        MediaRail::Video => MediaRailSettings {
            label: "Video",
            model_attr: "model_video",
            model_env: "MODEL_VIDEO",
            fallbacks_attr: "model_video_fallbacks",
            fallbacks_env: "MODEL_VIDEO_FALLBACKS",
            paused_attr: "model_video_paused",
            paused_env: "MODEL_VIDEO_PAUSED",
        },
        MediaRail::Ocr => MediaRailSettings {
            label: "OCR",
            model_attr: "model_ocr",
            model_env: "MODEL_OCR",
            fallbacks_attr: "model_ocr_fallbacks",
            fallbacks_env: "MODEL_OCR_FALLBACKS",
            paused_attr: "model_ocr_paused",
            paused_env: "MODEL_OCR_PAUSED",
        },
    }
}

pub fn rail_operations(rail: MediaRail) -> &'static [&'static str] {
    match rail {
        MediaRail::Image => &[
            MEDIA_OPERATION_IMAGE_GENERATE,
            MEDIA_OPERATION_IMAGE_EDIT,
            MEDIA_OPERATION_IMAGE_VARIATION,
        ],
        MediaRail::Tts => &[MEDIA_OPERATION_SPEECH],
        MediaRail::Asr => &[MEDIA_OPERATION_TRANSCRIBE, MEDIA_OPERATION_TRANSLATE],
        MediaRail::Video => &[MEDIA_OPERATION_VIDEO_CREATE, MEDIA_OPERATION_VIDEO_EDIT],
        MediaRail::Ocr => &[MEDIA_OPERATION_OCR],
    }
}

pub fn operation_rail(operation: &str) -> Option<MediaRail> {
    for rail in MediaRail::all() {
        if rail_operations(*rail).contains(&operation) {
            return Some(*rail);
        }
    }
    None
}

pub fn parse_model_ref_chain(raw: Option<&str>) -> Vec<String> {
    let Some(text) = raw else {
        return Vec::new();
    };
    text.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect()
}

pub fn parse_model_ref_list(raw: Option<&str>) -> Vec<String> {
    let mut out = Vec::new();
    for item in parse_model_ref_chain(raw) {
        if !out.contains(&item) {
            out.push(item);
        }
    }
    out
}

pub fn parse_provider_type(model_ref: &str) -> &str {
    model_ref
        .split_once('/')
        .map(|(p, _)| p)
        .unwrap_or(model_ref)
}

pub fn parse_model_name(model_ref: &str) -> &str {
    model_ref.split_once('/').map(|(_, m)| m).unwrap_or("")
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct RailConfigInput {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub fallbacks: Option<String>,
    #[serde(default)]
    pub paused: Option<String>,
}

pub fn rail_refs(cfg: &RailConfigInput) -> Vec<String> {
    let mut refs = Vec::new();
    if let Some(primary) = cfg
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        refs.push(primary.to_string());
    }
    refs.extend(parse_model_ref_chain(cfg.fallbacks.as_deref()));
    refs
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlannedMediaCandidate {
    pub original_model: String,
    pub provider_id: String,
    pub provider_model: String,
    pub provider_model_ref: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaRoutePlanOutput {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status_code: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub candidates: Vec<PlannedMediaCandidate>,
    pub paused_refs: Vec<String>,
    pub paused_env_var: String,
}

pub fn plan_media_route(
    rail: MediaRail,
    requested_model: &str,
    rail_cfg: &RailConfigInput,
    known_providers: &[String],
) -> MediaRoutePlanOutput {
    let names = rail_settings(rail);
    let known: HashSet<&str> = known_providers.iter().map(String::as_str).collect();
    let requested = requested_model.trim();
    let on_rail = rail_refs(rail_cfg);
    let paused_refs = parse_model_ref_list(rail_cfg.paused.as_deref());

    let refs: Vec<String> = if !requested.is_empty()
        && requested.contains('/')
        && known.contains(parse_provider_type(requested))
    {
        if !on_rail.is_empty() && !on_rail.iter().any(|r| r == requested) {
            let mut deduped = Vec::new();
            for r in &on_rail {
                if !deduped.contains(r) {
                    deduped.push(r.clone());
                }
            }
            let listed = deduped.join(", ");
            return MediaRoutePlanOutput {
                ok: false,
                status_code: Some(400),
                error: Some(format!(
                    "'{requested}' is not on the {} rail. Models on it: {listed}. Name one of them, or no provider/model at all to use the rail's chain; set the rail's models on Model Config ({}, {}).",
                    names.label, names.model_env, names.fallbacks_env
                )),
                candidates: Vec::new(),
                paused_refs,
                paused_env_var: names.paused_env.to_string(),
            };
        }
        if on_rail.is_empty() {
            Vec::new()
        } else {
            vec![requested.to_string()]
        }
    } else {
        on_rail
    };

    let mut candidates = Vec::new();
    for r in refs {
        let provider_id = parse_provider_type(&r);
        if !known.contains(provider_id) {
            continue;
        }
        candidates.push(PlannedMediaCandidate {
            original_model: requested_model.to_string(),
            provider_id: provider_id.to_string(),
            provider_model: parse_model_name(&r).to_string(),
            provider_model_ref: r,
        });
    }

    if candidates.is_empty() {
        return MediaRoutePlanOutput {
            ok: false,
            status_code: Some(404),
            error: Some(format!(
                "No model is configured for the {} rail. Set {} (and optionally {}) on Model Config; a media request is never sent to a chat model.",
                names.label, names.model_env, names.fallbacks_env
            )),
            candidates: Vec::new(),
            paused_refs,
            paused_env_var: names.paused_env.to_string(),
        };
    }

    MediaRoutePlanOutput {
        ok: true,
        status_code: None,
        error: None,
        candidates,
        paused_refs,
        paused_env_var: names.paused_env.to_string(),
    }
}

// ---------------------------------------------------------------------------
// Media Overrides (`config/media_overrides.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct MediaOperationOverride {
    #[serde(default)]
    pub preferred_surface: Option<String>,
    #[serde(default)]
    pub pin_surface: bool,
    #[serde(default)]
    pub surface: Option<String>,
    #[serde(default)]
    pub encoding: Option<String>,
    #[serde(default)]
    pub param_defaults: Map<String, Value>,
    #[serde(default)]
    pub unset_params: Vec<String>,
}

impl MediaOperationOverride {
    pub fn pinned_surface(&self) -> Option<&str> {
        if let Some(s) = &self.surface {
            return Some(s.as_str());
        }
        if self.pin_surface {
            return self.preferred_surface.as_deref();
        }
        None
    }

    pub fn is_empty(&self) -> bool {
        self.preferred_surface.is_none()
            && !self.pin_surface
            && self.surface.is_none()
            && self.encoding.is_none()
            && self.param_defaults.is_empty()
            && self.unset_params.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct MediaOverridesDocument {
    #[serde(default)]
    pub providers: HashMap<String, HashMap<String, MediaOperationOverride>>,
    #[serde(default)]
    pub models: HashMap<String, HashMap<String, MediaOperationOverride>>,
}

pub fn normalize_override_key(raw: &str) -> String {
    raw.trim().to_lowercase()
}

fn clean_override_from_value(raw: &Value) -> Option<MediaOperationOverride> {
    let obj = raw.as_object()?;
    let clean_surface = |key: &str| -> Option<String> {
        let s = obj.get(key)?.as_str()?.trim();
        if s.is_empty() || s.len() > 128 {
            return None;
        }
        let valid = s
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':' | b'-'));
        valid.then(|| s.to_string())
    };
    let is_valid_field = |name: &str| -> bool {
        !name.is_empty()
            && name.len() <= 64
            && name != "model"
            && (name.as_bytes()[0].is_ascii_alphabetic() || name.as_bytes()[0] == b'_')
            && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    };
    let preferred_surface = clean_surface("preferred_surface");
    let surface = clean_surface("surface");
    let pin_surface = obj
        .get("pin_surface")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let encoding = obj
        .get("encoding")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .and_then(|s| match s.as_str() {
            "json" => Some("json".to_string()),
            "multipart" => Some("multipart".to_string()),
            _ => None,
        });
    let mut param_defaults = Map::new();
    if let Some(pd) = obj.get("param_defaults").and_then(Value::as_object) {
        for (k, v) in pd {
            let trimmed = k.trim();
            if is_valid_field(trimmed) {
                param_defaults.insert(trimmed.to_string(), v.clone());
            }
        }
    }
    let mut unset_params = Vec::new();
    if let Some(up) = obj.get("unset_params").and_then(Value::as_array) {
        for item in up {
            if let Some(s) = item.as_str() {
                let trimmed = s.trim();
                if is_valid_field(trimmed) && !unset_params.contains(&trimmed.to_string()) {
                    unset_params.push(trimmed.to_string());
                }
            }
        }
    }
    let ov = MediaOperationOverride {
        preferred_surface,
        pin_surface,
        surface,
        encoding,
        param_defaults,
        unset_params,
    };
    (!ov.is_empty()).then_some(ov)
}

pub fn media_overrides_from_value(doc: &Value) -> MediaOverridesDocument {
    let Some(root) = doc.as_object() else {
        return MediaOverridesDocument::default();
    };
    let parse_section = |key: &str,
                         require_slash: bool|
     -> HashMap<String, HashMap<String, MediaOperationOverride>> {
        let mut out = HashMap::new();
        let Some(sec) = root.get(key).and_then(Value::as_object) else {
            return out;
        };
        for (raw_target, raw_ops) in sec {
            let target = normalize_override_key(raw_target);
            if target.is_empty() || (require_slash && !target.contains('/')) {
                continue;
            }
            let Some(ops_obj) = raw_ops.as_object() else {
                continue;
            };
            let mut ops = HashMap::new();
            for (raw_op, raw_ov) in ops_obj {
                let op = raw_op.trim();
                if !ALL_MEDIA_OPERATIONS.contains(&op) {
                    continue;
                }
                if let Some(ov) = clean_override_from_value(raw_ov) {
                    ops.insert(op.to_string(), ov);
                }
            }
            if !ops.is_empty() {
                out.insert(target, ops);
            }
        }
        out
    };
    MediaOverridesDocument {
        providers: parse_section("providers", false),
        models: parse_section("models", true),
    }
}

pub fn effective_media_override(
    doc: Option<&MediaOverridesDocument>,
    target_ref: &str,
    operation: &str,
) -> MediaOperationOverride {
    let Some(doc) = doc else {
        return MediaOperationOverride::default();
    };
    if doc.providers.is_empty() && doc.models.is_empty() {
        return MediaOperationOverride::default();
    }
    let op = operation.trim();
    let folded_ref = normalize_override_key(target_ref);
    let provider_ov = folded_ref
        .split_once('/')
        .and_then(|(prov, _)| doc.providers.get(prov))
        .and_then(|ops| ops.get(op));
    let model_ov = doc.models.get(&folded_ref).and_then(|ops| ops.get(op));

    match (provider_ov, model_ov) {
        (None, None) => MediaOperationOverride::default(),
        (None, Some(m)) => m.clone(),
        (Some(p), None) => p.clone(),
        (Some(p), Some(m)) => {
            let model_sets_surface =
                m.surface.is_some() || m.preferred_surface.is_some() || m.pin_surface;
            let (surface, preferred_surface, pin_surface) = if model_sets_surface {
                (
                    m.surface.clone(),
                    m.preferred_surface.clone(),
                    m.pin_surface,
                )
            } else {
                (
                    p.surface.clone(),
                    p.preferred_surface.clone(),
                    p.pin_surface,
                )
            };
            let mut merged_defaults = Map::new();
            for (k, v) in &p.param_defaults {
                if !m.unset_params.contains(k) {
                    merged_defaults.insert(k.clone(), v.clone());
                }
            }
            for (k, v) in &m.param_defaults {
                merged_defaults.insert(k.clone(), v.clone());
            }
            let mut merged_unset = Vec::new();
            for name in &p.unset_params {
                if !m.param_defaults.contains_key(name) && !merged_unset.contains(name) {
                    merged_unset.push(name.clone());
                }
            }
            for name in &m.unset_params {
                if !merged_unset.contains(name) {
                    merged_unset.push(name.clone());
                }
            }
            MediaOperationOverride {
                preferred_surface,
                pin_surface,
                surface,
                encoding: m.encoding.clone().or_else(|| p.encoding.clone()),
                param_defaults: merged_defaults,
                unset_params: merged_unset,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Capabilities (`application/media/capabilities.py`)
// ---------------------------------------------------------------------------

pub fn modality_word(word: &str) -> String {
    let trimmed = word.trim().to_ascii_lowercase();
    if let Some((family, _sub)) = trimmed.split_once('/')
        && matches!(family, "image" | "audio" | "video")
    {
        return family.to_string();
    }
    match trimmed.as_str() {
        "application/pdf" => "pdf".to_string(),
        "picture" | "photo" | "vision" => "image".to_string(),
        "speech" | "voice" | "sound" => "audio".to_string(),
        _ => trimmed,
    }
}

pub fn kind_word_key(word: &str) -> String {
    let key = word.trim().to_ascii_lowercase();
    let no_slash = key.trim_start_matches('/');
    no_slash.strip_prefix("v1/").unwrap_or(no_slash).to_string()
}

fn operations_from_word(word: &str) -> &'static [&'static str] {
    match kind_word_key(word).as_str() {
        "image" | "image-generation" | "image_generation" | "images/generations"
        | "text-to-image" | "images" | "predict" => &[MEDIA_OPERATION_IMAGE_GENERATE],
        "image_edit" | "image-edit" | "image_editing" | "images/edits" | "image-to-image" => {
            &[MEDIA_OPERATION_IMAGE_EDIT]
        }
        "video" | "openai-video" | "video_generation" | "video-generation" | "videos"
        | "text-to-video" | "image-to-video" | "predictlongrunning" => {
            &[MEDIA_OPERATION_VIDEO_CREATE]
        }
        "speech" | "audio_speech" | "audio/speech" | "text-to-speech" | "tts" => {
            &[MEDIA_OPERATION_SPEECH]
        }
        "transcription"
        | "audio_transcription"
        | "audio/transcriptions"
        | "automatic-speech-recognition"
        | "asr"
        | "stt"
        | "transcribe"
        | "realtime_transcription"
        | "realtime/transcription_sessions" => &[MEDIA_OPERATION_TRANSCRIBE],
        "audio/translations" | "translation" | "translate" | "audio_translation" => {
            &[MEDIA_OPERATION_TRANSLATE]
        }
        "ocr" | "document-ocr" | "document_ocr" => &[MEDIA_OPERATION_OCR],
        "audio" => &[MEDIA_OPERATION_SPEECH, MEDIA_OPERATION_TRANSCRIBE],
        _ => &[],
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct DeclaredModalities {
    #[serde(default)]
    pub inputs: Vec<String>,
    #[serde(default)]
    pub outputs: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ProviderModelInfoInput {
    #[serde(default)]
    pub modalities: Option<DeclaredModalities>,
    #[serde(default)]
    pub model_type: Option<String>,
    #[serde(default)]
    pub endpoints: Vec<String>,
    #[serde(default)]
    pub supported_parameters: Option<Vec<String>>,
    #[serde(default)]
    pub published_row: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct MediaCapabilityInputs {
    #[serde(default)]
    pub provider_info: Option<ProviderModelInfoInput>,
    #[serde(default)]
    pub surfaces: Vec<MediaSurface>,
    #[serde(default)]
    pub openrouter_live: Option<Value>,
    #[serde(default)]
    pub models_dev_entry: Option<Value>,
    #[serde(default)]
    pub litellm_entry: Option<Value>,
    #[serde(default)]
    pub learned_facts: Vec<Value>,
    #[serde(default)]
    pub operator_overrides: Map<String, Value>,
    #[serde(default)]
    pub provider_list_as_of: Option<String>,
    #[serde(default)]
    pub openrouter_live_as_of: Option<String>,
    #[serde(default)]
    pub models_dev_as_of: Option<String>,
    #[serde(default)]
    pub litellm_as_of: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct MediaCapabilityProfile {
    pub operations: Vec<String>,
    pub sync_mode: String,
    pub accepts_encodings: Vec<String>,
    pub supports_mask: Option<bool>,
    pub max_input_images: Option<i64>,
    pub accepted_sizes: Option<Vec<String>>,
    pub accepted_aspect_ratios: Option<Vec<String>>,
    pub accepted_resolutions: Option<Vec<String>>,
    pub accepted_durations: Option<Vec<Value>>,
    pub accepted_formats: Option<Vec<String>>,
    pub accepted_voices: Option<Vec<String>>,
    pub supports_streaming: Option<bool>,
    pub supported_generation_methods: Vec<String>,
    pub supported_parameters: Vec<String>,
    pub required_params: Vec<String>,
    pub refused_params: Vec<String>,
    pub field_provenance: BTreeMap<String, (String, Option<String>)>,
}

fn string_vec(val: Option<&Value>) -> Option<Vec<String>> {
    let arr = val?.as_array()?;
    let mut out = Vec::new();
    for item in arr {
        if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
            let owned = s.to_string();
            if !out.contains(&owned) {
                out.push(owned);
            }
        }
    }
    (!out.is_empty()).then_some(out)
}

fn number_vec(val: Option<&Value>) -> Option<Vec<Value>> {
    let arr = val?.as_array()?;
    let mut out: Vec<Value> = Vec::new();
    for item in arr {
        if item.is_number() && !out.contains(item) {
            out.push(item.clone());
        }
    }
    (!out.is_empty()).then_some(out)
}

fn sorted_set(set: HashSet<String>) -> Vec<String> {
    let mut out: Vec<String> = set.into_iter().collect();
    out.sort();
    out
}

fn operations_from_modalities(mod_opt: Option<&DeclaredModalities>) -> HashSet<String> {
    let Some(m) = mod_opt else {
        return HashSet::new();
    };
    let inputs: HashSet<String> = m.inputs.iter().map(|w| modality_word(w)).collect();
    let outputs: HashSet<String> = m.outputs.iter().map(|w| modality_word(w)).collect();
    let mut ops = HashSet::new();
    if outputs.contains("image") {
        ops.insert(MEDIA_OPERATION_IMAGE_GENERATE.to_string());
        if inputs.contains("image") {
            ops.insert(MEDIA_OPERATION_IMAGE_EDIT.to_string());
        }
    }
    if outputs.contains("video") {
        ops.insert(MEDIA_OPERATION_VIDEO_CREATE.to_string());
    }
    if outputs.contains("audio") {
        ops.insert(MEDIA_OPERATION_SPEECH.to_string());
    }
    if inputs.contains("audio") && outputs.contains("text") {
        ops.insert(MEDIA_OPERATION_TRANSCRIBE.to_string());
    }
    if outputs.contains("ocr") {
        ops.insert(MEDIA_OPERATION_OCR.to_string());
    }
    ops
}

fn modalities_from_mapping(entry: Option<&Map<String, Value>>) -> Option<DeclaredModalities> {
    let map = entry?;
    let arch = map.get("architecture").and_then(Value::as_object);
    let mods = map.get("modalities").and_then(Value::as_object);
    let pairs = [
        (
            arch.and_then(|a| a.get("input_modalities")),
            arch.and_then(|a| a.get("output_modalities")),
        ),
        (map.get("input_modalities"), map.get("output_modalities")),
        (
            mods.and_then(|m| m.get("input")),
            mods.and_then(|m| m.get("output")),
        ),
    ];
    for (in_v, out_v) in pairs {
        if let (Some(ins), Some(outs)) = (string_vec(in_v), string_vec(out_v)) {
            return Some(DeclaredModalities {
                inputs: ins.into_iter().map(|s| s.to_lowercase()).collect(),
                outputs: outs.into_iter().map(|s| s.to_lowercase()).collect(),
            });
        }
    }
    None
}

fn operations_from_words<'a>(words: impl IntoIterator<Item = &'a str>) -> HashSet<String> {
    let mut ops = HashSet::new();
    for w in words {
        for op in operations_from_word(w) {
            ops.insert((*op).to_string());
        }
    }
    ops
}

fn surface_encodings(surface: &MediaSurface) -> HashSet<String> {
    let mut out = HashSet::new();
    if surface.encoding.as_deref() == Some(MEDIA_ENCODING_JSON)
        || matches!(
            surface.shape.as_str(),
            MEDIA_SHAPE_GEMINI_TTS
                | MEDIA_SHAPE_GEMINI_TRANSCRIBE
                | MEDIA_SHAPE_GEMINI_TRANSLATE
                | MEDIA_SHAPE_MISTRAL_IMAGE_TOOL
                | MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE
                | MEDIA_SHAPE_MISTRAL_OCR
                | MEDIA_SHAPE_GEMINI_NATIVE_OCR
                | MEDIA_SHAPE_VISION_OCR_CHAT
        )
    {
        out.insert("json".to_string());
        return out;
    }
    if surface.operation == MEDIA_OPERATION_IMAGE_EDIT {
        out.insert("multipart".to_string());
        out.insert("json".to_string());
        return out;
    }
    if matches!(
        surface.operation.as_str(),
        MEDIA_OPERATION_TRANSCRIBE
            | MEDIA_OPERATION_TRANSLATE
            | MEDIA_OPERATION_VIDEO_CREATE
            | MEDIA_OPERATION_OCR
    ) {
        out.insert("multipart".to_string());
        return out;
    }
    out.insert("json".to_string());
    out
}

pub fn resolve_media_capability_profile(
    _model_ref: &str,
    inputs: &MediaCapabilityInputs,
) -> MediaCapabilityProfile {
    let mut provenance: BTreeMap<String, (String, Option<String>)> = BTreeMap::new();
    let row_owned: Map<String, Value> = match inputs
        .provider_info
        .as_ref()
        .and_then(|p| p.published_row.as_ref())
    {
        Some(Value::Object(m)) => m.clone(),
        Some(Value::String(s)) => serde_json::from_str::<Value>(s)
            .ok()
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default(),
        _ => Map::new(),
    };
    let row = &row_owned;
    let overrides = &inputs.operator_overrides;

    let methods_set: HashSet<String> = string_vec(
        row.get("supportedGenerationMethods")
            .or_else(|| row.get("supported_generation_methods")),
    )
    .unwrap_or_default()
    .into_iter()
    .collect();
    if !methods_set.is_empty() {
        provenance.insert(
            "supported_generation_methods".to_string(),
            (
                SOURCE_PROVIDER_LIST.to_string(),
                inputs.provider_list_as_of.clone(),
            ),
        );
    }

    // supported_parameters
    let mut supported_params = HashSet::new();
    if let Some(sp) = inputs
        .provider_info
        .as_ref()
        .and_then(|p| p.supported_parameters.as_ref())
    {
        supported_params.extend(sp.iter().cloned());
        provenance.insert(
            "supported_parameters".to_string(),
            (
                SOURCE_PROVIDER_LIST.to_string(),
                inputs.provider_list_as_of.clone(),
            ),
        );
    } else if let Some(rp) = string_vec(row.get("supported_parameters")) {
        supported_params.extend(rp);
        provenance.insert(
            "supported_parameters".to_string(),
            (
                SOURCE_PROVIDER_LIST.to_string(),
                inputs.provider_list_as_of.clone(),
            ),
        );
    } else if let Some(live_sp) = inputs
        .openrouter_live
        .as_ref()
        .and_then(Value::as_object)
        .and_then(|o| string_vec(o.get("supported_parameters")))
    {
        supported_params.extend(live_sp);
        provenance.insert(
            "supported_parameters".to_string(),
            (
                SOURCE_OPENROUTER_LIVE.to_string(),
                inputs.openrouter_live_as_of.clone(),
            ),
        );
    }

    // operations ladder
    let mut operations = HashSet::new();
    if let Some(ov_ops) = string_vec(overrides.get("operations")) {
        for op in ov_ops {
            if CAPABILITY_OPERATIONS.contains(&op.as_str()) {
                operations.insert(op);
            }
        }
        if !operations.is_empty() {
            provenance.insert(
                "operations".to_string(),
                (SOURCE_OPERATOR.to_string(), None),
            );
        }
    }

    if operations.is_empty() {
        let mut p_ops = HashSet::new();
        if let Some(info) = &inputs.provider_info {
            p_ops.extend(operations_from_modalities(info.modalities.as_ref()));
            if let Some(mt) = &info.model_type {
                p_ops.extend(operations_from_words([mt.as_str()]));
            }
            p_ops.extend(operations_from_words(
                info.endpoints.iter().map(String::as_str),
            ));
        }
        if !row.is_empty() {
            p_ops.extend(operations_from_modalities(
                modalities_from_mapping(Some(row)).as_ref(),
            ));
            let mut row_words = Vec::new();
            for key in [
                "model_type",
                "type",
                "reported_type",
                "mode",
                "task",
                "sub_type",
                "pipeline_tag",
            ] {
                if let Some(s) = row
                    .get(key)
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    row_words.push(s.to_string());
                }
            }
            for key in [
                "supported_endpoint_types",
                "supported_endpoints",
                "endpoints",
                "supportedGenerationMethods",
                "supported_generation_methods",
            ] {
                if let Some(seq) = string_vec(row.get(key)) {
                    row_words.extend(seq);
                }
            }
            p_ops.extend(operations_from_words(row_words.iter().map(String::as_str)));
            if let Some(caps) = row.get("capabilities").and_then(Value::as_object) {
                for (flag, op) in [
                    ("ocr", MEDIA_OPERATION_OCR),
                    ("audio_speech", MEDIA_OPERATION_SPEECH),
                    ("audio_transcription", MEDIA_OPERATION_TRANSCRIBE),
                    ("realtime_transcription", MEDIA_OPERATION_TRANSCRIBE),
                    ("image_generation", MEDIA_OPERATION_IMAGE_GENERATE),
                ] {
                    if caps.get(flag).and_then(Value::as_bool) == Some(true) {
                        p_ops.insert(op.to_string());
                    }
                }
                if caps.get("audio").and_then(Value::as_bool) == Some(true)
                    && caps.get("completion_chat").and_then(Value::as_bool) == Some(true)
                {
                    p_ops.insert(MEDIA_OPERATION_TRANSCRIBE.to_string());
                }
            }
        }
        p_ops.extend(operations_from_words(
            methods_set.iter().map(String::as_str),
        ));
        if !p_ops.is_empty() {
            operations = p_ops;
            provenance.insert(
                "operations".to_string(),
                (
                    SOURCE_PROVIDER_LIST.to_string(),
                    inputs.provider_list_as_of.clone(),
                ),
            );
        }
    }

    if operations.is_empty()
        && let Some(live_obj) = inputs.openrouter_live.as_ref().and_then(Value::as_object)
    {
        let live_ops = operations_from_modalities(modalities_from_mapping(Some(live_obj)).as_ref());
        if !live_ops.is_empty() {
            operations = live_ops;
            provenance.insert(
                "operations".to_string(),
                (
                    SOURCE_OPENROUTER_LIVE.to_string(),
                    inputs.openrouter_live_as_of.clone(),
                ),
            );
        }
    }

    if operations.is_empty()
        && let Some(md_obj) = inputs.models_dev_entry.as_ref().and_then(Value::as_object)
    {
        let mut md_ops = operations_from_modalities(modalities_from_mapping(Some(md_obj)).as_ref());
        let mut words = Vec::new();
        for key in ["mode", "type"] {
            if let Some(s) = md_obj
                .get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                words.push(s);
            }
        }
        md_ops.extend(operations_from_words(words));
        if !md_ops.is_empty() {
            operations = md_ops;
            provenance.insert(
                "operations".to_string(),
                (
                    SOURCE_MODELS_DEV.to_string(),
                    inputs.models_dev_as_of.clone(),
                ),
            );
        }
    }

    if operations.is_empty()
        && let Some(ll_obj) = inputs.litellm_entry.as_ref().and_then(Value::as_object)
    {
        let mut ll_ops = operations_from_modalities(modalities_from_mapping(Some(ll_obj)).as_ref());
        for key in ["words", "endpoints"] {
            if let Some(seq) = string_vec(ll_obj.get(key)) {
                ll_ops.extend(operations_from_words(seq.iter().map(String::as_str)));
            }
        }
        if !ll_ops.is_empty() {
            operations = ll_ops;
            provenance.insert(
                "operations".to_string(),
                (SOURCE_LITELLM.to_string(), inputs.litellm_as_of.clone()),
            );
        }
    }

    if operations.is_empty() && !inputs.surfaces.is_empty() {
        for s in &inputs.surfaces {
            if CAPABILITY_OPERATIONS.contains(&s.operation.as_str()) {
                operations.insert(s.operation.clone());
            }
        }
        if !operations.is_empty() {
            provenance.insert(
                "operations".to_string(),
                (SOURCE_PROVIDER_DEFAULT.to_string(), None),
            );
        }
    }

    // sync_mode
    let mut sync_mode = "unknown".to_string();
    if let Some(sm) = overrides
        .get("sync_mode")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        sync_mode = sm.to_string();
        provenance.insert("sync_mode".to_string(), (SOURCE_OPERATOR.to_string(), None));
    } else if operations.contains(MEDIA_OPERATION_VIDEO_CREATE)
        || methods_set
            .iter()
            .any(|m| m.eq_ignore_ascii_case("predictlongrunning"))
    {
        sync_mode = "async_job".to_string();
        provenance.insert(
            "sync_mode".to_string(),
            provenance
                .get("operations")
                .cloned()
                .unwrap_or_else(|| (SOURCE_PROVIDER_DEFAULT.to_string(), None)),
        );
    } else if operations
        .iter()
        .any(|op| SYNC_OPERATIONS.contains(&op.as_str()))
    {
        sync_mode = "sync".to_string();
        provenance.insert(
            "sync_mode".to_string(),
            provenance
                .get("operations")
                .cloned()
                .unwrap_or_else(|| (SOURCE_PROVIDER_DEFAULT.to_string(), None)),
        );
    }

    let matched_surfaces: Vec<&MediaSurface> = if operations.is_empty() {
        inputs.surfaces.iter().collect()
    } else {
        inputs
            .surfaces
            .iter()
            .filter(|s| operations.contains(&s.operation))
            .collect()
    };

    // learned param facts
    let mut latest_param: HashMap<String, (String, String)> = HashMap::new();
    let mut learned_enums: HashMap<String, Vec<String>> = HashMap::new();
    let mut refused_encodings: HashSet<String> = HashSet::new();
    for fact in &inputs.learned_facts {
        let Some(fobj) = fact.as_object() else {
            continue;
        };
        if fobj.get("stale").and_then(Value::as_bool).unwrap_or(false) {
            continue;
        }
        let kind = fobj.get("fact_kind").and_then(Value::as_str).unwrap_or("");
        let detail = fobj.get("detail").and_then(Value::as_str).unwrap_or("");
        let confirmed = fobj
            .get("last_confirmed_at")
            .or_else(|| fobj.get("learned_at"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let (has_sep, field_name) = match detail.split_once(':') {
            Some((_, rhs)) => (true, rhs),
            None => (false, ""),
        };
        if kind == FACT_MEDIA_PARAM_REQUIRED || kind == FACT_MEDIA_PARAM_REFUSED {
            let target = if has_sep && !field_name.is_empty() {
                field_name
            } else {
                detail
            };
            if target.is_empty() {
                continue;
            }
            let replace = latest_param
                .get(target)
                .is_none_or(|(_, prev_ts)| confirmed > *prev_ts);
            if replace {
                latest_param.insert(target.to_string(), (kind.to_string(), confirmed));
            }
        } else if kind == FACT_MEDIA_PARAM_ENUM && has_sep && !field_name.is_empty() {
            if let Some(vals) = string_vec(fobj.get("value")) {
                learned_enums.insert(field_name.to_string(), vals);
            }
        } else if kind == FACT_MEDIA_ENCODING_REFUSED {
            let enc_name = if has_sep && !field_name.is_empty() {
                field_name
            } else {
                detail
            };
            if !enc_name.trim().is_empty() {
                refused_encodings.insert(enc_name.trim().to_ascii_lowercase());
            }
        }
    }

    let learned_required: HashSet<String> = latest_param
        .iter()
        .filter(|(_, (k, _))| k == FACT_MEDIA_PARAM_REQUIRED)
        .map(|(n, _)| n.clone())
        .collect();
    let learned_refused: HashSet<String> = latest_param
        .iter()
        .filter(|(_, (k, _))| k == FACT_MEDIA_PARAM_REFUSED)
        .map(|(n, _)| n.clone())
        .collect();

    // encodings
    let mut accepts_encodings = HashSet::new();
    if let Some(ov_enc) = string_vec(overrides.get("accepts_encodings")) {
        for e in ov_enc {
            accepts_encodings.insert(e.to_ascii_lowercase());
        }
        provenance.insert(
            "accepts_encodings".to_string(),
            (SOURCE_OPERATOR.to_string(), None),
        );
    } else if !matched_surfaces.is_empty() {
        for s in &matched_surfaces {
            accepts_encodings.extend(surface_encodings(s));
        }
        for re in &refused_encodings {
            accepts_encodings.remove(re);
        }
        if !accepts_encodings.is_empty() {
            provenance.insert(
                "accepts_encodings".to_string(),
                (SOURCE_PROVIDER_DEFAULT.to_string(), None),
            );
        }
    }

    // streaming
    let mut supports_streaming = None;
    if let Some(b) = overrides.get("supports_streaming").and_then(Value::as_bool) {
        supports_streaming = Some(b);
        provenance.insert(
            "supports_streaming".to_string(),
            (SOURCE_OPERATOR.to_string(), None),
        );
    } else if !matched_surfaces.is_empty() {
        supports_streaming = Some(matched_surfaces.iter().any(|s| s.stream));
        provenance.insert(
            "supports_streaming".to_string(),
            (SOURCE_PROVIDER_DEFAULT.to_string(), None),
        );
    }

    // formats & voices
    let accepted_formats = if let Some(ov) = string_vec(overrides.get("accepted_formats")) {
        provenance.insert(
            "accepted_formats".to_string(),
            (SOURCE_OPERATOR.to_string(), None),
        );
        Some(ov)
    } else if let Some(le) = learned_enums.get("response_format") {
        provenance.insert(
            "accepted_formats".to_string(),
            (SOURCE_LEARNED.to_string(), None),
        );
        Some(le.clone())
    } else if let Some(rf) = string_vec(row.get("supported_formats").or_else(|| row.get("formats")))
    {
        provenance.insert(
            "accepted_formats".to_string(),
            (
                SOURCE_PROVIDER_LIST.to_string(),
                inputs.provider_list_as_of.clone(),
            ),
        );
        Some(rf)
    } else {
        let mut s_formats = Vec::new();
        for s in &matched_surfaces {
            if let Some(fmts) = &s.formats {
                for f in fmts {
                    if !s_formats.contains(f) {
                        s_formats.push(f.clone());
                    }
                }
            }
        }
        if !s_formats.is_empty() {
            provenance.insert(
                "accepted_formats".to_string(),
                (SOURCE_PROVIDER_DEFAULT.to_string(), None),
            );
            Some(s_formats)
        } else {
            None
        }
    };

    let accepted_voices = if let Some(ov) = string_vec(overrides.get("accepted_voices")) {
        provenance.insert(
            "accepted_voices".to_string(),
            (SOURCE_OPERATOR.to_string(), None),
        );
        Some(ov)
    } else if let Some(le) = learned_enums.get("voice") {
        provenance.insert(
            "accepted_voices".to_string(),
            (SOURCE_LEARNED.to_string(), None),
        );
        Some(le.clone())
    } else if let Some(rv) = string_vec(row.get("supported_voices").or_else(|| row.get("voices"))) {
        provenance.insert(
            "accepted_voices".to_string(),
            (
                SOURCE_PROVIDER_LIST.to_string(),
                inputs.provider_list_as_of.clone(),
            ),
        );
        Some(rv)
    } else {
        let mut s_voices = Vec::new();
        for s in &matched_surfaces {
            if let Some(vs) = &s.voices {
                for v in vs {
                    if !s_voices.contains(v) {
                        s_voices.push(v.clone());
                    }
                }
            }
        }
        if !s_voices.is_empty() {
            provenance.insert(
                "accepted_voices".to_string(),
                (SOURCE_PROVIDER_DEFAULT.to_string(), None),
            );
            Some(s_voices)
        } else {
            None
        }
    };

    let mut resolve_str_list =
        |field_name: &str, enum_key: &str, row_keys: &[&str]| -> Option<Vec<String>> {
            if let Some(ov) = string_vec(overrides.get(field_name)) {
                provenance.insert(field_name.to_string(), (SOURCE_OPERATOR.to_string(), None));
                return Some(ov);
            }
            if let Some(le) = learned_enums.get(enum_key) {
                provenance.insert(field_name.to_string(), (SOURCE_LEARNED.to_string(), None));
                return Some(le.clone());
            }
            for rk in row_keys {
                if let Some(rv) = string_vec(row.get(*rk)) {
                    provenance.insert(
                        field_name.to_string(),
                        (
                            SOURCE_PROVIDER_LIST.to_string(),
                            inputs.provider_list_as_of.clone(),
                        ),
                    );
                    return Some(rv);
                }
            }
            None
        };

    let accepted_sizes = resolve_str_list("accepted_sizes", "size", &["supported_sizes", "sizes"]);
    let accepted_aspect_ratios = resolve_str_list(
        "accepted_aspect_ratios",
        "aspect_ratio",
        &["supported_aspect_ratios", "aspect_ratios"],
    );
    let accepted_resolutions = resolve_str_list(
        "accepted_resolutions",
        "resolution",
        &["supported_resolutions", "resolutions"],
    );

    let accepted_durations = if let Some(ov) = number_vec(overrides.get("accepted_durations")) {
        provenance.insert(
            "accepted_durations".to_string(),
            (SOURCE_OPERATOR.to_string(), None),
        );
        Some(ov)
    } else if let Some(rd) = number_vec(
        row.get("supported_durations")
            .or_else(|| row.get("durations")),
    ) {
        provenance.insert(
            "accepted_durations".to_string(),
            (
                SOURCE_PROVIDER_LIST.to_string(),
                inputs.provider_list_as_of.clone(),
            ),
        );
        Some(rd)
    } else {
        None
    };

    let supports_mask = if let Some(b) = overrides.get("supports_mask").and_then(Value::as_bool) {
        provenance.insert(
            "supports_mask".to_string(),
            (SOURCE_OPERATOR.to_string(), None),
        );
        Some(b)
    } else if let Some(b) = row.get("supports_mask").and_then(Value::as_bool) {
        provenance.insert(
            "supports_mask".to_string(),
            (
                SOURCE_PROVIDER_LIST.to_string(),
                inputs.provider_list_as_of.clone(),
            ),
        );
        Some(b)
    } else {
        None
    };

    let max_input_images = if let Some(n) = overrides
        .get("max_input_images")
        .and_then(|v| v.as_i64())
        .filter(|n| *n > 0)
    {
        provenance.insert(
            "max_input_images".to_string(),
            (SOURCE_OPERATOR.to_string(), None),
        );
        Some(n)
    } else if let Some(n) = row
        .get("max_input_images")
        .and_then(|v| v.as_i64())
        .filter(|n| *n > 0)
    {
        provenance.insert(
            "max_input_images".to_string(),
            (
                SOURCE_PROVIDER_LIST.to_string(),
                inputs.provider_list_as_of.clone(),
            ),
        );
        Some(n)
    } else {
        None
    };

    let op_req: HashSet<String> = string_vec(overrides.get("required_params"))
        .unwrap_or_default()
        .into_iter()
        .collect();
    let op_ref: HashSet<String> = string_vec(overrides.get("refused_params"))
        .unwrap_or_default()
        .into_iter()
        .collect();
    let mut required_params = op_req.clone();
    for item in &learned_required {
        if !op_ref.contains(item) {
            required_params.insert(item.clone());
        }
    }
    let mut refused_params = op_ref.clone();
    for item in &learned_refused {
        if !op_req.contains(item) {
            refused_params.insert(item.clone());
        }
    }
    if !op_req.is_empty() {
        provenance.insert(
            "required_params".to_string(),
            (SOURCE_OPERATOR.to_string(), None),
        );
    } else if !learned_required.is_empty() {
        provenance.insert(
            "required_params".to_string(),
            (SOURCE_LEARNED.to_string(), None),
        );
    }
    if !op_ref.is_empty() {
        provenance.insert(
            "refused_params".to_string(),
            (SOURCE_OPERATOR.to_string(), None),
        );
    } else if !learned_refused.is_empty() {
        provenance.insert(
            "refused_params".to_string(),
            (SOURCE_LEARNED.to_string(), None),
        );
    }

    MediaCapabilityProfile {
        operations: sorted_set(operations),
        sync_mode,
        accepts_encodings: sorted_set(accepts_encodings),
        supports_mask,
        max_input_images,
        accepted_sizes,
        accepted_aspect_ratios,
        accepted_resolutions,
        accepted_durations,
        accepted_formats,
        accepted_voices,
        supports_streaming,
        supported_generation_methods: sorted_set(methods_set),
        supported_parameters: sorted_set(supported_params),
        required_params: sorted_set(required_params),
        refused_params: sorted_set(refused_params),
        field_provenance: provenance,
    }
}

// ---------------------------------------------------------------------------
// Endpoint Ladder (`application/media/endpoint_ladder.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaEndpointCandidate {
    pub surface: MediaSurface,
    pub source: String,
    pub detail: String,
    pub guessed: bool,
    pub refused: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedMediaEndpointLadder {
    pub model_ref: String,
    pub operation: String,
    pub candidates: Vec<MediaEndpointCandidate>,
    pub winner: Option<MediaEndpointCandidate>,
    pub capability: Option<MediaCapabilityProfile>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasuredMediaEndpointEntry {
    pub provider_id: String,
    pub model_id: String,
    pub operation: String,
    pub surface_key: String,
    #[serde(default)]
    pub measured_at: String,
    #[serde(default)]
    pub evidence: String,
}

fn lookup_measured<'a>(
    entries: &'a [MeasuredMediaEndpointEntry],
    provider_key: &str,
    item_key: &str,
    operation: &str,
) -> Option<&'a MeasuredMediaEndpointEntry> {
    let op = operation.trim();
    if let Some(exact) = entries.iter().find(|e| {
        e.provider_id == provider_key && e.model_id == item_key && e.operation.trim() == op
    }) {
        return Some(exact);
    }
    let fp = provider_key.trim().to_lowercase();
    let fi = item_key.trim().to_lowercase();
    entries.iter().find(|e| {
        e.provider_id.trim().to_lowercase() == fp
            && e.model_id.trim().to_lowercase() == fi
            && e.operation.trim() == op
    })
}

fn collect_learned_endpoint_signals(
    learned_facts: &[Value],
    provider_key: &str,
    item_key: &str,
    full_ref: &str,
    operation: &str,
) -> (Vec<String>, HashSet<String>) {
    let fp = provider_key.to_lowercase();
    let fi = item_key.to_lowercase();
    let fr = full_ref.to_lowercase();
    let op_prefix = format!("{operation}:");

    let mut specific_proven = Vec::new();
    let mut wide_proven = Vec::new();
    let mut refused = HashSet::new();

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
        let fact_item = fobj
            .get("model_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if !fp.is_empty() && fact_provider.to_lowercase() != fp {
            continue;
        }
        let ffi = fact_item.to_lowercase();
        let is_wide = fact_item == "*";
        if !is_wide && ffi != fi && ffi != fr {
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
        let val = fobj.get("value");

        if kind == FACT_MEDIA_ENDPOINT_SURFACE {
            if !detail.is_empty() && detail != operation {
                continue;
            }
            let target = if is_wide {
                &mut wide_proven
            } else {
                &mut specific_proven
            };
            if let Some(s) = val
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let owned = s.to_string();
                if !target.contains(&owned) {
                    target.push(owned);
                }
            } else if let Some(arr) = string_vec(val) {
                for key in arr {
                    if !target.contains(&key) {
                        target.push(key);
                    }
                }
            }
        } else if kind == FACT_MEDIA_ENDPOINT_REFUSED {
            if let Some(rest) = detail.strip_prefix(&op_prefix) {
                let rk = rest.trim();
                if !rk.is_empty() {
                    refused.insert(rk.to_string());
                }
            } else if detail == operation
                && let Some(rk) = val
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            {
                refused.insert(rk.to_string());
            }
        }
    }

    let mut proven = specific_proven;
    for item in wide_proven {
        if !proven.contains(&item) {
            proven.push(item);
        }
    }
    (proven, refused)
}

fn capability_matches_surface(
    surface: &MediaSurface,
    capability: Option<&MediaCapabilityProfile>,
) -> (bool, String, String) {
    let Some(cap) = capability else {
        return (false, String::new(), String::new());
    };
    let methods: HashSet<String> = cap
        .supported_generation_methods
        .iter()
        .map(|m| m.trim().to_ascii_lowercase())
        .collect();
    if methods.is_empty() {
        return (false, String::new(), String::new());
    }
    let shape = surface.shape.to_ascii_lowercase();
    let path = surface.path.to_ascii_lowercase();
    let source = cap
        .field_provenance
        .get("supported_generation_methods")
        .map(|(s, _)| s.clone())
        .unwrap_or_else(|| SOURCE_PROVIDER_LIST.to_string());

    if methods.contains("generatecontent")
        && (shape.contains("generate_content") || path.contains(":generatecontent"))
    {
        return (
            true,
            source,
            "supported_generation_methods:generateContent".to_string(),
        );
    }
    if methods.contains("predictlongrunning")
        && (shape.ends_with("_lro") || path.contains(":predictlongrunning"))
    {
        return (
            true,
            source,
            "supported_generation_methods:predictLongRunning".to_string(),
        );
    }
    if methods.contains("predict") && (shape.contains("_predict") || path.ends_with(":predict")) {
        return (
            true,
            source,
            "supported_generation_methods:predict".to_string(),
        );
    }
    (false, String::new(), String::new())
}

pub fn resolve_media_endpoint_ladder(
    target_ref: &str,
    operation: &str,
    surfaces: &[MediaSurface],
    capability_profile: Option<&MediaCapabilityProfile>,
    overrides: Option<&MediaOverridesDocument>,
    learned_facts: &[Value],
    measured: &[MeasuredMediaEndpointEntry],
) -> ResolvedMediaEndpointLadder {
    let pool = effective_surfaces_for(surfaces, operation);
    if pool.is_empty() {
        return ResolvedMediaEndpointLadder {
            model_ref: target_ref.to_string(),
            operation: operation.to_string(),
            candidates: Vec::new(),
            winner: None,
            capability: capability_profile.cloned(),
        };
    }

    let cleaned_ref = target_ref.trim();
    let (provider_key, item_key) = cleaned_ref.split_once('/').unwrap_or(("", cleaned_ref));

    let override_doc = effective_media_override(overrides, cleaned_ref, operation);
    let pinned_key = override_doc.pinned_surface().map(ToString::to_string);
    let preferred_key = if pinned_key.is_some() {
        None
    } else {
        override_doc.preferred_surface.clone()
    };

    let (proven_keys, refused_keys) = collect_learned_endpoint_signals(
        learned_facts,
        provider_key,
        item_key,
        cleaned_ref,
        operation,
    );
    let measured_entry = lookup_measured(measured, provider_key, item_key, operation);
    let measured_key = measured_entry.map(|m| m.surface_key.as_str());

    let mut ranked: Vec<((u8, u8, usize, usize), MediaEndpointCandidate)> = Vec::new();
    for (decl_idx, surface) in pool.into_iter().enumerate() {
        let keys = surface.keys();
        let is_pinned = pinned_key.as_deref().is_some_and(|pk| keys.contains(pk));
        let is_preferred = preferred_key.as_deref().is_some_and(|pk| keys.contains(pk));
        let is_refused = !is_pinned && keys.iter().any(|k| refused_keys.contains(k));

        let mut proven_rank = proven_keys.len();
        let mut is_proven = false;
        for (idx, pk) in proven_keys.iter().enumerate() {
            if keys.contains(pk) {
                proven_rank = idx;
                is_proven = true;
                break;
            }
        }

        let is_measured = measured_key.is_some_and(|mk| keys.contains(mk));
        let (cap_matched, cap_source, cap_detail) =
            capability_matches_surface(&surface, capability_profile);

        let (tier, sub_rank, source, mut detail) = if is_pinned {
            (
                0u8,
                0usize,
                SOURCE_OPERATOR.to_string(),
                "pinned".to_string(),
            )
        } else if is_preferred {
            (
                1,
                0,
                SOURCE_OPERATOR.to_string(),
                "preferred_surface".to_string(),
            )
        } else if is_proven {
            (
                2,
                proven_rank,
                SOURCE_LEARNED.to_string(),
                FACT_MEDIA_ENDPOINT_SURFACE.to_string(),
            )
        } else if is_measured {
            let det = measured_entry
                .map(|m| m.measured_at.as_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("measured")
                .to_string();
            (3, 0, SOURCE_MEASURED.to_string(), det)
        } else if cap_matched {
            (4, 0, cap_source, cap_detail)
        } else {
            (5, 0, SOURCE_PROVIDER_DEFAULT.to_string(), String::new())
        };

        let demoted = u8::from(is_refused);
        if is_refused {
            if detail.is_empty() {
                detail = FACT_MEDIA_ENDPOINT_REFUSED.to_string();
            } else {
                detail = format!("{detail};refused");
            }
        }

        let candidate = MediaEndpointCandidate {
            surface,
            source,
            detail,
            guessed: false,
            refused: is_refused,
        };
        ranked.push(((demoted, tier, sub_rank, decl_idx), candidate));
    }

    ranked.sort_by_key(|(k, _)| *k);
    let candidates: Vec<MediaEndpointCandidate> = ranked.into_iter().map(|(_, c)| c).collect();
    let winner = candidates.first().cloned();
    ResolvedMediaEndpointLadder {
        model_ref: target_ref.to_string(),
        operation: operation.to_string(),
        candidates,
        winner,
        capability: capability_profile.cloned(),
    }
}

// ---------------------------------------------------------------------------
// PinnedMediaClient Routing Metadata (`providers/media/jobs.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedJobTarget {
    pub method: String,
    pub url: String,
    pub query_params: BTreeMap<String, String>,
    pub auth: bool,
    pub auth_header: Option<String>,
    pub surface_shape: Option<String>,
    pub surface_id: Option<String>,
}

fn select_pinned_surface(
    surfaces: &[MediaSurface],
    operation: &str,
    job_dialect: Option<&str>,
) -> Option<MediaSurface> {
    if let Some(dialect) = job_dialect.filter(|s| !s.is_empty()) {
        for candidate in surfaces_for(surfaces, operation) {
            if candidate.shape == dialect || candidate.surface_id.as_deref() == Some(dialect) {
                return Some(candidate);
            }
        }
    }
    surface_for(surfaces, operation)
}

fn job_auth_header(surfaces: &[MediaSurface], job_dialect: Option<&str>) -> Option<String> {
    let ops = [
        MEDIA_OPERATION_VIDEO_CONTENT,
        MEDIA_OPERATION_VIDEO_RETRIEVE,
    ];
    if let Some(dialect) = job_dialect.filter(|s| !s.is_empty()) {
        for op in ops {
            for candidate in surfaces_for(surfaces, op) {
                if candidate.shape == dialect || candidate.surface_id.as_deref() == Some(dialect) {
                    return candidate.auth_header;
                }
            }
        }
    }
    for op in ops {
        let candidates = surfaces_for(surfaces, op);
        if let Some(first) = candidates.first() {
            return first.auth_header.clone();
        }
    }
    None
}

pub struct PinnedJobTargetInput<'a> {
    pub provider_id: &'a str,
    pub base_url: &'a str,
    pub surfaces: &'a [MediaSurface],
    pub operation: Option<&'a str>,
    pub upstream_id: &'a str,
    pub result_url: Option<&'a str>,
    pub query: &'a HashMap<String, String>,
    pub job_dialect: Option<&'a str>,
    pub auth_header_override: Option<&'a str>,
}

pub fn resolve_pinned_job_target(
    input: &PinnedJobTargetInput<'_>,
) -> Result<PinnedJobTarget, String> {
    let provider_id = input.provider_id;
    let base_url = input.base_url;
    let surfaces = input.surfaces;
    let operation = input.operation;
    let upstream_id = input.upstream_id;
    let result_url = input.result_url;
    let query = input.query;
    let job_dialect = input.job_dialect;
    let auth_header_override = input.auth_header_override;
    if let Some(op) = operation {
        let surface = select_pinned_surface(surfaces, op, job_dialect)
            .ok_or_else(|| format!("{provider_id} declares no {op} endpoint."))?;
        let url = media_url(base_url, &job_path(&surface.path, upstream_id));
        let mut params = BTreeMap::new();
        for (k, v) in query {
            if surface.query.contains(k) {
                params.insert(k.clone(), v.clone());
            }
        }
        let method = if op == MEDIA_OPERATION_VIDEO_DELETE {
            "DELETE"
        } else {
            "GET"
        };
        return Ok(PinnedJobTarget {
            method: method.to_string(),
            url,
            query_params: params,
            auth: true,
            auth_header: auth_header_override
                .map(ToString::to_string)
                .or(surface.auth_header),
            surface_shape: Some(surface.shape),
            surface_id: surface.surface_id,
        });
    }

    if let Some(u) = result_url
        && (u.starts_with("https://") || u.starts_with("http://"))
    {
        let auth = same_host(u, base_url);
        let eff_auth_header = if auth {
            auth_header_override
                .map(ToString::to_string)
                .or_else(|| job_auth_header(surfaces, job_dialect))
        } else {
            auth_header_override.map(ToString::to_string)
        };
        return Ok(PinnedJobTarget {
            method: "GET".to_string(),
            url: u.to_string(),
            query_params: BTreeMap::new(),
            auth,
            auth_header: eff_auth_header,
            surface_shape: None,
            surface_id: None,
        });
    }

    Err(format!(
        "{provider_id} gave no address to fetch the video from."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_path_veo_and_standard() {
        assert_eq!(
            job_path(
                "https://generativelanguage.googleapis.com/v1beta/{id}",
                "op-123"
            ),
            "https://generativelanguage.googleapis.com/v1beta/operations/op-123"
        );
        assert_eq!(
            job_path(
                "https://generativelanguage.googleapis.com/v1beta/{id}",
                "models/veo-2/operations/abc"
            ),
            "https://generativelanguage.googleapis.com/v1beta/models/veo-2/operations/abc"
        );
        assert_eq!(
            job_path("videos/{id}/content", "vid/1"),
            "videos/vid%2F1/content"
        );
    }

    #[test]
    fn rail_routing_rejects_model_not_on_rail() {
        let cfg = RailConfigInput {
            model: Some("openai/gpt-image-1".to_string()),
            fallbacks: None,
            paused: None,
        };
        let known = vec!["openai".to_string(), "gemini".to_string()];
        let out = plan_media_route(MediaRail::Image, "gemini/imagen-3", &cfg, &known);
        assert!(!out.ok);
        assert_eq!(out.status_code, Some(400));
    }
}

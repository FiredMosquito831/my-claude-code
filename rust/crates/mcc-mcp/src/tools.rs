//! Media and WebSearch MCP tool definitions and argument validators.
//!
//! 100% parity with `src/my_claude_code/mcp_media/tools.py` and
//! `src/my_claude_code/api/websearch_mcp_routes.py`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

pub const MCP_MEDIA_SERVER_NAME: &str = "mcc_media";
pub const MCP_WEBSEARCH_SERVER_NAME: &str = "mcc-websearch";

pub const TOOL_MEDIA_STATUS: &str = "media_status";
pub const TOOL_GENERATE_IMAGE: &str = "generate_image";
pub const TOOL_EDIT_IMAGE: &str = "edit_image";
pub const TOOL_CREATE_IMAGE_VARIATION: &str = "create_image_variation";
pub const TOOL_SPEAK: &str = "speak";
pub const TOOL_LIST_VOICES: &str = "list_voices";
pub const TOOL_TRANSCRIBE: &str = "transcribe";
pub const TOOL_TRANSLATE_AUDIO: &str = "translate_audio";
pub const TOOL_CREATE_VIDEO: &str = "create_video";
pub const TOOL_EDIT_VIDEO: &str = "edit_video";
pub const TOOL_GET_VIDEO: &str = "get_video";
pub const TOOL_LIST_VIDEOS: &str = "list_videos";
pub const TOOL_DELETE_VIDEO: &str = "delete_video";
pub const TOOL_OCR_DOCUMENT: &str = "ocr_document";

pub const TOOL_WEB_SEARCH: &str = "web_search";
pub const TOOL_WEB_FETCH: &str = "web_fetch";
pub const TOOL_SEARCH_DOCS: &str = "search_docs";

pub const MEDIA_OPERATION_IMAGE_GENERATE: &str = "image_generate";
pub const MEDIA_OPERATION_IMAGE_EDIT: &str = "image_edit";
pub const MEDIA_OPERATION_IMAGE_VARIATION: &str = "image_variation";
pub const MEDIA_OPERATION_SPEECH: &str = "speech";
pub const MEDIA_OPERATION_TRANSCRIBE: &str = "transcribe";
pub const MEDIA_OPERATION_TRANSLATE: &str = "translate";
pub const MEDIA_OPERATION_VIDEO_CREATE: &str = "video_create";
pub const MEDIA_OPERATION_VIDEO_EDIT: &str = "video_edit";
pub const MEDIA_OPERATION_OCR: &str = "ocr";

pub const SAVE_TO_ARGUMENT: &str = "save_to";
pub const SAVE_IMAGES_ARGUMENT: &str = "save_images";
pub const MODEL_ARGUMENT: &str = "model";
pub const OPERATION_ARGUMENT: &str = "operation";
pub const VIDEO_ID_ARGUMENT: &str = "video_id";
pub const WAIT_SECONDS_ARGUMENT: &str = "wait_seconds";
pub const POLL_INTERVAL_SECONDS_ARGUMENT: &str = "poll_interval_seconds";
pub const VARIANT_ARGUMENT: &str = "variant";
pub const PROVIDER_ARGUMENT: &str = "provider";
pub const LIMIT_ARGUMENT: &str = "limit";
pub const AFTER_ARGUMENT: &str = "after";
pub const ORDER_ARGUMENT: &str = "order";

/// Door file field descriptor mapped to a local-path MCP argument.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileArgument {
    pub argument: String,
    pub door_field: String,
    pub many: bool,
    pub description: String,
}

/// One derived MCP tool definition plus its routing metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaTool {
    pub name: String,
    pub definition: Value,
    #[serde(default)]
    pub operation: String,
    #[serde(default)]
    pub endpoint: String,
    #[serde(default)]
    pub rail: String,
    #[serde(default)]
    pub models: Vec<String>,
    #[serde(default)]
    pub file_arguments: BTreeMap<String, FileArgument>,
    #[serde(default)]
    pub jobs_endpoint: String,
}

impl MediaTool {
    /// Returns `true` when calling this tool triggers a billable media operation.
    pub fn spends(&self) -> bool {
        !self.operation.is_empty()
    }
}

const OPERATION_TOOLS: &[(&str, &str, &str)] = &[
    (
        MEDIA_OPERATION_IMAGE_GENERATE,
        TOOL_GENERATE_IMAGE,
        "Generate images from a text prompt through MCC's {rail} rail. The provider bills each call. Saves each picture as a file and returns its path and the picture.",
    ),
    (
        MEDIA_OPERATION_IMAGE_EDIT,
        TOOL_EDIT_IMAGE,
        "Edit or combine local image files with a text prompt through MCC's {rail} rail. The provider bills each call. Saves each picture as a file and returns its path and the picture.",
    ),
    (
        MEDIA_OPERATION_IMAGE_VARIATION,
        TOOL_CREATE_IMAGE_VARIATION,
        "Create variations of a local image file through MCC's {rail} rail. The provider bills each call. Saves each picture as a file and returns its path and the picture.",
    ),
    (
        MEDIA_OPERATION_SPEECH,
        TOOL_SPEAK,
        "Turn text into speech through MCC's {rail} rail. The provider bills each call. Saves the audio as a file and returns its path.",
    ),
    (
        MEDIA_OPERATION_TRANSCRIBE,
        TOOL_TRANSCRIBE,
        "Transcribe a local audio file to text through MCC's {rail} rail. The provider bills each call. Returns the transcript.",
    ),
    (
        MEDIA_OPERATION_TRANSLATE,
        TOOL_TRANSLATE_AUDIO,
        "Translate a local audio file into English text through MCC's {rail} rail. The provider bills each call. Returns the text.",
    ),
    (
        MEDIA_OPERATION_VIDEO_CREATE,
        TOOL_CREATE_VIDEO,
        "Start a video job through MCC's {rail} rail. The provider bills the job. Returns its id at once (or waits up to wait_seconds); call get_video with it to see progress and save the video when the job is done.",
    ),
    (
        MEDIA_OPERATION_VIDEO_EDIT,
        TOOL_EDIT_VIDEO,
        "Edit or extend a video through MCC's {rail} rail. The provider bills the job. Returns its id at once (or waits up to wait_seconds); call get_video with it to see progress and save the video when the job is done.",
    ),
    (
        MEDIA_OPERATION_OCR,
        TOOL_OCR_DOCUMENT,
        "Extract text and markdown from a local document, image, or URL through MCC's {rail} rail. The provider bills each call. Returns the extracted markdown (and saves extracted markdown/images when asked).",
    ),
];

const BUCKET_LABELS: &[(&str, &str)] = &[
    ("required_by", "required by"),
    ("accepted_by", "taken by"),
    ("refused_by", "refused by"),
    ("not_forwarded_by", "not sent to"),
    ("not_known_for", "not known for"),
];

const CAPABILITY_FIELD_HINTS: &[(&str, &str, &str)] = &[
    ("size", "accepted_sizes", "accepted sizes"),
    (
        "aspect_ratio",
        "accepted_aspect_ratios",
        "accepted aspect ratios",
    ),
    ("resolution", "accepted_resolutions", "accepted resolutions"),
    ("seconds", "accepted_durations", "accepted durations (s)"),
    ("response_format", "accepted_formats", "accepted formats"),
    ("output_format", "accepted_formats", "accepted formats"),
    ("voice", "accepted_voices", "accepted voices"),
];

fn operation_spec(operation: &str) -> Option<(&'static str, &'static str)> {
    OPERATION_TOOLS
        .iter()
        .find(|(op, _, _)| *op == operation)
        .map(|(_, name, purpose)| (*name, *purpose))
}

fn is_server_owned_field(operation: &str, field_name: &str) -> bool {
    match operation {
        MEDIA_OPERATION_IMAGE_GENERATE => {
            matches!(
                field_name,
                "stream" | "partial_images" | "response_format" | "user"
            )
        }
        MEDIA_OPERATION_IMAGE_EDIT => matches!(
            field_name,
            "stream" | "partial_images" | "response_format" | "user" | "images"
        ),
        MEDIA_OPERATION_IMAGE_VARIATION => {
            matches!(field_name, "stream" | "response_format" | "user")
        }
        MEDIA_OPERATION_SPEECH => field_name == "stream_format",
        MEDIA_OPERATION_TRANSCRIBE => field_name == "stream",
        _ => false,
    }
}

fn file_argument_for(operation: &str, field_name: &str) -> Option<FileArgument> {
    match (operation, field_name) {
        (MEDIA_OPERATION_IMAGE_VARIATION, "image") => Some(FileArgument {
            argument: "image_path".to_string(),
            door_field: "image".to_string(),
            many: false,
            description:
                "The local image file to create variations of, as a path. It is uploaded to MCC."
                    .to_string(),
        }),
        (MEDIA_OPERATION_VIDEO_EDIT, "video") => Some(FileArgument {
            argument: "video_path".to_string(),
            door_field: "video".to_string(),
            many: false,
            description: "A local video file to edit or extend, as a path. It is uploaded to MCC."
                .to_string(),
        }),
        (MEDIA_OPERATION_OCR, "file") => Some(FileArgument {
            argument: "file_path".to_string(),
            door_field: "file".to_string(),
            many: false,
            description:
                "The local document or image file to OCR, as a path. It is uploaded to MCC."
                    .to_string(),
        }),
        (_, "image") => Some(FileArgument {
            argument: "image_paths".to_string(),
            door_field: "image".to_string(),
            many: true,
            description:
                "Local image file(s) to edit or combine, as paths. Each file is uploaded to MCC."
                    .to_string(),
        }),
        (_, "mask") => Some(FileArgument {
            argument: "mask_path".to_string(),
            door_field: "mask".to_string(),
            many: false,
            description: "A local PNG mask; its transparent areas are the ones to change."
                .to_string(),
        }),
        (_, "file") => Some(FileArgument {
            argument: "audio_path".to_string(),
            door_field: "file".to_string(),
            many: false,
            description: "The local audio file to read, as a path. It is uploaded to MCC."
                .to_string(),
        }),
        (_, "input_reference") => Some(FileArgument {
            argument: "input_reference_path".to_string(),
            door_field: "input_reference".to_string(),
            many: false,
            description: "A local image or video the video starts from, as a path.".to_string(),
        }),
        _ => None,
    }
}

fn required_file_argument(operation: &str) -> Option<&'static str> {
    match operation {
        MEDIA_OPERATION_IMAGE_EDIT => Some("image_paths"),
        MEDIA_OPERATION_IMAGE_VARIATION => Some("image_path"),
        _ => None,
    }
}

fn saves_files(operation: &str) -> bool {
    matches!(
        operation,
        MEDIA_OPERATION_IMAGE_GENERATE
            | MEDIA_OPERATION_IMAGE_EDIT
            | MEDIA_OPERATION_IMAGE_VARIATION
            | MEDIA_OPERATION_SPEECH
            | MEDIA_OPERATION_OCR
    )
}

fn save_to_property() -> Value {
    json!({
        "type": "string",
        "description": "Optional folder, or file name, for the result. A relative path is resolved against the folder the app started the media server in. An existing file is never overwritten: a new name is chosen instead."
    })
}

fn wait_seconds_property() -> Value {
    json!({
        "type": "integer",
        "description": "Optional. Seconds to wait for the video job to complete before returning (0 to 45; default 0 returns immediately). If it finishes within the wait window, the video is saved to disk."
    })
}

fn poll_interval_property() -> Value {
    json!({
        "type": "integer",
        "description": "Optional. Seconds between status checks while waiting (1 to 15; default 5)."
    })
}

fn spending_annotations() -> Value {
    json!({
        "readOnlyHint": false,
        "destructiveHint": false,
        "idempotentHint": false,
        "openWorldHint": true
    })
}

fn status_annotations() -> Value {
    json!({
        "readOnlyHint": true,
        "openWorldHint": false
    })
}

fn get_video_annotations() -> Value {
    json!({
        "readOnlyHint": true,
        "openWorldHint": true
    })
}

fn delete_video_annotations() -> Value {
    json!({
        "readOnlyHint": false,
        "destructiveHint": true,
        "idempotentHint": false,
        "openWorldHint": true
    })
}

fn python_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(b) => {
            if *b {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn as_str_list(value: Option<&Value>) -> Vec<String> {
    let Some(Value::Array(items)) = value else {
        return Vec::new();
    };
    items.iter().map(python_str).collect()
}

fn bucket_text(entry: &Map<String, Value>) -> String {
    let required: HashSet<String> = as_str_list(entry.get("required_by")).into_iter().collect();
    let mut parts = Vec::new();
    for (key, label) in BUCKET_LABELS {
        let mut refs = as_str_list(entry.get(*key));
        if *key == "accepted_by" {
            refs.retain(|r| !required.contains(r));
        }
        if !refs.is_empty() {
            parts.push(format!("{label} {}", refs.join(", ")));
        }
    }
    parts.join("; ")
}

fn plain_type(value: Option<&Value>) -> Option<String> {
    match value {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Array(items)) => items.first().and_then(|v| v.as_str()).map(str::to_string),
        _ => None,
    }
}

fn plain_items(value: Option<&Value>) -> Option<Value> {
    let Some(Value::Object(obj)) = value else {
        return None;
    };
    plain_type(obj.get("type")).map(|kind| json!({ "type": kind }))
}

fn model_properties<'a>(
    schemas: &'a [Option<&'a Map<String, Value>>],
    name: &str,
) -> Vec<&'a Map<String, Value>> {
    let mut found = Vec::new();
    for schema_opt in schemas {
        let Some(schema) = schema_opt else {
            continue;
        };
        let Some(Value::Object(props)) = schema.get("properties") else {
            continue;
        };
        if let Some(Value::Object(prop)) = props.get(name)
            && !prop.contains_key("not")
        {
            found.push(prop);
        }
    }
    found
}

fn field_property(
    entry: &Map<String, Value>,
    stated: &[&Map<String, Value>],
    serving_count: usize,
) -> Map<String, Value> {
    let mut prop = Map::new();
    let kind = stated.iter().find_map(|p| plain_type(p.get("type")));
    if let Some(ref k) = kind {
        prop.insert("type".to_string(), Value::String(k.clone()));
        if k == "array"
            && let Some(items) = stated.iter().find_map(|p| plain_items(p.get("items")))
        {
            prop.insert("items".to_string(), items);
        }
    }

    let values: Vec<&Vec<Value>> = stated
        .iter()
        .filter_map(|p| p.get("enum").and_then(Value::as_array))
        .collect();
    let every_model_states_the_same = values.len() == serving_count
        && !values.is_empty()
        && values.windows(2).all(|w| w[0] == w[1]);

    let mut description = bucket_text(entry);
    if every_model_states_the_same {
        prop.insert("enum".to_string(), Value::Array(values[0].clone()));
    } else if !values.is_empty() {
        let mut listed: Vec<Value> = Vec::new();
        for stated_values in &values {
            for v in *stated_values {
                if !listed.contains(v) {
                    listed.push(v.clone());
                }
            }
        }
        let formatted: Vec<String> = listed
            .iter()
            .map(|v| match v {
                Value::String(s) => s.clone(),
                other => serde_json::to_string(other).unwrap_or_default(),
            })
            .collect();
        let stated_text = format!("values stated: {}", formatted.join(", "));
        if description.is_empty() {
            description = stated_text;
        } else {
            description = format!("{description}; {stated_text}");
        }
    }
    if !description.is_empty() {
        prop.insert("description".to_string(), Value::String(description));
    }
    prop
}

fn append_capability_hints(
    properties: &mut Map<String, Value>,
    serving: &[String],
    caps_by_ref: &HashMap<String, &Map<String, Value>>,
) {
    if !serving.iter().any(|r| caps_by_ref.contains_key(r)) {
        return;
    }
    for (arg_name, prop_val) in properties.iter_mut() {
        let Some(prop) = prop_val.as_object_mut() else {
            continue;
        };
        let desc = prop
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mut notes: Vec<String> = Vec::new();

        if arg_name == "mask_path" {
            let yes: Vec<&str> = serving
                .iter()
                .filter(|r| {
                    caps_by_ref
                        .get(r.as_str())
                        .and_then(|c| c.get("supports_mask"))
                        .and_then(Value::as_bool)
                        == Some(true)
                })
                .map(String::as_str)
                .collect();
            let no: Vec<&str> = serving
                .iter()
                .filter(|r| {
                    caps_by_ref
                        .get(r.as_str())
                        .and_then(|c| c.get("supports_mask"))
                        .and_then(Value::as_bool)
                        == Some(false)
                })
                .map(String::as_str)
                .collect();
            if !yes.is_empty() {
                notes.push(format!("mask supported by {}", yes.join(", ")));
            }
            if !no.is_empty() {
                notes.push(format!("mask not supported by {}", no.join(", ")));
            }
        } else if arg_name == "image_paths" {
            let limits: Vec<String> = serving
                .iter()
                .filter_map(|r| {
                    caps_by_ref
                        .get(r.as_str())
                        .and_then(|c| c.get("max_input_images"))
                        .and_then(Value::as_i64)
                        .map(|n| format!("{r}: {n}"))
                })
                .collect();
            if !limits.is_empty() {
                notes.push(format!("max input images: {}", limits.join(", ")));
            }
        } else if let Some((_, cap_key, label)) = CAPABILITY_FIELD_HINTS
            .iter()
            .find(|(arg, _, _)| *arg == arg_name)
            && !prop.contains_key("enum")
            && !desc.contains("values stated:")
        {
            let mut collected: Vec<String> = Vec::new();
            for r in serving {
                if let Some(Value::Array(raw_vals)) =
                    caps_by_ref.get(r.as_str()).and_then(|c| c.get(*cap_key))
                {
                    for item in raw_vals {
                        let text = python_str(item);
                        if !collected.contains(&text) {
                            collected.push(text);
                        }
                    }
                }
            }
            if !collected.is_empty() {
                let mut shown = collected
                    .iter()
                    .take(12)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ");
                if collected.len() > 12 {
                    shown.push_str(&format!(", ... (+{} more)", collected.len() - 12));
                }
                notes.push(format!("{label}: {shown}"));
            }
        }

        if !notes.is_empty() {
            let joined = notes.join("; ");
            let updated = if desc.is_empty() {
                joined
            } else {
                format!("{desc}; {joined}")
            };
            prop.insert("description".to_string(), Value::String(updated));
        }
    }
}

fn non_empty_str(val: Option<&Value>) -> Option<String> {
    match val {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(Value::Null) | None => None,
        Some(other) => {
            let s = python_str(other);
            if s.is_empty() { None } else { Some(s) }
        }
    }
}

#[derive(Default)]
struct CatalogueKeyOrders {
    rail_ops: HashMap<usize, Vec<String>>,
    field_orders: HashMap<(usize, String), Vec<String>>,
}

struct JsonKeyScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
    orders: CatalogueKeyOrders,
}

impl<'a> JsonKeyScanner<'a> {
    fn new(raw: &'a str) -> Self {
        Self {
            bytes: raw.as_bytes(),
            pos: 0,
            orders: CatalogueKeyOrders::default(),
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse_string(&mut self) -> Option<String> {
        self.skip_ws();
        if self.pos >= self.bytes.len() || self.bytes[self.pos] != b'"' {
            return None;
        }
        let start = self.pos;
        self.pos += 1;
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b'\\' => {
                    self.pos += 2;
                }
                b'"' => {
                    self.pos += 1;
                    let slice = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
                    return serde_json::from_str::<String>(slice).ok();
                }
                _ => {
                    self.pos += 1;
                }
            }
        }
        None
    }

    fn skip_value(&mut self) -> Option<()> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return None;
        }
        match self.bytes[self.pos] {
            b'"' => {
                let _ = self.parse_string()?;
                Some(())
            }
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b'}') {
                    self.pos += 1;
                    return Some(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.skip_ws();
                    if self.bytes.get(self.pos) != Some(&b':') {
                        return None;
                    }
                    self.pos += 1;
                    self.skip_value()?;
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(&b',') => self.pos += 1,
                        Some(&b'}') => {
                            self.pos += 1;
                            return Some(());
                        }
                        _ => return None,
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b']') {
                    self.pos += 1;
                    return Some(());
                }
                loop {
                    self.skip_value()?;
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(&b',') => self.pos += 1,
                        Some(&b']') => {
                            self.pos += 1;
                            return Some(());
                        }
                        _ => return None,
                    }
                }
            }
            _ => {
                while self.pos < self.bytes.len()
                    && !matches!(
                        self.bytes[self.pos],
                        b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n'
                    )
                {
                    self.pos += 1;
                }
                Some(())
            }
        }
    }

    fn scan_object_keys(&mut self) -> Option<Vec<String>> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'{') {
            self.skip_value()?;
            return None;
        }
        self.pos += 1;
        self.skip_ws();
        let mut keys = Vec::new();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Some(keys);
        }
        loop {
            let key = self.parse_string()?;
            keys.push(key);
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return None;
            }
            self.pos += 1;
            self.skip_value()?;
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b'}') => {
                    self.pos += 1;
                    return Some(keys);
                }
                _ => return None,
            }
        }
    }

    fn scan_op_object(&mut self, rail_idx: usize, op_name: &str) -> Option<()> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'{') {
            return self.skip_value();
        }
        self.pos += 1;
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Some(());
        }
        loop {
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return None;
            }
            self.pos += 1;
            if key == "fields" {
                if let Some(field_keys) = self.scan_object_keys() {
                    self.orders
                        .field_orders
                        .insert((rail_idx, op_name.to_string()), field_keys);
                }
            } else {
                self.skip_value()?;
            }
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b'}') => {
                    self.pos += 1;
                    return Some(());
                }
                _ => return None,
            }
        }
    }

    fn scan_rail_object(&mut self, rail_idx: usize) -> Option<()> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'{') {
            return self.skip_value();
        }
        self.pos += 1;
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Some(());
        }
        loop {
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return None;
            }
            self.pos += 1;
            if key == "operations" {
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b'{') {
                    self.pos += 1;
                    self.skip_ws();
                    let mut op_keys = Vec::new();
                    if self.bytes.get(self.pos) == Some(&b'}') {
                        self.pos += 1;
                    } else {
                        loop {
                            let op_name = self.parse_string()?;
                            op_keys.push(op_name.clone());
                            self.skip_ws();
                            if self.bytes.get(self.pos) != Some(&b':') {
                                return None;
                            }
                            self.pos += 1;
                            self.scan_op_object(rail_idx, &op_name)?;
                            self.skip_ws();
                            match self.bytes.get(self.pos) {
                                Some(&b',') => self.pos += 1,
                                Some(&b'}') => {
                                    self.pos += 1;
                                    break;
                                }
                                _ => return None,
                            }
                        }
                    }
                    self.orders.rail_ops.insert(rail_idx, op_keys);
                } else {
                    self.skip_value()?;
                }
            } else {
                self.skip_value()?;
            }
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b'}') => {
                    self.pos += 1;
                    return Some(());
                }
                _ => return None,
            }
        }
    }

    fn scan_root(&mut self) {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'{') {
            return;
        }
        self.pos += 1;
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            return;
        }
        loop {
            let Some(key) = self.parse_string() else {
                return;
            };
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return;
            }
            self.pos += 1;
            if key == "rails" {
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b'[') {
                    self.pos += 1;
                    self.skip_ws();
                    if self.bytes.get(self.pos) != Some(&b']') {
                        let mut rail_idx = 0usize;
                        loop {
                            if self.scan_rail_object(rail_idx).is_none() {
                                return;
                            }
                            rail_idx += 1;
                            self.skip_ws();
                            match self.bytes.get(self.pos) {
                                Some(&b',') => self.pos += 1,
                                Some(&b']') => {
                                    self.pos += 1;
                                    break;
                                }
                                _ => return,
                            }
                        }
                    } else {
                        self.pos += 1;
                    }
                } else if self.skip_value().is_none() {
                    return;
                }
            } else if self.skip_value().is_none() {
                return;
            }
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => self.pos += 1,
                Some(&b'}') => return,
                _ => return,
            }
        }
    }
}

fn operation_tool(
    rail: &Map<String, Value>,
    operation: &str,
    info: &Map<String, Value>,
    schemas_by_model: &HashMap<String, &Map<String, Value>>,
    caps_by_ref: &HashMap<String, &Map<String, Value>>,
    jobs_endpoint: &str,
    field_order: Option<&[String]>,
) -> Option<MediaTool> {
    let serving = as_str_list(info.get("models"));
    let (name, purpose_template) = operation_spec(operation)?;
    if serving.is_empty() {
        return None;
    }

    let label = non_empty_str(rail.get("label"))
        .or_else(|| non_empty_str(rail.get("rail")))
        .unwrap_or_else(|| "media".to_string());

    let schemas: Vec<Option<&Map<String, Value>>> = serving
        .iter()
        .map(|r| schemas_by_model.get(r).copied())
        .collect();

    let mut properties = Map::new();
    properties.insert(
        MODEL_ARGUMENT.to_string(),
        json!({
            "type": "string",
            "enum": serving,
            "description": "Optional. Leave it out to use the rail in its order (primary first, then its fallbacks); naming one ref uses only that entry."
        }),
    );

    let mut required: Vec<String> = Vec::new();
    let mut file_arguments: BTreeMap<String, FileArgument> = BTreeMap::new();
    let serving_set: HashSet<&str> = serving.iter().map(String::as_str).collect();

    if let Some(Value::Object(fields)) = info.get("fields") {
        let ordered_fields: Vec<&str> = match field_order {
            Some(order) => {
                let mut keys: Vec<&str> = order
                    .iter()
                    .map(String::as_str)
                    .filter(|k| fields.contains_key(*k))
                    .collect();
                for k in fields.keys() {
                    if !keys.contains(&k.as_str()) {
                        keys.push(k.as_str());
                    }
                }
                keys
            }
            None => fields.keys().map(String::as_str).collect(),
        };
        for field_name in ordered_fields {
            let Some(entry_val) = fields.get(field_name) else {
                continue;
            };
            if is_server_owned_field(operation, field_name) {
                continue;
            }
            let Some(entry) = entry_val.as_object() else {
                continue;
            };
            let mut unable: HashSet<String> =
                as_str_list(entry.get("refused_by")).into_iter().collect();
            for item in as_str_list(entry.get("not_forwarded_by")) {
                unable.insert(item);
            }
            if serving_set.iter().all(|m| unable.contains(*m)) {
                continue;
            }

            let argument: String;
            let prop: Map<String, Value>;
            if let Some(file_arg) = file_argument_for(operation, field_name) {
                argument = file_arg.argument.clone();
                let mut map = Map::new();
                map.insert(
                    "type".to_string(),
                    Value::String(if file_arg.many { "array" } else { "string" }.to_string()),
                );
                if file_arg.many {
                    map.insert("items".to_string(), json!({ "type": "string" }));
                }
                let buckets = bucket_text(entry);
                let desc = if buckets.is_empty() {
                    file_arg.description.clone()
                } else {
                    format!("{} ({buckets})", file_arg.description)
                };
                map.insert("description".to_string(), Value::String(desc));
                prop = map;
                file_arguments.insert(argument.clone(), file_arg);
            } else {
                argument = field_name.to_string();
                let stated = model_properties(&schemas, field_name);
                prop = field_property(entry, &stated, serving.len());
            }

            properties.insert(argument.clone(), Value::Object(prop));
            let required_by: HashSet<String> =
                as_str_list(entry.get("required_by")).into_iter().collect();
            if serving_set.iter().all(|m| required_by.contains(*m)) && !required.contains(&argument)
            {
                required.push(argument);
            }
        }
    }

    let mut req_file = required_file_argument(operation);
    if operation == MEDIA_OPERATION_OCR
        && properties.contains_key("file_path")
        && !["document_url", "image_url", "document"]
            .iter()
            .any(|k| properties.contains_key(*k))
    {
        req_file = Some("file_path");
    }
    if let Some(rf) = req_file
        && properties.contains_key(rf)
        && !required.iter().any(|r| r == rf)
    {
        required.push(rf.to_string());
    }

    if !caps_by_ref.is_empty() {
        append_capability_hints(&mut properties, &serving, caps_by_ref);
    }

    if matches!(
        operation,
        MEDIA_OPERATION_VIDEO_CREATE | MEDIA_OPERATION_VIDEO_EDIT
    ) {
        properties.insert(WAIT_SECONDS_ARGUMENT.to_string(), wait_seconds_property());
        properties.insert(
            POLL_INTERVAL_SECONDS_ARGUMENT.to_string(),
            poll_interval_property(),
        );
    }

    if operation == MEDIA_OPERATION_OCR {
        properties.insert(
            SAVE_IMAGES_ARGUMENT.to_string(),
            json!({
                "type": "boolean",
                "description": "Optional. When true (default when save_to is set or include_image_base64 is true), save extracted page images to disk and return their paths."
            }),
        );
    }

    if saves_files(operation) {
        properties.insert(SAVE_TO_ARGUMENT.to_string(), save_to_property());
    }

    let mut schema = Map::new();
    schema.insert("type".to_string(), Value::String("object".to_string()));
    schema.insert("properties".to_string(), Value::Object(properties));
    if !required.is_empty() {
        schema.insert(
            "required".to_string(),
            Value::Array(required.into_iter().map(Value::String).collect()),
        );
    }

    let purpose = purpose_template.replace("{rail}", &label);
    let description = format!(
        "{purpose} Models on the rail, in order: {}. A field not listed here is passed to the provider unchanged.",
        serving.join(", ")
    );

    let definition = json!({
        "name": name,
        "description": description,
        "inputSchema": Value::Object(schema),
        "annotations": spending_annotations(),
    });

    Some(MediaTool {
        name: name.to_string(),
        definition,
        operation: operation.to_string(),
        endpoint: info
            .get("endpoint")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        rail: rail
            .get("rail")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        models: serving,
        file_arguments,
        jobs_endpoint: jobs_endpoint.to_string(),
    })
}

fn status_tool() -> MediaTool {
    MediaTool {
        name: TOOL_MEDIA_STATUS.to_string(),
        definition: json!({
            "name": TOOL_MEDIA_STATUS,
            "description": "Free. Which of MCC's media rails are configured and their models in order, the MCC address this server uses and whether it answers, where results are saved, and every result of this session -- including a call that finished after the app stopped waiting for it. Pass optional model and/or operation to inspect accepted, required, and refused parameters and learned constraints with zero spend.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    MODEL_ARGUMENT: {
                        "type": "string",
                        "description": "Optional. Model ref or id to inspect capabilities and parameter schema for."
                    },
                    OPERATION_ARGUMENT: {
                        "type": "string",
                        "description": "Optional. Media operation name to inspect (e.g. image_generate, image_edit, speech, video_create, ocr)."
                    }
                }
            },
            "annotations": status_annotations(),
        }),
        operation: String::new(),
        endpoint: String::new(),
        rail: String::new(),
        models: Vec::new(),
        file_arguments: BTreeMap::new(),
        jobs_endpoint: String::new(),
    }
}

fn list_voices_tool(speech: &MediaTool, endpoint: &str) -> MediaTool {
    MediaTool {
        name: TOOL_LIST_VOICES.to_string(),
        definition: json!({
            "name": TOOL_LIST_VOICES,
            "description": "Free. List available TTS voices across configured Speech rail models, optionally filtered by provider or model.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    PROVIDER_ARGUMENT: {
                        "type": "string",
                        "description": "Optional provider id filter."
                    },
                    MODEL_ARGUMENT: {
                        "type": "string",
                        "description": "Optional ref or id filter."
                    }
                }
            },
            "annotations": status_annotations(),
        }),
        operation: String::new(),
        endpoint: endpoint.to_string(),
        rail: speech.rail.clone(),
        models: speech.models.clone(),
        file_arguments: BTreeMap::new(),
        jobs_endpoint: String::new(),
    }
}

fn get_video_tool(create: &MediaTool) -> MediaTool {
    let jobs_ep = if create.jobs_endpoint.is_empty() {
        create.endpoint.clone()
    } else {
        create.jobs_endpoint.clone()
    };
    MediaTool {
        name: TOOL_GET_VIDEO.to_string(),
        definition: json!({
            "name": TOOL_GET_VIDEO,
            "description": "Free. Check a video job started with create_video or edit_video. While it runs this reports its progress (or waits up to wait_seconds); once it is done it saves the video as a file and returns its path.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    VIDEO_ID_ARGUMENT: {
                        "type": "string",
                        "description": "The id create_video or edit_video returned."
                    },
                    WAIT_SECONDS_ARGUMENT: wait_seconds_property(),
                    POLL_INTERVAL_SECONDS_ARGUMENT: poll_interval_property(),
                    VARIANT_ARGUMENT: {
                        "type": "string",
                        "description": "Optional asset variant to download when the job completes (when the provider publishes variants)."
                    },
                    SAVE_TO_ARGUMENT: save_to_property(),
                },
                "required": [VIDEO_ID_ARGUMENT],
            },
            "annotations": get_video_annotations(),
        }),
        operation: String::new(),
        endpoint: create.endpoint.clone(),
        rail: create.rail.clone(),
        models: create.models.clone(),
        file_arguments: BTreeMap::new(),
        jobs_endpoint: jobs_ep,
    }
}

fn list_videos_tool(create: &MediaTool, endpoint: &str) -> MediaTool {
    MediaTool {
        name: TOOL_LIST_VIDEOS.to_string(),
        definition: json!({
            "name": TOOL_LIST_VIDEOS,
            "description": "Free. List MCC's recorded video jobs across sessions, newest first by default.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    LIMIT_ARGUMENT: {
                        "type": "integer",
                        "description": "Optional maximum number of video jobs to return."
                    },
                    AFTER_ARGUMENT: {
                        "type": "string",
                        "description": "Optional cursor video_id for pagination."
                    },
                    ORDER_ARGUMENT: {
                        "type": "string",
                        "enum": ["asc", "desc"],
                        "description": "Optional sort order by creation time."
                    }
                }
            },
            "annotations": get_video_annotations(),
        }),
        operation: String::new(),
        endpoint: endpoint.to_string(),
        rail: create.rail.clone(),
        models: create.models.clone(),
        file_arguments: BTreeMap::new(),
        jobs_endpoint: endpoint.to_string(),
    }
}

fn delete_video_tool(create: &MediaTool, endpoint: &str) -> MediaTool {
    MediaTool {
        name: TOOL_DELETE_VIDEO.to_string(),
        definition: json!({
            "name": TOOL_DELETE_VIDEO,
            "description": "Delete a video job upstream (where supported) and from MCC's job store. Destructive.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    VIDEO_ID_ARGUMENT: {
                        "type": "string",
                        "description": "The video_id to delete."
                    }
                },
                "required": [VIDEO_ID_ARGUMENT],
            },
            "annotations": delete_video_annotations(),
        }),
        operation: String::new(),
        endpoint: endpoint.to_string(),
        rail: create.rail.clone(),
        models: create.models.clone(),
        file_arguments: BTreeMap::new(),
        jobs_endpoint: endpoint.to_string(),
    }
}

fn ordered_operation_keys(operations: &Map<String, Value>) -> Vec<&str> {
    let mut ordered = Vec::new();
    for (op, _, _) in OPERATION_TOOLS {
        if operations.contains_key(*op) {
            ordered.push(*op);
        }
    }
    for key in operations.keys() {
        if !ordered.contains(&key.as_str()) {
            ordered.push(key.as_str());
        }
    }
    ordered
}

/// Derive all media MCP tools from raw `GET /v1/media/models` JSON text,
/// preserving object key order for `rails[*].operations` and `fields`.
pub fn derive_tools_from_str(raw: &str) -> Result<Vec<MediaTool>, serde_json::Error> {
    let value: Value = serde_json::from_str(raw)?;
    if value.is_null() {
        return Ok(derive_tools(None));
    }
    let mut scanner = JsonKeyScanner::new(raw);
    scanner.scan_root();
    Ok(derive_tools_with_orders(
        Some(&value),
        Some(&scanner.orders),
    ))
}

/// Derive all media MCP tools from a `GET /v1/media/models` catalogue (`media_status` first).
pub fn derive_tools(catalogue: Option<&Value>) -> Vec<MediaTool> {
    derive_tools_with_orders(catalogue, None)
}

fn derive_tools_with_orders(
    catalogue: Option<&Value>,
    orders: Option<&CatalogueKeyOrders>,
) -> Vec<MediaTool> {
    let mut tools = vec![status_tool()];
    let Some(Value::Object(cat)) = catalogue else {
        return tools;
    };

    let mut schemas_by_model: HashMap<String, HashMap<String, &Map<String, Value>>> =
        HashMap::new();
    let mut capabilities_by_model: HashMap<String, HashMap<String, &Map<String, Value>>> =
        HashMap::new();

    if let Some(Value::Array(data)) = cat.get("data") {
        for entry_val in data {
            let Some(entry) = entry_val.as_object() else {
                continue;
            };
            let Some(Value::Object(operations)) = entry.get("operations") else {
                continue;
            };
            let model_ref = entry
                .get("id")
                .map(python_str)
                .unwrap_or_else(|| "None".to_string());
            let mut op_schemas = HashMap::new();
            let mut op_caps = HashMap::new();
            for (op, val) in operations {
                let Some(val_obj) = val.as_object() else {
                    continue;
                };
                if let Some(Value::Object(req_schema)) = val_obj.get("request_schema") {
                    op_schemas.insert(op.clone(), req_schema);
                }
                if let Some(Value::Object(caps)) = val_obj.get("capabilities") {
                    op_caps.insert(op.clone(), caps);
                }
            }
            schemas_by_model.insert(model_ref.clone(), op_schemas);
            capabilities_by_model.insert(model_ref, op_caps);
        }
    }

    let mut create_video: Option<MediaTool> = None;
    let mut video_jobs_endpoint = String::new();
    let mut video_delete_endpoint = String::new();
    let mut seen: HashSet<String> = HashSet::new();

    if let Some(Value::Array(rails)) = cat.get("rails") {
        for (rail_idx, rail_val) in rails.iter().enumerate() {
            let Some(rail) = rail_val.as_object() else {
                continue;
            };
            let Some(Value::Object(operations)) = rail.get("operations") else {
                continue;
            };
            let raw_jobs = operations
                .get(MEDIA_OPERATION_VIDEO_CREATE)
                .and_then(Value::as_object)
                .and_then(|v| v.get("jobs_endpoint"))
                .or_else(|| rail.get("jobs_endpoint"));
            if let Some(Value::String(s)) = raw_jobs
                && !s.trim().is_empty()
            {
                video_jobs_endpoint = s.trim().to_string();
            }

            let op_keys: Vec<&str> = match orders.and_then(|o| o.rail_ops.get(&rail_idx)) {
                Some(raw_ops) => {
                    let mut keys: Vec<&str> = raw_ops
                        .iter()
                        .map(String::as_str)
                        .filter(|k| operations.contains_key(*k))
                        .collect();
                    for k in ordered_operation_keys(operations) {
                        if !keys.contains(&k) {
                            keys.push(k);
                        }
                    }
                    keys
                }
                None => ordered_operation_keys(operations),
            };

            for op_key in op_keys {
                if seen.contains(op_key) {
                    continue;
                }
                let Some(info) = operations.get(op_key).and_then(Value::as_object) else {
                    continue;
                };
                let refs = as_str_list(info.get("models"));
                let mut by_model: HashMap<String, &Map<String, Value>> = HashMap::new();
                let mut caps_by_ref: HashMap<String, &Map<String, Value>> = HashMap::new();
                for r in &refs {
                    if let Some(schema) = schemas_by_model.get(r).and_then(|m| m.get(op_key)) {
                        by_model.insert(r.clone(), *schema);
                    }
                    if let Some(caps) = capabilities_by_model.get(r).and_then(|m| m.get(op_key)) {
                        caps_by_ref.insert(r.clone(), *caps);
                    }
                }
                let op_jobs = if matches!(
                    op_key,
                    MEDIA_OPERATION_VIDEO_CREATE | MEDIA_OPERATION_VIDEO_EDIT
                ) {
                    video_jobs_endpoint.as_str()
                } else {
                    ""
                };
                let field_order = orders
                    .and_then(|o| o.field_orders.get(&(rail_idx, op_key.to_string())))
                    .map(Vec::as_slice);
                let Some(tool) = operation_tool(
                    rail,
                    op_key,
                    info,
                    &by_model,
                    &caps_by_ref,
                    op_jobs,
                    field_order,
                ) else {
                    continue;
                };
                seen.insert(op_key.to_string());
                if op_key == MEDIA_OPERATION_SPEECH {
                    let voices_ep = info
                        .get("voices_endpoint")
                        .or_else(|| rail.get("voices_endpoint"))
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);
                    let speech_clone = tool.clone();
                    tools.push(tool);
                    if let Some(ep) = voices_ep {
                        tools.push(list_voices_tool(&speech_clone, &ep));
                    }
                } else if op_key == MEDIA_OPERATION_VIDEO_CREATE {
                    create_video = Some(tool.clone());
                    let raw_del = info
                        .get("delete_endpoint")
                        .or_else(|| info.get("video_delete"))
                        .or_else(|| rail.get("delete_endpoint"))
                        .or_else(|| rail.get("video_delete"))
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    if let Some(del_ep) = raw_del {
                        video_delete_endpoint = del_ep.to_string();
                    }
                    tools.push(tool);
                } else {
                    tools.push(tool);
                }
            }
        }
    }

    if let Some(create) = create_video {
        tools.push(get_video_tool(&create));
        if !video_jobs_endpoint.is_empty() {
            tools.push(list_videos_tool(&create, &video_jobs_endpoint));
        }
        if !video_delete_endpoint.is_empty() {
            tools.push(delete_video_tool(&create, &video_delete_endpoint));
        }
    }

    tools
}

/// Extract MCP tool wire definitions in order.
pub fn tool_definitions(tools: &[MediaTool]) -> Vec<Value> {
    tools.iter().map(|t| t.definition.clone()).collect()
}

/// Compact UTF-8 byte length of the `tools/list` definitions array.
pub fn tool_list_bytes(tools: &[MediaTool]) -> usize {
    serde_json::to_string(&tool_definitions(tools))
        .map(|s| s.len())
        .unwrap_or(0)
}

/// Return the three WebSearch MCP tools (`web_search`, `web_fetch`, `search_docs`),
/// matching `src/my_claude_code/api/websearch_mcp_routes.py:MCP_WEBSEARCH_TOOLS`.
pub fn websearch_tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": TOOL_WEB_SEARCH,
            "description": "Search the public web through MCC's configured Web Search route/chain and return normalized results.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Search query string."
                    },
                    "max_results": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "description": "Maximum number of results to return (1-20)."
                    },
                    "allowed_domains": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional domain allowlist."
                    },
                    "blocked_domains": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional domain blocklist."
                    },
                    "provider": {
                        "type": "string",
                        "description": "Optional web search backend provider override."
                    }
                },
                "required": ["query"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": TOOL_WEB_FETCH,
            "description": "Fetch a public HTTP/HTTPS page with SSRF egress checks and extract readable markdown or text.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "minLength": 1,
                        "description": "HTTP or HTTPS URL to fetch."
                    },
                    "extractor": {
                        "type": "string",
                        "enum": ["trafilatura", "basic"],
                        "description": "Optional HTML extractor override."
                    },
                    "max_chars": {
                        "type": "integer",
                        "minimum": 100,
                        "maximum": 100000,
                        "description": "Maximum extracted character limit (100-100000)."
                    }
                },
                "required": ["url"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": TOOL_SEARCH_DOCS,
            "description": "Search library and framework documentation via MCC's Context7 documentation adapter.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Documentation query or question."
                    },
                    "library": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Optional library or package name to focus Context7 lookup."
                    },
                    "max_results": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 20,
                        "description": "Maximum number of snippets to return (1-20)."
                    }
                },
                "required": ["query"],
                "additionalProperties": false
            }
        }),
    ]
}

/// Find a WebSearch tool definition by name.
pub fn websearch_tool_definition(name: &str) -> Option<Value> {
    websearch_tool_definitions()
        .into_iter()
        .find(|t| t.get("name").and_then(Value::as_str) == Some(name))
}

/// `{"available_tools": {name: inputSchema, ...}}` for `-32602` error data.
pub fn available_tools_error_data(tools: &[Value]) -> Value {
    let mut map = Map::new();
    for tool in tools {
        if let (Some(name), Some(schema)) = (
            tool.get("name").and_then(Value::as_str),
            tool.get("inputSchema"),
        ) {
            map.insert(name.to_string(), schema.clone());
        }
    }
    json!({ "available_tools": Value::Object(map) })
}

fn validate_domain_strings(raw: Option<&Value>, field_name: &str) -> Result<Vec<String>, String> {
    let Some(val) = raw else {
        return Ok(Vec::new());
    };
    if val.is_null() {
        return Ok(Vec::new());
    }
    let Some(arr) = val.as_array() else {
        return Err(format!(
            "Invalid '{field_name}': expected a list of non-empty strings."
        ));
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(s) = item.as_str() else {
            return Err(format!(
                "Invalid '{field_name}': expected a list of non-empty strings."
            ));
        };
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(format!(
                "Invalid '{field_name}': expected a list of non-empty strings."
            ));
        }
        out.push(
            trimmed
                .to_ascii_lowercase()
                .trim_end_matches('.')
                .to_string(),
        );
    }
    Ok(out)
}

fn validate_int_range(
    raw: Option<&Value>,
    field_name: &str,
    minimum: i64,
    maximum: i64,
    default: i64,
) -> Result<i64, String> {
    let Some(val) = raw else {
        return Ok(default);
    };
    if val.is_null() {
        return Ok(default);
    }
    if val.is_boolean() {
        return Err(format!(
            "Invalid '{field_name}': expected an integer between {minimum} and {maximum}."
        ));
    }
    let Some(n) = val.as_i64() else {
        return Err(format!(
            "Invalid '{field_name}': expected an integer between {minimum} and {maximum}."
        ));
    };
    if n < minimum || n > maximum {
        return Err(format!(
            "Invalid '{field_name}': expected an integer between {minimum} and {maximum}."
        ));
    }
    Ok(n)
}

/// Validate arguments for `web_search`, `web_fetch`, or `search_docs`,
/// matching `websearch_mcp_routes.py:_validate_tool_arguments`.
pub fn validate_websearch_arguments(
    tool_name: &str,
    raw_args: &Value,
) -> Result<Map<String, Value>, String> {
    let Some(tool_def) = websearch_tool_definition(tool_name) else {
        return Err(format!("Unknown tool: {tool_name}"));
    };
    let Some(raw_obj) = raw_args.as_object() else {
        return Err(format!(
            "Invalid arguments for {tool_name}: expected a JSON object."
        ));
    };
    let allowed_keys: BTreeSet<&str> = tool_def
        .get("inputSchema")
        .and_then(|s| s.get("properties"))
        .and_then(Value::as_object)
        .map(|p| p.keys().map(String::as_str).collect())
        .unwrap_or_default();

    let unexpected: Vec<&str> = raw_obj
        .keys()
        .map(String::as_str)
        .filter(|k| !allowed_keys.contains(k))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if !unexpected.is_empty() {
        return Err(format!(
            "Invalid arguments for {tool_name}: unexpected parameter(s) {}.",
            unexpected.join(", ")
        ));
    }

    match tool_name {
        TOOL_WEB_SEARCH => {
            let query = raw_obj
                .get("query")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    "Invalid arguments for web_search: 'query' must be a non-empty string."
                        .to_string()
                })?;
            let max_results =
                validate_int_range(raw_obj.get("max_results"), "max_results", 1, 20, 10)?;
            let allowed =
                validate_domain_strings(raw_obj.get("allowed_domains"), "allowed_domains")?;
            let blocked =
                validate_domain_strings(raw_obj.get("blocked_domains"), "blocked_domains")?;
            let provider = match raw_obj.get("provider") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
                _ => return Err("Invalid 'provider': expected a non-empty string.".to_string()),
            };
            let mut out = Map::new();
            out.insert("query".to_string(), Value::String(query.to_string()));
            out.insert("max_results".to_string(), json!(max_results));
            out.insert(
                "allowed_domains".to_string(),
                Value::Array(allowed.into_iter().map(Value::String).collect()),
            );
            out.insert(
                "blocked_domains".to_string(),
                Value::Array(blocked.into_iter().map(Value::String).collect()),
            );
            out.insert(
                "provider".to_string(),
                provider.map(Value::String).unwrap_or(Value::Null),
            );
            Ok(out)
        }
        TOOL_WEB_FETCH => {
            let url = raw_obj
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    "Invalid arguments for web_fetch: 'url' must be a non-empty string.".to_string()
                })?;
            let extractor = match raw_obj.get("extractor") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) if matches!(s.as_str(), "trafilatura" | "basic") => {
                    Some(s.clone())
                }
                _ => {
                    return Err(
                        "Invalid 'extractor': expected 'trafilatura' or 'basic'.".to_string()
                    );
                }
            };
            let max_chars =
                validate_int_range(raw_obj.get("max_chars"), "max_chars", 100, 100_000, 24_000)?;
            let mut out = Map::new();
            out.insert("url".to_string(), Value::String(url.to_string()));
            out.insert(
                "extractor".to_string(),
                extractor.map(Value::String).unwrap_or(Value::Null),
            );
            out.insert("max_chars".to_string(), json!(max_chars));
            Ok(out)
        }
        TOOL_SEARCH_DOCS => {
            let query = raw_obj
                .get("query")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    "Invalid arguments for search_docs: 'query' must be a non-empty string."
                        .to_string()
                })?;
            let library = match raw_obj.get("library") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
                _ => {
                    return Err(
                        "Invalid arguments for search_docs: 'library' must be a non-empty string."
                            .to_string(),
                    );
                }
            };
            let max_results =
                validate_int_range(raw_obj.get("max_results"), "max_results", 1, 20, 10)?;
            let combined_query = match &library {
                Some(lib) => format!("{lib} {query}").trim().to_string(),
                None => query.to_string(),
            };
            let mut out = Map::new();
            out.insert("query".to_string(), Value::String(combined_query));
            out.insert("raw_query".to_string(), Value::String(query.to_string()));
            out.insert(
                "library".to_string(),
                library.map(Value::String).unwrap_or(Value::Null),
            );
            out.insert("max_results".to_string(), json!(max_results));
            Ok(out)
        }
        _ => Err(format!("Unknown tool: {tool_name}")),
    }
}

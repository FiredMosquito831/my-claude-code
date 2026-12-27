"""The media tools, as a pure function of ``GET /v1/media/models`` (7.99.0).

User decisions 3 and 4 of 2026-10-18: ``media_status`` always; ``generate_image``,
``edit_image``, ``speak``, ``transcribe``, ``translate_audio`` and
``create_video`` (with ``get_video``) only for an operation whose rail has at
least one model; one tool per job, the rail's models as an optional choice,
and every field any of those models takes, labelled with which models take,
need or refuse it -- read from the per-rail field lists 7.98.0 publishes, never
from a hand-written provider list and never from a model name (IV.6).

**Byte-stable** (IV.7, risk R1). :func:`derive_tools` reads nothing but its
argument: no clock, no randomness, no environment. Tools come in the order the
catalogue lists its rails and their operations, fields in the order the
catalogue lists them, so the same catalogue gives the same bytes in every
call, every process and every session -- and an app's prompt cache keeps its
prefix for as long as the rails do not change.

**A plain JSON Schema subset** (risk R9). A model API that reads a tool's
schema sees ``type``, ``enum``, ``items``, ``properties``, ``required`` and
``description`` only: no ``x-mcc``, ``$schema``, ``not``, ``const``,
``anyOf``, ``format`` or date. What the published schema says with those
keywords is said in the field's description instead.

The only hand-written data here is per *operation* -- which door fields the
media server sets itself, and which file fields become local paths -- because
those are facts about MCC's own doors, not about any model.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from my_claude_code.config.mcp_media import (
    TOOL_CREATE_IMAGE_VARIATION,
    TOOL_CREATE_VIDEO,
    TOOL_DELETE_VIDEO,
    TOOL_DESCRIBE_MEDIA_MODEL,
    TOOL_EDIT_IMAGE,
    TOOL_EDIT_VIDEO,
    TOOL_GENERATE_IMAGE,
    TOOL_GENERATE_MUSIC,
    TOOL_GENERATE_SOUND_EFFECT,
    TOOL_GET_VIDEO,
    TOOL_LIST_MEDIA_MODELS,
    TOOL_LIST_VIDEOS,
    TOOL_LIST_VOICES,
    TOOL_MEDIA_STATUS,
    TOOL_OCR_DOCUMENT,
    TOOL_PLAN_MEDIA_REQUEST,
    TOOL_SPEAK,
    TOOL_TRANSCRIBE,
    TOOL_TRANSLATE_AUDIO,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_IMAGE_VARIATION,
    MEDIA_OPERATION_MUSIC_GENERATE,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_SFX_GENERATE,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_TRANSLATE,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_EDIT,
)

#: Per routed operation: the tool's name and what it does, in one line.
OPERATION_TOOLS: Mapping[str, tuple[str, str]] = {
    MEDIA_OPERATION_IMAGE_GENERATE: (
        TOOL_GENERATE_IMAGE,
        "Generate images from a text prompt through MCC's {rail} rail. The "
        "provider bills each call. Saves each picture as a file and returns "
        "its path and the picture.",
    ),
    MEDIA_OPERATION_IMAGE_EDIT: (
        TOOL_EDIT_IMAGE,
        "Edit or combine local image files with a text prompt through MCC's "
        "{rail} rail. The provider bills each call. Saves each picture as a "
        "file and returns its path and the picture.",
    ),
    MEDIA_OPERATION_IMAGE_VARIATION: (
        TOOL_CREATE_IMAGE_VARIATION,
        "Create variations of a local image file through MCC's {rail} rail. "
        "The provider bills each call. Saves each picture as a file and "
        "returns its path and the picture.",
    ),
    MEDIA_OPERATION_SPEECH: (
        TOOL_SPEAK,
        "Turn text into speech through MCC's {rail} rail. The provider bills "
        "each call. Saves the audio as a file and returns its path.",
    ),
    MEDIA_OPERATION_TRANSCRIBE: (
        TOOL_TRANSCRIBE,
        "Transcribe a local audio file to text through MCC's {rail} rail. The "
        "provider bills each call. Returns the transcript.",
    ),
    MEDIA_OPERATION_TRANSLATE: (
        TOOL_TRANSLATE_AUDIO,
        "Translate a local audio file into English text through MCC's {rail} "
        "rail. The provider bills each call. Returns the text.",
    ),
    MEDIA_OPERATION_VIDEO_CREATE: (
        TOOL_CREATE_VIDEO,
        "Start a video job through MCC's {rail} rail. The provider bills the "
        "job. Returns its id at once (or waits up to wait_seconds); call "
        "get_video with it to see progress and save the video when the job "
        "is done.",
    ),
    MEDIA_OPERATION_VIDEO_EDIT: (
        TOOL_EDIT_VIDEO,
        "Edit or extend a video through MCC's {rail} rail. The provider bills "
        "the job. Returns its id at once (or waits up to wait_seconds); call "
        "get_video with it to see progress and save the video when the job "
        "is done.",
    ),
    MEDIA_OPERATION_OCR: (
        TOOL_OCR_DOCUMENT,
        "Extract text and markdown from a local document, image, or URL "
        "through MCC's {rail} rail. The provider bills each call. Returns the "
        "extracted markdown (and saves extracted markdown/images when asked).",
    ),
    MEDIA_OPERATION_MUSIC_GENERATE: (
        TOOL_GENERATE_MUSIC,
        "Generate music from a text prompt through MCC's {rail} rail. The "
        "provider bills each call. Saves the audio as a file and returns its path.",
    ),
    MEDIA_OPERATION_SFX_GENERATE: (
        TOOL_GENERATE_SOUND_EFFECT,
        "Generate a sound effect from a text prompt through MCC's {rail} rail. "
        "The provider bills each call. Saves the audio as a file and returns its path.",
    ),
}

#: Door fields the media server itself decides, per operation: how the
#: answer travels (a stream, partial pictures, a link or bytes) and who is
#: asking. They are door data, not model facts, and are never offered.
SERVER_OWNED_FIELDS: Mapping[str, frozenset[str]] = {
    MEDIA_OPERATION_IMAGE_GENERATE: frozenset(
        {"stream", "partial_images", "response_format", "user"}
    ),
    MEDIA_OPERATION_IMAGE_EDIT: frozenset(
        {"stream", "partial_images", "response_format", "user", "images"}
    ),
    MEDIA_OPERATION_IMAGE_VARIATION: frozenset({"stream", "response_format", "user"}),
    MEDIA_OPERATION_SPEECH: frozenset({"stream_format"}),
    MEDIA_OPERATION_TRANSCRIBE: frozenset({"stream"}),
    MEDIA_OPERATION_TRANSLATE: frozenset(),
    MEDIA_OPERATION_VIDEO_CREATE: frozenset(),
    MEDIA_OPERATION_VIDEO_EDIT: frozenset(),
    MEDIA_OPERATION_OCR: frozenset(),
    MEDIA_OPERATION_MUSIC_GENERATE: frozenset({"stream"}),
    MEDIA_OPERATION_SFX_GENERATE: frozenset({"stream"}),
}


@dataclass(frozen=True, slots=True)
class FileArgument:
    """A door's file field, taken from the agent as a local path."""

    #: The argument the agent passes.
    argument: str
    #: The door's multipart field.
    door_field: str
    #: An array of paths (several pictures to edit) or one path.
    many: bool
    description: str


#: Door file field -> the local-path argument the agent passes instead. The
#: media server reads the file and uploads it; the result names each path.
FILE_ARGUMENTS: Mapping[str, FileArgument] = {
    "image": FileArgument(
        "image_paths",
        "image",
        True,
        "Local image file(s) to edit or combine, as paths. Each file is "
        "uploaded to MCC.",
    ),
    "mask": FileArgument(
        "mask_path",
        "mask",
        False,
        "A local PNG mask; its transparent areas are the ones to change.",
    ),
    "file": FileArgument(
        "audio_path",
        "file",
        False,
        "The local audio file to read, as a path. It is uploaded to MCC.",
    ),
    "input_reference": FileArgument(
        "input_reference_path",
        "input_reference",
        False,
        "A local image or video the video starts from, as a path.",
    ),
    "first_frame": FileArgument(
        "first_frame_path",
        "first_frame",
        False,
        "A local image used as the opening frame of the video, as a path.",
    ),
    "last_frame": FileArgument(
        "last_frame_path",
        "last_frame",
        False,
        "A local image used as the closing frame of the video, as a path.",
    ),
    "reference_images": FileArgument(
        "reference_image_paths",
        "reference_images",
        True,
        "Local reference image file(s) for the video, as paths. Each file is "
        "uploaded to MCC.",
    ),
    "audios": FileArgument(
        "reference_audio_paths",
        "audios",
        True,
        "Local reference audio file(s) for the video, as paths. Each file is "
        "uploaded to MCC.",
    ),
}

_OPERATION_FILE_ARGUMENTS: Mapping[tuple[str, str], FileArgument] = {
    (MEDIA_OPERATION_IMAGE_VARIATION, "image"): FileArgument(
        "image_path",
        "image",
        False,
        "The local image file to create variations of, as a path. It is uploaded to MCC.",
    ),
    (MEDIA_OPERATION_VIDEO_EDIT, "video"): FileArgument(
        "video_path",
        "video",
        False,
        "A local video file to edit or extend, as a path. It is uploaded to MCC.",
    ),
    (MEDIA_OPERATION_OCR, "file"): FileArgument(
        "file_path",
        "file",
        False,
        "The local document or image file to OCR, as a path. It is uploaded to MCC.",
    ),
}

#: Operations whose door refuses a request without one of its file fields,
#: and which file argument that is. Edits take the picture as an upload here
#: (``images`` is the JSON variant the media server does not use).
REQUIRED_FILE_ARGUMENTS: Mapping[str, str] = {
    MEDIA_OPERATION_IMAGE_EDIT: "image_paths",
    MEDIA_OPERATION_IMAGE_VARIATION: "image_path",
}

#: Operations whose result is a file, so the agent may say where it goes.
SAVES_FILES: frozenset[str] = frozenset(
    {
        MEDIA_OPERATION_IMAGE_GENERATE,
        MEDIA_OPERATION_IMAGE_EDIT,
        MEDIA_OPERATION_IMAGE_VARIATION,
        MEDIA_OPERATION_SPEECH,
        MEDIA_OPERATION_OCR,
        MEDIA_OPERATION_MUSIC_GENERATE,
        MEDIA_OPERATION_SFX_GENERATE,
    }
)

SAVE_TO_ARGUMENT = "save_to"
SAVE_IMAGES_ARGUMENT = "save_images"
MODEL_ARGUMENT = "model"
OPERATION_ARGUMENT = "operation"
RAIL_ARGUMENT = "rail"
CAPABILITY_ARGUMENT = "capability"
SOURCE_ARGUMENT = "source"
CATALOG_ONLY_ARGUMENT = "catalog_only"
PARAMS_ARGUMENT = "params"
VIDEO_ID_ARGUMENT = "video_id"
WAIT_SECONDS_ARGUMENT = "wait_seconds"
POLL_INTERVAL_SECONDS_ARGUMENT = "poll_interval_seconds"
VARIANT_ARGUMENT = "variant"
PROVIDER_ARGUMENT = "provider"
LIMIT_ARGUMENT = "limit"
AFTER_ARGUMENT = "after"
ORDER_ARGUMENT = "order"

_SAVE_TO: Mapping[str, Any] = {
    "type": "string",
    "description": (
        "Optional folder, or file name, for the result. A relative path is "
        "resolved against the folder the app started the media server in. An "
        "existing file is never overwritten: a new name is chosen instead."
    ),
}

_WAIT_SECONDS_PROPERTY: Mapping[str, Any] = {
    "type": "integer",
    "description": (
        "Optional. Seconds to wait for the video job to complete before "
        "returning (0 to 45; default 0 returns immediately). If it finishes "
        "within the wait window, the video is saved to disk."
    ),
}

_POLL_INTERVAL_PROPERTY: Mapping[str, Any] = {
    "type": "integer",
    "description": (
        "Optional. Seconds between status checks while waiting (1 to 15; default 5)."
    ),
}

#: Spending tools: not read-only, so an app that asks before a tool asks
#: before these (user decision 8; Codex asks unless a tool is read-only).
SPENDING_ANNOTATIONS: Mapping[str, Any] = {
    "readOnlyHint": False,
    "destructiveHint": False,
    "idempotentHint": False,
    "openWorldHint": True,
}
_STATUS_ANNOTATIONS: Mapping[str, Any] = {
    "readOnlyHint": True,
    "openWorldHint": False,
}
_GET_VIDEO_ANNOTATIONS: Mapping[str, Any] = {
    "readOnlyHint": True,
    "openWorldHint": True,
}
_DELETE_VIDEO_ANNOTATIONS: Mapping[str, Any] = {
    "readOnlyHint": False,
    "destructiveHint": True,
    "idempotentHint": False,
    "openWorldHint": True,
}


def _envelope_output_schema(
    extra_properties: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Plain Draft 2020-12 ``outputSchema`` matching MCC's structuredContent envelope.

    Strictly avoids ``x-mcc``, ``$schema``, ``not``, ``const``, and ``anyOf`` (F10).
    """
    properties: dict[str, Any] = {
        "ok": {"type": "boolean", "description": "Whether the call succeeded."},
        "operation": {"type": "string", "description": "Tool or media operation name."},
        "outputs": {
            "type": "array",
            "items": {"type": "object"},
            "description": "Produced media items or saved file descriptors.",
        },
        "routing": {
            "type": "object",
            "properties": {
                "model_used": {"type": ["string", "null"]},
                "provider_used": {"type": ["string", "null"]},
                "endpoint_used": {"type": ["string", "null"]},
                "surface_source": {"type": ["string", "null"]},
            },
            "description": "Resolved routing metadata reported by MCC.",
        },
        "adaptation_report": {
            "type": ["object", "null"],
            "description": "Structured mapped/clamped/dropped/defaulted report.",
        },
        "usage": {
            "type": ["object", "null"],
            "description": "Reported usage counters when available.",
        },
        "cost": {
            "type": "object",
            "properties": {
                "usd": {
                    "type": ["number", "null"],
                    "description": "USD cost, or null when unpriced (never 0 for unknown).",
                },
                "source": {
                    "type": ["string", "null"],
                    "description": "Pricing source or unpriced.",
                },
            },
            "description": "Honest cost metadata.",
        },
        "job": {
            "type": ["object", "null"],
            "description": "Async job record for video operations.",
        },
        "warnings": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Non-fatal caveats or policy notes.",
        },
    }
    if extra_properties:
        properties.update(extra_properties)
    return {
        "type": "object",
        "properties": properties,
        "required": ["ok", "operation", "outputs", "routing", "cost", "warnings"],
    }


_BUCKET_LABELS: tuple[tuple[str, str], ...] = (
    ("required_by", "required by"),
    ("accepted_by", "taken by"),
    ("refused_by", "refused by"),
    ("not_forwarded_by", "not sent to"),
    ("not_known_for", "not known for"),
)


@dataclass(frozen=True, slots=True)
class MediaTool:
    """One tool: what the app is shown, and how a call is carried to MCC."""

    name: str
    #: The MCP ``Tool`` as the wire carries it: name, description,
    #: inputSchema, annotations. Plain data; never mutated.
    definition: Mapping[str, Any]
    #: The routed operation, or ``""`` for ``media_status`` / ``get_video``.
    operation: str = ""
    #: The door the call goes to, as the catalogue names it.
    endpoint: str = ""
    rail: str = ""
    #: The rail's models serving this operation, in rail order.
    models: tuple[str, ...] = ()
    #: Argument -> door file field, for the arguments that are local paths.
    file_arguments: Mapping[str, FileArgument] = field(default_factory=dict)
    #: Video jobs base endpoint (e.g. ``/v1/videos``) for polling from ``edit_video``.
    jobs_endpoint: str = ""

    @property
    def spends(self) -> bool:
        return bool(self.operation)


_CAPABILITY_FIELD_HINTS: Mapping[str, tuple[str, str]] = {
    "size": ("accepted_sizes", "accepted sizes"),
    "aspect_ratio": ("accepted_aspect_ratios", "accepted aspect ratios"),
    "resolution": ("accepted_resolutions", "accepted resolutions"),
    "seconds": ("accepted_durations", "accepted durations (s)"),
    "response_format": ("accepted_formats", "accepted formats"),
    "output_format": ("accepted_formats", "accepted formats"),
    "voice": ("accepted_voices", "accepted voices"),
}


def _append_capability_hints(
    properties: dict[str, Any],
    serving: Sequence[str],
    caps_by_ref: Mapping[str, Mapping[str, Any]],
) -> None:
    if not any(caps_by_ref.get(ref) for ref in serving):
        return
    for arg_name, prop in properties.items():
        if not isinstance(prop, dict):
            continue
        desc = str(prop.get("description") or "")
        notes: list[str] = []
        if arg_name == "mask_path":
            yes = [
                ref
                for ref in serving
                if caps_by_ref.get(ref, {}).get("supports_mask") is True
            ]
            no = [
                ref
                for ref in serving
                if caps_by_ref.get(ref, {}).get("supports_mask") is False
            ]
            if yes:
                notes.append(f"mask supported by {', '.join(yes)}")
            if no:
                notes.append(f"mask not supported by {', '.join(no)}")
        elif arg_name == "image_paths":
            limits = [
                f"{ref}: {caps_by_ref[ref]['max_input_images']}"
                for ref in serving
                if isinstance(caps_by_ref.get(ref, {}).get("max_input_images"), int)
            ]
            if limits:
                notes.append("max input images: " + ", ".join(limits))
        elif (
            arg_name in _CAPABILITY_FIELD_HINTS
            and "enum" not in prop
            and "values stated:" not in desc
        ):
            cap_key, label = _CAPABILITY_FIELD_HINTS[arg_name]
            collected: list[str] = []
            for ref in serving:
                raw_vals = caps_by_ref.get(ref, {}).get(cap_key)
                if isinstance(raw_vals, list):
                    for item in raw_vals:
                        text = str(item)
                        if text not in collected:
                            collected.append(text)
            if collected:
                shown = ", ".join(collected[:12])
                if len(collected) > 12:
                    shown += f", ... (+{len(collected) - 12} more)"
                notes.append(f"{label}: {shown}")
        if notes:
            joined = "; ".join(notes)
            prop["description"] = f"{desc}; {joined}" if desc else joined


def _as_list(value: object) -> list[str]:
    return [str(item) for item in value] if isinstance(value, list) else []


def _bucket_text(entry: Mapping[str, Any]) -> str:
    required = set(_as_list(entry.get("required_by")))
    parts: list[str] = []
    for key, label in _BUCKET_LABELS:
        refs = _as_list(entry.get(key))
        if key == "accepted_by":
            refs = [ref for ref in refs if ref not in required]
        if refs:
            parts.append(f"{label} {', '.join(refs)}")
    return "; ".join(parts)


def _plain_type(value: object) -> str | None:
    """One JSON type name; a list of types becomes its first (R9)."""

    if isinstance(value, str):
        return value
    if isinstance(value, list) and value and isinstance(value[0], str):
        return value[0]
    return None


def _plain_items(value: object) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    item: dict[str, Any] = {}
    kind = _plain_type(value.get("type"))
    if kind:
        item["type"] = kind
    raw_enum = value.get("enum")
    if isinstance(raw_enum, list) and raw_enum:
        item["enum"] = list(raw_enum)
    return item or None


def _model_properties(
    schemas: Sequence[Mapping[str, Any]], name: str
) -> list[Mapping[str, Any]]:
    """Each serving model's own property for ``name``, where it states one."""

    found: list[Mapping[str, Any]] = []
    for schema in schemas:
        properties = schema.get("properties")
        prop = properties.get(name) if isinstance(properties, Mapping) else None
        if isinstance(prop, Mapping) and "not" not in prop:
            found.append(prop)
    return found


def _field_property(
    entry: Mapping[str, Any],
    stated: Sequence[Mapping[str, Any]],
    serving_count: int,
) -> dict[str, Any]:
    prop: dict[str, Any] = {}
    description = _bucket_text(entry)
    extra_notes: list[str] = []
    kind = next(
        (k for k in (_plain_type(p.get("type")) for p in stated) if k is not None),
        None,
    )
    if kind:
        prop["type"] = kind
        if kind == "array":
            item_candidates = [
                i for i in (_plain_items(p.get("items")) for p in stated) if i
            ]
            if item_candidates:
                item_enum_lists = [
                    c["enum"]
                    for c in item_candidates
                    if isinstance(c.get("enum"), list) and c["enum"]
                ]
                item_enum_keys = [
                    tuple(
                        json.dumps(v, sort_keys=True, ensure_ascii=False)
                        for v in values
                    )
                    for values in item_enum_lists
                ]
                all_items_agree = (
                    len(item_enum_keys) == serving_count
                    and len(item_enum_keys) > 0
                    and len(set(item_enum_keys)) == 1
                )
                first_item = dict(item_candidates[0])
                if all_items_agree:
                    first_item["enum"] = list(item_enum_lists[0])
                    prop["items"] = first_item
                else:
                    first_item.pop("enum", None)
                    if first_item:
                        prop["items"] = first_item
                    if item_enum_lists:
                        listed_items: list[Any] = []
                        for vals in item_enum_lists:
                            listed_items.extend(
                                v for v in vals if v not in listed_items
                            )
                        extra_notes.append(
                            "item values stated: "
                            + ", ".join(
                                json.dumps(v, ensure_ascii=False)
                                if not isinstance(v, str)
                                else v
                                for v in listed_items
                            )
                        )
    values = [tuple(p["enum"]) for p in stated if isinstance(p.get("enum"), list)]
    every_model_states_the_same = (
        len(values) == serving_count and len(values) > 0 and len(set(values)) == 1
    )
    if every_model_states_the_same:
        prop["enum"] = list(values[0])
    elif values:
        listed: list[Any] = []
        for stated_values in values:
            listed.extend(v for v in stated_values if v not in listed)
        extra_notes.append(
            "values stated: "
            + ", ".join(
                json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
                for v in listed
            )
        )
    for bound_key, note_label in (("minimum", "min"), ("maximum", "max")):
        bounds = [
            p[bound_key]
            for p in stated
            if isinstance(p.get(bound_key), int | float)
            and not isinstance(p.get(bound_key), bool)
        ]
        if len(bounds) == serving_count and len(bounds) > 0 and len(set(bounds)) == 1:
            prop[bound_key] = bounds[0]
        elif bounds:
            unique_bounds: list[int | float] = []
            for bound in bounds:
                if bound not in unique_bounds:
                    unique_bounds.append(bound)
            extra_notes.append(
                f"{note_label}: {', '.join(str(b) for b in unique_bounds)}"
            )
    defaults = [
        p["default"] for p in stated if "default" in p and p["default"] is not None
    ]
    if defaults:
        default_keys = [
            json.dumps(v, sort_keys=True, ensure_ascii=False) for v in defaults
        ]
        if (
            len(defaults) == serving_count
            and len(defaults) > 0
            and len(set(default_keys)) == 1
        ):
            prop["default"] = defaults[0]
        else:
            unique_defaults: list[str] = []
            for v in defaults:
                rendered = (
                    v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                )
                if rendered not in unique_defaults:
                    unique_defaults.append(rendered)
            extra_notes.append(f"default: {', '.join(unique_defaults)}")
    if extra_notes:
        suffix = "; ".join(extra_notes)
        description = f"{description}; {suffix}" if description else suffix
    if description:
        prop["description"] = description
    return prop


def _operation_tool(
    rail: Mapping[str, Any],
    operation: str,
    info: Mapping[str, Any],
    schemas_by_model: Mapping[str, Mapping[str, Any]],
    caps_by_ref: Mapping[str, Mapping[str, Any]] | None = None,
    jobs_endpoint: str = "",
) -> MediaTool | None:
    serving = tuple(_as_list(info.get("models")))
    if not serving or operation not in OPERATION_TOOLS:
        return None
    name, purpose = OPERATION_TOOLS[operation]
    label = str(rail.get("label") or rail.get("rail") or "media")
    schemas = [schemas_by_model.get(ref, {}) for ref in serving]
    properties: dict[str, Any] = {
        MODEL_ARGUMENT: {
            "type": "string",
            "enum": list(serving),
            "description": (
                "Optional. Leave it out to use the rail in its order (primary "
                "first, then its fallbacks); naming one ref uses only that "
                "entry."
            ),
        }
    }
    required: list[str] = []
    file_arguments: dict[str, FileArgument] = {}
    fields = info.get("fields")
    owned = SERVER_OWNED_FIELDS.get(operation, frozenset())
    for field_name, entry in (fields if isinstance(fields, Mapping) else {}).items():
        if field_name in owned or not isinstance(entry, Mapping):
            continue
        unable = set(_as_list(entry.get("refused_by"))) | set(
            _as_list(entry.get("not_forwarded_by"))
        )
        if set(serving) <= unable:
            # No model on the rail can take it: refused by, or not sent to,
            # every one of them. Offering it would only invite a refusal.
            continue
        file_argument = _OPERATION_FILE_ARGUMENTS.get(
            (operation, field_name), FILE_ARGUMENTS.get(field_name)
        )
        if file_argument is not None:
            argument = file_argument.argument
            prop: dict[str, Any] = (
                {"type": "array", "items": {"type": "string"}}
                if file_argument.many
                else {"type": "string"}
            )
            buckets = _bucket_text(entry)
            prop["description"] = (
                f"{file_argument.description} ({buckets})"
                if buckets
                else file_argument.description
            )
            file_arguments[argument] = file_argument
        else:
            argument = field_name
            prop = _field_property(
                entry, _model_properties(schemas, field_name), len(serving)
            )
        properties[argument] = prop
        required_by = set(_as_list(entry.get("required_by")))
        if serving and set(serving) <= required_by and argument not in required:
            required.append(argument)
    required_file = REQUIRED_FILE_ARGUMENTS.get(operation)
    if (
        operation == MEDIA_OPERATION_OCR
        and "file_path" in properties
        and not any(k in properties for k in ("document_url", "image_url", "document"))
    ):
        required_file = "file_path"
    if required_file and required_file in properties and required_file not in required:
        required.append(required_file)
    if caps_by_ref:
        _append_capability_hints(properties, serving, caps_by_ref)
    if operation in (MEDIA_OPERATION_VIDEO_CREATE, MEDIA_OPERATION_VIDEO_EDIT):
        properties[WAIT_SECONDS_ARGUMENT] = dict(_WAIT_SECONDS_PROPERTY)
        properties[POLL_INTERVAL_SECONDS_ARGUMENT] = dict(_POLL_INTERVAL_PROPERTY)
    if operation == MEDIA_OPERATION_OCR:
        properties[SAVE_IMAGES_ARGUMENT] = {
            "type": "boolean",
            "description": (
                "Optional. When true (default when save_to is set or "
                "include_image_base64 is true), save extracted page images to "
                "disk and return their paths."
            ),
        }
    if operation in SAVES_FILES:
        properties[SAVE_TO_ARGUMENT] = dict(_SAVE_TO)
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    definition = {
        "name": name,
        "description": (
            purpose.format(rail=label)
            + " Models on the rail, in order: "
            + ", ".join(serving)
            + ". A field not listed here is passed to the provider unchanged."
        ),
        "inputSchema": schema,
        "outputSchema": _envelope_output_schema(
            {
                "paths": {"type": "array", "items": {"type": "string"}},
                "saved_count": {"type": "integer"},
                "text": {"type": ["string", "null"]},
                "model": {"type": ["string", "null"]},
                "warning": {"type": ["string", "null"]},
            }
        ),
        "annotations": dict(SPENDING_ANNOTATIONS),
    }
    return MediaTool(
        name=name,
        definition=definition,
        operation=operation,
        endpoint=str(info.get("endpoint") or ""),
        rail=str(rail.get("rail") or ""),
        models=serving,
        file_arguments=file_arguments,
        jobs_endpoint=jobs_endpoint,
    )


def _status_tool() -> MediaTool:
    return MediaTool(
        name=TOOL_MEDIA_STATUS,
        definition={
            "name": TOOL_MEDIA_STATUS,
            "description": (
                "Free. Which of MCC's media rails are configured and their "
                "models in order, the MCC address this server uses and whether "
                "it answers, where results are saved, and every result of this "
                "session -- including a call that finished after the app "
                "stopped waiting for it. Pass optional model and/or operation "
                "to inspect accepted, required, and refused parameters and "
                "learned constraints with zero spend."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    MODEL_ARGUMENT: {
                        "type": "string",
                        "description": (
                            "Optional. Model ref or id to inspect capabilities "
                            "and parameter schema for."
                        ),
                    },
                    OPERATION_ARGUMENT: {
                        "type": "string",
                        "description": (
                            "Optional. Media operation name to inspect (e.g. "
                            "image_generate, image_edit, speech, video_create, ocr)."
                        ),
                    },
                },
            },
            "outputSchema": _envelope_output_schema(
                {
                    "matched_models": {"type": "array", "items": {"type": "object"}},
                    "matched_operations": {
                        "type": "array",
                        "items": {"type": "object"},
                    },
                }
            ),
            "annotations": dict(_STATUS_ANNOTATIONS),
        },
    )


def _list_voices_tool(speech: MediaTool, endpoint: str) -> MediaTool:
    return MediaTool(
        name=TOOL_LIST_VOICES,
        definition={
            "name": TOOL_LIST_VOICES,
            "description": (
                "Free. List available TTS voices across configured Speech rail "
                "models, optionally filtered by provider or model."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    PROVIDER_ARGUMENT: {
                        "type": "string",
                        "description": "Optional provider id filter.",
                    },
                    MODEL_ARGUMENT: {
                        "type": "string",
                        "description": "Optional ref or id filter.",
                    },
                },
            },
            "outputSchema": _envelope_output_schema(
                {
                    "voices": {"type": "array", "items": {"type": "object"}},
                    "by_model": {"type": "object"},
                }
            ),
            "annotations": dict(_STATUS_ANNOTATIONS),
        },
        endpoint=endpoint,
        rail=speech.rail,
        models=speech.models,
    )


def _get_video_tool(create: MediaTool) -> MediaTool:
    return MediaTool(
        name=TOOL_GET_VIDEO,
        definition={
            "name": TOOL_GET_VIDEO,
            "description": (
                "Free. Check a video job started with create_video or "
                "edit_video. While it runs this reports its progress (or "
                "waits up to wait_seconds); once it is done it saves the "
                "video as a file and returns its path."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    VIDEO_ID_ARGUMENT: {
                        "type": "string",
                        "description": "The id create_video or edit_video returned.",
                    },
                    WAIT_SECONDS_ARGUMENT: dict(_WAIT_SECONDS_PROPERTY),
                    POLL_INTERVAL_SECONDS_ARGUMENT: dict(_POLL_INTERVAL_PROPERTY),
                    VARIANT_ARGUMENT: {
                        "type": "string",
                        "description": (
                            "Optional asset variant to download when the job "
                            "completes (when the provider publishes variants)."
                        ),
                    },
                    SAVE_TO_ARGUMENT: dict(_SAVE_TO),
                },
                "required": [VIDEO_ID_ARGUMENT],
            },
            "outputSchema": _envelope_output_schema(
                {
                    "job_id": {"type": ["string", "null"]},
                    "status": {"type": ["string", "null"]},
                    "paths": {"type": "array", "items": {"type": "string"}},
                    "saved_count": {"type": "integer"},
                    "progress": {"type": ["number", "null"]},
                    "poll_after_seconds": {"type": ["integer", "null"]},
                    "next_tool": {"type": ["string", "null"]},
                }
            ),
            "annotations": dict(_GET_VIDEO_ANNOTATIONS),
        },
        endpoint=create.endpoint,
        rail=create.rail,
        models=create.models,
        jobs_endpoint=create.jobs_endpoint or create.endpoint,
    )


def _list_videos_tool(create: MediaTool, endpoint: str) -> MediaTool:
    return MediaTool(
        name=TOOL_LIST_VIDEOS,
        definition={
            "name": TOOL_LIST_VIDEOS,
            "description": (
                "Free. List MCC's recorded video jobs across sessions, "
                "newest first by default."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    LIMIT_ARGUMENT: {
                        "type": "integer",
                        "description": "Optional maximum number of video jobs to return.",
                    },
                    AFTER_ARGUMENT: {
                        "type": "string",
                        "description": "Optional cursor video_id for pagination.",
                    },
                    ORDER_ARGUMENT: {
                        "type": "string",
                        "enum": ["asc", "desc"],
                        "description": "Optional sort order by creation time.",
                    },
                },
            },
            "outputSchema": _envelope_output_schema(
                {
                    "data": {"type": "array", "items": {"type": "object"}},
                }
            ),
            "annotations": dict(_GET_VIDEO_ANNOTATIONS),
        },
        endpoint=endpoint,
        rail=create.rail,
        models=create.models,
        jobs_endpoint=endpoint,
    )


def _delete_video_tool(create: MediaTool, endpoint: str) -> MediaTool:
    return MediaTool(
        name=TOOL_DELETE_VIDEO,
        definition={
            "name": TOOL_DELETE_VIDEO,
            "description": (
                "Delete a video job upstream (where supported) and from MCC's "
                "job store. Destructive."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    VIDEO_ID_ARGUMENT: {
                        "type": "string",
                        "description": "The video_id to delete.",
                    },
                },
                "required": [VIDEO_ID_ARGUMENT],
            },
            "outputSchema": _envelope_output_schema(
                {
                    "id": {"type": ["string", "null"]},
                    "deleted": {"type": "boolean"},
                }
            ),
            "annotations": dict(_DELETE_VIDEO_ANNOTATIONS),
        },
        endpoint=endpoint,
        rail=create.rail,
        models=create.models,
        jobs_endpoint=endpoint,
    )


def _list_media_models_tool() -> MediaTool:
    return MediaTool(
        name=TOOL_LIST_MEDIA_MODELS,
        definition={
            "name": TOOL_LIST_MEDIA_MODELS,
            "description": (
                "Free (0 upstream calls). List configured media models with "
                "optional filters by rail, operation, provider, capability, "
                "source, or catalog_only. Returns compact entries; use "
                "describe_media_model or list_voices for full details."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    RAIL_ARGUMENT: {
                        "type": "string",
                        "description": "Optional rail filter (image, tts, asr, video, ocr, audio_gen).",
                    },
                    OPERATION_ARGUMENT: {
                        "type": "string",
                        "description": "Optional operation filter (e.g. image_generate, speech, video_create).",
                    },
                    PROVIDER_ARGUMENT: {
                        "type": "string",
                        "description": "Optional provider id filter.",
                    },
                    CAPABILITY_ARGUMENT: {
                        "type": "string",
                        "description": "Optional capability key filter (e.g. supports_mask, supports_streaming).",
                    },
                    SOURCE_ARGUMENT: {
                        "type": "string",
                        "description": "Optional provenance/source filter.",
                    },
                    CATALOG_ONLY_ARGUMENT: {
                        "type": "boolean",
                        "description": "Optional. When true, show only catalog-only models; when false, exclude them.",
                    },
                },
            },
            "outputSchema": _envelope_output_schema(
                {
                    "models": {"type": "array", "items": {"type": "object"}},
                    "count": {"type": "integer"},
                }
            ),
            "annotations": dict(_STATUS_ANNOTATIONS),
        },
    )


def _describe_media_model_tool() -> MediaTool:
    return MediaTool(
        name=TOOL_DESCRIBE_MEDIA_MODEL,
        definition={
            "name": TOOL_DESCRIBE_MEDIA_MODEL,
            "description": (
                "Free (0 upstream calls). Return one media model's resolved "
                "capabilities, parameter constraints (enums, min, max, "
                "defaults, overrides), provenance, learned refusals, pricing "
                "(null when unpriced), supported input modes, and voice count/sample."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    MODEL_ARGUMENT: {
                        "type": "string",
                        "description": "Model ref (provider/model) or model id to describe.",
                    },
                    OPERATION_ARGUMENT: {
                        "type": "string",
                        "description": "Optional operation filter.",
                    },
                },
                "required": [MODEL_ARGUMENT],
            },
            "outputSchema": _envelope_output_schema(
                {
                    "model": {"type": ["object", "null"]},
                }
            ),
            "annotations": dict(_STATUS_ANNOTATIONS),
        },
    )


def _plan_media_request_tool() -> MediaTool:
    return MediaTool(
        name=TOOL_PLAN_MEDIA_REQUEST,
        definition={
            "name": TOOL_PLAN_MEDIA_REQUEST,
            "description": (
                "Free dry-run (0 upstream calls). Calls POST /v1/media/plan to "
                "preview model selection, endpoint, driver, encoding, "
                "adaptation diff (mapped/clamped/dropped/defaulted), policy "
                "verdict, estimated cost (null when unpriced), and warnings "
                "before spending money."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    OPERATION_ARGUMENT: {
                        "type": "string",
                        "description": "Media operation (e.g. image_generate, speech, video_create, ocr).",
                    },
                    MODEL_ARGUMENT: {
                        "type": "string",
                        "description": "Optional model ref override.",
                    },
                    RAIL_ARGUMENT: {
                        "type": "string",
                        "description": "Optional rail override.",
                    },
                    PARAMS_ARGUMENT: {
                        "type": "object",
                        "description": "Optional request parameters to simulate.",
                    },
                },
                "required": [OPERATION_ARGUMENT],
            },
            "outputSchema": _envelope_output_schema(
                {
                    "plan": {"type": ["object", "null"]},
                }
            ),
            "annotations": dict(_STATUS_ANNOTATIONS),
        },
    )


def derive_tools(catalogue: Mapping[str, Any] | None) -> tuple[MediaTool, ...]:
    """Every tool the catalogue supports, ``media_status`` first.

    ``None`` (no catalogue: MCC not answering and nothing saved) gives
    ``media_status`` alone, which says why.
    """

    tools: list[MediaTool] = [_status_tool()]
    if not isinstance(catalogue, Mapping):
        return tuple(tools)
    schemas_by_model: dict[str, dict[str, Mapping[str, Any]]] = {}
    capabilities_by_model: dict[str, dict[str, Mapping[str, Any]]] = {}
    for entry in catalogue.get("data") or ():
        if not isinstance(entry, Mapping):
            continue
        operations = entry.get("operations")
        if not isinstance(operations, Mapping):
            continue
        ref = str(entry.get("id"))
        schemas_by_model[ref] = {
            str(op): value.get("request_schema") or {}
            for op, value in operations.items()
            if isinstance(value, Mapping)
        }
        capabilities_by_model[ref] = {
            str(op): value.get("capabilities") or {}
            for op, value in operations.items()
            if isinstance(value, Mapping)
            and isinstance(value.get("capabilities"), Mapping)
        }
    create_video: MediaTool | None = None
    video_jobs_endpoint = ""
    video_delete_endpoint = ""
    seen: set[str] = set()
    for rail in catalogue.get("rails") or ():
        if not isinstance(rail, Mapping):
            continue
        operations = rail.get("operations")
        if not isinstance(operations, Mapping):
            continue
        raw_jobs = (
            operations.get(MEDIA_OPERATION_VIDEO_CREATE, {}).get("jobs_endpoint")
            if isinstance(operations.get(MEDIA_OPERATION_VIDEO_CREATE), Mapping)
            else None
        ) or rail.get("jobs_endpoint")
        if isinstance(raw_jobs, str) and raw_jobs.strip():
            video_jobs_endpoint = raw_jobs.strip()
        for operation, info in operations.items():
            if operation in seen or not isinstance(info, Mapping):
                continue
            refs = _as_list(info.get("models"))
            by_model = {
                ref: schemas_by_model.get(ref, {}).get(operation, {}) for ref in refs
            }
            caps_by_ref = {
                ref: capabilities_by_model.get(ref, {}).get(operation, {})
                for ref in refs
            }
            op_jobs = (
                video_jobs_endpoint
                if operation
                in (MEDIA_OPERATION_VIDEO_CREATE, MEDIA_OPERATION_VIDEO_EDIT)
                else ""
            )
            tool = _operation_tool(
                rail,
                str(operation),
                info,
                by_model,
                caps_by_ref=caps_by_ref,
                jobs_endpoint=op_jobs,
            )
            if tool is None:
                continue
            seen.add(str(operation))
            tools.append(tool)
            if operation == MEDIA_OPERATION_SPEECH:
                voices_ep = info.get("voices_endpoint") or rail.get("voices_endpoint")
                if isinstance(voices_ep, str) and voices_ep.strip():
                    tools.append(_list_voices_tool(tool, voices_ep.strip()))
            if operation == MEDIA_OPERATION_VIDEO_CREATE:
                create_video = tool
                raw_del = (
                    info.get("delete_endpoint")
                    or info.get("video_delete")
                    or rail.get("delete_endpoint")
                    or rail.get("video_delete")
                )
                if isinstance(raw_del, str) and raw_del.strip():
                    video_delete_endpoint = raw_del.strip()
    if create_video is not None:
        tools.append(_get_video_tool(create_video))
        if video_jobs_endpoint:
            tools.append(_list_videos_tool(create_video, video_jobs_endpoint))
        if video_delete_endpoint:
            tools.append(_delete_video_tool(create_video, video_delete_endpoint))
    if seen or any(
        isinstance(rail, Mapping) and bool(_as_list(rail.get("models")))
        for rail in (catalogue.get("rails") or ())
    ):
        tools.extend(
            (
                _list_media_models_tool(),
                _describe_media_model_tool(),
                _plan_media_request_tool(),
            )
        )
    return tuple(tools)


def tool_definitions(tools: Sequence[MediaTool]) -> list[Mapping[str, Any]]:
    """The ``tools/list`` entries, in order."""

    return [tool.definition for tool in tools]


def tool_list_bytes(tools: Sequence[MediaTool]) -> int:
    """What the tool list costs on the wire: its compact JSON, in bytes.

    The figure the MCC media server card shows: every app that has the server
    on sends roughly this much tool text with each of its requests.
    """

    return len(
        json.dumps(
            tool_definitions(tools), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    )

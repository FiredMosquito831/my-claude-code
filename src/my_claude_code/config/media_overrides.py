"""Operator routing and parameter overrides for media models (8.61.0).

Dedicated store ``~/.mcc/media_overrides.json``, kept strictly separate from
``~/.mcc/media_request_fields.json`` (user decision Q6):

* ``media_request_fields.json`` is publish-only (shown in ``/v1/media/models``
  schemas and never changes a request or route);
* ``media_overrides.json`` holds live routing overrides (``preferred_surface``,
  ``surface``, ``pin_surface``) and parameter defaults/unsets per provider or
  per ``(provider/model, operation)``.

Document shape::

    {
      "providers": {
        "gemini": {
          "image_generate": {"preferred_surface": "gemini_generate_content_image"}
        }
      },
      "models": {
        "gemini/gemini-2.5-flash-image": {
          "image_generate": {
            "preferred_surface": "gemini_generate_content_image",
            "pin_surface": false,
            "param_defaults": {"aspect_ratio": "1:1"},
            "unset_params": ["response_format"]
          }
        }
      }
    }

Missing or unreadable files safely degrade to empty overrides.
Leaf module: ``config`` imports nothing first-party outside itself.
"""

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from loguru import logger

from my_claude_code.config.atomic_json import write_json_document_atomically
from my_claude_code.config.media_surfaces import (
    MEDIA_ENCODING_JSON,
    MEDIA_ENCODING_MULTIPART,
    MEDIA_OPERATIONS,
)
from my_claude_code.config.model_overrides import normalize_override_key
from my_claude_code.config.paths import media_overrides_path

PROVIDERS_KEY = "providers"
MODELS_KEY = "models"

_VALID_OPERATIONS: frozenset[str] = frozenset(MEDIA_OPERATIONS)
_FIELD_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_SURFACE_NAME = re.compile(r"[A-Za-z0-9_.:-]{1,128}")


MediaEncodingOverride = Literal["json", "multipart"]

#: Exact 14 capability override keys read by ``application/media/capabilities.py``.
CAPABILITY_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "operations",
        "sync_mode",
        "accepts_encodings",
        "supports_streaming",
        "accepted_formats",
        "accepted_voices",
        "accepted_sizes",
        "accepted_aspect_ratios",
        "accepted_resolutions",
        "accepted_durations",
        "supports_mask",
        "max_input_images",
        "required_params",
        "refused_params",
    }
)

_BOOL_CAPABILITY_KEYS: frozenset[str] = frozenset(
    {"supports_streaming", "supports_mask"}
)
_STRING_LIST_CAPABILITY_KEYS: frozenset[str] = frozenset(
    {
        "accepted_formats",
        "accepted_voices",
        "accepted_sizes",
        "accepted_aspect_ratios",
        "accepted_resolutions",
        "required_params",
        "refused_params",
    }
)
_VALID_SYNC_MODES: frozenset[str] = frozenset(
    {"sync", "async_job", "async", "async_poll", "unknown"}
)
_VALID_CAPABILITY_ENCODINGS: frozenset[str] = frozenset(
    {MEDIA_ENCODING_JSON, MEDIA_ENCODING_MULTIPART}
)

PREFERRED_INPUT_MODES: tuple[str, ...] = (
    "auto",
    "data_uri",
    "signed_url",
    "file_id",
    "raw_b64",
)
ASYNC_MODES: tuple[str, ...] = ("auto", "sync", "async")
REF_FRAME_MODES: tuple[str, ...] = ("auto", "keyframe", "reference", "text")

POLICY_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "allow_paid",
        "max_cost_per_call_usd",
        "prefer_free_first",
        "default_voice",
        "default_language",
        "default_style",
        "ref_frame_mode",
    }
)

#: Bounds for ``param_defaults`` / ``force_params`` values (max depth 2:
#: scalar, flat list of scalars, or single-level dict of scalars).
_MAX_COLLECTION_ITEMS = 64
_MAX_STRING_CHARS = 4096
_MAX_POLICY_TEXT_CHARS = 128
_MAX_DICT_KEY_CHARS = 64


@dataclass(frozen=True, slots=True)
class MediaPolicyOverride:
    """Opt-in per-operation media policy overrides (all unset/off by default)."""

    allow_paid: bool | None = None
    max_cost_per_call_usd: float | None = None
    prefer_free_first: bool | None = None
    default_voice: str | None = None
    default_language: str | None = None
    default_style: str | None = None
    ref_frame_mode: str | None = None

    @property
    def is_empty(self) -> bool:
        """Whether this policy states nothing at all."""

        return (
            self.allow_paid is None
            and self.max_cost_per_call_usd is None
            and self.prefer_free_first is None
            and self.default_voice is None
            and self.default_language is None
            and self.default_style is None
            and self.ref_frame_mode is None
        )

    def as_row(self) -> dict[str, Any]:
        """Render non-unset policy fields back to the on-disk JSON shape."""

        row: dict[str, Any] = {}
        if self.allow_paid is not None:
            row["allow_paid"] = self.allow_paid
        if self.max_cost_per_call_usd is not None:
            row["max_cost_per_call_usd"] = self.max_cost_per_call_usd
        if self.prefer_free_first is not None:
            row["prefer_free_first"] = self.prefer_free_first
        if self.default_voice is not None:
            row["default_voice"] = self.default_voice
        if self.default_language is not None:
            row["default_language"] = self.default_language
        if self.default_style is not None:
            row["default_style"] = self.default_style
        if self.ref_frame_mode is not None:
            row["ref_frame_mode"] = self.ref_frame_mode
        return row


@dataclass(frozen=True, slots=True)
class MediaOperationOverride:
    """Operator routing and parameter overrides for one media operation."""

    preferred_surface: str | None = None
    pin_surface: bool = False
    surface: str | None = None
    encoding: MediaEncodingOverride | None = None
    param_defaults: Mapping[str, Any] = field(default_factory=dict)
    unset_params: tuple[str, ...] = ()
    capability_overrides: Mapping[str, Any] = field(default_factory=dict)
    force_params: Mapping[str, Any] = field(default_factory=dict)
    preferred_input_mode: str | None = None
    async_mode: str | None = None
    policy: MediaPolicyOverride | None = None

    @property
    def pinned_surface(self) -> str | None:
        """The explicitly pinned surface key/shape, if any."""

        if self.surface is not None:
            return self.surface
        if self.pin_surface and self.preferred_surface is not None:
            return self.preferred_surface
        return None

    @property
    def is_empty(self) -> bool:
        """Whether this override states nothing at all."""

        return (
            self.preferred_surface is None
            and not self.pin_surface
            and self.surface is None
            and self.encoding is None
            and not self.param_defaults
            and not self.unset_params
            and not self.capability_overrides
            and not self.force_params
            and self.preferred_input_mode is None
            and self.async_mode is None
            and (self.policy is None or self.policy.is_empty)
        )

    def as_row(self) -> dict[str, Any]:
        """Render back to the on-disk JSON shape."""

        row: dict[str, Any] = {}
        if self.surface is not None:
            row["surface"] = self.surface
        if self.preferred_surface is not None:
            row["preferred_surface"] = self.preferred_surface
        if self.pin_surface or self.preferred_surface is not None:
            row["pin_surface"] = self.pin_surface
        if self.encoding is not None:
            row["encoding"] = self.encoding
        if self.param_defaults:
            row["param_defaults"] = dict(self.param_defaults)
        if self.unset_params:
            row["unset_params"] = list(self.unset_params)
        if self.capability_overrides:
            row["capability_overrides"] = dict(self.capability_overrides)
        if self.force_params:
            row["force_params"] = dict(self.force_params)
        if self.preferred_input_mode is not None:
            row["preferred_input_mode"] = self.preferred_input_mode
        if self.async_mode is not None:
            row["async_mode"] = self.async_mode
        if self.policy is not None and not self.policy.is_empty:
            row["policy"] = self.policy.as_row()
        return row


#: ``operation -> MediaOperationOverride``
type MediaOperationOverrides = Mapping[str, MediaOperationOverride]


@dataclass(frozen=True, slots=True)
class MediaOverridesDocument:
    """Resolved media overrides table, keyed by folded provider id and ref."""

    providers: Mapping[str, MediaOperationOverrides] = field(default_factory=dict)
    models: Mapping[str, MediaOperationOverrides] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        """Whether this document states no overrides at all."""

        return not self.providers and not self.models

    def for_provider(self, provider_id: str) -> MediaOperationOverrides:
        """Overrides keyed on one provider id; empty when none."""

        return self.providers.get(normalize_override_key(provider_id), {})

    def for_model(self, ref: str) -> MediaOperationOverrides:
        """Overrides keyed on one folded ``provider/model`` ref; empty when none."""

        return self.models.get(normalize_override_key(ref), {})

    def as_document(self) -> dict[str, Any]:
        """Render back to the on-disk JSON shape."""

        return {
            PROVIDERS_KEY: {
                provider_id: {
                    op: override.as_row() for op, override in operations.items()
                }
                for provider_id, operations in self.providers.items()
            },
            MODELS_KEY: {
                ref: {op: override.as_row() for op, override in operations.items()}
                for ref, operations in self.models.items()
            },
        }


EMPTY_MEDIA_OVERRIDES = MediaOverridesDocument()


def _clean_surface_name(raw: object, where: str, key: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        logger.warning(
            "MEDIA OVERRIDES: '{}.{}' must be a surface string; ignoring it",
            where,
            key,
        )
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if not _SURFACE_NAME.fullmatch(cleaned):
        logger.warning(
            "MEDIA OVERRIDES: '{}.{}' has invalid surface name {!r}; ignoring it",
            where,
            key,
            cleaned,
        )
        return None
    return cleaned


def _validate_scalar(value: object, label: str) -> str | int | float | bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be a finite number")
        return value
    if isinstance(value, str):
        if len(value) > _MAX_STRING_CHARS:
            raise ValueError(
                f"{label} exceeds maximum string length ({_MAX_STRING_CHARS})"
            )
        return value
    raise ValueError(
        f"{label} must be a JSON scalar (str, int, float, or bool), got {type(value).__name__}"
    )


def validate_media_param_value(value: object, *, label: str = "value") -> Any:
    """Validate a ``param_defaults`` or ``force_params`` value (bounded depth 2).

    Allows JSON scalars (``str``, ``int``, ``float``, ``bool``), flat lists of
    scalars (<= 64 items), and single-level dicts of scalars (<= 64 entries).
    Rejects deeper nesting, ``None``, non-finite floats, and oversized blobs.
    """

    if isinstance(value, bool | int | float | str):
        return _validate_scalar(value, label)
    if isinstance(value, list | tuple):
        if len(value) > _MAX_COLLECTION_ITEMS:
            raise ValueError(
                f"{label} list exceeds maximum length ({_MAX_COLLECTION_ITEMS})"
            )
        return [
            _validate_scalar(item, f"{label}[{idx}]") for idx, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        if len(value) > _MAX_COLLECTION_ITEMS:
            raise ValueError(
                f"{label} object exceeds maximum keys ({_MAX_COLLECTION_ITEMS})"
            )
        cleaned: dict[str, str | int | float | bool] = {}
        for raw_key, item in value.items():
            if not isinstance(raw_key, str):
                raise ValueError(f"{label} object keys must be strings")
            key = raw_key.strip()
            if not key or len(key) > _MAX_DICT_KEY_CHARS:
                raise ValueError(
                    f"{label} object key {raw_key!r} must be 1..{_MAX_DICT_KEY_CHARS} characters"
                )
            cleaned[key] = _validate_scalar(item, f"{label}.{key}")
        return cleaned
    raise ValueError(
        f"{label} must be a scalar, flat list of scalars, or single-level object of scalars"
    )


def _validate_param_map(raw: object, *, field_label: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{field_label} must be an object")
    validated: dict[str, Any] = {}
    for raw_name, value in raw.items():
        name = str(raw_name).strip()
        if not _FIELD_NAME.fullmatch(name) or name == "model":
            raise ValueError(f"Invalid {field_label} field name: {raw_name!r}")
        validated[name] = validate_media_param_value(
            value, label=f"{field_label}.{name}"
        )
    return validated


def _parse_param_map(raw: object, where: str, field_label: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        logger.warning(
            "MEDIA OVERRIDES: '{}.{}' is not an object; ignoring it",
            where,
            field_label,
        )
        return {}
    parsed: dict[str, Any] = {}
    for raw_name, value in raw.items():
        name = str(raw_name).strip()
        if not _FIELD_NAME.fullmatch(name) or name == "model":
            logger.warning(
                "MEDIA OVERRIDES: '{}.{}.{}' is not an allowed field name; ignoring it",
                where,
                field_label,
                name,
            )
            continue
        try:
            parsed[name] = validate_media_param_value(
                value, label=f"{where}.{field_label}.{name}"
            )
        except ValueError as exc:
            logger.warning("MEDIA OVERRIDES: {}; ignoring it", exc)
    return parsed


def _parse_param_defaults(raw: object, where: str) -> dict[str, Any]:
    return _parse_param_map(raw, where, "param_defaults")


def _parse_force_params(raw: object, where: str) -> dict[str, Any]:
    return _parse_param_map(raw, where, "force_params")


def _validate_non_empty_string_list(raw: object, label: str) -> list[str]:
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes | bytearray):
        raise ValueError(f"{label} must be a list of non-empty strings")
    if len(raw) > _MAX_COLLECTION_ITEMS:
        raise ValueError(f"{label} exceeds maximum length ({_MAX_COLLECTION_ITEMS})")
    result: list[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{label}[{idx}] must be a non-empty string")
        cleaned = item.strip()
        if len(cleaned) > _MAX_STRING_CHARS:
            raise ValueError(
                f"{label}[{idx}] exceeds maximum length ({_MAX_STRING_CHARS})"
            )
        if cleaned not in result:
            result.append(cleaned)
    return result


def _validate_capability_entry(key: str, value: object) -> Any:
    if key not in CAPABILITY_OVERRIDE_KEYS:
        raise ValueError(
            f"Unknown capability_overrides key: {key!r}. "
            f"Allowed: {sorted(CAPABILITY_OVERRIDE_KEYS)}"
        )
    label = f"capability_overrides.{key}"
    if key in _BOOL_CAPABILITY_KEYS:
        if not isinstance(value, bool):
            raise ValueError(f"{label} must be a boolean")
        return value
    if key == "max_input_images":
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{label} must be a positive integer")
        return value
    if key == "sync_mode":
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be a non-empty string")
        cleaned = value.strip().lower()
        if cleaned not in _VALID_SYNC_MODES:
            raise ValueError(
                f"{label} must be one of {sorted(_VALID_SYNC_MODES)}, got {value!r}"
            )
        return cleaned
    if key == "operations":
        ops = _validate_non_empty_string_list(value, label)
        unknown = [op for op in ops if op not in _VALID_OPERATIONS]
        if unknown:
            raise ValueError(
                f"{label} contains unknown operation(s): {unknown}. "
                f"Valid: {sorted(_VALID_OPERATIONS)}"
            )
        return ops
    if key == "accepts_encodings":
        raw_encs = _validate_non_empty_string_list(value, label)
        encs: list[str] = []
        for enc in raw_encs:
            lowered = enc.lower()
            if lowered not in _VALID_CAPABILITY_ENCODINGS:
                raise ValueError(
                    f"{label} contains invalid encoding {enc!r}; "
                    f"valid: {sorted(_VALID_CAPABILITY_ENCODINGS)}"
                )
            if lowered not in encs:
                encs.append(lowered)
        return encs
    if key == "accepted_durations":
        if not isinstance(value, Sequence) or isinstance(
            value, str | bytes | bytearray
        ):
            raise ValueError(f"{label} must be a list of positive numbers")
        if len(value) > _MAX_COLLECTION_ITEMS:
            raise ValueError(
                f"{label} exceeds maximum length ({_MAX_COLLECTION_ITEMS})"
            )
        durations: list[int | float] = []
        for idx, item in enumerate(value):
            if (
                isinstance(item, bool)
                or not isinstance(item, int | float)
                or not math.isfinite(float(item))
                or item <= 0
            ):
                raise ValueError(f"{label}[{idx}] must be a positive finite number")
            durations.append(item)
        return durations
    if key in _STRING_LIST_CAPABILITY_KEYS:
        return _validate_non_empty_string_list(value, label)
    raise ValueError(f"Unknown capability_overrides key: {key!r}")


def validate_capability_overrides(raw: object) -> dict[str, Any]:
    """Strictly validate ``capability_overrides`` against the 14 allowed keys."""

    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("capability_overrides must be an object")
    validated: dict[str, Any] = {}
    for raw_key, value in raw.items():
        if not isinstance(raw_key, str):
            raise ValueError("capability_overrides keys must be strings")
        key = raw_key.strip()
        validated[key] = _validate_capability_entry(key, value)
    return validated


def _parse_capability_overrides(raw: object, where: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        logger.warning(
            "MEDIA OVERRIDES: '{}.capability_overrides' is not an object; ignoring it",
            where,
        )
        return {}
    parsed: dict[str, Any] = {}
    for raw_key, value in raw.items():
        if not isinstance(raw_key, str):
            logger.warning(
                "MEDIA OVERRIDES: '{}.capability_overrides' non-string key {!r}; ignoring it",
                where,
                raw_key,
            )
            continue
        key = raw_key.strip()
        try:
            parsed[key] = _validate_capability_entry(key, value)
        except ValueError as exc:
            logger.warning("MEDIA OVERRIDES: '{}.{}'; ignoring it", where, exc)
    return parsed


def validate_choice(
    raw: object, allowed: tuple[str, ...], *, field_label: str
) -> str | None:
    """Validate an optional enum mode where ``None``/``""``/``"auto"`` means unset."""

    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"{field_label} must be a string")
    cleaned = raw.strip().lower()
    if not cleaned or cleaned == "auto":
        return None
    if cleaned not in allowed:
        raise ValueError(f"{field_label} must be one of {list(allowed)}, got {raw!r}")
    return cleaned


def _parse_choice(
    raw: object, allowed: tuple[str, ...], where: str, field_label: str
) -> str | None:
    try:
        return validate_choice(raw, allowed, field_label=field_label)
    except ValueError as exc:
        logger.warning("MEDIA OVERRIDES: '{}.{}'; ignoring it", where, exc)
        return None


def _validate_policy_text(raw: object, label: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"{label} must be a string")
    cleaned = raw.strip()
    if not cleaned:
        return None
    if len(cleaned) > _MAX_POLICY_TEXT_CHARS:
        raise ValueError(f"{label} exceeds maximum length ({_MAX_POLICY_TEXT_CHARS})")
    return cleaned


def validate_media_policy(raw: object) -> MediaPolicyOverride | None:
    """Strictly validate an optional ``policy`` mapping into :class:`MediaPolicyOverride`."""

    if raw is None:
        return None
    if isinstance(raw, MediaPolicyOverride):
        return None if raw.is_empty else raw
    if not isinstance(raw, Mapping):
        raise ValueError("policy must be an object")
    unknown = sorted(str(k) for k in raw if k not in POLICY_OVERRIDE_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown policy key(s): {unknown}. Allowed: {sorted(POLICY_OVERRIDE_KEYS)}"
        )

    def _opt_bool(key: str) -> bool | None:
        val = raw.get(key)
        if val is None:
            return None
        if not isinstance(val, bool):
            raise ValueError(f"policy.{key} must be a boolean")
        return val

    raw_max_cost = raw.get("max_cost_per_call_usd")
    max_cost: float | None = None
    if raw_max_cost is not None:
        if (
            isinstance(raw_max_cost, bool)
            or not isinstance(raw_max_cost, int | float)
            or not math.isfinite(float(raw_max_cost))
            or float(raw_max_cost) < 0
        ):
            raise ValueError(
                "policy.max_cost_per_call_usd must be a non-negative finite number"
            )
        max_cost = float(raw_max_cost)

    policy = MediaPolicyOverride(
        allow_paid=_opt_bool("allow_paid"),
        max_cost_per_call_usd=max_cost,
        prefer_free_first=_opt_bool("prefer_free_first"),
        default_voice=_validate_policy_text(
            raw.get("default_voice"), "policy.default_voice"
        ),
        default_language=_validate_policy_text(
            raw.get("default_language"), "policy.default_language"
        ),
        default_style=_validate_policy_text(
            raw.get("default_style"), "policy.default_style"
        ),
        ref_frame_mode=validate_choice(
            raw.get("ref_frame_mode"),
            REF_FRAME_MODES,
            field_label="policy.ref_frame_mode",
        ),
    )
    return None if policy.is_empty else policy


def _parse_policy(raw: object, where: str) -> MediaPolicyOverride | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        logger.warning(
            "MEDIA OVERRIDES: '{}.policy' is not an object; ignoring it", where
        )
        return None
    filtered: dict[str, Any] = {}
    for raw_key, val in raw.items():
        if not isinstance(raw_key, str) or raw_key not in POLICY_OVERRIDE_KEYS:
            logger.warning(
                "MEDIA OVERRIDES: '{}.policy.{}' is not a known key; ignoring it",
                where,
                raw_key,
            )
            continue
        try:
            validate_media_policy({raw_key: val})
        except ValueError as exc:
            logger.warning("MEDIA OVERRIDES: '{}.{}'; ignoring it", where, exc)
            continue
        filtered[raw_key] = val
    return validate_media_policy(filtered) if filtered else None


def _parse_unset_params(raw: object, where: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, str | bytes | bytearray):
        logger.warning(
            "MEDIA OVERRIDES: '{}.unset_params' is not an array; ignoring it",
            where,
        )
        return ()
    names: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            logger.warning(
                "MEDIA OVERRIDES: '{}.unset_params' entry {!r} is not a string; ignoring it",
                where,
                item,
            )
            continue
        name = item.strip()
        if not _FIELD_NAME.fullmatch(name) or name == "model":
            logger.warning(
                "MEDIA OVERRIDES: '{}.unset_params' entry {!r} is not a valid field name; ignoring it",
                where,
                item,
            )
            continue
        if name not in names:
            names.append(name)
    return tuple(names)


def _clean_encoding(raw: object, where: str) -> MediaEncodingOverride | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        logger.warning(
            "MEDIA OVERRIDES: '{}.encoding' must be a string; ignoring it",
            where,
        )
        return None
    cleaned = raw.strip().lower()
    if not cleaned or cleaned == "auto":
        return None
    if cleaned == MEDIA_ENCODING_JSON:
        return "json"
    if cleaned == MEDIA_ENCODING_MULTIPART:
        return "multipart"
    logger.warning(
        "MEDIA OVERRIDES: '{}.encoding' has invalid value {!r}; ignoring it",
        where,
        cleaned,
    )
    return None


def _parse_operation_override(raw: object, where: str) -> MediaOperationOverride | None:
    if not isinstance(raw, Mapping):
        logger.warning("MEDIA OVERRIDES: '{}' is not an object; ignoring it", where)
        return None
    preferred = _clean_surface_name(
        raw.get("preferred_surface"), where, "preferred_surface"
    )
    surface = _clean_surface_name(raw.get("surface"), where, "surface")
    encoding = _clean_encoding(raw.get("encoding"), where)
    raw_pin = raw.get("pin_surface")
    if raw_pin is not None and not isinstance(raw_pin, bool):
        logger.warning(
            "MEDIA OVERRIDES: '{}.pin_surface' must be a boolean; ignoring it",
            where,
        )
        pin_surface = False
    else:
        pin_surface = bool(raw_pin)
    param_defaults = _parse_param_defaults(raw.get("param_defaults"), where)
    unset_params = _parse_unset_params(raw.get("unset_params"), where)
    capability_overrides = _parse_capability_overrides(
        raw.get("capability_overrides"), where
    )
    force_params = _parse_force_params(raw.get("force_params"), where)
    preferred_input_mode = _parse_choice(
        raw.get("preferred_input_mode"),
        PREFERRED_INPUT_MODES,
        where,
        "preferred_input_mode",
    )
    async_mode = _parse_choice(raw.get("async_mode"), ASYNC_MODES, where, "async_mode")
    policy = _parse_policy(raw.get("policy"), where)
    override = MediaOperationOverride(
        preferred_surface=preferred,
        pin_surface=pin_surface,
        surface=surface,
        encoding=encoding,
        param_defaults=param_defaults,
        unset_params=unset_params,
        capability_overrides=capability_overrides,
        force_params=force_params,
        preferred_input_mode=preferred_input_mode,
        async_mode=async_mode,
        policy=policy,
    )
    return None if override.is_empty else override


def _parse_section(
    section: object,
    section_name: str,
    *,
    require_slash: bool,
) -> dict[str, dict[str, MediaOperationOverride]]:
    if section is None:
        return {}
    if not isinstance(section, Mapping):
        logger.warning(
            "MEDIA OVERRIDES: '{}' is not an object; ignoring it", section_name
        )
        return {}
    parsed: dict[str, dict[str, MediaOperationOverride]] = {}
    for raw_key, raw_operations in section.items():
        key = normalize_override_key(str(raw_key))
        has_slash = "/" in key
        if not key or (require_slash and not has_slash):
            logger.warning(
                "MEDIA OVERRIDES: '{}.{}' is not a valid key; ignoring it",
                section_name,
                raw_key,
            )
            continue
        if not isinstance(raw_operations, Mapping):
            logger.warning(
                "MEDIA OVERRIDES: '{}.{}' is not an object; ignoring it",
                section_name,
                key,
            )
            continue
        ops: dict[str, MediaOperationOverride] = {}
        for raw_op, raw_override in raw_operations.items():
            op = str(raw_op).strip()
            if op not in _VALID_OPERATIONS:
                logger.warning(
                    "MEDIA OVERRIDES: '{}.{}.{}' is not a known media operation; ignoring it",
                    section_name,
                    key,
                    op,
                )
                continue
            override = _parse_operation_override(
                raw_override, f"{section_name}.{key}.{op}"
            )
            if override is not None:
                ops[op] = override
        if ops:
            parsed[key] = ops
    return parsed


def media_overrides_from_document(document: object) -> MediaOverridesDocument:
    """Build a :class:`MediaOverridesDocument` from a parsed JSON value."""

    if not isinstance(document, Mapping):
        logger.warning(
            "MEDIA OVERRIDES: top-level JSON value is not an object; ignoring it"
        )
        return EMPTY_MEDIA_OVERRIDES
    providers = _parse_section(
        document.get(PROVIDERS_KEY), PROVIDERS_KEY, require_slash=False
    )
    models = _parse_section(document.get(MODELS_KEY), MODELS_KEY, require_slash=True)
    if not providers and not models:
        return EMPTY_MEDIA_OVERRIDES
    return MediaOverridesDocument(providers=providers, models=models)


def load_media_overrides(path: Path | None = None) -> MediaOverridesDocument:
    """Read ``media_overrides.json``, degrading safely on missing/corrupt files."""

    resolved = path if path is not None else media_overrides_path()
    try:
        raw = resolved.read_text(encoding="utf-8")
    except FileNotFoundError:
        return EMPTY_MEDIA_OVERRIDES
    except OSError as exc:
        logger.warning("MEDIA OVERRIDES: cannot read {}: {}", resolved, exc)
        return EMPTY_MEDIA_OVERRIDES
    if not raw.strip():
        return EMPTY_MEDIA_OVERRIDES
    try:
        document = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("MEDIA OVERRIDES: cannot parse {}: {}", resolved, exc)
        return EMPTY_MEDIA_OVERRIDES
    return media_overrides_from_document(document)


def save_media_overrides(
    overrides: MediaOverridesDocument, path: Path | None = None
) -> None:
    """Write ``media_overrides.json`` atomically and drop the cache."""

    resolved = path if path is not None else media_overrides_path()
    write_json_document_atomically(resolved, overrides.as_document())
    reset_media_overrides_cache()


_CACHE_SIGNATURE: tuple[str, int, int] | None = None
_CACHED_OVERRIDES: MediaOverridesDocument = EMPTY_MEDIA_OVERRIDES


def reset_media_overrides_cache() -> None:
    """Forget the cached media overrides so the next read re-stats disk."""

    global _CACHE_SIGNATURE, _CACHED_OVERRIDES
    _CACHE_SIGNATURE = None
    _CACHED_OVERRIDES = EMPTY_MEDIA_OVERRIDES


def current_media_overrides(path: Path | None = None) -> MediaOverridesDocument:
    """Return cached media overrides, reloading only when the file changes."""

    global _CACHE_SIGNATURE, _CACHED_OVERRIDES
    resolved = path if path is not None else media_overrides_path()
    try:
        stat = resolved.stat()
    except OSError:
        reset_media_overrides_cache()
        return EMPTY_MEDIA_OVERRIDES
    signature = (str(resolved), stat.st_mtime_ns, stat.st_size)
    if signature != _CACHE_SIGNATURE:
        _CACHED_OVERRIDES = load_media_overrides(resolved)
        _CACHE_SIGNATURE = signature
    return _CACHED_OVERRIDES


def effective_media_override(
    doc: MediaOverridesDocument | None,
    target_ref: str,
    operation: str,
) -> MediaOperationOverride:
    """Merge provider-level and model-level overrides for ``(target_ref, operation)``.

    Model-level entries override provider-level entries per axis:

    * Surface routing (``surface`` / ``preferred_surface`` / ``pin_surface``):
      a model row that sets any surface field replaces the provider row's
      surface choice; a model row that only sets parameters inherits the
      provider row's surface choice.
    * ``param_defaults`` / ``unset_params``: model wins per parameter key, so a
      model's ``unset_params`` removes an inherited provider default and a
      model's ``param_defaults`` overrides an inherited provider unset.
    """

    if doc is None or doc.is_empty:
        return MediaOperationOverride()
    op = operation.strip()
    folded_ref = normalize_override_key(target_ref)
    provider_id, sep, _ = folded_ref.partition("/")
    provider_ov = doc.providers.get(provider_id, {}).get(op) if sep else None
    model_ov = doc.models.get(folded_ref, {}).get(op)
    if provider_ov is None and model_ov is None:
        return MediaOperationOverride()
    if provider_ov is None:
        assert model_ov is not None
        return model_ov
    if model_ov is None:
        return provider_ov

    model_sets_surface = (
        model_ov.surface is not None
        or model_ov.preferred_surface is not None
        or model_ov.pin_surface
    )
    if model_sets_surface:
        surface = model_ov.surface
        preferred = model_ov.preferred_surface
        pin_surface = model_ov.pin_surface
    else:
        surface = provider_ov.surface
        preferred = provider_ov.preferred_surface
        pin_surface = provider_ov.pin_surface

    merged_defaults = {
        key: value
        for key, value in provider_ov.param_defaults.items()
        if key not in model_ov.unset_params
    }
    merged_defaults.update(model_ov.param_defaults)
    merged_force = {
        key: value
        for key, value in provider_ov.force_params.items()
        if key not in model_ov.unset_params
    }
    merged_force.update(model_ov.force_params)
    merged_unset = tuple(
        dict.fromkeys(
            [
                name
                for name in provider_ov.unset_params
                if name not in model_ov.param_defaults
                and name not in model_ov.force_params
            ]
            + list(model_ov.unset_params)
        )
    )
    merged_caps = dict(provider_ov.capability_overrides)
    merged_caps.update(model_ov.capability_overrides)
    merged_policy = _merge_policies(provider_ov.policy, model_ov.policy)
    return MediaOperationOverride(
        preferred_surface=preferred,
        pin_surface=pin_surface,
        surface=surface,
        encoding=(
            model_ov.encoding if model_ov.encoding is not None else provider_ov.encoding
        ),
        param_defaults=merged_defaults,
        unset_params=merged_unset,
        capability_overrides=merged_caps,
        force_params=merged_force,
        preferred_input_mode=(
            model_ov.preferred_input_mode
            if model_ov.preferred_input_mode is not None
            else provider_ov.preferred_input_mode
        ),
        async_mode=(
            model_ov.async_mode
            if model_ov.async_mode is not None
            else provider_ov.async_mode
        ),
        policy=merged_policy,
    )


def _merge_policies(
    provider_policy: MediaPolicyOverride | None,
    model_policy: MediaPolicyOverride | None,
) -> MediaPolicyOverride | None:
    if provider_policy is None and model_policy is None:
        return None
    if provider_policy is None:
        return model_policy
    if model_policy is None:
        return provider_policy
    merged = MediaPolicyOverride(
        allow_paid=(
            model_policy.allow_paid
            if model_policy.allow_paid is not None
            else provider_policy.allow_paid
        ),
        max_cost_per_call_usd=(
            model_policy.max_cost_per_call_usd
            if model_policy.max_cost_per_call_usd is not None
            else provider_policy.max_cost_per_call_usd
        ),
        prefer_free_first=(
            model_policy.prefer_free_first
            if model_policy.prefer_free_first is not None
            else provider_policy.prefer_free_first
        ),
        default_voice=(
            model_policy.default_voice
            if model_policy.default_voice is not None
            else provider_policy.default_voice
        ),
        default_language=(
            model_policy.default_language
            if model_policy.default_language is not None
            else provider_policy.default_language
        ),
        default_style=(
            model_policy.default_style
            if model_policy.default_style is not None
            else provider_policy.default_style
        ),
        ref_frame_mode=(
            model_policy.ref_frame_mode
            if model_policy.ref_frame_mode is not None
            else provider_policy.ref_frame_mode
        ),
    )
    return None if merged.is_empty else merged


def merged_capability_overrides(
    doc: MediaOverridesDocument | None,
    target_ref: str,
    operations: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Merge ``capability_overrides`` for ``target_ref`` across ``operations``.

    When ``operations`` is ``None``, merges all operations present on the
    provider or target row in canonical ``MEDIA_OPERATIONS`` order (with
    target-level entries overriding provider-level entries per key).
    Returns ``{}`` immediately when ``doc`` is empty or not a document.
    """

    if not isinstance(doc, MediaOverridesDocument) or doc.is_empty:
        return {}
    folded_ref = normalize_override_key(target_ref)
    provider_id, sep, _ = folded_ref.partition("/")
    provider_ops = doc.providers.get(provider_id, {}) if sep else {}
    target_ops = doc.models.get(folded_ref, {})
    if not provider_ops and not target_ops:
        return {}
    if operations is not None:
        op_order = [op.strip() for op in operations if op and op.strip()]
    else:
        present = set(provider_ops) | set(target_ops)
        op_order = [op for op in MEDIA_OPERATIONS if op in present]
    merged: dict[str, Any] = {}
    ops_union: list[str] = []
    for op in op_order:
        eff = effective_media_override(doc, target_ref, op)
        if not eff.capability_overrides:
            continue
        for key, value in eff.capability_overrides.items():
            if (
                key == "operations"
                and isinstance(value, Sequence)
                and not isinstance(value, str)
            ):
                for entry in value:
                    if isinstance(entry, str) and entry not in ops_union:
                        ops_union.append(entry)
            else:
                merged[key] = value
    if ops_union:
        merged["operations"] = ops_union
    return merged


def with_media_override(
    doc: MediaOverridesDocument,
    target: str,
    operation: str,
    override: MediaOperationOverride | None,
) -> MediaOverridesDocument:
    """Return a copy of ``doc`` with one provider or model override set or cleared."""

    op = operation.strip()
    if op not in _VALID_OPERATIONS:
        raise ValueError(f"Unknown media operation: {operation!r}")
    folded = normalize_override_key(target)
    if not folded:
        raise ValueError("Override target must not be empty")
    providers = {key: dict(ops) for key, ops in doc.providers.items()}
    models = {key: dict(ops) for key, ops in doc.models.items()}
    bucket = models if "/" in folded else providers
    entry = dict(bucket.get(folded, {}))
    if override is None or override.is_empty:
        entry.pop(op, None)
    else:
        entry[op] = override
    if entry:
        bucket[folded] = entry
    else:
        bucket.pop(folded, None)
    return MediaOverridesDocument(providers=providers, models=models)


def without_media_override(
    doc: MediaOverridesDocument,
    target: str,
    operation: str,
) -> tuple[MediaOverridesDocument, bool]:
    """Return a copy of ``doc`` with one provider or model override removed."""

    op = operation.strip()
    folded = normalize_override_key(target)
    if not folded or not op:
        return doc, False
    providers = {key: dict(ops) for key, ops in doc.providers.items()}
    models = {key: dict(ops) for key, ops in doc.models.items()}
    bucket = models if "/" in folded else providers
    entry = bucket.get(folded)
    if not entry or op not in entry:
        return doc, False
    del entry[op]
    if not entry:
        del bucket[folded]
    return MediaOverridesDocument(providers=providers, models=models), True


def is_valid_media_override_field(name: str) -> bool:
    """Whether ``name`` is a valid parameter key for ``media_overrides.json``."""

    cleaned = name.strip()
    return bool(_FIELD_NAME.fullmatch(cleaned)) and cleaned != "model"


__all__ = [
    "ASYNC_MODES",
    "CAPABILITY_OVERRIDE_KEYS",
    "EMPTY_MEDIA_OVERRIDES",
    "MODELS_KEY",
    "POLICY_OVERRIDE_KEYS",
    "PREFERRED_INPUT_MODES",
    "PROVIDERS_KEY",
    "REF_FRAME_MODES",
    "MediaEncodingOverride",
    "MediaOperationOverride",
    "MediaOperationOverrides",
    "MediaOverridesDocument",
    "MediaPolicyOverride",
    "current_media_overrides",
    "effective_media_override",
    "is_valid_media_override_field",
    "load_media_overrides",
    "media_overrides_from_document",
    "merged_capability_overrides",
    "reset_media_overrides_cache",
    "save_media_overrides",
    "validate_capability_overrides",
    "validate_choice",
    "validate_media_param_value",
    "validate_media_policy",
    "with_media_override",
    "without_media_override",
]

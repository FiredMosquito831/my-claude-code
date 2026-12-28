"""Zero-spend media request dry-run planner and shared policy check (8.104.0).

Runs purely against in-memory/cached metadata, ``media_overrides.json``,
``learned_facts.json``, ``config/media_drivers.py``, and injected pricing —
**zero upstream network calls**.

Also owns :func:`check_media_policy` so both ``providers/media/recovery.py``
(runtime enforcement) and ``POST /v1/media/plan`` (dry-run verdict) share one
single policy evaluator.
"""

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from my_claude_code.application.cost import MODE_COMPUTED_ONLY
from my_claude_code.application.media.capabilities import (
    MediaCapabilityInputs,
    resolve_media_capability_profile,
)
from my_claude_code.application.media.endpoint_ladder import (
    FACT_MEDIA_ENDPOINT_REFUSED,
    FACT_MEDIA_ENDPOINT_SURFACE,
    resolve_media_endpoint_ladder,
)
from my_claude_code.application.media.rails import MediaRouter, rail_refs
from my_claude_code.application.media.request import (
    OPERATION_RAILS,
    MediaAttempt,
    MediaRail,
    MediaRequest,
)
from my_claude_code.application.media_cost import (
    MediaRateCard,
    MediaUsage,
    normalize_image_tier,
    normalize_video_resolution_tier,
    resolve_media_cost,
)
from my_claude_code.config.media_drivers import driver_spec_for_shape
from my_claude_code.config.media_overrides import (
    MediaOperationOverride,
    MediaOverridesDocument,
    current_media_overrides,
    effective_media_override,
    merged_capability_overrides,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_ENCODING_JSON,
    MEDIA_ENCODING_MULTIPART,
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_IMAGE_VARIATION,
    MEDIA_OPERATION_MUSIC_GENERATE,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_SFX_GENERATE,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_EDIT,
    MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
    MEDIA_SHAPE_GEMINI_PREDICT_IMAGE,
    MEDIA_SHAPE_MISTRAL_IMAGE_TOOL,
    MEDIA_SHAPE_OPENAI_AUDIO_GEN,
    MEDIA_SHAPE_OPENAI_IMAGES,
    MEDIA_SHAPE_OPENAI_SPEECH,
    MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS,
    MEDIA_SHAPE_OPENAI_VIDEOS,
    MEDIA_SHAPE_OPENROUTER_AUDIO_GEN,
    MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
    MEDIA_SHAPE_OPENROUTER_IMAGES,
    MediaSurface,
    effective_surfaces_for,
    fallback_operation_for,
    surface_key,
)
from my_claude_code.config.model_refs import parse_model_name, parse_provider_type
from my_claude_code.config.provider_registry import ProviderDescriptor
from my_claude_code.config.settings import Settings
from my_claude_code.core.failures import ExecutionFailure
from my_claude_code.core.media_outputs import build_adaptation_report

#: Parameters that are never unset, defaulted, or forced away by overrides.
CORE_PROTECTED_PARAMS: frozenset[str] = frozenset(
    {"prompt", "input", "file", "image", "document"}
)

#: Shapes whose JSON/multipart fields mirror OpenAI pass-through semantics.
_PASSTHROUGH_SHAPES: frozenset[str] = frozenset(
    {
        MEDIA_SHAPE_OPENAI_IMAGES,
        MEDIA_SHAPE_OPENAI_SPEECH,
        MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS,
        MEDIA_SHAPE_OPENAI_VIDEOS,
        MEDIA_SHAPE_OPENAI_AUDIO_GEN,
        MEDIA_SHAPE_OPENROUTER_AUDIO_GEN,
        MEDIA_SHAPE_OPENROUTER_IMAGES,
    }
)

_FACT_MEDIA_PARAM_REFUSED = "media_param_refused"
_FACT_MEDIA_PARAM_ENUM = "media_param_enum"
_FACT_MEDIA_ENCODING_REFUSED = "media_encoding_refused"
_PROVIDER_WIDE_MODEL_ID = "*"

_EXACT_SIZE_TO_ASPECT: dict[str, str] = {
    "1024x1024": "1:1",
    "1792x1024": "16:9",
    "1280x720": "16:9",
    "1920x1080": "16:9",
    "1024x1792": "9:16",
    "720x1280": "9:16",
    "1080x1920": "9:16",
    "1536x1024": "3:2",
    "1024x1536": "2:3",
}
_ASPECT_TO_DEFAULT_SIZE: dict[str, str] = {
    "1:1": "1024x1024",
    "16:9": "1792x1024",
    "9:16": "1024x1792",
    "3:2": "1536x1024",
    "2:3": "1024x1536",
}

_SECRET_KEY_PARTS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "authorization",
    "token",
    "secret",
    "password",
    "credential",
    "cookie",
    "bearer",
)
_MAX_PLAN_STRING_CHARS = 512

#: ``(card, estimated_usd, cost_source, unit_basis)`` returned by plan pricing.
PlanCostResult = tuple[MediaRateCard | None, float | None, str, str]
PlanPriceFn = Callable[[str, str, MediaRequest], PlanCostResult]


def _parse_positive_seconds(raw: Any) -> float | None:
    if (
        not isinstance(raw, bool)
        and isinstance(raw, int | float)
        and math.isfinite(float(raw))
        and raw > 0
    ):
        return float(raw)
    if isinstance(raw, str):
        try:
            parsed = float(raw.strip())
        except ValueError:
            return None
        if math.isfinite(parsed) and parsed > 0:
            return parsed
    return None


def precall_media_usage(request: MediaRequest) -> MediaUsage:
    """Single pure pre-call usage builder shared by runtime policy and dry-run plans."""

    body = request.body
    op = request.operation
    images_out: int | None = None
    input_chars: int | None = None
    output_audio_seconds: float | None = None
    output_video_seconds: float | None = None
    pages: int | None = None
    resolution_tier: str | None = None
    if op in {
        MEDIA_OPERATION_IMAGE_GENERATE,
        MEDIA_OPERATION_IMAGE_EDIT,
        MEDIA_OPERATION_IMAGE_VARIATION,
    }:
        raw_n = body.get("n")
        images_out = (
            raw_n
            if isinstance(raw_n, int) and not isinstance(raw_n, bool) and raw_n > 0
            else 1
        )
        for key in ("resolution_tier", "resolution", "size"):
            tier = normalize_image_tier(body.get(key))
            if tier is not None:
                resolution_tier = tier
                break
    elif op == MEDIA_OPERATION_SPEECH:
        raw_input = body.get("input")
        if isinstance(raw_input, str) and raw_input:
            input_chars = len(raw_input)
    elif op in {MEDIA_OPERATION_VIDEO_CREATE, MEDIA_OPERATION_VIDEO_EDIT}:
        raw_seconds = (
            body.get("seconds")
            if body.get("seconds") is not None
            else body.get("duration")
        )
        output_video_seconds = _parse_positive_seconds(raw_seconds)
        for key in ("resolution_tier", "resolution", "size"):
            tier = normalize_video_resolution_tier(body.get(key))
            if tier is not None:
                resolution_tier = tier
                break
    elif op == MEDIA_OPERATION_OCR:
        raw_pages = body.get("pages")
        pages = len(raw_pages) if isinstance(raw_pages, list) and raw_pages else 1
    elif op in {MEDIA_OPERATION_MUSIC_GENERATE, MEDIA_OPERATION_SFX_GENERATE}:
        output_audio_seconds = _parse_positive_seconds(body.get("duration_seconds"))
    return MediaUsage(
        operation=op,
        images_out=images_out,
        input_chars=input_chars,
        output_audio_seconds=output_audio_seconds,
        output_video_seconds=output_video_seconds,
        pages=pages,
        resolution_tier=resolution_tier,
        requests=1.0,
    )


def evaluate_media_policy_cost(
    usage: MediaUsage,
    cards: Sequence[MediaRateCard],
    *,
    confirmed_free_openrouter: bool = False,
) -> tuple[MediaRateCard | None, float | None, str]:
    """Single shared spending-policy cost evaluator for runtime & preview/plan.

    Returns ``(card, estimated_usd, cost_source)``. Returns
    ``(MediaRateCard("openrouter_live"), 0.0, "openrouter_live")`` ONLY when
    ``confirmed_free_openrouter`` is True; returns ``(None, None, "unpriced")``
    when no card exists.
    """

    if confirmed_free_openrouter:
        return MediaRateCard(source="openrouter_live"), 0.0, "openrouter_live"
    if not cards:
        return None, None, "unpriced"
    result = resolve_media_cost(
        reported_usd=None,
        usage=usage,
        cards=cards,
        mode=MODE_COMPUTED_ONLY,
    )
    if (
        result.cost_usd is None
        or not result.cost_source
        or result.cost_source == "unpriced"
    ):
        return cards[0], None, "unpriced"
    matched = next(
        (card for card in cards if card.source == result.cost_source), cards[0]
    )
    return matched, float(result.cost_usd), str(result.cost_source)


def has_spending_restriction(override: MediaOperationOverride | None) -> bool:
    """Whether ``override.policy`` states an explicit spending cap or free-only rule."""

    if override is None or override.policy is None:
        return False
    policy = override.policy
    return policy.allow_paid is False or policy.max_cost_per_call_usd is not None


def check_media_policy(
    override: MediaOperationOverride | None,
    *,
    card: MediaRateCard | None,
    estimated_usd: float | None,
) -> str | None:
    """Return an explicit refusal reason when ``override.policy`` blocks the call.

    Opt-in only: returns ``None`` whenever ``override`` or ``override.policy``
    is ``None`` (or neither ``allow_paid=False`` nor ``max_cost_per_call_usd``
    is set). Fails closed on BOTH unknown-price AND over-cap/paid models for
    both ``allow_paid=False`` and ``max_cost_per_call_usd`` (including ``0.0``).
    """

    if not has_spending_restriction(override):
        return None
    assert override is not None and override.policy is not None
    policy = override.policy
    if policy.allow_paid is False:
        if card is None or estimated_usd is None:
            return (
                "Media policy blocks call: price is unknown and allow_paid=false "
                "(fail-closed). Remove policy.allow_paid=false or use a confirmed-free model."
            )
        if (
            isinstance(estimated_usd, bool)
            or not isinstance(estimated_usd, int | float)
            or not math.isfinite(float(estimated_usd))
            or float(estimated_usd) < 0
        ):
            return (
                "Media policy blocks call: estimated cost is invalid and "
                "allow_paid=false (fail-closed)."
            )
        if float(estimated_usd) > 0:
            return (
                f"Media policy blocks paid call: estimated ${float(estimated_usd):.6g} "
                "> $0 with allow_paid=false."
            )
    if policy.max_cost_per_call_usd is not None:
        if card is None or estimated_usd is None:
            return (
                "Media policy blocks call: price is unknown and "
                f"max_cost_per_call_usd=${policy.max_cost_per_call_usd:.6g} "
                "(fail-closed). Remove policy.max_cost_per_call_usd or use a priced model."
            )
        if (
            isinstance(estimated_usd, bool)
            or not isinstance(estimated_usd, int | float)
            or not math.isfinite(float(estimated_usd))
            or float(estimated_usd) < 0
        ):
            return (
                "Media policy blocks call: estimated cost is invalid and "
                f"max_cost_per_call_usd=${policy.max_cost_per_call_usd:.6g} "
                "(fail-closed)."
            )
        if float(estimated_usd) > policy.max_cost_per_call_usd:
            return (
                f"Media policy blocks call: estimated ${float(estimated_usd):.6g} "
                f"exceeds max_cost_per_call_usd=${policy.max_cost_per_call_usd:.6g}."
            )
    return None


def _is_secret_key(key: str) -> bool:
    normalized = key.casefold().replace("-", "_")
    return any(part in normalized for part in _SECRET_KEY_PARTS)


def _redact_value(value: Any, *, key: str = "") -> Any:
    if key and _is_secret_key(key):
        return "[redacted]"
    if isinstance(value, str):
        if value.startswith("data:") and ";base64," in value:
            return f"[redacted data uri ({len(value)} chars)]"
        if len(value) > _MAX_PLAN_STRING_CHARS:
            return f"[redacted string ({len(value)} chars)]"
        return value
    if isinstance(value, Mapping):
        return {str(k): _redact_value(v, key=str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_value(item) for item in value]
    return value


def redact_plan_params(params: Mapping[str, Any]) -> dict[str, Any]:
    """Return a safe, bounded, secret-redacted copy of translated request params."""

    return {str(k): _redact_value(v, key=str(k)) for k, v in params.items()}


def _fact_field(fact: Any, name: str, default: Any = None) -> Any:
    if isinstance(fact, Mapping):
        return fact.get(name, default)
    return getattr(fact, name, default)


def _is_fact_active(fact: Any) -> bool:
    if bool(_fact_field(fact, "retired", False)):
        return False
    expires_at = _fact_field(fact, "expires_at")
    if isinstance(expires_at, str) and expires_at.strip():
        try:
            expiry = datetime.fromisoformat(expires_at.strip())
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=UTC)
            if expiry <= datetime.now(UTC):
                return False
        except ValueError:
            pass
    return True


def _detail_matches_operation(detail: str, operation: str) -> tuple[bool, str]:
    clean = detail.strip()
    if ":" not in clean:
        return True, clean
    op_prefix, field_name = clean.split(":", 1)
    if op_prefix.strip() and op_prefix.strip() != operation:
        return False, ""
    return True, field_name.strip()


def _collect_param_facts(
    learned_facts: Sequence[Mapping[str, Any] | Any],
    *,
    provider_id: str,
    model_id: str,
    model_ref: str,
    operation: str,
) -> tuple[set[str], dict[str, list[str]], set[str]]:
    refused_fields: set[str] = set()
    enums: dict[str, list[str]] = {}
    refused_encodings: set[str] = set()
    wanted_models = {
        model_id.casefold(),
        model_ref.casefold(),
        _PROVIDER_WIDE_MODEL_ID,
    }
    wanted_provider = provider_id.casefold()
    for fact in learned_facts:
        if not _is_fact_active(fact):
            continue
        f_provider = str(
            _fact_field(fact, "provider_id") or _fact_field(fact, "provider") or ""
        ).casefold()
        if f_provider and f_provider != wanted_provider:
            continue
        f_model = str(
            _fact_field(fact, "model_id") or _fact_field(fact, "model") or ""
        ).casefold()
        if f_model and f_model not in wanted_models:
            continue
        kind = str(_fact_field(fact, "fact_kind") or _fact_field(fact, "kind") or "")
        detail = str(_fact_field(fact, "detail") or "")
        value = _fact_field(fact, "value")
        if kind == _FACT_MEDIA_PARAM_REFUSED:
            matches, field_name = _detail_matches_operation(detail, operation)
            if matches:
                if field_name:
                    refused_fields.add(field_name)
                if isinstance(value, str) and value.strip():
                    refused_fields.add(value.strip())
                elif isinstance(value, Sequence) and not isinstance(
                    value, str | bytes | bytearray
                ):
                    refused_fields.update(
                        str(item).strip() for item in value if str(item).strip()
                    )
        elif kind == _FACT_MEDIA_PARAM_ENUM:
            matches, field_name = _detail_matches_operation(detail, operation)
            if (
                matches
                and field_name
                and isinstance(value, Sequence)
                and not isinstance(value, str | bytes | bytearray)
            ):
                enums[field_name] = [str(item) for item in value if item is not None]
        elif kind == _FACT_MEDIA_ENCODING_REFUSED:
            matches, enc_name = _detail_matches_operation(detail, operation)
            if matches:
                if enc_name in (MEDIA_ENCODING_JSON, MEDIA_ENCODING_MULTIPART):
                    refused_encodings.add(enc_name)
                elif isinstance(value, str) and value.strip() in (
                    MEDIA_ENCODING_JSON,
                    MEDIA_ENCODING_MULTIPART,
                ):
                    refused_encodings.add(value.strip())
    return refused_fields, enums, refused_encodings


def _nearest_enum_value(current: Any, allowed: Sequence[str]) -> str | None:
    if not allowed:
        return None
    if isinstance(current, int | float) and not isinstance(current, bool):
        numeric: list[tuple[float, str]] = []
        for entry in allowed:
            try:
                numeric.append((float(entry), entry))
            except ValueError:
                continue
        if numeric:
            cur_num = float(current)
            return min(numeric, key=lambda pair: abs(pair[0] - cur_num))[1]
    return None


def _default_surface_encoding(surface: MediaSurface) -> str:
    if surface.encoding:
        return surface.encoding
    spec = driver_spec_for_shape(surface.shape)
    if spec is not None and spec.encoding:
        return spec.encoding
    if surface.shape == MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS:
        return MEDIA_ENCODING_MULTIPART
    return MEDIA_ENCODING_JSON


def _surface_input_transport(surface: MediaSurface) -> str:
    spec = driver_spec_for_shape(surface.shape)
    if spec is not None:
        return spec.input_media_transport
    if surface.encoding == MEDIA_ENCODING_MULTIPART:
        return "multipart"
    return "data_uri"


def _flatten_learned_facts(
    learned_by_model: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[Mapping[str, Any]]:
    flattened: list[Mapping[str, Any]] = []
    for key, facts in learned_by_model.items():
        if not isinstance(facts, Sequence) or isinstance(
            facts, str | bytes | bytearray
        ):
            continue
        provider_id = parse_provider_type(key) if "/" in key else ""
        model_id = parse_model_name(key) if "/" in key else key
        for fact in facts:
            if isinstance(fact, Mapping):
                if "provider" not in fact and "provider_id" not in fact and provider_id:
                    entry = dict(fact)
                    entry.setdefault("provider", provider_id)
                    entry.setdefault("model", model_id)
                    flattened.append(entry)
                else:
                    flattened.append(fact)
    return flattened


def _default_unit_basis(operation: str) -> str:
    if operation.startswith("image"):
        return "per_image"
    if operation == "speech":
        return "per_character"
    if operation in ("transcribe", "translate"):
        return "per_audio_second"
    if operation.startswith("video"):
        return "per_video_second"
    if operation == "ocr":
        return "per_page"
    return "per_request"


def _simulate_preflight(
    attempt: MediaAttempt,
    surface: MediaSurface,
    *,
    mode: str,
    approximate_mapping: bool,
    learned_facts: Sequence[Mapping[str, Any]],
    overrides: MediaOverridesDocument,
) -> tuple[dict[str, Any], list[str], list[str], str, list[str]]:
    body = dict(attempt.request.body)
    adaptations: list[str] = []
    not_forwarded: list[str] = []
    warnings: list[str] = []

    resolved_override = effective_media_override(
        overrides,
        attempt.resolved.provider_model_ref,
        attempt.request.operation,
    )
    fallback_op = fallback_operation_for(attempt.request.operation)
    fallback_override = (
        effective_media_override(
            overrides, attempt.resolved.provider_model_ref, fallback_op
        )
        if fallback_op is not None and surface.operation == fallback_op
        else None
    )

    if not resolved_override.is_empty:
        for unset_key in resolved_override.unset_params:
            if unset_key not in CORE_PROTECTED_PARAMS and unset_key in body:
                body.pop(unset_key, None)
                adaptations.append(f"override:unset:{unset_key}")
        for def_key, def_val in resolved_override.param_defaults.items():
            if def_key not in CORE_PROTECTED_PARAMS and def_key not in body:
                body[def_key] = def_val
                adaptations.append(f"override:default:{def_key}")
        policy = resolved_override.policy
        if policy is not None:
            for policy_key, policy_val in (
                ("voice", policy.default_voice),
                ("language", policy.default_language),
                ("style", policy.default_style),
            ):
                if (
                    policy_val is not None
                    and policy_key not in CORE_PROTECTED_PARAMS
                    and policy_key not in body
                ):
                    body[policy_key] = policy_val
                    adaptations.append(f"policy:default:{policy_key}")
            if (
                policy.ref_frame_mode is not None
                and attempt.request.operation
                in (MEDIA_OPERATION_VIDEO_CREATE, MEDIA_OPERATION_VIDEO_EDIT)
                and not (
                    isinstance(body.get("mode"), str) and str(body["mode"]).strip()
                )
            ):
                body["mode"] = policy.ref_frame_mode
                adaptations.append("policy:default:mode")
        for force_key, force_val in resolved_override.force_params.items():
            if force_key not in CORE_PROTECTED_PARAMS:
                body[force_key] = force_val
                adaptations.append(f"override:force:{force_key}")

    explicit_encoding = (
        resolved_override.encoding
        if resolved_override.encoding is not None
        else (fallback_override.encoding if fallback_override is not None else None)
    )
    encoding = explicit_encoding or _default_surface_encoding(surface)
    if explicit_encoding is not None:
        adaptations.append(f"override:encoding:{explicit_encoding}")

    refused_fields: set[str] = set()
    enums: dict[str, list[str]] = {}
    refused_encodings: set[str] = set()
    if mode != "off" and surface.shape in _PASSTHROUGH_SHAPES:
        refused_fields, enums, refused_encodings = _collect_param_facts(
            learned_facts,
            provider_id=attempt.resolved.provider_id,
            model_id=attempt.resolved.provider_model,
            model_ref=attempt.resolved.provider_model_ref,
            operation=attempt.request.operation,
        )
        if (
            not refused_encodings
            and fallback_op is not None
            and surface.operation == fallback_op
        ):
            _, _, refused_encodings = _collect_param_facts(
                learned_facts,
                provider_id=attempt.resolved.provider_id,
                model_id=attempt.resolved.provider_model,
                model_ref=attempt.resolved.provider_model_ref,
                operation=fallback_op,
            )
        if refused_fields:
            warnings.append(
                f"learned refusals active for {attempt.resolved.provider_model_ref}: "
                + ", ".join(sorted(refused_fields))
            )
        if explicit_encoding is None and refused_encodings:
            if (
                MEDIA_ENCODING_MULTIPART in refused_encodings
                and MEDIA_ENCODING_JSON not in refused_encodings
            ):
                encoding = MEDIA_ENCODING_JSON
                if attempt.request.multipart:
                    adaptations.append("encoding:multipart->json")
            elif (
                MEDIA_ENCODING_JSON in refused_encodings
                and MEDIA_ENCODING_MULTIPART not in refused_encodings
            ):
                encoding = MEDIA_ENCODING_MULTIPART
                if not attempt.request.multipart:
                    adaptations.append("encoding:json->multipart")
        if (
            "response_format" in refused_fields
            and body.get("response_format") == "b64_json"
        ):
            body.pop("response_format", None)
            adaptations.append("stripped:response_format(b64_json)")
        if "size" in refused_fields and isinstance(body.get("size"), str):
            raw_size = body["size"].strip().lower()
            mapped_aspect = _EXACT_SIZE_TO_ASPECT.get(raw_size)
            if mapped_aspect is not None:
                body.pop("size", None)
                body.setdefault("aspect_ratio", mapped_aspect)
                adaptations.append(f"size({raw_size})->aspect_ratio({mapped_aspect})")
        elif "aspect_ratio" in refused_fields and isinstance(
            body.get("aspect_ratio"), str
        ):
            raw_aspect = body["aspect_ratio"].strip()
            mapped_size = _ASPECT_TO_DEFAULT_SIZE.get(raw_aspect)
            if mapped_size is not None:
                body.pop("aspect_ratio", None)
                body.setdefault("size", mapped_size)
                adaptations.append(f"aspect_ratio({raw_aspect})->size({mapped_size})")
        if mode == "strip_optional":
            for field_name in sorted(refused_fields):
                if (
                    field_name not in CORE_PROTECTED_PARAMS
                    and field_name in body
                    and field_name
                    in {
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
                    }
                ):
                    body.pop(field_name, None)
                    adaptations.append(f"stripped:{field_name}")
            if approximate_mapping:
                for field_name, allowed in enums.items():
                    if field_name in CORE_PROTECTED_PARAMS or field_name not in body:
                        continue
                    current = body[field_name]
                    if str(current) in allowed:
                        continue
                    clamped = _nearest_enum_value(current, allowed)
                    if clamped is not None and clamped != str(current):
                        body[field_name] = (
                            int(clamped)
                            if isinstance(current, int)
                            and not isinstance(current, bool)
                            and clamped.isdigit()
                            else clamped
                        )
                        adaptations.append(
                            f"clamped:{field_name}({current}->{clamped})"
                        )
    elif surface.shape in (
        MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
        MEDIA_SHAPE_MISTRAL_IMAGE_TOOL,
        MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
        MEDIA_SHAPE_GEMINI_PREDICT_IMAGE,
    ):
        if "size" in body and "aspect_ratio" not in body:
            raw_size = str(body["size"]).strip().lower()
            mapped_aspect = _EXACT_SIZE_TO_ASPECT.get(raw_size)
            if mapped_aspect is not None:
                adaptations.append(f"size({raw_size})->aspect_ratio({mapped_aspect})")
        if surface.shape == MEDIA_SHAPE_GEMINI_PREDICT_IMAGE and "style" in body:
            not_forwarded.append("style")

    return body, adaptations, not_forwarded, encoding, warnings


def build_media_plan(
    settings: Settings,
    *,
    operation: str,
    model: str = "",
    params: Mapping[str, Any] | None = None,
    rail_override: str | None = None,
    learned_by_model: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    descriptors: Mapping[str, ProviderDescriptor] | None = None,
    cached_infos: Mapping[str, Any] | None = None,
    overrides_doc: MediaOverridesDocument | None = None,
    price_fn: PlanPriceFn | None = None,
    policy_price_fn: PlanPriceFn | None = None,
) -> dict[str, Any]:
    """Build an honest zero-spend dry-run plan for a media request."""

    clean_op = operation.strip()
    if clean_op not in OPERATION_RAILS:
        raise ValueError(
            f"Unknown media operation {operation!r}. Valid: "
            + ", ".join(sorted(OPERATION_RAILS))
        )
    if rail_override and rail_override.strip():
        try:
            rail = MediaRail(rail_override.strip())
        except ValueError as exc:
            raise ValueError(
                f"Unknown media rail {rail_override!r}. Valid: "
                + ", ".join(r.value for r in MediaRail)
            ) from exc
    else:
        rail = OPERATION_RAILS[clean_op]

    raw_params = dict(params or {})
    body = {k: v for k, v in raw_params.items() if k != "model"}
    model_requested = model.strip() or str(raw_params.get("model") or "").strip()
    media_request = MediaRequest(
        operation=clean_op,
        rail=rail,
        model=model_requested,
        body=body,
        stream=body.get("stream") is True,
    )

    warnings: list[str] = []
    overrides = (
        overrides_doc if overrides_doc is not None else current_media_overrides()
    )
    learned_map = learned_by_model or {}
    flat_learned = _flatten_learned_facts(learned_map)
    configured_refs = list(rail_refs(settings, rail))

    try:
        plan = MediaRouter(settings).plan(media_request)
    except ExecutionFailure as exc:
        return {
            "operation": clean_op,
            "rail": rail.value,
            "model_requested": model_requested or None,
            "model_selected": None,
            "provider": None,
            "surface": None,
            "surface_source": None,
            "driver_id": None,
            "encoding": None,
            "input_media_transport": None,
            "translated_params": redact_plan_params(body),
            "adaptation_report": None,
            "policy_check": {"allowed": False, "reason": exc.message},
            "estimated_cost": {
                "usd": None,
                "source": "unpriced",
                "unit_basis": _default_unit_basis(clean_op),
            },
            "candidates": configured_refs,
            "warnings": [exc.message],
        }

    selected = plan.primary
    model_ref = selected.resolved.provider_model_ref
    provider_id = selected.resolved.provider_id
    model_id = selected.resolved.provider_model
    descriptor = (descriptors or {}).get(provider_id)
    surfaces = () if descriptor is None else descriptor.media_surfaces
    effective_surfaces = effective_surfaces_for(surfaces, clean_op)

    provider_info = (cached_infos or {}).get(model_ref)
    if provider_info is None:
        warnings.append(
            f"{model_ref} is catalog-only (unverified on your key in the current cache)"
        )

    cap_overrides = merged_capability_overrides(overrides, model_ref, (clean_op,))
    cap_profile = resolve_media_capability_profile(
        model_ref,
        MediaCapabilityInputs(
            provider_info=provider_info,
            surfaces=surfaces,
            learned_facts=learned_map.get(model_ref, ()),
            operator_overrides=cap_overrides,
        ),
    )

    ladder = resolve_media_endpoint_ladder(
        model_ref,
        clean_op,
        surfaces=surfaces,
        overrides=overrides,
        learned_facts=flat_learned,
        capability_profile=cap_profile,
    )
    active_surface: MediaSurface | None = None
    surface_source = "provider_default"
    if ladder.winner is not None:
        active_surface = ladder.winner.surface
        surface_source = ladder.winner.source
    elif effective_surfaces:
        active_surface = effective_surfaces[0]
        surface_source = "provider_default"

    used_surface_key = (
        surface_key(active_surface) if active_surface is not None else None
    )
    driver_spec = (
        driver_spec_for_shape(active_surface.shape)
        if active_surface is not None
        else None
    )
    driver_id = (
        driver_spec.driver_id
        if driver_spec is not None
        else (active_surface.shape if active_surface is not None else None)
    )
    input_media_transport = (
        _surface_input_transport(active_surface) if active_surface is not None else None
    )

    mode = str(getattr(settings, "media_param_recovery_mode", "lossless") or "lossless")
    approximate_mapping = bool(
        getattr(settings, "media_approximate_param_mapping", False)
    )
    if active_surface is not None:
        translated_body, adaptations, not_forwarded, encoding, preflight_warnings = (
            _simulate_preflight(
                selected,
                active_surface,
                mode=mode,
                approximate_mapping=approximate_mapping,
                learned_facts=flat_learned,
                overrides=overrides,
            )
        )
        warnings.extend(preflight_warnings)
    else:
        translated_body = dict(body)
        adaptations = []
        not_forwarded = []
        encoding = None
        warnings.append(f"{provider_id} declares no surface for operation {clean_op!r}")

    prov: dict[str, Any] = {}
    if used_surface_key is not None:
        prov["surface"] = used_surface_key
    if surface_source:
        prov["surface_source"] = surface_source
    adaptation_report = build_adaptation_report(
        adaptations,
        not_forwarded,
        provenance=prov if prov else None,
    )

    updated_req = dataclasses.replace(media_request, body=translated_body)
    if price_fn is not None:
        card, estimated_usd, cost_source, unit_basis = price_fn(
            provider_id, model_id, updated_req
        )
    else:
        card, estimated_usd, cost_source, unit_basis = (
            None,
            None,
            "unpriced",
            _default_unit_basis(clean_op),
        )
    # IV.16: never report 0 when unpriced.
    if cost_source == "unpriced" or estimated_usd is None:
        estimated_usd = None
        cost_source = "unpriced"
        warnings.append(
            f"{model_ref} is unpriced; estimated_cost.usd is null (unknown, not $0)"
        )

    resolved_override = effective_media_override(overrides, model_ref, clean_op)
    policy_card = card
    policy_usd = estimated_usd
    if policy_price_fn is not None and has_spending_restriction(resolved_override):
        policy_card, policy_usd, _policy_src, _policy_basis = policy_price_fn(
            provider_id, model_id, updated_req
        )
    policy_reason = check_media_policy(
        resolved_override, card=policy_card, estimated_usd=policy_usd
    )
    allowed = policy_reason is None
    if not allowed and policy_reason is not None:
        warnings.append(policy_reason)

    paused_skipped = [ref for ref in configured_refs if ref in plan.paused_refs]
    if paused_skipped:
        warnings.append("paused models skipped: " + ", ".join(paused_skipped))

    return {
        "operation": clean_op,
        "rail": rail.value,
        "model_requested": model_requested or None,
        "model_selected": model_ref,
        "provider": provider_id,
        "surface": used_surface_key,
        "surface_source": surface_source,
        "driver_id": driver_id,
        "encoding": encoding,
        "input_media_transport": input_media_transport,
        "translated_params": redact_plan_params(translated_body),
        "adaptation_report": adaptation_report,
        "policy_check": {"allowed": allowed, "reason": policy_reason},
        "estimated_cost": {
            "usd": estimated_usd,
            "source": cost_source,
            "unit_basis": unit_basis,
        },
        "candidates": list(plan.model_refs()),
        "warnings": warnings,
    }


__all__ = [
    "CORE_PROTECTED_PARAMS",
    "FACT_MEDIA_ENDPOINT_REFUSED",
    "FACT_MEDIA_ENDPOINT_SURFACE",
    "PlanCostResult",
    "PlanPriceFn",
    "build_media_plan",
    "check_media_policy",
    "evaluate_media_policy_cost",
    "has_spending_restriction",
    "precall_media_usage",
    "redact_plan_params",
]

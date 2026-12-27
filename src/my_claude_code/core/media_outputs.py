"""What a media answer produced, measured for the request log.

One shape for every media operation: how many items came back, the ones whose
bytes MCC actually saw (decoded only to be hashed, sized and -- when the store
is on -- written), the host's usage block, and the audio length when it can be
read from the container. Everything here is synchronous and is only ever
called through ``asyncio.to_thread``.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class GeneratedMedia:
    """One generated item, decoded only to be measured (and stored)."""

    sha256: str
    mime: str | None
    data: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class MediaOutputs:
    """What one media answer produced.

    ``count`` is every item the host returned (URL-only items included);
    ``items`` holds only the ones whose bytes MCC saw. A URL-only answer
    therefore has a count and no bytes -- "not measured", never zero.
    ``audio_seconds`` is ``None`` unless the container states its length.
    """

    count: int = 0
    items: tuple[GeneratedMedia, ...] = ()
    usage: dict[str, Any] | None = None
    audio_seconds: float | None = None
    #: A text answer (a transcript), logged as the row's output text.
    text: str | None = None
    #: Seconds of audio the host says it heard (transcription usage).
    input_audio_seconds: float | None = None
    #: Request fields the answering surface had no exact place for (a
    #: Gemini native answer), logged with the request's own list.
    not_forwarded: tuple[str, ...] = ()
    #: Parameter/encoding/endpoint adaptations applied on this answer (8.62.0).
    adaptations: tuple[str, ...] = ()
    #: Wire surface key/shape and resolution source that served this answer.
    media_surface: str | None = None
    media_surface_source: str | None = None
    #: Number of pages processed (OCR answers).
    pages: int | None = None
    #: Structured adaptation report (8.101.0, additive alongside ``adaptations``).
    adaptation: Mapping[str, Any] | None = None

    @property
    def bytes_total(self) -> int | None:
        if not self.items:
            return None
        return sum(len(item.data) for item in self.items)

    @property
    def first_sha(self) -> str | None:
        return self.items[0].sha256 if self.items else None


def sse_error_frame(message: str, error_type: str) -> bytes:
    """The SSE ``error`` event that ends a committed media stream."""

    payload = {"type": "error", "error": {"message": message, "type": error_type}}
    return f"event: error\ndata: {json.dumps(payload)}\n\n".encode()


def _parse_adaptation_entry(
    entry: str,
    *,
    mapped: list[dict[str, Any]],
    clamped: list[dict[str, Any]],
    dropped: list[dict[str, Any]],
    defaulted: list[dict[str, Any]],
    default_values: Mapping[str, Any] | None,
) -> None:
    if entry.startswith("clamped:") and entry.endswith(")") and "(" in entry:
        head, tail = entry.removeprefix("clamped:").split("(", 1)
        inner = tail[:-1]
        if "->" in inner:
            requested, sent = inner.split("->", 1)
        else:
            requested, sent = inner, ""
        clamped.append(
            {
                "field": head.strip(),
                "requested": requested.strip(),
                "sent": sent.strip(),
                "reason": "clamped",
                "source": "mcc_recovery",
            }
        )
        return
    if entry.startswith("agnes:images_capped_"):
        cap = entry.removeprefix("agnes:images_capped_")
        clamped.append(
            {
                "field": "images",
                "requested": f">{cap}",
                "sent": cap,
                "reason": "driver_max_references",
                "source": "mcc_adapter",
            }
        )
        return
    if entry.startswith("agnes:audios_capped_"):
        cap = entry.removeprefix("agnes:audios_capped_")
        clamped.append(
            {
                "field": "audios",
                "requested": f">{cap}",
                "sent": cap,
                "reason": "driver_max_references",
                "source": "mcc_adapter",
            }
        )
        return
    if entry.startswith("policy:default:"):
        field_name = entry.removeprefix("policy:default:").strip()
        value = default_values.get(field_name) if default_values is not None else None
        defaulted.append(
            {
                "field": field_name,
                "value": value,
                "reason": "policy_default",
                "source": "operator_policy",
            }
        )
        return
    if entry.startswith("override:default:"):
        field_name = entry.removeprefix("override:default:").strip()
        value = default_values.get(field_name) if default_values is not None else None
        defaulted.append(
            {
                "field": field_name,
                "value": value,
                "reason": "override_default",
                "source": "operator_override",
            }
        )
        return
    if entry.startswith("override:force:"):
        field_name = entry.removeprefix("override:force:").strip()
        mapped.append(
            {
                "from": field_name,
                "to": field_name,
                "reason": "override_force",
                "source": "operator_override",
            }
        )
        return
    if entry.startswith("override:unset:"):
        field_name = entry.removeprefix("override:unset:").strip()
        dropped.append(
            {
                "field": field_name,
                "reason": "override_unset",
                "source": "operator_override",
            }
        )
        return
    if entry.startswith("override:encoding:"):
        encoding = entry.removeprefix("override:encoding:").strip()
        mapped.append(
            {
                "from": "encoding",
                "to": encoding,
                "reason": "override_encoding",
                "source": "operator_override",
            }
        )
        return
    if entry.startswith("stripped:"):
        rest = entry.removeprefix("stripped:").strip()
        field_name = rest.split("(", 1)[0].strip()
        dropped.append(
            {
                "field": field_name,
                "reason": "stripped",
                "source": "mcc_recovery",
            }
        )
        return
    if entry.startswith("forwarded:"):
        field_name = entry.removeprefix("forwarded:").strip()
        mapped.append(
            {
                "from": field_name,
                "to": field_name,
                "reason": "forwarded",
                "source": "mcc_adapter",
            }
        )
        return
    if entry.startswith("endpoint:") and "->" in entry:
        src, dst = entry.removeprefix("endpoint:").split("->", 1)
        mapped.append(
            {
                "from": src.strip(),
                "to": dst.strip(),
                "reason": "endpoint_recovery",
                "source": "recovery",
            }
        )
        return
    if entry.startswith("encoding:") and "->" in entry:
        src, dst = entry.removeprefix("encoding:").split("->", 1)
        mapped.append(
            {
                "from": src.strip(),
                "to": dst.strip(),
                "reason": "encoding_translation",
                "source": "mcc_adapter",
            }
        )
        return
    if "->" in entry:
        src, dst = entry.split("->", 1)
        reason = "adapted"
        if ":" in src and "(" not in src.split(":", 1)[0]:
            prefix, src = src.split(":", 1)
            reason = prefix.strip() or "adapted"
        mapped.append(
            {
                "from": src.strip(),
                "to": dst.strip(),
                "reason": reason,
                "source": "mcc_adapter",
            }
        )
        return
    mapped.append(
        {
            "from": entry,
            "to": entry,
            "reason": "adapted",
            "source": "mcc_adapter",
        }
    )


def build_adaptation_report(
    adaptations: Sequence[str] = (),
    not_forwarded: Sequence[str] = (),
    *,
    default_values: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
    base: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build the additive structured ``params.media.adaptation`` report.

    Returns ``None`` when there are no mapped/clamped/dropped/defaulted entries
    and no provenance, so clean pass-through rows stay byte-identical.
    """

    mapped: list[dict[str, Any]] = []
    clamped: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    defaulted: list[dict[str, Any]] = []
    merged_provenance: dict[str, Any] = {}

    if isinstance(base, Mapping):
        for bucket, target in (
            ("mapped", mapped),
            ("clamped", clamped),
            ("dropped", dropped),
            ("defaulted", defaulted),
        ):
            raw_items = base.get(bucket)
            if isinstance(raw_items, Sequence) and not isinstance(
                raw_items, str | bytes | bytearray
            ):
                target.extend(
                    dict(item) for item in raw_items if isinstance(item, Mapping)
                )
        raw_prov = base.get("provenance")
        if isinstance(raw_prov, Mapping):
            merged_provenance.update(
                {str(k): v for k, v in raw_prov.items() if v is not None}
            )

    seen_adaptations: set[str] = set()
    for raw_entry in adaptations:
        if not isinstance(raw_entry, str):
            continue
        entry = raw_entry.strip()
        if not entry or entry in seen_adaptations:
            continue
        seen_adaptations.add(entry)
        _parse_adaptation_entry(
            entry,
            mapped=mapped,
            clamped=clamped,
            dropped=dropped,
            defaulted=defaulted,
            default_values=default_values,
        )

    dropped_fields = {
        str(item.get("field")) for item in dropped if item.get("field") is not None
    }
    forwarded_fields = {
        str(item.get("from"))
        for item in mapped
        if item.get("reason") == "forwarded" and item.get("from") is not None
    }
    for raw_name in not_forwarded:
        if not isinstance(raw_name, str):
            continue
        field_name = raw_name.strip()
        if (
            not field_name
            or field_name in dropped_fields
            or field_name in forwarded_fields
        ):
            continue
        dropped_fields.add(field_name)
        dropped.append(
            {
                "field": field_name,
                "reason": "not_forwarded",
                "source": "mcc_adapter",
            }
        )

    def _dedupe(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for item in items:
            key = json.dumps(item, sort_keys=True, separators=(",", ":"))
            if key not in seen:
                seen.add(key)
                out.append(item)
        return out

    mapped = _dedupe(mapped)
    clamped = _dedupe(clamped)
    dropped = _dedupe(dropped)
    defaulted = _dedupe(defaulted)

    if isinstance(provenance, Mapping):
        merged_provenance.update(
            {str(k): v for k, v in provenance.items() if v is not None}
        )

    if (
        not mapped
        and not clamped
        and not dropped
        and not defaulted
        and not merged_provenance
    ):
        return None
    return {
        "mapped": mapped,
        "clamped": clamped,
        "dropped": dropped,
        "defaulted": defaulted,
        "provenance": merged_provenance,
    }

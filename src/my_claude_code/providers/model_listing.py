"""Provider model-list response parsing helpers."""

import json
import math
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

from loguru import logger

from my_claude_code.application.model_metadata import (
    DeclaredModalities,
    ModelDefaultParameters,
    ModelDefaultParameterValue,
    ModelReasoningCapability,
    ProviderModelDeclaration,
    ResponseSurface,
    declared_accepts_images,
    model_info_from_document,
)
from my_claude_code.application.model_metadata import (
    ProviderModelInfo as _ProviderModelInfo,
)
from my_claude_code.config.paths import config_dir_path
from my_claude_code.core.derived_cache import DerivedCache
from my_claude_code.core.model_ids import strip_model_id_tag
from my_claude_code.core.reasoning import EFFORT_BY_VALUE, ReasoningEffort

type ModelListScalar = str | bool
type RequiredPathValues = tuple[
    tuple[tuple[str, ...], tuple[ModelListScalar, ...]], ...
]


class ModelListResponseError(ValueError):
    """A provider model-list response cannot be parsed safely."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@dataclass(frozen=True, slots=True)
class SkippedModelRow:
    """One row of a provider's model list that could not be read (8.18.0).

    A partial probe is a success. Every check in the per-row loop is a
    statement about ONE row, so a row that fails one has said nothing about the
    other four hundred -- and before this release it discarded all of them,
    which on a fresh install with nothing cached meant the provider showed
    **zero** models and no capabilities at all.

    ``index`` is the row's position in the list as served, ``model_id`` the id
    it carried when it got that far (``None`` when the id itself is what could
    not be read), and ``reason`` the sentence the parser would have raised.
    """

    index: int
    model_id: str | None
    reason: str


@dataclass(frozen=True, slots=True)
class ModelListParse:
    """Every record a listing yielded, and every row it could not read.

    The parser's public answer, so a caller can say *"3 of 428 rows could not
    be read"* instead of silently showing 425. ``infos`` is exactly what the
    parser returned before this release; ``skipped`` is empty for every list
    that parsed cleanly, which is every list measured on the operator's own
    catalogue.
    """

    infos: frozenset[_ProviderModelInfo]
    skipped: tuple[SkippedModelRow, ...] = ()

    @property
    def complete(self) -> bool:
        """Whether every row of the list was read."""

        return not self.skipped


def model_list_parse(
    provider_name: str,
    infos: Iterable[_ProviderModelInfo],
    skipped: Sequence[SkippedModelRow],
    total: int,
) -> ModelListParse:
    """One parser's answer, with every row it could not read recorded and logged.

    Shared by all three listing parsers so the sentence an operator reads is
    the same whichever dialect produced it: the count, the provider, and the
    ids that were skipped. A list with nothing skipped logs nothing -- which is
    every list measured on the operator's own catalogue.
    """

    if skipped:
        logger.warning(
            "Provider model list: {} of {} rows could not be read and were"
            " skipped: provider={} ids={}",
            len(skipped),
            total,
            provider_name,
            [row.model_id for row in skipped][:20],
        )
    return ModelListParse(frozenset(infos), tuple(skipped))


def model_infos_from_ids(
    model_ids: Iterable[str], *, supports_thinking: bool | None = None
) -> frozenset[_ProviderModelInfo]:
    """Build unknown-capability model metadata from plain provider model ids."""
    return frozenset(
        _ProviderModelInfo(model_id=model_id, supports_thinking=supports_thinking)
        for model_id in model_ids
        if model_id.strip()
    )


def parse_openai_model_list(
    payload: Any,
    *,
    provider_name: str,
    collection_field: str | None = "data",
    id_field: str = "id",
    aliases_field: str | None = None,
    required_path_values: RequiredPathValues = (),
    required_null_field: str | None = None,
    required_sequence_items: tuple[tuple[str, str], ...] = (),
    exclude_missing_sequence_fields: bool = False,
    tags_field: str | None = None,
    thinking_tag: str = "reasoning",
    non_thinking_tag: str | None = None,
    thinking_boolean_path: tuple[str, ...] | None = None,
) -> ModelListParse:
    """Extract routable IDs from an OpenAI-compatible model-list response.

    A row that cannot be read is **skipped and recorded**, never raised: every
    check below is a statement about one row, and before 8.18.0 one bad row
    discarded the whole provider's list. On a fresh install with nothing cached
    that meant the provider contributed *zero* models and no capabilities at
    all, while a warm install kept the previous sweep's records and looked
    fine -- the most likely explanation for "it doesn't properly detect model
    capabilities" on a new machine.

    A provider whose list is **entirely** unreadable is still a failure: that
    is not a partial probe, it is a list nobody can read, and the caller must
    see it as one. The list-level checks (the payload not being a list at all)
    still raise for the same reason.
    """
    model_infos: dict[str, _ProviderModelInfo] = {}
    skipped: list[SkippedModelRow] = []
    item_location = collection_field or "root-array"
    items = model_list_items(
        payload,
        provider_name=provider_name,
        collection_field=collection_field,
    )
    # 7.85.0: whether this listing's own per-row date is a date at all, decided
    # once over the whole list (a stamp repeats on every row).
    date_field = listing_date_field(items)
    for index, item in enumerate(items):
        try:
            _read_one_row(
                item,
                index=index,
                model_infos=model_infos,
                provider_name=provider_name,
                item_location=item_location,
                id_field=id_field,
                aliases_field=aliases_field,
                required_path_values=required_path_values,
                required_null_field=required_null_field,
                required_sequence_items=required_sequence_items,
                exclude_missing_sequence_fields=exclude_missing_sequence_fields,
                tags_field=tags_field,
                thinking_tag=thinking_tag,
                non_thinking_tag=non_thinking_tag,
                thinking_boolean_path=thinking_boolean_path,
                date_field=date_field,
            )
        except ModelListResponseError as exc:
            skipped.append(
                SkippedModelRow(
                    index=index,
                    model_id=_row_id(item, id_field),
                    reason=exc.message,
                )
            )

    if not model_infos:
        if skipped:
            # Every row failed. That is not a partial probe: the list is
            # unreadable, and the caller must treat it as a failed sweep rather
            # than adopt an empty catalogue.
            raise _malformed(
                provider_name,
                f"none of {len(skipped)} {item_location} items could be read;"
                f" first: {skipped[0].reason}",
            )
        raise _malformed(provider_name, "response did not include any model ids")
    return model_list_parse(provider_name, model_infos.values(), skipped, len(items))


def extract_openai_model_infos(
    payload: Any,
    *,
    provider_name: str,
    collection_field: str | None = "data",
    id_field: str = "id",
    aliases_field: str | None = None,
    required_path_values: RequiredPathValues = (),
    required_null_field: str | None = None,
    required_sequence_items: tuple[tuple[str, str], ...] = (),
    exclude_missing_sequence_fields: bool = False,
    tags_field: str | None = None,
    thinking_tag: str = "reasoning",
    non_thinking_tag: str | None = None,
    thinking_boolean_path: tuple[str, ...] | None = None,
) -> frozenset[_ProviderModelInfo]:
    """The records an OpenAI-compatible model list yielded.

    The answer every caller has always got. Since 8.18.0 the rows that could
    not be read are skipped and reported rather than raised, and a caller that
    wants that report calls :func:`parse_openai_model_list` for the same walk
    with the skips beside the records; this keeps the one-value form so a
    reader that does not care about them is unchanged.
    """

    return parse_openai_model_list(
        payload,
        provider_name=provider_name,
        collection_field=collection_field,
        id_field=id_field,
        aliases_field=aliases_field,
        required_path_values=required_path_values,
        required_null_field=required_null_field,
        required_sequence_items=required_sequence_items,
        exclude_missing_sequence_fields=exclude_missing_sequence_fields,
        tags_field=tags_field,
        thinking_tag=thinking_tag,
        non_thinking_tag=non_thinking_tag,
        thinking_boolean_path=thinking_boolean_path,
    ).infos


def _row_id(item: Any, id_field: str) -> str | None:
    """The id a row carried, for a skip report; ``None`` when it had none."""

    value = _field(item, id_field)
    return value if isinstance(value, str) and value.strip() else None


def _read_one_row(
    item: Any,
    *,
    index: int,
    model_infos: dict[str, _ProviderModelInfo],
    provider_name: str,
    item_location: str,
    id_field: str,
    aliases_field: str | None,
    required_path_values: RequiredPathValues,
    required_null_field: str | None,
    required_sequence_items: tuple[tuple[str, str], ...],
    exclude_missing_sequence_fields: bool,
    tags_field: str | None,
    thinking_tag: str,
    non_thinking_tag: str | None,
    thinking_boolean_path: tuple[str, ...] | None,
    date_field: str | None,
) -> None:
    """Read one row into ``model_infos``, or raise :class:`ModelListResponseError`.

    Split out of the loop so the loop has exactly one place to catch: every
    ``raise _malformed`` in here is a statement about THIS row, and the caller
    turns each one into a recorded skip instead of a lost catalogue. ``index``
    is carried for the skip report only.
    """

    model_id = _field(item, id_field)
    if not isinstance(model_id, str) or not model_id.strip():
        raise _malformed(
            provider_name,
            f"expected every {item_location} item to include {id_field}",
        )
    included = True
    for path, allowed_values in required_path_values:
        path_value = _path(item, path)
        matching_types = tuple(
            allowed for allowed in allowed_values if type(path_value) is type(allowed)
        )
        if path_value is _MISSING or not matching_types:
            expected_types = "/".join(
                dict.fromkeys(_scalar_type_name(value) for value in allowed_values)
            )
            raise _malformed(
                provider_name,
                f"expected every {item_location} item to include "
                f"{'.'.join(path)} as {expected_types}",
            )
        if path_value not in matching_types:
            included = False

    if required_null_field is not None:
        if not _has_field(item, required_null_field):
            raise _malformed(
                provider_name,
                f"expected every {item_location} item to include {required_null_field}",
            )
        if _field(item, required_null_field) is not None:
            included = False

    missing_sequence_field = False
    for field_name, required_item in required_sequence_items:
        values = _field(item, field_name)
        if values is None and exclude_missing_sequence_fields:
            missing_sequence_field = True
            continue
        if not _is_sequence(values) or any(
            not isinstance(value, str) or not value.strip() for value in values
        ):
            raise _malformed(
                provider_name,
                f"expected every {item_location} item to include "
                f"{field_name} string array",
            )
        if required_item not in values:
            included = False

    if missing_sequence_field:
        return

    supports_thinking: bool | None = None
    if tags_field is not None:
        tags_value = _field(item, tags_field)
        if not _is_sequence(tags_value) or any(
            not isinstance(tag, str) or not tag.strip() for tag in tags_value
        ):
            raise _malformed(
                provider_name,
                f"expected every {item_location} item to include "
                f"{tags_field} string array",
            )
        tags = frozenset(tags_value)
        if thinking_tag in tags:
            supports_thinking = True
        elif non_thinking_tag is not None and non_thinking_tag in tags:
            supports_thinking = False

    if thinking_boolean_path is not None:
        capability = _path(item, thinking_boolean_path)
        if capability is not _MISSING:
            if not isinstance(capability, bool):
                raise _malformed(
                    provider_name,
                    f"expected {'.'.join(thinking_boolean_path)} to be boolean",
                )
            supports_thinking = capability

    if not included:
        return

    # The alias list is read BEFORE anything is written, so a malformed one
    # costs this row and only this row: a half-written row would be counted
    # both as kept and as skipped, and the skip report would then overstate
    # what was lost.
    aliases: tuple[str, ...] = ()
    if aliases_field is not None:
        listed = _field(item, aliases_field)
        if not _is_sequence(listed):
            raise _malformed(
                provider_name,
                f"expected every {item_location} item to include {aliases_field} array",
            )
        for alias in listed:
            if not isinstance(alias, str) or not alias.strip():
                raise _malformed(
                    provider_name,
                    f"expected every {aliases_field} item to be a model id",
                )
        aliases = tuple(listed)

    declared = declared_from_row(item, listing_date=date_field)
    supported_parameters = published_parameters_from_row(item)
    # 7.86.0: the row itself, verbatim, for the "Everything known" view.
    published_row = published_row_text(item)
    model_infos.setdefault(
        model_id,
        record_with_declared(
            _ProviderModelInfo(
                model_id=model_id,
                supports_thinking=supports_thinking,
                supported_parameters=supported_parameters,
                declared=declared,
                published_row=published_row,
            )
        ),
    )
    for alias in aliases:
        # An alias is the same row under another name, so it states what its
        # row states.
        model_infos.setdefault(
            alias,
            record_with_declared(
                _ProviderModelInfo(
                    model_id=alias,
                    supports_thinking=supports_thinking,
                    supported_parameters=supported_parameters,
                    declared=declared,
                    published_row=published_row,
                )
            ),
        )


def extract_tool_capable_model_infos(
    payload: Any, *, provider_name: str
) -> frozenset[_ProviderModelInfo]:
    """Extract tool-capable models with ``supported_parameters`` metadata."""
    data = model_list_items(payload, provider_name=provider_name)

    model_infos: set[_ProviderModelInfo] = set()
    for item in data:
        model_id = _field(item, "id")
        if not isinstance(model_id, str) or not model_id.strip():
            raise _malformed(provider_name, "expected every data item to include id")

        supported_parameters = _field(item, "supported_parameters")
        if not _is_sequence(supported_parameters):
            continue
        supported_parameter_names = {
            param for param in supported_parameters if isinstance(param, str)
        }
        if supported_parameter_names.isdisjoint({"tools", "tool_choice"}):
            continue
        model_infos.add(
            _openrouter_dialect_model_info(
                item,
                model_id=model_id,
                supported_parameter_names=supported_parameter_names,
                read_vision=False,
                published_row=published_row_text(item),
            )
        )

    return frozenset(model_infos)


def model_list_items(
    payload: Any,
    *,
    provider_name: str,
    collection_field: str | None = "data",
) -> tuple[Any, ...]:
    """Return a validated OpenAI-shaped model-list data array."""
    data = payload if collection_field is None else _field(payload, collection_field)
    if not _is_sequence(data):
        location = (
            "root array"
            if collection_field is None
            else (f"top-level {collection_field} array")
        )
        raise _malformed(
            provider_name,
            f"expected {location}",
        )
    return tuple(data)


def validate_model_list_page(
    payload: Any,
    *,
    provider_name: str,
    expected_page: int,
    current_page_path: tuple[str, ...],
    total_pages_path: tuple[str, ...],
    max_pages: int,
    expected_total_pages: int | None = None,
) -> int:
    """Validate numbered pagination metadata and return the total page count."""
    current_page = _path(payload, current_page_path)
    if type(current_page) is not int:
        raise _malformed(
            provider_name,
            f"expected {'.'.join(current_page_path)} to be an integer",
        )
    if current_page != expected_page:
        raise _malformed(
            provider_name,
            f"expected {'.'.join(current_page_path)} to be {expected_page}",
        )

    total_pages = _path(payload, total_pages_path)
    if type(total_pages) is not int:
        raise _malformed(
            provider_name,
            f"expected {'.'.join(total_pages_path)} to be an integer",
        )
    if total_pages < 1 or total_pages > max_pages:
        raise _malformed(
            provider_name,
            f"expected {'.'.join(total_pages_path)} between 1 and {max_pages}",
        )
    if expected_total_pages is not None and total_pages != expected_total_pages:
        raise _malformed(
            provider_name,
            f"expected {'.'.join(total_pages_path)} to remain {expected_total_pages}",
        )
    return total_pages


def merge_model_list_pages(
    payloads: Iterable[Any],
    *,
    provider_name: str,
    collection_field: str | None,
) -> tuple[Any, ...] | dict[str, tuple[Any, ...]]:
    """Combine complete model-list pages before strict record parsing."""
    merged: list[Any] = []
    for payload in payloads:
        merged.extend(
            model_list_items(
                payload,
                provider_name=provider_name,
                collection_field=collection_field,
            )
        )

    items = tuple(merged)
    if collection_field is None:
        return items
    return {collection_field: items}


def extract_openai_model_ids(payload: Any, *, provider_name: str) -> frozenset[str]:
    """Extract model ids from an OpenAI-compatible ``/models`` response."""
    data = _field(payload, "data")
    if not _is_sequence(data):
        raise _malformed(provider_name, "expected top-level data array")

    model_ids: set[str] = set()
    for item in data:
        model_id = _field(item, "id")
        if not isinstance(model_id, str) or not model_id.strip():
            raise _malformed(provider_name, "expected every data item to include id")
        model_ids.add(model_id)

    if not model_ids:
        raise _malformed(provider_name, "response did not include any model ids")
    return frozenset(model_ids)


def extract_openrouter_tool_model_ids(
    payload: Any, *, provider_name: str
) -> frozenset[str]:
    """Extract OpenRouter model ids that advertise tool-use support."""
    return frozenset(
        info.model_id
        for info in extract_openrouter_tool_model_infos(
            payload, provider_name=provider_name
        )
    )


def extract_openrouter_tool_model_infos(
    payload: Any, *, provider_name: str
) -> frozenset[_ProviderModelInfo]:
    """Extract OpenRouter tool-capable model ids with thinking capability metadata."""
    data = _field(payload, "data")
    if not _is_sequence(data):
        raise _malformed(provider_name, "expected top-level data array")

    model_infos: set[_ProviderModelInfo] = set()
    for item in data:
        model_id = _field(item, "id")
        if not isinstance(model_id, str) or not model_id.strip():
            raise _malformed(provider_name, "expected every data item to include id")

        supported_parameters = _field(item, "supported_parameters")
        if not _is_sequence(supported_parameters):
            continue
        supported_parameter_names = {
            param for param in supported_parameters if isinstance(param, str)
        }
        if supported_parameter_names.isdisjoint({"tools", "tool_choice"}):
            continue
        model_infos.add(
            _openrouter_dialect_model_info(
                item,
                model_id=model_id,
                supported_parameter_names=supported_parameter_names,
                read_vision=True,
                published_row=published_row_text(item),
            )
        )

    return frozenset(model_infos)


def extract_openrouter_model_infos(
    payload: Any, *, provider_name: str
) -> frozenset[_ProviderModelInfo]:
    """Extract all OpenRouter-dialect model records, including non-tool and media models."""
    data = _field(payload, "data")
    if not _is_sequence(data):
        raise _malformed(provider_name, "expected top-level data array")

    model_infos: set[_ProviderModelInfo] = set()
    for item in data:
        model_id = _field(item, "id")
        if not isinstance(model_id, str) or not model_id.strip():
            raise _malformed(provider_name, "expected every data item to include id")

        supported_parameters = _field(item, "supported_parameters")
        supported_parameter_names = (
            {param for param in supported_parameters if isinstance(param, str)}
            if _is_sequence(supported_parameters)
            else None
        )
        model_infos.add(
            _openrouter_dialect_model_info(
                item,
                model_id=model_id,
                supported_parameter_names=supported_parameter_names,
                read_vision=True,
                published_row=published_row_text(item),
            )
        )

    return frozenset(model_infos)


def published_row_text(item: Any) -> str | None:
    """One provider list row, verbatim, as compact JSON text (7.86.0).

    What the "Everything known" view shows as the provider's own statement --
    every field the row publishes, the ones no typed field keeps included.
    Kept as text rather than as the parsed object: immutable, about a fifth of
    the memory, and already what the sidecar store writes. A row the list
    client handed over as an SDK object (the ``openai`` client's ``Model``)
    is dumped with the keys it was given, extra ones included. Never raises:
    a row that cannot be written as JSON is ``None`` -- the record keeps
    everything else it read from it -- because a display copy is not worth
    one failed discovery.
    """

    try:
        row = item
        if not isinstance(row, Mapping):
            dump = getattr(row, "model_dump", None)
            if not callable(dump):
                return None
            row = dump(mode="json", by_alias=True, exclude_unset=True)
        if not isinstance(row, Mapping):
            return None
        return json.dumps(row, ensure_ascii=False, separators=(",", ":"), default=str)
    except Exception:
        return None


def openrouter_row_model_info(item: Any) -> _ProviderModelInfo | None:
    """One OpenRouter-dialect row, read exactly as the provider reads its own (7.84.0).

    The same record :func:`extract_openrouter_tool_model_infos` builds for a
    row, minus its tool-capable filter: OpenRouter's live list as a ladder rung
    describes every model it serves, and a model that takes no tools is still
    a model whose modalities, window and prices it states. ``None`` for a row
    with no usable id, and for a row this cannot read at all -- never raises,
    because one odd row in a 665-row list is not worth losing the other 664.
    A row that publishes no ``supported_parameters`` list is read with an
    empty one, so its record's thinking flag is ``False``; a caller that must
    not read that silence as "no" checks :func:`published_parameters_from_row`.
    """

    try:
        model_id = _field(item, "id")
        if not isinstance(model_id, str) or not model_id.strip():
            return None
        supported = _field(item, "supported_parameters")
        names = (
            {value for value in supported if isinstance(value, str)}
            if _is_sequence(supported)
            else set()
        )
        return _openrouter_dialect_model_info(
            item,
            model_id=model_id,
            supported_parameter_names=names,
            read_vision=True,
        )
    except Exception:
        return None


def listed_price_per_million(value: Any) -> float | None:
    """One OpenRouter-dialect listed price in USD per million tokens (7.84.0).

    The unit rule every listed price on the record already follows (a decimal
    STRING is USD per token, a JSON number is USD per million), for the rates
    the record has no field for -- ``pricing.input_cache_read``,
    ``input_cache_write``, ``internal_reasoning``. Never raises; a negative or
    unreadable value states nothing and ``0`` is a stated free price.
    """

    try:
        return _price(value, "by_type")
    except Exception:
        return None


# The OpenRouter dialect publishes "none" inside ``reasoning.supported_efforts``
# alongside real effort levels. It is not an effort level -- it is the gateway
# saying reasoning can be switched off -- so it is deliberately never mapped
# onto a ``ReasoningEffort`` member: there is none, and inventing one would
# make "think as little as possible" and "do not think at all" the same
# request. It is read as a toggle signal instead; see ``_openrouter_reasoning``.
_REASONING_OFF_EFFORT = "none"


def _openrouter_dialect_model_info(
    item: Any,
    *,
    model_id: str,
    supported_parameter_names: set[str] | None,
    read_vision: bool,
    published_row: str | None = None,
) -> _ProviderModelInfo:
    """Build one model record from an OpenRouter-dialect ``/models`` entry.

    Every field a gateway does not publish stays ``None``. A thin payload that
    carries only ``context_length`` therefore yields ``None`` -- unknown -- for
    the rest, never ``False``.

    The dialect's own readings below are byte-identical to every release before
    7.83.0. What they leave unset -- today the two listed prices, which this
    dialect publishes as ``pricing.prompt``/``pricing.completion`` -- is filled
    from the generic reader's statement of the same row.

    ``published_row`` is the row's own verbatim text (7.86.0), passed by the
    two provider parsers; OpenRouter's live list as a rung keeps its rows in
    its own stored file and passes none.
    """
    top_provider = _field(item, "top_provider")
    supports_thinking = (
        ("reasoning" in supported_parameter_names)
        if supported_parameter_names is not None
        else None
    )
    record = _ProviderModelInfo(
        model_id=model_id,
        supports_thinking=supports_thinking,
        supports_vision=_openrouter_accepts_images(item) if read_vision else None,
        # ``top_provider.context_length`` is the routed deployment's own window
        # and is the more specific of the two; the top-level value is the
        # model's nominal one. Prefer the specific, fall back to the nominal.
        context_length=(
            _positive_int_or_none(_field(top_provider, "context_length"))
            or _positive_int_or_none(_field(item, "context_length"))
        ),
        max_output_tokens=_positive_int_or_none(
            _field(top_provider, "max_completion_tokens")
        ),
        supported_parameters=(
            frozenset(supported_parameter_names)
            if supported_parameter_names is not None
            else None
        ),
        default_parameters=_default_parameters(_field(item, "default_parameters")),
        reasoning_capability=_openrouter_reasoning(
            _field(item, "reasoning"),
            supports_thinking=supports_thinking,
            supported_parameter_names=supported_parameter_names,
        ),
        # No ``listing_date``: this dialect's ``created`` is the day OpenRouter
        # listed the model -- Nous Portal and Kilo copy OpenRouter's value --
        # never the day it was published (7.85.0).
        declared=declared_from_row(item),
        published_row=published_row,
    )
    return record_with_declared(record)


def _positive_int_or_none(value: Any) -> int | None:
    """Read a positive integer; anything else -- including 0 -- is unreported.

    A limit of zero is never a real limit. Upstream feeds publish it for models
    the field does not apply to, so it must read as absent rather than as a
    ceiling that would forbid all output.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _default_parameters(value: Any) -> ModelDefaultParameters | None:
    """Read a gateway's declared per-model default parameters.

    ``None`` when the block is absent or not an object; an empty tuple when the
    gateway published an empty object, which is its statement that it pins
    nothing.
    """
    if not isinstance(value, Mapping):
        return None
    pinned: list[tuple[str, ModelDefaultParameterValue]] = []
    for name, pinned_value in value.items():
        if not isinstance(name, str) or not name.strip():
            continue
        if isinstance(pinned_value, bool | int | float | str):
            pinned.append((name, pinned_value))
    return tuple(sorted(pinned, key=lambda entry: entry[0]))


def _openrouter_reasoning(
    reasoning: Any,
    *,
    supports_thinking: bool | None,
    supported_parameter_names: set[str] | None = None,
) -> ModelReasoningCapability | None:
    """Map a gateway ``reasoning`` block onto the neutral capability record.

    A block that omits ``supported_efforts`` yields a capability whose
    ``supported_efforts`` is ``None`` (known model, unknown vocabulary), which
    stays distinct from a published-but-empty vocabulary.

    With no block at all, the gateway's own ``supported_parameters`` list is
    still a statement about this model and is read as one. It was parsed and
    stored already and only ever consulted for ``supports_thinking``, which is
    how ``nous_portal`` publishing ``reasoning_effort`` for ``tencent/hy3:free``
    and not for ``meituan/longcat-2.0:free`` -- one gateway, two dialects, per
    model -- went unnoticed by everything downstream. ``None`` comes back only
    when the gateway says nothing about reasoning at all.
    """
    if not isinstance(reasoning, Mapping):
        return _reasoning_from_supported_parameters(supported_parameter_names)
    mandatory = _bool_or_none(reasoning.get("mandatory"))
    raw_efforts = reasoning.get("supported_efforts")
    supported_efforts: frozenset[ReasoningEffort] | None = None
    supports_effort: bool | None = None
    can_switch_off: bool | None = None
    if _is_sequence(raw_efforts):
        published = {value for value in raw_efforts if isinstance(value, str)}
        supported_efforts = frozenset(
            EFFORT_BY_VALUE[value] for value in published if value in EFFORT_BY_VALUE
        )
        supports_effort = bool(supported_efforts)
        if _REASONING_OFF_EFFORT in published:
            can_switch_off = True
    # ``mandatory`` is the gateway's own statement about whether thinking can be
    # turned off, so it settles the toggle question in both directions; a
    # published "none" effort can only ever confirm it.
    if mandatory is not None and not can_switch_off:
        can_switch_off = not mandatory
    if (
        supports_effort is None
        and supported_parameter_names is not None
        and "reasoning_effort" in supported_parameter_names
    ):
        # The block is silent about an effort knob and the parameter list is
        # not. A published block wins every field it states; this one does not
        # state this field.
        supports_effort = True
    return ModelReasoningCapability(
        can_reason=supports_thinking,
        supports_effort_control=supports_effort,
        supports_toggle_control=can_switch_off,
        supports_budget_control=_bool_or_none(reasoning.get("supports_max_tokens")),
        supported_efforts=supported_efforts,
        mandatory=mandatory,
        default_enabled=_bool_or_none(reasoning.get("default_enabled")),
    )


def _reasoning_from_supported_parameters(
    names: set[str] | None,
) -> ModelReasoningCapability | None:
    """Read capability off a ``supported_parameters`` list with no block beside it.

    A field name is a weaker statement than a ``reasoning`` block and says
    nothing about a vocabulary, so only the flags it genuinely implies are set
    and ``supported_efforts`` stays unknown. ``can_reason`` is ``True`` rather
    than the plain ``"reasoning" in names``: a gateway that parses
    ``reasoning_effort`` is a gateway that reasons, and reporting ``False``
    there would suppress reasoning outright on exactly the models this is meant
    to enable.
    """
    if not names:
        return None
    lists_effort = "reasoning_effort" in names
    lists_reasoning = "reasoning" in names
    if not (lists_effort or lists_reasoning):
        return None
    return ModelReasoningCapability(
        can_reason=True,
        supports_effort_control=True if lists_effort else None,
        # OpenRouter's ``reasoning`` object carries both ``enabled`` and
        # ``max_tokens``, so listing it states two channels at once.
        supports_toggle_control=True if lists_reasoning else None,
        supports_budget_control=True if lists_reasoning else None,
    )


def _bool_or_none(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _openrouter_accepts_images(item: Any) -> bool | None:
    """Read image support from an OpenRouter-dialect ``architecture`` block.

    A gateway that omits the block entirely tells us nothing, so the answer is
    unknown rather than False — reporting False would divert requests away from
    a model that may well handle them.
    """
    architecture = _field(item, "architecture")
    if architecture is None:
        return None
    modalities = _field(architecture, "input_modalities")
    if not _is_sequence(modalities):
        return None
    return any(
        isinstance(modality, str) and modality.strip().lower() == "image"
        for modality in modalities
    )


#: Where a ``/models`` row states what a model accepts and produces, as pairs
#: of paths read together, first pair that states wins. Data, not branches:
#: the reader reads whatever shape a provider publishes and never asks which
#: provider it is.
#:
#: - ``architecture.input_modalities``/``output_modalities``: the OpenRouter
#:   dialect (OpenRouter, Nous Portal, Kilo);
#: - ``input_modalities``/``output_modalities``: Novita, chutes, zenmux, xAI;
#: - ``modalities.input``/``modalities.output``: Vercel's AI Gateway.
_MODALITY_PAIR_PATHS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("architecture", "input_modalities"), ("architecture", "output_modalities")),
    (("input_modalities",), ("output_modalities",)),
    (("modalities", "input"), ("modalities", "output")),
)
#: The OpenRouter dialect's one-string summary, ``"text+image->text"``. Read
#: only when no row path above states a list pair, because the lists are the
#: richer statement and the string is their abbreviation.
_MODALITY_SUMMARY_PATH: tuple[str, ...] = ("architecture", "modality")
_MODALITY_SUMMARY_ARROW = "->"
#: A provider's one-word model type: Novita ``model_type``, Vercel and
#: together ``type``, deepinfra ``reported_type``, LiteLLM ``mode``, and
#: HuggingFace-style ``task`` / ``pipeline_tag``. First that states wins.
_MODEL_TYPE_PATHS: tuple[tuple[str, ...], ...] = (
    ("model_type",),
    ("type",),
    ("reported_type",),
    ("mode",),
    ("task",),
    ("pipeline_tag",),
)
#: The endpoints a provider says serve a model: new-api's
#: ``supported_endpoint_types``, Command Code's and LiteLLM proxies'
#: ``supported_endpoints``, Novita's ``endpoints``. First that states wins.
_ENDPOINT_PATHS: tuple[tuple[str, ...], ...] = (
    ("supported_endpoint_types",),
    ("supported_endpoints",),
    ("endpoints",),
)
#: Gemini / Vertex generation method lists (``generateContent``,
#: ``embedContent``, ``predict``, ``predictLongRunning``).
_GENERATION_METHOD_PATHS: tuple[tuple[str, ...], ...] = (
    ("supportedGenerationMethods",),
    ("supported_generation_methods",),
)
#: Structured boolean capability flags on ``capabilities`` (Mistral) mapped
#: declaratively to endpoint / task words.
_CAPABILITY_ENDPOINT_FLAGS: tuple[tuple[str, str], ...] = (
    ("completion_chat", "chat"),
    ("audio_speech", "audio_speech"),
    ("audio_transcription", "audio_transcription"),
    ("audio_transcription_realtime", "realtime_transcription"),
    ("ocr", "ocr"),
    ("moderation", "moderation"),
    ("classification", "classification"),
    ("embedding", "embedding"),
)

# -- 7.83.0: the row's own numbers and flags, for fields the record carries --
#
# Each table is read in order and the first path that states a usable value
# wins, exactly as the three tables above. A value in a shape this cannot read
# -- a string where a number belongs, zero, a negative -- states nothing and
# the next path is tried, as a ``None`` rung defers on the ladder.

#: The routed deployment's own context window. ``top_provider.context_length``
#: first because the OpenRouter dialect's parser already prefers it to the
#: nominal top-level value, so the two can never disagree about one row.
#:
#: - ``top_provider.context_length``, ``context_length``: the OpenRouter
#:   dialect (OpenRouter, Nous Portal, Kilo); Command Code;
#: - ``context_window``: HyperCharm, Vercel's AI Gateway, Groq;
#: - ``context_size``: Novita;
#: - ``max_context_length``: Mistral (its documented field; no keyless copy);
#: - ``limit.context``: OpenCode Zen / Go, Kimi Coding;
#: - ``input_token_limit``: InferHub.
_CONTEXT_LENGTH_PATHS: tuple[tuple[str, ...], ...] = (
    ("top_provider", "context_length"),
    ("context_length",),
    ("context_window",),
    ("context_size",),
    ("max_context_length",),
    ("limit", "context"),
    ("input_token_limit",),
)
#: The deployment's own ceiling on generated tokens.
#:
#: - ``top_provider.max_completion_tokens``: the OpenRouter dialect;
#: - ``max_output_tokens``: Novita, HyperCharm;
#: - ``max_completion_tokens``: Groq;
#: - ``max_tokens``: Vercel's AI Gateway, which publishes it beside
#:   ``context_window`` as the generation limit;
#: - ``limit.output``: OpenCode Zen / Go.
_OUTPUT_LIMIT_PATHS: tuple[tuple[str, ...], ...] = (
    ("top_provider", "max_completion_tokens"),
    ("max_output_tokens",),
    ("max_completion_tokens",),
    ("max_tokens",),
    ("limit", "output"),
)

#: How a price path's value is denominated.
#:
#: ``"by_type"`` follows the two conventions the lists actually use under the
#: same names: a decimal written as a STRING is USD per token (OpenRouter's
#: published convention, which Nous Portal, Kilo and Vercel's AI Gateway copy:
#: ``"0.0000027"``), and one written as a JSON NUMBER is USD per million tokens
#: (HyperCharm: ``1.31``). ``"per_million"`` is a path whose own name says so,
#: whatever the type (Novita's ``price_per_m_decimal``: ``"0.15"``).
type PriceUnit = Literal["by_type", "per_million"]

#: Where a row lists its price per uncached input token, and per output token:
#: (input path, output path, unit). Each half is read on its own, first path
#: that states wins, because the record holds two separate prices and the
#: ladder fills each one separately.
#:
#: - ``pricing.prompt``/``completion``: the OpenRouter dialect (strings);
#: - ``pricing.prompt.price_per_m_decimal``: Novita, whose ``pricing.prompt``
#:   is an object rather than a value (the integer ``input_token_price_per_m``
#:   beside it is in ten-thousandths of a dollar and reads ``0`` on the rows that
#:   carry no ``pricing`` object at all -- two of them billed by tier -- so it is
#:   deliberately not read: that ``0`` is not a free price);
#: - ``pricing.input``/``output``: HyperCharm (numbers), Vercel (strings);
#: - ``pricing.input_per_m``/``output_per_m``: already USD per million;
#: - ``pricing.official_in``/``official_out``: InferHub (already USD per million).
_PRICE_PATHS: tuple[tuple[tuple[str, ...], tuple[str, ...], PriceUnit], ...] = (
    (("pricing", "prompt"), ("pricing", "completion"), "by_type"),
    (
        ("pricing", "prompt", "price_per_m_decimal"),
        ("pricing", "completion", "price_per_m_decimal"),
        "per_million",
    ),
    (("pricing", "input"), ("pricing", "output"), "by_type"),
    (("pricing", "input_per_m"), ("pricing", "output_per_m"), "per_million"),
    (("pricing", "official_in"), ("pricing", "official_out"), "per_million"),
)
_PER_MILLION = Decimal(1_000_000)

#: Lists of capability words a row may publish: Novita ``features``
#: (``function-calling``, ``reasoning``, ``structured-outputs``), chutes
#: ``supported_features`` (``tools``, ``reasoning``), Vercel and deepinfra
#: ``tags`` (``tool-use``, ``reasoning``; deepinfra also ``non-reasoning``).
_CAPABILITY_WORD_PATHS: tuple[tuple[str, ...], ...] = (
    ("features",),
    ("supported_features",),
    ("tags",),
)
#: Words that state the model reasons, and the one word that states it does
#: not. A word list states nothing by leaving a word out: tag lists are not
#: exhaustive, and reading an absence as "no" would suppress reasoning on a
#: model whose provider simply did not tag it.
_REASONING_WORDS = frozenset({"reasoning"})
_NON_REASONING_WORDS = frozenset({"non-reasoning"})
#: Words that state the model takes tool calls.
_TOOL_CALL_WORDS = frozenset(
    {
        "function-calling",
        "function_calling",
        "tool-use",
        "tool_use",
        "tool-calling",
        "tool_calling",
        "tools",
    }
)
#: Explicit booleans, which state either answer: featherless
#: ``capabilities.reasoning`` (the path its profile already reads), Mistral
#: ``capabilities.function_calling``, OpenCode nested
#: ``capabilities.{reasoning,tools}.supported``, Kimi ``think_efforts.support``
#: / ``supports_image_in``, NVIDIA NIM top-level ``supports_thinking`` /
#: ``supports_tools``, Gemini native ``thinking``.
_REASONING_BOOLEAN_PATHS: tuple[tuple[str, ...], ...] = (
    ("capabilities", "reasoning"),
    ("capabilities", "reasoning", "supported"),
    ("supports_thinking",),
    ("think_efforts", "support"),
    ("thinking",),
)
_TOOL_CALL_BOOLEAN_PATHS: tuple[tuple[str, ...], ...] = (
    ("capabilities", "function_calling"),
    ("capabilities", "tools", "supported"),
    ("supports_tools",),
)
_VISION_BOOLEAN_PATHS: tuple[tuple[str, ...], ...] = (
    ("capabilities", "vision"),
    ("vision",),
    ("supports_image_in",),
)
#: A ``reasoning`` object states the model reasons only when it lists an
#: effort level or makes thinking mandatory: OpenRouter publishes
#: ``{"mandatory": false}`` alone for models that do not reason at all.
#: ``effort_levels``: HyperCharm; ``supported_efforts``: the OpenRouter dialect.
_REASONING_EFFORT_LIST_FIELDS: tuple[str, ...] = ("effort_levels", "supported_efforts")
#: Request parameters whose presence in a row's ``supported_parameters`` means
#: the gateway parses a reasoning control -- the same two names
#: ``_reasoning_from_supported_parameters`` reads for the OpenRouter dialect.
_REASONING_PARAMETERS = frozenset({"reasoning", "reasoning_effort"})
#: Broader control-parameter set used strictly to detect contradictions against
#: a negative capability boolean (R-02).
_CONFLICT_REASONING_PARAMETERS = _REASONING_PARAMETERS | {"include_reasoning"}

# -- 7.85.0: what the row says beside its numbers, for the Models page only --
#
# Same reading rule as every table above: first path that states a usable
# value wins; a value in a shape this cannot read states nothing.

#: The day the row says the model is retired from this list: the OpenRouter
#: dialect's ``expiration_date`` (``"2026-10-09"``; OpenRouter, Nous Portal,
#: Kilo), Vercel's ``deprecated_at`` (an epoch in milliseconds), and Mistral's
#: ``deprecation`` (an RFC 3339 timestamp).
_RETIREMENT_PATHS: tuple[tuple[str, ...], ...] = (
    ("expiration_date",),
    ("deprecated_at",),
    ("deprecation",),
)
#: The row's own training-data cutoff: the OpenRouter dialect's
#: ``knowledge_cutoff`` (``"2025-03-31"``), Vercel's ``knowledge`` (``"2025-04"``).
_KNOWLEDGE_CUTOFF_PATHS: tuple[tuple[str, ...], ...] = (
    ("knowledge_cutoff",),
    ("knowledge",),
)
#: The row's own description (OpenRouter dialect, Novita, Vercel, Cline).
_DESCRIPTION_PATHS: tuple[tuple[str, ...], ...] = (("description",),)
#: A date the row states about the model itself, whatever the rest of the list
#: says: Vercel's ``released`` (an epoch in seconds), Mistral's ``released_at``,
#: OpenCode's ``release_date``.
_RELEASE_DATE_PATHS: tuple[tuple[str, ...], ...] = (
    ("released",),
    ("released_at",),
    ("release_date",),
)
#: The list's own per-row date, read as the day the model was published only
#: where the listing's values are real dates (:func:`listing_date_field`):
#: ``created`` (OpenAI-shaped lists; an epoch in seconds) and ``created_at``
#: (Anthropic's list; an RFC 3339 string).
LISTING_DATE_FIELDS: tuple[str, ...] = ("created", "created_at")
#: An epoch number at or above this is in milliseconds: as seconds it would be
#: past the year 5000. Vercel writes ``deprecated_at`` in milliseconds and
#: ``released`` in seconds, beside each other on the same row.
_MILLISECOND_EPOCH_FLOOR = 100_000_000_000
#: A date string at the epoch is the "unknown" placeholder Anthropic documents
#: for ``created_at``, the string twin of a ``0``.
_EPOCH_DAY = "1970-01-01"


def listing_date_field(items: Iterable[Any]) -> str | None:
    """Which per-row date field of a whole listing states real dates, if any (7.85.0).

    A list whose every row carries the same ``created`` is stamping when it was
    served -- NVIDIA NIM, OpenCode Zen and Go, Command Code and Vercel's AI
    Gateway all do -- and ``0`` (HyperCharm, five Kilo routers) states nothing.
    So the rule is data, decided over the listing rather than per provider:
    the first of :data:`LISTING_DATE_FIELDS` whose stated values across the
    rows are not one constant. ``None`` when none qualifies, including a list
    of one row, where a constant and a date cannot be told apart. Never raises.
    """

    try:
        rows = tuple(items)
        for name in LISTING_DATE_FIELDS:
            stated: set[str | int | float] = set()
            for row in rows:
                value = _field(row, name)
                if _date_text(value) is not None:
                    stated.add(value)
            if len(stated) > 1:
                return name
    except Exception:
        return None
    return None


def _date_text(value: Any) -> str | None:
    """A published date as text: an epoch number as ``YYYY-MM-DD`` (UTC), a
    string verbatim (trimmed). ``0``, a negative, an epoch-day placeholder or
    anything else states nothing."""

    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        if not math.isfinite(value) or value <= 0:
            return None
        seconds = value / 1000 if value >= _MILLISECOND_EPOCH_FLOOR else value
        try:
            return datetime.fromtimestamp(seconds, UTC).date().isoformat()
        except OverflowError, OSError, ValueError:
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.startswith(_EPOCH_DAY):
            return None
        return text
    return None


def _text(value: Any) -> str | None:
    """A published string, trimmed; empty or not a string states nothing."""

    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _published_at(item: Any, listing_date: str | None) -> str | None:
    released = _first_stated(item, _RELEASE_DATE_PATHS, _date_text)
    if released is not None or listing_date is None:
        return released
    return _date_text(_field(item, listing_date))


def declared_from_row(
    item: Any, *, listing_date: str | None = None
) -> ProviderModelDeclaration | None:
    """What one ``/models`` row says the model is, or ``None`` if it says nothing.

    Never raises. Every path here is optional -- no profile requires it and no
    parser has ever read it -- so a row that publishes one of them in a shape
    this cannot read has simply not stated it, and discovery goes on exactly
    as it did before this reader existed. A malformed path defers to the next
    path that states the same thing, as a ``None`` rung defers on the ladder.

    The words are kept as published: lower-cased, de-duplicated, sorted, and
    otherwise untouched. Mapping them onto kinds is the job of whoever reads
    them, never of the parser that recorded them.

    Since 7.83.0 the same row's own numbers and flags are read too -- context
    window, output limit, the two listed prices (converted to the record's
    USD per million), reasoning and tool-call support -- under the same
    never-raise rule. :func:`record_with_declared` is what puts them on the
    record at the provider rung.

    Since 7.85.0 four display facts too: the day the model was published, the
    day this list retires it, its knowledge cutoff and its description. They
    fill no record field. ``listing_date`` names the listing's own per-row
    date field when :func:`listing_date_field` found that the whole list
    states real dates in it; ``None`` -- every OpenRouter-dialect list, whose
    ``created`` is the day OpenRouter listed the model -- reads no such date.
    """

    try:
        published_at = _published_at(item, listing_date)
        retires_at = _first_stated(item, _RETIREMENT_PATHS, _date_text)
        knowledge_cutoff = _first_stated(item, _KNOWLEDGE_CUTOFF_PATHS, _text)
        description = _first_stated(item, _DESCRIPTION_PATHS, _text)
        modalities = _declared_modalities(item)
        model_type = _first_stated(item, _MODEL_TYPE_PATHS, _word)
        endpoints = _declared_endpoints(item)
        context_length = _first_stated(
            item, _CONTEXT_LENGTH_PATHS, _positive_int_or_none
        )
        max_output_tokens = _first_stated(
            item, _OUTPUT_LIMIT_PATHS, _positive_int_or_none
        )
        input_price = _listed_price(item, input_half=True)
        output_price = _listed_price(item, input_half=False)
        reasoning = _declared_reasoning(item)
        tool_calls = _declared_tool_calls(item)
        vision = _first_stated(item, _VISION_BOOLEAN_PATHS, _boolean)
    except Exception:
        # Belt and braces for a payload object whose attribute access itself
        # misbehaves: an optional field is never worth a failed sweep.
        return None
    declaration = ProviderModelDeclaration(
        modalities=modalities,
        model_type=model_type,
        endpoints=endpoints,
        context_length=context_length,
        max_output_tokens=max_output_tokens,
        input_price=input_price,
        output_price=output_price,
        reasoning=reasoning,
        tool_calls=tool_calls,
        vision=vision,
        published_at=published_at,
        retires_at=retires_at,
        knowledge_cutoff=knowledge_cutoff,
        description=description,
    )
    if declaration == _NOTHING_DECLARED:
        return None
    return declaration


#: A row that stated nothing the reader keeps; such a row records ``None``.
_NOTHING_DECLARED = ProviderModelDeclaration()


def record_with_declared(info: _ProviderModelInfo) -> _ProviderModelInfo:
    """The provider rung, completed from what the record's own row stated (7.83.0).

    Each listing parser reads its dialect's own fields first and leaves this to
    fill only what that left unset (``None``): the row's context window,
    output limit and two listed prices into the fields of the same name, its
    reasoning statement into ``supports_thinking``, and (8.18.0) its own
    modality pair into ``supports_vision``. Nothing a parser set is replaced --
    an OpenRouter-dialect row's thinking flag stays the one its
    ``supported_parameters`` list states, and its vision flag stays the one
    ``architecture.input_modalities`` states -- and a row that states nothing
    returns the record unchanged, the very same object.

    This is what makes a provider's own number rung 1 of the ladder: every
    lookup reads these record fields before it consults models.dev, and the
    discovery-time models.dev fill only ever writes a field still ``None``.

    8.18.0 fills vision here for the reason the other five fields are filled
    here: ``supports_vision`` was the one field of the ladder whose top rung
    was never connected, so a provider that published
    ``input_modalities: ["text", "image"]`` was answered by models.dev's own
    bucket instead -- and the Models page printed "accepts: text, image" beside
    "reads images: no" for the same model. The fold is **fill, never replace**,
    which is also what keeps it safe: it runs inside the parser on a freshly
    built record, where ``supports_vision`` is ``None`` for every
    provider-listing parser, and ``enrich_model_infos`` runs afterwards and
    only ever writes a field still ``None``.

    Two refactorings would silently undo that and must not be made: moving this
    call to run *after* ``enrich_model_infos``, and making any parser set
    ``supports_vision`` before the fold.
    """

    declared = info.declared
    if declared is None:
        return info
    filled = replace(
        info,
        supports_thinking=_first_known(info.supports_thinking, declared.reasoning),
        context_length=_first_known(info.context_length, declared.context_length),
        input_price=_first_known(info.input_price, declared.input_price),
        output_price=_first_known(info.output_price, declared.output_price),
        max_output_tokens=_first_known(
            info.max_output_tokens, declared.max_output_tokens
        ),
        supports_vision=_first_known(
            _first_known(info.supports_vision, declared_accepts_images(declared)),
            declared.vision,
        ),
    )
    return info if filled == info else filled


def _first_known[T](own: T | None, declared: T | None) -> T | None:
    return declared if own is None else own


def published_parameters_from_row(item: Any) -> frozenset[str] | None:
    """A row's own ``supported_parameters`` list, or ``None`` (7.83.0).

    The OpenRouter dialect has always kept this list; a generic row that
    publishes the same field (Vercel's AI Gateway does, on 276 of 412 rows)
    now keeps it too, read exactly as the dialect reads it: every string entry,
    others skipped. ``None`` when the row has no list -- never an empty set,
    which would claim the gateway parses nothing. Never raises.
    """

    try:
        values = _field(item, "supported_parameters")
        if not _is_sequence(values):
            return None
        return frozenset(value for value in values if isinstance(value, str))
    except Exception:
        return None


def _listed_price(item: Any, *, input_half: bool) -> float | None:
    for input_path, output_path, unit in _PRICE_PATHS:
        price = _price(
            _stated_path(item, input_path if input_half else output_path), unit
        )
        if price is not None:
            return price
    return None


def _price(value: Any, unit: PriceUnit) -> float | None:
    """One listed price in USD per million tokens, or ``None``.

    Negative values state nothing (Kilo lists ``"-1"`` for a router whose
    price depends on the model it picks); zero is a stated free price. A
    string is converted through :class:`~decimal.Decimal` so ``"0.0000027"``
    becomes exactly ``2.7``, not ``2.6999999999999997``.
    """

    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        try:
            amount = Decimal(value.strip())
        except InvalidOperation:
            return None
        if not amount.is_finite() or amount < 0:
            return None
        if unit == "by_type":
            amount *= _PER_MILLION
        return _finite(float(amount))
    if isinstance(value, int | float):
        amount = Decimal(value)
        if not amount.is_finite() or amount < 0:
            return None
        return _finite(float(value))
    return None


def _finite(price: float) -> float | None:
    """A price too large to be a float (``"1e999"``) states nothing."""

    return price if math.isfinite(price) else None


def _has_non_empty_think_efforts(item: Any) -> bool:
    think_efforts = _field(item, "think_efforts")
    if not isinstance(think_efforts, Mapping):
        return False
    valid_efforts = think_efforts.get("valid_efforts")
    return _is_sequence(valid_efforts) and len(valid_efforts) > 0


def _declared_reasoning(item: Any) -> bool | None:
    has_reasoning_object = _reasoning_object_reasons(_field(item, "reasoning"))
    options = _field(item, "reasoning_options")
    has_reasoning_options = _is_sequence(options) and len(options) > 0
    parameters = published_parameters_from_row(item)
    has_reasoning_parameters = bool(
        parameters is not None and parameters & _REASONING_PARAMETERS
    )
    has_positive_control = (
        has_reasoning_object
        or has_reasoning_options
        or has_reasoning_parameters
        or _has_non_empty_think_efforts(item)
        or bool(parameters is not None and parameters & _CONFLICT_REASONING_PARAMETERS)
    )
    stated = _first_stated(item, _REASONING_BOOLEAN_PATHS, _boolean)
    if stated is not None:
        if stated is False and has_positive_control:
            # Contradictory negative flag alongside an explicit positive
            # reasoning control: treat as unknown (None) so downstream gating
            # never suppresses requested reasoning (R-02).
            return None
        return stated
    words = _capability_words(item)
    if words is not None:
        if words & _NON_REASONING_WORDS:
            return None if has_positive_control else False
        if words & _REASONING_WORDS:
            return True
    if has_reasoning_object:
        return True
    if has_reasoning_options:
        # Vercel's ``reasoning_options``: one entry per control the model takes.
        return True
    if has_reasoning_parameters:
        return True
    return None


def _declared_tool_calls(item: Any) -> bool | None:
    stated = _first_stated(item, _TOOL_CALL_BOOLEAN_PATHS, _boolean)
    if stated is not None:
        return stated
    words = _capability_words(item)
    if words is not None and words & _TOOL_CALL_WORDS:
        return True
    return None


def _generation_methods(value: Any) -> tuple[str, ...] | None:
    words = _words(value)
    if words is None:
        return None
    if "generatecontent" in words or "generateanswer" in words:
        filtered = tuple(
            word for word in words if word not in ("predict", "predictlongrunning")
        )
        return filtered or None
    return words


def _capability_endpoint_words(item: Any) -> tuple[str, ...] | None:
    caps = _field(item, "capabilities")
    if not isinstance(caps, Mapping):
        return None
    found: set[str] = set()
    for flag, word in _CAPABILITY_ENDPOINT_FLAGS:
        if caps.get(flag) is True:
            found.add(word)
    if caps.get("audio") is True and caps.get("completion_chat") is True:
        found.add("audio_transcription")
    if caps.get("completion_fim") is True and caps.get("completion_chat") is not True:
        found.add("fim")
    if caps.get("completion_chat") is False:
        found.add("non_chat")
    return tuple(sorted(found)) if found else None


def _declared_endpoints(item: Any) -> tuple[str, ...] | None:
    explicit = _first_stated(item, _ENDPOINT_PATHS, _words)
    if explicit is None:
        explicit = _first_stated(item, _GENERATION_METHOD_PATHS, _generation_methods)
    capability = _capability_endpoint_words(item)
    if explicit is None and capability is None:
        return None
    combined = set(explicit or ()) | set(capability or ())
    return tuple(sorted(combined)) if combined else None


def _capability_words(item: Any) -> frozenset[str] | None:
    """Every capability word the row publishes, across all its word lists."""

    found: set[str] = set()
    stated = False
    for path in _CAPABILITY_WORD_PATHS:
        words = _words(_stated_path(item, path))
        if words is not None:
            stated = True
            found.update(words)
    return frozenset(found) if stated else None


def _reasoning_object_reasons(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    if value.get("mandatory") is True:
        return True
    return any(
        _is_sequence(value.get(name)) and len(value.get(name)) > 0
        for name in _REASONING_EFFORT_LIST_FIELDS
    )


def _boolean(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _declared_modalities(item: Any) -> DeclaredModalities | None:
    for input_path, output_path in _MODALITY_PAIR_PATHS:
        inputs = _words(_stated_path(item, input_path))
        outputs = _words(_stated_path(item, output_path))
        if inputs is not None and outputs is not None:
            return DeclaredModalities(inputs=inputs, outputs=outputs)
    summary = _modalities_from_summary(_stated_path(item, _MODALITY_SUMMARY_PATH))
    if summary is not None:
        return summary
    inputs = _singular_modality_words(_stated_path(item, ("modality",)))
    outputs = _singular_modality_words(_stated_path(item, ("output_modality",)))
    if inputs is not None and outputs is not None:
        return DeclaredModalities(inputs=inputs, outputs=outputs)
    return None


def _singular_modality_words(value: Any) -> tuple[str, ...] | None:
    """Parse a singular comma-separated modality string (e.g. ``"text,image"``)."""

    if not isinstance(value, str) or _MODALITY_SUMMARY_ARROW in value:
        return None
    parts = [part.strip().lower() for part in value.split(",")]
    words = sorted({part for part in parts if part})
    return tuple(words) if words else None


#: Cached-input price paths, already denominated in USD per million tokens.
_CACHED_INPUT_PRICE_PATHS: tuple[tuple[str, ...], ...] = (
    ("pricing", "cached_input_per_m"),
    ("pricing", "cache_hit"),
)
#: Structured-output boolean paths across flat and nested dialect shapes.
_STRUCTURED_OUTPUT_BOOLEAN_PATHS: tuple[tuple[str, ...], ...] = (
    ("supports_structured_output",),
    ("capabilities", "structured_output"),
    ("structured_output",),
)
#: Replacement / upgrade model id paths across provider dialects.
_REPLACEMENT_MODEL_PATHS: tuple[tuple[str, ...], ...] = (
    ("deprecation_replacement_model",),
    ("recommendedUpgradeModel",),
)
#: Reasoning effort vocabulary paths (string lists or ``{"value": ...}`` objects).
_REASONING_EFFORT_VOCAB_PATHS: tuple[tuple[str, ...], ...] = (
    ("reasoning_efforts",),
    ("reasoning_levels",),
    ("capabilities", "reasoning", "effort"),
    ("effort", "supported_levels"),
    ("think_efforts", "valid_efforts"),
    ("reasoning", "effort", "valid"),
    ("reasoning", "effort_levels"),
)
#: Reasoning default effort paths across provider dialects.
_REASONING_DEFAULT_PATHS: tuple[tuple[str, ...], ...] = (
    ("reasoning_default",),
    ("effort", "default_level"),
    ("think_efforts", "default_effort"),
    ("reasoning", "effort", "default"),
    ("reasoning", "default_effort_level"),
)


def _effort_vocab(value: Any) -> tuple[str, ...] | None:
    if not _is_sequence(value):
        return None
    found: list[str] = []
    seen: set[str] = set()
    for entry in value:
        raw = entry.get("value") if isinstance(entry, Mapping) else entry
        word = _word(raw)
        if word is None or word in seen:
            continue
        seen.add(word)
        found.append(word)
    return tuple(found) if found else None


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def extract_row_extras(item: Any) -> dict[str, Any]:
    """Read non-canonical extended fields from one native ``/models`` row.

    Kept outside ``ProviderModelDeclaration`` and ``canonical_model_info`` so
    existing canonical documents and baselines stay byte-identical (Obj 1 Q7).
    Only keys that are genuinely present and valid are returned; never invents
    defaults or raises.
    """

    extras: dict[str, Any] = {}
    try:
        cached_input = _first_stated(
            item,
            _CACHED_INPUT_PRICE_PATHS,
            lambda value: _price(value, "per_million"),
        )
        if cached_input is not None:
            extras["cached_input_price"] = cached_input

        structured_output = _first_stated(
            item, _STRUCTURED_OUTPUT_BOOLEAN_PATHS, _boolean
        )
        if structured_output is not None:
            extras["supports_structured_output"] = structured_output

        for field_name in ("supports_video_in", "supports_cache", "open_weights"):
            flag = _boolean(_field(item, field_name))
            if flag is not None:
                extras[field_name] = flag

        modality = _singular_modality_words(_field(item, "modality"))
        if modality is not None:
            extras["modality"] = modality
        output_modality = _singular_modality_words(_field(item, "output_modality"))
        if output_modality is not None:
            extras["output_modality"] = output_modality

        replacement = _first_stated(item, _REPLACEMENT_MODEL_PATHS, _text)
        if replacement is not None:
            extras["replacement_model_id"] = replacement

        display_name = _text(_field(item, "displayName"))
        if display_name is not None:
            extras["display_name"] = display_name

        for key in ("family", "recommended_api", "last_updated", "status"):
            text = _text(_field(item, key))
            if text is not None:
                extras[key] = text

        aliases = _words(_field(item, "aliases"))
        if aliases is not None:
            extras["aliases"] = aliases

        max_images = _positive_int_or_none(_field(item, "max_images"))
        if max_images is not None:
            extras["max_images"] = max_images

        default_temp = _finite_number(_field(item, "default_model_temperature"))
        if default_temp is not None:
            extras["default_model_temperature"] = default_temp

        for dict_key in (
            "audio_speech_capabilities",
            "audio_transcription_capabilities",
            "api_capabilities",
            "think_efforts",
        ):
            mapping = _field(item, dict_key)
            if isinstance(mapping, Mapping) and mapping:
                extras[dict_key] = dict(mapping)

        reasoning_efforts = _first_stated(
            item, _REASONING_EFFORT_VOCAB_PATHS, _effort_vocab
        )
        if reasoning_efforts is not None:
            extras["reasoning_efforts"] = reasoning_efforts

        reasoning_default = _first_stated(item, _REASONING_DEFAULT_PATHS, _word)
        if reasoning_default is not None:
            extras["reasoning_default"] = reasoning_default

        effort_obj = _field(item, "effort")
        if isinstance(effort_obj, Mapping):
            effort_levels = _effort_vocab(effort_obj.get("supported_levels"))
            if effort_levels is not None:
                extras["effort_supported_levels"] = effort_levels
            effort_default = _word(effort_obj.get("default_level"))
            if effort_default is not None:
                extras["effort_default_level"] = effort_default

        reasoning_type = _word(_stated_path(item, ("reasoning", "type")))
        if reasoning_type is not None:
            extras["reasoning_type"] = reasoning_type
    except Exception:
        return {}
    return extras


def row_extras_from_published_row(published_row: str | None) -> dict[str, Any]:
    """Decode ``published_row`` JSON text and return :func:`extract_row_extras`."""

    if not published_row:
        return {}
    try:
        parsed = json.loads(published_row)
    except ValueError, TypeError:
        return {}
    return extract_row_extras(parsed) if isinstance(parsed, Mapping) else {}


def _modalities_from_summary(value: Any) -> DeclaredModalities | None:
    """``"text+image->text"`` as a pair, or ``None`` for anything else."""

    if not isinstance(value, str) or value.count(_MODALITY_SUMMARY_ARROW) != 1:
        return None
    left, right = value.split(_MODALITY_SUMMARY_ARROW)
    inputs = _words(left.split("+"))
    outputs = _words(right.split("+"))
    if inputs is None or outputs is None:
        return None
    return DeclaredModalities(inputs=inputs, outputs=outputs)


def _first_stated[T](
    item: Any,
    paths: tuple[tuple[str, ...], ...],
    read: Callable[[Any], T | None],
) -> T | None:
    for path in paths:
        value = read(_stated_path(item, path))
        if value is not None:
            return value
    return None


def _stated_path(item: Any, path: tuple[str, ...]) -> Any:
    current = item
    for name in path:
        current = _field(current, name)
        if current is None:
            return None
    return current


def _word(value: Any) -> str | None:
    """One published word, or ``None`` when it is not a non-empty string."""

    if not isinstance(value, str):
        return None
    word = value.strip().lower()
    return word or None


def _words(value: Any) -> tuple[str, ...] | None:
    """A published word list, or ``None`` unless every entry is a word.

    An empty list states nothing -- Nous publishes ``[]`` for models it has
    not described -- and a list with one entry that is not a word is a list
    this cannot vouch for, so neither is half a statement.
    """

    if not _is_sequence(value):
        return None
    words: set[str] = set()
    for entry in value:
        word = _word(entry)
        if word is None:
            return None
        words.add(word)
    return tuple(sorted(words)) if words else None


def _field(item: Any, name: str) -> Any:
    if isinstance(item, Mapping):
        return item.get(name)
    return getattr(item, name, None)


def _has_field(item: Any, name: str) -> bool:
    if isinstance(item, Mapping):
        return name in item
    return hasattr(item, name)


_MISSING = object()


def _path(item: Any, path: tuple[str, ...]) -> Any:
    current = item
    for name in path:
        if not _has_field(current, name):
            return _MISSING
        current = _field(current, name)
    return current


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, str | bytes | bytearray
    )


def _scalar_type_name(value: ModelListScalar) -> str:
    return type(value).__name__


def _malformed(provider_name: str, reason: str) -> ModelListResponseError:
    return ModelListResponseError(
        f"{provider_name} model-list response is malformed: {reason}"
    )


#: Non-HTTP capability words mixed into ``declared.endpoints`` by
#: :func:`_capability_endpoint_words` for ``application.model_kinds``.
#: Filtered out at endpoint-display and surface-routing boundaries without
#: altering stored ``ProviderModelDeclaration.endpoints`` records.
_NON_HTTP_ENDPOINT_FLAGS = frozenset(
    {
        "chat",
        "non_chat",
        "ocr",
        "audio_transcription",
        "realtime_transcription",
        "audio_speech",
        "moderation",
        "classification",
        "fim",
        "embedding",
        "rerank",
    }
)

_PROVIDER_CATALOGUE_ENTRY = "provider-catalogue"
_PROVIDER_ROWS_ENTRY = "provider-rows"
_CACHE_DIRNAME = "cache"
_CACHE_SUBDIR = "derived"

_DECLARED_ENDPOINTS_LOCK = threading.Lock()
_DECLARED_ENDPOINTS_SNAPSHOT: dict[tuple[str, str], tuple[str, ...]] | None = None
_MODEL_INFOS_SNAPSHOT: dict[tuple[str, str], _ProviderModelInfo] | None = None
_DISK_DECLARED_ENDPOINTS_MEMO: (
    tuple[Path, tuple[int, int] | None, dict[tuple[str, str], tuple[str, ...]]] | None
) = None
_DISK_MODEL_INFOS_MEMO: (
    tuple[
        Path,
        tuple[int, int] | None,
        tuple[int, int] | None,
        dict[tuple[str, str], _ProviderModelInfo],
    ]
    | None
) = None


def http_declared_endpoints(endpoints: Iterable[str] | None) -> tuple[str, ...]:
    """Return normalized HTTP endpoint tokens, stripping capability flags."""

    if endpoints is None:
        return ()
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in endpoints:
        if not isinstance(raw, str):
            continue
        token = raw.strip().lower()
        if not token or token in _NON_HTTP_ENDPOINT_FLAGS or token in seen:
            continue
        seen.add(token)
        cleaned.append(token)
    return tuple(cleaned)


def _http_token_surface(token: str) -> ResponseSurface | None:
    normalized = token.strip().lower().lstrip("/")
    if normalized in {
        "chat_completions",
        "chat/completions",
        "openai",
        "openai-chat",
    } or normalized.endswith("/chat/completions"):
        return ResponseSurface.CHAT_COMPLETIONS
    if normalized in {
        "responses",
        "openai-response",
        "openai-responses",
    } or normalized.endswith("/responses"):
        return ResponseSurface.RESPONSES
    if normalized in {
        "messages",
        "anthropic",
        "anthropic-messages",
    } or normalized.endswith("/messages"):
        return ResponseSurface.MESSAGES
    return None


def declared_http_surfaces(
    endpoints: Iterable[str] | None,
) -> tuple[ResponseSurface, ...]:
    """Map published ``/models`` HTTP endpoints to canonical :class:`ResponseSurface`."""

    surfaces: list[ResponseSurface] = []
    for token in http_declared_endpoints(endpoints):
        surface = _http_token_surface(token)
        if surface is not None and surface not in surfaces:
            surfaces.append(surface)
    return tuple(surfaces)


def set_declared_endpoints_snapshot(
    catalogues: Mapping[str, Iterable[_ProviderModelInfo]] | None,
) -> None:
    """Publish the live in-memory ``(provider_id, model_id) -> endpoints`` snapshot."""

    global _DECLARED_ENDPOINTS_SNAPSHOT, _MODEL_INFOS_SNAPSHOT
    if catalogues is None:
        with _DECLARED_ENDPOINTS_LOCK:
            _DECLARED_ENDPOINTS_SNAPSHOT = None
            _MODEL_INFOS_SNAPSHOT = None
        return
    snapshot: dict[tuple[str, str], tuple[str, ...]] = {}
    info_snapshot: dict[tuple[str, str], _ProviderModelInfo] = {}
    for provider_id, infos in catalogues.items():
        for info in infos:
            info_snapshot[(provider_id, info.model_id)] = info
            declared = info.declared
            if declared is not None and declared.endpoints:
                snapshot[(provider_id, info.model_id)] = declared.endpoints
    with _DECLARED_ENDPOINTS_LOCK:
        _DECLARED_ENDPOINTS_SNAPSHOT = snapshot
        _MODEL_INFOS_SNAPSHOT = info_snapshot


def reset_declared_endpoints_snapshot() -> None:
    """Clear the process-wide declared-endpoints snapshot and disk memo (for tests)."""

    global _DECLARED_ENDPOINTS_SNAPSHOT, _MODEL_INFOS_SNAPSHOT
    global _DISK_DECLARED_ENDPOINTS_MEMO, _DISK_MODEL_INFOS_MEMO
    with _DECLARED_ENDPOINTS_LOCK:
        _DECLARED_ENDPOINTS_SNAPSHOT = None
        _MODEL_INFOS_SNAPSHOT = None
        _DISK_DECLARED_ENDPOINTS_MEMO = None
        _DISK_MODEL_INFOS_MEMO = None


def _derived_cache_stat(
    cache_dir: Path, entry_name: str = _PROVIDER_CATALOGUE_ENTRY
) -> tuple[int, int] | None:
    path = cache_dir / f"{entry_name}.json"
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def _read_model_infos_from_derived_cache() -> dict[tuple[str, str], _ProviderModelInfo]:
    global _DISK_MODEL_INFOS_MEMO
    cache_dir = config_dir_path() / _CACHE_DIRNAME / _CACHE_SUBDIR
    cat_stamp = _derived_cache_stat(cache_dir, _PROVIDER_CATALOGUE_ENTRY)
    rows_stamp = _derived_cache_stat(cache_dir, _PROVIDER_ROWS_ENTRY)
    with _DECLARED_ENDPOINTS_LOCK:
        memo = _DISK_MODEL_INFOS_MEMO
        if (
            memo is not None
            and memo[0] == cache_dir
            and memo[1] == cat_stamp
            and memo[2] == rows_stamp
        ):
            return memo[3]

    rows_by_key: dict[tuple[str, str], str] = {}
    if rows_stamp is not None:
        try:
            rows_entry = DerivedCache(cache_dir).read(_PROVIDER_ROWS_ENTRY)
        except Exception:
            rows_entry = None
        rows_payload = None if rows_entry is None else rows_entry.payload
        providers = (
            rows_payload.get("providers") if isinstance(rows_payload, Mapping) else None
        )
        if isinstance(providers, Sequence) and not isinstance(providers, str | bytes):
            for provider_entry in providers:
                if not isinstance(provider_entry, Mapping):
                    continue
                pid = provider_entry.get("provider_id")
                rows = provider_entry.get("rows")
                if not isinstance(pid, str) or not isinstance(rows, Mapping):
                    continue
                for mid, row_obj in rows.items():
                    if isinstance(mid, str) and isinstance(row_obj, Mapping):
                        try:
                            rows_by_key[(pid, mid)] = json.dumps(
                                row_obj,
                                ensure_ascii=False,
                                separators=(",", ":"),
                                default=str,
                            )
                        except Exception:
                            continue

    found: dict[tuple[str, str], _ProviderModelInfo] = {}
    if cat_stamp is not None:
        try:
            entry = DerivedCache(cache_dir).read(_PROVIDER_CATALOGUE_ENTRY)
        except Exception:
            entry = None
        payload = None if entry is None else entry.payload
        providers = payload.get("providers") if isinstance(payload, Mapping) else None
        if isinstance(providers, Sequence) and not isinstance(providers, str | bytes):
            for provider_entry in providers:
                if not isinstance(provider_entry, Mapping):
                    continue
                pid = provider_entry.get("provider_id")
                models = provider_entry.get("models")
                if (
                    not isinstance(pid, str)
                    or not isinstance(models, Sequence)
                    or isinstance(models, str | bytes)
                ):
                    continue
                for model_entry in models:
                    if not isinstance(model_entry, Mapping):
                        continue
                    info = model_info_from_document(model_entry)
                    if info is None:
                        continue
                    row_text = info.published_row or rows_by_key.get(
                        (pid, info.model_id)
                    )
                    if row_text is not None and row_text != info.published_row:
                        info = replace(info, published_row=row_text)
                    found[(pid, info.model_id)] = info
    for (pid, mid), row_text in rows_by_key.items():
        if (pid, mid) not in found:
            found[(pid, mid)] = _ProviderModelInfo(model_id=mid, published_row=row_text)

    with _DECLARED_ENDPOINTS_LOCK:
        _DISK_MODEL_INFOS_MEMO = (cache_dir, cat_stamp, rows_stamp, found)
    return found


def cached_provider_model_info(
    provider_id: str, model_id: str
) -> _ProviderModelInfo | None:
    """Return cached :class:`ProviderModelInfo` for ``(provider_id, model_id)``, zero live calls."""

    if not provider_id or not model_id:
        return None
    with _DECLARED_ENDPOINTS_LOCK:
        snapshot = _MODEL_INFOS_SNAPSHOT
    table = snapshot if snapshot is not None else _read_model_infos_from_derived_cache()
    direct = table.get((provider_id, model_id))
    if direct is not None:
        return direct
    stripped = strip_model_id_tag(model_id)
    if stripped is not None:
        for (pid, mid), info in table.items():
            if pid == provider_id and mid.strip().lower() == stripped:
                return info
    return None


def _read_declared_endpoints_from_derived_cache() -> dict[
    tuple[str, str], tuple[str, ...]
]:
    global _DISK_DECLARED_ENDPOINTS_MEMO
    cache_dir = config_dir_path() / _CACHE_DIRNAME / _CACHE_SUBDIR
    stamp = _derived_cache_stat(cache_dir)
    with _DECLARED_ENDPOINTS_LOCK:
        memo = _DISK_DECLARED_ENDPOINTS_MEMO
        if memo is not None and memo[0] == cache_dir and memo[1] == stamp:
            return memo[2]
    found: dict[tuple[str, str], tuple[str, ...]] = {}
    if stamp is not None:
        try:
            entry = DerivedCache(cache_dir).read(_PROVIDER_CATALOGUE_ENTRY)
        except Exception:
            entry = None
        payload = None if entry is None else entry.payload
        providers = payload.get("providers") if isinstance(payload, Mapping) else None
        if isinstance(providers, Sequence) and not isinstance(providers, str | bytes):
            for provider_entry in providers:
                if not isinstance(provider_entry, Mapping):
                    continue
                pid = provider_entry.get("provider_id")
                models = provider_entry.get("models")
                if (
                    not isinstance(pid, str)
                    or not isinstance(models, Sequence)
                    or isinstance(models, str | bytes)
                ):
                    continue
                for model_entry in models:
                    if not isinstance(model_entry, Mapping):
                        continue
                    mid = model_entry.get("model_id") or model_entry.get("id")
                    declared = model_entry.get("declared")
                    if not isinstance(mid, str) or not isinstance(declared, Mapping):
                        continue
                    endpoints = declared.get("endpoints")
                    if isinstance(endpoints, Sequence) and not isinstance(
                        endpoints, str | bytes
                    ):
                        words = tuple(
                            item.strip().lower()
                            for item in endpoints
                            if isinstance(item, str) and item.strip()
                        )
                        if words:
                            found[(pid, mid)] = words
    with _DECLARED_ENDPOINTS_LOCK:
        _DISK_DECLARED_ENDPOINTS_MEMO = (cache_dir, stamp, found)
    return found


def cached_declared_endpoints(provider_id: str, model_id: str) -> tuple[str, ...]:
    """Return cached raw ``declared.endpoints`` for ``(provider_id, model_id)``."""

    if not provider_id or not model_id:
        return ()
    with _DECLARED_ENDPOINTS_LOCK:
        snapshot = _DECLARED_ENDPOINTS_SNAPSHOT
    table = (
        snapshot
        if snapshot is not None
        else _read_declared_endpoints_from_derived_cache()
    )
    direct = table.get((provider_id, model_id))
    if direct is not None:
        return direct
    stripped = strip_model_id_tag(model_id)
    if stripped is not None:
        for (pid, mid), endpoints in table.items():
            if pid == provider_id and mid.strip().lower() == stripped:
                return endpoints
    return ()


def cached_declared_http_endpoints(provider_id: str, model_id: str) -> tuple[str, ...]:
    """Return cached HTTP endpoint tokens for ``(provider_id, model_id)``."""

    return http_declared_endpoints(cached_declared_endpoints(provider_id, model_id))


def cached_declared_http_surfaces(
    provider_id: str, model_id: str
) -> tuple[ResponseSurface, ...]:
    """Return cached :class:`ResponseSurface` doors published by ``/models``."""

    return declared_http_surfaces(cached_declared_endpoints(provider_id, model_id))


def cached_provider_http_endpoints(
    provider_id: str, model_ids: Iterable[str] = ()
) -> list[tuple[str, int]]:
    """Aggregate cached HTTP endpoint tokens and model counts for ``provider_id``."""

    if not provider_id:
        return []
    with _DECLARED_ENDPOINTS_LOCK:
        snapshot = _DECLARED_ENDPOINTS_SNAPSHOT
    table = (
        snapshot
        if snapshot is not None
        else _read_declared_endpoints_from_derived_cache()
    )
    counts: dict[str, int] = {}
    wanted = tuple(model_ids)
    if wanted:
        for model_id in wanted:
            for token in http_declared_endpoints(
                cached_declared_endpoints(provider_id, model_id)
            ):
                counts[token] = counts.get(token, 0) + 1
    else:
        for (pid, _mid), raw_endpoints in table.items():
            if pid != provider_id:
                continue
            for token in http_declared_endpoints(raw_endpoints):
                counts[token] = counts.get(token, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def is_commandcode_messages_model(model_id: str) -> bool:
    """Route Command Code models via ``_anthropic`` when ``/models`` declares ``/messages``.

    Falls back to the ``claude-`` name prefix when no cached ``/models``
    endpoints exist for ``model_id``.
    """

    surfaces = cached_declared_http_surfaces("commandcode", model_id)
    if surfaces:
        return (
            ResponseSurface.MESSAGES in surfaces
            and ResponseSurface.CHAT_COMPLETIONS not in surfaces
            and ResponseSurface.RESPONSES not in surfaces
        )
    return model_id.strip().lower().startswith("claude-")

"""OpenRouter's live model list: fetched, stored and matched for every provider (7.84.0).

``GET https://openrouter.ai/api/v1/models?output_modalities=all`` is public and
keyless. It answers ~665 rows, about 1 MB, with no ``ETag`` and no
``Last-Modified`` (only ``Cache-Control: max-age=120``), so a conditional GET
is impossible and every refresh is a full download. The ``output_modalities``
query matters: the default listing -- the one MCC's own ``open_router``
provider reads -- is text-output models only, and would hide every image,
speech and video model from this rung.

Discipline, the same as models.dev's and LiteLLM's caches:

* **Background only.** Fetched at the models.dev cadence
  (``MODELS_DEV_CACHE_TTL_SECONDS`` measured from the file's mtime, within
  ``MODELS_DEV_FETCH_TIMEOUT_SECONDS``) from the catalogue sweep, never on a
  request path; a lookup only ever reads the file.
* **Integrity.** A payload that is not a list of rows with ids, or that has
  fewer than half the rows already on disk, is discarded and the cache kept
  (the discovery shrink guard's and LiteLLM's rule).
* **Masked.** openrouter.ai is a provider host, so the fetch leaves through the
  ``open_router`` provider's own proxy chain: the one exit
  :func:`~my_claude_code.providers.runtime.config.masked_exit_for` picks, as
  the Providers card's probes do. With every exit unusable and Direct fallback
  off nothing is sent and the cache is kept; with no chain it goes the way
  models.dev's fetch does.
* **Off means absent.** ``MODEL_METADATA_OPENROUTER_LIVE=false`` stops the
  fetch and makes :func:`openrouter_live_catalogue` answer ``None``, which
  every consumer reads as "this rung does not exist" -- the build before
  7.84.0, byte for byte. So does a missing or unreadable file.

**Matching** (spec §10.1). Each OpenRouter row is indexed under its
``normalize_candidates`` keys -- its full id and its bare tail -- exactly as the
cross-provider vote's index is built, and the asking id walks the vote's own
``candidate_ladder``: exact, tag stripped, bare model + tag, bare model. The
first rung with a hit answers. Where one key meets several OpenRouter rows, a
field is answered only when every one of them states the same value.

**Parsing.** Each row goes through the parser MCC's own ``open_router``
provider uses (``openrouter_row_model_info``: the dialect reader plus the
generic declaration reader), without its tool-capable filter, so a field here
means exactly what the same field means on an OpenRouter row of the catalogue.
Its ``supported_parameters`` list is OpenRouter's gateway dialect, not a
model fact: it is read only to derive tool support and whether the model
reasons, never stored as another host's parameter list.
"""

import asyncio
import copy
import json
import math
import threading
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from my_claude_code.application.media_cost import MediaRateCard
from my_claude_code.application.model_metadata import ProviderModelInfo
from my_claude_code.application.openrouter_live import (
    LIVE_MATCH_BARE,
    LIVE_MATCH_BARE_TAGGED,
    LIVE_MATCH_EXACT,
    LIVE_MATCH_TAG_STRIPPED,
    LIVE_SOURCE,
    LiveCatalogue,
    LiveModel,
    is_openrouter_confirmed_free,
)
from my_claude_code.config.paths import config_dir_path
from my_claude_code.config.provider_catalog import (
    OPENROUTER_DEFAULT_BASE,
    PROVIDER_CATALOG,
)
from my_claude_code.config.settings import Settings
from my_claude_code.core.model_ids import (
    ResolutionTier,
    candidate_ladder,
    normalize_candidates,
)
from my_claude_code.providers.model_listing import (
    listed_price_per_million,
    openrouter_row_model_info,
    published_parameters_from_row,
)
from my_claude_code.providers.socks_deadline import bound_socks_handshake

from .catalogue_refresh import CatalogueRefreshCoordinator
from .config import masked_exit_for, string_setting

#: The one provider whose own list this IS: its rows feed no existing field.
OPENROUTER_PROVIDER_ID = "open_router"

#: Every model OpenRouter serves, whatever it outputs.
OPENROUTER_LIVE_URL = f"{OPENROUTER_DEFAULT_BASE}/models?output_modalities=all"

OPENROUTER_LIVE_CACHE_DIRNAME = "cache"
OPENROUTER_LIVE_CACHE_FILENAME = "openrouter-models.json"

#: A refresh may not shrink the list past this fraction of what is on disk.
OPENROUTER_LIVE_MAX_SHRINK_RATIO = 0.5

#: The cross-provider rungs ``candidate_ladder`` returns, in this rung's words.
_MATCH_LABELS: dict[ResolutionTier, str] = {
    ResolutionTier.CROSS_PROVIDER_EXACT: LIVE_MATCH_EXACT,
    ResolutionTier.CROSS_PROVIDER_TAG_STRIPPED: LIVE_MATCH_TAG_STRIPPED,
    ResolutionTier.CROSS_PROVIDER_BARE_TAGGED: LIVE_MATCH_BARE_TAGGED,
    ResolutionTier.CROSS_PROVIDER_BARE_UNTAGGED: LIVE_MATCH_BARE,
}

#: The fields one row states, merged across rows that share a key.
_FACT_FIELDS: tuple[str, ...] = tuple(
    field.name
    for field in fields(LiveModel)
    if field.name not in {"slugs", "match", "own_list"}
)

_TOOL_PARAMETERS = frozenset({"tools", "tool_choice"})


def openrouter_live_cache_path() -> Path:
    """Where the live list is stored, beside ``models-dev.json``."""

    return (
        config_dir_path()
        / OPENROUTER_LIVE_CACHE_DIRNAME
        / OPENROUTER_LIVE_CACHE_FILENAME
    )


# --------------------------------------------------------------- the store


@dataclass(frozen=True, slots=True)
class _Stored:
    """The parsed file, its rows indexed, for one on-disk generation."""

    mark: str
    fetched_at: str | None
    rows: int
    index: Mapping[str, tuple[LiveModel, ...]]


_store_lock = threading.Lock()
#: path -> the parsed generation. One path in production; a few in a test run.
_stored: dict[Path, _Stored] = {}
_STORE_MAX_PATHS = 4


def reset_openrouter_live_cache() -> None:
    """Forget every parsed generation (tests; a new file is noticed anyway)."""

    with _store_lock:
        _stored.clear()
    with _raw_lock:
        _raw_rows.clear()


def _file_mark(path: Path) -> str | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def read_openrouter_live_rows(path: Path) -> tuple[list[Any], str | None] | None:
    """The stored rows and when they were fetched, or ``None``."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    data = payload.get("data")
    if not isinstance(data, list):
        return None
    fetched = payload.get("fetched_at")
    return data, fetched if isinstance(fetched, str) else None


def _stored_generation(path: Path) -> _Stored | None:
    mark = _file_mark(path)
    if mark is None:
        return None
    with _store_lock:
        cached = _stored.get(path)
        if cached is not None and cached.mark == mark:
            return cached
    read = read_openrouter_live_rows(path)
    if read is None:
        return None
    rows, fetched_at = read
    built = _Stored(
        mark=mark,
        fetched_at=fetched_at,
        rows=len(rows),
        index=build_live_index(rows),
    )
    with _store_lock:
        if path not in _stored and len(_stored) >= _STORE_MAX_PATHS:
            _stored.pop(next(iter(_stored)))
        _stored[path] = built
    return built


def write_openrouter_live_cache(
    rows: Sequence[Any], path: Path, source_url: str = OPENROUTER_LIVE_URL
) -> Path:
    """Atomically persist the rows as fetched, with when and from where."""

    payload = {
        "fetched_at": datetime.now(UTC).isoformat(),
        "source_url": source_url,
        "data": list(rows),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=True) + "\n", encoding="utf-8")
    temp.replace(path)
    return path


def payload_passes_integrity(payload: Any, previous_rows: int | None) -> bool:
    """A list of rows with ids, and no halving of what is already on disk."""

    if not isinstance(payload, dict):
        return False
    data = payload.get("data")
    if not isinstance(data, list) or not data:
        return False
    if not any(isinstance(row, Mapping) and _row_id(row) for row in data):
        return False
    return not (
        previous_rows and len(data) < previous_rows * OPENROUTER_LIVE_MAX_SHRINK_RATIO
    )


# ------------------------------------------------------------- parsing rows


def _row_id(row: Mapping[str, Any]) -> str | None:
    value = row.get("id")
    return value.strip() if isinstance(value, str) and value.strip() else None


def _listed_day(value: Any) -> str | None:
    """OpenRouter's ``created`` (epoch seconds) as ``YYYY-MM-DD``, UTC."""

    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        return None
    try:
        return datetime.fromtimestamp(float(value), UTC).date().isoformat()
    except OverflowError, OSError, ValueError:
        return None


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _bool_or_none(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _raw_price_text(value: Any) -> str | None:
    """Verbatim raw USD price string for metadata-only fields (never scaled)."""

    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, int | float):
        return str(value) if math.isfinite(float(value)) else None
    return None


def _copy_non_empty_mapping(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping) or not value:
        return None
    return copy.deepcopy({str(k): v for k, v in value.items()})


def _alias_target_from_row(value: Any) -> dict[str, Any] | str | None:
    if isinstance(value, Mapping):
        return _copy_non_empty_mapping(value)
    return _text(value)


def _pricing_overrides_from_row(value: Any) -> list[Any] | dict[str, Any] | None:
    if isinstance(value, Mapping):
        return _copy_non_empty_mapping(value)
    if isinstance(value, list) and value:
        return copy.deepcopy(value)
    return None


def _endpoints_from_row(row: Mapping[str, Any]) -> tuple[str, ...] | None:
    raw = row.get("endpoints")
    if not isinstance(raw, list | tuple):
        return None
    cleaned = [item.strip() for item in raw if isinstance(item, str) and item.strip()]
    return tuple(dict.fromkeys(cleaned)) if cleaned else None


def _voices_from_row(row: Mapping[str, Any]) -> tuple[str, ...] | None:
    """Parse ``supported_voices`` preserving ``None`` (absent) vs ``()`` (empty)."""

    if "supported_voices" not in row:
        return None
    raw = row.get("supported_voices")
    if not isinstance(raw, list | tuple):
        return None
    cleaned = [item.strip() for item in raw if isinstance(item, str) and item.strip()]
    return tuple(dict.fromkeys(cleaned))


def live_model_from_row(row: Any) -> LiveModel | None:
    """What one OpenRouter row states, as the rung reads it. Never raises."""

    if not isinstance(row, Mapping):
        return None
    slug = _row_id(row)
    info = openrouter_row_model_info(row)
    if slug is None or info is None:
        return None
    try:
        return _facts(row, slug, info)
    except Exception:
        return None


def _positive_unit_price(value: Any) -> float | None:
    """One OpenRouter media price as strictly positive USD per single unit.

    OpenRouter publishes ``pricing.audio``, ``pricing.audio_output``,
    ``pricing.input_audio_cache``, ``pricing.image_output``,
    ``pricing.image_token``, and ``pricing.request`` as decimal strings already
    in USD per single unit (token or request) -- NEVER multiplied by ``1e6``.
    ``0``, negative, ``bool``, NaN, inf, and unreadable values return ``None``
    (IV.16: unknown != 0).
    """

    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        try:
            amount = Decimal(value.strip())
        except InvalidOperation:
            return None
    elif isinstance(value, int | float):
        amount = Decimal(str(value))
    else:
        return None
    if not amount.is_finite() or amount <= 0:
        return None
    number = float(amount)
    return number if math.isfinite(number) and number > 0 else None


def _facts(row: Mapping[str, Any], slug: str, info: ProviderModelInfo) -> LiveModel:
    published = published_parameters_from_row(row)
    declared = info.declared
    can_reason: bool | None
    tools: bool | None
    if published is not None:
        # The provider's own fold (``ProviderModelCache``): the reasoning
        # block's answer, else the thinking flag the parameter list implies.
        capability = info.reasoning_capability
        can_reason = (
            capability.can_reason
            if capability is not None and capability.can_reason is not None
            else info.supports_thinking
        )
        tools = bool(published & _TOOL_PARAMETERS)
    else:
        # No list at all: silence, not "no". Only what the row says elsewhere.
        can_reason = None if declared is None else declared.reasoning
        tools = None if declared is None else declared.tool_calls
    pricing = row.get("pricing")
    rates: Mapping[str, Any] = pricing if isinstance(pricing, Mapping) else {}
    top_provider_raw = row.get("top_provider")
    top_provider: Mapping[str, Any] = (
        top_provider_raw if isinstance(top_provider_raw, Mapping) else {}
    )
    arch_raw = row.get("architecture")
    arch: Mapping[str, Any] = arch_raw if isinstance(arch_raw, Mapping) else {}
    reasoning_raw = row.get("reasoning")
    reasoning: Mapping[str, Any] = (
        reasoning_raw if isinstance(reasoning_raw, Mapping) else {}
    )
    return LiveModel(
        slugs=(slug,),
        match=LIVE_MATCH_EXACT,
        modalities=None if declared is None else declared.modalities,
        supports_vision=info.supports_vision,
        can_reason=can_reason,
        supports_tool_calls=tools,
        context_length=info.context_length,
        max_output_tokens=info.max_output_tokens,
        input_price=info.input_price,
        output_price=info.output_price,
        description=_text(row.get("description")),
        knowledge_cutoff=_text(row.get("knowledge_cutoff")),
        listed_at=_listed_day(row.get("created")),
        cache_read_price=listed_price_per_million(rates.get("input_cache_read")),
        cache_write_price=listed_price_per_million(rates.get("input_cache_write")),
        reasoning_price=listed_price_per_million(rates.get("internal_reasoning")),
        supported_parameters=published,
        supported_voices=_voices_from_row(row),
        input_audio_price=_positive_unit_price(rates.get("audio")),
        output_audio_price=_positive_unit_price(rates.get("audio_output")),
        input_audio_cache_price=_positive_unit_price(rates.get("input_audio_cache")),
        image_output_token_price=_positive_unit_price(rates.get("image_output")),
        image_token_price=_positive_unit_price(rates.get("image_token")),
        request_price=_positive_unit_price(rates.get("request")),
        display_name=_text(row.get("name")),
        canonical_slug=_text(row.get("canonical_slug")),
        alias_target=_alias_target_from_row(row.get("alias_target")),
        hugging_face_id=_text(row.get("hugging_face_id")),
        is_open_weight=_bool_or_none(row.get("is_open_weight")),
        is_moderated=_bool_or_none(top_provider.get("is_moderated")),
        per_request_limits=_copy_non_empty_mapping(row.get("per_request_limits")),
        tokenizer=_text(arch.get("tokenizer")),
        instruct_type=_text(arch.get("instruct_type")),
        default_effort=_text(reasoning.get("default_effort")),
        reasoning_persistent=_bool_or_none(reasoning.get("persistent")),
        endpoints=_endpoints_from_row(row),
        web_search_price=_raw_price_text(rates.get("web_search")),
        pricing_overrides=_pricing_overrides_from_row(rates.get("overrides")),
        image_price_raw=_raw_price_text(rates.get("image")),
    )


def build_live_index(rows: Iterable[Any]) -> dict[str, tuple[LiveModel, ...]]:
    """Every row under each of its match keys: the full id and its bare tail."""

    built: dict[str, list[LiveModel]] = {}
    for row in rows:
        model = live_model_from_row(row)
        if model is None:
            continue
        for key in normalize_candidates(model.slugs[0]):
            built.setdefault(key, []).append(model)
    return {key: tuple(models) for key, models in built.items()}


def _merged(models: Sequence[LiveModel], match: str, own_list: bool) -> LiveModel:
    """One answer from the rows one key met: a field only where they all agree."""

    if len(models) == 1:
        only = models[0]
        return LiveModel(
            slugs=only.slugs,
            match=match,
            own_list=own_list,
            **{name: getattr(only, name) for name in _FACT_FIELDS},
        )
    agreed: dict[str, Any] = {}
    for name in _FACT_FIELDS:
        values = {_hashable(getattr(model, name)) for model in models}
        agreed[name] = getattr(models[0], name) if len(values) == 1 else None
    slugs = tuple(sorted({slug for model in models for slug in model.slugs}))
    return LiveModel(slugs=slugs, match=match, own_list=own_list, **agreed)


def _hashable(value: Any) -> Any:
    if isinstance(value, Mapping | list):
        return json.dumps(value, sort_keys=True, default=str)
    if isinstance(value, tuple) and any(
        isinstance(item, Mapping | list) for item in value
    ):
        return json.dumps(value, sort_keys=True, default=str)
    return value


def match_live_model(
    index: Mapping[str, tuple[LiveModel, ...]], provider_id: str, model_id: str
) -> LiveModel | None:
    """The rung's answer for one asking ``(provider, model)``, or ``None``."""

    for tier, key in candidate_ladder(model_id):
        found = index.get(key)
        if found:
            return _merged(
                found,
                _MATCH_LABELS[tier],
                own_list=provider_id == OPENROUTER_PROVIDER_ID,
            )
    return None


# ----------------------------------------------------------------- binding


def openrouter_live_enabled(settings: Settings) -> bool:
    """Whether the operator has the rung on (``MODEL_METADATA_OPENROUTER_LIVE``)."""

    return bool(getattr(settings, "model_metadata_openrouter_live", False))


def openrouter_live_is_confirmed_free(
    provider_id: str | None,
    model_id: str | None,
    *,
    settings: Settings | None,
) -> bool:
    """Whether OpenRouter's live catalogue confirms ``(provider_id, model_id)`` is free."""

    if (
        settings is None
        or not provider_id
        or not model_id
        or provider_id != OPENROUTER_PROVIDER_ID
        or not openrouter_live_enabled(settings)
    ):
        return False
    try:
        live = openrouter_live_catalogue(settings)
        entry = None if live is None else live(provider_id, model_id)
    except Exception:
        return False
    return is_openrouter_confirmed_free(entry, model_id)


def openrouter_live_catalogue(
    settings: Settings, path: Path | None = None
) -> LiveCatalogue | None:
    """The stored live list, bound for one listing; ``None`` when off or absent."""

    if not openrouter_live_enabled(settings):
        return None
    stored = _stored_generation(
        path if path is not None else openrouter_live_cache_path()
    )
    if stored is None or not stored.index:
        return None
    index = stored.index

    def lookup(provider_id: str, model_id: str) -> LiveModel | None:
        return match_live_model(index, provider_id, model_id)

    return LiveCatalogue(
        mark=stored.mark,
        fetched_at=stored.fetched_at,
        rows=stored.rows,
        lookup=lookup,
    )


_raw_lock = threading.Lock()
#: path -> (file mark, rows by OpenRouter id, fetched_at): the stored rows
#: themselves, for the "Everything known" view (7.86.0). Built only when the
#: view asks; the rung's own index above never holds a row.
_raw_rows: dict[Path, tuple[str, dict[str, Mapping[str, Any]], str | None]] = {}


def openrouter_live_rows(
    settings: Settings, slugs: Iterable[str], path: Path | None = None
) -> tuple[str | None, tuple[tuple[str, Mapping[str, Any]], ...]] | None:
    """The stored live rows for these OpenRouter ids, verbatim (7.86.0).

    ``slugs`` are the ids a :class:`LiveModel` met (its ``slugs``). ``None``
    when the rung is off or nothing is stored -- the view then says so --
    otherwise ``(fetched_at, ((id, row), ...))`` in the order asked. Read off
    the same file the rung reads, once per file generation.
    """

    if not openrouter_live_enabled(settings):
        return None
    cache_path = path if path is not None else openrouter_live_cache_path()
    return _raw_live_rows(cache_path, slugs)


def _raw_live_rows(
    cache_path: Path, slugs: Iterable[str]
) -> tuple[str | None, tuple[tuple[str, Mapping[str, Any]], ...]] | None:
    """:func:`openrouter_live_rows` once the rung is known to be on."""

    mark = _file_mark(cache_path)
    if mark is None:
        return None
    with _raw_lock:
        cached = _raw_rows.get(cache_path)
    if cached is None or cached[0] != mark:
        read = read_openrouter_live_rows(cache_path)
        if read is None:
            return None
        rows, fetched_at = read
        by_id: dict[str, Mapping[str, Any]] = {}
        for row in rows:
            if isinstance(row, Mapping) and (slug := _row_id(row)) is not None:
                by_id.setdefault(slug, row)
        cached = (mark, by_id, fetched_at)
        with _raw_lock:
            if cache_path not in _raw_rows and len(_raw_rows) >= _STORE_MAX_PATHS:
                _raw_rows.pop(next(iter(_raw_rows)))
            _raw_rows[cache_path] = cached
    _mark, by_id, fetched_at = cached
    return fetched_at, tuple(
        (slug, by_id[slug]) for slug in dict.fromkeys(slugs) if slug in by_id
    )


#: 7.111.0: the key OpenRouter-dialect lists state the 1-hour prompt-cache
#: write price under (``input_cache_write`` is the 5-minute one).
LISTED_WRITE_1H_KEY = "input_cache_write_1h"


def listed_write_1h_per_million(row: Mapping[str, Any]) -> float | None:
    """One OpenRouter-dialect row's 1-hour write price, USD per million, or ``None``.

    The dialect's own unit rule (``listed_price_per_million``). Never raises.
    """

    pricing = row.get("pricing")
    if not isinstance(pricing, Mapping):
        return None
    return listed_price_per_million(pricing.get(LISTED_WRITE_1H_KEY))


@dataclass(frozen=True, slots=True)
class LiveWrite1hPrice:
    """What OpenRouter's live list states as one route's 1-hour write price (7.111.0)."""

    per_million: float
    #: The rows' ids and how the asking id met them -- the rung's own words.
    slugs: tuple[str, ...]
    match: str
    #: True when the asking provider IS OpenRouter: the price is its own list's.
    own_list: bool


def openrouter_live_write_1h_price(
    provider_id: str, model_id: str, path: Path | None = None
) -> LiveWrite1hPrice | None:
    """The stored live list's 1-hour write price for one asking route, or ``None``.

    The caller decides whether the rung is on (``MODEL_METADATA_OPENROUTER_LIVE``).
    Matched by the rung's own matcher; when the asking id met several rows,
    a price only where every one of them states the same one, as every other
    field of this rung is merged. Read for pricing only on a request that
    reported 1-hour cache writes, and for the Models page.
    """

    cache_path = path if path is not None else openrouter_live_cache_path()
    stored = _stored_generation(cache_path)
    if stored is None or not stored.index:
        return None
    found = match_live_model(stored.index, provider_id, model_id)
    if found is None:
        return None
    read = _raw_live_rows(cache_path, found.slugs)
    if read is None:
        return None
    _fetched_at, rows = read
    prices = {listed_write_1h_per_million(row) for _slug, row in rows}
    if len(rows) != len(found.slugs) or len(prices) != 1:
        return None
    (price,) = prices
    if price is None:
        return None
    return LiveWrite1hPrice(
        per_million=price,
        slugs=found.slugs,
        match=found.match,
        own_list=found.own_list,
    )


def openrouter_live_media_card(
    provider_id: str, model_id: str, path: Path | None = None
) -> MediaRateCard | None:
    """OpenRouter's verified media rate card, strictly for ``open_router`` exact slug.

    Per ``Q8``/``MM-3`` discipline, returns ``None`` for every provider other
    than ``open_router`` and for non-exact or ambiguous slug matches. Only
    unambiguous single-unit keys are mapped:

    * ``pricing.audio`` -> ``input_audio_price`` (USD / input audio token)
    * ``pricing.audio_output`` -> ``output_audio_price`` (USD / output audio token)
    * ``pricing.image_output`` -> ``output_image_token_price`` (USD / output image token)
    * ``pricing.request`` -> ``per_request`` (USD / request)

    ``pricing.image`` (mixed per-token vs per-image across cached rows) and
    ``pricing.image_token`` (mixed input vs output direction) are never billed.
    """

    if provider_id != OPENROUTER_PROVIDER_ID:
        return None
    cache_path = path if path is not None else openrouter_live_cache_path()
    stored = _stored_generation(cache_path)
    if stored is None or not stored.index:
        return None
    found = match_live_model(stored.index, provider_id, model_id)
    if (
        found is None
        or not found.own_list
        or found.match != LIVE_MATCH_EXACT
        or len(found.slugs) != 1
        or found.slugs[0].strip().lower() != model_id.strip().lower()
    ):
        return None
    card = MediaRateCard(
        source=LIVE_SOURCE,
        tier_label=f"{LIVE_MATCH_EXACT} ({found.slugs[0]})",
        input_audio_price=found.input_audio_price,
        output_audio_price=found.output_audio_price,
        output_image_token_price=found.image_output_token_price,
        per_request=found.request_price,
    )
    return None if card.is_empty else card


def openrouter_live_is_due(settings: Settings, path: Path) -> bool:
    """Whether the sweep should fetch: on, and the file absent or past its TTL."""

    if not openrouter_live_enabled(settings):
        return False
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return True
    age = datetime.now(UTC).timestamp() - mtime
    return age >= float(settings.models_dev_cache_ttl_seconds)


# ------------------------------------------------------------------ fetching


@dataclass(frozen=True, slots=True)
class OpenRouterLiveRefresh:
    """What one refresh did, for the log and the masking contract.

    ``status``: ``fetched`` (stored), ``not_sent`` (the chain allows no exit and
    Direct fallback is off -- ``detail`` is the sentence a probe gets),
    ``rejected`` (the payload failed the integrity check; cache kept),
    ``failed`` (the GET or the write did not land; cache kept), ``off``.
    ``proxy_exit`` is the masked name of the exit it went through, ``"direct"``
    for this computer's own address chosen by a chain, ``None`` with no chain.
    """

    status: str
    detail: str = ""
    proxy_exit: str | None = None
    rows: int = 0


async def fetch_openrouter_live(url: str, *, proxy: str | None, timeout: float) -> Any:
    """One keyless GET of the live list; raises on any failure."""

    client = bound_socks_handshake(
        httpx.AsyncClient(proxy=proxy or None, timeout=timeout)
    )
    try:
        response = await client.get(url)
        response.raise_for_status()
        return response.json()
    finally:
        await client.aclose()


_refresh_coordinator: CatalogueRefreshCoordinator[OpenRouterLiveRefresh] = (
    CatalogueRefreshCoordinator()
)


def reset_openrouter_live_refresh_state() -> None:
    """Clear OpenRouter live-list single-flight & failure backoff state. Tests only."""

    _refresh_coordinator.reset()


async def _refresh_openrouter_live_once(
    settings: Settings,
    cache_path: Path,
    url: str,
) -> OpenRouterLiveRefresh:
    descriptor = PROVIDER_CATALOG[OPENROUTER_PROVIDER_ID]
    try:
        exit_ = masked_exit_for(
            OPENROUTER_PROVIDER_ID,
            string_setting(settings, descriptor.proxy_attr) or None,
            settings,
            name=descriptor.display_name,
        )
    except Exception as exc:
        logger.debug("OpenRouter live list: no exit resolved: {}", type(exc).__name__)
        _refresh_coordinator.record_failure(cache_path, type(exc).__name__)
        return OpenRouterLiveRefresh(status="failed", detail=type(exc).__name__)
    if exit_.refused:
        logger.info("OpenRouter live model list not fetched: {}", exit_.refused)
        return OpenRouterLiveRefresh(status="not_sent", detail=exit_.refused)
    try:
        payload = await fetch_openrouter_live(
            url,
            proxy=exit_.proxy,
            timeout=float(settings.models_dev_fetch_timeout_seconds),
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.debug("OpenRouter live list fetch failed: {}", type(exc).__name__)
        _refresh_coordinator.record_failure(cache_path, type(exc).__name__)
        return OpenRouterLiveRefresh(
            status="failed", detail=type(exc).__name__, proxy_exit=exit_.label
        )
    previous = read_openrouter_live_rows(cache_path)
    if not payload_passes_integrity(
        payload, None if previous is None else len(previous[0])
    ):
        logger.info(
            "OpenRouter live model list rejected by the integrity check; "
            "the copy on disk is kept"
        )
        _refresh_coordinator.record_failure(cache_path, "integrity_rejected")
        return OpenRouterLiveRefresh(status="rejected", proxy_exit=exit_.label)
    rows = payload["data"]
    try:
        write_openrouter_live_cache(rows, cache_path, url)
    except OSError as exc:
        logger.debug("OpenRouter live list write failed: {}", type(exc).__name__)
        _refresh_coordinator.record_failure(cache_path, type(exc).__name__)
        return OpenRouterLiveRefresh(
            status="failed", detail=type(exc).__name__, proxy_exit=exit_.label
        )
    _refresh_coordinator.record_success(cache_path)
    logger.info(
        "OpenRouter live model list stored: {} models (exit: {})",
        len(rows),
        exit_.label or "no proxy chain",
    )
    return OpenRouterLiveRefresh(
        status="fetched", proxy_exit=exit_.label, rows=len(rows)
    )


async def refresh_openrouter_live(
    settings: Settings,
    path: Path | None = None,
    url: str = OPENROUTER_LIVE_URL,
    *,
    force: bool = False,
) -> OpenRouterLiveRefresh:
    """Fetch through the ``open_router`` chain with single-flight & backoff; never raises."""

    if not openrouter_live_enabled(settings):
        return OpenRouterLiveRefresh(status="off")
    cache_path = path if path is not None else openrouter_live_cache_path()
    return await _refresh_coordinator.run(
        cache_path,
        lambda: _refresh_openrouter_live_once(settings, cache_path, url),
        respect_backoff=not force,
        backoff_result=OpenRouterLiveRefresh(status="failed", detail="backoff"),
    )


def schedule_openrouter_live_refresh(
    settings: Settings,
    path: Path | None = None,
    url: str = OPENROUTER_LIVE_URL,
) -> asyncio.Task[OpenRouterLiveRefresh] | None:
    """Fire-and-forget single-flight refresh; respects toggle and backoff."""

    if not openrouter_live_enabled(settings):
        return None
    cache_path = path if path is not None else openrouter_live_cache_path()
    return _refresh_coordinator.schedule(
        cache_path,
        lambda: _refresh_openrouter_live_once(settings, cache_path, url),
        respect_backoff=True,
    )


def openrouter_live_refresh_status(
    settings: Settings, path: Path | None = None
) -> dict[str, Any]:
    """Return non-blocking freshness and single-flight/backoff status."""

    enabled = openrouter_live_enabled(settings)
    cache_path = path if path is not None else openrouter_live_cache_path()
    try:
        mtime = cache_path.stat().st_mtime
    except OSError:
        mtime = None
    present = mtime is not None
    fresh = (
        present
        and mtime is not None
        and (datetime.now(UTC).timestamp() - mtime)
        < float(settings.models_dev_cache_ttl_seconds)
    )
    status = _refresh_coordinator.status(cache_path)
    status.update(
        {
            "enabled": enabled,
            "present": present,
            "fresh": fresh,
            "validated_at": mtime,
        }
    )
    return status


__all__ = [
    "LISTED_WRITE_1H_KEY",
    "OPENROUTER_LIVE_CACHE_FILENAME",
    "OPENROUTER_LIVE_URL",
    "OPENROUTER_PROVIDER_ID",
    "LiveWrite1hPrice",
    "OpenRouterLiveRefresh",
    "build_live_index",
    "fetch_openrouter_live",
    "listed_write_1h_per_million",
    "live_model_from_row",
    "match_live_model",
    "openrouter_live_cache_path",
    "openrouter_live_catalogue",
    "openrouter_live_enabled",
    "openrouter_live_is_due",
    "openrouter_live_media_card",
    "openrouter_live_refresh_status",
    "openrouter_live_rows",
    "openrouter_live_write_1h_price",
    "payload_passes_integrity",
    "read_openrouter_live_rows",
    "refresh_openrouter_live",
    "reset_openrouter_live_cache",
    "reset_openrouter_live_refresh_state",
    "schedule_openrouter_live_refresh",
    "write_openrouter_live_cache",
]

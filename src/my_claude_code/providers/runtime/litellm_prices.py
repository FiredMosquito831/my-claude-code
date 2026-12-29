"""LiteLLM's price map as a second live pricing source, behind a toggle.

``model_prices_and_context_window.json`` is the widest published price table
there is -- 3,850 keys at the pinned commit, against models.dev's per-provider
buckets -- and it is the only one of the three sources that publishes a
*reasoning* rate. It covers models.dev's misses, so it sits directly below the
models.dev rung and above the cross-provider vote.

It is **fetched, never baked**. §25 forbids a hardcoded price table, and a
2.3 MB JSON compiled into the wheel would be exactly that wearing a filename.
The file is fetched with the same discipline ``models_dev`` uses -- one
conditional GET, a strong ``ETag`` replayed as ``If-None-Match``, an atomic
write, freshness measured from the cache file's mtime so a ``304`` costs no
bytes -- and nothing at all happens unless the operator turns the source on.

Three traps, all of them measured, all of them handled here:

* **Units are the opposite of models.dev's.** LiteLLM publishes USD per *single
  token* (``claude-sonnet-4-5`` -> ``input_cost_per_token: 3e-06``); models.dev
  publishes USD per *million*. Normalisation happens here, at the fetcher, so
  no call site can ship a 1,000,000x error.
* **A key's prefix is not its provider.** 598 of the keys are bare and 3,220 are
  slashed at depths of one to four, and bare ``gemini-2.5-pro`` is the *Vertex*
  entry (``litellm_provider: vertex_ai-language-models``). Splitting a key on
  ``/`` to infer a provider would price a Google route from Vertex's card. The
  entry's own ``litellm_provider`` field is read instead, and a bare key is
  accepted only when it agrees with the routed provider.
* **``main`` is not stable.** The raw URL is Fastly-cached for five minutes,
  the file changes about a hundred times a week, and it has served broken JSON
  for a twenty-minute window in the past. Every refresh must pass LiteLLM's own
  integrity check -- a minimum entry count, and no shrink past half the copy
  already on disk -- before it may replace anything; a payload that fails it is
  discarded and the cache is kept. Where there is no cache to keep, the fetch
  falls back to a pinned immutable commit, which is what "SHA-pinned" buys: a
  floor that is a real artefact rather than a snapshot shipped in the package.
"""

import asyncio
import json
import math
import os
import re
import threading
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from my_claude_code.application.cost import (
    SOURCE_LITELLM,
    OneHourWriteRate,
    RateCard,
)
from my_claude_code.application.litellm_model_map import (
    LiteLLMCatalogue,
    LiteLLMModel,
    LiteLLMReasoning,
    LiteLLMStatement,
)
from my_claude_code.application.media_cost import (
    MediaRateCard,
    normalize_image_tier,
    normalize_video_resolution_tier,
)
from my_claude_code.application.model_metadata import (
    CATALOG_ONLY_NOTE,
    DeclaredModalities,
    ModelListingEvidence,
    ModelListingProvenance,
    ProviderModelDeclaration,
    ProviderModelInfo,
)
from my_claude_code.config.paths import config_dir_path
from my_claude_code.config.provider_registry import (
    CUSTOM_PROVIDER_ID_PREFIX,
    get_provider_registry,
    normalize_catalog_identifier,
)
from my_claude_code.config.settings import Settings, get_settings
from my_claude_code.core.model_ids import bare_model_id, candidate_ladder

from .catalogue_refresh import CatalogueRefreshCoordinator

#: The commit this integration was written and measured against. Immutable, so
#: it is the one URL that can never serve a half-written file, and it is the
#: floor a first fetch falls back to when ``main`` is unusable.
LITELLM_PINNED_COMMIT = "02522a5441a1aabc7791304a31a9cdcae6db4a37"

#: What the pinned commit actually served, for the record: 3,850 keys and
#: 2,336,737 bytes, measured 2026-09-07.
LITELLM_PINNED_ENTRY_COUNT = 3850

_RAW_BASE = "https://raw.githubusercontent.com/BerriAI/litellm"
_PRICES_FILENAME = "model_prices_and_context_window.json"

LITELLM_PRICES_URL = f"{_RAW_BASE}/main/{_PRICES_FILENAME}"
LITELLM_PINNED_URL = f"{_RAW_BASE}/{LITELLM_PINNED_COMMIT}/{_PRICES_FILENAME}"

#: The integrity floor, copied from LiteLLM's own loader. Well below the 3,850
#: at the pinned commit and far above anything a truncated body would parse to.
LITELLM_MIN_ENTRIES = 3_000

#: A refresh may not shrink the table past this fraction of what is on disk.
LITELLM_MAX_SHRINK_RATIO = 0.5

#: The shipped defaults, and nothing more. Since 7.32.0 both numbers are
#: settings -- ``LITELLM_CACHE_TTL_SECONDS`` and
#: ``LITELLM_FETCH_TIMEOUT_SECONDS`` -- read through the accessors below. They
#: stay here as the answer for a caller that has no settings to read.
LITELLM_CACHE_TTL_SECONDS = 24 * 60 * 60
LITELLM_FETCH_TIMEOUT_SECONDS = 10.0
LITELLM_CACHE_DIRNAME = "cache"
LITELLM_CACHE_FILENAME = "litellm-prices.json"

#: Keys that are not models. ``sample_spec`` is the schema documentation and
#: prices everything at zero, which would otherwise make an unknown model look
#: free -- the exact failure this whole feature exists to avoid.
_NON_MODEL_KEYS = frozenset({"sample_spec", "fallback_generalizations"})

#: LiteLLM field -> :class:`RateCard` field. Every value is USD per token
#: already, so the conversion below is identity; it is written out rather than
#: assumed so the *other* source's division by 1e6 has a visible counterpart.
_RATE_FIELDS: tuple[tuple[str, str], ...] = (
    ("input_cost_per_token", "input_price"),
    ("output_cost_per_token", "output_price"),
    ("cache_read_input_token_cost", "cache_read_price"),
    ("cache_creation_input_token_cost", "cache_write_price"),
    ("output_cost_per_reasoning_token", "reasoning_price"),
)


def litellm_cache_ttl_seconds() -> float:
    """How long the price table on disk counts as fresh, per the operator.

    Read per call, so a change on the Cost estimation card applies to the next
    refresh pass rather than to the next restart.
    """

    try:
        return float(get_settings().litellm_cache_ttl_seconds)
    except Exception:
        # Pricing a request must never fail because settings would not load.
        return float(LITELLM_CACHE_TTL_SECONDS)


def litellm_fetch_timeout_seconds() -> float:
    """How long one fetch of the price table may take, per the operator."""

    try:
        return float(get_settings().litellm_fetch_timeout_seconds)
    except Exception:
        return LITELLM_FETCH_TIMEOUT_SECONDS


def litellm_cache_path() -> Path:
    """Return the default on-disk cache path for the LiteLLM price map."""
    return config_dir_path() / LITELLM_CACHE_DIRNAME / LITELLM_CACHE_FILENAME


@dataclass(frozen=True, slots=True)
class LiteLLMPriceCache:
    """Parsed LiteLLM price map with freshness."""

    index: Mapping[str, Any]
    fetched_at: datetime
    fresh: bool
    etag: str | None = None
    source_url: str | None = None


def read_litellm_cache(path: Path | None = None) -> LiteLLMPriceCache | None:
    """Return the cached price map, or ``None`` when absent, corrupt or short."""
    cache_path = path if path is not None else litellm_cache_path()
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    index = payload.get("index")
    fetched_raw = payload.get("fetched_at")
    if not isinstance(index, dict) or not isinstance(fetched_raw, str):
        return None
    try:
        fetched_at = datetime.fromisoformat(fetched_raw)
    except ValueError:
        return None
    if fetched_at.tzinfo is None:
        fetched_at = fetched_at.replace(tzinfo=UTC)
    validated_at = _cache_file_mtime(cache_path) or fetched_at
    age = (datetime.now(UTC) - validated_at).total_seconds()
    etag = payload.get("etag")
    source = payload.get("source_url")
    return LiteLLMPriceCache(
        index=index,
        fetched_at=fetched_at,
        fresh=age < litellm_cache_ttl_seconds(),
        etag=etag if isinstance(etag, str) and etag else None,
        source_url=source if isinstance(source, str) and source else None,
    )


def _cache_file_mtime(cache_path: Path) -> datetime | None:
    try:
        return datetime.fromtimestamp(cache_path.stat().st_mtime, UTC)
    except OSError, OverflowError, ValueError:
        return None


def write_litellm_cache(
    index: Mapping[str, Any],
    path: Path | None = None,
    etag: str | None = None,
    source_url: str | None = None,
) -> Path:
    """Atomically persist the price map with its provenance."""
    cache_path = path if path is not None else litellm_cache_path()
    payload: dict[str, Any] = {
        "fetched_at": datetime.now(UTC).isoformat(),
        "index": index,
    }
    if etag:
        payload["etag"] = etag
    if source_url:
        payload["source_url"] = source_url
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_name(f".{cache_path.name}.{uuid.uuid4().hex}.tmp")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    temp_path.replace(cache_path)
    return cache_path


def payload_passes_integrity(
    payload: Any, previous: Mapping[str, Any] | None = None
) -> bool:
    """LiteLLM's own check: a floor on entries, and no halving of the table.

    The upstream loader applies exactly these two rules before it will accept a
    refresh, for exactly the reason we need them: the file is served from a
    five-minute Fastly cache off a branch that changes a hundred times a week,
    and a truncated or mid-write body parses as a small, valid JSON object.
    """
    if not isinstance(payload, dict):
        return False
    if len(payload) < LITELLM_MIN_ENTRIES:
        return False
    return not (previous and len(payload) < len(previous) * LITELLM_MAX_SHRINK_RATIO)


@dataclass(frozen=True, slots=True)
class LiteLLMFetch:
    """Outcome of one conditional GET against the price map."""

    index: Mapping[str, Any] | None = None
    etag: str | None = None
    not_modified: bool = False
    source_url: str | None = None


async def fetch_litellm_prices(
    etag: str | None = None, url: str = LITELLM_PRICES_URL
) -> LiteLLMFetch | None:
    """Conditionally fetch the price map; ``None`` silently on any failure."""
    headers = {"If-None-Match": etag} if etag else {}
    try:
        async with httpx.AsyncClient(
            timeout=litellm_fetch_timeout_seconds(), follow_redirects=True
        ) as client:
            response = await client.get(url, headers=headers)
            if response.status_code == 304:
                return LiteLLMFetch(not_modified=True, etag=etag, source_url=url)
            response.raise_for_status()
            payload = response.json()
            response_etag = response.headers.get("etag")
    except Exception as exc:
        logger.debug("LiteLLM price fetch failed silently: {}", exc)
        return None
    if not isinstance(payload, dict):
        return None
    return LiteLLMFetch(
        index=payload,
        etag=response_etag if isinstance(response_etag, str) else None,
        source_url=url,
    )


_refresh_coordinator: CatalogueRefreshCoordinator[bool] = CatalogueRefreshCoordinator()


def reset_litellm_refresh_state() -> None:
    """Clear LiteLLM single-flight & failure backoff state. Tests only."""

    _refresh_coordinator.reset()


async def _refresh_litellm_cache_once(cache_path: Path) -> bool:
    cached = await asyncio.to_thread(read_litellm_cache, cache_path)
    previous = cached.index if cached else None
    fetched = await fetch_litellm_prices(cached.etag if cached else None)
    if fetched is not None and fetched.not_modified:
        touched = _touch_litellm_cache(cache_path)
        if touched:
            _refresh_coordinator.record_success(cache_path)
        else:
            _refresh_coordinator.record_failure(cache_path, "touch_failed")
        return touched
    if fetched is not None and payload_passes_integrity(fetched.index, previous):
        stored = await asyncio.to_thread(_store, cache_path, fetched)
        if stored:
            _refresh_coordinator.record_success(cache_path)
        else:
            _refresh_coordinator.record_failure(cache_path, "write_failed")
        return stored
    if fetched is not None:
        logger.debug(
            "LiteLLM price payload rejected by the integrity check; keeping the cache"
        )
    if previous is not None:
        _refresh_coordinator.record_failure(
            cache_path,
            "integrity_rejected" if fetched is not None else "fetch_failed",
        )
        return False
    pinned = await fetch_litellm_prices(None, LITELLM_PINNED_URL)
    if pinned is None or not payload_passes_integrity(pinned.index, None):
        _refresh_coordinator.record_failure(cache_path, "pinned_fetch_failed")
        return False
    stored = await asyncio.to_thread(_store, cache_path, pinned)
    if stored:
        _refresh_coordinator.record_success(cache_path)
    else:
        _refresh_coordinator.record_failure(cache_path, "write_failed")
    return stored


async def refresh_litellm_cache(
    path: Path | None = None, *, force: bool = False
) -> bool:
    """Fetch, integrity-check and persist the price map with single-flight coalescing.

    A payload that fails the integrity check is discarded and whatever is on
    disk is kept: a stale price is a knowable error, a truncated table is a
    silent one. With nothing on disk to keep, the pinned immutable commit is
    tried once as the floor.

    Reading the copy on disk and writing the new one run on a worker thread
    (7.97.0, when a release first called this): each is a 2.3 MB JSON pass,
    measured at about 55 ms apiece, which the event loop would otherwise hold.
    """
    cache_path = path if path is not None else litellm_cache_path()
    return await _refresh_coordinator.run(
        cache_path,
        lambda: _refresh_litellm_cache_once(cache_path),
        respect_backoff=not force,
        backoff_result=False,
    )


def _store(cache_path: Path, fetched: LiteLLMFetch) -> bool:
    if fetched.index is None:
        return False
    try:
        write_litellm_cache(fetched.index, cache_path, fetched.etag, fetched.source_url)
    except OSError as exc:
        logger.debug("LiteLLM cache write failed silently: {}", exc)
        return False
    return True


def _touch_litellm_cache(cache_path: Path) -> bool:
    try:
        os.utime(cache_path, None)
    except OSError as exc:
        logger.debug("LiteLLM cache touch failed silently: {}", exc)
        return False
    return True


def litellm_metadata_enabled(settings: Settings) -> bool:
    """Whether LiteLLM metadata extraction is on (``MODEL_METADATA_LITELLM_ENABLED``)."""

    return bool(getattr(settings, "model_metadata_litellm_enabled", False))


def litellm_pricing_enabled(settings: Settings) -> bool:
    """Whether LiteLLM request billing is on (``COST_SOURCE_LITELLM_ENABLED``)."""

    return bool(getattr(settings, "cost_source_litellm_enabled", False))


def litellm_fetch_enabled(settings: Settings) -> bool:
    """Whether the single shared ``litellm-prices.json`` file should be fetched."""

    return litellm_metadata_enabled(settings) or litellm_pricing_enabled(settings)


def litellm_refresh_is_due(settings: Settings, path: Path | None = None) -> bool:
    """Whether the sweep should fetch: either LiteLLM toggle is on and cache is stale.

    ``MODEL_METADATA_LITELLM_ENABLED`` and ``COST_SOURCE_LITELLM_ENABLED`` share
    this single download. The freshness rule is :func:`read_litellm_cache`'s own
    -- the cache file's mtime against ``LITELLM_CACHE_TTL_SECONDS`` -- read from
    a ``stat`` so the question costs nothing next to parsing the JSON table.
    When both toggles are off, nothing is ever fetched.
    """

    if not litellm_fetch_enabled(settings):
        return False
    cache_path = path if path is not None else litellm_cache_path()
    try:
        mtime = cache_path.stat().st_mtime
    except OSError:
        return True
    age = datetime.now(UTC).timestamp() - mtime
    return age >= float(settings.litellm_cache_ttl_seconds)


def schedule_litellm_refresh(
    path: Path | None = None,
) -> asyncio.Task[bool] | None:
    """Fire-and-forget single-flight background refresh; respects failure backoff."""
    cache_path = path if path is not None else litellm_cache_path()
    return _refresh_coordinator.schedule(
        cache_path,
        lambda: _refresh_litellm_cache_once(cache_path),
        respect_backoff=True,
    )


def litellm_refresh_status(
    settings: Settings, path: Path | None = None
) -> dict[str, Any]:
    """Return non-blocking freshness and single-flight/backoff status."""

    metadata_on = litellm_metadata_enabled(settings)
    pricing_on = litellm_pricing_enabled(settings)
    enabled = metadata_on or pricing_on
    cache_path = path if path is not None else litellm_cache_path()
    mtime_dt = _cache_file_mtime(cache_path)
    present = mtime_dt is not None
    fresh = (
        present
        and mtime_dt is not None
        and (datetime.now(UTC) - mtime_dt).total_seconds()
        < float(settings.litellm_cache_ttl_seconds)
    )
    status = _refresh_coordinator.status(cache_path)
    status.update(
        {
            "enabled": enabled,
            "metadata_enabled": metadata_on,
            "pricing_enabled": pricing_on,
            "present": present,
            "fresh": fresh,
            "validated_at": None if mtime_dt is None else mtime_dt.timestamp(),
        }
    )
    return status


# --------------------------------------------------------------------------
# Lookup
# --------------------------------------------------------------------------


def _normalize_provider(name: str) -> str:
    """Reduce a provider name to letters and digits, lowercased.

    MCC spells it ``open_router``; LiteLLM spells it ``openrouter``. Neither is
    wrong and neither is going to change, so the comparison is made on the one
    thing they agree about.
    """
    return "".join(character for character in name.lower() if character.isalnum())


#: Explicit MCC provider id -> allowed LiteLLM ``litellm_provider`` names
#: (compared normalized against the head before the first ``-``, so
#: ``vertex_ai-language-models`` normalizes to ``vertexai`` and matches
#: ``vertex_ai``). Replaces bidirectional prefix matching so sibling accounts
#: sharing a prefix never cross-read each other (IV.24): ``opencode`` vs
#: ``opencode_go``, ``anthropic`` vs ``anthropic_google_cloud``, ``mistral`` vs
#: ``mistral_vibe``/``mistral_codestral``, ``ollama`` vs
#: ``ollama_chat``/``ollama_cloud``, and ``qwencloud`` vs ``qwencloud_coding``.
#: Audited against the live 2026-12-26 ``litellm-prices.json`` map.
LITELLM_PROVIDER_ALIASES: Mapping[str, frozenset[str]] = {
    # LiteLLM publishes a single DashScope catalogue (no separate CN bucket);
    # this is pricing/metadata only and never shares credentials or routing.
    "alibaba": frozenset({"dashscope"}),
    "alibaba_cn": frozenset({"dashscope"}),
    "alibaba_coding": frozenset(),
    "alibaba_coding_cn": frozenset(),
    "anthropic": frozenset({"anthropic"}),
    "anthropic_oauth": frozenset({"anthropic"}),
    "azure_openai": frozenset({"azure", "azure_text"}),
    "bedrock": frozenset({"bedrock", "bedrock_converse", "bedrock_mantle"}),
    "chatgpt_oauth": frozenset({"chatgpt"}),
    "cohere": frozenset({"cohere", "cohere_chat"}),
    "featherless": frozenset({"featherless_ai"}),
    "fireworks": frozenset({"fireworks_ai"}),
    "kimi": frozenset({"moonshot"}),
    "kimi_coding": frozenset(),
    "mistral_codestral": frozenset(),
    "mistral_vibe": frozenset(),
    "ollama": frozenset({"ollama"}),
    "ollama_cloud": frozenset(),
    "opencode": frozenset({"opencode"}),
    "opencode_go": frozenset({"opencode_go"}),
    "qwencloud_coding": frozenset(),
    "together": frozenset({"together_ai"}),
    "vercel": frozenset({"vercel_ai_gateway"}),
    "vertex": frozenset({"vertex_ai"}),
}

_LITELLM_PROVIDER_ALIASES_NORMALIZED: Mapping[str, frozenset[str]] = {
    provider_id: frozenset(_normalize_provider(name) for name in aliases)
    for provider_id, aliases in LITELLM_PROVIDER_ALIASES.items()
}


def resolve_custom_litellm_provider(
    provider_id: str,
    *,
    explicit_litellm_provider: str | None = None,
) -> str | None:
    """Return the operator-declared LiteLLM provider for a ``custom_*`` id.

    Never prefix-matches or guesses from display names (IV.24). Returns
    ``None`` for built-in providers and for custom providers that did not
    declare ``litellm_provider``.
    """

    if explicit_litellm_provider is not None:
        try:
            cleaned = normalize_catalog_identifier(
                explicit_litellm_provider, field_name="litellm_provider"
            )
        except ValueError:
            return None
        if cleaned is not None:
            return cleaned.lower()
    if not provider_id or not provider_id.startswith(CUSTOM_PROVIDER_ID_PREFIX):
        return None
    entry = get_provider_registry().get(provider_id)
    if entry is None or not entry.litellm_provider:
        return None
    return entry.litellm_provider.strip().lower() or None


def _allowed_litellm_providers(
    provider_id: str, *, provider_override: str | None = None
) -> frozenset[str]:
    """Return normalized allowed LiteLLM provider heads for ``provider_id``.

    Strict IV.24 isolation:
    - An explicit ``provider_override`` allows ONLY that exact normalized head.
    - A ``custom_*`` provider uses ONLY its explicit ``litellm_provider`` (else empty).
    - A provider listed in :data:`LITELLM_PROVIDER_ALIASES` uses ONLY that exact set
      (so ``mistral_vibe`` stays empty, ``opencode`` and ``opencode_go`` stay disjoint,
      and ``anthropic`` excludes ``anthropic_google_cloud``).
    - Any other built-in provider allows only exact self-match.
    """

    if provider_override is not None:
        try:
            cleaned = normalize_catalog_identifier(
                provider_override, field_name="litellm_provider"
            )
        except ValueError:
            return frozenset()
        if not cleaned:
            return frozenset()
        norm = _normalize_provider(cleaned.split("-", 1)[0])
        return frozenset({norm}) if norm else frozenset()

    routed_raw = provider_id.strip().lower()
    if not routed_raw:
        return frozenset()
    if routed_raw in _LITELLM_PROVIDER_ALIASES_NORMALIZED:
        return _LITELLM_PROVIDER_ALIASES_NORMALIZED[routed_raw]
    if routed_raw.startswith(CUSTOM_PROVIDER_ID_PREFIX):
        custom_name = resolve_custom_litellm_provider(routed_raw)
        if not custom_name:
            return frozenset()
        norm = _normalize_provider(custom_name.split("-", 1)[0])
        return frozenset({norm}) if norm else frozenset()
    norm = _normalize_provider(routed_raw)
    return frozenset({norm}) if norm else frozenset()


def _provider_agrees(routed_provider: str, entry_provider: Any) -> bool:
    """Whether a bare key's own provider is the provider we routed to.

    LiteLLM qualifies some provider names with a catalogue suffix
    (``vertex_ai-language-models``), so the head before the first hyphen is
    normalized and compared strictly -- exact self-match, an explicit entry
    in :data:`LITELLM_PROVIDER_ALIASES`, or an operator-declared
    ``litellm_provider`` on a ``custom_*`` record. No prefix heuristic is used,
    so sibling accounts such as ``opencode`` and ``opencode_go`` never
    cross-read each other (IV.24).
    """
    if not isinstance(entry_provider, str) or not entry_provider:
        return False
    routed_raw = routed_provider.strip().lower()
    routed = _normalize_provider(routed_raw)
    entry = _normalize_provider(entry_provider.split("-", 1)[0])
    if not routed or not entry:
        return False
    if routed_raw.startswith(CUSTOM_PROVIDER_ID_PREFIX):
        allowed = _allowed_litellm_providers(routed_raw)
        return bool(allowed) and entry in allowed
    if routed == entry:
        return True
    allowed = _LITELLM_PROVIDER_ALIASES_NORMALIZED.get(routed_raw)
    return allowed is not None and entry in allowed


def _rate_card(key: str, entry: Mapping[str, Any], label: str) -> RateCard | None:
    """Build a per-token rate card from one LiteLLM entry."""
    rates: dict[str, float | None] = {}
    for source_field, card_field in _RATE_FIELDS:
        value = entry.get(source_field)
        if isinstance(value, bool) or not isinstance(value, int | float):
            rates[card_field] = None
            continue
        # Already USD per single token. models.dev divides by 1e6 here; this
        # is the other half of the pair the unit test pins together.
        rates[card_field] = float(value)
    card = RateCard(
        source=SOURCE_LITELLM,
        tier_label=f"{label} ({key})",
        cache_write_1h=_one_hour_write_rate(key, entry, label),
        **rates,
    )
    return None if card.is_empty else card


#: 7.111.0: LiteLLM's 1-hour prompt-cache write rate, USD per token like every
#: other LiteLLM rate. Read beside ``cache_creation_input_token_cost`` (the
#: 5-minute rate); priced only for a request whose host reported 1-hour writes.
_ONE_HOUR_WRITE_FIELD = "cache_creation_input_token_cost_above_1hr"


def _one_hour_write_rate(
    key: str, entry: Mapping[str, Any], label: str
) -> OneHourWriteRate | None:
    value = entry.get(_ONE_HOUR_WRITE_FIELD)
    if isinstance(value, bool) or not isinstance(value, int | float) or value < 0:
        return None
    return OneHourWriteRate(
        price=float(value),
        source=SOURCE_LITELLM,
        label=f"LiteLLM, {label} ({key})",
    )


def _candidate_entries(
    index: Mapping[str, Any], provider_id: str, model_id: str
) -> Iterator[tuple[str, Mapping[str, Any], str]]:
    """Every entry that may price this route, as ``(key, entry, label)``, in order.

    Prefixed keys first -- 3,220 of the 3,850 keys are prefixed, so
    prefix-first is the higher-hit-rate order, and a key that names the
    provider needs no further agreement check. Then the bare rungs, each only
    when its own ``litellm_provider`` agrees with the routed provider.
    """
    routed = provider_id.strip().lower()
    bare = bare_model_id(model_id)
    normalized = _normalize_provider(routed)
    custom_explicit = (
        resolve_custom_litellm_provider(routed)
        if routed.startswith(CUSTOM_PROVIDER_ID_PREFIX)
        else None
    )
    aliases = sorted(LITELLM_PROVIDER_ALIASES.get(routed, ()))
    if custom_explicit:
        prefixes: tuple[str, ...] = tuple(
            dict.fromkeys((custom_explicit, _normalize_provider(custom_explicit)))
        )
    else:
        prefixes = tuple(dict.fromkeys((routed, normalized, *aliases)))

    for prefix in prefixes:
        if not prefix:
            continue
        for name in dict.fromkeys((model_id.strip().lower(), bare)):
            entry = index.get(f"{prefix}/{name}")
            if isinstance(entry, Mapping):
                yield f"{prefix}/{name}", entry, "prefixed key"

    for tier, candidate in candidate_ladder(model_id):
        if candidate in _NON_MODEL_KEYS:
            continue
        entry = index.get(candidate)
        if not isinstance(entry, Mapping):
            continue
        if not _provider_agrees(routed, entry.get("litellm_provider")):
            # The ``gemini-2.5-pro``-is-Vertex trap. A same-name row from
            # another seller is a different deployment at a different price,
            # and accepting it here would launder it into this provider's bill.
            continue
        yield candidate, entry, tier.name.lower()


def litellm_rate_card(
    provider_id: str, model_id: str, path: Path | None = None
) -> RateCard | None:
    """Return LiteLLM's rates for one routed (provider, model), or ``None``.

    Walks :func:`_candidate_entries` and answers with the first entry that
    states a token rate; a bare key must agree with the routed provider before
    its price is accepted.

    The map is the parsed copy :func:`_stored_map` keeps per file mark (7.97.0)
    -- the same one the kind and display rungs read -- rather than a fresh
    parse of the 2.3 MB file for every priced request: until 7.97.0 nothing
    downloaded the file, so that parse never ran; now a release does.
    """
    stored = _stored_map(path if path is not None else litellm_cache_path())
    if stored is None:
        return None
    for key, entry, label in _candidate_entries(stored[1], provider_id, model_id):
        card = _rate_card(key, entry, label)
        if card is not None:
            return card
    return None


#: 7.69.0, media pricing: LiteLLM keys that price a media unit, and the
#: :class:`MediaRateCard` field each fills. Every value is used exactly as
#: published -- USD per image, per character, per second, or per audio token
#: -- and each unit rate is read by ``application.media_cost`` only for the
#: operation that unit measures. Names as LiteLLM's own cost map and docs
#: spell them (see the M9 research notes); nothing here converts a unit.
_MEDIA_RATE_FIELDS: tuple[tuple[str, str], ...] = (
    ("output_cost_per_image", "per_image"),
    ("input_cost_per_character", "per_character"),
    ("input_cost_per_second", "per_input_second"),
    ("output_cost_per_second", "per_output_second"),
    ("input_cost_per_audio_token", "input_audio_price"),
    ("output_cost_per_audio_token", "output_audio_price"),
)

#: MM-3 (D7b): additional exact-unit LiteLLM media cost keys confirmed in the
#: live ``litellm-prices.json`` map. All values are USD per single published
#: unit (never converted, never scaled by ``1e6``). ``_CORE_PRICING_FIELDS``
#: below stays untouched so ``PR-D4``'s ``pricing_extended`` sidecar remains
#: byte-identical.
_EXTENDED_MEDIA_RATE_FIELDS: tuple[tuple[str, str], ...] = (
    ("ocr_cost_per_page", "per_page"),
    ("annotation_cost_per_page", "per_annotation_page"),
    ("input_cost_per_image", "per_input_image"),
    ("output_cost_per_pixel", "per_pixel"),
    ("output_cost_per_character", "per_output_character"),
    ("output_cost_per_video", "per_video"),
    ("input_cost_per_video_per_second", "per_input_video_second"),
    ("output_cost_per_video_per_second", "per_output_video_second"),
    ("input_cost_per_audio_per_second", "per_input_audio_second"),
    ("input_cost_per_request", "per_request"),
    ("input_cost_per_image_token", "input_image_token_price"),
    ("output_cost_per_image_token", "output_image_token_price"),
)

_VIDEO_SECOND_TIER_RE = re.compile(r"^output_cost_per_second_(\d+(?:p|k|K))$")
_IMAGE_TIER_RE = re.compile(r"^output_cost_per_image_(\d+(?:\.\d+)?[kK]|\d+)$")
_DURATION_KEY_RE = re.compile(r"^\d+s$", re.IGNORECASE)


def _positive_media_rate(value: Any) -> float | None:
    """Finite strictly-positive float (rejects bool, 0, negative, NaN, inf)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        return None
    return number


def _media_tier_rates(
    entry: Mapping[str, Any],
) -> tuple[
    dict[str, float] | None,
    dict[str, float] | None,
    float | None,
    dict[str, dict[str, float]] | None,
]:
    """Extract exact-tier LiteLLM media pricing maps without inventing tiers."""
    per_second_by_tier: dict[str, float] = {}
    per_image_by_tier: dict[str, float] = {}
    for field_name, raw in entry.items():
        if not isinstance(field_name, str):
            continue
        sec_match = _VIDEO_SECOND_TIER_RE.match(field_name)
        if sec_match is not None:
            tier = normalize_video_resolution_tier(sec_match.group(1))
            rate = _positive_media_rate(raw)
            if tier is not None and rate is not None:
                per_second_by_tier[tier] = rate
            continue
        img_match = _IMAGE_TIER_RE.match(field_name)
        if img_match is not None:
            tier = normalize_image_tier(img_match.group(1))
            rate = _positive_media_rate(raw)
            if tier is not None and rate is not None:
                per_image_by_tier[tier] = rate

    clip_raw = entry.get("output_cost_per_video_clip")
    per_video_clip = _positive_media_rate(clip_raw)
    per_video_clip_by_tier: dict[str, dict[str, float]] = {}
    if isinstance(clip_raw, Mapping):
        for dur_key, by_res in clip_raw.items():
            if not isinstance(dur_key, str) or not _DURATION_KEY_RE.match(
                dur_key.strip()
            ):
                continue
            if not isinstance(by_res, Mapping):
                continue
            cleaned_res: dict[str, float] = {}
            for res_key, res_val in by_res.items():
                res_tier = normalize_video_resolution_tier(res_key)
                res_rate = _positive_media_rate(res_val)
                if res_tier is not None and res_rate is not None:
                    cleaned_res[res_tier] = res_rate
            if cleaned_res:
                per_video_clip_by_tier[dur_key.strip().lower()] = cleaned_res

    return (
        per_second_by_tier or None,
        per_image_by_tier or None,
        per_video_clip,
        per_video_clip_by_tier or None,
    )


def _media_card(key: str, entry: Mapping[str, Any], label: str) -> MediaRateCard | None:
    """A media rate card from one LiteLLM entry: its token card plus unit rates."""
    rates: dict[str, float | None] = {}
    for source_field, card_field in _MEDIA_RATE_FIELDS:
        value = entry.get(source_field)
        if isinstance(value, bool) or not isinstance(value, int | float):
            rates[card_field] = None
            continue
        rates[card_field] = float(value)
    for source_field, card_field in _EXTENDED_MEDIA_RATE_FIELDS:
        rates[card_field] = _positive_media_rate(entry.get(source_field))
    (
        per_second_by_tier,
        per_image_by_tier,
        per_video_clip,
        per_video_clip_by_tier,
    ) = _media_tier_rates(entry)
    card = MediaRateCard(
        source=SOURCE_LITELLM,
        tokens=_rate_card(key, entry, label),
        tier_label=f"{label} ({key})",
        per_second_by_tier=per_second_by_tier,
        per_image_by_tier=per_image_by_tier,
        per_video_clip=per_video_clip,
        per_video_clip_by_tier=per_video_clip_by_tier,
        **rates,
    )
    return None if card.is_empty else card


def litellm_media_card(
    provider_id: str, model_id: str, path: Path | None = None
) -> MediaRateCard | None:
    """LiteLLM's media rates for one routed (provider, model), or ``None``.

    The same candidate walk as :func:`litellm_rate_card`, over the same parsed
    copy; the first entry that states any token or unit rate answers.
    """
    stored = _stored_map(path if path is not None else litellm_cache_path())
    if stored is None:
        return None
    for key, entry, label in _candidate_entries(stored[1], provider_id, model_id):
        card = _media_card(key, entry, label)
        if card is not None:
            return card
    return None


# --------------------------------------------------------------------------
# 7.85.0: what the map states beside prices, for the kind and display ladders
# --------------------------------------------------------------------------


#: Declarative mapping of every boolean ``supports_*`` flag observed in
#: ``litellm-prices.json`` (75 keys, audited 2026-12-27) to its normalized
#: sidecar key name. Strict tri-state: absent or non-bool values are NEVER
#: coerced to ``False`` (IV.16).
_LITELLM_CAPABILITY_FLAGS: Mapping[str, str] = {
    "supports_adaptive_thinking": "supports_adaptive_thinking",
    "supports_all_json_schema_keywords": "supports_all_json_schema_keywords",
    "supports_anthropic_compaction": "supports_anthropic_compaction",
    "supports_anthropic_thinking_payload": "supports_anthropic_thinking_payload",
    "supports_assistant_prefill": "supports_assistant_prefill",
    "supports_audio_input": "supports_audio_input",
    "supports_audio_output": "supports_audio_output",
    "supports_bedrock_chat_completions_minimal_reasoning_effort": "supports_bedrock_chat_completions_minimal_reasoning_effort",
    "supports_bedrock_converse_cache_point": "supports_bedrock_converse_cache_point",
    "supports_bedrock_converse_reasoning_effort_block": "supports_bedrock_converse_reasoning_effort_block",
    "supports_bedrock_converse_tool_result_images": "supports_bedrock_converse_tool_result_images",
    "supports_bedrock_invoke_messages": "supports_bedrock_invoke_messages",
    "supports_bedrock_invoke_prompt": "supports_bedrock_invoke_prompt",
    "supports_bedrock_native_structured_output": "supports_bedrock_native_structured_output",
    "supports_bedrock_native_structured_output_by_default": "supports_bedrock_native_structured_output_by_default",
    "supports_bedrock_runtime_chat_completions_inline_reasoning": "supports_bedrock_runtime_chat_completions_inline_reasoning",
    "supports_bedrock_runtime_chat_completions_response_format": "supports_bedrock_runtime_chat_completions_response_format",
    "supports_bedrock_runtime_chat_completions_tools_with_reasoning": "supports_bedrock_runtime_chat_completions_tools_with_reasoning",
    "supports_bedrock_tool_cache_point": "supports_bedrock_tool_cache_point",
    "supports_between_tools_thinking": "supports_between_tools_thinking",
    "supports_box_questions": "supports_box_questions",
    "supports_computer_use": "supports_computer_use",
    "supports_continuation": "supports_continuation",
    "supports_continuous_language_detection": "supports_continuous_language_detection",
    "supports_embedding_dimensions": "supports_embedding_dimensions",
    "supports_embedding_image_input": "supports_embedding_image_input",
    "supports_fast_mode": "supports_fast_mode",
    "supports_forced_tool_use": "supports_forced_tool_use",
    "supports_function_calling": "supports_tool_calls",
    "supports_image_input": "supports_image_input",
    "supports_image_size": "supports_image_size",
    "supports_legacy_thinking": "supports_legacy_thinking",
    "supports_logit_bias": "supports_logit_bias",
    "supports_logprobs": "supports_logprobs",
    "supports_low_reasoning_effort": "supports_low_reasoning_effort",
    "supports_max_completion_tokens": "supports_max_completion_tokens",
    "supports_max_reasoning_effort": "supports_max_reasoning_effort",
    "supports_media_in_tool_response": "supports_media_in_tool_response",
    "supports_mid_conversation_system": "supports_mid_conversation_system",
    "supports_minimal_reasoning_effort": "supports_minimal_reasoning_effort",
    "supports_multimodal": "supports_multimodal",
    "supports_native_streaming": "supports_native_streaming",
    "supports_native_structured_output": "supports_native_structured_output",
    "supports_none_reasoning_effort": "supports_none_reasoning_effort",
    "supports_openai_prompt_cache_breakpoint": "supports_openai_prompt_cache_breakpoint",
    "supports_output_config": "supports_output_config",
    "supports_parallel_function_calling": "supports_parallel_tool_calls",
    "supports_parallel_tool_use_config": "supports_parallel_tool_use_config",
    "supports_part_media_resolution": "supports_part_media_resolution",
    "supports_pdf_input": "supports_pdf_input",
    "supports_per_turn_effort": "supports_per_turn_effort",
    "supports_persistent_reasoning": "supports_persistent_reasoning",
    "supports_prompt_cache_breakpoint": "supports_prompt_cache_breakpoint",
    "supports_prompt_caching": "supports_prompt_caching",
    "supports_reasoning": "supports_reasoning",
    "supports_regex_lookaround": "supports_regex_lookaround",
    "supports_response_schema": "supports_structured_output",
    "supports_sampling_params": "supports_sampling_params",
    "supports_search_tools_with_functions": "supports_search_tools_with_functions",
    "supports_service_tier": "supports_service_tier",
    "supports_speech_metadata": "supports_speech_metadata",
    "supports_speed": "supports_speed",
    "supports_stop_sequences": "supports_stop_sequences",
    "supports_stream_options": "supports_stream_options",
    "supports_system_messages": "supports_system_messages",
    "supports_thinking_block_binding": "supports_thinking_block_binding",
    "supports_thinking_cache_preservation": "supports_thinking_cache_preservation",
    "supports_tool_choice": "supports_tool_choice",
    "supports_tool_schema_defs": "supports_tool_schema_defs",
    "supports_tool_search": "supports_tool_search",
    "supports_url_context": "supports_url_context",
    "supports_video_input": "supports_video_input",
    "supports_vision": "supports_vision",
    "supports_web_search": "supports_web_search",
    "supports_xhigh_reasoning_effort": "supports_xhigh_reasoning_effort",
}

#: Dialect-hint fields captured into ``LiteLLMModel.dialect_hints`` (sidecar only).
_LITELLM_DIALECT_BOOL_HINTS: tuple[str, ...] = (
    "use_openai_responses_path",
    "uses_embed_content",
    "gemini_requires_thought_signature",
    "gemini_uses_thinking_level",
    "gemini_uses_v1alpha_api",
    "gemini_supports_media_resolution",
)
_LITELLM_DIALECT_STR_HINTS: tuple[str, ...] = ("token_count_tokenizer",)

#: Reasoning effort flag names parsed into ``LiteLLMReasoning.effort_flags``.
_LITELLM_EFFORT_FLAGS: tuple[tuple[str, str], ...] = (
    ("none", "supports_none_reasoning_effort"),
    ("minimal", "supports_minimal_reasoning_effort"),
    ("low", "supports_low_reasoning_effort"),
    ("medium", "supports_medium_reasoning_effort"),
    ("high", "supports_high_reasoning_effort"),
    ("xhigh", "supports_xhigh_reasoning_effort"),
    ("max", "supports_max_reasoning_effort"),
)

#: Fields already read by the core pricing / media rate cards (excluded from
#: ``pricing_extended`` so nothing is duplicated).
_CORE_PRICING_FIELDS = frozenset(
    {
        *(source for source, _target in _RATE_FIELDS),
        _ONE_HOUR_WRITE_FIELD,
        *(source for source, _target in _MEDIA_RATE_FIELDS),
    }
)

_CONTEXT_TIER_RE = re.compile(
    r"^(?P<base>.+?)_above_(?P<threshold>\d+k)_tokens(?:_(?P<tier>[a-z]+))?$"
)
_SERVICE_TIER_SUFFIXES: tuple[str, ...] = (
    "_batches",
    "_priority",
    "_flex",
    "_ultrafast",
    "_balanced",
    "_decisions",
)
_MULTIPLIER_KEYS = frozenset(
    {
        "fedramp_uplift_multiplier",
        "regional_endpoint_uplift_multiplier",
        "regional_processing_uplift_multiplier_eu",
        "regional_processing_uplift_multiplier_us",
        "background_completion_window_discount_multiplier_2h",
        "background_completion_window_discount_multiplier_8h",
    }
)
_SCHEDULE_KEYS = frozenset({"tiered_pricing", "off_peak_pricing", "scheduled_pricing"})
_TOOL_PRICING_KEYS = frozenset(
    {
        "search_context_cost_per_query",
        "google_maps_grounding_cost_per_query",
        "code_interpreter_cost_per_session",
        "input_cost_per_query",
        "input_cost_per_request",
        "cost_per_additional_result",
        "input_cost_per_text_message",
        "citation_cost_per_token",
        "guardrail_cost_per_unit",
    }
)
_OTHER_EXTENDED_PRICING_PREFIXES: tuple[str, ...] = (
    "cache_creation_input_token_cost_above_12hr",
    "cache_creation_input_token_cost_above_1hr",
    "explicit_cache_read_input_token_cost",
    "input_cost_per_token_cache_hit",
    "input_dbu_cost_per_token",
    "output_dbu_cost_per_token",
    "cost_per_second",
    "output_cost_per_billable_unit",
)


def _litellm_words(value: Any) -> tuple[str, ...] | None:
    """A published word list, lower-cased, de-duplicated and sorted, or ``None``.

    Every entry must be a non-empty string -- a list this cannot vouch for
    entirely states nothing -- and an empty list states nothing either.
    """

    if (
        type(value) is not list
        and type(value) is not tuple
        and (
            not isinstance(value, Sequence)
            or isinstance(value, str | bytes | bytearray)
        )
    ):
        return None
    words: set[str] = set()
    for entry in value:
        if type(entry) is not str and not isinstance(entry, str):
            return None
        stripped = entry.strip()
        if not stripped:
            return None
        words.add(stripped.lower())
    return tuple(sorted(words)) if words else None


def _litellm_ordered_words(value: Any) -> tuple[str, ...] | None:
    """A published word list, lower-cased, de-duplicated in published order."""

    if (
        type(value) is not list
        and type(value) is not tuple
        and (
            not isinstance(value, Sequence)
            or isinstance(value, str | bytes | bytearray)
        )
    ):
        return None
    seen: dict[str, None] = {}
    for entry in value:
        if type(entry) is not str and not isinstance(entry, str):
            return None
        stripped = entry.strip()
        if not stripped:
            return None
        seen[stripped.lower()] = None
    return tuple(seen) if seen else None


def _litellm_text(value: Any) -> str | None:
    if type(value) is not str and not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _litellm_bool(value: Any) -> bool | None:
    return value if type(value) is bool else None


def _litellm_positive_int(value: Any) -> int | None:
    """Return a positive integer from ``int`` or whole-number ``float``; ignore 0."""

    vtype = type(value)
    if vtype is int:
        return value if value > 0 else None
    if vtype is float:
        return (
            int(value)
            if math.isfinite(value) and value > 0 and value.is_integer()
            else None
        )
    if vtype is bool:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if (
        isinstance(value, float)
        and math.isfinite(value)
        and value > 0
        and value.is_integer()
    ):
        return int(value)
    return None


def _litellm_non_negative_number(value: Any) -> float | None:
    """Return a finite non-negative float verbatim (preserving literal ``0.0``)."""

    vtype = type(value)
    if vtype is float:
        return value if math.isfinite(value) and value >= 0 else None
    if vtype is int:
        return float(value) if value >= 0 else None
    if vtype is bool or not isinstance(value, int | float):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return None
    return number


_LITELLM_CAPABILITY_FLAG_KEYS = _LITELLM_CAPABILITY_FLAGS


def _litellm_capability_flags(entry: Mapping[str, Any]) -> dict[str, bool] | None:
    """Extract all declared boolean ``supports_*`` flags without coercing absences."""

    flags: dict[str, bool] = {}
    if len(entry) < len(_LITELLM_CAPABILITY_FLAG_KEYS):
        for source_key, value in entry.items():
            if type(value) is bool:
                normalized_key = _LITELLM_CAPABILITY_FLAG_KEYS.get(source_key)
                if normalized_key is not None:
                    flags[normalized_key] = value
    else:
        for source_key, normalized_key in _LITELLM_CAPABILITY_FLAG_KEYS.items():
            value = entry.get(source_key)
            if type(value) is bool:
                flags[normalized_key] = value
    return flags or None


def _litellm_reasoning(entry: Mapping[str, Any]) -> LiteLLMReasoning | None:
    """Extract LiteLLM reasoning metadata from one entry, or ``None`` if absent."""

    effort_levels = _litellm_ordered_words(entry.get("reasoning_effort_levels")) or ()
    default_effort = _litellm_text(entry.get("default_reasoning_effort"))
    if default_effort is not None:
        default_effort = default_effort.lower()
    mandatory = _litellm_bool(entry.get("thinking_always_on"))
    default_enabled = _litellm_bool(entry.get("thinking_on_by_default"))
    adaptive_thinking = _litellm_bool(entry.get("supports_adaptive_thinking"))
    effort_flags: dict[str, bool] = {}
    for level, source_key in _LITELLM_EFFORT_FLAGS:
        flag = _litellm_bool(entry.get(source_key))
        if flag is not None:
            effort_flags[level] = flag
    contexts = _litellm_ordered_words(entry.get("reasoning_contexts")) or ()
    modes = _litellm_ordered_words(entry.get("reasoning_modes")) or ()
    between_tools = _litellm_bool(entry.get("supports_between_tools_thinking"))
    cache_pres = _litellm_bool(entry.get("supports_thinking_cache_preservation"))
    persistent = _litellm_bool(entry.get("supports_persistent_reasoning"))
    ceiling = _litellm_text(entry.get("bedrock_output_config_effort_ceiling"))
    if ceiling is not None:
        ceiling = ceiling.lower()
    if (
        not effort_levels
        and default_effort is None
        and mandatory is None
        and default_enabled is None
        and adaptive_thinking is None
        and not effort_flags
        and not contexts
        and not modes
        and between_tools is None
        and cache_pres is None
        and persistent is None
        and ceiling is None
    ):
        return None
    return LiteLLMReasoning(
        effort_levels=effort_levels,
        default_effort=default_effort,
        mandatory=mandatory,
        default_enabled=default_enabled,
        adaptive_thinking=adaptive_thinking,
        effort_flags=effort_flags,
        contexts=contexts,
        modes=modes,
        between_tools_thinking=between_tools,
        thinking_cache_preservation=cache_pres,
        persistent_reasoning=persistent,
        effort_ceiling=ceiling,
    )


def _litellm_dialect_hints(entry: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract non-canonical routing/dialect hint fields from one LiteLLM entry."""

    hints: dict[str, Any] = {}
    for key in _LITELLM_DIALECT_BOOL_HINTS:
        flag = _litellm_bool(entry.get(key))
        if flag is not None:
            hints[key] = flag
    for key in _LITELLM_DIALECT_STR_HINTS:
        text = _litellm_text(entry.get(key))
        if text is not None:
            hints[key] = text
    return hints or None


def _bucket_put(
    buckets: dict[str, dict[str, Any]], bucket: str, key: str, value: Any
) -> None:
    target = buckets.get(bucket)
    if target is None:
        target = {}
        buckets[bucket] = target
    target[key] = value


_SKIP_KEY: tuple[str, ...] = ("skip",)
_PRICING_KEY_CLASS_MAX = 2048
_pricing_key_class: dict[str, tuple[str, ...]] = {}

_IMAGE_EXT_PREFIXES: tuple[str, ...] = (
    "output_cost_per_image",
    "input_cost_per_image",
    "output_cost_per_pixel",
    "input_cost_per_pixel",
    "cache_read_input_image_token_cost",
)
_VIDEO_EXT_PREFIXES: tuple[str, ...] = (
    "output_cost_per_video",
    "input_cost_per_video",
    "output_cost_per_second_",
)
_AUDIO_EXT_PREFIXES: tuple[str, ...] = (
    "input_cost_per_audio_per_second",
    "output_cost_per_character",
    "cache_read_input_audio_token_cost",
    "cache_creation_input_audio_token_cost",
    "input_cost_per_audio_token_",
)


def _classify_pricing_key(key: str) -> tuple[str, ...]:
    """Classify one LiteLLM entry key once (pure function of key string)."""

    cached = _pricing_key_class.get(key)
    if cached is not None:
        return cached
    spec: tuple[str, ...]
    if key in _CORE_PRICING_FIELDS or key in _LITELLM_CAPABILITY_FLAGS:
        spec = _SKIP_KEY
    elif key in _SCHEDULE_KEYS:
        spec = ("sched", key)
    elif key in _MULTIPLIER_KEYS:
        spec = ("num", "multipliers", key)
    elif key in _TOOL_PRICING_KEYS:
        spec = ("tool", key)
    elif key.startswith(("ocr_cost_", "annotation_cost_")):
        spec = ("num", "document", key)
    elif key.startswith(_IMAGE_EXT_PREFIXES):
        spec = ("num", "image", key)
    elif key == "output_cost_per_video_clip":
        spec = ("video_clip", key)
    elif key.startswith(_VIDEO_EXT_PREFIXES):
        spec = ("num", "video", key)
    elif key.startswith(_AUDIO_EXT_PREFIXES):
        spec = ("num", "audio", key)
    elif "cost" not in key:
        spec = _SKIP_KEY
    else:
        match = _CONTEXT_TIER_RE.match(key)
        if match is not None:
            threshold = f"above_{match.group('threshold')}"
            tier = match.group("tier")
            inner_key = f"{match.group('base')}_{tier}" if tier else match.group("base")
            spec = ("ctx", threshold, inner_key)
        else:
            spec = _SKIP_KEY
            for suffix in _SERVICE_TIER_SUFFIXES:
                if key.endswith(suffix):
                    tier_name = suffix[1:]
                    base_name = key[: -len(suffix)]
                    spec = ("svc", tier_name, base_name)
                    break
            if spec is _SKIP_KEY and key.startswith(_OTHER_EXTENDED_PRICING_PREFIXES):
                spec = ("num", "other", key)
    if len(_pricing_key_class) < _PRICING_KEY_CLASS_MAX:
        _pricing_key_class[key] = spec
    return spec


def _litellm_pricing_extended(entry: Mapping[str, Any]) -> dict[str, Any] | None:
    """Classify extended LiteLLM pricing fields verbatim (no ``1e6`` scaling)."""

    buckets: dict[str, dict[str, Any]] = {}
    key_cache = _pricing_key_class
    for key, raw in entry.items():
        spec = key_cache.get(key)
        if spec is None:
            spec = _classify_pricing_key(key)
        kind = spec[0]
        if kind == "skip":
            continue
        if kind == "num":
            num = _litellm_non_negative_number(raw)
            if num is not None:
                _bucket_put(buckets, spec[1], spec[2], num)
        elif kind == "sched":
            if (
                type(raw) is dict or type(raw) is list or isinstance(raw, dict | list)
            ) and raw:
                _bucket_put(buckets, "schedules", spec[1], raw)
        elif kind == "tool":
            if isinstance(raw, dict) and raw:
                _bucket_put(buckets, "tools", spec[1], raw)
            else:
                num = _litellm_non_negative_number(raw)
                if num is not None:
                    _bucket_put(buckets, "tools", spec[1], num)
        elif kind == "video_clip":
            if isinstance(raw, dict) and raw:
                _bucket_put(buckets, "video", spec[1], raw)
            else:
                num = _litellm_non_negative_number(raw)
                if num is not None:
                    _bucket_put(buckets, "video", spec[1], num)
        elif kind == "ctx":
            num = _litellm_non_negative_number(raw)
            if num is not None:
                context_tiers = buckets.setdefault("context_tiers", {})
                tier_map = context_tiers.setdefault(spec[1], {})
                tier_map[spec[2]] = num
        elif kind == "svc":
            num = _litellm_non_negative_number(raw)
            if num is not None:
                service_tiers = buckets.setdefault("service_tiers", {})
                tier_map = service_tiers.setdefault(spec[1], {})
                tier_map[spec[2]] = num
    return buckets or None


def _litellm_modalities(entry: Mapping[str, Any]) -> DeclaredModalities | None:
    """Both halves from this one entry, or nothing (16 entries state only one)."""

    inputs = _litellm_words(entry.get("supported_modalities"))
    outputs = _litellm_words(entry.get("supported_output_modalities"))
    if inputs is None or outputs is None:
        return None
    return DeclaredModalities(inputs=inputs, outputs=outputs)


def _litellm_kind_words(entry: Mapping[str, Any]) -> tuple[str, ...] | None:
    """One entry's ``mode`` then its endpoints, as the coarse kind rung reads them."""

    words: list[str] = []
    mode = _litellm_text(entry.get("mode"))
    if mode is not None:
        words.append(mode.lower())
    words.extend(_litellm_words(entry.get("supported_endpoints")) or ())
    return tuple(words) or None


def litellm_model_facts(
    index: Mapping[str, Any], provider_id: str, model_id: str
) -> LiteLLMModel | None:
    """What LiteLLM's map states about one routed model, or ``None``. Never raises.

    The same candidate walk pricing uses (:func:`_candidate_entries`): a key
    naming the routed provider first, then a bare key only where its own
    ``litellm_provider`` agrees (exact/alias ``LITELLM_PROVIDER_ALIASES``,
    IV.24). Each statement comes from the first entry that makes it.
    """

    modalities: LiteLLMStatement[DeclaredModalities] | None = None
    words: LiteLLMStatement[tuple[str, ...]] | None = None
    endpoints: LiteLLMStatement[tuple[str, ...]] | None = None
    deprecation: LiteLLMStatement[str] | None = None
    max_input_tokens: LiteLLMStatement[int] | None = None
    max_output_tokens: LiteLLMStatement[int] | None = None
    replacement_model_id: LiteLLMStatement[str] | None = None
    deprecation_source: LiteLLMStatement[str] | None = None
    embedding_dimensions: LiteLLMStatement[int] | None = None
    prompt_cache_min_tokens: LiteLLMStatement[int] | None = None
    supported_regions: LiteLLMStatement[tuple[str, ...]] | None = None
    supported_audio_formats: LiteLLMStatement[tuple[str, ...]] | None = None
    source_url: LiteLLMStatement[str] | None = None
    alias_of: LiteLLMStatement[str] | None = None
    rpm: LiteLLMStatement[int] | None = None
    tpm: LiteLLMStatement[int] | None = None
    capability_flags: LiteLLMStatement[Mapping[str, bool]] | None = None
    reasoning: LiteLLMStatement[LiteLLMReasoning] | None = None
    dialect_hints: LiteLLMStatement[Mapping[str, Any]] | None = None
    pricing_extended: LiteLLMStatement[Mapping[str, Any]] | None = None
    try:
        for key, entry, label in _candidate_entries(index, provider_id, model_id):
            if modalities is None:
                pair = _litellm_modalities(entry)
                if pair is not None:
                    modalities = LiteLLMStatement(pair, key, label)
            if words is None:
                said = _litellm_kind_words(entry)
                if said is not None:
                    words = LiteLLMStatement(said, key, label)
            if endpoints is None:
                served = _litellm_words(entry.get("supported_endpoints"))
                if served is not None:
                    endpoints = LiteLLMStatement(served, key, label)
            if deprecation is None:
                day = _litellm_text(entry.get("deprecation_date"))
                if day is not None:
                    deprecation = LiteLLMStatement(day, key, label)
            if max_input_tokens is None:
                val = _litellm_positive_int(entry.get("max_input_tokens"))
                if val is not None:
                    max_input_tokens = LiteLLMStatement(val, key, label)
            if max_output_tokens is None:
                val = _litellm_positive_int(entry.get("max_output_tokens"))
                if val is not None:
                    max_output_tokens = LiteLLMStatement(val, key, label)
            if replacement_model_id is None:
                text = _litellm_text(entry.get("successor_model"))
                if text is not None:
                    replacement_model_id = LiteLLMStatement(text, key, label)
            if deprecation_source is None:
                text = _litellm_text(entry.get("deprecation_source"))
                if text is not None:
                    deprecation_source = LiteLLMStatement(text, key, label)
            if embedding_dimensions is None:
                val = _litellm_positive_int(entry.get("output_vector_size"))
                if val is not None:
                    embedding_dimensions = LiteLLMStatement(val, key, label)
            if prompt_cache_min_tokens is None:
                val = _litellm_positive_int(entry.get("prompt_cache_min_tokens"))
                if val is not None:
                    prompt_cache_min_tokens = LiteLLMStatement(val, key, label)
            if supported_regions is None:
                regions = _litellm_words(entry.get("supported_regions"))
                if regions is not None:
                    supported_regions = LiteLLMStatement(regions, key, label)
            if supported_audio_formats is None:
                formats = _litellm_words(entry.get("supported_audio_formats"))
                if formats is not None:
                    supported_audio_formats = LiteLLMStatement(formats, key, label)
            if source_url is None:
                text = _litellm_text(entry.get("source"))
                if text is not None:
                    source_url = LiteLLMStatement(text, key, label)
            if alias_of is None:
                text = _litellm_text(entry.get("alias_of"))
                if text is not None:
                    alias_of = LiteLLMStatement(text, key, label)
            if rpm is None:
                val = _litellm_positive_int(entry.get("rpm"))
                if val is not None:
                    rpm = LiteLLMStatement(val, key, label)
            if tpm is None:
                val = _litellm_positive_int(entry.get("tpm"))
                if val is not None:
                    tpm = LiteLLMStatement(val, key, label)
            if capability_flags is None:
                flags = _litellm_capability_flags(entry)
                if flags is not None:
                    capability_flags = LiteLLMStatement(flags, key, label)
            if reasoning is None:
                parsed_reasoning = _litellm_reasoning(entry)
                if parsed_reasoning is not None:
                    reasoning = LiteLLMStatement(parsed_reasoning, key, label)
            if dialect_hints is None:
                hints = _litellm_dialect_hints(entry)
                if hints is not None:
                    dialect_hints = LiteLLMStatement(hints, key, label)
            if pricing_extended is None:
                ext = _litellm_pricing_extended(entry)
                if ext is not None:
                    pricing_extended = LiteLLMStatement(ext, key, label)
    except Exception:
        return None
    if (
        modalities is None
        and words is None
        and endpoints is None
        and deprecation is None
        and max_input_tokens is None
        and max_output_tokens is None
        and replacement_model_id is None
        and deprecation_source is None
        and embedding_dimensions is None
        and prompt_cache_min_tokens is None
        and supported_regions is None
        and supported_audio_formats is None
        and source_url is None
        and alias_of is None
        and rpm is None
        and tpm is None
        and capability_flags is None
        and reasoning is None
        and dialect_hints is None
        and pricing_extended is None
    ):
        return None
    return LiteLLMModel(
        modalities=modalities,
        words=words,
        endpoints=endpoints,
        deprecation_date=deprecation,
        max_input_tokens=max_input_tokens,
        max_output_tokens=max_output_tokens,
        replacement_model_id=replacement_model_id,
        deprecation_source=deprecation_source,
        embedding_dimensions=embedding_dimensions,
        prompt_cache_min_tokens=prompt_cache_min_tokens,
        supported_regions=supported_regions,
        supported_audio_formats=supported_audio_formats,
        source_url=source_url,
        alias_of=alias_of,
        rpm=rpm,
        tpm=tpm,
        capability_flags=capability_flags,
        reasoning=reasoning,
        dialect_hints=dialect_hints,
        pricing_extended=pricing_extended,
    )


_map_lock = threading.Lock()
#: path -> (file mark, parsed index): one parse per on-disk generation, so a
#: page asking about every model reads the 2.3 MB file once, not per row.
_map_generations: dict[Path, tuple[str, Mapping[str, Any]]] = {}
_MAP_MAX_PATHS = 4
#: (path, file mark) -> {(provider_id, model_id): LiteLLMModel | None}
#: Bounded immutable per-generation facts cache so repeated lookups share one
#: extraction across pages/requests/sweeps and evict automatically on refresh.
_map_facts_cache: dict[
    tuple[Path, str], dict[tuple[str, str], LiteLLMModel | None]
] = {}
_MAP_FACTS_MAX_PER_GENERATION = 16_384
#: (path, file mark) -> frozenset of lowercased keys/tails with ``supports_reasoning: true``
_map_reasoning_keys_cache: dict[tuple[Path, str], frozenset[str]] = {}
#: path -> (file mark, ``fetched_at``) for the "Everything known" view (7.86.0).
_map_fetched_at: dict[Path, tuple[str, str | None]] = {}


def reset_litellm_model_map_cache() -> None:
    """Forget every parsed generation (tests; a new file is noticed anyway)."""

    with _map_lock:
        _map_generations.clear()
        _map_facts_cache.clear()
        _map_reasoning_keys_cache.clear()
        _map_fetched_at.clear()


def _litellm_file_mark(path: Path) -> str | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return f"{stat.st_mtime_ns}:{stat.st_size}"


def _stored_map(path: Path) -> tuple[str, Mapping[str, Any]] | None:
    mark = _litellm_file_mark(path)
    if mark is None:
        return None
    with _map_lock:
        cached = _map_generations.get(path)
        if cached is not None and cached[0] == mark:
            return cached
    cache = read_litellm_cache(path)
    if cache is None:
        return None
    stored = (mark, cache.index)
    with _map_lock:
        previous = _map_generations.get(path)
        if previous is not None and previous[0] != mark:
            _map_facts_cache.pop((path, previous[0]), None)
            _map_reasoning_keys_cache.pop((path, previous[0]), None)
        if path not in _map_generations and len(_map_generations) >= _MAP_MAX_PATHS:
            evicted_path = next(iter(_map_generations))
            evicted = _map_generations.pop(evicted_path)
            _map_facts_cache.pop((evicted_path, evicted[0]), None)
            _map_reasoning_keys_cache.pop((evicted_path, evicted[0]), None)
        _map_generations[path] = stored
    return stored


def _generation_facts_lookup(
    path: Path, mark: str, index: Mapping[str, Any], provider_id: str, model_id: str
) -> LiteLLMModel | None:
    gen_key = (path, mark)
    model_key = (provider_id, model_id)
    with _map_lock:
        bucket = _map_facts_cache.get(gen_key)
        if bucket is not None and model_key in bucket:
            return bucket[model_key]
    facts = litellm_model_facts(index, provider_id, model_id)
    with _map_lock:
        bucket = _map_facts_cache.get(gen_key)
        if bucket is None:
            bucket = {}
            _map_facts_cache[gen_key] = bucket
        if len(bucket) < _MAP_FACTS_MAX_PER_GENERATION:
            bucket[model_key] = facts
    return facts


def _reasoning_true_keys_for_generation(
    path: Path, mark: str, index: Mapping[str, Any]
) -> frozenset[str]:
    gen_key = (path, mark)
    with _map_lock:
        cached = _map_reasoning_keys_cache.get(gen_key)
        if cached is not None:
            return cached
    keys: set[str] = set()
    for raw_key, entry in index.items():
        if raw_key in _NON_MODEL_KEYS or not isinstance(raw_key, str):
            continue
        if not isinstance(entry, Mapping):
            continue
        if entry.get("supports_reasoning") is True:
            lowered = raw_key.strip().lower()
            if lowered:
                keys.add(lowered)
                tail = lowered.rsplit("/", 1)[-1]
                if tail:
                    keys.add(tail)
    frozen = frozenset(keys)
    with _map_lock:
        _map_reasoning_keys_cache[gen_key] = frozen
    return frozen


def litellm_model_supports_reasoning_hint(
    model_id: str, path: Path | None = None
) -> bool:
    """Whether cached LiteLLM explicitly marks ``model_id`` ``supports_reasoning=True``.

    Used strictly as a conservative negative-claim cross-check (never invents
    positive capabilities). Zero network calls; honours
    ``MODEL_METADATA_LITELLM_ENABLED`` and fails closed when disabled or absent.
    """
    try:
        if not litellm_metadata_enabled(get_settings()):
            return False
    except Exception:
        return False
    cache_path = path if path is not None else litellm_cache_path()
    stored = _stored_map(cache_path)
    if stored is None:
        return False
    mark, index = stored
    positive_keys = _reasoning_true_keys_for_generation(cache_path, mark, index)
    if not positive_keys:
        return False
    for _tier, candidate in candidate_ladder(model_id):
        lowered = candidate.strip().lower()
        if lowered and lowered in positive_keys:
            return True
    return False


def litellm_model_catalogue(
    settings: Settings, path: Path | None = None
) -> LiteLLMCatalogue | None:
    """LiteLLM's map bound for one listing or page (7.85.0; decoupled Obj 1 Q2).

    ``None`` -- which every consumer reads as "this rung does not exist" --
    unless ``MODEL_METADATA_LITELLM_ENABLED`` is on and its file is on disk
    and readable. Decoupled from ``COST_SOURCE_LITELLM_ENABLED``. The file's
    mark goes into the Models page's cache key, so a new map is a new page.
    """

    if not litellm_metadata_enabled(settings):
        return None
    cache_path = path if path is not None else litellm_cache_path()
    stored = _stored_map(cache_path)
    if stored is None:
        return None
    mark, index = stored

    def lookup(provider_id: str, model_id: str) -> LiteLLMModel | None:
        return _generation_facts_lookup(cache_path, mark, index, provider_id, model_id)

    return LiteLLMCatalogue(mark=mark, lookup=lookup)


def litellm_model_entries(
    settings: Settings, provider_id: str, model_id: str, path: Path | None = None
) -> tuple[str | None, tuple[tuple[str, Mapping[str, Any], str], ...]] | None:
    """Every LiteLLM entry that may describe this route, verbatim (7.86.0).

    For the Models page's "Everything known" view: the entries pricing's own
    walk (:func:`_candidate_entries`) meets, in its order, as
    ``(key, entry, match)``, with when the file was fetched. ``None`` exactly
    where :func:`litellm_model_catalogue` is -- ``MODEL_METADATA_LITELLM_ENABLED``
    off, or no readable file -- so the view never shows a map nothing else reads.
    """

    if not litellm_metadata_enabled(settings):
        return None
    cache_path = path if path is not None else litellm_cache_path()
    stored = _stored_map(cache_path)
    if stored is None:
        return None
    with _map_lock:
        known = _map_fetched_at.get(cache_path)
    if known is None or known[0] != stored[0]:
        cache = read_litellm_cache(cache_path)
        known = (stored[0], None if cache is None else cache.fetched_at.isoformat())
        with _map_lock:
            _map_fetched_at[cache_path] = known
    fetched_at = known[1]
    try:
        entries = tuple(_candidate_entries(stored[1], provider_id, model_id))
    except Exception:
        return fetched_at, ()
    return fetched_at, entries


def _litellm_is_deprecated(
    entry: Mapping[str, Any], *, today: date | None = None
) -> bool:
    """Whether ``entry`` carries a ``deprecation_date`` on or before ``today``."""

    raw = _litellm_text(entry.get("deprecation_date"))
    if raw is None or len(raw) < 10:
        return False
    try:
        dep_date = date.fromisoformat(raw[:10])
    except ValueError:
        return False
    cutoff = today if today is not None else datetime.now(UTC).date()
    return dep_date <= cutoff


def _litellm_price_per_million(value: Any) -> float | None:
    """Convert a LiteLLM USD-per-token scalar to USD-per-million; keep 0.0."""

    num = _litellm_non_negative_number(value)
    return None if num is None else num * 1_000_000.0


def litellm_discovery_infos(
    provider_id: str,
    *,
    provider_override: str | None = None,
    include_deprecated: bool = False,
    settings: Settings | None = None,
    path: Path | None = None,
    today: date | None = None,
) -> tuple[ProviderModelInfo, ...]:
    """Build offline S4 LiteLLM discovery infos for one provider.

    Respects ``MODEL_METADATA_LITELLM_ENABLED`` and strict ``IV.24`` isolation
    via :data:`LITELLM_PROVIDER_ALIASES` (so ``opencode`` never reads
    ``opencode_go``, ``mistral_vibe`` yields nothing, and ``anthropic`` never
    reads ``anthropic_google_cloud``). Skips deprecated rows by default
    (Obj 1 Q8=(a)). Every row carries :attr:`ModelListingProvenance.LITELLM`
    and :data:`CATALOG_ONLY_NOTE`. Zero outbound network calls.
    """

    effective_settings = settings
    if effective_settings is None:
        try:
            effective_settings = get_settings()
        except Exception:
            return ()
    if not litellm_metadata_enabled(effective_settings):
        return ()
    allowed = _allowed_litellm_providers(
        provider_id, provider_override=provider_override
    )
    if not allowed:
        return ()
    stored = _stored_map(path if path is not None else litellm_cache_path())
    if stored is None:
        return ()
    index = stored[1]
    seen: dict[str, ProviderModelInfo] = {}
    for raw_key in sorted(index):
        if raw_key in _NON_MODEL_KEYS or not isinstance(raw_key, str):
            continue
        entry = index.get(raw_key)
        if not isinstance(entry, Mapping):
            continue
        entry_provider_raw = _litellm_text(entry.get("litellm_provider"))
        if entry_provider_raw is None:
            continue
        entry_head = _normalize_provider(entry_provider_raw.split("-", 1)[0])
        if entry_head not in allowed:
            continue
        if not include_deprecated and _litellm_is_deprecated(entry, today=today):
            continue
        model_id = raw_key
        outer_prefix = f"{entry_provider_raw}/"
        if model_id.startswith(outer_prefix) and len(model_id) > len(outer_prefix):
            model_id = model_id[len(outer_prefix) :]
        if not model_id.strip() or model_id in seen:
            continue
        modalities = _litellm_modalities(entry)
        mode = _litellm_text(entry.get("mode"))
        endpoints = _litellm_words(entry.get("supported_endpoints"))
        retires_at = _litellm_text(entry.get("deprecation_date"))
        replacement = _litellm_text(entry.get("successor_model"))
        supports_vision = _litellm_bool(entry.get("supports_vision"))
        supports_tool_calls = _litellm_bool(entry.get("supports_function_calling"))
        declared = (
            ProviderModelDeclaration(
                modalities=modalities,
                model_type=mode.lower() if mode else None,
                endpoints=endpoints,
                tool_calls=supports_tool_calls,
                retires_at=retires_at,
            )
            if (
                modalities is not None
                or mode is not None
                or endpoints is not None
                or supports_tool_calls is not None
                or retires_at is not None
            )
            else None
        )
        seen[model_id] = ProviderModelInfo(
            model_id=model_id,
            supports_vision=supports_vision,
            context_length=_litellm_positive_int(entry.get("max_input_tokens")),
            max_output_tokens=_litellm_positive_int(entry.get("max_output_tokens")),
            input_price=_litellm_price_per_million(entry.get("input_cost_per_token")),
            output_price=_litellm_price_per_million(entry.get("output_cost_per_token")),
            listing=ModelListingEvidence(
                provenance=ModelListingProvenance.LITELLM,
                detail=f"litellm ({entry_provider_raw}) — {CATALOG_ONLY_NOTE}",
                retirement_at=retires_at,
                replacement_model_id=replacement,
                offered_by_default=True,
            ),
            declared=declared,
            published_row=json.dumps(
                dict(entry), ensure_ascii=True, separators=(",", ":"), sort_keys=True
            ),
        )
    return tuple(seen.values())


_CATALOG_MEDIA_MODES = frozenset(
    {
        "image",
        "image_generation",
        "image_edit",
        "image_variation",
        "video",
        "video_generation",
        "video_edit",
        "speech",
        "audio_speech",
        "transcription",
        "audio_transcription",
        "audio",
        "music",
        "music_generation",
        "music_generate",
        "sfx",
        "sfx_generate",
        "sound_effects",
        "ocr",
        "realtime",
    }
)
_CATALOG_MEDIA_OUTPUT_MODALITIES = frozenset(
    {"image", "video", "audio", "speech", "transcription", "music", "sfx"}
)


def list_litellm_catalog_providers(
    path: Path | None = None, *, today: date | None = None
) -> list[dict[str, Any]]:
    """Return read-only offline directory summaries for all cached LiteLLM providers."""

    stored = _stored_map(path if path is not None else litellm_cache_path())
    if stored is None:
        return []
    active_counts: dict[str, int] = {}
    deprecated_counts: dict[str, int] = {}
    media_counts: dict[str, int] = {}
    modes_by_provider: dict[str, set[str]] = {}
    outputs_by_provider: dict[str, set[str]] = {}
    for raw_key, entry in stored[1].items():
        if raw_key in _NON_MODEL_KEYS or not isinstance(entry, Mapping):
            continue
        provider_name = _litellm_text(entry.get("litellm_provider"))
        if provider_name is None:
            continue
        active_counts.setdefault(provider_name, 0)
        deprecated_counts.setdefault(provider_name, 0)
        media_counts.setdefault(provider_name, 0)
        modes = modes_by_provider.setdefault(provider_name, set())
        outputs = outputs_by_provider.setdefault(provider_name, set())
        if _litellm_is_deprecated(entry, today=today):
            deprecated_counts[provider_name] += 1
        else:
            active_counts[provider_name] += 1
        mode = _litellm_text(entry.get("mode"))
        mode_lower = mode.lower() if mode is not None else None
        if mode_lower is not None:
            modes.add(mode_lower)
        out_mods = _litellm_words(entry.get("supported_output_modalities"))
        out_mods_lower: tuple[str, ...] = ()
        if out_mods:
            out_mods_lower = tuple(str(item).lower() for item in out_mods)
            outputs.update(out_mods_lower)
        if (mode_lower is not None and mode_lower in _CATALOG_MEDIA_MODES) or any(
            item in _CATALOG_MEDIA_OUTPUT_MODALITIES for item in out_mods_lower
        ):
            media_counts[provider_name] += 1
    return [
        {
            "source": "litellm",
            "litellm_provider": name,
            "model_count": active_counts[name] + deprecated_counts[name],
            "media_count": media_counts[name],
            "active_model_count": active_counts[name],
            "deprecated_count": deprecated_counts[name],
            "modes": sorted(modes_by_provider[name]),
            "output_modalities": sorted(outputs_by_provider[name]),
        }
        for name in sorted(active_counts)
    ]


__all__ = [
    "LITELLM_MAX_SHRINK_RATIO",
    "LITELLM_MIN_ENTRIES",
    "LITELLM_PINNED_COMMIT",
    "LITELLM_PINNED_URL",
    "LITELLM_PRICES_URL",
    "LITELLM_PROVIDER_ALIASES",
    "LiteLLMPriceCache",
    "list_litellm_catalog_providers",
    "litellm_cache_path",
    "litellm_discovery_infos",
    "litellm_fetch_enabled",
    "litellm_media_card",
    "litellm_metadata_enabled",
    "litellm_model_catalogue",
    "litellm_model_entries",
    "litellm_model_facts",
    "litellm_model_supports_reasoning_hint",
    "litellm_pricing_enabled",
    "litellm_rate_card",
    "litellm_refresh_is_due",
    "litellm_refresh_status",
    "payload_passes_integrity",
    "read_litellm_cache",
    "refresh_litellm_cache",
    "reset_litellm_model_map_cache",
    "reset_litellm_refresh_state",
    "resolve_custom_litellm_provider",
    "schedule_litellm_refresh",
    "write_litellm_cache",
]

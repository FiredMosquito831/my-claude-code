"""models.dev metadata fallback for custom and thin built-in providers.

Fetches https://models.dev/api.json (10s timeout) and caches it at
``config_dir_path()/cache/models-dev.json`` with a ``fetched_at`` timestamp.
The cache is used when it is fresh (<24h); a stale cache is still used while a
background refresh is scheduled. Everything is fully silent when offline:
discovery never fails because models.dev is unreachable.

Refreshes are conditional. models.dev serves a strong ``ETag`` (and no
``Last-Modified``), so the stored ETag is replayed as ``If-None-Match`` and an
unchanged index answers ``304`` instead of re-downloading ~4.4 MB. A ``304``
leaves the payload on disk untouched and only stamps the file's mtime, which is
what freshness is measured from.
"""

import asyncio
import contextlib
import copy
import json
import os
import re
import sys
import threading
import uuid
from collections import Counter, OrderedDict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from loguru import logger

from my_claude_code.application.model_metadata import (
    CATALOG_ONLY_NOTE,
    DeclaredModalities,
    ModelListingEvidence,
    ModelListingProvenance,
    ModelReasoningCapability,
    ProviderModelDeclaration,
    ProviderModelInfo,
)
from my_claude_code.config.paths import config_dir_path
from my_claude_code.config.provider_registry import (
    CUSTOM_PROVIDER_ID_PREFIX,
    get_provider_registry,
    normalize_catalog_identifier,
)
from my_claude_code.config.settings import get_settings
from my_claude_code.core.model_ids import (
    STRIPPABLE_MODEL_ID_TAGS,
    ResolutionTier,
    candidate_ladder,
    normalize_candidates,
    retagged_model_ids,
    strip_model_id_tag,
)
from my_claude_code.core.reasoning import EFFORT_BY_VALUE, ReasoningEffort
from my_claude_code.core.version import package_version
from my_claude_code.providers.socks_deadline import bound_socks_handshake

from .catalogue_refresh import CatalogueRefreshCoordinator
from .litellm_prices import litellm_model_supports_reasoning_hint

MODELS_DEV_URL = "https://models.dev/api.json"
#: A refresh may not shrink the cached index past this fraction of its bucket
#: or model count (matches ``LITELLM_MAX_SHRINK_RATIO`` and
#: ``OPENROUTER_LIVE_MAX_SHRINK_RATIO``).
MODELS_DEV_MAX_SHRINK_RATIO = 0.5
#: The shipped defaults, and nothing more. Since 7.32.0 both numbers are
#: settings -- ``MODELS_DEV_CACHE_TTL_SECONDS`` and
#: ``MODELS_DEV_FETCH_TIMEOUT_SECONDS`` -- read through the two accessors
#: below. They stay here so a caller that has no settings (a test building a
#: cache record by hand) still gets the numbers this module shipped with.
MODELS_DEV_CACHE_TTL_SECONDS = 24 * 60 * 60
MODELS_DEV_FETCH_TIMEOUT_SECONDS = 10.0
MODELS_DEV_CACHE_DIRNAME = "cache"
MODELS_DEV_CACHE_FILENAME = "models-dev.json"


def models_dev_cache_ttl_seconds() -> float:
    """How long the cache on disk counts as fresh, per the operator.

    Read per call rather than captured at import: the refresh loop asks this
    question on every pass, so a change on the Model Config page applies to
    the next pass without a restart.
    """

    try:
        return float(get_settings().models_dev_cache_ttl_seconds)
    except Exception:
        # A catalogue refresh is never the reason a settings problem should
        # surface, and the shipped number is a correct answer.
        return float(MODELS_DEV_CACHE_TTL_SECONDS)


def models_dev_fetch_timeout_seconds() -> float:
    """How long one fetch of the catalogue may take, per the operator."""

    try:
        return float(get_settings().models_dev_fetch_timeout_seconds)
    except Exception:
        return MODELS_DEV_FETCH_TIMEOUT_SECONDS


def models_dev_cache_path() -> Path:
    """Return the default on-disk cache path for the models.dev index."""
    return config_dir_path() / MODELS_DEV_CACHE_DIRNAME / MODELS_DEV_CACHE_FILENAME


def models_dev_cache_generation() -> tuple[int, int] | None:
    """Return the ``(mtime_ns, size)`` of the index on disk, or ``None``.

    The same signature :func:`_read_models_dev_payload` keys its parse on, and
    the one the resolved-catalogue snapshot keys on: a refreshed index changes
    the ladder's answers without any provider publish, so a snapshot that did
    not see this move would keep serving the previous catalogue's numbers
    (8.21.0). Resolved through :func:`models_dev_cache_path`, so a caller that
    redirects the path redirects this too.

    Always a real ``stat``, even inside a pinned walk: the snapshot's honesty
    is exactly the check that notices a refresh landing mid-walk, and a pinned
    answer there would let the stale tuple be stored under the new inputs.
    """

    return _cache_generation(models_dev_cache_path())


#: The generation one catalogue walk is reading, as
#: ``(cache path, st_mtime, (st_mtime_ns, st_size))``. ``None`` outside a walk.
#:
#: The ladder asks models.dev a question per field per model -- context length,
#: output limit, vision, tool calls, five prices, modalities, kind -- and every
#: one of those lookups used to ``stat`` the index to key its memo. On a
#: 1 200-model catalogue that is ~10 000 file stats for one publication. Pinning
#: the generation for the walk turns them into one stat and makes every answer
#: in one document come from one revision of the index, which is what the
#: synchronous walk always did by accident: it never yielded, so nobody could
#: refresh the file underneath it.
_PINNED_GENERATION: ContextVar[
    tuple[Path, float | None, tuple[int, int] | None] | None
] = ContextVar("models_dev_pinned_generation", default=None)


@contextlib.contextmanager
def pinned_models_dev_generation(path: Path | None = None) -> Iterator[None]:
    """Hold one models.dev generation's answers for the duration of a walk.

    Per walk, never across walks: the pin is entered around one catalogue
    build and exits with it, so the next publication reads whatever the index
    says then. Staleness is unchanged -- the snapshot key re-stats the file
    outside the pin, and a refreshed index still invalidates the stored
    catalogue.

    A walk that ends without the file (fresh install, offline) pins absence:
    every lookup answers ``{}`` exactly as it would unpinned.
    """

    cache_path = path if path is not None else models_dev_cache_path()
    try:
        stat = cache_path.stat()
    except OSError:
        pinned: tuple[Path, float | None, tuple[int, int] | None] = (
            cache_path,
            None,
            None,
        )
    else:
        pinned = (cache_path, stat.st_mtime, (stat.st_mtime_ns, stat.st_size))
    token = _PINNED_GENERATION.set(pinned)
    try:
        yield
    finally:
        _PINNED_GENERATION.reset(token)


def _pinned_generation(
    cache_path: Path,
) -> tuple[Path, float | None, tuple[int, int] | None] | None:
    """The pin for this path, or ``None`` when this lookup is unpinned."""

    pinned = _PINNED_GENERATION.get()
    if pinned is None or pinned[0] != cache_path:
        return None
    return pinned


@dataclass(frozen=True, slots=True)
class ModelsDevCache:
    """Parsed models.dev cache payload with freshness."""

    index: Mapping[str, Any]
    fetched_at: datetime
    fresh: bool
    # The ``ETag`` models.dev served with this payload, replayed as
    # ``If-None-Match`` on the next refresh. ``None`` for a cache written
    # before ETags were stored, or by a response that carried none.
    etag: str | None = None
    # When the payload was last *confirmed current* upstream: the file's mtime,
    # which a ``304`` advances without rewriting 4.4 MB. Freshness is measured
    # from this, not from ``fetched_at``, or a validated-but-unchanged index
    # would look stale forever and schedule a refresh on every lookup.
    # ``fetched_at`` stays as the provenance of the bytes on disk.
    validated_at: datetime | None = None


#: How many distinct cache paths keep a parsed payload. One in production --
#: the config directory's -- and a handful in a test session; the bound exists
#: so a long-lived process that is pointed at many paths cannot accumulate a
#: 4.9 MB dictionary for each of them.
_PAYLOAD_CACHE_MAX_PATHS = 4

#: F-MEM-4: a byte budget across the parsed payloads kept alive, beside the
#: path count. One operator catalogue measured 28.06 MB parsed (tracemalloc)
#: from the 7.92 MB cache file -- 3.54x the source bytes -- so four paths held
#: up to ~112 MB. 64 MiB holds the live catalogue plus one alternate and
#: bounds the rest; evicting a path drops every index derived from it (they
#: share its strings and metadata by reference), and the next reader of that
#: path re-parses the same file to the same answers.
_PAYLOAD_CACHE_MAX_BYTES = 64 * 1024 * 1024
_PAYLOAD_ESTIMATE_PER_SOURCE_BYTE = 3.6

_payload_lock = threading.Lock()
#: path -> ((mtime_ns, size), parsed payload). Insertion-ordered, so the
#: oldest entry is the one evicted.
_payload_cache: dict[Path, tuple[tuple[int, int], dict[str, Any]]] = {}
#: path -> estimated parsed bytes of its cached payload (guarded by
#: _payload_lock). Kept beside the cache so the cached tuple's shape (read by
#: tests and the generation check) does not change.
_payload_sizes: dict[Path, int] = {}


def _cache_generation(cache_path: Path) -> tuple[int, int] | None:
    try:
        stat = cache_path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def _generation_for(cache_path: Path) -> tuple[int, int] | None:
    """``_cache_generation``, from the pinned walk when there is one."""

    pinned = _pinned_generation(cache_path)
    if pinned is not None:
        return pinned[2]
    return _cache_generation(cache_path)


def _read_models_dev_payload(cache_path: Path) -> dict[str, Any] | None:
    """The parsed cache file, parsed once per on-disk generation.

    The file is 4.9 MB and ``json.loads`` of it measured 147 ms. Ten index
    shapes are built from it -- reasoning, vision, tool calls, context length,
    five prices, the cross-provider table -- and until 6.62.0 each one read and
    parsed the whole file for itself, on the event loop, in the first requests
    after every restart: measured loop gaps of 336 ms on the TTFT path and
    1,108 ms during finalisation. Each shape still memoizes its own built
    index; what they now share is the parse.

    The returned mapping is handed out by reference and must be treated as
    read-only. Every builder walks it and copies out what it needs, which is
    what makes one shared parse safe.

    A parse whose file moves while it is in flight is returned to its caller
    and not memoized: it describes the generation it was read from, and the
    next read re-parses under the one that replaced it.
    """

    generation = _generation_for(cache_path)
    if generation is None:
        return None
    with _payload_lock:
        cached = _payload_cache.get(cache_path)
        if cached is not None and cached[0] == generation:
            return cached[1]
    # The store decision is about the file, never about the walk's pin: inside
    # a pinned walk a pinned value is the same before and after the parse, so a
    # refresh landing mid-read could not be noticed. This is a real ``stat``
    # either way.
    generation_before = _cache_generation(cache_path)
    try:
        text = cache_path.read_text(encoding="utf-8")
        payload = json.loads(text)
    except OSError, ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    # Re-stated after the read, not before: a refresh that lands mid-read would
    # otherwise be filed under the generation it replaced and served stale
    # until the next write. Inside a pinned walk this is the pinned generation
    # again, by design -- one document answers from one revision.
    generation_after = _generation_for(cache_path)
    if generation_after is None:
        return payload
    # Dropped, not stored, when the file itself moved during the parse: every
    # later reader would match the new generation and be served this payload
    # until the next write, a full TTL away. This caller keeps its parse; the
    # next read re-parses under the new generation.
    if _cache_generation(cache_path) != generation_before:
        return payload
    estimate = max(1, int(len(text) * _PAYLOAD_ESTIMATE_PER_SOURCE_BYTE))
    evicted: list[tuple[Path, object]] = []
    with _payload_lock:
        previous = _payload_cache.pop(cache_path, None)
        _payload_cache[cache_path] = (generation_after, payload)
        _payload_sizes[cache_path] = estimate
        if previous is not None and previous[0] != generation_after:
            # The path's own payload moved to a new generation: the indexes
            # derived from the older parse are forgotten with it.
            evicted.append((cache_path, previous[1].get("index")))
        while len(_payload_cache) > _PAYLOAD_CACHE_MAX_PATHS:
            old_path = next(iter(_payload_cache))
            _generation, old_payload = _payload_cache.pop(old_path)
            _payload_sizes.pop(old_path, None)
            evicted.append((old_path, old_payload.get("index")))
        total = sum(_payload_sizes.values())
        while total > _PAYLOAD_CACHE_MAX_BYTES and len(_payload_cache) > 1:
            old_path = next(iter(_payload_cache))
            if old_path == cache_path:
                break
            _generation, old_payload = _payload_cache.pop(old_path)
            total -= _payload_sizes.pop(old_path, 0)
            evicted.append((old_path, old_payload.get("index")))
    for old_path, old_index in evicted:
        _forget_derived_caches(old_path, old_index)
    return payload


def _forget_derived_caches(cache_path: Path, index: object) -> None:
    """F-MEM-4: drop every index (and answer) derived from one parsed payload.

    Called when a payload leaves _payload_cache (path cap or byte budget) or a
    path's generation is replaced: the derived indexes share the payload's
    strings and metadata dicts by reference, so dropping the payload alone
    would keep most of it alive through them. Every one of these is a pure
    cache rebuilt from the payload; the next question answers identically.
    """

    global _FLATTENED_CACHE, _field_answer_bytes, _display_fact_bytes
    if _FLATTENED_CACHE is not None and _FLATTENED_CACHE[0] is index:
        _FLATTENED_CACHE = None
    with _reasoning_index_lock:
        _reasoning_index_cache.pop(cache_path, None)
    with _cross_provider_index_lock:
        _cross_provider_index_cache.pop(cache_path, None)
    with _cross_provider_match_lock:
        _cross_provider_match_cache.pop(cache_path, None)
    with _raw_index_ids_lock:
        _raw_index_ids_cache.pop(cache_path, None)
    with _api_hosts_lock:
        _api_hosts_cache.pop(cache_path, None)
    with _api_endpoints_lock:
        _api_endpoints_cache.pop(cache_path, None)
    with _output_limit_index_lock:
        _output_limit_index_cache.pop(cache_path, None)
    with _rows_index_lock:
        _rows_index_cache.pop(cache_path, None)
    with _field_index_lock:
        for key in [k for k in _field_index_cache if k[0] == cache_path]:
            del _field_index_cache[key]
        for key in [k for k in _field_cross_index_cache if k[0] == cache_path]:
            del _field_cross_index_cache[key]
    with _FIELD_ANSWER_LOCK:
        for key in [k for k in _field_answer_cache if k[0] == cache_path]:
            _field_answer_bytes -= _answer_bytes(_field_answer_cache.pop(key))
    with _DISPLAY_FACT_LOCK:
        for key in [k for k in _display_fact_cache if k[0] == cache_path]:
            _display_fact_bytes -= _answer_bytes(_display_fact_cache.pop(key))


def _trim_path_cache_locked(cache: dict[Path, Any]) -> None:
    """F-MEM-4: keep at most _PAYLOAD_CACHE_MAX_PATHS distinct payload paths."""

    while len(cache) > _PAYLOAD_CACHE_MAX_PATHS:
        cache.pop(next(iter(cache)))


def _trim_field_cache_locked(cache: dict[tuple[Path, str], Any]) -> None:
    """F-MEM-4: the per-(path, field) indexes keep as many paths as payloads."""

    paths: list[Path] = []
    for path, _field_name in cache:
        if path not in paths:
            paths.append(path)
    while len(paths) > _PAYLOAD_CACHE_MAX_PATHS:
        old_path = paths.pop(0)
        for key in [k for k in cache if k[0] == old_path]:
            del cache[key]


_ANSWER_BYTES_WALK_MAX = 256


def _answer_bytes(value: object, depth: int = 0, seen: set[int] | None = None) -> int:
    """F-MEM-4: approximate retained bytes of one memoised answer."""

    if value is None or isinstance(value, bool | int | float):
        return 0
    if isinstance(value, str | bytes | bytearray):
        return sys.getsizeof(value)
    if depth >= 6:
        return 0
    visited = seen if seen is not None else set()
    ident = id(value)
    if ident in visited or len(visited) >= _ANSWER_BYTES_WALK_MAX:
        return 0
    visited.add(ident)
    total = sys.getsizeof(value)
    if isinstance(value, Mapping):
        for key, item in value.items():
            total += _answer_bytes(key, depth + 1, visited)
            total += _answer_bytes(item, depth + 1, visited)
    elif isinstance(value, list | tuple | set | frozenset):
        for item in value:
            total += _answer_bytes(item, depth + 1, visited)
    elif not callable(value) and not isinstance(value, type):
        attrs: dict[str, object] = {}
        raw = getattr(value, "__dict__", None)
        if isinstance(raw, dict):
            attrs.update(raw)
        for klass in type(value).__mro__:
            slots = getattr(klass, "__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for name in slots:
                if name in ("__dict__", "__weakref__") or name in attrs:
                    continue
                try:
                    attrs[name] = getattr(value, name)
                except AttributeError:
                    continue
        for item in attrs.values():
            total += _answer_bytes(item, depth + 1, visited)
    return total


def reset_models_dev_payload_cache() -> None:
    """Forget every parsed payload and every index derived from one. Tests only."""

    global _FLATTENED_CACHE, _field_answer_bytes, _display_fact_bytes
    with _payload_lock:
        _payload_cache.clear()
        _payload_sizes.clear()
    with _api_hosts_lock:
        _api_hosts_cache.clear()
    with _api_endpoints_lock:
        _api_endpoints_cache.clear()
    with _reasoning_index_lock:
        _reasoning_index_cache.clear()
    with _cross_provider_index_lock:
        _cross_provider_index_cache.clear()
    with _cross_provider_match_lock:
        _cross_provider_match_cache.clear()
    with _raw_index_ids_lock:
        _raw_index_ids_cache.clear()
    with _output_limit_index_lock:
        _output_limit_index_cache.clear()
    with _rows_index_lock:
        _rows_index_cache.clear()
    with _field_index_lock:
        _field_index_cache.clear()
        _field_cross_index_cache.clear()
    with _FIELD_ANSWER_LOCK:
        _field_answer_cache.clear()
        _field_answer_bytes = 0
    with _DISPLAY_FACT_LOCK:
        _display_fact_cache.clear()
        _display_fact_bytes = 0
    # The flattened index is derived from a payload; dropping the payloads
    # without dropping it would leave a derivative of a forgotten parse alive.
    _FLATTENED_CACHE = None


def reset_models_dev_refresh_state() -> None:
    """Clear models.dev single-flight & failure backoff state. Tests only."""

    _refresh_coordinator.reset()


def read_models_dev_cache(path: Path | None = None) -> ModelsDevCache | None:
    """Return the cached models.dev index, or None when absent/corrupt.

    The payload is shared (see :func:`_read_models_dev_payload`); the small
    record around it is rebuilt on every call, because ``fresh`` is a statement
    about the clock rather than about the bytes.
    """
    cache_path = path if path is not None else models_dev_cache_path()
    payload = _read_models_dev_payload(cache_path)
    if payload is None:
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
    raw_etag = payload.get("etag")
    validated_at = _cache_file_mtime(cache_path) or fetched_at
    age = (datetime.now(UTC) - validated_at).total_seconds()
    return ModelsDevCache(
        index=index,
        fetched_at=fetched_at,
        fresh=age < models_dev_cache_ttl_seconds(),
        etag=raw_etag if isinstance(raw_etag, str) and raw_etag else None,
        validated_at=validated_at,
    )


def _cache_file_mtime(cache_path: Path) -> datetime | None:
    try:
        return datetime.fromtimestamp(cache_path.stat().st_mtime, UTC)
    except OSError, OverflowError, ValueError:
        return None


def models_dev_provider_model_ids(
    provider: str, path: Path | None = None
) -> frozenset[str]:
    """Return the model ids models.dev publishes for one provider.

    Empty when the cache is missing or does not know the provider, so a caller
    can fall back to whatever it knows statically rather than losing models on
    a fresh install with no network.
    """

    cache = read_models_dev_cache(path)
    if cache is None:
        return frozenset()
    bucket = cache.index.get(provider)
    if not isinstance(bucket, Mapping):
        return frozenset()
    models = bucket.get("models")
    if not isinstance(models, Mapping):
        return frozenset()
    return frozenset(
        model_id for model_id in models if isinstance(model_id, str) and model_id
    )


def _custom_models_dev_entry_hints(
    provider_id: str,
) -> tuple[str | None, str | None]:
    """Return ``(base_url, explicit_models_dev_bucket)`` for ``custom_*`` entries.

    Returns ``(None, None)`` immediately for every built-in provider id so
    non-custom lookups never touch the registry and stay byte-identical (EC-2).
    """

    if not provider_id or not provider_id.startswith(CUSTOM_PROVIDER_ID_PREFIX):
        return (None, None)
    entry = get_provider_registry().get(provider_id)
    if entry is None:
        return (None, None)
    return (entry.base_url, entry.models_dev_bucket)


def _unambiguous_bucket_for_endpoint_in_index(
    index: Mapping[str, Any], base_url: str
) -> str | None:
    """Return the sole bucket matching canonical endpoint ``base_url``, else ``None``.

    Requires exact ``(scheme, host, effective_port, normalized_path)`` equality
    so a custom provider sharing a hostname on a different port or API base path
    never auto-binds to another provider's bucket (R-01 / N-A2).
    """

    wanted = _normalise_api_endpoint(base_url)
    if wanted is None:
        return None
    claimants: list[str] = []
    for bucket_id, bucket in index.items():
        if not isinstance(bucket_id, str) or not isinstance(bucket, Mapping):
            continue
        api = bucket.get("api")
        if not isinstance(api, str):
            continue
        if _normalise_api_endpoint(api) == wanted:
            claimants.append(bucket_id)
            if len(claimants) > 1:
                return None
    return claimants[0] if len(claimants) == 1 else None


def resolve_custom_catalog_bucket(
    provider_id: str,
    base_url: str | None = None,
    *,
    explicit_models_dev_bucket: str | None = None,
    explicit_litellm_provider: str | None = None,
    path: Path | None = None,
) -> str | None:
    """Resolve a custom provider's models.dev bucket strictly and unambiguously.

    Feeds INTO the existing metadata extraction ladder as an additive own-bucket
    resolution rung (Obj 1 Q3, overarching ladder rule) -- never bypassing live
    ``/models`` (rung 1-2) or reordering rungs.

    1. Explicit ``explicit_models_dev_bucket`` wins if set and valid.
    2. Otherwise resolves ``base_url`` through
       :func:`models_dev_provider_for_endpoint` ONLY when its canonical
       ``(scheme, host, effective_port, normalized_path)`` matches exactly one
       models.dev bucket (``len(claimants) == 1``). Host-only matches on a
       different scheme/port/path and ambiguous shared endpoints return ``None``
       (R-01 / N-A2 / IV.24).
    """

    del provider_id, explicit_litellm_provider
    if explicit_models_dev_bucket is not None:
        try:
            cleaned = normalize_catalog_identifier(
                explicit_models_dev_bucket, field_name="models_dev_bucket"
            )
        except ValueError:
            return None
        if cleaned is not None:
            return cleaned
    if not isinstance(base_url, str) or not base_url.strip():
        return None
    matched = models_dev_provider_for_endpoint(base_url, path=path)
    return matched[0] if matched is not None else None


_custom_alias_lock = threading.Lock()
#: Bounded memo keyed on ``(provider_id, registry_revision, cache_path, mtime)``
#: storing ``(bucket_id, is_auto_bound)`` including ``(None, False)`` misses so
#: unmatched custom lookups never re-scan endpoints.
_custom_alias_cache: dict[
    tuple[str, int, Path, float | None], tuple[str | None, bool]
] = {}
_CUSTOM_ALIAS_CACHE_MAX = 512


def _provider_bucket_binding_at(
    provider_id: str, cache_path: Path, mtime: float | None
) -> tuple[str | None, bool]:
    """Return ``(bucket_id, is_auto_bound)`` reusing ``(cache_path, mtime)``.

    Built-in providers and explicitly-bound ``custom_*`` entries always return
    ``is_auto_bound=False`` (100% bucket-exclusive). Only ``custom_*`` entries
    auto-matched by canonical exact endpoint return ``is_auto_bound=True`` so
    model IDs *absent* from that auto-matched bucket can fall back to the
    OpenRouter reference (tiers 5-6) and cross-provider vote (tiers 7-10).
    """

    alias = PROVIDER_ID_ALIASES.get(provider_id)
    if alias is not None:
        return alias, False
    if not provider_id or not provider_id.startswith(CUSTOM_PROVIDER_ID_PREFIX):
        return None, False
    registry = get_provider_registry()
    rev = registry.revision
    memo_key = (provider_id, rev, cache_path, mtime)
    with _custom_alias_lock:
        if memo_key in _custom_alias_cache:
            return _custom_alias_cache[memo_key]
    base_url, explicit_bucket = _custom_models_dev_entry_hints(provider_id)
    resolved: str | None
    is_auto_bound = False
    if explicit_bucket is not None:
        resolved = resolve_custom_catalog_bucket(
            provider_id,
            base_url,
            explicit_models_dev_bucket=explicit_bucket,
            path=cache_path,
        )
    elif not isinstance(base_url, str) or not base_url.strip():
        resolved = None
    else:
        wanted = _normalise_api_endpoint(base_url)
        if wanted is None or mtime is None:
            resolved = None
        else:
            claimants = _models_dev_api_endpoints_at(cache_path, mtime).get(wanted)
            resolved = (
                next(iter(claimants))
                if claimants is not None and len(claimants) == 1
                else None
            )
            is_auto_bound = resolved is not None
    binding = (resolved, is_auto_bound)
    with _custom_alias_lock:
        if len(_custom_alias_cache) >= _CUSTOM_ALIAS_CACHE_MAX:
            _custom_alias_cache.clear()
        _custom_alias_cache[memo_key] = binding
    return binding


def _provider_bucket_alias_at(
    provider_id: str, cache_path: Path, mtime: float | None
) -> str | None:
    """Resolve alias bucket id reusing an already-fetched ``(cache_path, mtime)``."""

    return _provider_bucket_binding_at(provider_id, cache_path, mtime)[0]


def _provider_bucket_binding(
    provider_id: str, path: Path | None = None
) -> tuple[str | None, bool]:
    """Return ``(bucket_id, is_auto_bound)`` for ``provider_id``."""

    alias = PROVIDER_ID_ALIASES.get(provider_id)
    if alias is not None:
        return alias, False
    if not provider_id or not provider_id.startswith(CUSTOM_PROVIDER_ID_PREFIX):
        return None, False
    cache_path = path if path is not None else models_dev_cache_path()
    return _provider_bucket_binding_at(provider_id, cache_path, _cache_mtime(cache_path))


def _provider_bucket_alias(provider_id: str, path: Path | None = None) -> str | None:
    """Resolve the alias bucket id for ``provider_id``, incl. unambiguous customs."""

    return _provider_bucket_binding(provider_id, path)[0]


def _memo_provider_key(provider_id: str, cache_path: Path | None) -> str:
    """Include custom bucket hint in memo keys so edits never read stale entries."""

    if not provider_id or not provider_id.startswith(CUSTOM_PROVIDER_ID_PREFIX):
        return provider_id
    alias = _provider_bucket_alias(provider_id, cache_path)
    return f"{provider_id}\x00{alias}" if alias else provider_id


def models_dev_discovery_infos(
    provider_id: str,
    *,
    bucket_override: str | None = None,
    include_deprecated: bool = False,
    path: Path | None = None,
) -> tuple[ProviderModelInfo, ...]:
    """Build offline S4 ``models.dev`` discovery infos for one provider.

    Reuses :func:`models_dev_provider_model_ids` and ``PR-D3`` lifecycle status:
    skips ``deprecated`` models by default (Obj 1 Q8=(a)) while keeping ``beta``
    and ``alpha`` rows visible with lifecycle tags. Every row carries
    :attr:`ModelListingProvenance.MODELS_DEV` and
    :data:`CATALOG_ONLY_NOTE`. Zero outbound network calls.
    """

    cache = read_models_dev_cache(path)
    if cache is None:
        return ()
    bucket_id = models_dev_bucket_id(
        cache.index, provider_id, bucket_override=bucket_override
    )
    if bucket_id is None:
        return ()
    bucket = cache.index.get(bucket_id)
    if not isinstance(bucket, Mapping):
        return ()
    models = bucket.get("models")
    if not isinstance(models, Mapping):
        return ()
    model_ids = models_dev_provider_model_ids(bucket_id, path=path)
    discovered: list[ProviderModelInfo] = []
    for model_id in sorted(model_ids):
        metadata = models.get(model_id)
        if not isinstance(metadata, Mapping):
            continue
        lifecycle = _models_dev_lifecycle_status(metadata)
        if not include_deprecated and lifecycle == "deprecated":
            continue
        parsed = _parse_models_dev_metadata(metadata)
        detail = f"models.dev ({bucket_id}) — {CATALOG_ONLY_NOTE}"
        if lifecycle in {"beta", "alpha", "deprecated"}:
            detail = f"{detail} [{lifecycle}]"
        inputs = _models_dev_input_modalities(metadata)
        outputs = _models_dev_output_modalities(metadata)
        modalities = (
            DeclaredModalities(inputs=inputs, outputs=outputs)
            if inputs is not None and outputs is not None
            else None
        )
        declared_type = _models_dev_non_empty_str(metadata.get("type"))
        declared = (
            ProviderModelDeclaration(
                modalities=modalities,
                model_type=declared_type.lower() if declared_type else None,
            )
            if (modalities is not None or declared_type is not None)
            else None
        )
        discovered.append(
            ProviderModelInfo(
                model_id=model_id,
                supports_vision=parsed.supports_vision,
                context_length=parsed.context_length,
                input_price=parsed.input_price,
                output_price=parsed.output_price,
                listing=ModelListingEvidence(
                    provenance=ModelListingProvenance.MODELS_DEV,
                    detail=detail,
                    offered_by_default=True,
                ),
                declared=declared,
                published_row=json.dumps(
                    dict(metadata),
                    ensure_ascii=True,
                    separators=(",", ":"),
                    sort_keys=True,
                ),
            )
        )
    return tuple(discovered)


_CATALOG_MEDIA_TYPES = frozenset(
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


def list_models_dev_catalog_providers(path: Path | None = None) -> list[dict[str, Any]]:
    """Return read-only offline directory summaries for all cached models.dev buckets."""

    cache = read_models_dev_cache(path)
    if cache is None:
        return []
    summaries: list[dict[str, Any]] = []
    for bucket_id in sorted(cache.index):
        bucket = cache.index.get(bucket_id)
        if not isinstance(bucket_id, str) or not isinstance(bucket, Mapping):
            continue
        models = bucket.get("models")
        if not isinstance(models, Mapping):
            models = {}
        active_count = 0
        deprecated_count = 0
        media_count = 0
        types_seen: set[str] = set()
        output_modalities: set[str] = set()
        for meta in models.values():
            if not isinstance(meta, Mapping):
                continue
            lifecycle = _models_dev_lifecycle_status(meta)
            if lifecycle == "deprecated":
                deprecated_count += 1
            else:
                active_count += 1
            mtype = _models_dev_non_empty_str(meta.get("type"))
            mtype_lower = mtype.lower() if mtype is not None else None
            if mtype_lower is not None:
                types_seen.add(mtype_lower)
            out_mods = _models_dev_output_modalities(meta)
            out_mods_lower: tuple[str, ...] = ()
            if out_mods:
                out_mods_lower = tuple(str(item).lower() for item in out_mods)
                output_modalities.update(out_mods_lower)
            if (mtype_lower is not None and mtype_lower in _CATALOG_MEDIA_TYPES) or any(
                item in _CATALOG_MEDIA_OUTPUT_MODALITIES for item in out_mods_lower
            ):
                media_count += 1
        env = bucket.get("env")
        env_list = (
            [item for item in env if isinstance(item, str) and item.strip()]
            if isinstance(env, list)
            else []
        )
        summaries.append(
            {
                "source": "models_dev",
                "bucket_id": bucket_id,
                "name": _models_dev_non_empty_str(bucket.get("name")) or bucket_id,
                "api": _models_dev_non_empty_str(bucket.get("api")),
                "npm": _models_dev_non_empty_str(bucket.get("npm")),
                "doc": _models_dev_non_empty_str(bucket.get("doc")),
                "env": env_list,
                "model_count": active_count + deprecated_count,
                "media_count": media_count,
                "active_model_count": active_count,
                "deprecated_count": deprecated_count,
                "types": sorted(types_seen),
                "output_modalities": sorted(output_modalities),
            }
        )
    return summaries


def models_dev_bucket_id(
    index: Mapping[str, Any],
    provider_id: str,
    *,
    bucket_override: str | None = None,
) -> str | None:
    """The bucket this provider's id names, directly or through the alias map.

    A direct hit wins, so an alias entry is only needed where the two ids
    genuinely differ -- the same order :func:`_provider_bucket_metadata` uses,
    now shared instead of restated. ``None`` means neither the id nor its alias
    names a bucket in this index, which is "nothing published" rather than "this
    provider is unknown".

    Exists because the surface reader used to skip this step: it read
    ``index[provider]`` raw, so ``opencode_go`` (models.dev's ``opencode-go``,
    in :data:`PROVIDER_ID_ALIASES`) was looked up under a name no bucket
    carries and every one of its models fell to the profile's floor. Every
    other reader in this module already resolved through the map; this makes
    the seventh agree with the six.
    """

    if bucket_override is not None:
        cleaned = bucket_override.strip()
        if cleaned and isinstance(index.get(cleaned), Mapping):
            return cleaned
        return None
    if not provider_id:
        return None
    if isinstance(index.get(provider_id), Mapping):
        return provider_id
    alias = PROVIDER_ID_ALIASES.get(provider_id)
    if alias and isinstance(index.get(alias), Mapping):
        return alias
    if provider_id.startswith(CUSTOM_PROVIDER_ID_PREFIX):
        base_url, explicit_bucket = _custom_models_dev_entry_hints(provider_id)
        if explicit_bucket is not None:
            return (
                explicit_bucket
                if isinstance(index.get(explicit_bucket), Mapping)
                else None
            )
        if base_url is not None:
            return _unambiguous_bucket_for_endpoint_in_index(index, base_url)
    return None


def models_dev_provider_npm_overrides(
    provider: str, path: Path | None = None
) -> dict[str, str]:
    """Return the per-model ``provider.npm`` overrides one bucket publishes.

    models.dev copies each provider's own registry, and a handful of gateways
    use a per-model ``provider: {npm: "..."}`` block to say this particular
    model is served by a different SDK -- which, for a gateway that fronts
    several APIs behind one base URL, is the same statement as "it is served
    on a different endpoint". OpenCode is the case this exists for: 56 of Zen's
    102 models carry the field, and it is the only *published* account of which
    of the four surfaces a model lives behind. Go publishes its own, different
    bucket (``opencode-go``, 37 models), and the two do not agree -- which is
    why :func:`models_dev_bucket_id` is the lookup and not a raw subscript.

    Read out of the document already on disk, and nothing is fetched -- the
    caller is on a request path. A missing or unknown bucket answers with an
    empty mapping, so the family's default surface stands rather than a model
    becoming unreachable because a cache file was absent.
    """

    cache = read_models_dev_cache(path)
    if cache is None:
        return {}
    bucket_id = models_dev_bucket_id(cache.index, provider)
    if bucket_id is None:
        return {}
    bucket = cache.index[bucket_id]
    models = bucket.get("models")
    if not isinstance(models, Mapping):
        return {}
    overrides: dict[str, str] = {}
    for model_id, metadata in models.items():
        if not isinstance(model_id, str) or not model_id:
            continue
        if not isinstance(metadata, Mapping):
            continue
        model_provider = metadata.get("provider")
        if not isinstance(model_provider, Mapping):
            continue
        npm = model_provider.get("npm")
        if isinstance(npm, str) and npm.strip():
            overrides[model_id] = npm.strip()
    return overrides


def write_models_dev_cache(
    index: Mapping[str, Any], path: Path | None = None, etag: str | None = None
) -> Path:
    """Atomically persist the models.dev index with a fetch timestamp."""
    cache_path = path if path is not None else models_dev_cache_path()
    payload: dict[str, Any] = {
        "fetched_at": datetime.now(UTC).isoformat(),
        "index": index,
    }
    if etag:
        payload["etag"] = etag
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = cache_path.with_name(f".{cache_path.name}.{uuid.uuid4().hex}.tmp")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    temp_path.replace(cache_path)
    with _api_hosts_lock:
        _api_hosts_cache.pop(cache_path, None)
    with _api_endpoints_lock:
        _api_endpoints_cache.pop(cache_path, None)
    return cache_path


_refresh_coordinator: CatalogueRefreshCoordinator[bool] = CatalogueRefreshCoordinator()
_on_refresh_lock = threading.Lock()
_on_refresh_callbacks: list[Callable[[Path], None]] = []


def register_on_refresh(callback: Callable[[Path], None]) -> Callable[[], None]:
    """Register a callback fired when models.dev is successfully refreshed."""

    with _on_refresh_lock:
        _on_refresh_callbacks.append(callback)

    def _unregister() -> None:
        with _on_refresh_lock, contextlib.suppress(ValueError):
            _on_refresh_callbacks.remove(callback)

    return _unregister


def _notify_models_dev_refreshed(cache_path: Path) -> None:
    with _on_refresh_lock:
        callbacks = tuple(_on_refresh_callbacks)
    for callback in callbacks:
        try:
            callback(cache_path)
        except Exception as exc:
            logger.debug(
                "models.dev on-refresh callback ignored: exc_type={}",
                type(exc).__name__,
            )


@dataclass(frozen=True, slots=True)
class ModelsDevFetch:
    """Outcome of one conditional GET against models.dev."""

    index: Mapping[str, Any] | None = None
    etag: str | None = None
    # True when the server answered 304: the cached payload is still current
    # and no body was transferred.
    not_modified: bool = False


def _models_dev_user_agent() -> str:
    return f"MyClaudeCode-Catalogue/{package_version()}"


def _models_dev_model_count(index: Mapping[str, Any]) -> int:
    total = 0
    for bucket in index.values():
        if isinstance(bucket, Mapping):
            models = bucket.get("models")
            if isinstance(models, Mapping):
                total += len(models)
    return total


def models_dev_payload_passes_integrity(
    payload: Any, previous: Mapping[str, Any] | None = None
) -> bool:
    """Reject a non-dict, empty payload, or one shrinking past half the cache."""
    if not isinstance(payload, Mapping) or not payload:
        return False
    if previous is None:
        return True
    if previous and len(payload) < len(previous) * MODELS_DEV_MAX_SHRINK_RATIO:
        return False
    previous_models = _models_dev_model_count(previous)
    return not (
        previous_models > 0
        and _models_dev_model_count(payload)
        < previous_models * MODELS_DEV_MAX_SHRINK_RATIO
    )


async def fetch_models_dev_index(etag: str | None = None) -> ModelsDevFetch | None:
    """Conditionally fetch the models.dev index; None silently on any failure.

    ``etag`` is the value stored beside the cached payload. models.dev sends
    ``Cache-Control: max-age=0, must-revalidate`` and no ``Last-Modified``, so
    ``If-None-Match`` is the only conditional request it honours.
    """
    headers = {
        "User-Agent": _models_dev_user_agent(),
        "Accept": "application/json",
    }
    if etag:
        headers["If-None-Match"] = etag
    try:
        async with bound_socks_handshake(
            httpx.AsyncClient(timeout=models_dev_fetch_timeout_seconds())
        ) as client:
            response = await client.get(MODELS_DEV_URL, headers=headers)
            if response.status_code == 304:
                return ModelsDevFetch(not_modified=True, etag=etag)
            response.raise_for_status()
            payload = response.json()
            response_etag = response.headers.get("etag")
    except Exception as exc:
        logger.debug("models.dev fetch failed silently: {}", exc)
        return None
    if not isinstance(payload, dict):
        return None
    return ModelsDevFetch(
        index=payload,
        etag=response_etag if isinstance(response_etag, str) else None,
    )


async def _refresh_models_dev_cache_once(cache_path: Path) -> bool:
    cached = read_models_dev_cache(cache_path)
    fetched = await fetch_models_dev_index(cached.etag if cached else None)
    if fetched is None:
        _refresh_coordinator.record_failure(cache_path, "fetch_failed")
        return False
    if fetched.not_modified:
        touched = _touch_models_dev_cache(cache_path)
        if touched:
            _refresh_coordinator.record_success(cache_path)
            _notify_models_dev_refreshed(cache_path)
        else:
            _refresh_coordinator.record_failure(cache_path, "touch_failed")
        return touched
    if fetched.index is None:
        _refresh_coordinator.record_failure(cache_path, "empty_index")
        return False
    if not models_dev_payload_passes_integrity(
        fetched.index, cached.index if cached is not None else None
    ):
        logger.debug(
            "models.dev payload rejected by the shrink guard; keeping the cache"
        )
        _refresh_coordinator.record_failure(cache_path, "integrity_rejected")
        return False
    try:
        write_models_dev_cache(fetched.index, cache_path, fetched.etag)
    except OSError as exc:
        logger.debug("models.dev cache write failed silently: {}", exc)
        _refresh_coordinator.record_failure(cache_path, type(exc).__name__)
        return False
    _refresh_coordinator.record_success(cache_path)
    _notify_models_dev_refreshed(cache_path)
    return True


async def refresh_models_dev_cache(
    path: Path | None = None, *, force: bool = False
) -> bool:
    """Fetch and persist the models.dev index with single-flight coalescing."""
    cache_path = path if path is not None else models_dev_cache_path()
    return await _refresh_coordinator.run(
        cache_path,
        lambda: _refresh_models_dev_cache_once(cache_path),
        respect_backoff=not force,
        backoff_result=False,
    )


def _touch_models_dev_cache(cache_path: Path) -> bool:
    """Record that an unchanged payload was revalidated, without rewriting it.

    Bumping the mtime is the whole point of the conditional GET: the 4.4 MB
    body stays on disk exactly as it was, and freshness (which reads the mtime)
    restarts. The parsed-index memos key on the same mtime, so they rebuild
    once per revalidation rather than on every lookup.
    """
    try:
        os.utime(cache_path, None)
    except OSError as exc:
        logger.debug("models.dev cache touch failed silently: {}", exc)
        return False
    with _api_hosts_lock:
        _api_hosts_cache.pop(cache_path, None)
    with _api_endpoints_lock:
        _api_endpoints_cache.pop(cache_path, None)
    return True


def schedule_models_dev_refresh(path: Path | None = None) -> asyncio.Task[bool] | None:
    """Fire-and-forget single-flight background refresh; respects failure backoff.

    Returns the shared task so a caller that has something to do when the fetch
    lands can await it (8.18.0, F4). ``None`` when there is no running loop to
    schedule on or when the target path is currently in failure backoff.
    """
    cache_path = path if path is not None else models_dev_cache_path()
    return _refresh_coordinator.schedule(
        cache_path,
        lambda: _refresh_models_dev_cache_once(cache_path),
        respect_backoff=True,
    )


def models_dev_refresh_status(path: Path | None = None) -> dict[str, Any]:
    """Return non-blocking freshness and single-flight/backoff status."""

    cache_path = path if path is not None else models_dev_cache_path()
    mtime_dt = _cache_file_mtime(cache_path)
    present = mtime_dt is not None
    fresh = (
        present
        and mtime_dt is not None
        and (datetime.now(UTC) - mtime_dt).total_seconds()
        < models_dev_cache_ttl_seconds()
    )
    status = _refresh_coordinator.status(cache_path)
    status.update(
        {
            "enabled": True,
            "present": present,
            "fresh": fresh,
            "validated_at": None if mtime_dt is None else mtime_dt.timestamp(),
        }
    )
    return status


@dataclass(frozen=True, slots=True)
class _ModelsDevModelMetadata:
    context_length: int | None
    input_price: float | None
    output_price: float | None
    supports_vision: bool | None


#: The flattened index, beside the exact index object it was flattened from.
#: A *strong* reference on purpose: identity is the key, so the object it names
#: must not be collected and have its identity reused by another dict while the
#: entry is live. It costs one extra reference to a mapping the payload cache
#: is already holding.
_FLATTENED_CACHE: (
    tuple[Mapping[str, Any], dict[str, _ModelsDevModelMetadata]] | None
) = None


def _flatten_index(index: Mapping[str, Any]) -> dict[str, _ModelsDevModelMetadata]:
    """Flatten models.dev providers, once per index rather than once per call.

    Measured on the reporting machine's 5 MB cache (222 providers, ~4,000
    models): the flatten itself costs **98-130 ms and does not depend on how
    many models the caller brought** -- 100 models and 3,000 models cost the
    same, because the work is the index, not the argument. A "Refresh models"
    sweep calls this once per provider, so twenty-three configured providers
    paid for twenty-three identical flattenings of the same unchanged
    dictionary: **2.8 s of held event loop**, which is exactly the F16 number
    in ``PR-DASHBOARD-PERF-SPEC.md``.

    The answer is a pure function of the index, and the index is a shared,
    never-mutated object owned by the payload cache -- so the second call for
    the same object returns the first call's answer. Nothing about the result
    changes; a different index (a refreshed cache, a test's own) is a different
    object and is flattened again.
    """

    global _FLATTENED_CACHE
    cached = _FLATTENED_CACHE
    if cached is not None and cached[0] is index:
        return cached[1]
    flattened = _flatten_index_uncached(index)
    _FLATTENED_CACHE = (index, flattened)
    return flattened


def _flatten_index_uncached(
    index: Mapping[str, Any],
) -> dict[str, _ModelsDevModelMetadata]:
    """Flatten models.dev providers into normalized model-id match keys.

    Used only as the fallback for a model whose own provider models.dev does
    not describe, which is most of what a gateway resells.

    Entries accumulate field by field rather than first-writer-wins. On the
    live 2026-08 index 3,757 model ids are claimed by more than one provider,
    so with `setdefault` the answer for a shared name was decided by whichever
    order models.dev happened to serialise its JSON -- including 234 ids whose
    providers disagree about whether the model reads images. Accumulating
    cannot remove anything and does not depend on that order for whether a
    field is populated at all.

    8.18.0 (Q4) stabilized ``supports_vision`` by withholding disputed values
    instead of letting JSON serialization order pick the first writer.
    PR-D1 (v8.96.23) extends that exact order-independent withhold rule to all
    four flattened fields (``supports_vision``, ``context_length``,
    ``input_price``, ``output_price``): two carriers that agree keep the value,
    one silent carrier and one stating carrier keep the stated value, and two
    carriers that state different values withhold ``None`` for that field,
    never resurrected by a later carrier.
    """
    flattened: dict[str, _ModelsDevModelMetadata] = {}
    disputed_vision: set[str] = set()
    disputed_context: set[str] = set()
    disputed_input_price: set[str] = set()
    disputed_output_price: set[str] = set()
    for provider_bucket in index.values():
        if not isinstance(provider_bucket, Mapping):
            continue
        models = provider_bucket.get("models")
        if not isinstance(models, Mapping):
            continue
        for model_id, metadata in models.items():
            if not isinstance(model_id, str) or not isinstance(metadata, Mapping):
                continue
            parsed = _parse_models_dev_metadata(metadata)
            for candidate in normalize_candidates(model_id):
                existing = flattened.get(candidate)
                if existing is None:
                    flattened[candidate] = parsed
                    continue
                merged, fields_disputed = _merge_accumulated(existing, parsed)
                if "supports_vision" in fields_disputed:
                    disputed_vision.add(candidate)
                if "context_length" in fields_disputed:
                    disputed_context.add(candidate)
                if "input_price" in fields_disputed:
                    disputed_input_price.add(candidate)
                if "output_price" in fields_disputed:
                    disputed_output_price.add(candidate)
                if (
                    candidate in disputed_vision
                    or candidate in disputed_context
                    or candidate in disputed_input_price
                    or candidate in disputed_output_price
                ):
                    merged = _ModelsDevModelMetadata(
                        context_length=(
                            None
                            if candidate in disputed_context
                            else merged.context_length
                        ),
                        input_price=(
                            None
                            if candidate in disputed_input_price
                            else merged.input_price
                        ),
                        output_price=(
                            None
                            if candidate in disputed_output_price
                            else merged.output_price
                        ),
                        supports_vision=(
                            None
                            if candidate in disputed_vision
                            else merged.supports_vision
                        ),
                    )
                flattened[candidate] = merged
    return flattened


def _merge_accumulated(
    existing: _ModelsDevModelMetadata, parsed: _ModelsDevModelMetadata
) -> tuple[_ModelsDevModelMetadata, frozenset[str]]:
    """Accumulate one more carrier's row, reporting every disputed field.

    ``existing`` and ``parsed`` are two rows for the same normalized id from
    two different models.dev buckets. Any field where both carriers state a
    non-``None`` value and the values differ is reported so the caller
    withholds it (``None``) order-independently.
    """

    merged = _merge_metadata(existing, parsed)
    disputed: set[str] = set()
    if (
        existing.supports_vision is not None
        and parsed.supports_vision is not None
        and existing.supports_vision != parsed.supports_vision
    ):
        disputed.add("supports_vision")
    if (
        existing.context_length is not None
        and parsed.context_length is not None
        and existing.context_length != parsed.context_length
    ):
        disputed.add("context_length")
    if (
        existing.input_price is not None
        and parsed.input_price is not None
        and existing.input_price != parsed.input_price
    ):
        disputed.add("input_price")
    if (
        existing.output_price is not None
        and parsed.output_price is not None
        and existing.output_price != parsed.output_price
    ):
        disputed.add("output_price")
    return merged, frozenset(disputed)


def _parse_models_dev_metadata(
    metadata: Mapping[str, Any],
) -> _ModelsDevModelMetadata:
    cost = metadata.get("cost")
    limit = metadata.get("limit")
    input_price = (
        _float_or_none(cost.get("input")) if isinstance(cost, Mapping) else None
    )
    output_price = (
        _float_or_none(cost.get("output")) if isinstance(cost, Mapping) else None
    )
    # models.dev's schema permits ``limit.context: 0`` and ``limit.output: 0``
    # despite its own error text claiming they must be positive. Measured on
    # the live 2026-08 feed: 132 models publish ``limit.context == 0`` and 195
    # publish ``limit.output == 0`` -- overwhelmingly image/video entries plus
    # real holes on ``vercel`` (91) and ``poe`` (44). Zero means "not
    # applicable / unknown" and must read as absent everywhere, never as a
    # ceiling of zero.
    context_length = (
        _positive_int_or_none(limit.get("context"))
        if isinstance(limit, Mapping)
        else None
    )
    return _ModelsDevModelMetadata(
        context_length=context_length,
        input_price=input_price,
        output_price=output_price,
        supports_vision=_accepts_image_input(metadata),
    )


def _accepts_image_input(metadata: Mapping[str, Any]) -> bool | None:
    """Read image support from a models.dev entry, or None when unstated."""
    modalities = metadata.get("modalities")
    if isinstance(modalities, Mapping):
        inputs = modalities.get("input")
        if isinstance(inputs, list):
            return any(
                isinstance(item, str) and item.strip().lower() == "image"
                for item in inputs
            )
    # Older entries predate ``modalities`` and only carry ``attachment``, which
    # is broader than images but is the only signal those rows have.
    attachment = metadata.get("attachment")
    return attachment if isinstance(attachment, bool) else None


def _float_or_none(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    return None


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def _positive_int_or_none(value: Any) -> int | None:
    """Read a limit, treating a non-positive published value as unreported."""
    parsed = _int_or_none(value)
    return parsed if parsed is not None and parsed > 0 else None


def _provider_bucket_metadata(
    index: Mapping[str, Any], provider_id: str | None
) -> dict[str, _ModelsDevModelMetadata]:
    """Parse just one provider's models, keyed the same way as the flat index.

    The flat index is every provider's models in one namespace, first writer
    wins, and the winner is decided by the order models.dev happens to serialise
    its JSON. On a 2026-08 snapshot 984 of 3,873 keys were claimed by more than
    one provider and 240 of those disagreed about whether the model can read
    images -- so a model could be told it was blind because a different
    provider hosts something with the same name.

    Looking here first makes a model's own provider the authority on it.
    """
    if not provider_id:
        return {}
    # MCC's provider ids and models.dev's do not always agree (open_router vs
    # openrouter, fireworks vs fireworks-ai, opencode_go vs opencode-go); the
    # alias map is the same one the reasoning-capability lookup uses, and
    # :func:`models_dev_bucket_id` is the one place that walks it.
    bucket_id = models_dev_bucket_id(index, provider_id)
    if bucket_id is None:
        return {}
    bucket = index[bucket_id]
    models = bucket.get("models")
    if not isinstance(models, Mapping):
        return {}
    scoped: dict[str, _ModelsDevModelMetadata] = {}
    for model_id, metadata in models.items():
        if not isinstance(model_id, str) or not isinstance(metadata, Mapping):
            continue
        parsed = _parse_models_dev_metadata(metadata)
        for candidate in normalize_candidates(model_id):
            scoped.setdefault(candidate, parsed)
    return scoped


def _match_metadata(
    table: Mapping[str, _ModelsDevModelMetadata], model_id: str
) -> _ModelsDevModelMetadata | None:
    """Longest normalized candidate wins, so the most specific name matches."""
    return next(
        (
            table[candidate]
            for candidate in sorted(
                normalize_candidates(model_id), key=len, reverse=True
            )
            if candidate in table
        ),
        None,
    )


def _prefer_own_provider(
    scoped: _ModelsDevModelMetadata | None,
    fallback: _ModelsDevModelMetadata | None,
) -> _ModelsDevModelMetadata | None:
    """Merge two matches field by field, the model's own provider winning.

    Not "scoped or fallback": a provider that publishes a model but describes
    it sparsely would then strip fields the flat index could still supply.
    Measured against the live 2026-08 index, choosing wholesale cost 11 models
    metadata they have today, which is a regression however much more correct
    the source is.

    Per field, the model's own provider is authoritative where it says
    anything at all, and a namesake elsewhere fills only the gaps.
    """
    if scoped is None:
        return fallback
    if fallback is None:
        return scoped
    return _merge_metadata(scoped, fallback)


def _merge_metadata(
    primary: _ModelsDevModelMetadata, secondary: _ModelsDevModelMetadata
) -> _ModelsDevModelMetadata:
    """Field-by-field merge of two known matches; ``primary`` wins each field."""
    return _ModelsDevModelMetadata(
        supports_vision=(
            primary.supports_vision
            if primary.supports_vision is not None
            else secondary.supports_vision
        ),
        context_length=primary.context_length or secondary.context_length,
        input_price=(
            primary.input_price
            if primary.input_price is not None
            else secondary.input_price
        ),
        output_price=(
            primary.output_price
            if primary.output_price is not None
            else secondary.output_price
        ),
    )


def enrich_model_infos(
    model_infos: Iterable[ProviderModelInfo],
    index: Mapping[str, Any],
    provider_id: str | None = None,
) -> tuple[ProviderModelInfo, ...]:
    """Fill models.dev metadata on model infos via name-normalized matching.

    The model's own provider is consulted first and the cross-provider index
    only as a fallback. Deliberately a fallback rather than a replacement: some
    models match only in another provider's bucket, and dropping that would
    take metadata away from models that have it today. Nothing loses
    information here -- some models stop being described by a namesake hosted
    somewhere else.
    """
    scoped = _provider_bucket_metadata(index, provider_id)
    flattened = _flatten_index(index)
    if not scoped and not flattened:
        return tuple(model_infos)
    enriched: list[ProviderModelInfo] = []
    for info in model_infos:
        metadata = _prefer_own_provider(
            _match_metadata(scoped, info.model_id),
            _match_metadata(flattened, info.model_id),
        )
        if metadata is None:
            enriched.append(info)
            continue
        enriched.append(
            replace(
                info,
                supports_vision=(
                    info.supports_vision
                    if info.supports_vision is not None
                    else metadata.supports_vision
                ),
                context_length=info.context_length or metadata.context_length,
                input_price=(
                    info.input_price
                    if info.input_price is not None
                    else metadata.input_price
                ),
                output_price=(
                    info.output_price
                    if info.output_price is not None
                    else metadata.output_price
                ),
            )
        )
    return tuple(enriched)


@dataclass(frozen=True, slots=True)
class ModelsDevEnrichment:
    """One discovery-time enrichment, and the fetch it is still waiting for.

    ``refresh`` is the fire-and-forget fetch this pass scheduled **because
    there was no cache at all**, and it is ``None`` in every other case: a
    cache that is present but stale schedules one too, and that one is not
    reported here because the catalogue it produced was already enriched from
    the bytes on disk. A caller that can cache may await it and run one more
    pass when it lands (8.18.0, F4); a caller that cannot simply ignores it.
    """

    infos: tuple[ProviderModelInfo, ...]
    refresh: asyncio.Task[bool] | None = None


async def enrich_provider_model_infos(
    model_infos: Iterable[ProviderModelInfo],
    path: Path | None = None,
    provider_id: str | None = None,
) -> ModelsDevEnrichment:
    """Enrich model infos from the models.dev cache; schedule a refresh.

    Never performs blocking network I/O: a missing or stale cache schedules a
    fire-and-forget refresh and the current infos pass through unchanged.

    8.18.0 (F4) reports the fetch it scheduled when the cache was **absent**,
    so the seam that caches the catalogue can run one more enrichment pass
    when it lands. Before that, a fresh install cached `supports_vision=None`
    (and every other unfilled field) for every generic provider until the next
    sweep -- `MODEL_DISCOVERY_REFRESH_SECONDS`, an hour -- while the Models
    page, which reads the ladder live, recovered the moment the fetch landed.
    The page and the agent catalogues therefore disagreed for that hour, which
    is the same class of defect this release is about.
    """
    infos = tuple(model_infos)
    cache = read_models_dev_cache(path)
    refresh: asyncio.Task[bool] | None = None
    if cache is None or not cache.fresh:
        refresh = schedule_models_dev_refresh(path)
        if cache is not None:
            # A stale cache still answered; re-running the pass when the fetch
            # lands would move values mid-hour for no measured reason.
            refresh = None
    if cache is None:
        return ModelsDevEnrichment(infos, refresh)
    return ModelsDevEnrichment(enrich_model_infos(infos, cache.index, provider_id))


# --------------------------------------------------------------------------
# Reasoning capability lookup (data + lookup only; no request-building code
# reads this yet — that is a later PR).
# --------------------------------------------------------------------------

# This project's provider ids don't always match models.dev's provider ids.
# This is the single place that maps one onto the other; extend it here, not
# with a parallel matcher elsewhere. Providers absent from this map are
# assumed to share their id with models.dev (checked first, so an alias entry
# is only needed when the ids genuinely differ).
PROVIDER_ID_ALIASES: dict[str, str] = {
    "open_router": "openrouter",
    "nvidia_nim": "nvidia",
    "fireworks": "fireworks-ai",
    "together": "togetherai",
    "novita": "novita-ai",
    "bedrock": "amazon-bedrock",
    "gemini": "google",
    "vertex": "google-vertex",
    "azure_openai": "azure",
    "cline": "cline-pass",
    "kimi_coding": "kimi-for-coding",
    "alibaba_cn": "alibaba-cn",
    "alibaba_coding": "alibaba-coding-plan",
    "alibaba_coding_cn": "alibaba-coding-plan-cn",
    "ollama_cloud": "ollama-cloud",
    "chatgpt_oauth": "openai",
    "anthropic_oauth": "anthropic",
    # 8.22.0: capability and limits only, never existence (NQ7/Q7). Antigravity
    # has no models.dev bucket of its own; its published roster is the only
    # existence source, and this alias must never be read as one.
    "antigravity_oauth": "google",
    "github_models": "github-copilot",
    "opencode_go": "opencode-go",
    "wafer": "wafer.ai",
    # Our KIMI_DEFAULT_BASE is https://api.moonshot.ai/v1, which is exactly
    # what models.dev files under "moonshotai" (name "Moonshot AI").
    "kimi": "moonshotai",
    # Our CLOUDFLARE_AI_REST_ROOT is https://api.cloudflare.com/client/v4 --
    # the Workers AI REST root, not the AI Gateway host
    # (gateway.ai.cloudflare.com) -- so "cloudflare-workers-ai" is the match.
    "cloudflare": "cloudflare-workers-ai",
    # models.dev files this host as "hyper" (name "Charm Hyper") with
    # ``api: https://hyper.charm.land/v1`` -- character-for-character the base
    # URL configured here -- so the bucket is the same product, not a
    # namesake. 31 of the 32 ids the live /v1/models publishes overlap it.
    "hypercharm": "hyper",
}

# Deliberately NOT aliased. These were audited against the live models.dev
# index and rejected as different products. An unknown provider means "behave
# exactly as today", so a wrong match is strictly worse than no match: it
# would inject another product's reasoning capability data.
#   llamacpp        -> llama          models.dev "llama" is Meta's hosted API;
#                                     llamacpp is a local server.
#   ollama          -> ollama-cloud   local Ollama serves whatever the user
#                                     pulled, not the cloud catalogue.
#   nararoute       -> orcarouter     unrelated service; name-distance artifact.
#   tokenrouter     -> openrouter     different company.
#   qwencloud       -> ebcloud        unrelated.
#   mistral_codestral -> mistral      investigated and refused, not deferred:
#                                     https://codestral.mistral.ai/v1/models
#                                     answers HTTP 404 ("no Route matched with
#                                     those values"), so the endpoint publishes
#                                     no model list and what it serves cannot
#                                     be verified. models.dev's "mistral" entry
#                                     holds exactly one codestral model,
#                                     "codestral-latest", reporting
#                                     reasoning=False. The alias would
#                                     therefore cover a single model, and the
#                                     only thing it would assert is a
#                                     SUPPRESSING claim (turn reasoning off)
#                                     about a deployment we cannot inspect.
#                                     Wrong in that direction is worse than
#                                     unknown, which behaves exactly as today.
# These six have no models.dev bucket at all: bai, commandcode, featherless,
# nous_portal, qwencloud_coding, sambanova. (No bucket's ``api`` names
# api.b.ai, so bai has no alias either.) (agnes used to be on this list;
# models.dev has since added an "agnes" bucket whose ``api`` is exactly
# AGNES_DEFAULT_BASE, so it resolves under its own id with no alias.) For
# them -- and only for them -- the approximate cross-provider tier below
# supplies an answer; see ``_cross_provider_match``. A provider that HAS a
# bucket is still never allowed to read outside it, because a wrong same-name
# row would then override its own provider's authoritative one.


def _single_tagged_variant[T](bucket: Mapping[str, T], model_id: str) -> T | None:
    """Find the one allow-list-tagged variant of an untagged ``model_id``.

    The reverse of :func:`strip_model_id_tag`: a user who configures
    ``foo`` should still match an index that only lists ``foo:free``. Used ONLY
    when exactly one such variant exists in this bucket -- with both
    ``foo:free`` and ``foo:nitro`` present, picking either would assert a
    variant the user did not write, so the answer stays unknown.

    Costs at most one dict lookup per allow-listed tag per candidate, so no
    side index is needed: this stays cheap enough to run per request.
    """
    for candidate in sorted(normalize_candidates(model_id), key=len, reverse=True):
        if ":" in candidate:
            # A query that already carries a tag is the forward case.
            continue
        matches = [
            bucket[key]
            for tag in sorted(STRIPPABLE_MODEL_ID_TAGS)
            for separator in (":", "-")
            if (key := f"{candidate}{separator}{tag}") in bucket
        ]
        if len(matches) > 1:
            return None
        if matches:
            return matches[0]
    return None


def _lookup_in_bucket_tiered[T](
    bucket: Mapping[str, T], model_id: str
) -> tuple[T, ResolutionTier] | None:
    """Find ``model_id`` in one provider bucket, reporting the rung that hit.

    Tier 3 is the id exactly as routed; tier 4 is the same id with its
    pricing/routing tag stripped, and is also where the reverse case (an
    untagged query against an index that only lists a tagged variant) lands.
    Never looks outside ``bucket``; an exact hit always beats either fallback,
    so "x" and "x:free" coexisting keep their own distinct entries.
    """
    stripped = strip_model_id_tag(model_id)
    rungs: tuple[tuple[ResolutionTier, frozenset[str]], ...] = (
        (ResolutionTier.MODELS_DEV_BUCKET_EXACT, normalize_candidates(model_id)),
        (
            ResolutionTier.MODELS_DEV_BUCKET_TAG_STRIPPED,
            normalize_candidates(stripped) if stripped is not None else frozenset(),
        ),
    )
    for tier, candidates in rungs:
        for candidate in sorted(candidates, key=len, reverse=True):
            found = bucket.get(candidate)
            if found is not None:
                return found, tier
    variant = _single_tagged_variant(bucket, model_id)
    if variant is None:
        return None
    return variant, ResolutionTier.MODELS_DEV_BUCKET_TAG_STRIPPED


_REFERENCE_TIER_FOR_BUCKET_TIER: dict[ResolutionTier, ResolutionTier] = {
    ResolutionTier.MODELS_DEV_BUCKET_EXACT: ResolutionTier.OPENROUTER_EXACT,
    ResolutionTier.MODELS_DEV_BUCKET_TAG_STRIPPED: (
        ResolutionTier.OPENROUTER_TAG_STRIPPED
    ),
}

REFERENCE_BUCKET_ID = "openrouter"
"""models.dev bucket consulted as the reference rung (tiers 5-6).

The largest curated catalogue in the index -- one editorial source describing
the model itself, rather than a modal value across strangers who merely share
its name. It sits below the provider's own answer and above the vote for
exactly that reason, and it is never consulted for OpenRouter itself, where
the same rows already ARE tier 3.
"""


def _lookup_in_reference_bucket[T](
    bucket: Mapping[str, T], model_id: str
) -> tuple[T, ResolutionTier] | None:
    """Find ``model_id`` in the reference catalogue, reporting tier 5 or 6.

    Tries the id as routed first, then the same id with its routing tag
    respelled: ``minimax/minimax-m3-free`` and ``minimax/minimax-m3:free`` are
    one routing variant of one model written by two gateways, and a respelling
    is still an exact match on the model -- the vendor and the model name are
    untouched, only the punctuation between the name and the tag differs. Only
    then does the tag come off, which is a genuine loosening and reports as
    such.
    """
    found = _lookup_in_bucket_tiered(bucket, model_id)
    if found is not None:
        return found[0], _REFERENCE_TIER_FOR_BUCKET_TIER[found[1]]
    for respelled in retagged_model_ids(model_id):
        alternative = _lookup_in_bucket_tiered(bucket, respelled)
        if alternative is not None:
            return (
                alternative[0],
                _REFERENCE_TIER_FOR_BUCKET_TIER[alternative[1]],
            )
    return None


def _reference_bucket[T](
    index: Mapping[str, Mapping[str, T]], provider_id: str
) -> Mapping[str, T] | None:
    """The reference catalogue, unless ``provider_id`` IS that catalogue."""
    if provider_id == REFERENCE_BUCKET_ID or (
        PROVIDER_ID_ALIASES.get(provider_id) == REFERENCE_BUCKET_ID
    ):
        return None
    return index.get(REFERENCE_BUCKET_ID)


def _lookup_in_bucket[T](bucket: Mapping[str, T], model_id: str) -> T | None:
    """The value half of :func:`_lookup_in_bucket_tiered`."""
    found = _lookup_in_bucket_tiered(bucket, model_id)
    return None if found is None else found[0]


def _parse_reasoning_capability(
    metadata: Mapping[str, Any],
) -> ModelReasoningCapability:
    """Parse ``reasoning``/``reasoning_options`` off one models.dev model entry."""
    raw_can_reason = metadata.get("reasoning")
    can_reason = raw_can_reason if isinstance(raw_can_reason, bool) else None

    # models.dev publishes no "reasoning cannot be disabled" flag today. Read
    # a conventional key so the field lights up the day one appears, and stay
    # None (unknown) otherwise -- a wrong mandatory=True would rewrite every
    # OFF request, so only an explicit True from the source may set it.
    # Parsed before the options check: a bare ``reasoning: true`` with no
    # options list hits the early return below and must still carry it.
    raw_mandatory = metadata.get("reasoning_mandatory")
    mandatory = raw_mandatory if isinstance(raw_mandatory, bool) else None

    options = metadata.get("reasoning_options")
    if not isinstance(options, list):
        # No (or malformed) options list: control styles are unknown, not
        # known-false. ``can_reason`` may still be known from the flag above.
        return ModelReasoningCapability(can_reason=can_reason, mandatory=mandatory)

    supports_effort = False
    supports_toggle = False
    supports_budget = False
    supported_efforts: frozenset[ReasoningEffort] | None = None
    for option in options:
        if not isinstance(option, Mapping):
            continue
        option_type = option.get("type")
        if option_type == "effort":
            supports_effort = True
            values = option.get("values")
            supported_efforts = (
                frozenset(
                    EFFORT_BY_VALUE[value]
                    for value in values
                    if isinstance(value, str) and value in EFFORT_BY_VALUE
                )
                if isinstance(values, list)
                else frozenset()
            )
        elif option_type == "toggle":
            supports_toggle = True
        elif option_type == "budget_tokens":
            supports_budget = True

    return ModelReasoningCapability(
        can_reason=can_reason,
        supports_effort_control=supports_effort,
        supports_toggle_control=supports_toggle,
        supports_budget_control=supports_budget,
        supported_efforts=supported_efforts,
        mandatory=mandatory,
    )


def _build_reasoning_index(
    index: Mapping[str, Any],
) -> dict[str, dict[str, ModelReasoningCapability]]:
    """Build ``{models.dev provider id: {normalized model id: capability}}``."""
    built: dict[str, dict[str, ModelReasoningCapability]] = {}
    for provider_id, bucket in index.items():
        if not isinstance(provider_id, str) or not isinstance(bucket, Mapping):
            continue
        models = bucket.get("models")
        if not isinstance(models, Mapping):
            continue
        per_model: dict[str, ModelReasoningCapability] = {}
        for model_id, metadata in models.items():
            if not isinstance(model_id, str) or not isinstance(metadata, Mapping):
                continue
            capability = _parse_reasoning_capability(metadata)
            for candidate in normalize_candidates(model_id):
                per_model.setdefault(candidate, capability)
        if per_model:
            built[provider_id] = per_model
    return built


_reasoning_index_lock = threading.Lock()
# Path -> (source mtime, built index) so a 4MB parse happens at most once per
# on-disk cache generation, not once per lookup/request.
_reasoning_index_cache: dict[Path, tuple[float, dict[str, dict[str, Any]]]] = {}


def _cached_reasoning_index_at(
    cache_path: Path, mtime: float | None
) -> dict[str, dict[str, ModelReasoningCapability]]:
    if mtime is None:
        return {}
    with _reasoning_index_lock:
        cached = _reasoning_index_cache.get(cache_path)
        if cached is not None and cached[0] == mtime:
            return cached[1]
    cache = read_models_dev_cache(cache_path)
    built = _build_reasoning_index(cache.index) if cache is not None else {}
    with _reasoning_index_lock:
        _reasoning_index_cache.pop(cache_path, None)
        _reasoning_index_cache[cache_path] = (mtime, built)
        _trim_path_cache_locked(_reasoning_index_cache)
    return built


def _cached_reasoning_index(
    path: Path | None,
) -> dict[str, dict[str, ModelReasoningCapability]]:
    cache_path = path if path is not None else models_dev_cache_path()
    return _cached_reasoning_index_at(cache_path, _cache_mtime(cache_path))


def model_reasoning_capability_from_models_dev(
    provider_id: str, model_id: str, path: Path | None = None
) -> ModelReasoningCapability | None:
    """Return the models.dev-reported reasoning capability, or None if unknown.

    None means "no data at all" (provider or model absent from the index),
    which is distinct from a returned :class:`ModelReasoningCapability` whose
    fields are individually ``None``/``False``. Reads the disk-cached index
    only (never the in-memory :class:`ProviderModelCache`), so this works
    before any admin refresh has ever run, and it is a pure, cheap, memoized
    lookup: safe to call per request.
    """
    return model_reasoning_capability_tiered(provider_id, model_id, path)[0]


def probed_capability_from_effort_enum(
    effort_enum: Sequence[str] | None,
) -> ModelReasoningCapability | None:
    """Build a Tier-0 capability override from a probed ``FACT_EFFORT_ENUM``.

    Maps valid :class:`ReasoningEffort` words (dropping non-rung tokens such as
    ``"none"``/``"off"``) into a positive effort-capable statement. Returns
    ``None`` when empty or when no token maps to a :class:`ReasoningEffort`.
    """
    if not effort_enum:
        return None
    efforts: set[ReasoningEffort] = set()
    for word in effort_enum:
        if not isinstance(word, str):
            continue
        member = EFFORT_BY_VALUE.get(word.strip().lower())
        if member is not None:
            efforts.add(member)
    if not efforts:
        return None
    return ModelReasoningCapability(
        can_reason=True,
        supports_effort_control=True,
        supported_efforts=frozenset(efforts),
    )


def overlay_probed_reasoning_capability(
    base_capability: ModelReasoningCapability | None,
    base_tiers: Mapping[str, ResolutionTier],
    probed_capability: ModelReasoningCapability | None,
) -> tuple[ModelReasoningCapability | None, dict[str, ResolutionTier]]:
    """Overlay a Tier-0 ``PROBED_DEPLOYMENT`` capability over catalog answers.

    Only non-``None`` fields on ``probed_capability`` replace the base values,
    and each overridden field is stamped with
    :attr:`ResolutionTier.PROBED_DEPLOYMENT`. Verified ``LEARNED`` 400/422
    refusals still narrow the host dialect downstream in ``reasoning_gating``.
    """
    tiers = dict(base_tiers)
    if probed_capability is None:
        return base_capability, tiers
    if base_capability is None:
        merged = probed_capability
    else:
        merged = merge_reasoning_capabilities(probed_capability, base_capability)
    for name in (*_BOOLEAN_CAPABILITY_FIELDS, "supported_efforts"):
        if getattr(probed_capability, name) is not None:
            tiers[name] = ResolutionTier.PROBED_DEPLOYMENT
    return merged, tiers


def _is_toggle_only(capability: ModelReasoningCapability) -> bool:
    return (
        capability.can_reason is True
        and capability.supports_effort_control is False
        and capability.supports_toggle_control is True
        and capability.supports_budget_control is False
    )


def _is_empty_reasoning_options(capability: ModelReasoningCapability) -> bool:
    return (
        capability.can_reason is True
        and capability.supports_effort_control is False
        and capability.supports_toggle_control is False
        and capability.supports_budget_control is False
    )


_peer_reasoning_index_lock = threading.Lock()
_peer_reasoning_index_cache: OrderedDict[
    Path,
    tuple[float | None, dict[str, tuple[tuple[str, ModelReasoningCapability], ...]]],
] = OrderedDict()


def _cached_peer_reasoning_index_at(
    cache_path: Path, mtime: float | None
) -> dict[str, tuple[tuple[str, ModelReasoningCapability], ...]]:
    with _peer_reasoning_index_lock:
        cached = _peer_reasoning_index_cache.get(cache_path)
        if cached is not None and cached[0] == mtime:
            _peer_reasoning_index_cache.move_to_end(cache_path)
            return cached[1]
    reasoning_index = _cached_reasoning_index_at(cache_path, mtime)
    grouped: dict[str, list[tuple[str, ModelReasoningCapability]]] = {}
    for bucket_id, bucket in reasoning_index.items():
        for model_key, capability in bucket.items():
            grouped.setdefault(model_key, []).append((bucket_id, capability))
    built = {key: tuple(rows) for key, rows in grouped.items()}
    with _peer_reasoning_index_lock:
        _peer_reasoning_index_cache.pop(cache_path, None)
        _peer_reasoning_index_cache[cache_path] = (mtime, built)
        _trim_path_cache_locked(_peer_reasoning_index_cache)
    return built


def _peer_negative_contradiction(
    peer_index: Mapping[str, tuple[tuple[str, ModelReasoningCapability], ...]],
    model_id: str,
    own_bucket_ids: frozenset[str],
    *,
    check_can_reason: bool,
) -> tuple[bool, frozenset[ReasoningEffort] | None, ResolutionTier | None]:
    """Check whether >=3 OTHER buckets contradict a negative claim.

    Deduplicates per peer bucket and strictly excludes ``own_bucket_ids`` so
    2 peers plus the target bucket itself can never fabricate a quorum of 3.
    """
    candidates_by_tier: dict[ResolutionTier, list[str]] = {}
    for tier, candidate in candidate_ladder(model_id):
        candidates_by_tier.setdefault(tier, []).append(candidate)
    for tier in sorted(candidates_by_tier, key=lambda t: t.value):
        seen_buckets: dict[str, ModelReasoningCapability] = {}
        for candidate in candidates_by_tier[tier]:
            for bucket_id, cap in peer_index.get(candidate, ()):
                if bucket_id in own_bucket_ids or bucket_id in seen_buckets:
                    continue
                seen_buckets[bucket_id] = cap
        if not seen_buckets:
            continue
        if check_can_reason:
            true_n = sum(1 for c in seen_buckets.values() if c.can_reason is True)
            false_n = sum(1 for c in seen_buckets.values() if c.can_reason is False)
            if true_n >= MIN_APPROXIMATE_BOOLEAN_REPORTERS and true_n > false_n:
                return True, None, tier
            continue
        eff_true = sum(
            1
            for c in seen_buckets.values()
            if c.supports_effort_control is True or bool(c.supported_efforts)
        )
        eff_false = sum(
            1
            for c in seen_buckets.values()
            if c.supports_effort_control is False and not c.supported_efforts
        )
        if eff_true >= MIN_APPROXIMATE_BOOLEAN_REPORTERS and eff_true > eff_false:
            vocabs = [
                c.supported_efforts
                for c in seen_buckets.values()
                if c.supported_efforts
            ]
            vote = _modal(vocabs, _vocabulary_rank, MIN_APPROXIMATE_BOOLEAN_REPORTERS)
            efforts = vote.value if vote is not None else None
            return True, efforts, tier
    return False, None, None


def _reconcile_negative_reasoning_claim(
    reasoning_index: Mapping[str, Mapping[str, ModelReasoningCapability]],
    cache_path: Path,
    mtime: float | None,
    provider_id: str,
    model_id: str,
    capability: ModelReasoningCapability,
    tiers: dict[str, ResolutionTier],
    *,
    bucket_alias: str | None,
) -> tuple[ModelReasoningCapability, dict[str, ResolutionTier]]:
    """Turn contradicted own-bucket negative claims back to unknown (``None``).

    Never invents capabilities and never overrides uncontradicted negatives.
    Only checks when an own bucket (not OpenRouter itself) states:

    - ``can_reason is False`` -> contradicted by OpenRouter
      ``can_reason=True``, >=3 OTHER buckets consensus ``can_reason=True``, OR
      cached LiteLLM ``supports_reasoning=True`` -> ``can_reason=None``.
    - ``TOGGLE_ONLY`` or ``reasoning_options=[]`` -> contradicted by OpenRouter
      or >=3 OTHER buckets reporting ``supports_effort_control=True`` /
      non-empty ``supported_efforts`` -> ``supports_effort_control=None``
      (carrying positive ``supported_efforts`` when absent on the own bucket).
    """
    if provider_id == REFERENCE_BUCKET_ID or bucket_alias == REFERENCE_BUCKET_ID:
        return capability, tiers
    is_neg_reason = capability.can_reason is False
    is_neg_effort = _is_toggle_only(capability) or _is_empty_reasoning_options(
        capability
    )
    if not (is_neg_reason or is_neg_effort):
        return capability, tiers

    reference = _reference_bucket(reasoning_index, provider_id)
    ref_found = (
        None if reference is None else _lookup_in_reference_bucket(reference, model_id)
    )
    ref_cap, ref_tier = (None, None) if ref_found is None else ref_found
    own_bucket_ids = frozenset(
        bid for bid in (provider_id, bucket_alias) if bid is not None
    )

    if is_neg_reason:
        contradicted = (
            ref_cap is not None and ref_cap.can_reason is True
        ) or litellm_model_supports_reasoning_hint(model_id)
        if not contradicted:
            peer_index = _cached_peer_reasoning_index_at(cache_path, mtime)
            contradicted, _, _ = _peer_negative_contradiction(
                peer_index, model_id, own_bucket_ids, check_can_reason=True
            )
        if not contradicted:
            return capability, tiers
        updated_tiers = dict(tiers)
        updated_tiers.pop("can_reason", None)
        return replace(capability, can_reason=None), updated_tiers

    efforts = capability.supported_efforts
    efforts_tier: ResolutionTier | None = None
    contradicted = False
    if ref_cap is not None and (
        ref_cap.supports_effort_control is True or bool(ref_cap.supported_efforts)
    ):
        contradicted = True
        if efforts is None and ref_cap.supported_efforts:
            efforts = ref_cap.supported_efforts
            efforts_tier = ref_tier
    else:
        peer_index = _cached_peer_reasoning_index_at(cache_path, mtime)
        contradicted, peer_efforts, peer_tier = _peer_negative_contradiction(
            peer_index, model_id, own_bucket_ids, check_can_reason=False
        )
        if contradicted and efforts is None and peer_efforts:
            efforts = peer_efforts
            efforts_tier = peer_tier
    if not contradicted:
        return capability, tiers
    updated_tiers = dict(tiers)
    updated_tiers.pop("supports_effort_control", None)
    if efforts is not None and efforts_tier is not None:
        updated_tiers["supported_efforts"] = efforts_tier
    return (
        replace(
            capability,
            supports_effort_control=None,
            supported_efforts=efforts,
        ),
        updated_tiers,
    )


def model_reasoning_capability_tiered(
    provider_id: str,
    model_id: str,
    path: Path | None = None,
    *,
    probed_capability: ModelReasoningCapability | None = None,
) -> tuple[ModelReasoningCapability | None, Mapping[str, ResolutionTier]]:
    """As above, plus the ladder rung that stated each field.

    Tier 0 (``PROBED_DEPLOYMENT``) when ``probed_capability`` is supplied from a
    fresh ``FACT_EFFORT_ENUM`` row; tiers 3-4 when models.dev describes this
    provider (the whole record comes off one row, so every stated field shares
    that rung); the reference catalogue at tiers 5-6 and then the
    cross-provider vote at tiers 7-10, per field, when it does not.
    """
    cache_path = path if path is not None else models_dev_cache_path()
    mtime = _cache_mtime(cache_path)
    reasoning_index = _cached_reasoning_index_at(cache_path, mtime)
    bucket_alias, is_auto_bound = _provider_bucket_binding_at(
        provider_id, cache_path, mtime
    )
    bucket = reasoning_index.get(provider_id)
    if bucket is None and bucket_alias is not None:
        bucket = reasoning_index.get(bucket_alias)
    if bucket is None:
        if not is_auto_bound and _has_models_dev_bucket(
            _cached_raw_index_at(cache_path, mtime),
            provider_id,
            alias_override=bucket_alias,
        ):
            return overlay_probed_reasoning_capability(None, {}, probed_capability)
        ref_cap, ref_tiers = _reference_then_vote_capability(
            reasoning_index, provider_id, model_id, path
        )
        return overlay_probed_reasoning_capability(
            ref_cap, ref_tiers, probed_capability
        )
    found = _lookup_in_bucket_tiered(bucket, model_id)
    if found is None:
        if is_auto_bound:
            ref_cap, ref_tiers = _reference_then_vote_capability(
                reasoning_index, provider_id, model_id, path
            )
            return overlay_probed_reasoning_capability(
                ref_cap, ref_tiers, probed_capability
            )
        return overlay_probed_reasoning_capability(None, {}, probed_capability)
    capability, tier = found
    tiers = {
        name: tier
        for name in (*_BOOLEAN_CAPABILITY_FIELDS, "supported_efforts")
        if getattr(capability, name) is not None
    }
    capability, tiers = _reconcile_negative_reasoning_claim(
        reasoning_index,
        cache_path,
        mtime,
        provider_id,
        model_id,
        capability,
        tiers,
        bucket_alias=bucket_alias,
    )
    return overlay_probed_reasoning_capability(capability, tiers, probed_capability)


def _reference_then_vote_capability(
    reasoning_index: Mapping[str, Mapping[str, ModelReasoningCapability]],
    provider_id: str,
    model_id: str,
    path: Path | None,
) -> tuple[ModelReasoningCapability | None, Mapping[str, ResolutionTier]]:
    """Resolve a bucket-less provider: reference catalogue first, then the vote.

    Per field, not per source. A field it leaves unstated falls straight
    through to the vote, which is the same "first stated wins" rule every other
    layer uses. Either half alone is a complete answer when the other misses.

    Where both state a *reasoning control* -- effort, toggle or budget -- the
    more capable record wins rather than the more authoritative one. That is
    the same direction :func:`_modal` already takes inside a rung ("do not be
    the source that shrinks a model below its declared capability"), extended
    across rungs for the three fields where "more" is a ladder. Every other
    field keeps reference-first: ``can_reason`` is not a ladder -- inverting a
    curated "this model does not reason" sends reasoning to a model that has
    none -- and ``mandatory`` and ``default_enabled`` describe a deployment,
    where ``True`` is a different fact rather than a richer one. Numeric limits
    are resolved by a different function entirely and are untouched: a limit is
    a deployment property and belongs at the tightest rung.

    The vote has already cleared its own quorum before it is a candidate here,
    so this chooses between two records that each earned their place; it never
    lowers a bar.
    """
    reference = _reference_bucket(reasoning_index, provider_id)
    found = (
        None if reference is None else _lookup_in_reference_bucket(reference, model_id)
    )
    match = cross_provider_match(provider_id, model_id, path)
    if found is None:
        if match is None:
            return None, {}
        return match.capability, match.capability_tiers

    capability, reference_tier = found
    voted = match.capability if match is not None else None
    if voted is None:
        tiers = {
            name: reference_tier
            for name in (*_BOOLEAN_CAPABILITY_FIELDS, "supported_efforts")
            if getattr(capability, name) is not None
        }
        return capability, tiers
    return _richer_of_reference_and_vote(
        capability,
        reference_tier,
        voted,
        match.capability_tiers if match is not None else {},
    )


# The reasoning-control fields, and only these: for each one "stated True"
# is strictly more capable than "stated False", so a disagreement between two
# stated records has a defensible winner. ``can_reason``, ``mandatory`` and
# ``default_enabled`` are deliberately absent -- see
# :func:`_reference_then_vote_capability`.
_RICHER_WINS: tuple[str, ...] = (
    "supports_effort_control",
    "supports_toggle_control",
    "supports_budget_control",
)


def _vocabulary_rank(value: frozenset[ReasoningEffort]) -> tuple[int, list[str]]:
    """Order two effort vocabularies the way the vote's own tie-break does."""

    return len(value), sorted(effort.value for effort in value)


def _richer_of_reference_and_vote(
    reference: ModelReasoningCapability,
    reference_tier: ResolutionTier,
    voted: ModelReasoningCapability,
    voted_tiers: Mapping[str, ResolutionTier],
) -> tuple[ModelReasoningCapability, dict[str, ResolutionTier]]:
    """Merge a reference row with a vote, field by field, and say which won.

    The reported rung follows the value: a field the vote won is labelled at
    the vote's rung (7-10), not at the reference's (5-6). Reporting the more
    authoritative rung for a value that did not come from it is the same class
    of untruth this whole ladder exists to remove.
    """

    values: dict[str, bool | None] = {}
    tiers: dict[str, ResolutionTier] = {}
    for name in _BOOLEAN_CAPABILITY_FIELDS:
        from_reference = getattr(reference, name)
        from_vote = getattr(voted, name)
        if from_reference is None and from_vote is None:
            values[name] = None
            continue
        if from_reference is None:
            values[name] = from_vote
            if name in voted_tiers:
                tiers[name] = voted_tiers[name]
            continue
        if (
            from_vote is None
            or name not in _RICHER_WINS
            or from_reference
            or not from_vote
        ):
            # Reference-first everywhere except a stated ``False`` that a
            # stated ``True`` can outrank; on an equal value the reference
            # keeps the rung, because the answer is the same and the more
            # authoritative source should be the one on screen.
            values[name] = from_reference
            tiers[name] = reference_tier
            continue
        values[name] = from_vote
        if name in voted_tiers:
            tiers[name] = voted_tiers[name]

    vocabulary = reference.supported_efforts
    if vocabulary is None:
        vocabulary = voted.supported_efforts
        if vocabulary is not None and "supported_efforts" in voted_tiers:
            tiers["supported_efforts"] = voted_tiers["supported_efforts"]
    elif voted.supported_efforts is not None and _vocabulary_rank(
        voted.supported_efforts
    ) > _vocabulary_rank(vocabulary):
        vocabulary = voted.supported_efforts
        if "supported_efforts" in voted_tiers:
            tiers["supported_efforts"] = voted_tiers["supported_efforts"]
    else:
        tiers["supported_efforts"] = reference_tier

    # Two records that were each self-consistent can merge into one that is
    # not: a reference ``False`` outranked by the vote leaves a flag from one
    # rung beside a vocabulary from another. Reconcile once, here, exactly as
    # the vote does inside itself.
    values["supports_effort_control"], vocabulary = _reconcile_effort_statement(
        values["supports_effort_control"], vocabulary, tiers
    )
    if vocabulary is None:
        tiers.pop("supported_efforts", None)
    for name in (*_BOOLEAN_CAPABILITY_FIELDS, "supported_efforts"):
        if name != "supported_efforts" and values[name] is None:
            tiers.pop(name, None)
    return ModelReasoningCapability(supported_efforts=vocabulary, **values), tiers


@dataclass(frozen=True, slots=True)
class _CrossProviderRow:
    """One models.dev row, stripped to what the approximate tier votes on."""

    capability: ModelReasoningCapability
    output_limit: int | None


@dataclass(frozen=True, slots=True)
class CrossProviderMatch:
    """An approximate answer assembled from same-named rows in other buckets.

    Only ever consulted for a provider models.dev does not describe at all, and
    only after the provider's own ``/models`` payload and an exact models.dev
    row have had their say. Every field is the *mode* across the matching rows:
    not the minimum, which would under-use a model against WORKING-NOTES 54,
    and not the maximum, which produces hard 400s.
    """

    capability: ModelReasoningCapability
    output_limit: int | None
    match_count: int
    # Share of the rows reporting an output limit that agreed on the modal
    # value. ``None`` when too few of them reported one to vote at all.
    output_agreement: float | None
    # How many of the matched rows published an output limit / an effort
    # vocabulary. These are the denominators of the two agreement ratios and
    # the quantities the minimum-sample guard is applied to -- ``match_count``
    # counts rows that merely share the name, most of which state neither.
    output_reporters: int
    efforts_reporters: int
    efforts_agreement: float | None
    # The tightest rung of the ladder that matched any rows at all (tier 7-10).
    tier: ResolutionTier
    # The rung that actually supplied each field. ``None``/absent means the
    # minimum-sample guard withheld it and the field is unknown, which is not
    # the same as a rung stating it is unsupported.
    output_tier: ResolutionTier | None
    capability_tiers: Mapping[str, ResolutionTier]


def _build_cross_provider_index(
    index: Mapping[str, Any],
) -> dict[str, tuple[_CrossProviderRow, ...]]:
    """Collect every models.dev row per normalized model id, across providers.

    Deliberately keeps all of them rather than one: the answer is a vote, so
    the losing rows are the denominator of the agreement ratio that gets
    logged.
    """
    built: dict[str, list[_CrossProviderRow]] = {}
    for bucket in index.values():
        if not isinstance(bucket, Mapping):
            continue
        models = bucket.get("models")
        if not isinstance(models, Mapping):
            continue
        for model_id, metadata in models.items():
            if not isinstance(model_id, str) or not isinstance(metadata, Mapping):
                continue
            limit = metadata.get("limit")
            row = _CrossProviderRow(
                capability=_parse_reasoning_capability(metadata),
                output_limit=(
                    _positive_int_or_none(limit.get("output"))
                    if isinstance(limit, Mapping)
                    else None
                ),
            )
            for candidate in normalize_candidates(model_id):
                built.setdefault(candidate, []).append(row)
    return {candidate: tuple(rows) for candidate, rows in built.items()}


# How many matching rows must actually state a field before the approximate
# tier is allowed to answer with it.
#
# Numbers and vocabularies: three. One reporter is not a vote -- it is a
# transcription, and it always "agrees" with itself, which is how a single
# models.dev row credited one gateway's free model with a 1,048,576-token
# output limit at "100% agreement" when the modal value across the ~51 hosts
# that actually serve it is 512,000 and NVIDIA serves it at 16,384. Two cannot
# break a tie from evidence. Three is the smallest sample where the modal
# value can be a real majority rather than an arbitrary pick, so below it the
# honest answer is unknown and the caller falls through to its own default.
MIN_APPROXIMATE_NUMERIC_REPORTERS = 3
MIN_APPROXIMATE_VOCABULARY_REPORTERS = 3
# Booleans: three, same as everything else. They were one, on the reasoning
# that same-named rows are near-unanimous about whether a model reasons at all
# (28/28, 32/32, 50/51 on the live 2026-08 index). Near-unanimous is not the
# point: one row is a transcription, not a vote, and it always "agrees" with
# itself. It also let a single foreign row *veto* a capability -- one row
# saying ``supports_effort_control: false`` decided the field for
# ``minimax/minimax-m3-free`` at tier 5 while twelve rows at tier 8 published
# an effort vocabulary for the same name, so the record contradicted itself
# and gating discarded the caller's effort on the strength of the veto.
# Three is the smallest sample where the modal value can be a real majority.
MIN_APPROXIMATE_BOOLEAN_REPORTERS = 3


@dataclass(frozen=True, slots=True)
class _Vote[T]:
    """A modal value plus the evidence behind it."""

    value: T
    agreement: float
    reporters: int


def _modal[T: Hashable](
    reported: Sequence[T], tie_break: Callable[[T], Any], minimum: int
) -> _Vote[T] | None:
    """Return the most common value, the agreement, and the sample size.

    ``reported`` is only the rows that stated the field; ``None`` comes back
    when fewer than ``minimum`` of them did, because an under-sampled field is
    unknown, never a guess.

    Ties are broken by ``tie_break`` descending, which every caller points at
    the more capable option (True over False, the larger limit, the larger
    effort vocabulary). That direction is the one WORKING-NOTES 54 asks for:
    when the evidence is split, do not be the source that shrinks a model
    below its declared capability.
    """
    if len(reported) < minimum:
        return None
    counts = Counter(reported)
    winner = max(counts, key=lambda value: (counts[value], tie_break(value)))
    return _Vote(winner, counts[winner] / len(reported), len(reported))


_BOOLEAN_CAPABILITY_FIELDS: tuple[str, ...] = (
    "can_reason",
    "supports_effort_control",
    "supports_toggle_control",
    "supports_budget_control",
    "mandatory",
    "default_enabled",
)


def _vote_across_rungs[T: Hashable](
    rungs: tuple[tuple[ResolutionTier, tuple[_CrossProviderRow, ...]], ...],
    reader: Callable[[_CrossProviderRow], T | None],
    tie_break: Callable[[T], Any],
    minimum: int,
) -> tuple[_Vote[T], ResolutionTier] | None:
    """Walk the rungs for ONE field and answer from the first that can.

    The ladder runs per field, not per source. A rung that matched rows but
    whose rows are all silent about this field -- or too few of them to clear
    the guard -- has not answered it, so the next looser rung gets its turn for
    that field alone while the fields it did answer stay pinned to it.
    """
    for tier, rows in rungs:
        reported = [value for row in rows if (value := reader(row)) is not None]
        vote = _modal(reported, tie_break, minimum)
        if vote is not None:
            return vote, tier
    return None


def _reconcile_effort_statement(
    supports_effort_control: bool | None,
    vocabulary: frozenset[ReasoningEffort] | None,
    tiers: dict[str, ResolutionTier],
) -> tuple[bool | None, frozenset[ReasoningEffort] | None]:
    """Make one record's effort flag and effort vocabulary agree.

    Two fields resolved independently can disagree about the same fact, and a
    record that says "this model has no effort knob" while also listing the
    effort words it accepts is not a fact about anything. The vocabulary and
    the flag are one statement, so they are reconciled wherever both are held,
    together with the rung each came from -- ``tiers`` is updated in place so
    the Models page never reports a rung for a field that was withdrawn.

    Called from the cross-provider vote, which has always done this inline, and
    from the reference-then-vote rung, which merges two already-reconciled
    records into one that could be contradictory again.
    """

    if supports_effort_control is False:
        # The flag is the stronger claim: it says the knob is absent, which no
        # list of words the knob would accept can survive.
        tiers.pop("supported_efforts", None)
        return supports_effort_control, None
    if supports_effort_control is None and vocabulary:
        # And the converse: a stated vocabulary IS the statement that an effort
        # knob exists, so an unstated flag takes it from the same rung rather
        # than staying unknown beside it.
        vocabulary_tier = tiers.get("supported_efforts")
        if vocabulary_tier is not None:
            tiers["supports_effort_control"] = vocabulary_tier
        return True, vocabulary
    return supports_effort_control, vocabulary


def _cross_provider_capability(
    rungs: tuple[tuple[ResolutionTier, tuple[_CrossProviderRow, ...]], ...],
) -> tuple[
    ModelReasoningCapability,
    dict[str, ResolutionTier],
    tuple[_Vote[frozenset[ReasoningEffort]], ResolutionTier] | None,
]:
    """Vote each capability field independently, and say which rung won it.

    Guarded per field: a boolean needs
    :data:`MIN_APPROXIMATE_BOOLEAN_REPORTERS` reporter, an effort vocabulary
    needs :data:`MIN_APPROXIMATE_VOCABULARY_REPORTERS`.
    """
    tiers: dict[str, ResolutionTier] = {}
    values: dict[str, bool | None] = {}
    for name in _BOOLEAN_CAPABILITY_FIELDS:
        won = _vote_across_rungs(
            rungs,
            lambda row, name=name: getattr(row.capability, name),
            lambda value: value,
            MIN_APPROXIMATE_BOOLEAN_REPORTERS,
        )
        values[name] = won[0].value if won is not None else None
        if won is not None:
            tiers[name] = won[1]

    efforts = _vote_across_rungs(
        rungs,
        lambda row: row.capability.supported_efforts,
        lambda value: (len(value), sorted(effort.value for effort in value)),
        MIN_APPROXIMATE_VOCABULARY_REPORTERS,
    )
    if efforts is not None:
        tiers["supported_efforts"] = efforts[1]

    vocabulary = efforts[0].value if efforts is not None else None
    values["supports_effort_control"], vocabulary = _reconcile_effort_statement(
        values["supports_effort_control"], vocabulary, tiers
    )

    capability = ModelReasoningCapability(
        supported_efforts=vocabulary,
        **values,
    )
    return capability, tiers, efforts


_cross_provider_index_lock = threading.Lock()
_cross_provider_index_cache: dict[
    Path, tuple[float, dict[str, tuple[_CrossProviderRow, ...]]]
] = {}


def _cached_cross_provider_index(
    path: Path | None,
) -> dict[str, tuple[_CrossProviderRow, ...]]:
    cache_path = path if path is not None else models_dev_cache_path()
    mtime = _cache_mtime(cache_path)
    if mtime is None:
        return {}
    with _cross_provider_index_lock:
        cached = _cross_provider_index_cache.get(cache_path)
        if cached is not None and cached[0] == mtime:
            return cached[1]
    cache = read_models_dev_cache(cache_path)
    built = _build_cross_provider_index(cache.index) if cache is not None else {}
    with _cross_provider_index_lock:
        _cross_provider_index_cache.pop(cache_path, None)
        _cross_provider_index_cache[cache_path] = (mtime, built)
        _trim_path_cache_locked(_cross_provider_index_cache)
    return built


_cross_provider_match_lock = threading.Lock()
#: F-MEM-4: per path and generation, a bounded OrderedDict of
#: (provider, model) -> match|None plus its byte count. Each generation was
#: previously uncapped: every distinct model asked about (each log line once
#: per model per refresh) stayed for the whole generation. Now the newest
#: entries are kept under an entry cap and a byte cap (a match measured ~1,096
#: bytes; 4,096 of them ~4.5 MB, the byte cap 4 MiB binds first), evicting the
#: oldest first. Answers never depend on the memo: a miss walks the same ladder
#: to the same answer (the one-per-model log line can repeat for a key that
#: was evicted after the generation answered it).
_CROSS_PROVIDER_MATCH_CACHE_MAX = 4096
_CROSS_PROVIDER_MATCH_CACHE_MAX_BYTES = 4 * 1024 * 1024


class _MatchGeneration:
    """One cache generation's bounded cross-provider match memo (F-MEM-4)."""

    __slots__ = ("entries", "held", "mtime")

    def __init__(self, mtime: float) -> None:
        self.mtime = mtime
        self.entries: OrderedDict[tuple[str, str], CrossProviderMatch | None] = (
            OrderedDict()
        )
        self.held = 0


_cross_provider_match_cache: dict[Path, _MatchGeneration] = {}


def _walk_cross_provider_ladder(
    index: Mapping[str, tuple[_CrossProviderRow, ...]],
    provider_id: str,
    model_id: str,
) -> CrossProviderMatch | None:
    """Assemble tiers 7-10 and resolve every field down them, tightest first.

    The rungs loosen one thing each, tag before vendor prefix, so the widest
    set of same-named rows is only ever consulted for a field no narrower
    reading of the id could answer. That ordering is why
    ``minimax/minimax-m3-free`` takes anything the vendor-qualified name can
    state before falling back to every host of the bare ``minimax-m3``, and
    why a bare name never overrides a vendor-qualified hit.
    """
    rungs = tuple(
        (tier, rows)
        for tier, candidate in candidate_ladder(model_id)
        if (rows := index.get(candidate))
    )
    if not rungs:
        return None
    capability, capability_tiers, efforts = _cross_provider_capability(rungs)
    output = _vote_across_rungs(
        rungs,
        lambda row: row.output_limit,
        lambda value: value,
        MIN_APPROXIMATE_NUMERIC_REPORTERS,
    )
    match = CrossProviderMatch(
        capability=capability,
        output_limit=output[0].value if output is not None else None,
        match_count=_answering_row_count(rungs, output),
        output_agreement=output[0].agreement if output is not None else None,
        output_reporters=(
            output[0].reporters
            if output is not None
            else _best_stated_count(rungs, lambda row: row.output_limit)
        ),
        output_tier=output[1] if output is not None else None,
        efforts_reporters=(
            efforts[0].reporters
            if efforts is not None
            else _best_stated_count(rungs, lambda row: row.capability.supported_efforts)
        ),
        efforts_agreement=efforts[0].agreement if efforts is not None else None,
        capability_tiers=capability_tiers,
        tier=rungs[0][0],
    )
    _log_cross_provider_match(provider_id, model_id, match)
    return match


def _answering_row_count(
    rungs: tuple[tuple[ResolutionTier, tuple[_CrossProviderRow, ...]], ...],
    output: tuple[_Vote[int], ResolutionTier] | None,
) -> int:
    """How many same-named rows stand behind the headline number.

    The rung that answered the output limit, not the tightest rung that
    matched anything: on the live index ``minimax/minimax-m3-free`` matches one
    row at tier 7 whose limit the guard rejects, and the 512,000 actually
    reported comes off the twelve rows at tier 8. Saying "one match" beside
    that number would misdescribe it in the same direction the old code did.
    """
    if output is not None:
        return next(len(rows) for tier, rows in rungs if tier is output[1])
    return len(rungs[0][1])


def _best_stated_count(
    rungs: tuple[tuple[ResolutionTier, tuple[_CrossProviderRow, ...]], ...],
    reader: Callable[[_CrossProviderRow], object | None],
) -> int:
    """The most rows any single rung had stating a field it could not answer.

    Kept only so a withheld field can say how far short of the guard it fell.
    Zero means nothing anywhere published it, which is a different sentence.
    """
    return max(
        (sum(1 for row in rows if reader(row) is not None) for _tier, rows in rungs),
        default=0,
    )


def _log_cross_provider_match(
    provider_id: str, model_id: str, match: CrossProviderMatch
) -> None:
    """Say which rung answered each field, on what sample, and how it agreed.

    Never reports an agreement ratio for a field the minimum-sample guard
    rejected: "100% agreement" off one row is the claim this ladder exists to
    stop making.
    """
    logger.info(
        "models.dev has no bucket for {}; APPROXIMATE cross-provider match for "
        "{}: matched at tier {} ({}) across {} rows; output limit {} from {} "
        "({}); efforts {} from {} ({})",
        provider_id,
        model_id,
        int(match.tier),
        match.tier.name.lower(),
        match.match_count,
        match.output_limit,
        _tier_note(match.output_tier),
        _sample_note(
            match.output_reporters,
            match.output_agreement,
            MIN_APPROXIMATE_NUMERIC_REPORTERS,
        ),
        (
            "unknown"
            if match.capability.supported_efforts is None
            else sorted(effort.value for effort in match.capability.supported_efforts)
        ),
        _tier_note(match.capability_tiers.get("supported_efforts")),
        _sample_note(
            match.efforts_reporters,
            match.efforts_agreement,
            MIN_APPROXIMATE_VOCABULARY_REPORTERS,
        ),
    )


def _tier_note(tier: ResolutionTier | None) -> str:
    """Name the rung that supplied one field, or say none did."""
    return "no tier" if tier is None else f"tier {int(tier)} ({tier.name.lower()})"


def _sample_note(reporters: int, agreement: float | None, minimum: int) -> str:
    """Human-readable evidence for one voted field."""
    if agreement is None:
        if reporters == 0:
            return "unreported"
        return f"withheld: {reporters} of the required {minimum} rows reported one"
    return f"{agreement:.0%} agreement across {reporters} reporting rows"


def cross_provider_match(
    provider_id: str, model_id: str, path: Path | None = None
) -> CrossProviderMatch | None:
    """Resolve a model by name across every models.dev bucket.

    Memoized per on-disk cache generation, which is also what keeps the
    "this answer is approximate" log line to one per model per refresh instead
    of one per request.
    """
    cache_path = path if path is not None else models_dev_cache_path()
    mtime = _cache_mtime(cache_path)
    if mtime is None:
        return None
    key = (provider_id, model_id)
    with _cross_provider_match_lock:
        cached = _cross_provider_match_cache.get(cache_path)
        if cached is not None and cached.mtime == mtime and key in cached.entries:
            cached.entries.move_to_end(key)
            return cached.entries[key]

    match = _walk_cross_provider_ladder(
        _cached_cross_provider_index(cache_path), provider_id, model_id
    )
    size = _answer_bytes(match)
    with _cross_provider_match_lock:
        cached = _cross_provider_match_cache.get(cache_path)
        if cached is None or cached.mtime != mtime:
            cached = _MatchGeneration(mtime)
            _cross_provider_match_cache[cache_path] = cached
        entries = cached.entries
        held = cached.held
        if key in entries:
            entries.move_to_end(key)
        else:
            entries[key] = match
            held += size
        while len(entries) > _CROSS_PROVIDER_MATCH_CACHE_MAX or (
            held > _CROSS_PROVIDER_MATCH_CACHE_MAX_BYTES and len(entries) > 1
        ):
            _old_key, old_match = entries.popitem(last=False)
            held -= _answer_bytes(old_match)
        cached.held = held
        _cross_provider_match_cache.pop(cache_path, None)
        _cross_provider_match_cache[cache_path] = cached
        _trim_path_cache_locked(_cross_provider_match_cache)
    return match


_raw_index_ids_lock = threading.Lock()
_raw_index_ids_cache: dict[Path, tuple[float, frozenset[str]]] = {}


def _cached_raw_index_at(cache_path: Path, mtime: float | None) -> frozenset[str]:
    if mtime is None:
        return frozenset()
    with _raw_index_ids_lock:
        cached = _raw_index_ids_cache.get(cache_path)
        if cached is not None and cached[0] == mtime:
            return cached[1]
    cache = read_models_dev_cache(cache_path)
    built = frozenset(cache.index) if cache is not None else frozenset()
    with _raw_index_ids_lock:
        _raw_index_ids_cache.pop(cache_path, None)
        _raw_index_ids_cache[cache_path] = (mtime, built)
        _trim_path_cache_locked(_raw_index_ids_cache)
    return built


def _cached_raw_index(path: Path | None) -> frozenset[str]:
    """The models.dev provider ids present on disk, memoized per generation."""
    cache_path = path if path is not None else models_dev_cache_path()
    return _cached_raw_index_at(cache_path, _cache_mtime(cache_path))


def _has_models_dev_bucket(
    index: frozenset[str],
    provider_id: str,
    *,
    alias_override: str | None = None,
) -> bool:
    """Whether models.dev describes this provider under its id or its alias."""
    if provider_id in index:
        return True
    alias = (
        alias_override
        if alias_override is not None
        else PROVIDER_ID_ALIASES.get(provider_id)
    )
    return alias is not None and alias in index


def models_dev_describes_provider(provider_id: str, path: Path | None = None) -> bool:
    """Whether models.dev has a bucket of its own for this provider.

    The public form of the check every lookup here already makes internally.
    It exists because "models.dev answered" and "the approximate cross-provider
    tier answered" are the same return value from
    :func:`model_output_limit_from_models_dev`, and a reader that has to tell
    an authoritative row from a one-sample vote across foreign buckets cannot
    do it from the value alone.
    """

    alias = _provider_bucket_alias(provider_id, path)
    return _has_models_dev_bucket(
        _cached_raw_index(path), provider_id, alias_override=alias
    )


# ────────────────────────────── 8.7.0 (USAGE-LAYOUTS): the `api` host index ─
#
# WHAT THIS IS FOR. The Usage page must give every CONFIGURED provider a row
# including the custom ones, and a custom provider is a host somebody typed --
# there is no catalogue row to read a mechanism from. models.dev's own `api`
# field is the one offline source that says "this host is provider X", and
# `specs/RESEARCH-BILLING-ENDPOINT-DISCOVERY.md`'s USER DECISIONS Q7 promotes
# that match to an identity rung: **"the host picks the row, the row supplies
# the route"**. Measured against the cache on this machine when the table was
# written: 235 providers, 197 distinct `api` hosts, 12 hosts claimed by more
# than one provider, 185 providers resolved unambiguously.
#
# WHAT IT IS NOT. It is not a probe and it never produces a number. A row it
# identifies is *possible endpoint, unverified* (§2's eighth state): words
# only, no figure, no bar, no retry -- because recognising a host is not the
# same fact as having read it. A host claimed by two providers is AMBIGUOUS and
# resolves to nothing at all rather than to a guess, which is the ambiguity
# refusal the same decision names.
#
# Read-only, offline, and cached per cache generation exactly like
# `_cached_raw_index` beside it: one scan of the parsed index, memoized against
# the file's mtime, so a page load costs nothing after the first.

_api_hosts_lock = threading.Lock()
#: ``(mtime, {host: frozenset(models.dev provider id)})`` per cache path.
_api_hosts_cache: dict[Path, tuple[float, dict[str, frozenset[str]]]] = {}

_api_endpoints_lock = threading.Lock()
#: ``(mtime, {(scheme, host, port, path): frozenset(models.dev provider id)})``.
_api_endpoints_cache: dict[
    Path, tuple[float, dict[tuple[str, str, int, str], frozenset[str]]]
] = {}


def _normalise_api_endpoint(url: str) -> tuple[str, str, int, str] | None:
    """Return canonical ``(scheme, host, effective_port, path)`` or ``None``.

    Rejects URL templates (``$`` / ``{``), whitespace, missing scheme or host,
    userinfo (``user:pass@host``), invalid/unknown ports, query strings,
    fragments, and dotless local aliases. Normalizes scheme and hostname to
    lowercase, resolves default ports (``80`` for ``http``, ``443`` for
    ``https``), collapses redundant slashes in the path, and strips trailing
    slashes so ``""`` and ``"/"`` are equal while ``"/v1"`` and ``"/other/v1"``
    remain distinct endpoints (R-01 / N-A2).
    """

    text = url.strip()
    if not text or "$" in text or "{" in text or any(ch.isspace() for ch in text):
        return None
    try:
        parsed = urlsplit(text)
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.query or parsed.fragment:
        return None
    try:
        explicit_port = parsed.port
    except ValueError:
        return None
    hostname = parsed.hostname
    if not hostname:
        return None
    host = hostname.rstrip(".").lower()
    if "." not in host:
        return None
    effective_port = (
        explicit_port
        if explicit_port is not None
        else (80 if scheme == "http" else 443)
    )
    norm_path = re.sub(r"/+", "/", parsed.path or "").rstrip("/")
    return (scheme, host, effective_port, norm_path)


def _build_api_endpoint_index(
    index: Mapping[str, Any],
) -> dict[tuple[str, str, int, str], frozenset[str]]:
    """``{canonical endpoint: {models.dev provider ids}}``."""

    built: dict[tuple[str, str, int, str], set[str]] = {}
    for provider_id, bucket in index.items():
        if not isinstance(provider_id, str) or not isinstance(bucket, Mapping):
            continue
        api = bucket.get("api")
        if not isinstance(api, str):
            continue
        endpoint = _normalise_api_endpoint(api)
        if endpoint is None:
            continue
        built.setdefault(endpoint, set()).add(provider_id)
    return {endpoint: frozenset(ids) for endpoint, ids in built.items()}


def _models_dev_api_endpoints_at(
    cache_path: Path, mtime: float | None
) -> Mapping[tuple[str, str, int, str], frozenset[str]]:
    if mtime is None:
        return {}
    with _api_endpoints_lock:
        cached = _api_endpoints_cache.get(cache_path)
        if cached is not None and cached[0] == mtime:
            return cached[1]
    cache = read_models_dev_cache(cache_path)
    built = _build_api_endpoint_index(cache.index) if cache is not None else {}
    with _api_endpoints_lock:
        _api_endpoints_cache.pop(cache_path, None)
        _api_endpoints_cache[cache_path] = (mtime, built)
        _trim_path_cache_locked(_api_endpoints_cache)
    return built


def models_dev_api_endpoints(
    path: Path | None = None,
) -> Mapping[tuple[str, str, int, str], frozenset[str]]:
    """Every canonical ``api`` endpoint models.dev knows and its claimants."""

    cache_path = path if path is not None else models_dev_cache_path()
    return _models_dev_api_endpoints_at(cache_path, _cache_mtime(cache_path))


def models_dev_provider_for_endpoint(
    base_url: str, path: Path | None = None
) -> tuple[str, frozenset[str]] | None:
    """Which models.dev provider owns canonical endpoint ``base_url``, or ``None``.

    Returns ``(provider_id, claimants)`` only when canonical
    ``(scheme, host, effective_port, normalized_path)`` matches exactly one
    bucket. Different scheme, port, or API base path returns ``None``.
    """

    wanted = _normalise_api_endpoint(base_url)
    if wanted is None:
        return None
    claimants = models_dev_api_endpoints(path).get(wanted)
    if claimants is None:
        return None
    return (next(iter(claimants)), claimants) if len(claimants) == 1 else None


def _normalise_api_host(url: str) -> str:
    """The bare lower-case host of one ``api`` value, or ``""``.

    models.dev publishes these as full URLs, but several are templates
    (``${databricks_host}``, ``${snowflake_account}.snowflakecomputing.com``)
    and one is a bare host with no scheme. A template is not a host anybody can
    match against, so anything still carrying a ``$``, a space or no dot is
    dropped -- a false match is worse than the honest "not published" the
    custom provider falls back to.
    """

    text = url.strip()
    if not text or "$" in text or "{" in text or " " in text:
        return ""
    if "//" in text:
        text = text.split("//", 1)[1]
    host = text.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    if "@" in host:
        host = host.rsplit("@", 1)[1]
    if ":" in host:
        host = host.split(":", 1)[0]
    host = host.strip().lower()
    # A host with no dot is a local alias (`localhost`), which every local
    # runtime claims; it identifies nothing.
    if "." not in host:
        return ""
    return host


def _build_api_host_index(index: Mapping[str, Any]) -> dict[str, frozenset[str]]:
    """``{api host: {models.dev provider ids}}`` for every bucket that states one."""

    built: dict[str, set[str]] = {}
    for provider_id, bucket in index.items():
        if not isinstance(provider_id, str) or not isinstance(bucket, Mapping):
            continue
        api = bucket.get("api")
        if not isinstance(api, str):
            continue
        host = _normalise_api_host(api)
        if not host:
            continue
        built.setdefault(host, set()).add(provider_id)
    return {host: frozenset(ids) for host, ids in built.items()}


def models_dev_api_hosts(path: Path | None = None) -> Mapping[str, frozenset[str]]:
    """Every `api` host models.dev knows, and which providers claim each one.

    Read-only and offline. An absent or unreadable cache is an empty mapping,
    which callers must read as "models.dev knows nothing" and never as "no host
    matches" -- the same distinction `IV.16` draws everywhere else.
    """

    cache_path = path if path is not None else models_dev_cache_path()
    mtime = _cache_mtime(cache_path)
    if mtime is None:
        return {}
    with _api_hosts_lock:
        cached = _api_hosts_cache.get(cache_path)
        if cached is not None and cached[0] == mtime:
            return cached[1]
    cache = read_models_dev_cache(cache_path)
    built = _build_api_host_index(cache.index) if cache is not None else {}
    with _api_hosts_lock:
        _api_hosts_cache.pop(cache_path, None)
    with _api_endpoints_lock:
        _api_endpoints_cache.pop(cache_path, None)
        _api_hosts_cache[cache_path] = (mtime, built)
        _trim_path_cache_locked(_api_hosts_cache)
    return built


def models_dev_provider_for_host(
    host: str, path: Path | None = None
) -> tuple[str, frozenset[str]] | None:
    """Which models.dev provider a host belongs to, or ``None``.

    Returns ``(provider_id, every claimant)`` for a host exactly ONE provider
    claims, and ``None`` for a host nobody claims **and** for a host claimed by
    several -- the ambiguity refusal is the caller's whole reason to ask. The
    second element is returned so a caller can say *why* a shared host resolved
    to nothing rather than reporting silence.

    Matching folds the scheme, a trailing dot, ``www.`` and the port, so a
    custom provider typed as ``https://api.example.com/v1`` and one typed as
    ``api.example.com`` reach the same answer.
    """

    wanted = _normalise_api_host(host)
    if wanted.startswith("www."):
        wanted = wanted[len("www.") :]
    if not wanted:
        return None
    hosts = models_dev_api_hosts(path)
    claimants = hosts.get(wanted)
    if claimants is None:
        return None
    return (next(iter(claimants)), claimants) if len(claimants) == 1 else None


def _build_output_limit_index(
    index: Mapping[str, Any],
) -> dict[str, dict[str, int]]:
    """Build ``{models.dev provider id: {normalized model id: limit.output}}``.

    models.dev publishes ``limit.output`` for the overwhelming majority of its
    rows; a model without one is simply absent here, which callers must read
    as "unknown limit", never as "no limit".
    """
    built: dict[str, dict[str, int]] = {}
    for provider_id, bucket in index.items():
        if not isinstance(provider_id, str) or not isinstance(bucket, Mapping):
            continue
        models = bucket.get("models")
        if not isinstance(models, Mapping):
            continue
        per_model: dict[str, int] = {}
        for model_id, metadata in models.items():
            if not isinstance(model_id, str) or not isinstance(metadata, Mapping):
                continue
            limit = metadata.get("limit")
            if not isinstance(limit, Mapping):
                continue
            output = _positive_int_or_none(limit.get("output"))
            if output is None:
                continue
            for candidate in normalize_candidates(model_id):
                per_model.setdefault(candidate, output)
        if per_model:
            built[provider_id] = per_model
    return built


_output_limit_index_lock = threading.Lock()
_output_limit_index_cache: dict[Path, tuple[float, dict[str, dict[str, int]]]] = {}


def _cached_output_limit_index(path: Path | None) -> dict[str, dict[str, int]]:
    cache_path = path if path is not None else models_dev_cache_path()
    mtime = _cache_mtime(cache_path)
    if mtime is None:
        return {}
    with _output_limit_index_lock:
        cached = _output_limit_index_cache.get(cache_path)
        if cached is not None and cached[0] == mtime:
            return cached[1]
    cache = read_models_dev_cache(cache_path)
    built = _build_output_limit_index(cache.index) if cache is not None else {}
    with _output_limit_index_lock:
        _output_limit_index_cache.pop(cache_path, None)
        _output_limit_index_cache[cache_path] = (mtime, built)
        _trim_path_cache_locked(_output_limit_index_cache)
    return built


def model_output_limit_from_models_dev(
    provider_id: str, model_id: str, path: Path | None = None
) -> int | None:
    """Return the model's published output-token limit, or None when unknown.

    Same disk-cache-only, memoized lookup contract as
    :func:`model_reasoning_capability_from_models_dev`; safe per request.
    """
    return model_output_limit_tiered(provider_id, model_id, path)[0]


def model_output_limit_tiered(
    provider_id: str, model_id: str, path: Path | None = None
) -> tuple[int | None, ResolutionTier | None]:
    """As above, plus the ladder rung the number came from (tier 3-10).

    ``(None, None)`` covers both "no row anywhere" and "the approximate tier
    matched but too few of its rows published a limit to vote": either way the
    limit is unknown and the caller must fall through to its own default.
    """
    limit_index = _cached_output_limit_index(path)
    bucket_alias, is_auto_bound = _provider_bucket_binding(provider_id, path)
    bucket = limit_index.get(provider_id)
    if bucket is None and bucket_alias is not None:
        bucket = limit_index.get(bucket_alias)
    if bucket is not None:
        found = _lookup_in_bucket_tiered(bucket, model_id)
        if found is not None or not is_auto_bound:
            return (None, None) if found is None else found
    elif not is_auto_bound and _has_models_dev_bucket(
        _cached_raw_index(path), provider_id, alias_override=bucket_alias
    ):
        return None, None
    reference = _reference_bucket(limit_index, provider_id)
    found = (
        None
        if reference is None
        else _lookup_in_reference_bucket(reference, model_id)
    )
    if found is not None and found[0] is not None:
        return found
    match = cross_provider_match(provider_id, model_id, path)
    if match is None:
        return None, None
    return match.output_limit, match.output_tier


# --------------------------------------------------------------- field ladder
#
# Siblings of :func:`model_output_limit_tiered`, one per remaining models.dev
# field the catalogue publishes. They walk the SAME ten rungs in the SAME
# order with the SAME quorum guards; nothing above is modified. The output
# limit keeps its own hand-written index because it is also the field the
# cross-provider vote was built around, and rewriting it in terms of these
# generics would change the code that currently answers 124 of 128 models.
#
# Why the whole ladder rather than the flat ``enrich_model_infos`` match: that
# match is provider-blind and un-tiered, so a model whose own provider has no
# models.dev bucket, or whose id carries a routing tag, resolves to nothing at
# all. Those are exactly the models a gateway resells, and a catalogue that
# says "unknown" for them is what a CLI turns into its own invented default.
#
# The enrichment path still answers first everywhere: these lookups are only
# consulted where the provider's own record left the field ``None``.

type _MetadataReader[T] = Callable[[Mapping[str, Any]], T | None]


@dataclass(frozen=True, slots=True)
class _LadderField[T]:
    """One models.dev field, and how the ladder is allowed to answer it.

    ``tie_break`` is applied descending by :func:`_modal` exactly as the output
    limit's is, so a split vote resolves toward the more capable reading rather
    than the one that would shrink a model below its declared capability
    (WORKING-NOTES 54). Prices are the one field where "more capable" has no
    meaning, so their tie-break points at the *lower* number: between two
    equally-attested rates, MCC must not be the source that overstates a cost.
    """

    name: str
    reader: _MetadataReader[T]
    tie_break: Callable[[T], Any]
    minimum: int


def _models_dev_context_length(metadata: Mapping[str, Any]) -> int | None:
    limit = metadata.get("limit")
    if not isinstance(limit, Mapping):
        return None
    return _positive_int_or_none(limit.get("context"))


def _models_dev_tool_call(metadata: Mapping[str, Any]) -> bool | None:
    """Read models.dev's own per-model ``tool_call`` boolean, or None.

    A row that omits the key has not said "no"; only a published ``false``
    can produce ``False``, exactly as :func:`derive_supports_tool_calls`
    treats an absent ``supported_parameters`` list.
    """

    value = metadata.get("tool_call")
    return value if isinstance(value, bool) else None


def _models_dev_price(key: str) -> _MetadataReader[float]:
    def read(metadata: Mapping[str, Any]) -> float | None:
        cost = metadata.get("cost")
        if not isinstance(cost, Mapping):
            return None
        return _float_or_none(cost.get(key))

    return read


CONTEXT_LENGTH_FIELD: _LadderField[int] = _LadderField(
    name="context_length",
    reader=_models_dev_context_length,
    tie_break=lambda value: value,
    minimum=MIN_APPROXIMATE_NUMERIC_REPORTERS,
)
VISION_FIELD: _LadderField[bool] = _LadderField(
    name="supports_vision",
    reader=_accepts_image_input,
    tie_break=lambda value: value,
    minimum=MIN_APPROXIMATE_BOOLEAN_REPORTERS,
)
TOOL_CALL_FIELD: _LadderField[bool] = _LadderField(
    name="tool_call",
    reader=_models_dev_tool_call,
    tie_break=lambda value: value,
    minimum=MIN_APPROXIMATE_BOOLEAN_REPORTERS,
)


def _models_dev_output_modalities(
    metadata: Mapping[str, Any],
) -> tuple[str, ...] | None:
    """models.dev's ``modalities.output`` for one row, sorted, or None.

    A row without the list has not said "text only"; it is unknown.
    """

    modalities = metadata.get("modalities")
    if not isinstance(modalities, Mapping):
        return None
    output = modalities.get("output")
    if not isinstance(output, list):
        return None
    named = sorted({item for item in output if isinstance(item, str) and item})
    return tuple(named) or None


#: 7.67.0: what a model is catalogued as producing (``image``, ``audio``,
#: ``video``, ``text``), for the Models page's media rows. Advisory only: the
#: media router never reads it -- a provider's declared surfaces decide what
#: it serves -- so a split vote leans to the richer list, like the rest.
OUTPUT_MODALITIES_FIELD: _LadderField[tuple[str, ...]] = _LadderField(
    name="output_modalities",
    reader=_models_dev_output_modalities,
    tie_break=len,
    minimum=MIN_APPROXIMATE_BOOLEAN_REPORTERS,
)


def _models_dev_input_modalities(
    metadata: Mapping[str, Any],
) -> tuple[str, ...] | None:
    """models.dev's ``modalities.input`` for one row, sorted, or None.

    The twin of :func:`_models_dev_output_modalities`, and as silent: a row
    without the list has not said "text only".
    """

    modalities = metadata.get("modalities")
    if not isinstance(modalities, Mapping):
        return None
    inputs = modalities.get("input")
    if not isinstance(inputs, list):
        return None
    named = sorted({item for item in inputs if isinstance(item, str) and item})
    return tuple(named) or None


#: 7.78.2: what a model is catalogued as accepting, read beside
#: :data:`OUTPUT_MODALITIES_FIELD` so a model's *kind* (chat, image, speech,
#: transcription, video) is decided from both halves of the same declaration:
#: a transcription model is the one that hears audio and writes text. Same
#: rungs, same quorum, same lean to the richer list.
INPUT_MODALITIES_FIELD: _LadderField[tuple[str, ...]] = _LadderField(
    name="input_modalities",
    reader=_models_dev_input_modalities,
    tie_break=len,
    minimum=MIN_APPROXIMATE_BOOLEAN_REPORTERS,
)

#: The five price rates, in the catalogue's own vocabulary. models.dev
#: publishes all five under ``cost``; ``ProviderModelInfo`` carries only the
#: first two, so the cache and reasoning rates have no provider rung and
#: resolve from tier 3 down or not at all.
#:
#: ``reasoning`` was added in 6.54.0 with per-request costing. Almost no model
#: publishes it, and that is the point: absent is not zero, so a model without
#: one prices its reasoning tokens as output -- which is what the hosts that
#: do not publish a separate rate actually bill.
PRICE_FIELDS: tuple[_LadderField[float], ...] = tuple(
    _LadderField(
        name=name,
        reader=_models_dev_price(key),
        tie_break=lambda value: -value,
        minimum=MIN_APPROXIMATE_NUMERIC_REPORTERS,
    )
    for name, key in (
        ("input_price", "input"),
        ("output_price", "output"),
        ("cache_read_price", "cache_read"),
        ("cache_write_price", "cache_write"),
        ("reasoning_price", "reasoning"),
    )
)

#: 7.69.0, media pricing: the two audio-token rates models.dev publishes
#: (``cost.input_audio`` on 134 models and ``cost.output_audio`` on 18 in the
#: 2026-09 catalogue), USD per million tokens like the rest. Kept apart from
#: :data:`PRICE_FIELDS` so the chat lookup, its memo and its start-up prewarm
#: are exactly what they were; only a media row asks for these.
AUDIO_PRICE_FIELDS: tuple[_LadderField[float], ...] = tuple(
    _LadderField(
        name=name,
        reader=_models_dev_price(key),
        tie_break=lambda value: -value,
        minimum=MIN_APPROXIMATE_NUMERIC_REPORTERS,
    )
    for name, key in (
        ("input_audio_price", "input_audio"),
        ("output_audio_price", "output_audio"),
    )
)


# -- 7.85.0: four display facts, for the Models page only ---------------------
#
# New fields on the same generic ladder, and nothing else: each walks exactly
# the rungs :func:`_model_field_tiered` walks for a price (own bucket 3-4, the
# OpenRouter copy 5-6 for a provider with no bucket, the quorum-guarded vote
# 7-10), through the same memo. Nothing routes, lists or prices on any of
# them; the Models page shows them below the provider's own row and
# OpenRouter's live list.


def _models_dev_text(key: str) -> _MetadataReader[str]:
    """One published string, trimmed; empty or not a string states nothing."""

    def read(metadata: Mapping[str, Any]) -> str | None:
        value = metadata.get(key)
        if not isinstance(value, str):
            return None
        text = value.strip()
        return text or None

    return read


def _models_dev_deprecated(metadata: Mapping[str, Any]) -> bool | None:
    """Whether models.dev marks the model ``status: "deprecated"``.

    Every row answers: a row with any other status (``beta``) or none at all
    is a model this catalogue lists as current, which is an answer -- so a
    bucket that lists the model as current stops the walk there, and a vote
    counts current rows as well as deprecated ones. It is a flag, not a date:
    models.dev publishes no retirement day.
    """

    return metadata.get("status") == "deprecated"


MODELS_DEV_LIFECYCLE_STATUSES: frozenset[str] = frozenset(
    {"current", "beta", "alpha", "deprecated"}
)


def _models_dev_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _models_dev_non_empty_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _models_dev_lifecycle_status(metadata: Mapping[str, Any]) -> str | None:
    raw = _models_dev_non_empty_str(metadata.get("status"))
    if raw is None:
        return None
    normalized = raw.lower()
    return normalized if normalized in MODELS_DEV_LIFECYCLE_STATUSES else None


def _models_dev_interleaved(value: Any) -> bool | dict[str, Any] | str | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, Mapping):
        if not value:
            return None
        return copy.deepcopy({str(k): v for k, v in value.items()})
    return _models_dev_non_empty_str(value)


def extract_models_dev_extended(
    metadata: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Extract sparse non-canonical extended fields from one ``models.dev`` entry.

    Keeps only non-``None`` keys so callers stay well under WP8 memory bounds
    (PR-D3, ``Q7=(a)``). ``limit.input <= 0`` reads as absent per ``IV.16``.
    Cost tiers, ``context_over_200k``, and ``provider.shape`` are preserved
    verbatim for display/advisory use only -- never altering billing, learned
    surfaces, ``DEPRECATED_FIELD``, or the 4-field flat index (``EC-4``).
    """

    if not isinstance(metadata, Mapping):
        return None
    out: dict[str, Any] = {}
    limit = metadata.get("limit")
    if isinstance(limit, Mapping):
        max_input = _positive_int_or_none(limit.get("input"))
        if max_input is not None:
            out["max_input_tokens"] = max_input
    for key in ("structured_output", "temperature", "open_weights"):
        flag = _models_dev_bool(metadata.get(key))
        if flag is not None:
            out[key] = flag
    for key in ("canonical_model_id", "family", "last_updated"):
        text = _models_dev_non_empty_str(metadata.get(key))
        if text is not None:
            out[key] = text
    interleaved = _models_dev_interleaved(metadata.get("interleaved"))
    if interleaved is not None:
        out["interleaved"] = interleaved
    lifecycle = _models_dev_lifecycle_status(metadata)
    if lifecycle is not None:
        out["lifecycle_status"] = lifecycle
    provider = metadata.get("provider")
    if isinstance(provider, Mapping):
        provider_api = _models_dev_non_empty_str(provider.get("api"))
        if provider_api is not None:
            out["provider_api"] = provider_api
        provider_shape = _models_dev_non_empty_str(provider.get("shape"))
        if provider_shape is not None:
            out["provider_shape"] = provider_shape
    cost = metadata.get("cost")
    if isinstance(cost, Mapping):
        tiers = cost.get("tiers")
        if isinstance(tiers, list) and tiers:
            out["cost_tiers"] = copy.deepcopy(tiers)
        over_200k = cost.get("context_over_200k")
        if isinstance(over_200k, Mapping) and over_200k:
            out["context_over_200k"] = copy.deepcopy(
                {str(k): v for k, v in over_200k.items()}
            )
    experimental = metadata.get("experimental")
    if isinstance(experimental, Mapping):
        modes = experimental.get("modes")
        if isinstance(modes, Mapping) and modes:
            out["experimental_modes"] = copy.deepcopy(
                {str(k): v for k, v in modes.items()}
            )
        elif isinstance(modes, list) and modes:
            out["experimental_modes"] = copy.deepcopy(modes)
    return out or None


def models_dev_metadata_sidecar(
    metadata: Mapping[str, Any] | None, *, as_of: str | None = None
) -> dict[str, Any] | None:
    """Build the compact non-canonical ``models_dev_metadata`` inspector sidecar.

    Returns ``None`` when ``metadata`` is absent or carries no extended fields.
    """

    extracted = extract_models_dev_extended(metadata)
    if extracted is None:
        return None
    sidecar: dict[str, Any] = {
        "canonical": False,
        "source": "models_dev",
        "source_label": "models.dev",
    }
    if as_of:
        sidecar["as_of"] = as_of
    sidecar.update(extracted)
    return sidecar


def _earliest_first(value: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The key under which ``max`` -- the vote's tie-break -- picks the EARLIEST date.

    ``YYYY-MM-DD`` and ``YYYY-MM`` compare as dates (a month alone as its first
    day); the negated characters break any remaining tie deterministically.
    """

    parts: list[int] = []
    for piece in value[:10].split("-"):
        if not piece.isdigit():
            break
        parts.append(int(piece))
    parts.extend([0] * (3 - len(parts)))
    return tuple(-part for part in parts[:3]), tuple(-ord(char) for char in value)


#: models.dev's ``release_date``: the vendor's release day. A split vote goes to
#: the earliest of the equally attested days.
RELEASE_DATE_FIELD: _LadderField[str] = _LadderField(
    name="release_date",
    reader=_models_dev_text("release_date"),
    tie_break=_earliest_first,
    minimum=MIN_APPROXIMATE_NUMERIC_REPORTERS,
)
#: models.dev's ``knowledge``: the training-data cutoff, as published
#: (``2024-07`` or ``2024-07-31``). A split vote goes to the earliest: a
#: later cutoff would claim knowledge the evidence does not agree on.
KNOWLEDGE_CUTOFF_FIELD: _LadderField[str] = _LadderField(
    name="knowledge",
    reader=_models_dev_text("knowledge"),
    tie_break=_earliest_first,
    minimum=MIN_APPROXIMATE_NUMERIC_REPORTERS,
)
#: models.dev's ``description``. A split vote goes to the longer text.
DESCRIPTION_FIELD: _LadderField[str] = _LadderField(
    name="description",
    reader=_models_dev_text("description"),
    tie_break=lambda value: (len(value), value),
    minimum=MIN_APPROXIMATE_NUMERIC_REPORTERS,
)
#: models.dev's ``status == "deprecated"``. A split vote says "not deprecated":
#: MCC must not be the source that retires a model on half the evidence.
DEPRECATED_FIELD: _LadderField[bool] = _LadderField(
    name="deprecated",
    reader=_models_dev_deprecated,
    tie_break=lambda value: not value,
    minimum=MIN_APPROXIMATE_BOOLEAN_REPORTERS,
)
#: models.dev's ``type`` (``"chat"``, ``"image"``, ``"video"``, ``"embedding"``,
#: ``"reranking"``, ``"decision"``, ``"transcription"``, ``"speech"``,
#: ``"realtime"``). Read beside the modality pair so an embedding, reranking,
#: transcription or realtime row whose modalities are ``text -> text`` or
#: ``audio, text -> text`` is not misclassified as a chat model.
MODEL_TYPE_FIELD: _LadderField[str] = _LadderField(
    name="model_type",
    reader=_models_dev_text("type"),
    tie_break=lambda value: value,
    minimum=MIN_APPROXIMATE_BOOLEAN_REPORTERS,
)


def _build_field_index[T](
    index: Mapping[str, Any], reader: _MetadataReader[T]
) -> dict[str, dict[str, T]]:
    """``{models.dev provider id: {normalized model id: value}}`` for one field.

    Shaped exactly like :func:`_build_output_limit_index`: a model that does
    not state the field is simply absent, which every caller reads as
    "unknown", never as a stated absence.
    """

    built: dict[str, dict[str, T]] = {}
    for provider_id, bucket in index.items():
        if not isinstance(provider_id, str) or not isinstance(bucket, Mapping):
            continue
        models = bucket.get("models")
        if not isinstance(models, Mapping):
            continue
        per_model: dict[str, T] = {}
        for model_id, metadata in models.items():
            if not isinstance(model_id, str) or not isinstance(metadata, Mapping):
                continue
            value = reader(metadata)
            if value is None:
                continue
            for candidate in normalize_candidates(model_id):
                per_model.setdefault(candidate, value)
        if per_model:
            built[provider_id] = per_model
    return built


def _build_field_cross_index[T](
    index: Mapping[str, Any], reader: _MetadataReader[T]
) -> dict[str, tuple[T, ...]]:
    """Every stated value per normalized model id, across all providers.

    The denominator of the cross-provider vote for one field, built the same
    way :func:`_build_cross_provider_index` builds the reasoning one. Only
    stated values are kept, because the guard counts *reporters* and a silent
    row is not one.
    """

    built: dict[str, list[T]] = {}
    for bucket in index.values():
        if not isinstance(bucket, Mapping):
            continue
        models = bucket.get("models")
        if not isinstance(models, Mapping):
            continue
        for model_id, metadata in models.items():
            if not isinstance(model_id, str) or not isinstance(metadata, Mapping):
                continue
            value = reader(metadata)
            if value is None:
                continue
            for candidate in normalize_candidates(model_id):
                built.setdefault(candidate, []).append(value)
    return {candidate: tuple(values) for candidate, values in built.items()}


_field_index_lock = threading.Lock()
_field_index_cache: dict[tuple[Path, str], tuple[float, dict[str, dict[str, Any]]]] = {}
_field_cross_index_cache: dict[
    tuple[Path, str], tuple[float, dict[str, tuple[Any, ...]]]
] = {}


def prewarm_models_dev_indexes(path: Path | None = None) -> bool:
    """Build every index shape from the on-disk cache, once, off the loop.

    Called from a worker thread during startup. Each shape is memoized per
    on-disk generation already, so this is not a new mechanism -- it is the
    same lazy build, moved off the event loop and in front of the first
    request instead of inside it. A request that arrives first still builds
    what it needs itself and is correct either way; it simply no longer holds
    the loop for a second doing it while every other request waits.

    Returns whether there was a cache to build from.
    """

    if _cache_generation(path if path is not None else models_dev_cache_path()) is None:
        return False
    _cached_raw_index(path)
    _cached_reasoning_index(path)
    _cached_cross_provider_index(path)
    _cached_output_limit_index(path)
    # 7.78.2: the two modality fields too -- every chat listing now reads them
    # for every discovered model to tell a chat model from a media one, and
    # the first ``/v1/models`` after a start must not build them on the loop.
    for field in (
        CONTEXT_LENGTH_FIELD,
        VISION_FIELD,
        TOOL_CALL_FIELD,
        *PRICE_FIELDS,
        OUTPUT_MODALITIES_FIELD,
        INPUT_MODALITIES_FIELD,
        MODEL_TYPE_FIELD,
    ):
        _cached_field_index(field, path)
        _cached_field_cross_index(field, path)
    return True


def _cached_field_index[T](
    field: _LadderField[T], path: Path | None
) -> dict[str, dict[str, T]]:
    cache_path = path if path is not None else models_dev_cache_path()
    key = (cache_path, field.name)
    mtime = _cache_mtime(cache_path)
    if mtime is None:
        return {}
    with _field_index_lock:
        cached = _field_index_cache.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
    cache = read_models_dev_cache(cache_path)
    built = _build_field_index(cache.index, field.reader) if cache is not None else {}
    with _field_index_lock:
        _field_index_cache[key] = (mtime, built)
        _trim_field_cache_locked(_field_index_cache)
    return built


def _cached_field_cross_index[T](
    field: _LadderField[T], path: Path | None
) -> dict[str, tuple[T, ...]]:
    cache_path = path if path is not None else models_dev_cache_path()
    key = (cache_path, field.name)
    mtime = _cache_mtime(cache_path)
    if mtime is None:
        return {}
    with _field_index_lock:
        cached = _field_cross_index_cache.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
    cache = read_models_dev_cache(cache_path)
    built = (
        _build_field_cross_index(cache.index, field.reader) if cache is not None else {}
    )
    with _field_index_lock:
        _field_cross_index_cache[key] = (mtime, built)
        _trim_field_cache_locked(_field_cross_index_cache)
    return built


def _field_cross_vote[T: Hashable](
    field: _LadderField[T], model_id: str, path: Path | None
) -> tuple[T, ResolutionTier] | None:
    """Tiers 7-10 for one field: the modal value, guarded by the same quorum.

    Walks :func:`candidate_ladder` tightest rung first and answers from the
    first rung whose reporters clear ``field.minimum``, which is the rule
    :func:`_vote_across_rungs` applies to the reasoning fields and the output
    limit. Below the quorum the answer stays unknown; it never becomes a guess.
    """

    index = _cached_field_cross_index(field, path)
    for tier, candidate in candidate_ladder(model_id):
        reported = index.get(candidate)
        if not reported:
            continue
        vote = _modal(reported, field.tie_break, field.minimum)
        if vote is not None:
            return vote.value, tier
    return None


#: One answer per (catalogue revision, field, provider, model). The ladder
#: below is pure with respect to the catalogue file, and the catalogue file is
#: already the key of every index cache underneath it -- so a second identical
#: question can only ever produce the same answer.
#:
#: Measured on the reporter's configuration: resolving the ladder took **5.7
#: seconds** of a start, four ``PRICE_FIELDS`` at a time, recomputed for every
#: model of every provider, each cross-provider miss logging a paragraph. It is
#: the largest single block of CPU in the whole startup and the source of the
#: log storm around it. Nothing about it was new -- it has cost that since long
#: before 6.41.2.
_FIELD_ANSWER_LOCK = threading.Lock()
_field_answer_cache: OrderedDict[
    tuple[Path, float, str, str, str], tuple[Any, ResolutionTier | None]
] = OrderedDict()

#: A bound, so a proxy asked about tens of thousands of model ids over a long
#: run cannot grow this without limit. F-MEM-4: a byte bound beside the entry
#: count too (an answer for the description field holds the model's whole
#: description text): 8 MiB holds thousands of answers and the oldest entries
#: are evicted first (LRU on a hit) instead of clearing the whole memo.
_FIELD_ANSWER_CACHE_MAX = 20000
_FIELD_ANSWER_CACHE_MAX_BYTES = 8 * 1024 * 1024
_field_answer_bytes = 0


def _field_answer_put_locked(
    key: tuple[Path, float, str, str, str], answer: tuple[Any, ResolutionTier | None]
) -> None:
    global _field_answer_bytes
    if key in _field_answer_cache:
        _field_answer_bytes -= _answer_bytes(_field_answer_cache.pop(key))
    _field_answer_cache[key] = answer
    _field_answer_bytes += _answer_bytes(answer)
    while len(_field_answer_cache) > _FIELD_ANSWER_CACHE_MAX or (
        _field_answer_bytes > _FIELD_ANSWER_CACHE_MAX_BYTES
        and len(_field_answer_cache) > 1
    ):
        _dropped_key, dropped = _field_answer_cache.popitem(last=False)
        _field_answer_bytes -= _answer_bytes(dropped)


def _model_field_tiered[T: Hashable](
    field: _LadderField[T], provider_id: str, model_id: str, path: Path | None
) -> tuple[T | None, ResolutionTier | None]:
    """One field, resolved down the same rungs :func:`model_output_limit_tiered` walks.

    Rung for rung: this provider's own models.dev bucket exact (tier 3) and
    tag-stripped (tier 4); failing a bucket of its own, the OpenRouter
    reference catalogue (tiers 5-6); failing that, the approximate
    cross-provider vote (tiers 7-10). A provider that HAS a bucket is never
    allowed to read outside it, so a wrong same-name row cannot override its
    own catalogue's answer.
    """

    cache_path = path if path is not None else models_dev_cache_path()
    return _model_field_tiered_at(
        field, provider_id, model_id, path, cache_path, _cache_mtime(cache_path)
    )


def _cache_mtime(cache_path: Path) -> float | None:
    """The index's mtime, from the pinned walk when there is one.

    Every per-lookup memo in this module keys on this value, so honouring the
    pin here is what turns ~10 000 stats per catalogue walk into one.
    """

    pinned = _pinned_generation(cache_path)
    if pinned is not None:
        return pinned[1]
    try:
        return cache_path.stat().st_mtime
    except OSError:
        return None


def _model_field_tiered_at[T: Hashable](
    field: _LadderField[T],
    provider_id: str,
    model_id: str,
    path: Path | None,
    cache_path: Path,
    mtime: float | None,
) -> tuple[T | None, ResolutionTier | None]:
    """:func:`_model_field_tiered` once the file's revision is known.

    Split out (7.78.2) so a caller asking about every model of a listing can
    stat the file once instead of once per model and field: on a 1,337-model
    catalogue the per-lookup ``stat`` was 0.15 s of a 0.3 s ``/v1/models``.
    Same memo key, same ladder, same answer.
    """

    memo_provider = _memo_provider_key(provider_id, cache_path)
    key = (
        (cache_path, mtime, field.name, memo_provider, model_id)
        if mtime is not None
        else None
    )
    if key is not None:
        with _FIELD_ANSWER_LOCK:
            memo = _field_answer_cache.get(key)
            if memo is not None:
                _field_answer_cache.move_to_end(key)
                return memo
    answer = _resolve_model_field_tiered(field, provider_id, model_id, path)
    if key is not None:
        with _FIELD_ANSWER_LOCK:
            _field_answer_put_locked(key, answer)
    return answer


def _resolve_model_field_tiered[T: Hashable](
    field: _LadderField[T], provider_id: str, model_id: str, path: Path | None
) -> tuple[T | None, ResolutionTier | None]:
    """The ladder itself. See :func:`_model_field_tiered` for the memo."""

    field_index = _cached_field_index(field, path)
    bucket_alias, is_auto_bound = _provider_bucket_binding(provider_id, path)
    bucket = field_index.get(provider_id)
    if bucket is None and bucket_alias is not None:
        bucket = field_index.get(bucket_alias)
    if bucket is not None:
        found = _lookup_in_bucket_tiered(bucket, model_id)
        if found is not None or not is_auto_bound:
            return (None, None) if found is None else found
    elif not is_auto_bound and _has_models_dev_bucket(
        _cached_raw_index(path), provider_id, alias_override=bucket_alias
    ):
        return None, None
    reference = _reference_bucket(field_index, provider_id)
    found = (
        None
        if reference is None
        else _lookup_in_reference_bucket(reference, model_id)
    )
    if found is not None:
        return found
    vote = _field_cross_vote(field, model_id, path)
    return (None, None) if vote is None else vote


def model_context_length_tiered(
    provider_id: str, model_id: str, path: Path | None = None
) -> tuple[int | None, ResolutionTier | None]:
    """models.dev's context window for one model, plus the rung it came from.

    A published ``limit.context`` of ``0`` reads as absent, exactly as it does
    everywhere else here: models.dev's schema permits it and means "not
    applicable or unknown" by it, never a window of zero tokens.
    """

    return _model_field_tiered(CONTEXT_LENGTH_FIELD, provider_id, model_id, path)


def model_vision_tiered(
    provider_id: str, model_id: str, path: Path | None = None
) -> tuple[bool | None, ResolutionTier | None]:
    """models.dev's image-input support for one model, plus its rung."""

    return _model_field_tiered(VISION_FIELD, provider_id, model_id, path)


def model_tool_call_tiered(
    provider_id: str, model_id: str, path: Path | None = None
) -> tuple[bool | None, ResolutionTier | None]:
    """models.dev's ``tool_call`` boolean for one model, plus its rung."""

    return _model_field_tiered(TOOL_CALL_FIELD, provider_id, model_id, path)


def model_output_modalities_tiered(
    provider_id: str, model_id: str, path: Path | None = None
) -> tuple[tuple[str, ...] | None, ResolutionTier | None]:
    """models.dev's output modalities for one model, plus its rung (7.67.0).

    Read from the on-disk cache through the same memoized ladder as every
    other field here; never a network call.
    """

    return _model_field_tiered(OUTPUT_MODALITIES_FIELD, provider_id, model_id, path)


def model_input_modalities_tiered(
    provider_id: str, model_id: str, path: Path | None = None
) -> tuple[tuple[str, ...] | None, ResolutionTier | None]:
    """models.dev's input modalities for one model, plus its rung (7.78.2)."""

    return _model_field_tiered(INPUT_MODALITIES_FIELD, provider_id, model_id, path)


def model_type_tiered(
    provider_id: str, model_id: str, path: Path | None = None
) -> tuple[str | None, ResolutionTier | None]:
    """models.dev's ``type`` for one model, plus its rung."""

    return _model_field_tiered(MODEL_TYPE_FIELD, provider_id, model_id, path)


def models_dev_type_lookup(
    path: Path | None = None,
) -> Callable[[str, str], tuple[str | None, ResolutionTier | None]]:
    """:func:`model_type_tiered` bound to the file as it is now."""

    cache_path = path if path is not None else models_dev_cache_path()
    mtime = _cache_mtime(cache_path)

    def lookup(
        provider_id: str, model_id: str
    ) -> tuple[str | None, ResolutionTier | None]:
        return _model_field_tiered_at(
            MODEL_TYPE_FIELD, provider_id, model_id, path, cache_path, mtime
        )

    return lookup


type ModelsDevEntryLookup = Callable[
    [str, str], tuple[Mapping[str, Any] | None, str | None]
]


def models_dev_entry_lookup(path: Path | None = None) -> ModelsDevEntryLookup:
    """Bind a read-only ``models.dev`` raw-entry lookup to the current cache file.

    Uses the existing generation-cached :func:`_cached_rows_index`, honoring
    ``V.11``: a provider with a bucket reads ONLY its own bucket (tiers 3-4);
    a bucket-less provider falls back to the OpenRouter reference bucket
    (tiers 5-6). Returns ``(entry, fetched_at_iso)``, or ``(None, None)`` when
    the cache is absent or has no match.

    Binding only stats the cache mtime; the payload is read lazily from the
    shared generation cache (:func:`_read_models_dev_payload`).
    """

    cache_path = path if path is not None else models_dev_cache_path()
    _cache_mtime(cache_path)

    def lookup(
        provider_id: str, model_id: str
    ) -> tuple[Mapping[str, Any] | None, str | None]:
        payload = _read_models_dev_payload(cache_path)
        if payload is None:
            return None, None
        fetched_raw = payload.get("fetched_at")
        as_of = fetched_raw if isinstance(fetched_raw, str) and fetched_raw else None
        alias = _provider_bucket_alias(provider_id, cache_path)
        has_bucket = _has_models_dev_bucket(
            _cached_raw_index(cache_path), provider_id, alias_override=alias
        )
        by_bucket, _across = _cached_rows_index(cache_path)
        if has_bucket:
            own = _own_bucket(by_bucket, provider_id, alias_override=alias)
            if own is None:
                return None, as_of
            hit = _lookup_in_bucket_tiered(own[1], model_id)
            if hit is None:
                return None, as_of
            metadata = hit[0][1]
            return (metadata if isinstance(metadata, Mapping) else None), as_of
        reference = _reference_bucket(by_bucket, provider_id)
        if reference is None:
            return None, as_of
        hit_ref = _lookup_in_reference_bucket(reference, model_id)
        if hit_ref is None:
            return None, as_of
        metadata_ref = hit_ref[0][1]
        return (metadata_ref if isinstance(metadata_ref, Mapping) else None), as_of

    return lookup


def declared_modalities_tiered(
    provider_id: str, model_id: str, path: Path | None = None
) -> tuple[DeclaredModalities | None, ResolutionTier | None]:
    """Both halves of what models.dev catalogues a model as, or nothing (7.78.2).

    ``None`` unless BOTH lists were stated: a model's kind is read from what
    it accepts and what it produces together, and half a declaration is not
    one. The rung is the looser of the two, so an approximate half is never
    reported as authoritative.
    """

    return declared_modalities_lookup(path)(provider_id, model_id)


def declared_modalities_lookup(
    path: Path | None = None,
) -> Callable[[str, str], tuple[DeclaredModalities | None, ResolutionTier | None]]:
    """:func:`declared_modalities_tiered` bound to the file as it is now.

    For a caller about to ask about every model of a listing: the file is
    located and stat'ed once here, and each question after that is a memo
    hit on the same key :func:`_model_field_tiered` uses. A listing built
    across a models.dev refresh answers from the revision it started on.
    """

    cache_path = path if path is not None else models_dev_cache_path()
    mtime = _cache_mtime(cache_path)

    def lookup(
        provider_id: str, model_id: str
    ) -> tuple[DeclaredModalities | None, ResolutionTier | None]:
        outputs, output_tier = _model_field_tiered_at(
            OUTPUT_MODALITIES_FIELD, provider_id, model_id, path, cache_path, mtime
        )
        inputs, input_tier = _model_field_tiered_at(
            INPUT_MODALITIES_FIELD, provider_id, model_id, path, cache_path, mtime
        )
        if (
            outputs is None
            or inputs is None
            or output_tier is None
            or input_tier is None
        ):
            return None, None
        return (
            DeclaredModalities(inputs=inputs, outputs=outputs),
            max(output_tier, input_tier),
        )

    return lookup


def model_accepts_pdf(
    provider_id: str, model_id: str, path: Path | None = None
) -> bool:
    """Return True iff cached ``models.dev`` declares ``pdf`` in ``inputs``."""
    if not provider_id or not model_id:
        return False
    pair, _tier = declared_modalities_tiered(provider_id, model_id, path=path)
    return pair is not None and "pdf" in pair.inputs


def model_prices_tiered(
    provider_id: str, model_id: str, path: Path | None = None
) -> dict[str, tuple[float | None, ResolutionTier | None]]:
    """The published rates for one model, each with its own rung.

    Per field, not per source, for the same reason the reasoning capability is
    resolved per field: a bucket that publishes ``input``/``output`` but no
    cache rates has answered two of the four, and forcing the other two down
    to the same rung would either invent them or discard the two it did state.
    """

    return {
        field.name: _model_field_tiered(field, provider_id, model_id, path)
        for field in PRICE_FIELDS
    }


def model_audio_prices_tiered(
    provider_id: str, model_id: str, path: Path | None = None
) -> dict[str, tuple[float | None, ResolutionTier | None]]:
    """The two audio-token rates for one model, each with its own rung (7.69.0).

    The same per-field ladder :func:`model_prices_tiered` walks, over
    :data:`AUDIO_PRICE_FIELDS`. Read from the on-disk cache only.
    """

    return {
        field.name: _model_field_tiered(field, provider_id, model_id, path)
        for field in AUDIO_PRICE_FIELDS
    }


@dataclass(frozen=True, slots=True)
class ModelDisplayFacts:
    """models.dev's four display facts for one model, each with its rung (7.85.0).

    ``(None, None)`` for a fact no rung states. ``deprecated`` is ``False``
    where models.dev lists the model as current, which is not a retirement.
    """

    release_date: tuple[str | None, ResolutionTier | None]
    knowledge_cutoff: tuple[str | None, ResolutionTier | None]
    description: tuple[str | None, ResolutionTier | None]
    deprecated: tuple[bool | None, ResolutionTier | None]


type ModelDisplayFactsLookup = Callable[[str, str], ModelDisplayFacts]


#: The four display facts' own memo (7.85.0), keyed exactly as
#: :data:`_field_answer_cache` is but held apart from it: the Models page asks
#: four more questions per model, and sharing the 20,000-entry memo would make
#: a large catalogue clear it on every page build -- evicting the answers the
#: request path reads -- for facts nothing but that page shows.
_DISPLAY_FACT_LOCK = threading.Lock()
_display_fact_cache: OrderedDict[
    tuple[Path, float, str, str, str], tuple[Any, ResolutionTier | None]
] = OrderedDict()
#: Four facts for up to 12,500 models. F-MEM-4: also byte-bounded (8 MiB),
#: oldest evicted first, like :data:`_field_answer_cache`.
_DISPLAY_FACT_CACHE_MAX = 50000
_DISPLAY_FACT_CACHE_MAX_BYTES = 8 * 1024 * 1024
_display_fact_bytes = 0


def _display_fact_put_locked(
    key: tuple[Path, float, str, str, str], answer: tuple[Any, ResolutionTier | None]
) -> None:
    global _display_fact_bytes
    if key in _display_fact_cache:
        _display_fact_bytes -= _answer_bytes(_display_fact_cache.pop(key))
    _display_fact_cache[key] = answer
    _display_fact_bytes += _answer_bytes(answer)
    while len(_display_fact_cache) > _DISPLAY_FACT_CACHE_MAX or (
        _display_fact_bytes > _DISPLAY_FACT_CACHE_MAX_BYTES
        and len(_display_fact_cache) > 1
    ):
        _dropped_key, dropped = _display_fact_cache.popitem(last=False)
        _display_fact_bytes -= _answer_bytes(dropped)


def reset_display_fact_cache() -> None:
    """Forget every memoized display fact. Tests only."""

    global _display_fact_bytes
    with _DISPLAY_FACT_LOCK:
        _display_fact_cache.clear()
        _display_fact_bytes = 0


def _display_fact_at[T: Hashable](
    field: _LadderField[T],
    provider_id: str,
    model_id: str,
    cache_path: Path,
    mtime: float | None,
) -> tuple[T | None, ResolutionTier | None]:
    """One display fact down :func:`_resolve_model_field_tiered`, memoized apart."""

    memo_provider = _memo_provider_key(provider_id, cache_path)
    key = (
        (cache_path, mtime, field.name, memo_provider, model_id)
        if mtime is not None
        else None
    )
    if key is not None:
        with _DISPLAY_FACT_LOCK:
            memo = _display_fact_cache.get(key)
            if memo is not None:
                _display_fact_cache.move_to_end(key)
                return memo
    # The resolved path, never ``None``: the same index caches and the same
    # ladder, without locating the file again on every question.
    answer = _resolve_model_field_tiered(field, provider_id, model_id, cache_path)
    if key is not None:
        with _DISPLAY_FACT_LOCK:
            _display_fact_put_locked(key, answer)
    return answer


def model_display_facts_lookup(path: Path | None = None) -> ModelDisplayFactsLookup:
    """models.dev's display facts, bound to the file as it is now (7.85.0).

    For a caller about to ask about every model of a page, like
    :func:`declared_modalities_lookup`: the file is located and stat'ed once,
    and every question is a memo hit or one walk of the generic field ladder.
    """

    cache_path = path if path is not None else models_dev_cache_path()
    mtime = _cache_mtime(cache_path)

    def lookup(provider_id: str, model_id: str) -> ModelDisplayFacts:
        def at[T: Hashable](
            field: _LadderField[T],
        ) -> tuple[T | None, ResolutionTier | None]:
            return _display_fact_at(field, provider_id, model_id, cache_path, mtime)

        return ModelDisplayFacts(
            release_date=at(RELEASE_DATE_FIELD),
            knowledge_cutoff=at(KNOWLEDGE_CUTOFF_FIELD),
            description=at(DESCRIPTION_FIELD),
            deprecated=at(DEPRECATED_FIELD),
        )

    return lookup


def merge_reasoning_capabilities(
    primary: ModelReasoningCapability | None,
    secondary: ModelReasoningCapability | None,
) -> ModelReasoningCapability | None:
    """Merge two capability records field by field; ``primary`` wins each field.

    Per field, not per source. Choosing a source wholesale is what the previous
    implementation did and it silently dropped every field the winning source
    had no opinion about -- ``mandatory`` among them, which is why the
    mandatory-model handling shipped dead.

    A ``False`` in ``primary`` is a real answer and is kept; only ``None``
    (nothing stated) defers to ``secondary``.
    """
    if primary is None:
        return secondary
    if secondary is None:
        return primary
    return ModelReasoningCapability(
        can_reason=_first_stated(primary.can_reason, secondary.can_reason),
        supports_effort_control=_first_stated(
            primary.supports_effort_control, secondary.supports_effort_control
        ),
        supports_toggle_control=_first_stated(
            primary.supports_toggle_control, secondary.supports_toggle_control
        ),
        supports_budget_control=_first_stated(
            primary.supports_budget_control, secondary.supports_budget_control
        ),
        supported_efforts=_first_stated(
            primary.supported_efforts, secondary.supported_efforts
        ),
        mandatory=_first_stated(primary.mandatory, secondary.mandatory),
        default_enabled=_first_stated(
            primary.default_enabled, secondary.default_enabled
        ),
    )


def _first_stated[T](primary: T | None, secondary: T | None) -> T | None:
    return primary if primary is not None else secondary


def resolve_model_reasoning_capability(
    provider_id: str,
    model_id: str,
    provider_capability: ModelReasoningCapability | None,
    path: Path | None = None,
    *,
    probed_capability: ModelReasoningCapability | None = None,
) -> ModelReasoningCapability | None:
    """Layer probed Tier-0, provider ``/models``, and models.dev capabilities.

    Order: Tier-0 ``PROBED_DEPLOYMENT`` (when a fresh ``FACT_EFFORT_ENUM`` was
    measured on this deployment via the operator dialect probe), then the
    provider's ``/models`` payload field by field, then models.dev (bucket,
    OpenRouter reference, cross-provider vote). Returns ``None`` only when no
    layer has any data at all.
    """
    resolved = merge_reasoning_capabilities(
        provider_capability,
        model_reasoning_capability_from_models_dev(provider_id, model_id, path),
    )
    if probed_capability is not None:
        return merge_reasoning_capabilities(probed_capability, resolved)
    return resolved


# -- 7.86.0: every rung's own statement, for "Everything known" ---------------
#
# The ladder above stops at the first rung that answers a field and keeps only
# the winner. The Models page's "Everything known" view shows what EVERY rung
# says about each field -- the provider's own models.dev bucket, models.dev's
# OpenRouter copy and the cross-provider vote, each with its rung and, for the
# vote, its sample -- beside the value the ladder used. Read-only and additive:
# every function above is untouched, each statement below is read off the very
# indexes and helpers the ladder itself reads, and nothing here is consulted by
# routing, listing or pricing. The vote is assembled from the cross-provider
# index directly rather than through :func:`cross_provider_match`, so asking
# about a provider that HAS a bucket never writes that function's
# "approximate match" log line about a provider it was never run for.

#: The three models.dev rungs, in the order the ladder reads them.
MODELS_DEV_RUNG_BUCKET = "bucket"
MODELS_DEV_RUNG_REFERENCE = "openrouter_copy"
MODELS_DEV_RUNG_VOTE = "vote"


@dataclass(frozen=True, slots=True)
class ModelsDevStatement:
    """What one models.dev rung states about one field of one model (7.86.0).

    ``consulted`` is whether the ladder reads this rung for this provider at
    all: a provider with a models.dev bucket never reads outside it, so its
    OpenRouter-copy and vote statements are shown for completeness and are
    never an answer. ``reporters``/``agreement`` are the vote's sample (rows
    that stated the field at the rung that answered, and the share that
    agreed); ``None`` for a single-row rung.
    """

    rung: str
    tier: ResolutionTier
    value: Any
    consulted: bool = True
    reporters: int | None = None
    agreement: float | None = None


@dataclass(frozen=True, slots=True)
class ModelsDevRow:
    """One models.dev row a rung matched, verbatim (7.86.0)."""

    rung: str
    tier: ResolutionTier
    #: The models.dev provider id (bucket) the row is filed under.
    bucket: str
    #: The row's own id in that bucket.
    model_key: str
    row: Mapping[str, Any]
    consulted: bool = True


@dataclass(frozen=True, slots=True)
class ModelsDevKnowledge:
    """Every models.dev statement and row about one model (7.86.0)."""

    #: Whether models.dev has a bucket of this provider's own.
    has_bucket: bool
    #: When the bytes on disk were fetched, ISO-8601; ``None`` with no file.
    fetched_at: str | None
    statements: Mapping[str, tuple[ModelsDevStatement, ...]]
    rows: tuple[ModelsDevRow, ...]
    #: What :func:`enrich_model_infos` fills into the record at discovery --
    #: the provider-blind name match, own bucket first, field by field -- for
    #: the four fields it fills (``context_length``, ``input_price``,
    #: ``output_price``, ``supports_vision``). It records no rung, which is why
    #: the page says "provider /models or models.dev" for those fields.
    discovery_fill: Mapping[str, Any]


def _discovery_fill(
    index: Mapping[str, Any], provider_id: str, model_id: str
) -> dict[str, Any]:
    """What :func:`enrich_model_infos` would fill for one model, field by field."""

    metadata = _prefer_own_provider(
        _match_metadata(_provider_bucket_metadata(index, provider_id), model_id),
        _match_metadata(_flatten_index(index), model_id),
    )
    if metadata is None:
        return {}
    values = {
        "context_length": metadata.context_length,
        "input_price": metadata.input_price,
        "output_price": metadata.output_price,
        "supports_vision": metadata.supports_vision,
    }
    return {name: value for name, value in values.items() if value is not None}


#: The generic fields, under the names the Models page uses for them.
_KNOWLEDGE_LADDER_FIELDS: tuple[tuple[str, _LadderField[Any]], ...] = (
    ("context_length", CONTEXT_LENGTH_FIELD),
    ("supports_vision", VISION_FIELD),
    ("supports_tool_calls", TOOL_CALL_FIELD),
    *((field.name, field) for field in PRICE_FIELDS),
    ("published_at", RELEASE_DATE_FIELD),
    ("knowledge_cutoff", KNOWLEDGE_CUTOFF_FIELD),
    ("description", DESCRIPTION_FIELD),
    ("deprecated", DEPRECATED_FIELD),
    ("declared_type", MODEL_TYPE_FIELD),
)

#: The reasoning record's fields, each stated per rung.
_KNOWLEDGE_REASONING_FIELDS: tuple[str, ...] = (
    *_BOOLEAN_CAPABILITY_FIELDS,
    "supported_efforts",
)


def _own_bucket[T](
    index: Mapping[str, Mapping[str, T]],
    provider_id: str,
    *,
    alias_override: str | None = None,
) -> tuple[str, Mapping[str, T]] | None:
    """This provider's own bucket in one index, found exactly as the ladder does.

    Its own id first, then its alias -- the order of
    :func:`_resolve_model_field_tiered` and every sibling of it.
    """

    bucket = index.get(provider_id)
    if bucket is not None:
        return provider_id, bucket
    alias = (
        alias_override
        if alias_override is not None
        else PROVIDER_ID_ALIASES.get(provider_id)
    )
    if alias is not None:
        bucket = index.get(alias)
        if bucket is not None:
            return alias, bucket
    return None


def _rung_statements[T](
    index: Mapping[str, Mapping[str, T]],
    has_bucket: bool,
    provider_id: str,
    model_id: str,
    *,
    alias_override: str | None = None,
) -> list[ModelsDevStatement]:
    """The bucket and OpenRouter-copy statements off one per-bucket index."""

    found: list[ModelsDevStatement] = []
    own = (
        _own_bucket(index, provider_id, alias_override=alias_override)
        if has_bucket
        else None
    )
    hit = None if own is None else _lookup_in_bucket_tiered(own[1], model_id)
    if hit is not None:
        found.append(ModelsDevStatement(MODELS_DEV_RUNG_BUCKET, hit[1], hit[0]))
    reference = _reference_bucket(index, provider_id)
    hit = (
        None if reference is None else _lookup_in_reference_bucket(reference, model_id)
    )
    if hit is not None:
        found.append(
            ModelsDevStatement(
                MODELS_DEV_RUNG_REFERENCE, hit[1], hit[0], consulted=not has_bucket
            )
        )
    return found


def _vote_statement[T: Hashable](
    field: _LadderField[T], model_id: str, path: Path | None, consulted: bool
) -> ModelsDevStatement | None:
    """:func:`_field_cross_vote`, with the sample it was taken over."""

    index = _cached_field_cross_index(field, path)
    for tier, candidate in candidate_ladder(model_id):
        reported = index.get(candidate)
        if not reported:
            continue
        vote = _modal(reported, field.tie_break, field.minimum)
        if vote is not None:
            return ModelsDevStatement(
                MODELS_DEV_RUNG_VOTE,
                tier,
                vote.value,
                consulted=consulted,
                reporters=vote.reporters,
                agreement=vote.agreement,
            )
    return None


def _pair_statements(
    provider_id: str,
    model_id: str,
    has_bucket: bool,
    path: Path | None,
    *,
    alias_override: str | None = None,
) -> list[ModelsDevStatement]:
    """What each rung states a model accepts and produces: both halves or none."""

    inputs = {
        statement.rung: statement
        for statement in _rung_statements(
            _cached_field_index(INPUT_MODALITIES_FIELD, path),
            has_bucket,
            provider_id,
            model_id,
            alias_override=alias_override,
        )
    }
    found: list[ModelsDevStatement] = []
    for output in _rung_statements(
        _cached_field_index(OUTPUT_MODALITIES_FIELD, path),
        has_bucket,
        provider_id,
        model_id,
        alias_override=alias_override,
    ):
        accepted = inputs.get(output.rung)
        if accepted is None:
            continue
        found.append(
            replace(
                output,
                tier=max(output.tier, accepted.tier),
                value=DeclaredModalities(inputs=accepted.value, outputs=output.value),
            )
        )
    consulted = not has_bucket
    voted_in = _vote_statement(INPUT_MODALITIES_FIELD, model_id, path, consulted)
    voted_out = _vote_statement(OUTPUT_MODALITIES_FIELD, model_id, path, consulted)
    if voted_in is not None and voted_out is not None:
        found.append(
            ModelsDevStatement(
                MODELS_DEV_RUNG_VOTE,
                max(voted_in.tier, voted_out.tier),
                DeclaredModalities(inputs=voted_in.value, outputs=voted_out.value),
                consulted=consulted,
                reporters=min(voted_in.reporters or 0, voted_out.reporters or 0),
            )
        )
    return found


def _cross_rungs(
    model_id: str, path: Path | None
) -> tuple[tuple[ResolutionTier, tuple[_CrossProviderRow, ...]], ...]:
    index = _cached_cross_provider_index(
        path if path is not None else models_dev_cache_path()
    )
    return tuple(
        (tier, rows)
        for tier, candidate in candidate_ladder(model_id)
        if (rows := index.get(candidate))
    )


_rows_index_lock = threading.Lock()
_rows_index_cache: dict[
    Path,
    tuple[
        tuple[int, int],
        dict[str, dict[str, tuple[str, Mapping[str, Any]]]],
        dict[str, tuple[tuple[str, str, Mapping[str, Any]], ...]],
    ],
] = {}


def _cached_rows_index(
    path: Path | None,
) -> tuple[
    dict[str, dict[str, tuple[str, Mapping[str, Any]]]],
    dict[str, tuple[tuple[str, str, Mapping[str, Any]], ...]],
]:
    """Every row by bucket and by normalized id, once per file generation.

    Shaped like the ladder's own indexes -- a per-bucket ``setdefault`` table
    and a cross-bucket list per candidate -- but holding the rows themselves,
    by reference into the shared parse, so the view can show them verbatim.
    Built only when someone opens the view.
    """

    cache_path = path if path is not None else models_dev_cache_path()
    generation = _cache_generation(cache_path)
    if generation is None:
        return {}, {}
    with _rows_index_lock:
        cached = _rows_index_cache.get(cache_path)
        if cached is not None and cached[0] == generation:
            return cached[1], cached[2]
    cache = read_models_dev_cache(cache_path)
    by_bucket: dict[str, dict[str, tuple[str, Mapping[str, Any]]]] = {}
    across: dict[str, list[tuple[str, str, Mapping[str, Any]]]] = {}
    for bucket_id, bucket in (cache.index if cache is not None else {}).items():
        if not isinstance(bucket_id, str) or not isinstance(bucket, Mapping):
            continue
        models = bucket.get("models")
        if not isinstance(models, Mapping):
            continue
        table: dict[str, tuple[str, Mapping[str, Any]]] = {}
        for model_key, metadata in models.items():
            if not isinstance(model_key, str) or not isinstance(metadata, Mapping):
                continue
            for candidate in normalize_candidates(model_key):
                table.setdefault(candidate, (model_key, metadata))
                across.setdefault(candidate, []).append(
                    (bucket_id, model_key, metadata)
                )
        if table:
            by_bucket[bucket_id] = table
    built = (by_bucket, {key: tuple(rows) for key, rows in across.items()})
    with _rows_index_lock:
        _rows_index_cache.pop(cache_path, None)
        _rows_index_cache[cache_path] = (generation, *built)
        _trim_path_cache_locked(_rows_index_cache)
    return built


def _knowledge_rows(
    provider_id: str,
    model_id: str,
    has_bucket: bool,
    path: Path | None,
    *,
    alias_override: str | None = None,
) -> tuple[ModelsDevRow, ...]:
    by_bucket, across = _cached_rows_index(path)
    rows: list[ModelsDevRow] = []
    seen: set[tuple[str, str]] = set()

    def add(
        rung: str, tier: ResolutionTier, bucket: str, found: Any, consulted: bool
    ) -> None:
        model_key, metadata = found
        if (bucket, model_key) in seen:
            return
        seen.add((bucket, model_key))
        rows.append(ModelsDevRow(rung, tier, bucket, model_key, metadata, consulted))

    own = (
        _own_bucket(by_bucket, provider_id, alias_override=alias_override)
        if has_bucket
        else None
    )
    if own is not None:
        hit = _lookup_in_bucket_tiered(own[1], model_id)
        if hit is not None:
            add(MODELS_DEV_RUNG_BUCKET, hit[1], own[0], hit[0], True)
    reference = _reference_bucket(by_bucket, provider_id)
    hit = (
        None if reference is None else _lookup_in_reference_bucket(reference, model_id)
    )
    if hit is not None:
        add(
            MODELS_DEV_RUNG_REFERENCE,
            hit[1],
            REFERENCE_BUCKET_ID,
            hit[0],
            not has_bucket,
        )
    for tier, candidate in candidate_ladder(model_id):
        for bucket, model_key, metadata in across.get(candidate, ()):
            add(
                MODELS_DEV_RUNG_VOTE,
                tier,
                bucket,
                (model_key, metadata),
                not has_bucket,
            )
    return tuple(rows)


def models_dev_knowledge(
    provider_id: str, model_id: str, path: Path | None = None
) -> ModelsDevKnowledge:
    """Every models.dev rung's statement about one model, and its rows (7.86.0).

    Per field, in ladder order: the provider's own bucket (tiers 3-4), the
    OpenRouter copy (5-6) and the cross-provider vote (7-10), each only where
    that rung states the field -- the same indexes, the same matching, the
    same quorum as the ladder. Rows: the bucket's and the copy's matched row,
    then every same-named row the vote counts, each with the rung it met.
    Never raises on a missing or unreadable file: everything is empty.
    """

    cache = read_models_dev_cache(path)
    alias = _provider_bucket_alias(provider_id, path)
    has_bucket = _has_models_dev_bucket(
        _cached_raw_index(path), provider_id, alias_override=alias
    )
    consulted = not has_bucket
    statements: dict[str, tuple[ModelsDevStatement, ...]] = {}
    for name, field in _KNOWLEDGE_LADDER_FIELDS:
        found = _rung_statements(
            _cached_field_index(field, path),
            has_bucket,
            provider_id,
            model_id,
            alias_override=alias,
        )
        voted = _vote_statement(field, model_id, path, consulted)
        if voted is not None:
            found.append(voted)
        if found:
            statements[name] = tuple(found)
    output = _rung_statements(
        _cached_output_limit_index(path),
        has_bucket,
        provider_id,
        model_id,
        alias_override=alias,
    )
    rungs = _cross_rungs(model_id, path)
    voted_limit = _vote_across_rungs(
        rungs,
        lambda row: row.output_limit,
        lambda value: value,
        MIN_APPROXIMATE_NUMERIC_REPORTERS,
    )
    if voted_limit is not None:
        vote, tier = voted_limit
        output.append(
            ModelsDevStatement(
                MODELS_DEV_RUNG_VOTE,
                tier,
                vote.value,
                consulted=consulted,
                reporters=vote.reporters,
                agreement=vote.agreement,
            )
        )
    if output:
        statements["max_output_tokens"] = tuple(output)
    capabilities = _rung_statements(
        _cached_reasoning_index(path),
        has_bucket,
        provider_id,
        model_id,
        alias_override=alias,
    )
    if rungs:
        voted, voted_tiers, _efforts = _cross_provider_capability(rungs)
    else:
        voted, voted_tiers = None, {}
    for name in _KNOWLEDGE_REASONING_FIELDS:
        found = [
            replace(statement, value=getattr(statement.value, name))
            for statement in capabilities
            if getattr(statement.value, name) is not None
        ]
        if voted is not None and getattr(voted, name) is not None:
            tier = voted_tiers.get(name)
            if tier is not None:
                found.append(
                    ModelsDevStatement(
                        MODELS_DEV_RUNG_VOTE,
                        tier,
                        getattr(voted, name),
                        consulted=consulted,
                    )
                )
        if found:
            statements[f"reasoning.{name}"] = tuple(found)
    pairs = _pair_statements(
        provider_id, model_id, has_bucket, path, alias_override=alias
    )
    if pairs:
        statements["declared_modalities"] = tuple(pairs)
    return ModelsDevKnowledge(
        has_bucket=has_bucket,
        fetched_at=None if cache is None else cache.fetched_at.isoformat(),
        statements=statements,
        rows=_knowledge_rows(
            provider_id, model_id, has_bucket, path, alias_override=alias
        ),
        discovery_fill=(
            {} if cache is None else _discovery_fill(cache.index, provider_id, model_id)
        ),
    )

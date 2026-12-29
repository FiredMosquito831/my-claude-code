"""Dynamic custom provider registry with JSON persistence.

Custom providers are user-defined OpenAI-compatible providers added at runtime
(via the Admin UI/API). They live next to the static
:data:`~my_claude_code.config.provider_catalog.PROVIDER_CATALOG`: the catalog
stays import-time frozen while this registry answers "which providers exist
right now" for validation, routing, factory construction, and discovery.

This module is config-local: it must never import ``config.settings`` so the
registry can load before Settings are rebuilt.
"""

import json
import re
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

from my_claude_code.config.constants import (
    DEFAULT_DISCOVERY_MODE,
    DISCOVERY_MODES,
    TIER_NAMESPACE,
)
from my_claude_code.config.media_surfaces import (
    CUSTOM_MEDIA_OPERATIONS,
    MEDIA_ENCODINGS,
    custom_media_surfaces,
)
from my_claude_code.config.paths import config_dir_path
from my_claude_code.config.provider_catalog import (
    PROVIDER_CATALOG,
    ProviderDescriptor,
)
from my_claude_code.config.reasoning_enum import normalize_effort_words

CUSTOM_PROVIDER_ID_PREFIX = "custom_"

#: Provider ids nothing may register. ``mcc`` is the namespace of the five tier
#: aliases (``mcc/best`` and friends, ``core/tier_refs``): a provider with that
#: id would make every alias ambiguous with a real ``provider/model`` ref, and
#: the router resolves the alias first, so the provider's models would simply
#: stop routing. Refused at creation rather than repaired afterwards, because
#: by then the operator has a provider whose models silently do not work.
RESERVED_PROVIDER_IDS: frozenset[str] = frozenset({TIER_NAMESPACE})
CUSTOM_PROVIDERS_FILENAME = "custom_providers.json"
DEFAULT_CUSTOM_CREDENTIAL_ROTATION = "failover"
CUSTOM_CREDENTIAL_ROTATION_POLICIES = frozenset(
    {"single", "round_robin", "least_used", "failover"}
)

#: The wire APIs a hand-configured host may declare that it serves, in the
#: order MCC tries them. The spellings are
#: :class:`~my_claude_code.application.model_metadata.ResponseSurface`'s own
#: values, written out here as strings because this module is config-local and
#: must not import ``application``; a contract test asserts the two lists stay
#: equal so a surface cannot be added on one side alone.
CUSTOM_PROVIDER_SURFACES: tuple[str, ...] = (
    "chat_completions",
    "responses",
    "messages",
)

#: What an entry that says nothing serves. Exactly what every custom provider
#: has spoken since 6.25.0, so an entry written by an older build -- or by an
#: operator who never opens the control -- keeps sending the same bytes to the
#: same endpoint.
DEFAULT_CUSTOM_PROVIDER_SURFACES: tuple[str, ...] = ("chat_completions",)

#: Per-custom-provider worker cache affinity modes (8.29.0, M-Q3).
#: ``"off"`` keeps existing custom cards 100% byte-identical; ``"body"`` sends
#: ``prompt_cache_key``, ``"header"`` sends ``x-affinity``, and ``"both"``
#: sends both across Chat Completions and Responses.
CUSTOM_CACHE_AFFINITY_MODES: tuple[str, ...] = ("off", "body", "header", "both")
DEFAULT_CUSTOM_CACHE_AFFINITY = "off"

_UNSET: object = object()


@dataclass(frozen=True, slots=True)
class CustomProviderEntry:
    """One user-defined OpenAI-compatible provider."""

    provider_id: str
    display_name: str
    base_url: str
    api_keys: tuple[str, ...]
    credential_rotation: str = DEFAULT_CUSTOM_CREDENTIAL_ROTATION
    proxy: str | None = None
    enabled: bool = True
    added_at: str = ""
    # What this host was measured accepting in ``reasoning_effort``, in the
    # order it named them. A static provider writes this into its profile; a
    # custom one has it probed and stored here. ``None`` is "not measured" --
    # distinct from ``()``, which never occurs, and from
    # ``reasoning_field_ignored``, which is a measurement.
    reasoning_effort_enum: tuple[str, ...] | None = None
    # The host answered 200 to a deliberately invalid effort value, so it does
    # not read the field at all. Sending one costs nothing and means nothing.
    reasoning_field_ignored: bool = False
    # Free text for the card: "learned", "ignored", or why it is still unknown
    # ("401"). Never the key, never the response body.
    reasoning_probe_status: str = ""
    reasoning_probed_at: str = ""
    # Which wire APIs this host serves, in the order MCC should try them.
    # Defaults to Chat Completions alone -- what every custom provider has
    # spoken since 6.25.0 -- and an entry that keeps the default is routed
    # exactly as it was before this field existed: no surface resolution, no
    # extra row in its request log, the same body on the same endpoint.
    #
    # Declared rather than probed because only the operator knows what their
    # gateway fronts: a vLLM deployment serves one API, a corporate gateway may
    # serve three, and asking every custom host three questions at startup
    # would be a guess paid for on every install. What MCC *measures* is which
    # of the declared surfaces a given model answers on -- that is the 6.74.0
    # probe, and it can only choose between doors the operator said exist.
    surfaces: tuple[str, ...] = DEFAULT_CUSTOM_PROVIDER_SURFACES
    # ``(MODEL_*_PAUSED key, model ref)`` pairs that disabling this provider
    # paused. Recorded rather than recomputed so re-enabling lifts its own
    # pauses and leaves a hand-paused ref exactly where the operator put it.
    auto_paused_refs: tuple[tuple[str, str], ...] = ()
    # 7.67.0: the media endpoints this host serves, from
    # ``CUSTOM_MEDIA_OPERATIONS``, each at OpenAI's default path under
    # ``base_url``. Empty -- every entry written before this field, and every
    # card left unticked -- declares no media surface at all, so the entry is
    # skipped uncharged by every media rail exactly as before.
    media_operations: tuple[str, ...] = ()
    # 8.79.0: optional per-operation encoding overrides (``"json"`` | ``"multipart"``)
    # stored as sorted ``(operation, encoding)`` pairs; empty keeps auto encoding.
    media_encodings: tuple[tuple[str, str], ...] = ()
    # 8.29.0: per-custom-card prompt cache worker affinity mode (``"off"``,
    # ``"body"``, ``"header"``, or ``"both"``). ``"off"`` omits the field on
    # disk and preserves v8.28.0 headers and bodies byte for byte.
    cache_affinity: str = DEFAULT_CUSTOM_CACHE_AFFINITY
    # 8.80.0: lightweight media dialect probe summary metadata alongside the
    # reasoning dialect probe status above. Empty until a media probe runs.
    media_probe_status: str = ""
    media_probed_at: str = ""
    media_dialect_summary: str = ""
    # PR-D5 (Obj 1 Q3, Danube 032 parity): optional explicit external catalogue
    # identifiers and discovery mode. ``None`` preserves legacy behavior byte
    # for byte (unambiguous host auto-match in ladder; ``live_listing`` mode).
    models_dev_bucket: str | None = None
    litellm_provider: str | None = None
    discovery_mode: str | None = None


def _slug(display_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", display_name.lower()).strip("_")


def _slugify(display_name: str) -> str:
    return _slug(display_name) or "provider"


def custom_provider_id(display_name: str) -> str:
    """Return the id this display name claims, or ``""`` if it slugs to nothing.

    The admin API needs the id *before* calling :meth:`ProviderRegistry.add`, to
    reject a duplicate name and a name with no usable characters. Deriving it
    here keeps one implementation of the rule: a second copy in the API layer
    drifted from this one and produced ids the registry never allocated.
    """

    slug = _slug(display_name)
    return f"{CUSTOM_PROVIDER_ID_PREFIX}{slug}" if slug else ""


def _effort_enum_from_payload(value: object) -> tuple[str, ...] | None:
    """Return a stored vocabulary, or ``None`` for "never measured".

    An empty list on disk reads back as ``None`` rather than ``()``: no probe
    produces an empty vocabulary, so an empty one is a hand-edit meaning
    "forget what you learned".
    """
    if value is None:
        return None
    words = normalize_effort_words(value)
    return words or None


def _surfaces_from_payload(value: object) -> tuple[str, ...]:
    """Read back a declared surface list, falling back to today's default.

    Anything unrecognised is dropped rather than refused: a file written by a
    newer build may name a surface this one cannot speak, and the entry's keys,
    credentials and routes are all still good. An empty result -- a hand-edited
    ``[]``, or a list of nothing but unknown words -- reads back as the default
    rather than as "serves nothing", because a provider that serves no surface
    is not a configuration anyone means to write.
    """

    if not isinstance(value, list):
        return DEFAULT_CUSTOM_PROVIDER_SURFACES
    named = tuple(
        surface
        for surface in CUSTOM_PROVIDER_SURFACES
        if any(item == surface for item in value)
    )
    return named or DEFAULT_CUSTOM_PROVIDER_SURFACES


def normalize_custom_surfaces(value: object) -> tuple[str, ...]:
    """Validate a surface list an operator submitted, in canonical order.

    Raises rather than repairing, because this one reaches the registry from a
    form: a word the build does not know is a mistake worth showing, where the
    same word on disk is a file from a newer release.
    """

    if value is None:
        return DEFAULT_CUSTOM_PROVIDER_SURFACES
    if not isinstance(value, (list, tuple)):
        raise ValueError("Custom provider surfaces must be a list")
    unknown = sorted(
        str(item) for item in value if item not in CUSTOM_PROVIDER_SURFACES
    )
    if unknown:
        raise ValueError(
            f"Unknown wire surface(s): {unknown}. "
            f"Valid: {list(CUSTOM_PROVIDER_SURFACES)}"
        )
    named = tuple(
        surface for surface in CUSTOM_PROVIDER_SURFACES if surface in tuple(value)
    )
    if not named:
        raise ValueError(
            "Custom provider must serve at least one wire surface; "
            f"valid: {list(CUSTOM_PROVIDER_SURFACES)}"
        )
    return named


def _media_operations_from_payload(value: object) -> tuple[str, ...]:
    """Read back a declared media list; unknown words are dropped.

    Lenient for the same reason ``_surfaces_from_payload`` is: a file written
    by a newer build may name an operation this one cannot serve, and the
    entry's keys and routes are still good. Unlike chat surfaces, an empty
    list is a real answer -- a host that serves no media -- and reads back
    as exactly that.
    """

    if not isinstance(value, list):
        return ()
    return tuple(
        operation
        for operation in CUSTOM_MEDIA_OPERATIONS
        if any(item == operation for item in value)
    )


def normalize_custom_media_operations(value: object) -> tuple[str, ...]:
    """Validate a media list an operator submitted, in canonical order.

    Raises on a word this build does not know, like
    :func:`normalize_custom_surfaces`; an empty list is valid and means
    "serves no media".
    """

    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise ValueError("Custom provider media_operations must be a list")
    unknown = sorted(str(item) for item in value if item not in CUSTOM_MEDIA_OPERATIONS)
    if unknown:
        raise ValueError(
            f"Unknown media operation(s): {unknown}. "
            f"Valid: {list(CUSTOM_MEDIA_OPERATIONS)}"
        )
    return tuple(
        operation for operation in CUSTOM_MEDIA_OPERATIONS if operation in value
    )


def _media_encodings_from_payload(value: object) -> tuple[tuple[str, str], ...]:
    """Read back stored per-operation media encodings, dropping invalid entries."""

    if not isinstance(value, Mapping):
        return ()
    pairs: dict[str, str] = {}
    for op in CUSTOM_MEDIA_OPERATIONS:
        raw = value.get(op)
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip().lower()
        if cleaned in MEDIA_ENCODINGS:
            pairs[op] = cleaned
    return tuple(pairs.items())


def normalize_custom_media_encodings(
    value: object,
    *,
    operations: tuple[str, ...] | None = None,
) -> tuple[tuple[str, str], ...]:
    """Validate operator-submitted ``media_encodings`` in canonical operation order."""

    if value is None:
        return ()
    if not isinstance(value, Mapping):
        raise ValueError("Custom provider media_encodings must be an object")
    unknown = sorted(str(key) for key in value if key not in CUSTOM_MEDIA_OPERATIONS)
    if unknown:
        raise ValueError(
            f"Unknown media operation(s) in media_encodings: {unknown}. "
            f"Valid: {list(CUSTOM_MEDIA_OPERATIONS)}"
        )
    allowed_ops = (
        frozenset(operations)
        if operations is not None
        else frozenset(CUSTOM_MEDIA_OPERATIONS)
    )
    pairs: dict[str, str] = {}
    for op, raw_enc in value.items():
        if not isinstance(op, str) or op not in allowed_ops:
            continue
        if raw_enc is None:
            continue
        if not isinstance(raw_enc, str):
            raise ValueError(
                f"media_encodings[{op!r}] must be a string ('', 'auto', 'json', or 'multipart')"
            )
        cleaned = raw_enc.strip().lower()
        if not cleaned or cleaned == "auto":
            continue
        if cleaned not in MEDIA_ENCODINGS:
            raise ValueError(
                f"Unknown media encoding {raw_enc!r} for {op!r}. "
                f"Valid: ['auto', 'json', 'multipart']"
            )
        pairs[op] = cleaned
    return tuple((op, pairs[op]) for op in CUSTOM_MEDIA_OPERATIONS if op in pairs)


def _cache_affinity_from_payload(value: object) -> str:
    """Read back a stored ``cache_affinity`` mode; unknown words downgrade to ``off``."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in CUSTOM_CACHE_AFFINITY_MODES:
            return normalized
    return DEFAULT_CUSTOM_CACHE_AFFINITY


def normalize_custom_cache_affinity(value: object) -> str:
    """Validate a custom provider ``cache_affinity`` value submitted by API/UI."""
    if value is None:
        return DEFAULT_CUSTOM_CACHE_AFFINITY
    if not isinstance(value, str):
        raise ValueError(
            "Custom provider cache_affinity must be a string; "
            f"valid: {list(CUSTOM_CACHE_AFFINITY_MODES)}"
        )
    normalized = value.strip().lower()
    if not normalized:
        return DEFAULT_CUSTOM_CACHE_AFFINITY
    if normalized not in CUSTOM_CACHE_AFFINITY_MODES:
        raise ValueError(
            f"Unknown cache_affinity: {value!r}. "
            f"Valid: {list(CUSTOM_CACHE_AFFINITY_MODES)}"
        )
    return normalized


_CATALOG_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


def _catalog_identifier_from_payload(value: object) -> str | None:
    """Read back a stored external catalog id; malformed values read as ``None``."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or not _CATALOG_IDENTIFIER_RE.match(cleaned):
        return None
    return cleaned


def normalize_catalog_identifier(
    value: object, *, field_name: str = "catalog identifier"
) -> str | None:
    """Validate an operator-supplied ``models_dev_bucket`` or ``litellm_provider``."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string or null")
    cleaned = value.strip()
    if not cleaned:
        return None
    if not _CATALOG_IDENTIFIER_RE.match(cleaned):
        raise ValueError(
            f"Invalid {field_name}: {value!r}. Expected a clean identifier "
            "(letters, digits, '.', '_', ':', '/', '-')."
        )
    return cleaned


def _discovery_mode_from_payload(value: object) -> str | None:
    """Read back a stored ``discovery_mode``; unknown values read as ``None``."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in DISCOVERY_MODES:
            return normalized
    return None


def normalize_discovery_mode(value: object) -> str | None:
    """Validate an operator-supplied ``discovery_mode`` against ``DISCOVERY_MODES``."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"Custom provider discovery_mode must be a string; "
            f"valid: {list(DISCOVERY_MODES)}"
        )
    normalized = value.strip().lower()
    if not normalized:
        return None
    if normalized not in DISCOVERY_MODES:
        raise ValueError(
            f"Unknown discovery_mode: {value!r}. Valid: {list(DISCOVERY_MODES)}"
        )
    return normalized


def _paused_pair(item: object) -> tuple[str, str] | None:
    if not isinstance(item, list) or len(item) != 2:
        return None
    first, second = item
    if isinstance(first, str) and first and isinstance(second, str) and second:
        return (first, second)
    return None


def _paused_pairs_from_payload(value: object) -> tuple[tuple[str, str], ...]:
    """Read back the pauses a disable added, ignoring anything malformed."""
    if not isinstance(value, list):
        return ()
    pairs = (_paused_pair(item) for item in value)
    return tuple(pair for pair in pairs if pair is not None)


def _text_or_empty(value: object) -> str:
    return value if isinstance(value, str) else ""


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class ProviderRegistry:
    """Thread-safe registry of static + custom providers with persistence."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._custom: dict[str, CustomProviderEntry] = {}
        self._on_change: list[Callable[[], None]] = []
        self._loaded = False
        self._revision = 0

    @property
    def revision(self) -> int:
        """Monotonic counter bumped on every custom-provider mutation or reload."""
        with self._lock:
            return self._revision

    # ------------------------------------------------------------------ path

    def _storage_path(self) -> Path:
        if self._path is not None:
            return self._path
        return config_dir_path() / CUSTOM_PROVIDERS_FILENAME

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        path = self._storage_path()
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning(
                "Custom provider registry load failed: path={} reason={}",
                path,
                exc,
            )
            return
        providers = payload.get("providers") if isinstance(payload, dict) else None
        if not isinstance(providers, list):
            return
        for item in providers:
            entry = self._entry_from_payload(item)
            if entry is not None and entry.provider_id not in self._custom:
                self._custom[entry.provider_id] = entry

    @staticmethod
    def _entry_from_payload(item: object) -> CustomProviderEntry | None:
        if not isinstance(item, dict):
            return None
        provider_id = item.get("provider_id")
        if isinstance(provider_id, str) and provider_id in RESERVED_PROVIDER_IDS:
            # A hand-edited file is the only way one of these reaches here.
            logger.warning(
                "CUSTOM PROVIDER: '{}' is a reserved id; ignoring the entry",
                provider_id,
            )
            return None
        display_name = item.get("display_name")
        base_url = item.get("base_url")
        api_keys = item.get("api_keys")
        if not (
            isinstance(provider_id, str)
            and provider_id.startswith(CUSTOM_PROVIDER_ID_PREFIX)
            and isinstance(display_name, str)
            and isinstance(base_url, str)
            and isinstance(api_keys, list)
        ):
            return None
        keys = tuple(key for key in api_keys if isinstance(key, str) and key.strip())
        rotation = item.get("credential_rotation")
        proxy = item.get("proxy")
        added_at = item.get("added_at")
        return CustomProviderEntry(
            provider_id=provider_id,
            display_name=display_name,
            base_url=base_url,
            api_keys=keys,
            credential_rotation=(
                rotation
                if isinstance(rotation, str)
                and rotation in CUSTOM_CREDENTIAL_ROTATION_POLICIES
                else DEFAULT_CUSTOM_CREDENTIAL_ROTATION
            ),
            proxy=proxy if isinstance(proxy, str) and proxy.strip() else None,
            enabled=bool(item.get("enabled", True)),
            added_at=added_at if isinstance(added_at, str) else "",
            reasoning_effort_enum=_effort_enum_from_payload(
                item.get("reasoning_effort_enum")
            ),
            reasoning_field_ignored=bool(item.get("reasoning_field_ignored", False)),
            reasoning_probe_status=_text_or_empty(item.get("reasoning_probe_status")),
            reasoning_probed_at=_text_or_empty(item.get("reasoning_probed_at")),
            surfaces=_surfaces_from_payload(item.get("surfaces")),
            auto_paused_refs=_paused_pairs_from_payload(item.get("auto_paused_refs")),
            media_operations=_media_operations_from_payload(
                item.get("media_operations")
            ),
            media_encodings=_media_encodings_from_payload(item.get("media_encodings")),
            cache_affinity=_cache_affinity_from_payload(item.get("cache_affinity")),
            media_probe_status=_text_or_empty(item.get("media_probe_status")),
            media_probed_at=_text_or_empty(item.get("media_probed_at")),
            media_dialect_summary=_text_or_empty(item.get("media_dialect_summary")),
            models_dev_bucket=_catalog_identifier_from_payload(
                item.get("models_dev_bucket")
            ),
            litellm_provider=_catalog_identifier_from_payload(
                item.get("litellm_provider")
            ),
            discovery_mode=_discovery_mode_from_payload(item.get("discovery_mode")),
        )

    # ------------------------------------------------------------- persistence

    def _persist_locked(self) -> None:
        path = self._storage_path()
        payload = {
            "providers": [
                {
                    "provider_id": entry.provider_id,
                    "display_name": entry.display_name,
                    "base_url": entry.base_url,
                    "api_keys": list(entry.api_keys),
                    "credential_rotation": entry.credential_rotation,
                    "proxy": entry.proxy,
                    "enabled": entry.enabled,
                    "added_at": entry.added_at,
                    "reasoning_effort_enum": (
                        None
                        if entry.reasoning_effort_enum is None
                        else list(entry.reasoning_effort_enum)
                    ),
                    "reasoning_field_ignored": entry.reasoning_field_ignored,
                    "reasoning_probe_status": entry.reasoning_probe_status,
                    "reasoning_probed_at": entry.reasoning_probed_at,
                    # Always written, including the default, so the file says
                    # what this install serves rather than leaving a reader to
                    # infer it. An older build ignores the key entirely.
                    "surfaces": list(entry.surfaces),
                    "auto_paused_refs": [
                        [paused_key, model_ref]
                        for paused_key, model_ref in entry.auto_paused_refs
                    ],
                    # Written only when something is declared, so the file
                    # of an install that never ticks a media box stays
                    # byte-for-byte what earlier builds wrote.
                    **(
                        {"media_operations": list(entry.media_operations)}
                        if entry.media_operations
                        else {}
                    ),
                    **(
                        {"media_encodings": dict(entry.media_encodings)}
                        if entry.media_encodings
                        else {}
                    ),
                    **(
                        {"cache_affinity": entry.cache_affinity}
                        if entry.cache_affinity != DEFAULT_CUSTOM_CACHE_AFFINITY
                        else {}
                    ),
                    **(
                        {"media_probe_status": entry.media_probe_status}
                        if entry.media_probe_status
                        else {}
                    ),
                    **(
                        {"media_probed_at": entry.media_probed_at}
                        if entry.media_probed_at
                        else {}
                    ),
                    **(
                        {"media_dialect_summary": entry.media_dialect_summary}
                        if entry.media_dialect_summary
                        else {}
                    ),
                    **(
                        {"models_dev_bucket": entry.models_dev_bucket}
                        if entry.models_dev_bucket
                        else {}
                    ),
                    **(
                        {"litellm_provider": entry.litellm_provider}
                        if entry.litellm_provider
                        else {}
                    ),
                    **(
                        {"discovery_mode": entry.discovery_mode}
                        if entry.discovery_mode
                        else {}
                    ),
                }
                for entry in self._custom.values()
            ]
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temp_path.write_text(
            json.dumps(payload, ensure_ascii=True, indent=2) + "\n",
            encoding="utf-8",
        )
        temp_path.replace(path)

    # ------------------------------------------------------------------ reads

    def list_custom(self) -> tuple[CustomProviderEntry, ...]:
        """Return all custom providers in insertion order (enabled or not)."""
        with self._lock:
            self._ensure_loaded()
            return tuple(self._custom.values())

    def get(self, provider_id: str) -> CustomProviderEntry | None:
        """Return one custom provider entry by id, if present."""
        with self._lock:
            self._ensure_loaded()
            return self._custom.get(provider_id)

    def all_descriptors(self) -> Mapping[str, ProviderDescriptor]:
        """Return static catalog descriptors plus enabled custom providers."""
        with self._lock:
            self._ensure_loaded()
            descriptors: dict[str, ProviderDescriptor] = dict(PROVIDER_CATALOG)
            for entry in self._custom.values():
                if entry.enabled:
                    descriptors[entry.provider_id] = self.descriptor_for(entry)
            return descriptors

    def supported_ids(self) -> tuple[str, ...]:
        """Return static catalog order followed by enabled custom ids."""
        return tuple(self.all_descriptors())

    def configurable_ids(self) -> tuple[str, ...]:
        """Ids a ``MODEL*`` route setting may name, disabled customs included.

        Deliberately not :meth:`supported_ids`. Runtime asks "can I build this
        provider right now", and a disabled entry must answer no -- that is
        what disabling is. Settings validation asks a different question:
        "is this a provider this install knows about", and for a custom entry
        the operator switched off for the afternoon the answer is yes. Fusing
        the two is what made ``Settings()`` raise ``ValidationError`` on every
        ``MODEL*`` naming a disabled custom provider, taking the whole process
        down rather than the one route.
        """
        with self._lock:
            self._ensure_loaded()
            return tuple(PROVIDER_CATALOG) + tuple(
                provider_id
                for provider_id in self._custom
                if provider_id not in PROVIDER_CATALOG
            )

    @staticmethod
    def descriptor_for(entry: CustomProviderEntry) -> ProviderDescriptor:
        """Build the dynamic descriptor for one custom provider entry."""
        return ProviderDescriptor(
            provider_id=entry.provider_id,
            display_name=entry.display_name,
            static_credential=entry.api_keys[0] if entry.api_keys else None,
            default_base_url=entry.base_url,
            dynamic=True,
            reasoning_effort_enum=entry.reasoning_effort_enum,
            response_surfaces=entry.surfaces,
            media_surfaces=custom_media_surfaces(
                entry.media_operations, dict(entry.media_encodings)
            ),
            cache_affinity=entry.cache_affinity,
            discovery_mode=entry.discovery_mode or DEFAULT_DISCOVERY_MODE,
            models_dev_bucket=entry.models_dev_bucket,
            litellm_provider=entry.litellm_provider,
        )

    # ---------------------------------------------------------------- mutations

    def add(
        self,
        display_name: str,
        base_url: str,
        api_keys: tuple[str, ...] | list[str],
        credential_rotation: str = DEFAULT_CUSTOM_CREDENTIAL_ROTATION,
        proxy: str | None = None,
        enabled: bool = True,
        surfaces: tuple[str, ...] | list[str] | None = None,
        media_operations: tuple[str, ...] | list[str] | None = None,
        media_encodings: Mapping[str, str] | None = None,
        cache_affinity: str | None = None,
        models_dev_bucket: str | None = None,
        litellm_provider: str | None = None,
        discovery_mode: str | None = None,
    ) -> CustomProviderEntry:
        """Register a new custom provider; the id is slugged from the name."""
        name = display_name.strip()
        if not name:
            raise ValueError("Custom provider display_name must not be empty")
        if _slug(name) in RESERVED_PROVIDER_IDS:
            raise ValueError(
                f"'{_slug(name)}' is reserved for MCC's own coding-agent tier "
                f"aliases (mcc/cyber, mcc/best, mcc/good, mcc/medium, "
                f"mcc/cheap, mcc/vision). Choose another name."
            )
        url = base_url.strip()
        if not url:
            raise ValueError("Custom provider base_url must not be empty")
        keys = tuple(key for key in (k.strip() for k in api_keys) if key)
        if not keys:
            raise ValueError("Custom provider requires at least one API key")
        if credential_rotation not in CUSTOM_CREDENTIAL_ROTATION_POLICIES:
            raise ValueError(
                f"Unknown credential_rotation: {credential_rotation!r}. "
                f"Valid: {sorted(CUSTOM_CREDENTIAL_ROTATION_POLICIES)}"
            )
        declared = normalize_custom_surfaces(surfaces)
        declared_media = normalize_custom_media_operations(media_operations)
        declared_media_encodings = normalize_custom_media_encodings(
            media_encodings, operations=declared_media
        )
        declared_affinity = normalize_custom_cache_affinity(cache_affinity)
        declared_models_dev_bucket = normalize_catalog_identifier(
            models_dev_bucket, field_name="models_dev_bucket"
        )
        declared_litellm_provider = normalize_catalog_identifier(
            litellm_provider, field_name="litellm_provider"
        )
        declared_discovery_mode = normalize_discovery_mode(discovery_mode)
        with self._lock:
            self._ensure_loaded()
            provider_id = self._unique_provider_id_locked(name)
            entry = CustomProviderEntry(
                provider_id=provider_id,
                display_name=name,
                base_url=url,
                api_keys=keys,
                credential_rotation=credential_rotation,
                proxy=proxy.strip()
                if isinstance(proxy, str) and proxy.strip()
                else None,
                enabled=enabled,
                added_at=_utc_now_iso(),
                surfaces=declared,
                media_operations=declared_media,
                media_encodings=declared_media_encodings,
                cache_affinity=declared_affinity,
                models_dev_bucket=declared_models_dev_bucket,
                litellm_provider=declared_litellm_provider,
                discovery_mode=declared_discovery_mode,
            )
            self._custom[provider_id] = entry
            self._revision += 1
            self._persist_locked()
        self._notify_change()
        return entry

    def _unique_provider_id_locked(self, display_name: str) -> str:
        base = f"{CUSTOM_PROVIDER_ID_PREFIX}{_slugify(display_name)}"
        taken = set(PROVIDER_CATALOG) | set(self._custom)
        candidate = base
        suffix = 2
        while candidate in taken:
            candidate = f"{base}_{suffix}"
            suffix += 1
        return candidate

    def update(
        self,
        provider_id: str,
        *,
        display_name: str | None = None,
        base_url: str | None = None,
        api_keys: tuple[str, ...] | list[str] | None = None,
        credential_rotation: str | None = None,
        proxy: str | None | object = _UNSET,
        enabled: bool | None = None,
        reasoning_effort_enum: tuple[str, ...] | list[str] | None | object = _UNSET,
        reasoning_field_ignored: bool | None = None,
        reasoning_probe_status: str | None = None,
        reasoning_probed_at: str | None = None,
        surfaces: tuple[str, ...] | list[str] | None = None,
        auto_paused_refs: tuple[tuple[str, str], ...] | None = None,
        media_operations: tuple[str, ...] | list[str] | None = None,
        media_encodings: Mapping[str, str] | None = None,
        cache_affinity: str | None = None,
        media_probe_status: str | None = None,
        media_probed_at: str | None = None,
        media_dialect_summary: str | None = None,
        models_dev_bucket: str | None | object = _UNSET,
        litellm_provider: str | None | object = _UNSET,
        discovery_mode: str | None | object = _UNSET,
    ) -> CustomProviderEntry:
        """Update fields of one custom provider and return the new entry."""
        with self._lock:
            self._ensure_loaded()
            current = self._custom.get(provider_id)
            if current is None:
                raise KeyError(f"Unknown custom provider: {provider_id!r}")
            if credential_rotation is not None and (
                credential_rotation not in CUSTOM_CREDENTIAL_ROTATION_POLICIES
            ):
                raise ValueError(
                    f"Unknown credential_rotation: {credential_rotation!r}. "
                    f"Valid: {sorted(CUSTOM_CREDENTIAL_ROTATION_POLICIES)}"
                )
            updated_media_operations = (
                current.media_operations
                if media_operations is None
                else normalize_custom_media_operations(media_operations)
            )
            if media_encodings is not None:
                updated_media_encodings = normalize_custom_media_encodings(
                    media_encodings, operations=updated_media_operations
                )
            elif media_operations is not None:
                updated_media_encodings = tuple(
                    (op, enc)
                    for op, enc in current.media_encodings
                    if op in updated_media_operations
                )
            else:
                updated_media_encodings = current.media_encodings
            updated = CustomProviderEntry(
                provider_id=current.provider_id,
                display_name=(
                    display_name.strip()
                    if isinstance(display_name, str) and display_name.strip()
                    else current.display_name
                ),
                base_url=(
                    base_url.strip()
                    if isinstance(base_url, str) and base_url.strip()
                    else current.base_url
                ),
                api_keys=(
                    tuple(key for key in (k.strip() for k in api_keys) if key)
                    if api_keys is not None
                    else current.api_keys
                ),
                credential_rotation=(
                    credential_rotation
                    if credential_rotation is not None
                    else current.credential_rotation
                ),
                proxy=(
                    current.proxy
                    if proxy is _UNSET
                    else (
                        proxy.strip()
                        if isinstance(proxy, str) and proxy.strip()
                        else None
                    )
                ),
                enabled=current.enabled if enabled is None else bool(enabled),
                added_at=current.added_at,
                reasoning_effort_enum=(
                    current.reasoning_effort_enum
                    if reasoning_effort_enum is _UNSET
                    else _effort_enum_from_payload(reasoning_effort_enum)
                ),
                reasoning_field_ignored=(
                    current.reasoning_field_ignored
                    if reasoning_field_ignored is None
                    else bool(reasoning_field_ignored)
                ),
                reasoning_probe_status=(
                    current.reasoning_probe_status
                    if reasoning_probe_status is None
                    else reasoning_probe_status
                ),
                reasoning_probed_at=(
                    current.reasoning_probed_at
                    if reasoning_probed_at is None
                    else reasoning_probed_at
                ),
                surfaces=(
                    current.surfaces
                    if surfaces is None
                    else normalize_custom_surfaces(surfaces)
                ),
                auto_paused_refs=(
                    current.auto_paused_refs
                    if auto_paused_refs is None
                    else tuple(auto_paused_refs)
                ),
                media_operations=updated_media_operations,
                media_encodings=updated_media_encodings,
                cache_affinity=(
                    current.cache_affinity
                    if cache_affinity is None
                    else normalize_custom_cache_affinity(cache_affinity)
                ),
                media_probe_status=(
                    current.media_probe_status
                    if media_probe_status is None
                    else media_probe_status
                ),
                media_probed_at=(
                    current.media_probed_at
                    if media_probed_at is None
                    else media_probed_at
                ),
                media_dialect_summary=(
                    current.media_dialect_summary
                    if media_dialect_summary is None
                    else media_dialect_summary
                ),
                models_dev_bucket=(
                    current.models_dev_bucket
                    if models_dev_bucket is _UNSET
                    else normalize_catalog_identifier(
                        models_dev_bucket, field_name="models_dev_bucket"
                    )
                ),
                litellm_provider=(
                    current.litellm_provider
                    if litellm_provider is _UNSET
                    else normalize_catalog_identifier(
                        litellm_provider, field_name="litellm_provider"
                    )
                ),
                discovery_mode=(
                    current.discovery_mode
                    if discovery_mode is _UNSET
                    else normalize_discovery_mode(discovery_mode)
                ),
            )
            self._custom[provider_id] = updated
            self._revision += 1
            self._persist_locked()
        self._notify_change()
        return updated

    def remove(self, provider_id: str) -> CustomProviderEntry:
        """Remove one custom provider and return the removed entry."""
        with self._lock:
            self._ensure_loaded()
            entry = self._custom.pop(provider_id, None)
            if entry is None:
                raise KeyError(f"Unknown custom provider: {provider_id!r}")
            self._revision += 1
            self._persist_locked()
        self._notify_change()
        return entry

    # ------------------------------------------------------------------ hooks

    def on_change(self, callback: Callable[[], None]) -> None:
        """Register a callback invoked after every registry mutation."""
        with self._lock:
            self._on_change.append(callback)

    def _notify_change(self) -> None:
        with self._lock:
            callbacks = tuple(self._on_change)
        for callback in callbacks:
            try:
                callback()
            except Exception as exc:
                logger.warning("Custom provider on_change hook failed: {}", exc)

    # ------------------------------------------------------------------ test

    def _reset_for_tests(self) -> None:
        with self._lock:
            self._custom.clear()
            self._on_change.clear()
            self._loaded = False
            self._revision += 1


_registry_lock = threading.Lock()
_registry: ProviderRegistry | None = None


def get_provider_registry() -> ProviderRegistry:
    """Return the process-wide provider registry (lazy, loads once)."""
    global _registry
    if _registry is None:
        with _registry_lock:
            if _registry is None:
                _registry = ProviderRegistry()
    return _registry


def reset_provider_registry() -> None:
    """Drop the process-wide registry singleton (test isolation)."""
    global _registry
    with _registry_lock:
        _registry = None

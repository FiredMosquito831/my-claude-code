"""Build and keep every provider's media stack.

The factory shape of ``providers/runtime/factory.py`` (key pool over per-key
nodes, a proxy chain over lazily built legs, a limiter per leaf built from the
provider configuration), copied for media and fed from the same
``build_provider_config`` so a key, a base URL, a proxy chain or a retry setting
means the same thing on both sides.

The stacks outlive requests -- a key benched by a 429 must stay benched for the
next request -- and are rebuilt, with fresh books, when the provider's resolved
configuration changes, the way a chain save rebuilds the chat provider. A
replaced stack is closed at shutdown rather than immediately, so a request
still holding it finishes on the client it started with.

An accepted video job is read through the same stacks (``job_client``): the
key that accepted it is found again by its fingerprint -- never by position
alone, since the operator may have reordered or removed keys since -- and the
job's calls go out through that key's own leaf.
"""

import dataclasses
import functools

import httpx
from loguru import logger

from my_claude_code.application.errors import UnknownProviderError
from my_claude_code.application.media.capabilities import (
    MediaCapabilityInputs,
    resolve_media_capability_profile,
)
from my_claude_code.application.media.endpoint_ladder import (
    ResolvedMediaEndpointLadder,
    resolve_media_endpoint_ladder,
)
from my_claude_code.application.media.executor import media_route_health_registry
from my_claude_code.application.media.ports import (
    MediaJobClient,
    MediaProviderResolver,
)
from my_claude_code.config.constants import (
    PROVIDER_RATE_LIMIT_DEFAULT,
    PROVIDER_RATE_WINDOW_DEFAULT,
    PROXY_CONNECT_TIMEOUT_SECONDS_DEFAULT,
)
from my_claude_code.config.credential_names import credential_fingerprint
from my_claude_code.config.credentials import mask_key_label, mask_proxy_label
from my_claude_code.config.media_overrides import (
    current_media_overrides,
    merged_capability_overrides,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE,
    MediaSurface,
)
from my_claude_code.config.provider_catalog import ProviderDescriptor
from my_claude_code.config.provider_registry import get_provider_registry
from my_claude_code.config.settings import Settings, get_settings
from my_claude_code.core.proxy_attribution import DIRECT_PROXY_LABEL
from my_claude_code.providers.base import MaskedRefusalPlan, ProviderConfig
from my_claude_code.providers.chatgpt_oauth.credentials import load_chatgpt_accounts
from my_claude_code.providers.cloudflare import cloudflare_ai_base_url
from my_claude_code.providers.credential_rotation import CredentialRotationState
from my_claude_code.providers.model_listing import cached_provider_model_info
from my_claude_code.providers.proxy_keepalive import proxied_leg_keepalive
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from my_claude_code.providers.recovery import learned_fact_store
from my_claude_code.providers.runtime.config import build_provider_config
from my_claude_code.providers.runtime.exit_rotation import credential_identity
from my_claude_code.providers.runtime.litellm_prices import litellm_model_catalogue
from my_claude_code.providers.runtime.models_dev import models_dev_entry_lookup
from my_claude_code.providers.runtime.openrouter_catalogue import (
    openrouter_live_catalogue,
)
from my_claude_code.providers.runtime.proxy_leg import ProxiedLegRateLimiter

from .chatgpt_oauth import ChatGPTOAuthMediaNode, normalize_chatgpt_oauth_base_url
from .download import ResolveHost
from .jobs import PinnedMediaClient
from .key_pool import MediaKeyPool
from .leaf import MediaLeaf, MediaNode
from .leases import MediaLeases, MediaStackClosedError
from .proxy_pool import MediaProxyPool, MediaProxyRotationState
from .refusal import MediaRefusalNode


def _leaf_limiter(config: ProviderConfig, *, proxied_leg: bool) -> ProviderRateLimiter:
    """The limiter a chat leaf gets from ``_create_leaf_provider``, fresh."""

    limiter_class = ProxiedLegRateLimiter if proxied_leg else ProviderRateLimiter
    return limiter_class(
        rate_limit=(
            PROVIDER_RATE_LIMIT_DEFAULT
            if config.rate_limit is None
            else config.rate_limit
        ),
        rate_window=(
            PROVIDER_RATE_WINDOW_DEFAULT
            if not config.rate_window
            else config.rate_window
        ),
        max_concurrency=config.max_concurrency,
        max_retries=max(0, config.retry_attempts - 1),
        backoff_base_seconds=config.retry_backoff_base_seconds,
        backoff_max_seconds=config.retry_backoff_max_seconds,
        backoff_jitter_seconds=config.retry_backoff_jitter_seconds,
        routes_around_model=config.routes_around_model,
        cooldown=config.rate_limit_cooldown(),
    )


def _keys(config: ProviderConfig) -> tuple[str, ...]:
    return tuple(config.api_keys or ((config.api_key,) if config.api_key else ()))


def _pinned_key_index(
    keys: tuple[str, ...], fingerprint: str | None, key_index: int | None
) -> int | None:
    """Where the key that accepted a job sits now, or ``None`` if it is gone."""

    if fingerprint is not None:
        for index, key in enumerate(keys):
            if credential_fingerprint(key) == fingerprint:
                return index
        return None
    if not keys:
        # A keyless provider (a local host): its one leaf is the job's.
        return 0
    if key_index is not None and 0 <= key_index < len(keys):
        return key_index
    return None


def _chatgpt_oauth_account_ids() -> tuple[str, ...]:
    """Every stored ChatGPT account id in slot order. Never raises."""

    try:
        return tuple(
            record.id for record in load_chatgpt_accounts(migrate=False) if record.id
        )
    except Exception:  # pragma: no cover - a store problem is not a crash
        return ()


def _uses_chatgpt_oauth_media(descriptor: ProviderDescriptor) -> bool:
    return any(
        surface.shape == MEDIA_SHAPE_CHATGPT_OAUTH_RESPONSES_IMAGE
        for surface in descriptor.media_surfaces
    )


class MediaRegistry:
    """The process-wide owner of every provider's media stack."""

    def __init__(
        self,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        resolve_host: ResolveHost | None = None,
    ) -> None:
        self._transport = transport
        self._resolve_host = resolve_host
        self._entries: dict[str, tuple[ProviderConfig, MediaNode]] = {}
        # What each held stack was built to serve. Part of "has this provider
        # changed" beside its config, because a custom provider's declared
        # media endpoints (7.67.0) live on its descriptor, not in the config a
        # stack is keyed on; a static provider's never change.
        self._declared: dict[str, tuple[MediaSurface, ...]] = {}
        self._oauth_accounts: dict[str, tuple[str, ...]] = {}
        # F-MEM-3: nodes replaced by a rebuild, kept only until their last
        # lease is given back and the node has closed (or ``close()`` runs).
        self._retired: list[MediaNode] = []
        self._latest_settings: Settings | None = None

    def resolver(self, settings: Settings) -> MediaProviderResolver:
        return lambda provider_id: self.resolve(provider_id, settings)

    def resolve(self, provider_id: str, settings: Settings) -> MediaNode:
        self._latest_settings = settings
        descriptors = get_provider_registry().all_descriptors()
        descriptor = descriptors.get(provider_id)
        if descriptor is None:
            raise UnknownProviderError.for_provider(provider_id, descriptors)
        config = build_provider_config(descriptor, settings)
        if provider_id == "cloudflare":
            account_id = (getattr(settings, "cloudflare_account_id", "") or "").strip()
            if account_id and "/accounts/" not in config.base_url:
                config = dataclasses.replace(
                    config,
                    base_url=cloudflare_ai_base_url(config.base_url, account_id),
                )
        account_ids: tuple[str, ...] = (
            _chatgpt_oauth_account_ids()
            if _uses_chatgpt_oauth_media(descriptor)
            else ()
        )
        entry = self._entries.get(provider_id)
        if (
            entry is not None
            and entry[0] == config
            and self._declared.get(provider_id) == descriptor.media_surfaces
            and self._oauth_accounts.get(provider_id, ()) == account_ids
        ):
            return entry[1]
        node = self._build(descriptor, config, settings, account_ids=account_ids)
        if entry is not None:
            self._retire(entry[1])
        self._entries[provider_id] = (config, node)
        self._declared[provider_id] = descriptor.media_surfaces
        self._oauth_accounts[provider_id] = account_ids
        return node

    def key_fingerprint(
        self, settings: Settings, provider_id: str, key_index: int | None
    ) -> str | None:
        """The stable id of the key at ``key_index`` (never the key itself)."""

        self.resolve(provider_id, settings)
        keys = _keys(self._entries[provider_id][0])
        if key_index is None or not 0 <= key_index < len(keys):
            return None
        return credential_fingerprint(keys[key_index])

    def job_client(
        self,
        settings: Settings,
        provider_id: str,
        *,
        key_fingerprint: str | None,
        key_index: int | None,
        proxy_label: str | None,
    ) -> MediaJobClient | None:
        """The pinned client for a job; ``None`` when the key that took it is gone."""

        node = self.resolve(provider_id, settings)
        keys = _keys(self._entries[provider_id][0])
        index = _pinned_key_index(keys, key_fingerprint, key_index)
        if index is None:
            return None
        leaf = node.leaf_for(index, proxy_label)
        if leaf is None:
            return None
        # F-MEM-3: a pinned job keeps the stack it was accepted on open, across
        # a rebuild, until the route that used it calls ``release``.
        leases = _node_leases(node)
        release = None
        if leases is not None:
            try:
                leases.acquire()
            except MediaStackClosedError:
                return None
            release = leases.release
        return PinnedMediaClient(
            leaf,
            key_index=index,
            state=node.state if isinstance(node, MediaKeyPool) else None,
            health=media_route_health_registry(settings),
            release=release,
        )

    def node(self, provider_id: str) -> MediaNode | None:
        """The stack currently held for ``provider_id``, if one was built."""

        entry = self._entries.get(provider_id)
        return None if entry is None else entry[1]

    def forget(self) -> None:
        """Drop every stack without closing it. For the test suite only."""

        self._entries.clear()
        self._declared.clear()
        self._oauth_accounts.clear()
        self._retired = []

    async def close(self) -> None:
        nodes = [node for _config, node in self._entries.values()] + list(self._retired)
        self._entries.clear()
        self._declared.clear()
        self._oauth_accounts.clear()
        self._retired = []
        seen: set[int] = set()
        for node in nodes:
            if id(node) in seen:
                continue
            seen.add(id(node))
            leases = _node_leases(node)
            if leases is not None:
                await leases.close()
                continue
            try:
                await node.cleanup()
            except Exception as exc:
                logger.debug("Media stack close failed: {}", type(exc).__name__)

    def _retire(self, node: MediaNode) -> None:
        """Mark a replaced stack retired and keep it only while still in use.

        F-MEM-3: a retired node closes now when nothing holds a lease on it;
        otherwise its last lease holder closes it. Nodes already closed are
        dropped from the list so a long-lived registry holds no reference to
        them.
        """

        self._retired = [item for item in self._retired if not _node_closed(item)]
        leases = _node_leases(node)
        if leases is None:
            # A node type without leases (a test double): keep the old
            # shutdown-only behaviour rather than closing it blind.
            self._retired.append(node)
            return
        leases.retire()
        if not leases.closed:
            self._retired.append(node)

    async def drain_retired(self) -> int:
        """Close every retired stack no lease uses now; drop closed ones.

        Returns how many nodes closed in this call. A retired node whose
        lease is still held stays listed and closes when that lease is given
        back (or at ``close``).
        """

        closed_now = 0
        for node in list(self._retired):
            leases = _node_leases(node)
            if leases is None:
                continue
            if await leases.settle():
                closed_now += 1
        self._retired = [item for item in self._retired if not _node_closed(item)]
        return closed_now

    def _current_settings(self) -> Settings:
        return (
            self._latest_settings
            if self._latest_settings is not None
            else get_settings()
        )

    @staticmethod
    def _resolve_endpoint_ladder(
        target_ref: str,
        operation: str,
        surfaces: tuple[MediaSurface, ...],
        *,
        settings: Settings | None = None,
    ) -> ResolvedMediaEndpointLadder:
        overrides = current_media_overrides()
        provider_id, sep, item_key = target_ref.strip().partition("/")
        capability_profile = None
        if sep and provider_id and item_key:
            info = cached_provider_model_info(provider_id, item_key)
            active_settings = settings if settings is not None else get_settings()
            live = openrouter_live_catalogue(active_settings)
            litellm = litellm_model_catalogue(active_settings)
            live_entry = None if live is None else live(provider_id, item_key)
            litellm_entry = None if litellm is None else litellm(provider_id, item_key)
            models_dev_entry, models_dev_as_of = models_dev_entry_lookup()(
                provider_id, item_key
            )
            cap_overrides = merged_capability_overrides(
                overrides, target_ref, (operation,)
            )
            if (
                info is not None
                or live_entry is not None
                or litellm_entry is not None
                or models_dev_entry is not None
                or cap_overrides
            ):
                capability_profile = resolve_media_capability_profile(
                    target_ref,
                    MediaCapabilityInputs(
                        provider_info=info,
                        surfaces=surfaces,
                        openrouter_live=live_entry,
                        models_dev_entry=models_dev_entry,
                        litellm_entry=litellm_entry,
                        operator_overrides=cap_overrides,
                        openrouter_live_as_of=(
                            None if live is None else live.fetched_at
                        ),
                        models_dev_as_of=models_dev_as_of,
                    ),
                )
        return resolve_media_endpoint_ladder(
            target_ref,
            operation,
            surfaces=surfaces,
            capability_profile=capability_profile,
            overrides=overrides,
            learned_facts=learned_fact_store().all_facts(),
        )

    def _leaf(
        self,
        descriptor: ProviderDescriptor,
        config: ProviderConfig,
        *,
        proxied_leg: bool,
        proxy_label: str = "",
        settings: Settings | None = None,
        account_ids: tuple[str, ...] = (),
    ) -> MediaNode:
        active_settings = settings if settings is not None else self._current_settings()
        bound_ladder = functools.partial(
            self._resolve_endpoint_ladder, settings=active_settings
        )
        if _uses_chatgpt_oauth_media(descriptor):
            normalized_base = normalize_chatgpt_oauth_base_url(config.base_url)
            if normalized_base != config.base_url:
                config = dataclasses.replace(config, base_url=normalized_base)
            pinned = config.oauth_account_id
            first_account = account_ids[0] if account_ids else ""
            header_account_id = (
                getattr(active_settings, "chatgpt_oauth_account_id", "")
                if not pinned or pinned == first_account
                else ""
            )
            return ChatGPTOAuthMediaNode(
                provider_id=descriptor.provider_id,
                config=config,
                surfaces=descriptor.media_surfaces,
                rate_limiter=_leaf_limiter(config, proxied_leg=proxied_leg),
                transport=self._transport,
                proxy_label=proxy_label,
                account_id=header_account_id,
                pinned_account_id=pinned,
                endpoint_ladder=bound_ladder,
                settings_getter=self._current_settings,
            )
        return MediaLeaf(
            provider_id=descriptor.provider_id,
            config=config,
            surfaces=descriptor.media_surfaces,
            rate_limiter=_leaf_limiter(config, proxied_leg=proxied_leg),
            transport=self._transport,
            proxy_label=proxy_label,
            endpoint_ladder=bound_ladder,
            settings_getter=self._current_settings,
            resolve_host=self._resolve_host,
        )

    def _single(
        self,
        descriptor: ProviderDescriptor,
        config: ProviderConfig,
        settings: Settings,
        *,
        account_ids: tuple[str, ...] = (),
    ) -> MediaNode:
        plan = config.proxy_chain
        if isinstance(plan, MaskedRefusalPlan):
            # Direct fallback off and nothing in the chain to route through
            # (7.78.8): the leaf below would have no proxy at all.
            return MediaRefusalNode(
                provider_id=descriptor.provider_id,
                config=config,
                surfaces=descriptor.media_surfaces,
                message=plan.reason,
            )
        if plan is None or len(plan.legs) < 2:
            # One fixed way out names itself in the log (7.79.2, C-9 b): a
            # one-entry chain's entry, else the static proxy's masked address.
            # No proxy at all records nothing, as before.
            return self._leaf(
                descriptor,
                config,
                proxied_leg=False,
                proxy_label=config.proxy_label
                or (mask_proxy_label(config.proxy) if config.proxy else ""),
                settings=settings,
                account_ids=account_ids,
            )
        legs = plan.legs
        labels = tuple(leg.label or DIRECT_PROXY_LABEL for leg in legs)
        connect_timeout = float(
            getattr(settings, "proxy_connect_timeout_seconds", None)
            or PROXY_CONNECT_TIMEOUT_SECONDS_DEFAULT
        )
        # Chat's rule (7.94.0): a proxied leg's clients keep an idle
        # connection for PROXY_KEEPALIVE_SECONDS; ``None`` at 0.
        keepalive_expiry = proxied_leg_keepalive(settings)

        def build_leg(index: int) -> MediaNode:
            url = legs[index].url if index < len(legs) else ""
            if not url:
                return self._leaf(
                    descriptor,
                    dataclasses.replace(config, proxy=url, proxy_chain=None),
                    proxied_leg=False,
                    settings=settings,
                    account_ids=account_ids,
                )
            leaf = self._leaf(
                descriptor,
                dataclasses.replace(
                    config,
                    proxy=url,
                    proxy_chain=None,
                    http_connect_timeout=connect_timeout,
                    http_keepalive_expiry=keepalive_expiry,
                ),
                proxied_leg=True,
                settings=settings,
                account_ids=account_ids,
            )
            limiter = getattr(leaf, "rate_limiter", None)
            if plan.until_served and isinstance(limiter, ProxiedLegRateLimiter):
                # Chat's rule for a ticked chain (7.81.0): what the exit
                # refused or dropped is not retried on the same exit.
                limiter.arm_exit_stops(
                    transport=True, rate_limit="rate_limit" in plan.on
                )
            return leaf

        credential, credential_label = (
            credential_identity(config) if plan.until_served else ("", "")
        )
        state = MediaProxyRotationState(
            len(legs),
            plan.policy,
            labels=labels,
            provider_id=descriptor.provider_id,
            scope=plan.scope,
            until_served=plan.until_served,
            credential=credential,
            credential_label=credential_label,
        )
        return MediaProxyPool(
            build_leg,
            state,
            labels=labels,
            plan=plan,
            provider_id=descriptor.provider_id,
            max_open_legs=int(getattr(settings, "proxy_max_open_legs", 0) or 0),
            max_live_failures=int(getattr(settings, "proxy_max_live_failures", 0) or 0),
            name=descriptor.display_name,
            base_url=config.base_url,
        )

    def _build(
        self,
        descriptor: ProviderDescriptor,
        config: ProviderConfig,
        settings: Settings,
        *,
        account_ids: tuple[str, ...] = (),
    ) -> MediaNode:
        if _uses_chatgpt_oauth_media(descriptor) and len(account_ids) >= 2:
            providers = [
                self._single(
                    descriptor,
                    dataclasses.replace(
                        config,
                        credential_rotation="single",
                        oauth_account_id=account_id,
                    ),
                    settings,
                    account_ids=account_ids,
                )
                for account_id in account_ids
            ]
            state = CredentialRotationState(
                len(providers),
                config.credential_rotation,
                rate_limit_seconds=config.rate_limit_cooldown_seconds,
                lockout_tiers=config.lockout_tiers,
                model_bench_escalation=config.credential_model_bench_escalation,
                cooldown=config.rate_limit_cooldown(),
            )
            return MediaKeyPool(
                providers,
                state,
                key_labels=account_ids,
                provider_id=descriptor.provider_id,
                routes_around_model=config.routes_around_model,
            )
        keys = config.api_keys or ((config.api_key,) if config.api_key else ())
        if len(keys) <= 1:
            return self._single(descriptor, config, settings, account_ids=account_ids)
        providers = [
            self._single(
                descriptor,
                dataclasses.replace(
                    config,
                    api_key=key,
                    api_keys=(key,),
                    credential_rotation="single",
                ),
                settings,
                account_ids=account_ids,
            )
            for key in keys
        ]
        state = CredentialRotationState(
            len(providers),
            config.credential_rotation,
            rate_limit_seconds=config.rate_limit_cooldown_seconds,
            lockout_tiers=config.lockout_tiers,
            model_bench_escalation=config.credential_model_bench_escalation,
            cooldown=config.rate_limit_cooldown(),
        )
        return MediaKeyPool(
            providers,
            state,
            key_labels=tuple(mask_key_label(key) for key in keys),
            provider_id=descriptor.provider_id,
            routes_around_model=config.routes_around_model,
        )


def _node_leases(node: object) -> MediaLeases | None:
    """The lease book of a media node, or ``None`` for a test double."""

    leases = getattr(node, "_leases", None)
    return leases if isinstance(leases, MediaLeases) else None


def _node_closed(node: object) -> bool:
    leases = _node_leases(node)
    return leases is None or leases.closed


#: The one registry the running server uses. Tests build their own.
MEDIA_REGISTRY = MediaRegistry()

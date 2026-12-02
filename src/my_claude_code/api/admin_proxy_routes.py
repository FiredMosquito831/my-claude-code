"""Proxy chain routes: what each provider's egress chain is, and the write.

Two loopback-only routes behind the **Proxying** page.

``GET /admin/api/proxy-chains`` returns one record per *configured* provider --
custom providers included -- in the order the Providers page uses, together
with the vocabulary the page renders: the four rotation policies, the eleven
failure kinds and which of them may be armed, the entry cap and the switch
bound's range. A provider that is not configured is not listed: a chain for a
provider with no credential could never route anything, and fifty-six cards for
the four providers an operator actually uses is not a page.

``PUT /admin/api/proxy-chains`` writes one provider's chain and returns the
whole refreshed payload. A JSON document rather than settings keys, so it
cannot go through ``/admin/api/config/apply`` -- that route's flat
env-key-to-string map has no way to express an ordered list of endpoints with a
per-entry pause, and widening it is what would break the dirty-state diff on
every other page. The same argument ``admin_harness_routes`` makes for
``harness_tiers``.

**A proxy URL never travels back to the browser.** The ``GET`` sends
:func:`mask_proxy_label` -- ``host:port`` with any ``user:pass`` removed -- and
the scheme as its own field. An entry the operator did not edit comes back on
the ``PUT`` as the endpoint's id, which *is* the "unchanged" sentinel: there is
no code path that needs the password on the client at all, so there is none
that can leak it.

**This release stores and shows chains; it does not route through them.** The
runtime still reads ``ProviderConfig.proxy`` exactly as it did before, so this
write deliberately does *not* republish the provider generation. Republishing
resets the credential pools' counters, and spending that on a change with no
effect on the request path would make key health read zeros for no reason.
The release that adds the runtime seam adds the republish with it.
"""

import asyncio
import re
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from loguru import logger
from pydantic import BaseModel, Field

from my_claude_code.api.admin_routes import require_loopback_admin
from my_claude_code.api.dependencies import get_services
from my_claude_code.api.ports import AdminRuntimePort, ApiServices
from my_claude_code.application.ports import MaskedExit
from my_claude_code.application.proxy_check import (
    check_budget,
    check_endpoints,
    destination_for_provider,
    direct_exit_for,
    is_provider_trace,
    measure_direct_exit,
)
from my_claude_code.application.proxy_fetch import (
    FetchAlreadyRunning,
    fetch_status,
    resolve_fetch_concurrency,
    start_fetch,
    stop_fetch,
)
from my_claude_code.application.proxy_ingest import (
    detect_feed,
    feed_payload,
    known_feed_name,
)
from my_claude_code.application.proxy_order import (
    ORDERABLE_POLICIES,
    PROXY_ORDER_TICK_SECONDS,
    RESORT_MARGIN_MS,
    RESORT_MARGIN_RATIO,
    RESORT_MIN_SAMPLES,
    OrderPlan,
    entry_facts,
    iso_now,
    pause_all_but_fastest,
    plan_speed_order,
    ranked,
)
from my_claude_code.application.proxy_sources import sources_document
from my_claude_code.application.proxy_speed_store import speed_payload
from my_claude_code.config.admin.manifest import FIELDS
from my_claude_code.config.admin.status import provider_config_status
from my_claude_code.config.constants import (
    PROXY_CANDIDATE_BULK_MAX_DEFAULT,
    PROXY_CHECK_SLOW_MS_DEFAULT,
    PROXY_CONNECT_TIMEOUT_SECONDS_DEFAULT,
    PROXY_FEED_MAX_DEFAULT,
    PROXY_FEED_MINIMUM_MINUTES,
    PROXY_FETCH_TEST_CONCURRENCY_MAX,
    PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES_DEFAULT,
    PROXY_ORDER_RESORT_MINUTES_DEFAULT,
    ROTATION_POLICY_ORDER,
)
from my_claude_code.config.credentials import mask_proxy_label
from my_claude_code.config.provider_catalog import PROVIDER_CATALOG
from my_claude_code.config.provider_registry import get_provider_registry
from my_claude_code.config.proxy_chains import (
    DEFAULT_TRIGGER_KINDS,
    DIRECT,
    EMPTY_CHAIN,
    MAX_SWITCHES_MAX,
    MAX_SWITCHES_MIN,
    OAUTH_PROVIDER_IDS,
    PROXY_CHAINS_WRITE_LOCK,
    PROXY_URL_SCHEMES,
    REFUSED_TRIGGER_KINDS,
    SCOPES,
    TLS_INTERCEPTED,
    TRIGGER_KIND_ORDER,
    ProxyChain,
    ProxyChainEntry,
    ProxyChains,
    clamp_max_switches,
    current_proxy_chains,
    is_valid_proxy_url,
    load_proxy_chains,
    masked_refusal_sentence,
    normalise_policy,
    providers_with_stale_labels,
    proxy_chains_problem,
    save_proxy_chains,
)
from my_claude_code.config.proxy_feeds import (
    FEED_NAME_MAX_LENGTH,
    LINES_DEFAULT_PROTOCOL,
    PARSER_IDS,
    PARSERS,
    CustomFeed,
    is_valid_feed_url,
    normalise_parser,
)
from my_claude_code.config.proxy_sources import current_proxy_sources
from my_claude_code.config.settings import Settings
from my_claude_code.config.system_proxy import system_proxy_for
from my_claude_code.core.diagnostics import redact_sensitive_error_text
from my_claude_code.core.loop_health import loop_health
from my_claude_code.core.proxy_attribution import DIRECT_PROXY_LABEL
from my_claude_code.core.proxy_exit_memory import (
    EXIT_MEMORY,
    MEDIA_EXIT_MEMORY,
    forget_exits,
)
from my_claude_code.core.proxy_rotation import PROXY_HEALTH, PROXY_INTERCEPTION


def _default_direct_exit_refusal(
    _provider_id: str,
    _static_proxy: str,
    _settings: Settings,
    *,
    name: str = "",
) -> str:
    return ""


def _default_masked_exit_for(
    _provider_id: str,
    static_proxy: str,
    _settings: Settings,
    *,
    name: str = "",
) -> MaskedExit:
    return MaskedExit(proxy=static_proxy or None)


direct_exit_refusal: Callable[..., str] = _default_direct_exit_refusal
masked_exit_for: Callable[..., MaskedExit] = _default_masked_exit_for


def set_proxy_exit_collaborators(
    *,
    direct_refusal: Callable[..., str],
    masked_exit: Callable[..., MaskedExit],
) -> None:
    """Register the provider-owned proxy exit resolvers."""

    global direct_exit_refusal, masked_exit_for
    direct_exit_refusal = direct_refusal
    masked_exit_for = masked_exit


router = APIRouter()

#: ``scheme://user:pass@`` in free text, so it can be cut to ``scheme://``.
_URL_USERINFO = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s@]+@")

# One writer at a time. Two chain edits landing together would each derive a
# new document from a base read before the other committed, and the second
# would silently drop the first -- the race ``apply_admin_config_with`` closes
# for the env-var settings, which this file cannot use. The process-wide lock
# the store's own module owns (7.72.1), not one of this file's: the health
# flush, the checker, a fetch and an ingest write the same file, and a lock
# only these routes held kept the routes from each other and nothing else.
_CHAIN_WRITE_LOCK = PROXY_CHAINS_WRITE_LOCK

#: Providers whose chain a bulk batch wrote without republishing (7.55.0).
#: A gesture republishes on its last batch, and a stopped one through
#: ``/republish``; until then the chain is stored and not yet routing. Before
#: a republish was scoped to the saved provider, *any* later save rebuilt
#: these too, by accident; now every republish owes them explicitly, so a lost
#: ``/republish`` is still picked up by the next chain write of any provider.
#: Touched only on the event loop.
_UNROUTED: set[str] = set()

#: Providers whose chain was saved but whose rebuild failed, and why (7.78.8).
#: The save is on disk; the provider object still routing is the one built
#: before it, so the card says "Saved -- not routing yet" until a rebuild of
#: that provider succeeds. Before this the only trace was a log line, and a
#: provider whose old object had no chain kept going out from this computer's
#: own address while the page showed the new chain as if it were in use.
#: Touched only on the event loop.
_NOT_ROUTING: dict[str, str] = {}

#: What each policy actually does to a per-address allowance. This is the point
#: of the feature for an operator whose quota is metered by IP, and it is the
#: one thing about rotation that is not obvious from the four names.
POLICY_HELP: dict[str, str] = {
    "single": (
        "Always the first entry that is not paused. The rest of the chain is "
        "never used, so this is the chain switched off without losing it."
    ),
    "round_robin": (
        "Spreads requests across every healthy entry from the first request "
        "onwards. This is the one that multiplies a per-address allowance: "
        "with four working proxies a per-IP limit applies four times over."
    ),
    "least_used": (
        "Picks the entry with the fewest requests so far. Evens out a chain "
        "whose entries were added at different times."
    ),
    "failover": (
        "Pins to the first healthy entry and moves only after a failure you "
        "selected below. Four proxies still use one address until it fails, "
        "so this changes nothing until something breaks -- which is why it is "
        "the default."
    ),
}

#: Why the two refused kinds are refused, on the chip itself.
REFUSED_REASON: dict[str, str] = {
    "authentication": (
        "A new address does not fix a rejected key. Rotating on it burns the "
        "whole chain in one request and benches every proxy it touched."
    ),
    "permission": (
        "A new address does not fix a refused scope. Rotating on it burns the "
        "whole chain in one request and benches every proxy it touched."
    ),
}

#: Kinds that are offered but off: a new address is unlikely to help, and
#: choosing one costs the operator latency and nothing else.
UNLIKELY_REASON: dict[str, str] = {
    "invalid_request": "The request body is the problem, not the route to it.",
    "model_rejected": "The model does not exist on that endpoint.",
    "context_length": "A larger context window is the fix; the model chain owns it.",
    "overloaded": "The provider is busy. A different address occasionally helps.",
    "upstream": "A fault on the provider's side. A different address occasionally helps.",
    "unavailable": "A dead or refused connection. Often the proxy, sometimes the provider.",
    "free_tier": (
        "The host refused the model on this account's tier. The same account "
        "is refused from every address, so a new one changes nothing."
    ),
}


class ProxyEntryPayload(BaseModel):
    """One rung of a chain, as the page sends it.

    Exactly one of three shapes. ``direct`` marks the no-proxy rung. ``proxy``
    names an endpoint already in the catalogue and is how an untouched entry
    travels -- the page never holds the URL, so referencing by id *is* the
    "unchanged" sentinel. ``url`` is a new or edited address.
    """

    proxy: str = ""
    url: str = ""
    direct: bool = False
    paused: bool = False
    #: "Use this provider's own ``<PROVIDER>_PROXY`` as this entry." The
    #: server resolves it, because the page has never been told that URL and
    #: must not be: this is how the static proxy becomes entry 1 of the chain
    #: without its password ever crossing the wire. The ``.env`` key itself is
    #: not touched -- it keeps its value and simply stops being consulted
    #: while the chain has entries.
    inherit: bool = False


class ProxyChainPayload(BaseModel):
    """One provider's whole chain. A ``PUT`` replaces it outright.

    Replace rather than patch because the order of the entries *is* the
    setting: a partial write would have to express "move rung 2 above rung 1",
    and a list the page already holds says it without a vocabulary for it.
    """

    provider: str
    remove: bool = False
    enabled: bool = False
    policy: str = "failover"
    scope: str = "provider"
    max_switches: int = 2
    #: Whether a request with no healthy address left goes out on this
    #: machine's own address. Defaults to True here as it does in the store, so
    #: an older client that does not send the field cannot turn it off by
    #: omission.
    direct_fallback: bool = True
    on: list[str] = Field(default_factory=lambda: list(DEFAULT_TRIGGER_KINDS))
    oauth_acknowledged: bool = False
    #: "Keep the fastest healthy proxy first" (7.56.0). ``None`` -- a client
    #: that does not name it -- means TRUE for a chain this write creates and
    #: the stored value for one it updates, so an older client can neither
    #: turn it off by omission nor turn it on for a chain somebody arranged by
    #: hand. The page always sends it.
    order_by_speed: bool | None = None
    #: "Keep trying exits until one answers" (7.81.0). ``None`` -- a client
    #: that does not name it -- means TRUE for a chain this write creates (the
    #: user's decision of 2026-10-06 19:49 wants exit rotation on chains) and
    #: the stored value for one it updates (for a chain stored before 7.81.0,
    #: the ON its missing key reads as since 7.81.1), so a client cannot
    #: switch it off by omission. The page always sends it.
    until_served: bool | None = None
    entries: list[ProxyEntryPayload] = Field(default_factory=list)


@router.get("/admin/api/proxy-chains")
async def get_proxy_chains(
    request: Request, services: ApiServices = Depends(get_services)
):
    """Return every configured provider's chain and the page's vocabulary."""

    require_loopback_admin(request)
    return await asyncio.to_thread(_payload, services)


@router.put("/admin/api/proxy-chains")
async def put_proxy_chain(
    payload: ProxyChainPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Write one provider's chain and return the whole refreshed state."""

    require_loopback_admin(request)
    settings = services.requests.current_settings()
    providers = {
        entry["provider_id"]: entry for entry in _configured_providers(settings)
    }
    provider_id = payload.provider.strip().lower()
    if provider_id not in providers:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Not a configured provider: {payload.provider}. A chain can "
                "only be set on a provider that has a credential."
            ),
        )

    if payload.remove:
        await asyncio.to_thread(_commit, provider_id, None)
        failure = await _republish(services, {provider_id})
        return await _answer(services, failure)

    _reject_bad_policy(payload)
    _reject_bad_triggers(payload.on)
    cap = _entry_cap(settings)
    if cap and len(payload.entries) > cap:
        raise HTTPException(
            status_code=422,
            detail=(
                f"A chain may hold at most {cap} entries; this one has "
                f"{len(payload.entries)}. That ceiling is yours, not MCC's: "
                "PROXY_CHAIN_MAX_ENTRIES on Limits & Resilience, and 0 -- what "
                "ships -- means no limit at all."
            ),
        )
    if (
        provider_id in OAUTH_PROVIDER_IDS
        and payload.entries
        and not payload.oauth_acknowledged
    ):
        raise HTTPException(
            status_code=422,
            detail=(
                f"{providers[provider_id]['display_name']} signs in with your "
                "personal subscription. Acknowledge what changing source "
                "address means for it before giving it a chain."
            ),
        )

    await asyncio.to_thread(
        _commit_chain, provider_id, payload, providers[provider_id]["inherited_proxy"]
    )
    # Only this provider: a chain is read by its own provider alone, and
    # ``_commit_chain`` writes no other chain's legs (see ``_republish``).
    failure = await _republish(services, {provider_id})
    return await _answer(services, failure)


async def _answer(services: ApiServices, republish_failure: str) -> dict[str, Any]:
    """The refreshed page state, plus -- only when it happened -- a failed rebuild.

    ``republish_failed`` is the sentence the save's toast shows: the chain is
    on disk and is not routing yet (7.78.8). Absent on every save that
    worked, so a successful save answers exactly what it always answered.
    """

    refreshed = await asyncio.to_thread(_payload, services)
    if republish_failure:
        refreshed["republish_failed"] = republish_failure
    return refreshed


class ProxyCheckPayload(BaseModel):
    """Which of one provider's addresses to measure.

    ``proxy`` names one stored endpoint; omitting it tests every entry of that
    provider's chain. There is no by-URL form: a check is a network call made
    with the operator's own stored credentials in mind, and accepting a URL on
    this route would make it a general-purpose outbound fetch with an admin
    session behind it.
    """

    provider: str
    proxy: str = ""


@router.post("/admin/api/proxy-chains/check")
async def check_proxy_chain(
    payload: ProxyCheckPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Measure one address, or a whole chain, and return the refreshed state.

    Three questions per address: does it answer, does its tunnel keep
    certificate validation intact, and how long did that take. The destination
    is this provider's own base-URL host, so the check tests the thing the
    chain will actually do and contacts nobody the operator has not already
    chosen.

    A press of this button is the only outbound request this feature makes on
    an install where the background checker is off, which is every install
    until somebody turns it on.
    """

    require_loopback_admin(request)
    settings = services.requests.current_settings()
    providers = {
        entry["provider_id"]: entry for entry in _configured_providers(settings)
    }
    provider_id = payload.provider.strip().lower()
    if provider_id not in providers:
        raise HTTPException(
            status_code=404, detail=f"Not a configured provider: {payload.provider}"
        )
    destination = str(providers[provider_id].get("base_url") or "").strip()
    if not destination.lower().startswith("https://"):
        raise HTTPException(
            status_code=422,
            detail=(
                f"{providers[provider_id]['display_name']} has no https base "
                "URL to test against, so there is no certificate to verify "
                "through the tunnel. Set its base URL first."
            ),
        )

    store = current_proxy_chains()
    chain = store.chain(provider_id)
    wanted = _ids_to_check(store, chain, payload.proxy.strip())
    if not wanted:
        raise HTTPException(
            status_code=422,
            detail=(
                "Nothing to test. A chain entry has to be saved before it can "
                "be measured, and Direct has no proxy to measure."
            ),
        )

    with loop_health().working(
        f"{len(wanted)} proxy address(es) are being tested for "
        f"{providers[provider_id]['display_name']}"
    ):
        # "Test all" is a round per address (7.53.0): up to
        # PROXY_CHECK_CONFIRM_ATTEMPTS tries, and the ladder moves only when
        # every one failed. The single-row Test stays one try -- the operator
        # pressed it on one address and wants that answer now.
        single = bool(payload.proxy.strip())
        outcomes = await check_endpoints(
            wanted,
            dict.fromkeys(wanted, destination),
            providers=dict.fromkeys(wanted, provider_id),
            timeout=float(settings.proxy_check_timeout_seconds),
            exit_ip_url=settings.proxy_check_exit_ip_url.strip(),
            attempts=1 if single else int(settings.proxy_check_confirm_attempts),
            spacing=(
                0.0 if single else float(settings.proxy_check_confirm_spacing_seconds)
            ),
            # One address, one operator waiting, and up to three legs of
            # handshake through a stranger's machine: the same reason the bulk
            # add moved in 7.27.0, at a smaller scale. Nothing else about the
            # check changes -- same coroutine, same SSL context, same verdict.
            off_loop=True,
        )
    refreshed = await asyncio.to_thread(_payload, services)
    refreshed["checked"] = {
        proxy_id: outcome.record.as_document() | {"label": outcome.label}
        for proxy_id, outcome in outcomes.items()
    }
    return refreshed


def _ids_to_check(
    store: ProxyChains, chain: ProxyChain | None, requested: str
) -> tuple[str, ...]:
    """The endpoint ids one press should measure, in chain order.

    Direct is silently absent rather than refused: it is a legal rung with no
    address to dial, and "test all" on a chain that contains it means the rest.
    """

    if chain is None:
        return ()
    ids = tuple(
        entry.proxy
        for entry in chain.entries
        if entry.proxy and store.endpoint(entry.proxy) is not None
    )
    if not requested:
        return ids
    return tuple(proxy_id for proxy_id in ids if proxy_id == requested)


async def _republish(services: ApiServices, provider_ids: Iterable[str] | None) -> str:
    """Publish a new provider generation so the new chain is what routes.

    A proxy is read once, in a provider's constructor, and baked into a
    long-lived client; a chain is read in the same place. So a chain edit that
    did not republish would be stored, shown, and ignored until the next
    restart -- which is exactly what the release that shipped the page did on
    purpose, because there was no runtime to tell.

    ``provider_ids`` names the providers whose chain the write changed, and
    since 7.55.0 only those are rebuilt: every other provider keeps the very
    object it had -- its client, its credential pool with its counters and
    benches, its limiter and its proxy engine. A chain is keyed by one
    provider and read by that provider alone, and a write to one chain cannot
    change another chain's legs (an address two chains share is reused under
    its id, never rewritten), so nothing else has anything to pick up. The
    saved provider's own pool does start again, and the page's save
    confirmation says so: its numbers were never wrong, the pool they were
    measured on no longer exists. ``None`` rebuilds every provider, as every
    republish did before 7.55.0 -- for a caller that cannot say what changed.
    Providers a batch wrote without republishing (:data:`_UNROUTED`) are
    always added: they are owed a rebuild too.

    ``sweep=False`` since 7.27.0. A chain edit changes the address a provider
    dials *from*; it cannot change which models that provider has. The blanket
    ``/models`` sweep every chain save used to fire -- every configured
    provider, measured at 1.6-9.7 s of held event loop per call on the
    reporting machine, and fired once per ten-address batch of a bulk add --
    was therefore work nobody asked for, paid for by every other request on the
    loop. The generation is still replaced, synchronously, before this returns:
    the new chain is what routes the instant the save answers. What is gone is
    the sweep, and the hourly rediscovery still refreshes the catalogues on its
    own schedule exactly as it did.

    Returns ``""`` once the new chain routes, or the sentence the save answer
    and the card show when it does not (see :func:`republish_chains`).
    """

    return await republish_chains(services.admin, provider_ids)


async def republish_chains(
    admin: AdminRuntimePort, provider_ids: Iterable[str] | None
) -> str:
    """:func:`_republish` for a caller that holds the runtime, not a request.

    The one body both share, so the automatic speed order (7.56.0) rebuilds
    exactly what a chain save of the same provider would -- that provider,
    plus any a stopped bulk add still owes -- and nothing else.

    Returns ``""`` when the rebuild ran, and otherwise the sentence the page
    shows: the chain is saved, and the provider still routing is the one
    built before it (7.78.8: until then the save answered as if it had worked,
    and the only trace was this log line).
    """

    rebuild = (
        None
        if provider_ids is None
        else frozenset(provider_ids)
        | frozenset(_UNROUTED)
        # 7.89.0: providers built with a ledger label this write renamed --
        # an address joining or leaving a chain can tell a colliding address
        # in ANOTHER chain apart, and that provider must dial under its new
        # name too. Empty on every install without such a collision.
        | providers_with_stale_labels(current_proxy_chains())
    )
    # Never fail the write for it. The chain is already on disk, and a
    # republish that could not run leaves the operator with a saved chain that
    # starts routing at the next restart -- worse than a 500 that suggests
    # nothing was saved at all. But say so, on the card and in the answer.
    try:
        with loop_health().working("a proxy chain is being republished"):
            await admin.reload_providers(
                "proxy_chains", sweep=False, rebuild_provider_ids=rebuild
            )
    except Exception as exc:
        affected = (
            sorted(current_proxy_chains().chains)
            if rebuild is None
            else sorted(rebuild)
        )
        # A provider constructor can quote the proxy URL it was handed, and a
        # proxy URL can carry a password: never into a log line or the page.
        detail = _URL_USERINFO.sub(r"\1", redact_sensitive_error_text(str(exc).strip()))
        logger.warning(
            "PROXY CHAINS: saved, but could not republish {}: {}: {}. The "
            "providers built before this save keep routing until a rebuild "
            "succeeds (restart MCC, or Save the chain again).",
            ", ".join(affected) if affected else "every provider",
            type(exc).__name__,
            detail,
        )
        failure = (
            "Saved -- not routing yet: the provider could not be rebuilt "
            f"({type(exc).__name__}{': ' + detail if detail else ''}). "
            "Requests still go the way they went before this save. Restart "
            "MCC, or press Save again."
        )
        for provider_id in affected:
            _NOT_ROUTING[provider_id] = failure
        return failure
    if rebuild is None:
        _UNROUTED.clear()
        _NOT_ROUTING.clear()
    else:
        _UNROUTED.difference_update(rebuild)
        for provider_id in rebuild:
            _NOT_ROUTING.pop(provider_id, None)
    return ""


def _chain_inputs(store: ProxyChains, key: str) -> object:
    """Everything ``resolve_proxy_chain`` reads from the store for one chain.

    The chain itself, and the URL and label of each address it names -- the
    two fields a leg is built from. An address's checks, health and
    provenance are not read at build time and do not count as a change.
    """

    chain = store.chains.get(key)
    if chain is None:
        return None
    legs: list[tuple[str, str, str] | None] = []
    for proxy_id in chain.proxy_ids():
        endpoint = store.endpoint(proxy_id)
        # The ledger label, not the stored one (7.89.0): it is what the legs
        # are built with, and a write elsewhere in the catalogue can change it.
        legs.append(
            None
            if endpoint is None
            else (proxy_id, endpoint.url, store.ledger_label(proxy_id))
        )
    return chain.as_document(), tuple(legs)


def changed_chain_providers(before: ProxyChains, after: ProxyChains) -> frozenset[str]:
    """The providers whose built chain would differ between two documents."""

    keys = set(before.chains) | set(after.chains)
    return frozenset(
        key.strip().lower()
        for key in keys
        if _chain_inputs(before, key) != _chain_inputs(after, key)
    )


def _reject_bad_policy(payload: ProxyChainPayload) -> None:
    policy = payload.policy.strip().lower()
    if normalise_policy(policy) != policy and policy != "on_error":
        raise HTTPException(
            status_code=422,
            detail="policy must be one of: " + ", ".join(ROTATION_POLICY_ORDER),
        )
    if payload.scope.strip().lower() not in SCOPES:
        raise HTTPException(
            status_code=422, detail="scope must be one of: " + ", ".join(SCOPES)
        )
    if not MAX_SWITCHES_MIN <= payload.max_switches <= MAX_SWITCHES_MAX:
        raise HTTPException(
            status_code=422,
            detail=(
                "max_switches must be between "
                f"{MAX_SWITCHES_MIN} and {MAX_SWITCHES_MAX}"
            ),
        )


def _reject_bad_triggers(kinds: list[str]) -> None:
    """Refuse the two destructive kinds loudly rather than dropping them.

    The store drops them silently, because it is also reached by a file a
    human edited and a chain that quietly ignores one word is better than a
    server that will not start. The API is a contract with the page, and the
    page cannot send one, so anything that does is a caller worth telling.
    """

    wanted = [str(kind).strip().lower() for kind in kinds]
    refused = sorted({kind for kind in wanted if kind in REFUSED_TRIGGER_KINDS})
    if refused:
        raise HTTPException(
            status_code=422,
            detail=(
                "These failures may not move a proxy chain: "
                f"{', '.join(refused)}. " + REFUSED_REASON[refused[0]]
            ),
        )
    unknown = sorted({kind for kind in wanted if kind not in TRIGGER_KIND_ORDER})
    if unknown:
        raise HTTPException(
            status_code=422, detail=f"Not a failure kind: {', '.join(unknown)}"
        )


def _commit(provider_id: str, chain: ProxyChain | None) -> None:
    with _CHAIN_WRITE_LOCK:
        # Re-read inside the lock, never from the mtime cache: the base for
        # this edit has to be what is on disk right now.
        save_proxy_chains(load_proxy_chains().with_chain(provider_id, chain))


def _entry_cap(settings: Any) -> int:
    """The operator's own ceiling on chain length; ``0`` means there is none.

    7.13 shipped a hard 12 in ``config/proxy_chains.py``, justified by the cost
    of a leaf provider per entry per credential. 7.19.0 builds those leaves
    lazily, so the cost is gone and the ceiling with it -- what is left is a
    number an operator may want, read from their own settings and enforced with
    a message rather than by truncation.
    """

    return max(0, int(getattr(settings, "proxy_chain_max_entries", 0) or 0))


def _commit_chain(provider_id: str, payload: ProxyChainPayload, inherited: str) -> None:
    with _CHAIN_WRITE_LOCK:
        store = load_proxy_chains()
        previous = store.chain(provider_id)
        store, entries = _resolve_entries(store, payload.entries, inherited)
        chain = ProxyChain(
            enabled=payload.enabled,
            policy=normalise_policy(payload.policy),
            entries=entries,
            on=tuple(
                kind
                for kind in TRIGGER_KIND_ORDER
                if kind in {name.strip().lower() for name in payload.on}
            ),
            scope=payload.scope.strip().lower(),
            max_switches=clamp_max_switches(payload.max_switches),
            direct_fallback=payload.direct_fallback,
            oauth_acknowledged=payload.oauth_acknowledged,
            # A new chain is ON unless the write says otherwise; an existing
            # one keeps what it had -- which, for a chain stored before 7.56.0,
            # is the OFF its missing key reads as.
            order_by_speed=(
                payload.order_by_speed
                if payload.order_by_speed is not None
                else (True if previous is None else previous.order_by_speed)
            ),
            # The interval is about writes MCC made, and an operator's save is
            # not one of them: carried across, never reset by a save.
            order_sorted_at="" if previous is None else previous.order_sorted_at,
            # 7.81.0: as ``order_by_speed`` -- ON for a chain this write
            # creates, the stored value for one it updates.
            until_served=(
                payload.until_served
                if payload.until_served is not None
                else (True if previous is None else previous.until_served)
            ),
        )
        # An address the operator typed may be one a feed had already offered:
        # ``add_endpoint`` files it under the id it already has rather than
        # duplicating it, so without this it would stay listed as "on offer"
        # while sitting in a chain. On offer and chosen are different states
        # and one address cannot be in both.
        for entry in chain.entries:
            if entry.proxy:
                store = store.without_candidate(entry.proxy)
        written = store.with_chain(provider_id, chain)
        _refuse_shared_labels(written, provider_id)
        save_proxy_chains(written)


def _refuse_shared_labels(store: ProxyChains, provider_id: str) -> None:
    """Refuse a chain whose entries would share a ledger label (7.89.0, PR-S1).

    Every book MCC keeps about an address -- reachability, the refusal for
    intercepting TLS, the cooldown after a refusal, its speed, what the exit
    memory remembers, the request log's Exit -- is keyed on that one name, so
    two entries with one name would share all of them: a refusal on one would
    bench the other. Addresses that merely collide on ``host:port`` are told
    apart automatically; what is left is the same address twice, or two
    addresses given the same name by hand. Direct entries never count.
    """

    shared = store.duplicate_labels(provider_id)
    if not shared:
        return
    label, indexes = shared[0]
    numbers = ", ".join(str(index) for index in indexes[:-1])
    entries = f"Entries {numbers} and {indexes[-1]}"
    raise HTTPException(
        status_code=422,
        detail=(
            f"Not saved: {entries} would both go by {label!r}. MCC keeps one "
            "health record, cooldown, speed history and exit memory per name, "
            "so two entries with one name would share them -- a refusal on "
            "one would bench the other. "
            + (
                "They are the same address: remove all but one."
                if len(
                    {
                        entry.proxy
                        for position, entry in enumerate(
                            store.chains[provider_id].entries, start=1
                        )
                        if position in indexes
                    }
                )
                == 1
                else "Give one of them another name in proxy_chains.json, or remove it."
            )
        ),
    )


def _resolve_entries(
    store: ProxyChains, payloads: list[ProxyEntryPayload], inherited: str
) -> tuple[ProxyChains, tuple[ProxyChainEntry, ...]]:
    entries: list[ProxyChainEntry] = []
    for index, entry in enumerate(payloads):
        url = inherited.strip() if entry.inherit else entry.url.strip()
        if entry.inherit and not url:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Entry {index + 1} asks for this provider's stored proxy, "
                    "and it has none."
                ),
            )
        proxy_id = entry.proxy.strip()
        if entry.direct or (not url and not proxy_id):
            entries.append(ProxyChainEntry(proxy=DIRECT, paused=entry.paused))
            continue
        if url:
            if not is_valid_proxy_url(url):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Entry {index + 1} is not a proxy URL. Give a scheme "
                        "and a host, for example "
                        "socks5h://198.51.100.9:1080 (schemes: "
                        + ", ".join(sorted(PROXY_URL_SCHEMES))
                        + ")."
                    ),
                )
            store, proxy_id = store.add_endpoint(url)
        elif store.endpoint(proxy_id) is None:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Entry {index + 1} names a proxy this install no longer "
                    "has. Reload the page and set it again."
                ),
            )
        _refuse_if_intercepted(store, proxy_id, index)
        entries.append(ProxyChainEntry(proxy=proxy_id, paused=entry.paused))
    return store, tuple(entries)


def _refuse_if_intercepted(store: ProxyChains, proxy_id: str, index: int) -> None:
    """Refuse an address the checker found terminating TLS.

    The security control, enforced at the one moment it matters: the write that
    would put this address in front of a credential. Two sources agree before
    this raises -- the durable verdict in the store and the live ledger the
    running pools read -- so neither a restart nor a hand-edited document can
    get an intercepting address into a chain through this route.

    There is no override. An operator who believes the verdict is wrong presses
    Test again; a passing check clears both, which is the only way out and is a
    measurement rather than a confirmation dialog.
    """

    endpoint = store.endpoint(proxy_id)
    label = "" if endpoint is None else store.ledger_label(proxy_id)
    if (endpoint is not None and endpoint.refused) or PROXY_INTERCEPTION.is_refused(
        label
    ):
        raise HTTPException(
            status_code=422,
            detail=(
                f"Entry {index + 1} ({label}) breaks certificate validation: "
                "its tunnel presented a certificate this machine does not "
                "trust, which means it is reading the traffic rather than "
                "relaying it. MCC will not route a credential through it. "
                "Press Test on that row again if you believe this has changed."
            ),
        )


# ------------------------------------------------------------ speed order


class ProxyOrderPayload(BaseModel):
    """Turn "Keep the fastest healthy proxy first" on or off for one chain."""

    provider: str
    order_by_speed: bool


class ProxySortPayload(BaseModel):
    """Sort one chain by speed now, once."""

    provider: str


class ProxyPauseFastestPayload(BaseModel):
    """Pause every address in one chain except the fastest ``keep``."""

    provider: str
    keep: int = Field(default=3, ge=1)


@router.post("/admin/api/proxy-chains/order")
async def set_proxy_chain_order(
    payload: ProxyOrderPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """The one-click switch on an existing chain's card (7.56.0).

    Writes the flag and nothing else: not the entries, not a new order. The
    order changes only when the ordering loop finds a clearly faster healthy
    address, so turning this on never moves anything by itself. And since the
    runtime never reads the flag -- it reads ``entries`` -- this write
    republishes no provider.
    """

    require_loopback_admin(request)
    provider_id = _require_configured(services, payload.provider)
    await asyncio.to_thread(_commit_order_flag, provider_id, payload.order_by_speed)
    return await asyncio.to_thread(_payload, services)


@router.post("/admin/api/proxy-chains/sort")
async def sort_proxy_chain(
    payload: ProxySortPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """ "Sort by speed now": the same sort as the loop, minus its thresholds.

    Still never puts first an address that is unhealthy, refused, paused or
    holding a trigger bench, and still keeps Direct where it is. Works whether
    or not the switch is on -- it is a one-shot, not a setting.
    """

    require_loopback_admin(request)
    provider_id = _require_configured(services, payload.provider)
    settings = services.requests.current_settings()
    outcome = await asyncio.to_thread(
        commit_speed_order, provider_id, settings, explicit=True
    )
    if outcome["written"]:
        await _republish(services, {provider_id})
    refreshed = await asyncio.to_thread(_payload, services)
    refreshed["sorted"] = outcome
    return refreshed


@router.post("/admin/api/proxy-chains/pause-fastest")
async def pause_all_but_fastest_route(
    payload: ProxyPauseFastestPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """ "Pause all but the fastest N" (user decision 8): explicit, reversible.

    Sets ``paused`` on every address except the ``keep`` best-ranked healthy
    ones. Nothing is removed and nothing is un-paused; each row's Resume
    brings an address back. Never run by anything but this button.
    """

    require_loopback_admin(request)
    provider_id = _require_configured(services, payload.provider)
    settings = services.requests.current_settings()
    outcome = await asyncio.to_thread(
        commit_pause_all_but_fastest, provider_id, settings, payload.keep
    )
    if outcome["paused"]:
        await _republish(services, {provider_id})
    refreshed = await asyncio.to_thread(_payload, services)
    refreshed["paused"] = outcome
    return refreshed


def _require_configured(services: ApiServices, raw: str) -> str:
    settings = services.requests.current_settings()
    provider_id = raw.strip().lower()
    if provider_id not in {
        entry["provider_id"] for entry in _configured_providers(settings)
    }:
        raise HTTPException(status_code=404, detail=f"Not a configured provider: {raw}")
    return provider_id


def _stored_chain(store: ProxyChains, provider_id: str) -> ProxyChain:
    chain = store.chain(provider_id)
    if chain is None:
        raise HTTPException(
            status_code=404,
            detail="This provider has no saved chain yet. Save it first.",
        )
    return chain


def _refuse_unorderable(chain: ProxyChain) -> None:
    if chain.policy not in ORDERABLE_POLICIES:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Speed ordering is offered for failover and single chains; "
                f"this one is {chain.policy}, which does not use the order to "
                "pick one address, so putting the fastest first would change "
                "nothing about which one carries a request."
            ),
        )


def _order_costs(settings: Any) -> tuple[float, float]:
    """``F`` and the slow limit, exactly as the page's speed readout uses them."""

    connect = float(
        getattr(
            settings,
            "proxy_connect_timeout_seconds",
            PROXY_CONNECT_TIMEOUT_SECONDS_DEFAULT,
        )
    )
    slow = float(getattr(settings, "proxy_check_slow_ms", PROXY_CHECK_SLOW_MS_DEFAULT))
    return max(0.0, connect) * 1000.0, slow


def _commit_order_flag(provider_id: str, enabled: bool) -> None:
    with _CHAIN_WRITE_LOCK:
        store = load_proxy_chains()
        chain = _stored_chain(store, provider_id)
        if enabled:
            _refuse_unorderable(chain)
        if chain.order_by_speed == enabled:
            return
        save_proxy_chains(
            store.with_chain(provider_id, replace(chain, order_by_speed=enabled))
        )
    logger.info(
        "PROXY ORDER: {} keep-fastest-first switched {}",
        provider_id,
        "on" if enabled else "off",
    )


def commit_speed_order(
    provider_id: str,
    settings: Any,
    *,
    explicit: bool,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Sort one chain by speed, if the rules allow, through the ordinary save.

    The writer both the ordering loop (``explicit=False``) and "Sort by speed
    now" (``explicit=True``) use: inside the chain writer lock, on the store
    re-read from disk, so a sort never overwrites an edit that landed first.
    The caller republishes ``{provider_id}`` when this says it wrote.

    Returns what happened, for the log, the loop and the page.
    """

    failure_cost_ms, slow_ms = _order_costs(settings)
    resort_minutes = float(
        getattr(
            settings, "proxy_order_resort_minutes", PROXY_ORDER_RESORT_MINUTES_DEFAULT
        )
    )
    # 7.94.0: the half-life of an address's standing since a real request last
    # succeeded through it. 0 -- what ships -- is the 7.56.0 order exactly.
    recency_half_life_seconds = 60.0 * max(
        0.0,
        float(
            getattr(
                settings,
                "proxy_order_recency_half_life_minutes",
                PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES_DEFAULT,
            )
        ),
    )
    with _CHAIN_WRITE_LOCK:
        store = load_proxy_chains()
        chain = store.chain(provider_id)
        if chain is None:
            if explicit:
                _stored_chain(store, provider_id)
            return _order_outcome(None, provider_id, "no chain")
        if chain.policy not in ORDERABLE_POLICIES:
            if explicit:
                _refuse_unorderable(chain)
            return _order_outcome(None, provider_id, "policy is not orderable")
        if not explicit and not (chain.enabled and chain.order_by_speed):
            return _order_outcome(None, provider_id, "the switch is off")
        facts = entry_facts(
            chain,
            store,
            provider_id,
            failure_cost_ms=failure_cost_ms,
            slow_ms=slow_ms,
            now=None if now is None else now.timestamp(),
            recency_half_life_seconds=recency_half_life_seconds,
        )
        plan = plan_speed_order(
            facts,
            explicit=explicit,
            last_sorted_at=chain.order_sorted_at,
            resort_minutes=resort_minutes,
            now=now,
        )
        if plan.write:
            sorted_chain = replace(
                chain,
                entries=tuple(chain.entries[index] for index in plan.order),
                order_sorted_at=iso_now(now),
            )
            save_proxy_chains(store.with_chain(provider_id, sorted_chain))
    outcome = _order_outcome(plan, provider_id, plan.reason)
    if plan.write:
        logger.info(
            "PROXY ORDER: {} re-sorted by speed ({}): first {} (rank {}) -> {} "
            "(rank {})",
            provider_id,
            "on request" if explicit else "automatic",
            outcome["old_first"] or "none",
            _rank_text(outcome["old_rank"]),
            outcome["new_first"] or "none",
            _rank_text(outcome["new_rank"]),
        )
    return outcome


def _rank_text(rank: float | None) -> str:
    return "unmeasured" if rank is None else f"{rank:.0f} ms"


def _order_outcome(
    plan: OrderPlan | None, provider_id: str, reason: str
) -> dict[str, Any]:
    old = None if plan is None else plan.old_first
    new = None if plan is None else plan.new_first
    return {
        "provider": provider_id,
        "written": bool(plan is not None and plan.write),
        "changed": bool(plan is not None and plan.changed),
        "reason": reason,
        "old_first": "" if old is None else old.name,
        # The rank the order compared: ``rank_key`` itself unless recency was
        # on (7.94.0), so the log and the page say why the order is what it is.
        "old_rank": None if old is None else old.effective_rank,
        "new_first": "" if new is None else new.name,
        "new_rank": None if new is None else new.effective_rank,
    }


def commit_pause_all_but_fastest(
    provider_id: str, settings: Any, keep: int
) -> dict[str, Any]:
    """Pause every address but the ``keep`` fastest healthy ones. One write."""

    failure_cost_ms, slow_ms = _order_costs(settings)
    with _CHAIN_WRITE_LOCK:
        store = load_proxy_chains()
        chain = _stored_chain(store, provider_id)
        facts = entry_facts(
            chain,
            store,
            provider_id,
            failure_cost_ms=failure_cost_ms,
            slow_ms=slow_ms,
        )
        if not any(fact.rankable and fact.rank_key is not None for fact in facts):
            raise HTTPException(
                status_code=422,
                detail=(
                    "MCC has not measured any healthy address in this chain "
                    "yet, so it cannot tell which are the fastest. Press Test "
                    "all first."
                ),
            )
        pause = set(pause_all_but_fastest(facts, keep))
        kept = [fact.name for fact in ranked(facts)[:keep]]
        paused = [facts[index].name for index in sorted(pause)]
        if pause:
            entries = tuple(
                replace(entry, paused=True) if index in pause else entry
                for index, entry in enumerate(chain.entries)
            )
            save_proxy_chains(
                store.with_chain(provider_id, replace(chain, entries=entries))
            )
    if paused:
        logger.info(
            "PROXY ORDER: {} paused {} address(es), keeping the fastest {}: {}",
            provider_id,
            len(paused),
            len(kept),
            ", ".join(kept),
        )
    return {"provider": provider_id, "keep": keep, "kept": kept, "paused": paused}


# ------------------------------------------------------------------ feeds


#: The most feeds one install may hold. A pass is serial at fifteen seconds a
#: feed, so this is the bound that keeps the Fetch button from being unbounded
#: in wall-clock; it is far above anything an operator would curate by hand.
PROXY_FEED_MAX = PROXY_FEED_MAX_DEFAULT


class ProxyFeedPayload(BaseModel):
    """One feed as the page holds it.

    ``id`` empty means "new" -- which is what makes add and edit the same
    request. A feed the operator did not touch travels back with the id it
    already had, and keeps it.
    """

    id: str = ""
    name: str = ""
    url: str = ""
    parser: str = ""
    enabled: bool = False


class ProxyFeedsPayload(BaseModel):
    """The whole feed list. A ``PUT`` replaces it."""

    feeds: list[ProxyFeedPayload] = Field(default_factory=list)


@router.put("/admin/api/proxy-chains/feeds")
async def put_proxy_feeds(
    payload: ProxyFeedsPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Write the feed list: add, edit, enable and remove, all one write.

    **One write path**, the way the chain ``PUT`` is one write path, and for
    the same reason: the list the operator is looking at *is* the setting, and
    a partial write would need a vocabulary for "move this, rename that, drop
    the other" that the list already says without one.

    Saving makes no outbound request. It records what may be read; the reading
    happens on the Fetch button, or on the timer if the operator also turned
    that on -- two switches, because "may this install read this list" and "may
    it do so unattended" are different questions.

    Removing a feed **keeps the addresses it supplied.** A candidate is an
    independent fact with its own ``source_count`` and its own health record,
    and often the whole reason the feed was added; deleting rows the operator
    may be halfway through choosing from is not what "remove this list" means.
    """

    require_loopback_admin(request)
    feed_max = int(services.requests.current_settings().proxy_feed_max)
    if len(payload.feeds) > feed_max:
        raise HTTPException(
            status_code=422,
            detail=(
                f"At most {feed_max} feeds; this list has "
                f"{len(payload.feeds)}. Each one is a separate request on "
                "every pass."
            ),
        )
    existing = {feed.id: feed for feed in current_proxy_chains().feeds}
    feeds: list[CustomFeed] = []
    seen_urls: set[str] = set()
    for index, entry in enumerate(payload.feeds):
        feeds.append(_feed_from_payload(entry, index, existing, seen_urls))
    await asyncio.to_thread(_commit_feeds, tuple(feeds))
    return await asyncio.to_thread(_payload, services)


def _feed_from_payload(
    entry: ProxyFeedPayload,
    index: int,
    existing: dict[str, CustomFeed],
    seen_urls: set[str],
) -> CustomFeed:
    """Validate one row, carrying across what the page was never told.

    ``assume_protocol`` and the rest are not on the form. They belong to the
    feed, so an edit that only renames a row must not silently strip them --
    which would turn a working plain-text feed into one that fetches fine and
    offers nothing.
    """

    url = entry.url.strip()
    name = entry.name.strip()
    where = name or url or f"feed {index + 1}"
    if not is_valid_feed_url(url):
        raise HTTPException(
            status_code=422,
            detail=(
                f"{where} needs an https URL. A feed is a list of addresses "
                "that will end up in front of a credential, so MCC reads one "
                "only over https -- give the full URL, for example "
                "https://example.com/proxies.json."
            ),
        )
    if url in seen_urls:
        raise HTTPException(
            status_code=422,
            detail=f"{where} is listed twice. One entry per URL.",
        )
    seen_urls.add(url)
    if len(name) > FEED_NAME_MAX_LENGTH:
        raise HTTPException(
            status_code=422,
            detail=(
                f"A feed name may be at most {FEED_NAME_MAX_LENGTH} "
                f"characters; {where}'s is {len(name)}."
            ),
        )
    parser = normalise_parser(entry.parser)
    if entry.parser.strip() and not parser:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Not a format this install reads: {entry.parser}. "
                f"Choose one of: {', '.join(PARSER_IDS)}."
            ),
        )
    if not parser:
        raise HTTPException(
            status_code=422,
            detail=(
                f"{where} needs a format. Press Detect format to have MCC "
                "read the URL once and propose one, or pick one yourself."
            ),
        )
    previous = existing.get(entry.id.strip())
    return CustomFeed(
        id=entry.id.strip(),
        name=name[:FEED_NAME_MAX_LENGTH] or url,
        url=url,
        parser=parser,
        enabled=bool(entry.enabled),
        added_at=(
            previous.added_at
            if previous is not None and previous.added_at
            else datetime.now(UTC).isoformat().replace("+00:00", "Z")
        ),
        tls_strict=previous.tls_strict if previous is not None else False,
        assume_protocol=(
            previous.assume_protocol
            if previous is not None
            else (LINES_DEFAULT_PROTOCOL if parser == "lines" else "")
        ),
        assume_https_ok=previous.assume_https_ok if previous is not None else False,
        assume_anonymity=previous.assume_anonymity if previous is not None else "",
        observed=previous.observed if previous is not None else "",
    )


class ProxyFeedDetectPayload(BaseModel):
    """A URL the operator just typed, to be read once and described."""

    url: str


@router.post("/admin/api/proxy-chains/feeds/detect")
async def detect_proxy_feed(
    payload: ProxyFeedDetectPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Read a URL once and propose a format for it.

    **It proposes; it never decides.** The page's picker is shown either way,
    pre-set to whatever comes back, and the operator's choice is what the save
    stores. A body no reader recognises comes back saying so, with the feed
    still addable -- a list that 404s this afternoon may answer tomorrow, and a
    form that refused to record it would be enforcing a guess about somebody
    else's uptime.

    One outbound request, to a URL the operator typed into a form and pressed a
    button about, which is the same consent the Test button asks for. Nothing
    else here fetches: the feed makes no further request until it is saved,
    switched on, and fetched.
    """

    require_loopback_admin(request)
    url = payload.url.strip()
    if not is_valid_feed_url(url):
        raise HTTPException(
            status_code=422,
            detail=(
                "Give an https URL to read. MCC fetches a proxy list only "
                "over https, for example https://example.com/proxies.json."
            ),
        )
    detection = await detect_feed(url)
    return {
        "detection": detection.as_document(),
        "parsers": [
            {"id": parser.id, "label": parser.label, "shape": parser.shape}
            for parser in PARSERS
        ],
    }


class ProxyIngestPayload(BaseModel):
    """Which provider's host this fetch should test the addresses against.

    Empty means "choose for me", and the choice is
    :func:`fetch_destination`'s: the first provider that has a chain, else the
    first configured provider with an https base URL. A check is a question
    about one destination, so a fetch has to have one before it starts.
    """

    provider: str = ""


def pick_fetch_destination(
    settings: Settings, store: ProxyChains, requested: str = ""
) -> dict[str, Any] | None:
    """The provider a fetch tests against, and its https base URL. Or ``None``.

    The operator's choice when they made one. Otherwise **the first provider
    that has a chain** -- an install with a chain has already said which
    provider it wants proxied, and testing against that one is the answer that
    needs no explaining -- and failing that the first configured provider whose
    base URL is https.

    ``None`` means there is nothing to test against. The route turns that into
    a 422 with the reason on it and the scheduled refresh turns it into a log
    line and no outbound request; neither of them fetches anyway. Storing a
    list of addresses nothing has measured under a heading that says they work
    is the one defect this release exists to remove, and "there was no
    destination" is not a licence to put it back quietly.
    """

    eligible = [
        entry
        for entry in _configured_providers(settings)
        if str(entry.get("base_url") or "").lower().startswith("https://")
    ]
    if requested:
        return next(
            (entry for entry in eligible if entry["provider_id"] == requested), None
        )
    with_chain = next(
        (entry for entry in eligible if store.chain(entry["provider_id"]) is not None),
        None,
    )
    return with_chain or (eligible[0] if eligible else None)


def fetch_destination(
    settings: Settings, store: ProxyChains, requested: str
) -> dict[str, Any]:
    """:func:`pick_fetch_destination`, refusing with the reason instead of ``None``."""

    chosen = pick_fetch_destination(settings, store, requested)
    if chosen is not None:
        return chosen
    if requested:
        raise HTTPException(
            status_code=422,
            detail=(
                f"{requested} is not a configured provider with an https base "
                "URL, so there is no certificate to verify through a tunnel to "
                "it. Pick another destination for this fetch."
            ),
        )
    raise HTTPException(
        status_code=422,
        detail=(
            "No provider on this install has an https base URL, so a fetch "
            "has nothing to test these addresses against -- and an address "
            "MCC has not tested is not one it will offer you. Set a "
            "provider's base URL on the Providers page, then fetch."
        ),
    )


@router.post("/admin/api/proxy-chains/ingest")
async def ingest_proxy_feeds(
    request: Request,
    payload: ProxyIngestPayload | None = None,
    services: ApiServices = Depends(get_services),
):
    """Start a fetch and return at once, with the job id to ask after.

    The one outbound call this feature makes on an install where the scheduled
    refresh is off, and only for the feeds the operator ticked.

    **A fetch now tests what it found.** Every address the enabled lists
    offered is measured against the chosen provider's own host -- does it
    answer, does its tunnel leave that host's certificate verifiable -- and
    only the ones that passed are kept and offered. An address that did not
    answer is not stored; one that broke certificate validation is recorded
    refused so no later fetch offers it again. What the operator ends up
    looking at is a list of addresses that were working a moment ago, not a
    list of claims somebody else published.

    That takes minutes for a list of several hundred, so this route does not
    wait for it: it starts a background job and answers with the id.
    ``GET .../ingest/status`` reports progress, ``POST .../ingest/stop`` ends
    it while keeping everything that has already passed, and a second start
    while one is running is a 409 naming the one that is.
    """

    require_loopback_admin(request)
    store = current_proxy_chains()
    if not store.enabled_feed_ids:
        raise HTTPException(
            status_code=422,
            detail=(
                "No feeds are switched on, so there is nothing to read. MCC "
                "ships none of its own -- add a list above and switch it on, "
                "and it contacts nobody until you do."
            ),
        )
    settings = services.requests.current_settings()
    chosen = fetch_destination(
        settings, store, (payload.provider if payload else "").strip().lower()
    )
    try:
        job = await start_fetch(
            provider_id=str(chosen["provider_id"]),
            destination=str(chosen["base_url"]).strip(),
            concurrency=int(settings.proxy_fetch_test_concurrency),
            connect_timeout=float(settings.proxy_fetch_connect_timeout_seconds),
            concurrency_mode=str(settings.proxy_fetch_concurrency_mode),
            check_depth=str(settings.proxy_fetch_check_depth),
            timeout=float(settings.proxy_check_timeout_seconds),
            feed_timeout=float(settings.proxy_feed_timeout_seconds),
            persist_interval=float(settings.proxy_fetch_persist_interval_seconds),
            limit=int(settings.proxy_candidates_max),
            exit_ip_url=settings.proxy_check_exit_ip_url.strip(),
            # The confirm stage (7.53.0): screen failures are re-tested with
            # the live request path's own connect limit before they are dead.
            confirm_attempts=int(settings.proxy_check_confirm_attempts),
            confirm_spacing=float(settings.proxy_check_confirm_spacing_seconds),
            confirm_connect_timeout=float(settings.proxy_connect_timeout_seconds),
            slow_ms=int(settings.proxy_check_slow_ms),
            link_guard=bool(settings.proxy_check_link_guard),
        )
    except FetchAlreadyRunning as exc:
        raise HTTPException(
            status_code=409,
            detail=(
                f"A fetch is already running ({exc.job_id}). One at a time: "
                "these are hundreds of outbound connections to strangers' "
                "machines, and two sweeps at once would double that without "
                "finding anything new. Watch it, or stop it, and start again."
            ),
        ) from exc
    refreshed = await asyncio.to_thread(_payload, services)
    refreshed["fetch"] = job.as_document() | {
        "provider_name": str(chosen["display_name"])
    }
    return refreshed


@router.get("/admin/api/proxy-chains/ingest/status")
async def proxy_ingest_status(
    request: Request, services: ApiServices = Depends(get_services)
):
    """What the running -- or last -- fetch is doing, and the page beneath it.

    Answers the same keys whether or not anything has ever run, so the page
    has one shape to read: a fresh process reports ``state: "idle"`` with every
    counter at zero rather than an absence the browser has to guess about.

    The whole payload rides along, which is what lets a reload re-attach: the
    page asks this once on load, finds a job in flight, and picks up the
    progress it left -- and finds the finished candidate list in the same
    answer when the job ended while the tab was closed.
    """

    require_loopback_admin(request)
    refreshed = await asyncio.to_thread(_payload, services)
    status = fetch_status()
    provider_id = str(status.get("provider") or "")
    if provider_id:
        settings = services.requests.current_settings()
        named = next(
            (
                entry
                for entry in _configured_providers(settings)
                if entry["provider_id"] == provider_id
            ),
            None,
        )
        status["provider_name"] = (
            str(named["display_name"]) if named is not None else provider_id
        )
    refreshed["fetch"] = status
    return refreshed


class ProxyIngestStopPayload(BaseModel):
    """Which fetch to stop. Empty means "whichever one is running".

    Naming it is how a page that has been open a while avoids stopping a sweep
    somebody else started after the one it was watching finished.
    """

    job: str = ""


@router.post("/admin/api/proxy-chains/ingest/stop")
async def stop_proxy_ingest(
    request: Request,
    payload: ProxyIngestStopPayload | None = None,
    services: ApiServices = Depends(get_services),
):
    """Stop the running fetch. Settles in seconds. What passed is kept.

    The checks in flight are cancelled, which is what makes "in seconds" true:
    thirty-two addresses mid-handshake with strangers' machines would otherwise
    hold the button at "Stopping..." for as long as the slowest of them cared
    to take -- and, before 7.22.1, for ever if one of them never returned at
    all. A cancelled check costs one verdict about one address, which is what
    Stop is asking for.

    Every address that passed is kept: the sweep writes them to the store in
    batches as it finds them, and the remainder goes in as it settles. "Stop"
    means "that is enough addresses", never "throw the work away" -- an
    operator who has watched forty working addresses arrive out of eight
    hundred should be able to take those forty and get on with it.

    Pressing it twice is the same as pressing it once.
    """

    require_loopback_admin(request)
    stopped = stop_fetch((payload.job if payload else "").strip())
    refreshed = await asyncio.to_thread(_payload, services)
    refreshed["fetch"] = fetch_status()
    refreshed["stopped"] = stopped
    return refreshed


class ProxyCandidateBulkPayload(BaseModel):
    """What to do with a set of candidates, and where.

    ``action`` is ``add`` -- test each address against ``provider``'s own host
    and append the ones that pass to that provider's chain -- or ``discard``,
    which drops the offers and touches no chain at all.

    One destination for the whole set, deliberately: the page used to carry a
    provider ``<select>`` on **every** row, which with 1,572 addresses on offer
    after a seven-feed fetch is 1,572 dropdowns and 1,572 presses. Choosing
    once and applying to a selection is the whole feature.

    ``undo_token`` continues a gesture that is being sent in batches: the first
    batch mints a token, and every later batch that carries it back extends the
    same undo point rather than minting one per batch, so Undo means "before I
    pressed Add", not "before the last ten of them".

    ``republish`` says whether this batch is the one that should rebuild the
    provider generation. It ships ``True``, which is exactly what every caller
    written before 7.27.0 gets: one republish per request. The page sends
    ``False`` on every batch but the last, because a republish is a generation
    replace and thirty of them for three hundred addresses is twenty-nine more
    than the gesture needs -- the store is durable in between, and the single
    replace at the end is what the whole selection starts routing through. A
    run stopped part-way republishes through
    ``POST /admin/api/proxy-chains/republish``, so nothing that landed is left
    waiting for a restart.
    """

    action: str = "add"
    provider: str = ""
    proxies: list[str] = Field(default_factory=list)
    undo_token: str = ""
    republish: bool = True


class ProxyUndoPayload(BaseModel):
    """The token a bulk write handed back, to put the store back as it was."""

    token: str


#: The most addresses one request may carry. The page sends a long selection in
#: batches of ten so it can show progress and stay usable, so this is a bound
#: on a misbehaving caller rather than on an operator: nothing the page does
#: comes close to it, and a chain is not capped at all unless the operator
#: capped it.
PROXY_CANDIDATE_BULK_MAX = PROXY_CANDIDATE_BULK_MAX_DEFAULT

#: Outcomes one address can have, in the words the page reports them with. This
#: is the vocabulary the summary and the per-row state both read from, so a
#: partial result cannot be described two different ways.
CANDIDATE_OUTCOMES: tuple[str, ...] = (
    "added",
    "benched",
    "refused",
    "already",
    "full",
    "gone",
    "discarded",
)

#: The one undo point, and the document it expects to find when it is used.
#: Deliberately a single slot rather than a stack: this is the Models page's
#: one-level undo (6.7.0), and a stack of proxy-store snapshots is a way to
#: restore a document whose middle has moved on.
_UNDO_SLOT: dict[str, Any] = {}
_UNDO_LOCK = threading.Lock()


@router.post("/admin/api/proxy-chains/candidates/bulk")
async def bulk_proxy_candidates(
    payload: ProxyCandidateBulkPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Add a set of candidates to one provider's chain, or discard them.

    **The only write path for a candidate.** A single address is this route
    with one element in ``proxies``; there is no per-row route, because the
    release that let the Models page keep a second single-row write path
    shipped a row that silently skipped the counters (6.24.0).

    The order is the point, and it is unchanged from the single add it
    replaces. A stranger's address is measured against the provider's own host
    -- does it answer, does its tunnel leave that host's certificate verifiable
    -- *before* it is written into a chain that will carry a credential. An
    address that fails the certificate half is refused and stays a candidate;
    an address that merely did not answer is added anyway, benched, because a
    free proxy that is down now is an ordinary thing the chain routes around.

    A mixed result is the **normal** outcome of a bulk add, not an error: these
    are strangers' machines read from public lists. Every address comes back
    with its own outcome and the page reports the groups, so nothing is
    reported as a failed request when eleven of twelve worked.
    """

    require_loopback_admin(request)
    action = payload.action.strip().lower()
    if action not in {"add", "discard"}:
        raise HTTPException(
            status_code=422, detail="action must be one of: add, discard"
        )
    proxies: list[str] = []
    for raw in payload.proxies:
        proxy_id = str(raw).strip()
        if proxy_id and proxy_id not in proxies:
            proxies.append(proxy_id)
    if not proxies:
        raise HTTPException(
            status_code=422,
            detail="Select at least one address first.",
        )
    bulk_max = int(services.requests.current_settings().proxy_candidate_bulk_max)
    if len(proxies) > bulk_max:
        raise HTTPException(
            status_code=422,
            detail=(
                f"At most {bulk_max} addresses in one request; "
                f"this one carries {len(proxies)}."
            ),
        )

    if action == "discard":
        before = await asyncio.to_thread(_snapshot)
        results = await asyncio.to_thread(_commit_discard, proxies)
        token = await asyncio.to_thread(
            _remember_undo, payload.undo_token.strip(), before
        )
        return await _bulk_payload(services, action, "", results, token)

    settings = services.requests.current_settings()
    providers = {
        entry["provider_id"]: entry for entry in _configured_providers(settings)
    }
    provider_id = payload.provider.strip().lower()
    if provider_id not in providers:
        raise HTTPException(
            status_code=404, detail=f"Not a configured provider: {payload.provider}"
        )
    destination = str(providers[provider_id].get("base_url") or "").strip()
    if not destination.lower().startswith("https://"):
        raise HTTPException(
            status_code=422,
            detail=(
                f"{providers[provider_id]['display_name']} has no https base "
                "URL, so a stranger's address cannot be verified against it. "
                "Set its base URL first."
            ),
        )

    store = current_proxy_chains()
    chain = store.chain(provider_id) or EMPTY_CHAIN
    # The same gate the ``PUT`` holds, held here too. A subscription login uses
    # the operator's personal account rather than a metered key, and moving it
    # between source addresses is more likely to be flagged there than
    # anywhere else -- so the acknowledgement is a condition of the chain
    # having entries at all, by whichever door they arrive.
    if provider_id in OAUTH_PROVIDER_IDS and not chain.oauth_acknowledged:
        raise HTTPException(
            status_code=422,
            detail=(
                f"{providers[provider_id]['display_name']} signs in with your "
                "personal subscription. Acknowledge what changing source "
                "address means for it on its card before adding addresses to "
                "its chain."
            ),
        )
    cap = _entry_cap(settings)
    free = len(proxies) if not cap else max(0, cap - len(chain.entries))
    in_chain = {entry.proxy for entry in chain.entries if entry.proxy}

    results: dict[str, dict[str, Any]] = {}
    testable: list[str] = []
    for proxy_id in proxies:
        endpoint = store.endpoint(proxy_id)
        label = "" if endpoint is None else store.ledger_label(proxy_id)
        if proxy_id in in_chain:
            results[proxy_id] = _result(proxy_id, label, "already")
        elif not store.is_on_offer(proxy_id):
            # A feed's candidate or, since 7.89.0, a source's offer.
            results[proxy_id] = _result(proxy_id, label, "gone")
        elif len(testable) >= free:
            results[proxy_id] = _result(proxy_id, label, "full")
        else:
            testable.append(proxy_id)

    # The operator's own fetch number, resolved against how many addresses this
    # gesture is actually about. "Add all working" on a list of three hundred
    # used to re-test them four at a time -- a number chosen for a person
    # ticking a dozen rows -- which turned one press into a quarter of an hour
    # of re-doing a test the fetch had just done. The checks themselves are
    # unchanged: every address here is proven end to end with the full
    # ``request`` depth before it can enter a chain, whatever the sweep was set
    # to, because this is the door a credential goes through.
    pace = resolve_fetch_concurrency(
        requested=int(settings.proxy_fetch_test_concurrency),
        mode=str(settings.proxy_fetch_concurrency_mode),
        offered=len(testable),
    )
    with loop_health().working(
        f"{len(testable)} proxy address(es) are being tested for "
        f"{providers[provider_id]['display_name']}"
    ):
        outcomes = (
            await check_endpoints(
                tuple(testable),
                dict.fromkeys(testable, destination),
                providers=dict.fromkeys(testable, provider_id),
                timeout=float(settings.proxy_check_timeout_seconds),
                exit_ip_url=settings.proxy_check_exit_ip_url.strip(),
                concurrency=pace.value,
                max_concurrency=PROXY_FETCH_TEST_CONCURRENCY_MAX,
                # A round per address, as "Test all" (7.53.0): an address that
                # misses one try is not added benched for it.
                attempts=int(settings.proxy_check_confirm_attempts),
                spacing=float(settings.proxy_check_confirm_spacing_seconds),
                budget=check_budget(
                    connect_timeout=float(settings.proxy_check_timeout_seconds),
                    timeout=float(settings.proxy_check_timeout_seconds),
                    exit_ip_url=settings.proxy_check_exit_ip_url.strip(),
                ),
                # The handshakes, and only the handshakes, on one worker loop.
                # This is the gesture the 2026-09-18 report was about: a
                # hundred concurrent tunnels through strangers' machines held
                # the server's event loop for up to 650 ms at a time, which is
                # long enough for a /health probe to time out and for the
                # desktop window to conclude the server had died. Measured on
                # the same population afterwards: 15.8 ms, at the machine's
                # timer floor, with identical verdicts and identical wall time.
                off_loop=True,
            )
            if testable
            else {}
        )
    keep: list[str] = []
    exits_held = _exits_held(chain, store)
    for proxy_id in testable:
        outcome = outcomes.get(proxy_id)
        label = "" if outcome is None else outcome.label
        if outcome is None:
            # Nothing measured it: the address left the store between the read
            # above and the check. Reported, never silently dropped.
            results[proxy_id] = _result(proxy_id, label, "gone")
            continue
        if outcome.refused:
            # The verdict is already durable -- ``check_endpoints`` wrote it to
            # the store and armed the interception ledger before returning --
            # so the refusal survives a reload without this route writing it.
            results[proxy_id] = _result(
                proxy_id,
                label,
                "refused",
                detail=(
                    f"{label} breaks certificate validation: its tunnel "
                    "presented a certificate this machine does not trust, "
                    "which means it is reading the traffic rather than "
                    "relaying it. It was not added, and it stays refused "
                    "until a later test says otherwise."
                ),
            )
            continue
        keep.append(proxy_id)
        results[proxy_id] = _result(
            proxy_id,
            label,
            "added" if outcome.record.ok else "benched",
            detail=outcome.record.detail,
            latency_ms=outcome.record.latency_ms,
        )
        # 7.89.0 (PR-S2): an address whose exit the chain already holds is
        # added -- it is still another tunnel -- and the result says so.
        exit_ip = outcome.record.exit_ip if outcome.record.ok else ""
        sharing = exits_held.get(exit_ip, []) if exit_ip else []
        if sharing:
            results[proxy_id]["shares_exit_with"] = list(sharing)
            results[proxy_id]["exit_ip"] = exit_ip
        if exit_ip:
            exits_held.setdefault(exit_ip, []).append(label)

    before = await asyncio.to_thread(_snapshot)
    if keep:
        missed = await asyncio.to_thread(
            _commit_promotions, provider_id, keep, _entry_cap(settings)
        )
        for proxy_id in missed:
            # The store moved under the write -- another tab, or a hand edit.
            # Say so rather than reporting an add that did not happen.
            results[proxy_id] = _result(proxy_id, results[proxy_id]["label"], "gone")
        # Once per gesture, not once per batch. The store is already written;
        # a batch that does not republish leaves the addresses durable and
        # unrouted for the few seconds until the batch that does. See
        # ``ProxyCandidateBulkPayload.republish``.
        if payload.republish:
            await _republish(services, {provider_id})
        else:
            _UNROUTED.add(provider_id)
    token = (
        await asyncio.to_thread(_remember_undo, payload.undo_token.strip(), before)
        if keep
        else payload.undo_token.strip()
    )
    ordered = [results[proxy_id] for proxy_id in proxies if proxy_id in results]
    return await _bulk_payload(services, action, provider_id, ordered, token)


@router.post("/admin/api/proxy-chains/republish")
async def republish_proxy_chains(
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Make the stored chains the ones that route, now.

    The one caller is a bulk add that was **stopped** part-way. A bulk gesture
    republishes once, on its last batch (7.27.0), because a generation replace
    per ten addresses is twenty-nine replaces nobody asked for -- so a run the
    operator stops has written addresses into chains that nothing has rebuilt
    for yet. This is that rebuild, by itself: no store write, no check, no
    undo point, nothing that can lose work.

    Idempotent and cheap by construction. It replaces the generation from
    whatever the store says right now, exactly as a save does, and a call with
    nothing to pick up costs one generation replace and no network at all.

    Scoped since 7.55.0 to the providers the stopped run's batches wrote
    (:data:`_UNROUTED`), which is exactly what is owed. When this process has
    recorded none -- a second call, or a call after a restart -- it cannot
    tell what else might be, and rebuilds every provider as it always did.
    """

    require_loopback_admin(request)
    await _republish(services, frozenset(_UNROUTED) if _UNROUTED else None)
    return await asyncio.to_thread(_payload, services)


@router.post("/admin/api/proxy-chains/candidates/undo")
async def undo_proxy_candidates(
    payload: ProxyUndoPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Put the store back as it was before one bulk gesture.

    Refuses rather than overwrites when the document has moved on since. A
    snapshot restore is a whole-document write, so undoing across somebody
    else's edit would quietly delete it; the honest answer to that is a
    sentence, not a silent rollback of two changes.
    """

    require_loopback_admin(request)
    restored, changed = await asyncio.to_thread(_commit_undo, payload.token.strip())
    if restored == "unknown":
        raise HTTPException(
            status_code=422,
            detail=(
                "There is nothing to undo any more. An undo point lasts until "
                "the next bulk action or a restart."
            ),
        )
    if restored == "moved":
        raise HTTPException(
            status_code=409,
            detail=(
                "Something else has changed these chains since, so this was "
                "not undone -- putting the whole document back would delete "
                "that change too. Reload the page to see where it stands."
            ),
        )
    # The chains the restore actually changed, by diffing the two documents:
    # an undo can span a gesture that touched one provider's chain, and it
    # must not cost every other provider its pool.
    await _republish(services, changed)
    return await asyncio.to_thread(_payload, services)


def _exits_held(chain: ProxyChain, store: ProxyChains) -> dict[str, list[str]]:
    """Exit address -> the labels of the chain's entries that came out of it."""

    held: dict[str, list[str]] = {}
    for entry in chain.entries:
        endpoint = store.endpoint(entry.proxy) if entry.proxy else None
        check = None if endpoint is None else endpoint.last_check
        if check is not None and check.ok and check.exit_ip:
            held.setdefault(check.exit_ip, []).append(store.ledger_label(entry.proxy))
    return held


def _result(
    proxy_id: str,
    label: str,
    outcome: str,
    *,
    detail: str = "",
    latency_ms: int | None = None,
) -> dict[str, Any]:
    return {
        "proxy": proxy_id,
        "label": label,
        "outcome": outcome,
        "detail": detail,
        "latency_ms": latency_ms,
    }


async def _bulk_payload(
    services: ApiServices,
    action: str,
    provider_id: str,
    results: list[dict[str, Any]],
    token: str,
) -> dict[str, Any]:
    refreshed = await asyncio.to_thread(_payload, services)
    counts = dict.fromkeys(CANDIDATE_OUTCOMES, 0)
    for row in results:
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
    refreshed["bulk"] = {
        "action": action,
        "provider": provider_id,
        "results": results,
        "counts": counts,
        "undo_token": token,
    }
    return refreshed


def _commit_feeds(feeds: tuple[CustomFeed, ...]) -> None:
    """Replace the feed list. Inside the writer lock, on a fresh read."""

    with _CHAIN_WRITE_LOCK:
        save_proxy_chains(load_proxy_chains().with_feeds(feeds))


def _commit_promotions(
    provider_id: str, proxy_ids: list[str], cap: int = 0
) -> list[str]:
    """Append several candidates to one chain, in **one** write.

    Inside the writer lock and on a store re-read from disk, so a batch that
    lands beside another tab's edit derives from what is actually there. One
    save for the whole batch rather than one per address: the per-address
    version read, derived and wrote N times, which is the read-modify-write
    race 6.7.0 found on the Models page in exactly this shape.

    The chain is created if the provider has none, switched off: adding an
    address is not the same act as arming the chain, and a first address that
    silently started routing would be the surprise this whole page exists to
    avoid.

    Returns the ids that were no longer on offer by the time the lock was held.
    """

    missed: list[str] = []
    with _CHAIN_WRITE_LOCK:
        store = load_proxy_chains()
        chain = store.chain(provider_id) or EMPTY_CHAIN
        entries = list(chain.entries)
        present = {entry.proxy for entry in entries if entry.proxy}
        for proxy_id in proxy_ids:
            if proxy_id in present:
                store = store.without_candidate(proxy_id)
                continue
            if not store.is_on_offer(proxy_id):
                missed.append(proxy_id)
                continue
            if cap and len(entries) >= cap:
                missed.append(proxy_id)
                continue
            entries.append(ProxyChainEntry(proxy=proxy_id, paused=False))
            present.add(proxy_id)
            # Drop it from the offer list first: ``with_chain`` prunes
            # endpoints nothing references, and an address that is about to be
            # referenced by a chain must not pass through a state where it is
            # referenced by neither table.
            store = store.without_candidate(proxy_id)
        save_proxy_chains(
            store.with_chain(provider_id, replace(chain, entries=tuple(entries)))
        )
    return missed


def _commit_discard(proxy_ids: list[str]) -> list[dict[str, Any]]:
    """Drop offers. One write, and no chain is touched.

    Discarding a candidate is not removing a proxy from a chain: it says "do
    not show me this address again", and an address that is already an entry
    somewhere keeps routing exactly as it did.
    """

    results: list[dict[str, Any]] = []
    with _CHAIN_WRITE_LOCK:
        store = load_proxy_chains()
        for proxy_id in proxy_ids:
            endpoint = store.endpoint(proxy_id)
            label = "" if endpoint is None else store.ledger_label(proxy_id)
            if proxy_id not in store.candidates:
                results.append(_result(proxy_id, label, "gone"))
                continue
            store = store.without_candidate(proxy_id)
            results.append(_result(proxy_id, label, "discarded"))
        save_proxy_chains(store)
    return results


def _snapshot() -> dict[str, Any]:
    with _CHAIN_WRITE_LOCK:
        return load_proxy_chains().as_document()


def _remember_undo(continuing: str, before: dict[str, Any]) -> str:
    """Record one undo point and hand back its token.

    A token that is handed back extends the gesture it belongs to: the *first*
    batch's "before" is kept and only the "after" moves on, so Undo after a
    selection sent in six batches means before the first of them.
    """

    with _UNDO_LOCK:
        if continuing and _UNDO_SLOT.get("token") == continuing:
            _UNDO_SLOT["after"] = load_proxy_chains().as_document()
            return continuing
        token = f"undo_{int(time.time() * 1000):x}"
        _UNDO_SLOT.clear()
        _UNDO_SLOT.update(
            {
                "token": token,
                "before": before,
                "after": load_proxy_chains().as_document(),
            }
        )
        return token


def _commit_undo(token: str) -> tuple[str, frozenset[str]]:
    """``"done"``, ``"unknown"`` for a stale token, ``"moved"`` if it changed.

    With the providers whose chain the restore changed (empty unless done).
    """

    with _UNDO_LOCK, _CHAIN_WRITE_LOCK:
        if not token or _UNDO_SLOT.get("token") != token:
            return "unknown", frozenset()
        current = load_proxy_chains()
        if current.unreadable:
            # The file cannot be read, so whether anything moved since the
            # gesture is unknown -- and the restore is a whole document that
            # would replace it. Refused like any other save (7.78.8): handing
            # the store its own marked read raises the refusal that names the
            # file, and writes nothing.
            save_proxy_chains(current)
        if current.as_document() != _UNDO_SLOT.get("after"):
            return "moved", frozenset()
        restored = ProxyChains.from_document(_UNDO_SLOT["before"])
        save_proxy_chains(restored)
        _UNDO_SLOT.clear()
        return "done", changed_chain_providers(current, restored)


# ------------------------------------------------------------------- payload


def _payload(services: ApiServices) -> dict[str, Any]:
    settings = services.requests.current_settings()
    store = current_proxy_chains()
    return (
        {
            "vocabulary": {
                "policies": [
                    {"id": policy, "help": POLICY_HELP[policy]}
                    for policy in ROTATION_POLICY_ORDER
                ],
                "default_policy": "failover",
                "kinds": [_kind_payload(kind) for kind in TRIGGER_KIND_ORDER],
                "default_kinds": list(DEFAULT_TRIGGER_KINDS),
                "scopes": list(SCOPES),
                "max_entries": _entry_cap(settings),
                "switch_bound": {
                    "min": MAX_SWITCHES_MIN,
                    "max": MAX_SWITCHES_MAX,
                    "default": 2,
                },
                "tls_intercepted": TLS_INTERCEPTED,
                # "Keep the fastest healthy proxy first" (7.56.0), in the
                # operator's own numbers, so the card's explanation is never a
                # copy of a rule the server has since changed.
                "order": {
                    "policies": list(ORDERABLE_POLICIES),
                    "resort_minutes": int(
                        getattr(
                            settings,
                            "proxy_order_resort_minutes",
                            PROXY_ORDER_RESORT_MINUTES_DEFAULT,
                        )
                    ),
                    "margin_ratio": RESORT_MARGIN_RATIO,
                    "margin_ms": RESORT_MARGIN_MS,
                    "min_samples": RESORT_MIN_SAMPLES,
                    "tick_seconds": PROXY_ORDER_TICK_SECONDS,
                },
                # What the page says about the checker, so it can tell the operator
                # whether anything is measuring these addresses without them
                # pressing a button. Off is the shipped answer and the page says so
                # rather than leaving a stale "not checked yet" unexplained.
                "checker": {
                    "enabled": bool(settings.proxy_check_enabled),
                    "interval_minutes": int(settings.proxy_check_interval_minutes),
                    "exit_ip_configured": bool(
                        settings.proxy_check_exit_ip_url.strip()
                    ),
                }
                | _exit_mode(settings),
                # What, if anything, re-reads the public lists without being asked.
                # Off is the shipped answer to both halves and the page says so,
                # because "no feeds are selected" and "the timer is off" are
                # different reasons for an empty candidate list.
                "refresh": {
                    "enabled": bool(settings.proxy_feed_refresh_enabled),
                    "interval_minutes": int(settings.proxy_feed_refresh_minutes),
                    "minimum_minutes": PROXY_FEED_MINIMUM_MINUTES,
                },
                # What a press of Fetch is about to do, in the operator's own
                # numbers. The page prints these rather than a constant of its own:
                # 7.19.0 shipped "a chain holds at most 12" on a card with two
                # hundred rows because the browser kept its own copy of a limit the
                # server had stopped applying.
                "fetch": {
                    "concurrency": int(settings.proxy_fetch_test_concurrency),
                    # How that number is read, and how far each test goes. Both
                    # travel because both change what a press of Fetch does to
                    # somebody else's machines, and the page must not keep its own
                    # opinion about either.
                    "concurrency_mode": str(settings.proxy_fetch_concurrency_mode),
                    "check_depth": str(settings.proxy_fetch_check_depth),
                    "connect_timeout_seconds": float(
                        settings.proxy_fetch_connect_timeout_seconds
                    ),
                    "check_timeout_seconds": float(
                        settings.proxy_check_timeout_seconds
                    ),
                    # 0 is UNLIMITED and is what ships. It travels as 0, and the
                    # page must read it with a test for "is it a positive number",
                    # never with `Number(x) || <something>` -- which cannot tell 0
                    # from absent and is exactly how 7.19.0 put the old cap back.
                    "candidates_max": int(settings.proxy_candidates_max),
                },
                # The readers this install ships, for the Add form's picker. MCC
                # ships no feed of its own, so this is the whole of what the page
                # can offer: formats, never sources.
                "parsers": [
                    {"id": parser.id, "label": parser.label, "shape": parser.shape}
                    for parser in PARSERS
                ],
                "feed_name_max_length": FEED_NAME_MAX_LENGTH,
                "max_feeds": int(settings.proxy_feed_max),
            },
            "feeds": feed_payload(store),
            "candidates": [
                _candidate_payload(proxy_id, store, settings)
                for proxy_id in store.candidates
            ],
            # The addresses a sweep refused, which until 7.35.1 the page could only
            # count. A refusal is a durable fact about a stranger's machine -- it
            # terminated TLS -- and the panel said "12 refused" with nothing to
            # look at, so an operator could not tell which address it was talking
            # about or when. These rows are read-only by construction: the payload
            # carries no handle the Add gestures accept, which is the page's half
            # of the server's refusal (see ``_refuse_if_intercepted``).
            "refused_addresses": [
                _refused_payload(proxy_id, store) for proxy_id in store.refused_ids()
            ],
            # How many addresses currently in a chain got there having passed a
            # check. It is the fact that tells "everything that passed is already
            # in a chain" apart from "you discarded them", which are the two ways
            # a sweep can end with nothing left on offer and which the page used to
            # report with the same sentence as "nothing passed".
            "chained_passing": _chained_passing(store),
            "providers": [
                _provider_payload(entry, store, settings)
                for entry in _configured_providers(settings)
            ],
        }
        | _store_problem_payload()
        | _sources_payload(store)
    )


def _sources_payload(store: ProxyChains) -> dict[str, Any]:
    """``{"sources": ...}`` once this install has a source (7.89.0, PR-S3).

    The Sources section's data, masked exactly as ``GET
    /admin/api/proxy-sources`` masks it. Absent until a scan has run, so the
    page of every install without a source is what it was.
    """

    sources = current_proxy_sources()
    if sources.is_empty and not sources.unreadable:
        return {}
    return {"sources": sources_document(store, sources)}


def _store_problem_payload() -> dict[str, Any]:
    """``{"store_problem": <sentence>}`` while the chain file cannot be used.

    The red banner's text (7.78.8). Empty -- no key at all -- whenever the
    file reads, so the page of every healthy install is what it was.
    """

    problem = proxy_chains_problem()
    return {"store_problem": problem} if problem else {}


def _chained_passing(store: ProxyChains) -> int:
    """Addresses in some chain whose last check passed, counted once each.

    An address that passed a sweep and was then promoted is no longer a
    candidate -- ``ProxyChains.with_candidates`` leaves in-chain ids out -- so
    from the page's side a wholly successful sweep and a wholly failed one both
    end with an empty offer list. This number is what separates them.
    """

    passing: set[str] = set()
    for chain in store.chains.values():
        for proxy_id in chain.proxy_ids():
            endpoint = store.endpoint(proxy_id)
            check = None if endpoint is None else endpoint.last_check
            if check is not None and check.ok:
                passing.add(proxy_id)
    return len(passing)


def _refused_payload(proxy_id: str, store: ProxyChains) -> dict[str, Any]:
    """One address MCC will not route through, and why, and when.

    Deliberately not a candidate row. It carries the masked label, the reason
    the checker gave and the time it gave it -- enough to recognise an address
    and to see that the verdict is recent -- and none of the fields the
    candidate gestures read. There is nothing here for an Add button to act on,
    which is the whole design: the server already refuses such an address
    (``_refuse_if_intercepted``), and a UI that offered the gesture anyway
    would be inviting a press that can only end in a 422.
    """

    endpoint = store.endpoint(proxy_id)
    if endpoint is None:  # pragma: no cover - refusals are pruned with proxies
        return {"proxy": proxy_id, "label": "", "reason": "", "at": ""}
    last_check = endpoint.last_check
    return _told_apart(store, proxy_id) | {
        "proxy": proxy_id,
        "label": store.ledger_label(proxy_id),
        "scheme": _scheme(endpoint.url),
        "reason": "" if last_check is None else last_check.detail,
        "at": "" if last_check is None else last_check.at,
        "checked_for": endpoint.checked_for,
        "checked_for_name": (
            _display_name(endpoint.checked_for) if endpoint.checked_for else ""
        ),
    }


def _candidate_payload(
    proxy_id: str, store: ProxyChains, settings: Any = None
) -> dict[str, Any]:
    """One address on offer, and where it came from.

    The URL never leaves the server -- the same rule every other row on this
    page follows -- so what travels is the masked ``host:port``, the scheme,
    the feeds that listed it **by name**, and what those feeds said. Naming the
    feeds is the point of ``source_count``: a number alone says "four agree"
    where the list says which four, and an operator deciding whether to put a
    stranger's machine in front of a credential should be able to see that
    without leaving the page.
    """

    endpoint = store.endpoint(proxy_id)
    if endpoint is None:  # pragma: no cover - candidates are pruned with proxies
        return {"proxy": proxy_id, "label": "", "sources": []}
    facts = endpoint.feed
    last_check = endpoint.last_check
    label = store.ledger_label(proxy_id)
    return _told_apart(store, proxy_id) | {
        "proxy": proxy_id,
        "label": label,
        "scheme": _scheme(endpoint.url),
        "source_count": endpoint.source_count,
        "sources": [
            {"id": feed_id, "name": known_feed_name(store, feed_id)}
            for feed_id in endpoint.sources
        ],
        "country": facts.country if facts is not None else "",
        "anonymity": facts.anonymity if facts is not None else "",
        "https_ok": bool(facts is not None and facts.https_ok),
        # The latency the FEED published, under its own name (7.54.0) and
        # under the old one for a reader written before it. MCC's own
        # measurement is ``speed`` below; the two are never the same number.
        "latency_ms": facts.latency_ms if facts is not None else None,
        "feed_latency_ms": facts.latency_ms if facts is not None else None,
        "uptime_pct": facts.uptime_pct if facts is not None else None,
        "last_check": None if last_check is None else last_check.as_document(),
        "refused": bool(endpoint.refused),
        # What the fetch concluded about a pass (7.53.0): working, slow or
        # flaky. A label for the row's chip; all three are kept and addable.
        "state": "" if last_check is None or not last_check.ok else last_check.state,
        # Since 7.21.0 a fetch tests everything it offers and keeps only the
        # addresses that passed, so on a freshly fetched list this is true of
        # every row -- and the three fields below are what let the page say so
        # honestly rather than by assumption.
        #
        # ``working`` is the measurement: this address answered and the
        # destination's certificate verified through its tunnel.
        "working": bool(last_check is not None and last_check.ok),
        # Which provider's host that was measured against. A check answers one
        # question about one destination, so "working" without this would be a
        # claim about hosts nobody asked about. Empty for a candidate stored by
        # 7.18-7.20, which did not record it.
        "checked_for": endpoint.checked_for,
        "checked_for_name": (
            _display_name(endpoint.checked_for) if endpoint.checked_for else ""
        ),
        # A candidate from 7.18-7.20: offered, never measured. It is shown --
        # dropping somebody's stored list on an upgrade would be a destructive
        # migration nobody asked for -- but it is never counted as working, and
        # the next fetch replaces the offer list wholesale, so it clears itself
        # the first time the operator presses the button.
        "untested": bool(last_check is None),
        # What MCC itself measured about this address for the provider it was
        # checked against (7.54.0): median setup, success rate, the live
        # first-token factor and the rank key of spec §7.3. Sortable and
        # filterable on the page; it never decides anything by itself.
        "speed": _speed(label, endpoint.checked_for, settings),
    }


def _speed(label: str, provider_id: str, settings: Any) -> dict[str, Any]:
    """The speed ledger's score for one address and provider, for the page."""

    return speed_payload(
        label,
        provider_id,
        connect_timeout_seconds=float(
            getattr(
                settings,
                "proxy_connect_timeout_seconds",
                PROXY_CONNECT_TIMEOUT_SECONDS_DEFAULT,
            )
        ),
        slow_ms=float(
            getattr(settings, "proxy_check_slow_ms", PROXY_CHECK_SLOW_MS_DEFAULT)
        ),
    )


def _display_name(provider_id: str) -> str:
    """A provider's display name, falling back to its id.

    Read from the catalogue and the custom registry rather than from
    ``_configured_providers``: a candidate may have been tested against a
    provider whose key has since been removed, and "working for opencode" is a
    better answer than an empty cell.
    """

    descriptor = PROVIDER_CATALOG.get(provider_id)
    if descriptor is not None:
        return descriptor.display_name
    for entry in get_provider_registry().list_custom():
        if entry.provider_id == provider_id:
            return entry.display_name
    return provider_id


def _kind_payload(kind: str) -> dict[str, Any]:
    if kind in REFUSED_TRIGGER_KINDS:
        return {"id": kind, "state": "refused", "reason": REFUSED_REASON[kind]}
    if kind in DEFAULT_TRIGGER_KINDS:
        return {"id": kind, "state": "recommended", "reason": ""}
    return {"id": kind, "state": "selectable", "reason": UNLIKELY_REASON.get(kind, "")}


def _value_state(settings: Settings) -> dict[str, dict[str, Any]]:
    """Render the live settings in the shape ``provider_config_status`` reads.

    That helper is written against the dashboard's ``load_value_state()``,
    which re-reads the ``.env`` files. Here the question is "what would a
    request sent right now actually use", and the answer to that is the
    ``Settings`` object the server is running on -- a key set in the process
    environment after the last file write is real, and a file the server has
    not reloaded is not. Reading one source for "is it configured" and another
    for "what is its proxy" is how a card ends up describing two installs.
    """

    return {
        field.key: {
            "value": str(getattr(settings, field.settings_attr, "") or "")
            if field.settings_attr
            else ""
        }
        for field in FIELDS
    }


def _configured_providers(settings: Settings) -> list[dict[str, Any]]:
    """Every provider that could route a request today, in page order.

    Built on the same ``provider_config_status`` the Providers page renders, so
    the two lists cannot disagree about what "configured" means: a static
    provider with every configuration attribute set, and a custom provider that
    is enabled and has a key. A local runtime has no upstream to proxy to and
    is skipped.
    """

    custom_entries = {
        entry.provider_id: entry for entry in get_provider_registry().list_custom()
    }
    configured: list[dict[str, Any]] = []
    for status in provider_config_status(_value_state(settings)):
        if status.get("status") != "configured":
            continue
        provider_id = str(status["provider_id"])
        descriptor = PROVIDER_CATALOG.get(provider_id)
        custom = bool(status.get("custom"))
        if custom:
            entry = custom_entries.get(provider_id)
            inherited = (entry.proxy or "") if entry is not None else ""
            base_url = entry.base_url if entry is not None else ""
            env_var = None
        elif descriptor is not None and descriptor.proxy_attr:
            inherited = str(getattr(settings, descriptor.proxy_attr, "") or "")
            base_url = destination_for_provider(provider_id, settings)
            env_var = descriptor.proxy_attr.upper()
        else:
            # A provider with no proxy attribute at all has nothing to inherit
            # and nothing to override; it still gets a card, because a chain is
            # the first egress control it has ever had.
            inherited, env_var = "", None
            base_url = destination_for_provider(provider_id, settings)
        configured.append(
            {
                "provider_id": provider_id,
                "display_name": str(status["display_name"]),
                "group": str(status.get("group") or ""),
                "custom": custom,
                "oauth": provider_id in OAUTH_PROVIDER_IDS,
                "key_count": int(status.get("key_count") or 0),
                "env_var": env_var,
                "inherited_proxy": inherited,
                "base_url": base_url,
            }
        )
    return configured


def _provider_payload(
    entry: dict[str, Any], store: ProxyChains, settings: Any = None
) -> dict[str, Any]:
    chain = store.chain(entry["provider_id"])
    inherited = str(entry.pop("inherited_proxy") or "")
    payload = dict(entry)
    # The inherited value is reported as a label and a scheme, never as the
    # URL: a static `<PROVIDER>_PROXY` can carry a password too, and it is
    # already masked everywhere else on the dashboard.
    payload["inherited_label"] = mask_proxy_label(inherited)
    payload["inherited_scheme"] = _scheme(inherited)
    payload["chain"] = (
        _chain_payload(chain, store, str(entry["provider_id"]), settings)
        if chain is not None
        else None
    )
    # What the card says about how this provider routes right now (7.78.8).
    # Each key is present only when it has something to say, so the card of
    # every provider that routes as configured is exactly what it was.
    provider_id = str(entry["provider_id"])
    if chain is not None and not inherited:
        # The same sentence a request to it is refused with: nothing in the
        # chain to route through and Direct fallback off -- or, since 7.79.2,
        # on, when the chain's entries are all paused or removed (Direct only
        # once every proxy is unhealthy). ``""`` when it is not refused.
        refusal = masked_refusal_sentence(
            store, provider_id, str(entry["display_name"])
        )
        if refusal:
            payload["refusal"] = refusal
    if (
        chain is not None
        and chain.enabled
        and provider_id in OAUTH_PROVIDER_IDS
        and not chain.oauth_acknowledged
    ):
        # By design: a subscription login's chain is inert until the operator
        # acknowledges it -- said, rather than left to look as if it routes.
        payload["chain_inert"] = True
    if provider_id in _NOT_ROUTING:
        payload["not_routing"] = _NOT_ROUTING[provider_id]
    # Where a Direct dial to this provider really goes (7.79.2, C-9 c): a
    # client with no proxy of its own follows the operating system's, and the
    # card's "What it can see" box says so. Masked ``host:port``; present
    # only when a system proxy carries this provider's host.
    system_proxy = system_proxy_for(str(entry.get("base_url") or ""))
    if system_proxy:
        payload["system_proxy"] = system_proxy
    # Where this provider's Direct rung came out the last time somebody asked
    # (7.89.0, PR-S2) -- or why it was not asked. Present only once asked.
    direct = direct_exit_for(provider_id)
    if direct is not None:
        payload["direct_exit"] = direct.as_document()
    return payload


def _chain_payload(
    chain: ProxyChain, store: ProxyChains, provider_id: str, settings: Any = None
) -> dict[str, Any]:
    return {
        "enabled": chain.enabled,
        "policy": chain.policy,
        "scope": chain.scope,
        "max_switches": chain.max_switches,
        "direct_fallback": chain.direct_fallback,
        "on": list(chain.on),
        "oauth_acknowledged": chain.oauth_acknowledged,
        # 7.56.0. False for a chain stored before the key existed, which is
        # the "existing chain reads OFF" the card shows.
        "order_by_speed": chain.order_by_speed,
        "order_sorted_at": chain.order_sorted_at,
        "order_offered": chain.policy in ORDERABLE_POLICIES,
        # 7.81.0. Since 7.81.1 True for a chain stored before the key existed
        # (absent reads on); False only for a chain switched off.
        "until_served": chain.until_served,
        "entries": [
            _entry_payload(item, store, provider_id, settings) for item in chain.entries
        ],
    } | _exit_groups_payload(chain, store, provider_id)


def _exit_groups(
    chain: ProxyChain, store: ProxyChains, provider_id: str = ""
) -> list[dict[str, Any]]:
    """Entries whose latest check came out of one address (7.89.0, PR-S2).

    Grouped by the exit address the stored check recorded -- the proxy's own
    verdict, whichever provider it was measured against, because an exit is
    a property of the tunnel. Direct joins a group when this provider's last
    Direct readout came out of the same address: such a proxy does not change
    the address the provider sees at all. Only groups of two or more.
    """

    groups: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(chain.entries, start=1):
        if not entry.proxy:
            continue
        endpoint = store.endpoint(entry.proxy)
        check = None if endpoint is None else endpoint.last_check
        if check is None or not check.ok or not check.exit_ip:
            continue
        group = groups.setdefault(
            check.exit_ip,
            {
                "exit_ip": check.exit_ip,
                "country": "",
                "warp": "",
                "entries": [],
                "direct": False,
            },
        )
        group["country"] = group["country"] or check.exit_country
        group["warp"] = group["warp"] or check.exit_warp
        group["entries"].append(
            {
                "index": index,
                "proxy": entry.proxy,
                "label": store.ledger_label(entry.proxy),
                "paused": entry.paused,
            }
        )
    direct = direct_exit_for(provider_id) if provider_id else None
    seen = None if direct is None or direct.identity is None else direct.identity.ip
    if seen and seen in groups:
        groups[seen]["direct"] = True
    return [
        group
        for group in groups.values()
        if len(group["entries"]) + int(group["direct"]) >= 2
    ]


def _exit_groups_payload(
    chain: ProxyChain, store: ProxyChains, provider_id: str
) -> dict[str, Any]:
    """``{"exit_groups": [...]}`` when entries share an exit, else nothing."""

    groups = _exit_groups(chain, store, provider_id)
    return {"exit_groups": groups} if groups else {}


def _exit_mode(settings: Any) -> dict[str, Any]:
    """How exit identity is configured, for the card -- only once it is.

    ``provider`` for each provider's own trace, ``url`` for an address the
    operator typed. Absent while the setting is empty (the shipped value), so
    the page of an install that never turned it on is what it was.
    """

    value = str(getattr(settings, "proxy_check_exit_ip_url", "") or "").strip()
    if not value:
        return {}
    return {"exit_ip_mode": "provider" if is_provider_trace(value) else "url"}


def _entry_payload(
    entry: ProxyChainEntry,
    store: ProxyChains,
    provider_id: str,
    settings: Any = None,
) -> dict[str, Any]:
    endpoint = store.endpoint(entry.proxy) if entry.proxy else None
    url = endpoint.url if endpoint is not None else ""
    label = store.ledger_label(entry.proxy) if endpoint is not None else ""
    last_check = endpoint.last_check if endpoint is not None else None
    remembered = _memory_payload(
        provider_id, DIRECT_PROXY_LABEL if entry.is_direct else label
    )
    # 7.81.0: what MCC remembers about this exit for this provider, present
    # only when it remembers something, so every other row is what it was.
    extra: dict[str, Any] = {"memory": remembered} if remembered else {}
    if endpoint is not None:
        extra |= _told_apart(store, entry.proxy)
    return extra | {
        "proxy": entry.proxy,
        "paused": entry.paused,
        "direct": entry.is_direct,
        "label": label,
        "scheme": _scheme(url),
        "source": endpoint.source if endpoint is not None else "",
        "source_count": endpoint.source_count if endpoint is not None else 0,
        # What the checker last measured about this address, out of the store
        # rather than out of a ledger: it is a durable verdict that survives a
        # restart, and the refusal it can carry has to survive one too.
        "last_check": None if last_check is None else last_check.as_document(),
        "refused": bool(endpoint is not None and endpoint.refused),
        # What the running pools have actually measured about this address, out
        # of the process-wide ledger the pools write to. A registry rather than
        # a walk of the live provider tree: the answer outlives the generation
        # replace a chain edit performs, and nothing on the request path has to
        # be reachable from an admin request. ``state: "unknown"`` is the
        # honest reading of an address no request has gone through yet, and it
        # is what the card renders as "not checked yet".
        "health": PROXY_HEALTH.snapshot(
            provider_id, DIRECT_PROXY_LABEL if entry.is_direct else label
        ),
        # How fast and how often this address has worked for THIS provider
        # (7.54.0), from checks and -- with the request log on -- live dials
        # and first tokens. Direct has no address to measure.
        "speed": _speed("" if entry.is_direct else label, provider_id, settings),
    }


def _told_apart(store: ProxyChains, proxy_id: str) -> dict[str, Any]:
    """``{"label_disambiguated": True}`` for an address renamed by PR-S1.

    Present only when the address's ledger label is not what it was before
    7.89.0 -- its ``host:port`` collided with another address, so a digest of
    its credentials tells the two apart -- so every other row is what it was.
    """

    endpoint = store.endpoint(proxy_id)
    if endpoint is None:
        return {}
    before = endpoint.label or mask_proxy_label(endpoint.url)
    return (
        {} if store.ledger_label(proxy_id) == before else {"label_disambiguated": True}
    )


def _memory_payload(provider_id: str, label: str) -> list[dict[str, Any]]:
    """Every live exit-memory record for one chain entry (7.81.0), chat then media.

    The credential is named by its masked label only; the memory's own
    identity for it (a fingerprint) never leaves the server.
    """

    rows: list[dict[str, Any]] = []
    for rail, memory in (("chat", EXIT_MEMORY), ("media", MEDIA_EXIT_MEMORY)):
        for record in memory.records(provider_id):
            if record.exit_label != label:
                continue
            rows.append(
                {
                    "rail": rail,
                    "state": record.state,
                    "reason": record.reason,
                    "remaining_s": round(memory.remaining(record), 1),
                    "until": datetime.fromtimestamp(record.until_wall, UTC)
                    .isoformat(timespec="seconds")
                    .replace("+00:00", "Z"),
                    "stated_wait": record.stated_wait,
                    "credential": record.credential_label,
                }
            )
    return rows


def _chain_labels(store: ProxyChains, provider_id: str) -> tuple[str, ...]:
    """The labels one chain's entries go by -- what the books are keyed on."""

    chain = store.chain(provider_id)
    if chain is None:
        return ()
    labels: list[str] = []
    for entry in chain.entries:
        if entry.is_direct:
            labels.append(DIRECT_PROXY_LABEL)
            continue
        if store.endpoint(entry.proxy) is not None:
            labels.append(store.ledger_label(entry.proxy))
    return tuple(labels)


class ProxyForgetPayload(BaseModel):
    """Forget what MCC remembers about one chain's exits."""

    provider: str


@router.post("/admin/api/proxy-chains/forget")
async def forget_proxy_exit_memory(
    payload: ProxyForgetPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """ "Forget exit memory" on a chain's card (7.81.0).

    Drops every exit remembered spent or blocked for this provider (every key,
    chat and media), lifts the cooldown each entry shows, and lets the chain's
    unreachable exits be dialled again. Rebuilds nothing: a ticked chain reads
    the memory on every selection, so the next request sees the change.
    """

    require_loopback_admin(request)
    provider_id = _require_configured(services, payload.provider)
    labels = _chain_labels(current_proxy_chains(), provider_id)
    dropped = await asyncio.to_thread(forget_exits, provider_id, labels)
    refreshed = await asyncio.to_thread(_payload, services)
    refreshed["forgotten"] = {"provider": provider_id, "remembered": dropped}
    return refreshed


class ProxyDirectExitPayload(BaseModel):
    """Ask where one provider's Direct rung comes out."""

    provider: str


@router.post("/admin/api/proxy-chains/direct-exit")
async def check_direct_exit(
    payload: ProxyDirectExitPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """ "Where does Direct come out?" on a card (7.89.0, PR-S2).

    The exit check -- the operator's URL, or the provider's own trace -- with
    no proxy at all, so a VPN app's exit (or this computer's own address)
    shows on the card. Asked only where this provider's traffic may leave
    from this address right now, by the rule its probes follow
    (``direct_exit_refusal``); everywhere else nothing is sent and the card
    says why. The answer is kept for the page until the server restarts.
    """

    require_loopback_admin(request)
    settings = services.requests.current_settings()
    providers = {
        entry["provider_id"]: entry for entry in _configured_providers(settings)
    }
    provider_id = payload.provider.strip().lower()
    if provider_id not in providers:
        raise HTTPException(
            status_code=404, detail=f"Not a configured provider: {payload.provider}"
        )
    setting = str(settings.proxy_check_exit_ip_url or "").strip()
    if not setting:
        raise HTTPException(
            status_code=422,
            detail=(
                "Exit identity is off: PROXY_CHECK_EXIT_IP_URL is empty, so "
                "MCC asks nobody where an address comes out. Use the "
                "provider's own trace on this page, or set your own URL on "
                "Limits & Resilience."
            ),
        )
    provider = providers[provider_id]
    refusal = direct_exit_refusal(
        provider_id,
        str(provider.get("inherited_proxy") or ""),
        settings,
        name=str(provider["display_name"]),
    )
    await measure_direct_exit(
        provider_id,
        setting=setting,
        destination=str(provider.get("base_url") or ""),
        timeout=float(settings.proxy_check_timeout_seconds),
        refusal=refusal,
    )
    return await asyncio.to_thread(_payload, services)


def vendor_fetch_exit(settings: Settings, provider_id: str) -> MaskedExit:
    """Where a vendor list fetch leaves from when its source names a chain (7.91.0).

    The operator may send a source's *Fetch now* -- and its schedule --
    through a provider's proxy chain. The fetch is not a request to that
    provider, so nothing rotates, retries or falls back around it: it takes
    the one exit that provider's own probes would take
    (:func:`~my_claude_code.providers.runtime.config.masked_exit_for`, the
    same single read real requests are built from). That is the chain's
    first usable proxy; this computer's address only where the chain itself
    would use it (no chain, or every proxy unhealthy with Direct fallback
    on); and a refusal -- nothing sent -- wherever the chain says no. A
    provider no longer configured is refused too, never dialled direct.
    """

    providers = {
        entry["provider_id"]: entry for entry in _configured_providers(settings)
    }
    entry = providers.get(provider_id)
    if entry is None:
        return MaskedExit(
            proxy=None,
            refused=(
                f"Not sent: {provider_id!r} is not a configured provider any "
                "more, so there is no chain to send this through. Choose "
                "another chain for the fetch, or this computer."
            ),
        )
    return masked_exit_for(
        provider_id,
        str(entry.get("inherited_proxy") or ""),
        settings,
        name=str(entry["display_name"]),
    )


def configured_provider_ids(settings: Settings) -> frozenset[str]:
    """Every provider a source's fetch may be sent through."""

    return frozenset(entry["provider_id"] for entry in _configured_providers(settings))


class ProxyKeepOnePerExitPayload(BaseModel):
    """Pause every entry of one chain that shares its exit with an earlier one."""

    provider: str


@router.post("/admin/api/proxy-chains/keep-one-per-exit")
async def keep_one_per_exit_route(
    payload: ProxyKeepOnePerExitPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """ "Keep one per exit" (7.89.0, PR-S2): explicit, reversible.

    Of every group of entries whose latest check came out of the same
    address, the first unpaused one in chain order is kept and the others are
    paused. Nothing is removed and nothing is un-paused; each row's Resume
    brings an address back. The same kind of write as "Pause all but the
    fastest", and never run by anything but this button.
    """

    require_loopback_admin(request)
    provider_id = _require_configured(services, payload.provider)
    outcome = await asyncio.to_thread(commit_keep_one_per_exit, provider_id)
    if outcome["paused"]:
        await _republish(services, {provider_id})
    refreshed = await asyncio.to_thread(_payload, services)
    refreshed["kept_one_per_exit"] = outcome
    return refreshed


def commit_keep_one_per_exit(provider_id: str) -> dict[str, Any]:
    """Pause the duplicates of every shared exit in one chain. One write."""

    with _CHAIN_WRITE_LOCK:
        store = load_proxy_chains()
        chain = _stored_chain(store, provider_id)
        pause: set[int] = set()
        kept: list[str] = []
        for group in _exit_groups(chain, store):
            live = [item for item in group["entries"] if not item["paused"]]
            if len(live) < 2:
                continue
            kept.append(live[0]["label"])
            pause.update(item["index"] - 1 for item in live[1:])
        paused = [
            store.ledger_label(chain.entries[index].proxy) for index in sorted(pause)
        ]
        if pause:
            entries = tuple(
                replace(entry, paused=True) if index in pause else entry
                for index, entry in enumerate(chain.entries)
            )
            save_proxy_chains(
                store.with_chain(provider_id, replace(chain, entries=entries))
            )
    if paused:
        logger.info(
            "PROXY CHAINS: {} paused {} address(es) sharing an exit with an "
            "earlier entry, keeping {}",
            provider_id,
            len(paused),
            ", ".join(kept),
        )
    return {"provider": provider_id, "kept": kept, "paused": paused}


def _scheme(url: str) -> str:
    scheme, separator, _ = (url or "").strip().partition("://")
    return scheme.lower() if separator and scheme.lower() in PROXY_URL_SCHEMES else ""

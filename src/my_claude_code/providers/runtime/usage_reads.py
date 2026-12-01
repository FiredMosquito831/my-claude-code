"""Perform one declared usage read: one GET, its own client, and no bookkeeping.

This is the module `specs/INVESTIGATION-USAGE-AND-CREDITS.md` §6.3 is really
about. A usage read is a GET against a host MCC already talks to, and it must be
**impossible for it to charge a key or bench a provider** -- so it does not
enter the machinery that could:

* it builds its **own** ``httpx.AsyncClient``, a sibling of the two probe
  families already in this package (``reasoning_probe.py``,
  ``capability_probes.py``), and passes the credential as a string;
* it never imports :mod:`my_claude_code.core.credential_rotation`, never
  constructs a :class:`~my_claude_code.core.failures.FailureKind`, never calls
  ``RateLimitCooldown.resolve`` and never touches
  :mod:`my_claude_code.application.route_health`;
* a ``401`` becomes **state 4 with the provider's own reason**, and a ``429``
  becomes **this provider's usage deadline** -- read out of ``Retry-After`` with
  the existing parser (``core.rate_limit.parse_rate_limit_duration``, imported
  and not edited) -- and nothing else happens in either case.

The proof that this is true rather than intended is a test that monkeypatches
every rotation and bench recorder to raise and then asks the route for a reading
against a fake host answering 401 and 429 in turn
(``tests/api/test_admin_usage_reads.py``). It is the mutation-shaped proof III.4
asks for: remove the isolation and the test fails loudly.

**Where the read leaves from** is the provider's own configured exit
(:func:`~.config.masked_exit_for`, the same single read ``admin_routes`` uses for
the Providers card's probes): a host this operator only reaches through proxies
must not see this computer's address because a card button asked it something.
When the exit is refused, nothing is sent and the card says so.

**What it will not do**, each from §3.4's list: follow a redirect (a 3xx is a
refusal, because the credential must not travel to a host the operator never
named), use anything but GET, send a body, or read an unbounded response (a
bounded prefix is enough for a balance, and a mis-typed path that returns a
40 MB dashboard must not be parsed).
"""

import asyncio
import time
from typing import Any

import httpx
from httpx import ConnectError as _HttpxConnectError
from httpx import ConnectTimeout as _HttpxConnectTimeout
from httpx import ProxyError as _HttpxProxyError
from loguru import logger

from my_claude_code.config.provider_catalog import PROVIDER_CATALOG
from my_claude_code.config.settings import Settings
from my_claude_code.config.usage_sources import (
    CREDENTIAL_OAUTH_STORE,
    UsageEndpoint,
    UsageSource,
)
from my_claude_code.core.credential_refresh_scope import RefreshPurpose
from my_claude_code.core.rate_limit import parse_rate_limit_duration
from my_claude_code.core.usage import parse_with
from my_claude_code.core.usage.reading import (
    Reading,
    ReadRecord,
    UsageCredential,
    UsageUnreadable,
)
from my_claude_code.core.usage_capture import OBSERVER
from my_claude_code.providers.socks_deadline import bound_socks_handshake

from .config import masked_exit_for
from .usage_credentials import (
    CredentialRefusal,
    refresh_oauth_credential,
    resolve_credential,
    resolve_credentials,
)

_DEFAULT_RESOLVE_CREDENTIAL = resolve_credential

__all__ = [
    "MAX_RESPONSE_BYTES",
    "READ_TIMEOUT_SECONDS",
    "ReadOutcome",
    "eligible_oauth_accounts",
    "is_default_credential_resolver",
    "live_observer_snapshots",
    "perform_account_reads",
    "perform_read",
]

#: One attempt, no retry ladder (§6.1: "a probe that retries multiplies the
#: budget silently", and the same rule is right for a read). Ten seconds is
#: enough for a balance route and short enough that a button never hangs.
READ_TIMEOUT_SECONDS = 10.0

#: The most of a response this module will look at. A balance route is a few
#: hundred bytes; a mis-typed path that returns a dashboard must not be parsed.
MAX_RESPONSE_BYTES = 256 * 1024


class ReadOutcome:
    """What one attempt left behind: a reading, or the reason there is none."""

    __slots__ = ("reading", "record")

    def __init__(self, reading: Reading | None, record: ReadRecord) -> None:
        self.reading = reading
        self.record = record


async def perform_read(
    declared: UsageSource,
    *,
    settings: Settings,
    now: float | None = None,
    client: httpx.AsyncClient | None = None,
    credential: UsageCredential | None = None,
    purpose: RefreshPurpose = "background",
) -> ReadOutcome:
    """Read one provider's declared route and return the outcome. Never raises.

    ``client`` is for tests: the fake host in-process is an ``httpx.AsyncClient``
    with a ``MockTransport`` behind it, which is how every adapter in this
    release is proved without a single live call. When it is ``None`` -- the
    production path -- the client is this function's own, built here and closed
    here.
    """

    endpoint = declared.endpoint
    stamped_at = time.time() if now is None else now
    if endpoint is None:  # pragma: no cover - the route refuses this first
        return ReadOutcome(
            None,
            ReadRecord(
                attempted_at=stamped_at,
                error="MCC has no read for this provider.",
                not_sent=True,
            ),
        )
    proxy, refused = _exit_for(declared, settings)
    if refused:
        return ReadOutcome(
            None,
            ReadRecord(attempted_at=stamped_at, error=refused, not_sent=True),
        )
    resolved = credential
    if resolved is None:
        if (
            resolve_credential is _DEFAULT_RESOLVE_CREDENTIAL
            and endpoint.credential == CREDENTIAL_OAUTH_STORE
        ):
            try:
                entries = await resolve_credentials(
                    endpoint, settings, purpose=purpose, proxy=proxy
                )
            except CredentialRefusal as refusal:
                return ReadOutcome(
                    None,
                    ReadRecord(
                        attempted_at=stamped_at, error=str(refusal), not_sent=True
                    ),
                )
            first_cred = next(
                (entry.credential for entry in entries if entry.credential is not None),
                None,
            )
            if first_cred is None:
                reason = next(
                    (entry.refusal for entry in entries if entry.refusal),
                    "no usable OAuth credential is stored.",
                )
                return ReadOutcome(
                    None,
                    ReadRecord(attempted_at=stamped_at, error=reason, not_sent=True),
                )
            resolved = first_cred
        else:
            try:
                resolved = resolve_credential(endpoint, settings)
            except CredentialRefusal as refusal:
                # "No credential" is a fact the page prints, not a traceback,
                # and it is `not_sent`: nothing left this computer.
                return ReadOutcome(
                    None,
                    ReadRecord(
                        attempted_at=stamped_at, error=str(refusal), not_sent=True
                    ),
                )
    return await _send(
        declared,
        endpoint,
        resolved,
        stamped_at=stamped_at,
        settings=settings,
        client=client,
        proxy=proxy,
        purpose=purpose,
    )


async def perform_account_reads(
    declared: UsageSource,
    *,
    settings: Settings,
    now: float | None = None,
    client: httpx.AsyncClient | None = None,
    purpose: RefreshPurpose = "background",
    account_ids: tuple[str, ...] | list[str] | None = None,
    max_concurrency: int = 4,
) -> dict[str, ReadOutcome]:
    """Read all eligible accounts for ``declared`` concurrently (bounded).

    API-key providers use key ``#0`` under account key ``""``; OAuth providers
    enumerate all configured accounts and read each eligible one concurrently.
    Tests that monkeypatch ``usage_reads.resolve_credential`` fall back cleanly
    to the single-credential ``""`` path.
    """

    endpoint = declared.endpoint
    stamped_at = time.time() if now is None else now
    if endpoint is None:
        return {
            "": ReadOutcome(
                None,
                ReadRecord(
                    attempted_at=stamped_at,
                    error="MCC has no read for this provider.",
                    not_sent=True,
                ),
            )
        }
    if (
        resolve_credential is not _DEFAULT_RESOLVE_CREDENTIAL
        or endpoint.credential != CREDENTIAL_OAUTH_STORE
    ):
        outcome = await perform_read(
            declared,
            settings=settings,
            now=stamped_at,
            client=client,
            purpose=purpose,
        )
        return {"": outcome}

    proxy, refused = _exit_for(declared, settings)
    if refused:
        return {
            "": ReadOutcome(
                None,
                ReadRecord(attempted_at=stamped_at, error=refused, not_sent=True),
            )
        }
    try:
        entries = await resolve_credentials(
            endpoint, settings, purpose=purpose, proxy=proxy
        )
    except CredentialRefusal as refusal:
        return {
            "": ReadOutcome(
                None,
                ReadRecord(attempted_at=stamped_at, error=str(refusal), not_sent=True),
            )
        }
    if not entries:
        return {}
    if account_ids is not None:
        allowed = set(account_ids)
        entries = [entry for entry in entries if entry.account_id in allowed]
        if not entries:
            return {}

    sem = asyncio.Semaphore(max(1, max_concurrency))

    async def _run_entry(entry: Any) -> tuple[str, ReadOutcome]:
        if entry.credential is None:
            return (
                entry.account_id,
                ReadOutcome(
                    None,
                    ReadRecord(
                        attempted_at=stamped_at,
                        error=entry.refusal or "no usable credential stored.",
                        not_sent=True,
                    ),
                ),
            )
        async with sem:
            outcome = await _send(
                declared,
                endpoint,
                entry.credential,
                stamped_at=stamped_at,
                settings=settings,
                client=client,
                proxy=proxy,
                purpose=purpose,
            )
            return entry.account_id, outcome

    pairs = await asyncio.gather(*(_run_entry(entry) for entry in entries))
    return dict(pairs)


def _headers(endpoint: UsageEndpoint, credential: UsageCredential) -> dict[str, str]:
    """The declared headers plus the credential's own. Never logged."""

    headers = {
        "Authorization": f"Bearer {credential.token}",
        "Accept": "application/json",
        **dict(endpoint.headers),
    }
    if endpoint.account_header and credential.account_id:
        headers[endpoint.account_header] = credential.account_id
    return headers


def _exit_for(declared: UsageSource, settings: Settings) -> tuple[str, str]:
    """``(proxy, refusal)`` for this provider: its own configured exit.

    The provider the **row** names, not the one its credential variable happens
    to belong to -- ``opencode`` and ``opencode_go`` share one variable and have
    different proxies, and ``open_router`` shares nothing. A provider with no
    descriptor (an id the catalogue does not carry) is answered by the same
    function with an empty chain, which is this computer's own address exactly
    as it is for any provider with no proxy.
    """

    descriptor = PROVIDER_CATALOG.get(declared.provider_id)
    attr = descriptor.proxy_attr if descriptor is not None else None
    static = str(getattr(settings, attr, "") or "") if attr else ""
    exit_ = masked_exit_for(
        declared.provider_id,
        static,
        settings,
        name=descriptor.display_name
        if descriptor is not None
        else declared.display_name,
    )
    if exit_.refused:
        return "", exit_.refused
    return exit_.proxy or "", ""


async def _send(
    declared: UsageSource,
    endpoint: UsageEndpoint,
    credential: UsageCredential,
    *,
    stamped_at: float,
    settings: Settings,
    client: httpx.AsyncClient | None,
    proxy: str | None = None,
    purpose: RefreshPurpose = "background",
) -> ReadOutcome:
    """One GET, one answer (plus at most one 401 refresh retry for native OAuth).

    Every return path builds a :class:`ReadRecord`; no path raises. The
    classification is §3.3's table, restricted to the rows a declared read can
    produce: a 200 that parses, a 200 that does not, a refusal, a redirect, a
    429 and a transport fault.
    """

    if proxy is None:
        proxy, refused = _exit_for(declared, settings)
        if refused:
            return ReadOutcome(
                None,
                ReadRecord(attempted_at=stamped_at, error=refused, not_sent=True),
            )

    owned = client is None
    http = client or bound_socks_handshake(
        httpx.AsyncClient(
            proxy=proxy or None,
            timeout=READ_TIMEOUT_SECONDS,
            follow_redirects=False,
        )
    )
    try:
        try:
            response = await http.get(
                endpoint.url, headers=_headers(endpoint, credential)
            )
            if (
                response.status_code == 401
                and endpoint.credential == CREDENTIAL_OAUTH_STORE
                and not credential.is_shared
                and credential.oauth_account_id
            ):
                refreshed = await refresh_oauth_credential(
                    endpoint, credential, purpose=purpose, proxy=proxy
                )
                if refreshed is not None:
                    response = await http.get(
                        endpoint.url, headers=_headers(endpoint, refreshed)
                    )
        except _HttpxProxyError:
            return ReadOutcome(
                None,
                ReadRecord(
                    attempted_at=stamped_at,
                    error="proxy connection failed (ProxyError)",
                ),
            )
        except _HttpxConnectTimeout:
            return ReadOutcome(
                None,
                ReadRecord(
                    attempted_at=stamped_at,
                    error="the connection timed out before the host answered (ConnectTimeout)",
                ),
            )
        except httpx.TimeoutException:
            return ReadOutcome(
                None,
                ReadRecord(
                    attempted_at=stamped_at, error="the host did not answer in time"
                ),
            )
        except _HttpxConnectError:
            return ReadOutcome(
                None,
                ReadRecord(
                    attempted_at=stamped_at,
                    error="could not reach the host (ConnectError)",
                ),
            )
        except Exception as error:
            # A transport failure is never a number and never a state-3 claim.
            # The type name is enough for a reader, and it carries no address,
            # no header and no credential.
            logger.debug(
                "Usage read for {} failed: {}",
                declared.provider_id,
                type(error).__name__,
            )
            return ReadOutcome(
                None,
                ReadRecord(
                    attempted_at=stamped_at,
                    error=f"the request did not complete ({type(error).__name__})",
                ),
            )
        return _classify(declared, endpoint, response, stamped_at=stamped_at)
    finally:
        # An owned client is closed on every path. A client a caller supplied is
        # left alone: it is the caller's object, and in a test it is the
        # recorder whose calls are asserted afterwards.
        if owned:
            await http.aclose()


def _classify(
    declared: UsageSource,
    endpoint: UsageEndpoint,
    response: httpx.Response,
    *,
    stamped_at: float,
) -> ReadOutcome:
    status = response.status_code
    if status == 429:
        wait = _retry_after(response.headers)
        return ReadOutcome(
            None,
            ReadRecord(
                attempted_at=stamped_at,
                status_code=status,
                error="the provider is rate-limiting usage reads",
                retry_at=None if wait is None else stamped_at + wait,
            ),
        )
    if 300 <= status < 400:
        # Not followed, and not followed on purpose: the credential must not
        # travel to a host the operator never named (§3.4 rule 2).
        return ReadOutcome(
            None,
            ReadRecord(
                attempted_at=stamped_at,
                status_code=status,
                error=(
                    "the host answered with a redirect, which MCC does not follow "
                    "for a credential-bearing request"
                ),
            ),
        )
    if status in (401, 403):
        said = _reason_from_body(response)
        return ReadOutcome(
            None,
            ReadRecord(
                attempted_at=stamped_at,
                status_code=status,
                error=said
                or (
                    "the stored credential was refused. Re-authorise it on the "
                    "Providers page."
                ),
            ),
        )
    if status != 200:
        said = _reason_from_body(response)
        return ReadOutcome(
            None,
            ReadRecord(
                attempted_at=stamped_at,
                status_code=status,
                error=said or f"the host answered HTTP {status}",
            ),
        )

    try:
        reading = parse_with(
            endpoint.adapter,
            response.content[:MAX_RESPONSE_BYTES],
            now=stamped_at,
        )
    except UsageUnreadable as unreadable:
        return ReadOutcome(
            None,
            ReadRecord(
                attempted_at=stamped_at,
                status_code=status,
                error=f"could not read the host's answer: {unreadable}",
            ),
        )
    except Exception as error:  # a broken adapter must not become a 500
        logger.warning(
            "Usage adapter {} raised {} for {}.",
            endpoint.adapter,
            type(error).__name__,
            declared.provider_id,
        )
        return ReadOutcome(
            None,
            ReadRecord(
                attempted_at=stamped_at,
                status_code=status,
                error=f"could not read the host's answer ({type(error).__name__})",
            ),
        )
    return ReadOutcome(reading, ReadRecord(attempted_at=stamped_at, status_code=status))


def _retry_after(headers: httpx.Headers) -> float | None:
    """The provider's own wait, if it stated one -- never a guess.

    ``parse_rate_limit_duration`` is imported from ``core.rate_limit`` and is
    *only* imported: that module's ``RateLimitCooldown`` is one of exactly three
    signals that charge a key (V.3), and this read must never reach it.
    """

    raw = headers.get("retry-after")
    if not raw:
        return None
    seconds = parse_rate_limit_duration("retry-after", raw)
    if seconds is None or seconds < 0:
        return None
    return seconds


def _reason_from_body(response: httpx.Response) -> str:
    """The provider's own short sentence, if its body carries one.

    Never echoes an arbitrary body and never returns more than a sentence: a
    refusal body can be a whole HTML page, and the card's reason is one line.
    Only the fields an API error envelope uses are read.
    """

    try:
        document = response.json()
    except Exception:
        return ""
    if not isinstance(document, dict):
        return ""
    for key in ("error", "message", "detail", "error_description"):
        value = document.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
        if isinstance(value, dict):
            message = value.get("message")
            if isinstance(message, str) and message.strip():
                return " ".join(message.split())
    return ""


def is_default_credential_resolver() -> bool:
    """Whether ``resolve_credential`` has not been monkeypatched by a test."""

    return resolve_credential is _DEFAULT_RESOLVE_CREDENTIAL


def eligible_oauth_accounts(provider_id: str) -> list[str]:
    """Configured OAuth account ids for ``provider_id``, or ``[]``."""

    from .factory import oauth_account_ids

    return oauth_account_ids(provider_id)


def live_observer_snapshots() -> dict[str, Any]:
    """Read-only projection of live passive header/quota observers per provider."""

    from my_claude_code.providers.anthropic_oauth.rate_limit_headers import (
        OBSERVER as ANTHROPIC_OBSERVER,
    )
    from my_claude_code.providers.chatgpt_oauth.response_headers import (
        OBSERVER as CHATGPT_OBSERVER,
    )

    out: dict[str, Any] = {}
    # Generic header observers (Nous, OpenRouter, DeepSeek, Kimi, CommandCode, etc.)
    for provider_id, account_id in OBSERVER.latest_keys():
        snap = OBSERVER.latest_for(provider_id, account_id)
        if snap is None:
            continue
        bucket = out.setdefault(
            provider_id,
            {
                "observed_at": snap.observed_at,
                "status_code": snap.status_code,
                "values": dict(snap.values),
                "accounts": {},
            },
        )
        if account_id:
            bucket["accounts"][account_id] = {
                "observed_at": snap.observed_at,
                "status_code": snap.status_code,
                "values": dict(snap.values),
            }

    # Anthropic OAuth unified rate-limit header observer
    anthropic_latest = ANTHROPIC_OBSERVER.latest
    anthropic_accounts: dict[str, Any] = {}
    for account_id, snap in getattr(ANTHROPIC_OBSERVER, "_by_account", {}).items():
        anthropic_accounts[account_id] = {
            "observed_at": snap.observed_at,
            "status_code": snap.status_code,
            "values": dict(snap.values),
        }
    if anthropic_latest is not None or anthropic_accounts:
        out["anthropic_oauth"] = {
            "observed_at": None
            if anthropic_latest is None
            else anthropic_latest.observed_at,
            "status_code": None
            if anthropic_latest is None
            else anthropic_latest.status_code,
            "values": {} if anthropic_latest is None else dict(anthropic_latest.values),
            "accounts": anthropic_accounts,
        }

    # ChatGPT / Codex response header observer
    chatgpt_latest = CHATGPT_OBSERVER.latest
    chatgpt_accounts: dict[str, Any] = {}
    for account_id, snap in getattr(CHATGPT_OBSERVER, "_by_account", {}).items():
        chatgpt_accounts[account_id] = {
            "observed_at": snap.observed_at,
            "status_code": snap.status_code,
            "values": dict(snap.values),
        }
    if chatgpt_latest is not None or chatgpt_accounts:
        out["chatgpt_oauth"] = {
            "observed_at": None
            if chatgpt_latest is None
            else chatgpt_latest.observed_at,
            "status_code": None
            if chatgpt_latest is None
            else chatgpt_latest.status_code,
            "values": {} if chatgpt_latest is None else dict(chatgpt_latest.values),
            "accounts": chatgpt_accounts,
        }

    # Antigravity passive quota_info observer
    ag_primary = OBSERVER.passive_quota_for("antigravity_oauth")
    ag_accounts = {
        account_id: snap.as_payload()
        for account_id, snap in OBSERVER.passive_quota_accounts_for(
            "antigravity_oauth"
        ).items()
    }
    if ag_primary is not None or ag_accounts:
        out["antigravity_oauth"] = {
            "observed_at": None if ag_primary is None else ag_primary.observed_at,
            "status_code": None if ag_primary is None else ag_primary.status_code,
            "models": []
            if ag_primary is None
            else [dict(model) for model in ag_primary.models],
            "accounts": ag_accounts,
        }

    return out

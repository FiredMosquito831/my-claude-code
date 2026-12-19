"""Admin API for the shared per-provider cache-affinity / session policy (8.89.0).

One route, ``POST /admin/api/cache-affinity``, edits the per-provider policy
document (``~/.mcc/cache_affinity.json``) that built-in cards and -- for its
names and optional session header -- custom cards share. It is a module of its
own, like ``admin_harness_routes`` and ``admin_proxy_routes``: the route writes
a config-dir document rather than the managed ``.env`` the config routes own.

It never touches a §4.2 protected provider: the shared validator refuses a
policy on one, so the HTTP answer is 422 with the provider's own explanation.
"""

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from my_claude_code.config.affinity_policy import (
    AffinityPolicy,
    affinity_names_policy,
    normalize_affinity_policy,
    write_affinity_policy_row,
)
from my_claude_code.config.provider_catalog import PROVIDER_CATALOG
from my_claude_code.config.provider_registry import (
    CUSTOM_PROVIDER_ID_PREFIX,
    get_provider_registry,
)

from .admin_custom_routes import _reload_provider_runtime
from .admin_routes import require_loopback_admin
from .affinity_policy_view import cache_affinity_policy_payload
from .dependencies import get_services
from .ports import ApiServices

router = APIRouter()


class CacheAffinityPolicyPayload(BaseModel):
    """One provider's submitted cache-affinity / session policy."""

    provider_id: str
    # Absent fields take their safe default: off, x-affinity, prompt_cache_key,
    # no session header, incoming preservation off.
    mode: str | None = None
    header_name: str | None = None
    body_key: str | None = None
    session_header: str | None = None
    incoming: bool | None = None


def resolve_policy_provider_id(provider_id: str) -> tuple[str, bool]:
    """Return ``(catalogue_id, is_custom)`` or raise 404 for an unknown id."""
    folded = (provider_id or "").strip().lower()
    if not folded:
        raise HTTPException(status_code=422, detail="provider_id is required")
    if folded in PROVIDER_CATALOG:
        return folded, False
    if folded.startswith(CUSTOM_PROVIDER_ID_PREFIX):
        entry = get_provider_registry().get(folded)
        if entry is not None:
            return folded, True
    raise HTTPException(status_code=404, detail=f"Unknown provider: {folded!r}")


def write_affinity_policy(
    *,
    provider_id: str,
    mode: object = None,
    header_name: object = None,
    body_key: object = None,
    session_header: object = None,
    incoming: object = None,
) -> tuple[AffinityPolicy, bool]:
    """Validate and persist one provider's policy; returns ``(policy, custom)``.

    For a custom provider the registry entry's ``cache_affinity`` remains the
    mode authority: its stored row carries only the configured names and the
    optional session header, and the mode is written to the registry entry.
    """
    pid, custom = resolve_policy_provider_id(provider_id)
    try:
        policy = normalize_affinity_policy(
            pid,
            mode=mode,
            header_name=header_name,
            body_key=body_key,
            session_header=session_header,
            incoming=incoming,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if custom:
        registry = get_provider_registry()
        entry = registry.get(pid)
        if entry is not None and entry.cache_affinity != policy.mode:
            try:
                registry.update(pid, cache_affinity=policy.mode)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail="Unknown provider") from exc
    row = affinity_names_policy(policy) if custom else policy
    write_affinity_policy_row(pid, row)
    return policy, custom


@router.post("/admin/api/cache-affinity")
async def save_cache_affinity_policy(
    payload: CacheAffinityPolicyPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
) -> dict[str, Any]:
    """Set or clear one provider's shared cache-affinity / session policy."""
    require_loopback_admin(request)
    policy, custom = await asyncio.to_thread(
        write_affinity_policy,
        provider_id=payload.provider_id,
        mode=payload.mode,
        header_name=payload.header_name,
        body_key=payload.body_key,
        session_header=payload.session_header,
        incoming=payload.incoming,
    )
    folded = payload.provider_id.strip().lower()
    if custom:
        # A custom provider's generation carries its policy (baked into the
        # profile at construction), so a save republishes it; a built-in reads
        # the shared document per request and needs no reload.
        await _reload_provider_runtime(services)
    return {
        "provider_id": folded,
        "cache_affinity_policy": cache_affinity_policy_payload(
            folded,
            custom=custom,
            policy=policy if not custom else None,
        ),
    }


__all__ = [
    "CacheAffinityPolicyPayload",
    "resolve_policy_provider_id",
    "router",
    "write_affinity_policy",
]

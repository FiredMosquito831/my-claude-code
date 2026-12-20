"""The ``cache_affinity_policy`` block each provider card reads (8.89.0).

One builder for both card kinds: built-in cards get the block on their
``provider_status[]`` entry (attached in ``admin_routes``), custom cards on
their ``/admin/api/custom-providers`` entry (``admin_custom_routes``). The
block carries the provider's effective policy, the honest capability state
(supported / unknown_unverified / unsupported / protected), what each served
surface would accept, and -- for a §4.2 protected provider -- a read-only
summary of the dedicated setting that owns its headers and cache affinity.

It reads the shared document and the registry, and never writes either.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from my_claude_code.config.affinity_policy import (
    AFFINITY_DEFAULT_BODY_KEY,
    AFFINITY_DEFAULT_HEADER_NAME,
    AFFINITY_FIELDS,
    AFFINITY_POLICY_MODES,
    AFFINITY_STATUS_LABELS,
    AFFINITY_STATUS_PROTECTED,
    AFFINITY_STATUS_SUPPORTED,
    AFFINITY_STATUS_UNKNOWN,
    AFFINITY_STATUS_UNSUPPORTED,
    DEFAULT_AFFINITY_POLICY_MODE,
    PROTECTED_AFFINITY_PROVIDERS,
    SESSION_HEADER_OWNED_PROVIDERS,
    AffinityPolicy,
    affinity_field_status,
    affinity_mode_label,
    current_affinity_policies,
    provider_affinity_status,
    surface_affinity_fields,
)
from my_claude_code.config.provider_catalog import PROVIDER_CATALOG
from my_claude_code.config.provider_registry import get_provider_registry

from .model_admin import speakable_surfaces

#: What each capability state means on the card, in plain words (IV.16: an
#: unverified support is not an unsupported one, and neither is protected).
STATUS_NOTES: dict[str, str] = {
    AFFINITY_STATUS_SUPPORTED: (
        "Supported: this provider's OpenAI-chat transport sends the fields "
        "below when the mode is not off."
    ),
    AFFINITY_STATUS_UNKNOWN: (
        "Support unverified: the mechanism is wired through this custom "
        "host's OpenAI-chat doors, but whether this gateway uses or rejects "
        "these fields has not been verified."
    ),
    AFFINITY_STATUS_UNSUPPORTED: (
        "Not supported: none of this provider's surfaces accepts these fields."
    ),
    AFFINITY_STATUS_PROTECTED: (
        "Protected: this provider uses its own dedicated affinity / identity "
        "mechanism; the generic fields are never applied to it."
    ),
}


def served_surfaces(
    provider_id: str,
    *,
    custom: bool = False,
    custom_surfaces: Sequence[str] = (),
) -> tuple[str, ...]:
    """The wire surfaces this provider serves, in the page's own spelling.

    A provider whose profile declares none serves Chat Completions alone (the
    default every single-surface profile has always had), which is what the
    capability check must see rather than an empty set.
    """
    if custom:
        named = tuple(
            str(surface).strip()
            for surface in custom_surfaces
            if isinstance(surface, str) and surface.strip()
        )
        return named or ("chat_completions",)
    speakable = speakable_surfaces(provider_id)
    return tuple(surface.value for surface in speakable) or ("chat_completions",)


def _effective_policy(provider_id: str, custom: bool) -> AffinityPolicy:
    """The policy the request path would apply for this provider right now."""
    stored = current_affinity_policies().get(provider_id)
    if custom:
        entry = get_provider_registry().get(provider_id)
        mode = (
            entry.cache_affinity if entry is not None else DEFAULT_AFFINITY_POLICY_MODE
        )
        return AffinityPolicy(
            mode=mode,
            header_name=(
                stored.header_name if stored else AFFINITY_DEFAULT_HEADER_NAME
            ),
            body_key=stored.body_key if stored else AFFINITY_DEFAULT_BODY_KEY,
            session_header=stored.session_header if stored else None,
            incoming=stored.incoming if stored else False,
        )
    if stored is None:
        return AffinityPolicy()
    return stored


def cache_affinity_policy_payload(
    provider_id: str,
    *,
    custom: bool = False,
    custom_surfaces: Sequence[str] = (),
    policy: AffinityPolicy | None = None,
    field_values: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build the ``cache_affinity_policy`` block for one provider card."""
    pid = (provider_id or "").strip().lower()
    surfaces = served_surfaces(pid, custom=custom, custom_surfaces=custom_surfaces)
    effective = policy if policy is not None else _effective_policy(pid, custom)
    if not custom and pid not in PROVIDER_CATALOG:
        status = AFFINITY_STATUS_UNSUPPORTED
    else:
        status = provider_affinity_status(pid, custom=custom, surfaces=surfaces)
    protected = PROTECTED_AFFINITY_PROVIDERS.get(pid)
    session_owned_by = SESSION_HEADER_OWNED_PROVIDERS.get(pid, "")
    editable = status != AFFINITY_STATUS_PROTECTED
    block: dict[str, Any] = {
        "provider_id": pid,
        "status": status,
        "status_label": AFFINITY_STATUS_LABELS[status],
        "note": protected.summary if protected else STATUS_NOTES[status],
        "editable": editable,
        "mode": effective.mode,
        "header_name": effective.header_name,
        "body_key": effective.body_key,
        "session_header": effective.session_header or "",
        "incoming": effective.incoming,
        "protected": protected is not None,
        "defaults": {
            "header_name": AFFINITY_DEFAULT_HEADER_NAME,
            "body_key": AFFINITY_DEFAULT_BODY_KEY,
            "session_header": "",
        },
        "modes": [
            {
                "value": mode,
                "label": affinity_mode_label(
                    mode,
                    header_name=effective.header_name,
                    body_key=effective.body_key,
                ),
            }
            for mode in AFFINITY_POLICY_MODES
        ],
        "surfaces": list(surfaces),
        "surface_fields": {
            surface: sorted(surface_affinity_fields(surface)) for surface in surfaces
        },
        "capabilities": {
            field: affinity_field_status(pid, field, custom=custom, surfaces=surfaces)
            for field in AFFINITY_FIELDS
        },
        "session_header_editable": editable and not session_owned_by,
        "session_header_owned_by": session_owned_by,
    }
    if protected is not None:
        dedicated_value = (
            field_values.get(protected.dedicated_setting)
            if field_values is not None and protected.dedicated_setting
            else None
        )
        block["protected_mechanism"] = {
            "setting": protected.dedicated_setting or "",
            "label": protected.dedicated_label,
            "value": dedicated_value,
            "summary": protected.summary,
        }
    return block


__all__ = [
    "STATUS_NOTES",
    "cache_affinity_policy_payload",
    "served_surfaces",
]

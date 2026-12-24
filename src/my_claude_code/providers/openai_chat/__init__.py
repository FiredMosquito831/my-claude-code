"""OpenAI-compatible provider family."""

from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.model_listing import (
    cached_declared_http_endpoints,
    cached_declared_http_surfaces,
    cached_provider_http_endpoints,
)
from my_claude_code.providers.rate_limit import ProviderRateLimiter

from .base_url import openai_v1_base_url
from .cache_affinity import (
    CACHE_AFFINITY_BODY_KEY,
    CACHE_AFFINITY_HEADER_NAME,
    COMMANDCODE_SESSION_HEADER_NAME,
    CacheAffinitySpec,
    RequestAffinityPolicy,
    ResolvedAffinity,
    SessionIdentitySpec,
    affinity_policy_scope,
    apply_cache_affinity_body,
    apply_session_identity_header,
    cache_affinity_headers,
    cache_affinity_spec_for_mode,
    merged_affinity_headers,
    request_affinity_policy,
    resolve_affinity_digest,
    resolve_affinity_for_surface,
    resolve_affinity_value,
    resolve_incoming_session_id,
    resolve_session_identity_value,
    session_identity_headers,
    valid_incoming_session_value,
)
from .client_identity import ClientIdentity, identity_headers_for_body
from .complaint import (
    complaint_evidence_snippet,
    is_bad_request,
    matched_token,
    sampling_parameter_evidence,
    upstream_complaint,
)
from .declared_surfaces import (
    declared_surfaces,
    default_surface_for,
    profile_with_declared_surfaces,
)
from .extra_body import (
    validate_extra_body_does_not_override_canonical_fields,
    validate_extra_body_does_not_override_reasoning_fields,
)
from .identity_enforcement import free_quota_reset, observe_identity_enforcement
from .learned_dialect import (
    learned_effort_values,
    learned_named_effort_reasoning,
    profile_with_learned_dialect,
)
from .opencode_catalogue import (
    OPENCODE_FREE_TIER_CATALOGUE,
    STAND_IN_INPUT_SCHEMA,
    model_is_zero_cost,
)
from .opencode_identity import (
    OPENCODE_CLIENT_IDENTITY,
    identity_wire_record,
    log_identity,
)
from .profiles import (
    COMMANDCODE_CHAT_PROFILE,
    GENERIC_OPENAI_PROFILE,
    MISTRAL_CHAT_PROFILE,
    MISTRAL_VIBE_CHAT_PROFILE,
    OPENAI_CHAT_PROFILES,
    OPENAI_STANDARD_REASONING,
    OpenAIChatProfile,
    profile_with_cache_affinity,
    surface_profile_for,
)
from .provider import OpenAIAsyncCredentialProvider, OpenAIChatProvider
from .reasoning import (
    NO_REASONING,
    ChatTemplateReasoning,
    NamedEffortReasoning,
    ReasoningObject,
)
from .request_policy import (
    OpenAIChatRequestPolicy,
    build_openai_chat_request_body,
    model_accepts_pdf_for_provider,
)
from .response_surface import (
    CLIENT_FAMILY_ORDER,
    NPM_SURFACES,
    ResolvedSurfaceLadder,
    catalogue_discovered_surfaces,
    catalogue_surface,
    declared_surfaces_for,
    learned_surface_last_confirmed,
    learned_surfaces,
    preferred_surface_refusal_time,
    remember_response_surfaces,
    resolve_response_surface,
    resolve_surface_ladder,
)
from .usage import usage_int


def create_openai_chat_provider(
    provider_id: str,
    config: ProviderConfig,
    rate_limiter: ProviderRateLimiter,
    profile: OpenAIChatProfile | None = None,
) -> OpenAIChatProvider:
    """Construct one profile-driven provider."""
    resolved = profile if profile is not None else OPENAI_CHAT_PROFILES.get(provider_id)
    if resolved is None:
        raise KeyError(f"No declarative OpenAI-chat profile for {provider_id!r}")
    # The constant half of a declared identity, or nothing at all. A
    # profile that declares none passes ``None``, which is byte-for-byte
    # what every profile passed before this seam existed.
    identity = resolved.client_identity
    headers = identity.default_headers() if identity is not None else None
    if headers:
        log_identity(provider_id, headers)
    return OpenAIChatProvider(
        config,
        profile=resolved,
        rate_limiter=rate_limiter,
        default_headers=headers,
        provider_id=provider_id,
    )


__all__ = [
    "CACHE_AFFINITY_BODY_KEY",
    "CACHE_AFFINITY_HEADER_NAME",
    "CLIENT_FAMILY_ORDER",
    "COMMANDCODE_CHAT_PROFILE",
    "COMMANDCODE_SESSION_HEADER_NAME",
    "GENERIC_OPENAI_PROFILE",
    "MISTRAL_CHAT_PROFILE",
    "MISTRAL_VIBE_CHAT_PROFILE",
    "NO_REASONING",
    "NPM_SURFACES",
    "OPENAI_CHAT_PROFILES",
    "OPENAI_STANDARD_REASONING",
    "OPENCODE_CLIENT_IDENTITY",
    "OPENCODE_FREE_TIER_CATALOGUE",
    "STAND_IN_INPUT_SCHEMA",
    "CacheAffinitySpec",
    "ChatTemplateReasoning",
    "ClientIdentity",
    "NamedEffortReasoning",
    "OpenAIAsyncCredentialProvider",
    "OpenAIChatProfile",
    "OpenAIChatProvider",
    "OpenAIChatRequestPolicy",
    "ReasoningObject",
    "RequestAffinityPolicy",
    "ResolvedAffinity",
    "ResolvedSurfaceLadder",
    "SessionIdentitySpec",
    "affinity_policy_scope",
    "apply_cache_affinity_body",
    "apply_session_identity_header",
    "build_openai_chat_request_body",
    "cache_affinity_headers",
    "cache_affinity_spec_for_mode",
    "cached_declared_http_endpoints",
    "cached_declared_http_surfaces",
    "cached_provider_http_endpoints",
    "catalogue_discovered_surfaces",
    "catalogue_surface",
    "complaint_evidence_snippet",
    "create_openai_chat_provider",
    "declared_surfaces",
    "declared_surfaces_for",
    "default_surface_for",
    "free_quota_reset",
    "identity_headers_for_body",
    "identity_wire_record",
    "is_bad_request",
    "learned_effort_values",
    "learned_named_effort_reasoning",
    "learned_surface_last_confirmed",
    "learned_surfaces",
    "matched_token",
    "merged_affinity_headers",
    "model_accepts_pdf_for_provider",
    "model_is_zero_cost",
    "observe_identity_enforcement",
    "openai_v1_base_url",
    "preferred_surface_refusal_time",
    "profile_with_cache_affinity",
    "profile_with_declared_surfaces",
    "profile_with_learned_dialect",
    "remember_response_surfaces",
    "request_affinity_policy",
    "resolve_affinity_digest",
    "resolve_affinity_for_surface",
    "resolve_affinity_value",
    "resolve_incoming_session_id",
    "resolve_response_surface",
    "resolve_session_identity_value",
    "resolve_surface_ladder",
    "sampling_parameter_evidence",
    "session_identity_headers",
    "surface_profile_for",
    "upstream_complaint",
    "usage_int",
    "valid_incoming_session_value",
    "validate_extra_body_does_not_override_canonical_fields",
    "validate_extra_body_does_not_override_reasoning_fields",
]

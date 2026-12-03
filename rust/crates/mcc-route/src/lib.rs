//! Routing, rate-limit classification, IV.8 rotation, prompt caching, reasoning gating,
//! and upstream refusal recovery ladder.

pub mod credential_rotation;
pub mod failure_policy;
pub mod prompt_cache;
pub mod proxy_rotation;
pub mod rate_limit;
pub mod reasoning_gating;
pub mod recovery;
pub mod rotating;
pub mod routing;

pub use credential_rotation::{
    CredentialRotationState, PROVIDER_TUNING, PoolHealthState, PoolSlot, QUOTA_BENCH_REASON,
    RotationEngine, RotationStrategy, RotationTuning,
};
pub use failure_policy::{ExecutionFailure, FailureKind, classify_provider_failure};
pub use prompt_cache::{
    ANTHROPIC_MESSAGES_GATEWAY_LIFETIMES, ANTHROPIC_MESSAGES_LIFETIMES, AUTOMATIC_PROMPT_CACHE,
    CacheLifetime, GLOBAL_PROMPT_CACHE_TTL_ENV, MODEL_OVERRIDE_SOURCE, OPENAI_RETENTION_LIFETIMES,
    OPENROUTER_ANTHROPIC_LIFETIMES, PROVIDER_OVERRIDE_SOURCE, PromptCacheAsk,
    PromptCacheLifetimeChoice, PromptCacheLifetimeFamily, apply_anthropic_prompt_cache_lifetime,
    apply_chat_prompt_cache_lifetime, apply_gemini_prompt_cache_lifetime,
    apply_responses_prompt_cache_lifetime, chat_prompt_cache_family_for,
    choose_prompt_cache_lifetime, gemini_prompt_cache_family_for,
    is_anthropic_messages_gateway_provider, messages_prompt_cache_family_for,
    prompt_cache_family_for, prompt_cache_family_for_surface, prompt_cache_gateway_family,
    resolve_gemini_prompt_cache, resolve_prompt_cache_ask, resolve_prompt_cache_ask_with_source,
    resolve_responses_prompt_cache, responses_prompt_cache_family_for,
};
pub use proxy_rotation::{
    ExitMemory, InterceptionLedger, PROXY_TUNING, ProxyCandidate, ProxyHealthLedger,
    ProxyRotationState, ReachabilityLedger,
};
pub use rate_limit::{
    RateLimitCooldown, parse_rate_limit_duration, retry_after_from_body, retry_after_from_headers,
};
pub use reasoning_gating::{
    OutputTokenLimits, ReasoningControl, ReasoningDialect, ReasoningEffort, ReasoningPolicy,
    adapt_reasoning_policy, reconcile_reasoning_budget, resolve_max_output_tokens,
};
pub use recovery::{
    ALLOWED_FACT_KINDS, ALLOWED_FACT_SOURCES, ClassificationOutcome, FactTtlOverrides,
    INFERRED_FACT_TTL_SECONDS, LEARNED_FACTS_DOCUMENT_VERSION, PROVIDER_WIDE_MODEL_ID,
    RecoveryActionPlan, RecoveryContext, RecoveryFact, STATED_FACT_TTL_SECONDS,
    WITHHELD_FACT_TTL_SECONDS, apply_anthropic_structured_output_fallback,
    apply_chat_structured_output_fallback, apply_manual_thinking_fallback,
    classify_recovery_complaint, fact_ttl_seconds, fact_ttl_seconds_with_overrides,
    prune_echoed_request, render_response_format_instruction, superseded_kinds,
};
pub use rotating::{AttemptSelection, RotatingAttemptPlanner};
pub use routing::{
    DecodedGatewayModelId, LazyRouteChain, ParsedTierRef, RouteCandidate, RoutePlan, RouteRequest,
    decode_gateway_model_id, normalize_tier_key, parse_model_ref_chain, parse_model_ref_list,
    parse_tier_ref, resolve_route_plan, resolve_route_plan_with_harness,
};

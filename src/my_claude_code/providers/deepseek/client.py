"""DeepSeek provider implementation (OpenAI-compatible Chat Completions)."""

from typing import Any, ClassVar

from loguru import logger

from my_claude_code.core.anthropic.models import MessagesRequest
from my_claude_code.core.reasoning import (
    DEFAULT_REASONING_POLICY,
    ReasoningDialect,
    ReasoningEffort,
    ReasoningPolicy,
    narrow_dialect_by_rejections,
)
from my_claude_code.core.reported_cost import record_reported_usage
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.openai_chat import (
    NO_REASONING,
    OpenAIChatProfile,
    OpenAIChatProvider,
    ResolvedAffinity,
    apply_cache_affinity_body,
    model_accepts_pdf_for_provider,
    usage_int,
)
from my_claude_code.providers.rate_limit import ProviderRateLimiter

from .compat import DEEPSEEK_REQUEST_POLICY, build_deepseek_request_body
from .tool_choice import (
    clone_body_with_required_tool_choice,
    is_deepseek_tool_choice_rejection,
)

_PROFILE = OpenAIChatProfile(
    DEEPSEEK_REQUEST_POLICY,
    # 2026-08-29 audit: this ``NO_REASONING`` is deliberate and is *not* the
    # "profile says nothing, so nothing is sent" defect it resembles.
    # ``DeepSeekProvider`` overrides ``_build_request_body`` and never routes
    # through ``OpenAIChatProfile.request_postprocessors``, so this encoder is
    # never consulted at all; DeepSeek's reasoning is encoded by
    # ``_apply_deepseek_chat_extras`` in ``.compat``, which owns the wire shape
    # together with the tool-follow-up rules that have to disable thinking.
    # Putting an encoder here would be dead configuration that reads as live.
    # PR F gave every profile-driven host the OpenAI standard dialect; this
    # one is excluded because the profile encoder is not the wire, and its
    # real dialect is declared alongside.
    NO_REASONING,
)


DEEPSEEK_REASONING_DIALECT = ReasoningDialect(
    effort_values=frozenset(ReasoningEffort),
    toggle=True,
    off=True,
    effort_field="reasoning_effort",
    toggle_field="thinking.type",
)
"""DeepSeek's own enum is FCC's ladder, value for value.

It named it itself when rejecting an invalid one: ``none``, ``minimal``,
``low``, ``medium``, ``high``, ``xhigh``, ``max`` -- so the whole
vocabulary is expressible, and ``thinking.type`` carries on/off beside
it. DeepSeek overrides ``_build_request_body`` and never consults the
profile encoder, so this cannot be read off the profile.
"""


class DeepSeekProvider(OpenAIChatProvider):
    """DeepSeek using ``https://api.deepseek.com`` Chat Completions."""

    _supports_observed_reasoning_replay: ClassVar[bool] = False

    def reasoning_dialect(self, model_id: str) -> ReasoningDialect:
        """See :data:`DEEPSEEK_REASONING_DIALECT`, minus what this host refused."""
        rejections = self._recovery_memory.rejections_for(model_id) or {}
        value_rejections = self._recovery_memory.rejected_values_for(model_id)
        if not rejections and not value_rejections:
            return DEEPSEEK_REASONING_DIALECT
        return narrow_dialect_by_rejections(
            DEEPSEEK_REASONING_DIALECT, rejections, value_rejections
        )

    def __init__(self, config: ProviderConfig, *, rate_limiter: ProviderRateLimiter):
        super().__init__(
            config,
            profile=_PROFILE,
            rate_limiter=rate_limiter,
            provider_id="deepseek",
        )

    def _build_request_body(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
        wire_notes: dict[str, Any] | None = None,
        affinity: ResolvedAffinity | None = None,
    ) -> dict:
        # ``wire_notes`` is accepted and ignored: DeepSeek's build records
        # nothing about its body. The keyword is here so the runner can hand
        # every provider the same mapping without a special case.
        del wire_notes
        body = build_deepseek_request_body(
            request,
            reasoning=reasoning,
            provider_id=self._provider_id,
            accepts_documents=model_accepts_pdf_for_provider(
                self._provider_id, request.model
            ),
            suppress_structured_output=self._recovery_memory.structured_output_refused(
                request.model
            ),
        )
        # The shared per-provider cache-affinity policy (8.89.0), never
        # applied to a §4.2 protected provider: DeepSeek's own body builder
        # leaves the configured key to the one applier.
        apply_cache_affinity_body(
            body,
            request,
            self._resolved_chat_affinity(affinity).cache_affinity,
            unsupported_body_keys=self.effective_request_policy_for(
                request.model, self._profile.request_policy
            ).unsupported_body_keys,
        )
        return body

    def _get_retry_request_body(self, error: Exception, body: dict) -> dict | None:
        """Retry once with a forced named tool_choice downgraded to "required".

        DeepSeek's request-level retry hook is called at most once per
        request (``used_retry_kinds`` in ``OpenAIChatProvider._create_stream``
        gates the "provider_specific" retry kind), so a second rejection of
        "required" itself is not recovered -- it propagates as a failure.
        """
        if not is_deepseek_tool_choice_rejection(error):
            return None
        retry_body = clone_body_with_required_tool_choice(body)
        if retry_body is None:
            return None
        logger.warning(
            "DEEPSEEK_STREAM: retrying with tool_choice downgraded to 'required' "
            "after upstream rejection of forced named tool_choice"
        )
        return retry_body

    def _anthropic_usage_fields(self, usage_info: Any) -> dict[str, int]:
        """Map DeepSeek's hit/miss split onto Anthropic's cache fields.

        ``prompt_cache_hit_tokens`` + ``prompt_cache_miss_tokens`` make up
        ``prompt_tokens``. Reporting the hit count is enough: the streaming
        path subtracts it from ``prompt_tokens`` to get Anthropic's
        ``input_tokens``, which lands exactly on the miss count. Reporting the
        misses again as cache *creation* would count that same slice twice --
        a miss is a token the cache did not serve, not a token written at a
        premium, which is what Anthropic's field means.
        """
        # The base implementation is not called -- DeepSeek's cache split has
        # nothing to do with ``prompt_tokens_details`` -- so the reported-cost
        # read it performs has to happen here too, or this one provider would
        # be the only host whose ``usage.cost`` was silently dropped.
        record_reported_usage(usage_info)
        cache_hit_tokens = usage_int(usage_info, "prompt_cache_hit_tokens")
        if cache_hit_tokens is None:
            return {}
        return {"cache_read_input_tokens": cache_hit_tokens}

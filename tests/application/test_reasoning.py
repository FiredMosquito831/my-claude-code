import pytest

from my_claude_code.application.reasoning import (
    client_reasoning_policy,
    reasoning_policy_origin,
    resolve_reasoning_policy,
)
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.core.anthropic.models import MessagesRequest
from my_claude_code.core.reasoning import (
    ReasoningAdaptation,
    ReasoningAdaptationKind,
    ReasoningControl,
    ReasoningEffort,
    ReasoningPolicy,
    ReasoningPolicyOrigin,
    combine_reasoning_adaptations,
)


def _request(**overrides) -> MessagesRequest:
    payload = {
        "model": "provider/model",
        "messages": [{"role": "user", "content": "hello"}],
    }
    payload.update(overrides)
    return MessagesRequest.model_validate(payload)


def test_client_without_reasoning_control_uses_provider_default() -> None:
    assert client_reasoning_policy(_request()) == ReasoningPolicy.provider_default()


def test_client_thinking_adaptive_preserves_adaptive_control_without_effort() -> None:
    """8.38.1 (PR4 / T2-Q1 Option A): client ``thinking: {"type": "adaptive"}`` resolves to ``ReasoningControl.ADAPTIVE``."""
    policy = client_reasoning_policy(_request(thinking={"type": "adaptive"}))

    assert policy == ReasoningPolicy.adaptive()
    assert policy.control is ReasoningControl.ADAPTIVE
    assert policy.effort is None
    assert policy.budget_tokens is None
    assert policy.requests_reasoning is False


def test_client_thinking_adaptive_with_output_config_effort_preserves_both() -> None:
    """8.38.1 (PR4 / T2-Q1 Option A): ``thinking: {"type": "adaptive"}`` + ``output_config.effort`` preserves ``ADAPTIVE(effort=...)``."""
    policy = client_reasoning_policy(
        _request(
            thinking={"type": "adaptive"},
            output_config={"effort": "high"},
        )
    )

    assert policy == ReasoningPolicy.adaptive(effort=ReasoningEffort.HIGH)
    assert policy.control is ReasoningControl.ADAPTIVE
    assert policy.effort is ReasoningEffort.HIGH
    assert policy.budget_tokens is None
    assert policy.numeric_budget_tokens == 2048


def test_client_thinking_adaptive_with_explicit_budget_tokens_stays_on() -> None:
    """8.38.1 (PR4 / T2-Q1 Option A): ``thinking: {"type": "adaptive", "budget_tokens": 4096}`` stays ``ON(budget_tokens=4096)``."""
    policy = client_reasoning_policy(
        _request(
            thinking={"type": "adaptive", "budget_tokens": 4096},
            output_config={"effort": "low"},
        )
    )

    assert policy == ReasoningPolicy.on(
        effort=ReasoningEffort.LOW,
        budget_tokens=4096,
    )
    assert policy.control is ReasoningControl.ON
    assert policy.budget_tokens == 4096


def test_client_reasoning_preserves_effort_and_exact_budget() -> None:
    policy = client_reasoning_policy(
        _request(
            thinking={"type": "enabled", "budget_tokens": 4096},
            output_config={"effort": "xhigh"},
        )
    )

    assert policy == ReasoningPolicy.on(
        effort=ReasoningEffort.XHIGH,
        budget_tokens=4096,
    )


def test_named_effort_preserves_intent_without_exact_client_budget() -> None:
    policy = client_reasoning_policy(_request(output_config={"effort": "high"}))

    assert policy == ReasoningPolicy(
        control=ReasoningControl.DEFAULT,
        effort=ReasoningEffort.HIGH,
    )
    assert policy.budget_tokens is None
    assert policy.requests_reasoning is True


def test_invalid_budget_does_not_implicitly_enable_reasoning() -> None:
    policy = client_reasoning_policy(_request(thinking={"budget_tokens": 0}))

    assert policy == ReasoningPolicy.provider_default()


@pytest.mark.parametrize(
    "messages_request",
    [
        _request(thinking={"type": "disabled"}),
        _request(output_config={"effort": "none"}),
    ],
)
def test_client_disable_is_explicit(messages_request: MessagesRequest) -> None:
    policy = client_reasoning_policy(messages_request)

    assert policy.control is ReasoningControl.OFF
    assert policy.output_enabled is False
    assert policy.requests_reasoning is False


def test_disabled_thinking_preserves_independent_effort_intent() -> None:
    policy = client_reasoning_policy(
        _request(
            thinking={"type": "disabled"},
            output_config={"effort": "medium"},
        )
    )

    assert policy == ReasoningPolicy(
        control=ReasoningControl.OFF,
        effort=ReasoningEffort.MEDIUM,
    )
    assert policy.requests_reasoning is False


def test_fixed_route_effort_overrides_client_disable() -> None:
    policy = resolve_reasoning_policy(
        _request(thinking={"type": "disabled"}),
        ReasoningPreference.MAX,
    )

    assert policy == ReasoningPolicy.on(effort=ReasoningEffort.MAX)


def test_fixed_off_overrides_client_enable() -> None:
    policy = resolve_reasoning_policy(
        _request(thinking={"type": "enabled", "budget_tokens": 1024}),
        ReasoningPreference.OFF,
    )

    assert policy == ReasoningPolicy.off()


def test_client_preference_preserves_client_policy() -> None:
    request = _request(output_config={"effort": "low"})

    assert resolve_reasoning_policy(
        request, ReasoningPreference.CLIENT
    ) == client_reasoning_policy(request)


def test_unresolved_inherit_is_rejected() -> None:
    with pytest.raises(ValueError, match="must be resolved"):
        resolve_reasoning_policy(_request(), ReasoningPreference.INHERIT)


@pytest.mark.parametrize("budget", [0, -1, True])
def test_reasoning_budget_requires_a_positive_integer(budget: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        ReasoningPolicy.on(budget_tokens=budget)


def test_reasoning_budget_requires_explicit_on_control() -> None:
    with pytest.raises(ValueError, match="control to be on"):
        ReasoningPolicy(budget_tokens=100)


@pytest.mark.parametrize(
    ("effort", "expected"),
    (
        (ReasoningEffort.MINIMAL, 1_024),
        (ReasoningEffort.LOW, 1_024),
        (ReasoningEffort.MEDIUM, 1_024),
        (ReasoningEffort.HIGH, 2_048),
        (ReasoningEffort.XHIGH, 4_096),
        (ReasoningEffort.MAX, 8_192),
    ),
)
def test_reasoning_effort_has_one_fcc_numeric_budget(
    effort: ReasoningEffort, expected: int
) -> None:
    assert ReasoningPolicy.on(effort=effort).numeric_budget_tokens == expected


def test_exact_reasoning_budget_takes_precedence_over_effort_mapping() -> None:
    policy = ReasoningPolicy.on(
        effort=ReasoningEffort.XHIGH,
        budget_tokens=777,
    )

    assert policy.numeric_budget_tokens == 777


@pytest.mark.parametrize(
    "policy",
    (
        ReasoningPolicy.provider_default(),
        ReasoningPolicy.off(),
        ReasoningPolicy.on(),
    ),
)
def test_reasoning_without_numeric_intensity_has_no_budget(
    policy: ReasoningPolicy,
) -> None:
    assert policy.numeric_budget_tokens is None


# ---------------------------------------------------------------------------
# The severity order two adaptations of one request are collapsed by
# ---------------------------------------------------------------------------


def test_nothing_sent_outranks_dropped_and_is_outranked_by_suppressed() -> None:
    """``NOTHING_SENT`` sits between ``DROPPED`` and ``SUPPRESSED``, on purpose.

    The three describe increasingly large departures from what was asked for.
    ``DROPPED`` still put a reasoning key on the wire -- the level was
    discarded but thinking was switched on through a field the host does have.
    ``NOTHING_SENT`` put nothing there at all, so the model's own default
    decides. ``SUPPRESSED`` is the host refusing the field outright, which is
    the one an operator most needs to see.

    Pinned behaviourally rather than against the severity table itself,
    because the table is only ever read through this collapse: an entry
    reordered by a later edit shows up here as the wrong verdict on a request,
    which is what the dashboard would actually display.
    """

    dropped = ReasoningAdaptation(ReasoningAdaptationKind.DROPPED, "level dropped")
    nothing = ReasoningAdaptation(ReasoningAdaptationKind.NOTHING_SENT, "nothing sent")
    suppressed = ReasoningAdaptation(
        ReasoningAdaptationKind.SUPPRESSED, "host refused it"
    )

    assert (
        combine_reasoning_adaptations(dropped, nothing).kind
        is ReasoningAdaptationKind.NOTHING_SENT
    )
    assert (
        combine_reasoning_adaptations(nothing, suppressed).kind
        is ReasoningAdaptationKind.SUPPRESSED
    )
    # Severity, not order of arrival: the same pair the other way round.
    assert (
        combine_reasoning_adaptations(nothing, dropped).kind
        is ReasoningAdaptationKind.NOTHING_SENT
    )
    assert (
        combine_reasoning_adaptations(suppressed, nothing).kind
        is ReasoningAdaptationKind.SUPPRESSED
    )


def test_combining_a_clamp_and_a_nothing_sent_reports_nothing_sent() -> None:
    """One request, two adaptations, one column to report them in.

    Gating can clamp an effort at routing time and the encoder can then find
    it has no field to write it into. The request log holds a single verdict,
    and reporting the clamp would say a value went out that never did -- while
    every message is still kept, because the clamp is how the operator
    understands what was being attempted.
    """

    combined = combine_reasoning_adaptations(
        ReasoningAdaptation(ReasoningAdaptationKind.CLAMPED, "clamped to high."),
        ReasoningAdaptation(
            ReasoningAdaptationKind.NOTHING_SENT, "no reasoning field on this host."
        ),
    )

    assert combined.kind is ReasoningAdaptationKind.NOTHING_SENT
    assert combined.message == "clamped to high. no reasoning field on this host."


# ---------------------------------------------------------------------------
# Side-car provenance (PKG-2c)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("preference", "policy", "override_scope", "expected"),
    [
        (
            ReasoningPreference.MAX,
            ReasoningPolicy.on(effort=ReasoningEffort.MAX),
            "model",
            ReasoningPolicyOrigin.MODEL_OVERRIDE,
        ),
        (
            ReasoningPreference.OFF,
            ReasoningPolicy.off(),
            "model",
            ReasoningPolicyOrigin.MODEL_OVERRIDE,
        ),
        (
            ReasoningPreference.CLIENT,
            ReasoningPolicy(
                control=ReasoningControl.DEFAULT, effort=ReasoningEffort.LOW
            ),
            "model",
            ReasoningPolicyOrigin.CLIENT_REQUEST,
        ),
        (
            ReasoningPreference.CLIENT,
            ReasoningPolicy.off(),
            "model",
            ReasoningPolicyOrigin.CLIENT_REQUEST,
        ),
        (
            ReasoningPreference.CLIENT,
            ReasoningPolicy.provider_default(),
            "model",
            ReasoningPolicyOrigin.PROVIDER_DEFAULT,
        ),
        (
            ReasoningPreference.HIGH,
            ReasoningPolicy.on(effort=ReasoningEffort.HIGH),
            "provider",
            ReasoningPolicyOrigin.PROVIDER_OVERRIDE,
        ),
        (
            ReasoningPreference.CLIENT,
            ReasoningPolicy(
                control=ReasoningControl.DEFAULT, effort=ReasoningEffort.LOW
            ),
            "provider",
            ReasoningPolicyOrigin.CLIENT_REQUEST,
        ),
        (
            ReasoningPreference.CLIENT,
            ReasoningPolicy.provider_default(),
            "provider",
            ReasoningPolicyOrigin.PROVIDER_DEFAULT,
        ),
        (
            ReasoningPreference.MAX,
            ReasoningPolicy.on(effort=ReasoningEffort.MAX),
            None,
            ReasoningPolicyOrigin.ENV_OVERRIDE,
        ),
        (
            ReasoningPreference.ADAPTIVE,
            ReasoningPolicy.adaptive(),
            None,
            ReasoningPolicyOrigin.ENV_OVERRIDE,
        ),
        (
            ReasoningPreference.CLIENT,
            ReasoningPolicy(
                control=ReasoningControl.DEFAULT, effort=ReasoningEffort.HIGH
            ),
            None,
            ReasoningPolicyOrigin.CLIENT_REQUEST,
        ),
        (
            ReasoningPreference.CLIENT,
            ReasoningPolicy.provider_default(),
            None,
            ReasoningPolicyOrigin.PROVIDER_DEFAULT,
        ),
    ],
)
def test_reasoning_policy_origin_matches_precedence_and_client_semantics(
    preference: ReasoningPreference,
    policy: ReasoningPolicy,
    override_scope: str | None,
    expected: ReasoningPolicyOrigin,
) -> None:
    assert (
        reasoning_policy_origin(preference, policy, override_scope=override_scope)
        is expected
    )


def test_reasoning_policy_origin_rejects_unresolved_inherit() -> None:
    with pytest.raises(ValueError, match="must be resolved"):
        reasoning_policy_origin(
            ReasoningPreference.INHERIT,
            ReasoningPolicy.provider_default(),
        )


def test_reasoning_policy_repr_and_equality_stay_unchanged() -> None:
    policy = ReasoningPolicy.provider_default()
    assert repr(policy) == (
        "ReasoningPolicy(control=<ReasoningControl.DEFAULT: 'default'>, "
        "effort=None, budget_tokens=None, effort_budget_tokens=None)"
    )

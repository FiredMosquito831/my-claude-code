"""Shared defaults used by config models and provider adapters."""

# HTTP client connect timeout (seconds). Keep aligned with README.md and .env.example.
# 60s, not 10s: a cold TLS handshake to a provider that has not been called for
# a while regularly needs more than ten seconds, and a connect that times out
# spends a chain slot on a provider that was merely asleep.
HTTP_CONNECT_TIMEOUT_DEFAULT = 60.0

# Anthropic Messages API default when the client omits max_tokens, and nothing
# published a real per-model limit for the routed model. It is the last-resort
# per-profile default only: whenever a capability source knows what the model
# can actually emit, that number governs instead (WORKING-NOTES 54).
ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS = 81920

# Output-token budget for one request. Separate decisions, separate names --
# fusing them into one expression is how a fallback silently becomes a cap.
#
# 1. What to send when *no* source knows the model's output limit. A fallback,
#    never a limit: it supplies a value the client did not give, and it must
#    never reduce a value the client did give, because a guess has no standing
#    to override an explicit request.
MAX_OUTPUT_TOKENS_UNKNOWN_DEFAULT = 32768
# 2. The operator's absolute head on one answer, applied uniformly whether the
#    request reasons or not. 131,072 is the largest allowance any route on a
#    real install has needed and the number a thinking turn is widened *to*
#    rather than *past* (see application/output_tokens.py). It ships set
#    because the reasoning widening asks for the model's maximum: without a
#    head, one thinking turn on a 262,144-output model reserves 262,144 tokens
#    against a TPM limiter that pre-reserves max_tokens, and 429s a request
#    that would have been served.
#
#    It is still not a per-model opinion. A model that publishes less gets
#    less; the ceiling never raises anything. Set MAX_OUTPUT_TOKENS_CEILING=0
#    to lift it entirely and let every model's own published limit stand
#    (WORKING-NOTES 54).
MAX_OUTPUT_TOKENS_CEILING: int | None = 131072
# 3. Tokens held back from the context window when bounding output by the
#    remaining context. 1,117 of 7,440 models.dev entries report
#    ``limit.output == limit.context``, so on those the full output leaves no
#    room for the prompt. The margin absorbs the gap between FCC's own token
#    count and the upstream tokenizer plus whatever chat template the provider
#    wraps around the messages; 1,024 is small against any real context window
#    (the smallest in the catalogue is 4,096) and large enough to cover both.
MAX_OUTPUT_TOKENS_CONTEXT_MARGIN = 1024
# 4. The smallest budget that bounding by context is allowed to produce. The
#    headroom subtraction above is bounded below by 1, not by anything useful:
#    a catalogue ``context_length`` that is wrong or simply small against a
#    large prompt can leave a headroom of 3, and a request carrying
#    ``max_tokens: 3`` succeeds and returns a one-token answer. That reads as
#    "the model had nothing to say" when it is really "the configuration is
#    wrong", which is strictly worse than failing. Below this floor the request
#    is left unmodified so the provider reports the real context error, exactly
#    as the ``headroom <= 0`` case already does.
#
#    4,096 because it has to clear two bars at once. Large enough to be worth
#    sending: it is the entire output limit many catalogue entries publish, and
#    it is the smallest context window in the catalogue, so a model given 4,096
#    output tokens is being asked for no less than a real small model can do --
#    a tool call plus a genuine answer fits. Small enough not to reject workable
#    requests: it is a quarter of REASONING_ANSWER_FLOOR_MAX (16,384), which is
#    the *most* the reasoning split ever holds back for the visible answer and
#    is applied as ``min(that, output // 2)``. Setting the floor at or near
#    16,384 would reject prompts the reasoning path itself is content to run at
#    2,048 answer tokens. A quarter leaves the split its full working range and
#    still refuses the arbitrarily small budgets this floor exists to stop.
MAX_OUTPUT_TOKENS_CONTEXT_FLOOR = 4096
# 5. The smallest allowance one request may be sent with. The three clamps
#    above can only lower or supply; nothing raised a small ask to a workable
#    size, so a client that hardcoded ``max_tokens: 512`` got 512 tokens from a
#    model that can emit 131,072 and a truncated answer to show for it.
#
#    It raises, and it raises exactly once, *before* the context-headroom bound
#    so it can never re-inflate a budget the remaining context cannot hold. It
#    is bounded by the routed model's own published limit wherever one is
#    known: an unconditional floor above what a 16,384-output model can emit
#    (nvidia_nim/minimaxai/minimax-m3 is one, and live) would be a guaranteed
#    upstream 400, which is the exact defect application/output_tokens.py
#    exists to prevent. It also stands down on an explicit ``max_tokens: 0``
#    and wherever MAX_OUTPUT_TOKENS_UNKNOWN_DEFAULT=0 asked for no max_tokens
#    at all -- both are statements, not omissions.
#
#    8,192 because it is the smallest allowance that fits a real tool call plus
#    a genuine answer, it is at or below every published output limit in the
#    catalogue (the smallest is 4,096, and there the model's own limit wins),
#    and it is half of the smallest limit any model this project routes to in
#    anger publishes. Set MAX_OUTPUT_TOKENS_FLOOR=0 to apply no minimum at all
#    and restore the pre-6.47.0 behaviour.
MAX_OUTPUT_TOKENS_FLOOR: int | None = 8192

# Upper bound on the slice of the output allowance held back for the visible
# answer when thinking is enabled. Thinking tokens and answer tokens come out of
# the same ``max_tokens``; nothing reconciled them before, so a budget could
# consume the entire allowance and leave the model no room to reply.
#
# The floor actually applied is ``min(REASONING_ANSWER_FLOOR_MAX,
# effective_output // 2)`` -- proportional on purpose. A flat 16,384 on a
# 16,384-output model (nvidia_nim/minimaxai/minimax-m3) would leave a thinking
# budget of zero and silently disable reasoning; the halving gives a large
# reserve on a large model and an even split on a small one.
REASONING_ANSWER_FLOOR_MAX = 16384

# Share of the effective output allowance one named reasoning effort may spend
# on thinking, in ReasoningEffort declaration order: minimal, low, medium,
# high, xhigh, max. Comma-separated because it is one ladder, not six knobs --
# the same shape CREDENTIAL_LOCKOUT_TIERS uses, and the shape that makes an
# out-of-order set visible at a glance.
#
# These are the published industry ratios rather than FCC inventions; see the
# citation in application/reasoning_budget.py, which is where they are read.
REASONING_EFFORT_BUDGET_RATIOS_DEFAULT = "0.10,0.20,0.50,0.80,0.95,0.95"

# Non-secret marker stored in Settings when FCC owns renewable ChatGPT credentials.
CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE = "fcc-managed-oauth"

# Whether ChatGPT OAuth / ``openai`` alias inference requests use
# per-conversation cache affinity and sticky turn-state headers (8.28.0;
# default ``True`` since 8.36.0).
#
# When ``False``, preserves v8.27.0 outbound headers and bodies byte for byte
# (provider-wide ``session-id``, ``prompt_cache_key`` omitted, no
# ``thread-id`` / ``x-client-request-id`` / ``x-codex-turn-state``). When
# ``True`` (default), derives per-conversation ``session-id``, ``thread-id``,
# ``x-client-request-id``, and ``prompt_cache_key`` (<= 64 chars) from root
# session headers, metadata, or opening turns, and echoes ``x-codex-turn-state``
# per ``(base_url, account, conversation)`` with a 2-hour TTL.
CHATGPT_OAUTH_SESSION_AFFINITY_DEFAULT = True

# Opt-in service tier for ChatGPT OAuth / ``openai`` requests (8.42.0).
# ``None`` (default) emits no ``service_tier`` field so wire payloads remain
# byte-identical to prior releases; ``"priority"`` (with ``"fast"`` normalized
# to ``"priority"``) requests priority processing when the caller omitted one.
CHATGPT_OAUTH_SERVICE_TIER_DEFAULT: str | None = None
CHATGPT_OAUTH_SERVICE_TIER_VALUES: tuple[str, ...] = ("priority",)
CHATGPT_OAUTH_SERVICE_TIER_ALIASES: dict[str, str] = {"fast": "priority"}

# Whether built-in Mistral Studio (``mistral``) and Mistral Vibe
# (``mistral_vibe``) requests on ``api.mistral.ai`` send an opaque,
# restart-stable root-session digest in body ``prompt_cache_key`` and header
# ``x-affinity`` (8.29.0, M-Q1/M-Q9). ``mistral_codestral`` stays OFF per M-Q2.
#
# ``False`` by default per IV.7 / M-Q1 / M-Q9 (no Mistral API key was
# present on this machine to run the bounded schema check before shipping, so
# default-OFF preserves 100% byte-identical v8.28.0 wire bytes until opted in);
# hot-toggleable without restart.
MISTRAL_PROMPT_CACHE_AFFINITY_DEFAULT = False

# Whether built-in Command Code requests carry a per-conversation session id
# in the ``CommandCode-Session-Id`` header on all three Provider API doors
# (Chat Completions, Responses, Messages) (8.88.0, PR-0 of the 2026-12-19
# cache/session affinity decisions, Q7).
#
# The vendor documents the header as required on ``/v1/chat/completions``,
# ``/v1/responses`` and ``/v1/messages`` -- 1-256 printable ASCII, one stable
# value per conversation -- and from 2026-12-23 00:00 UTC a GOAT/Pro/Max
# request without one is answered ``400 session_id_required`` (not charged).
# That is why this is the one default-ON outbound wire change: ``True`` sends
# the existing restart-stable ``mcc-aff-...`` digest (or a valid inbound
# ``CommandCode-Session-Id`` the client already sent) on every CommandCode
# request; ``False`` keeps v8.87.3 wire bytes exactly, with no such header.
# Hot-toggleable without restart.
COMMANDCODE_SESSION_IDENTITY_DEFAULT = True

# Which client identity built-in ``mistral_vibe`` presents to Mistral (8.85.0).
#
# ``off`` is the default, so every outbound byte for ``mistral`` and
# ``mistral_vibe`` stays exactly what 8.84.1 sent until an operator opts in
# (IV.7; the 2026-12-04 decisions block, decision 1). ``vibe`` claims the Vibe
# CLI -- the user-agent and the ``metadata.call_source`` the user's own field
# test associates with the Vibe pool -- and is what an operator who turns the
# claim on gets first. ``mcc`` keeps the same request shape and the same
# ``x-affinity`` but names this program and this version, so nothing it sends
# is a false statement about which program is calling.
#
# The words live here because ``config`` is a LEAF: ``config/settings.py`` needs
# the default and may import nothing first-party, and the provider layer that
# reads the value imports both.
MISTRAL_VIBE_CLIENT_IDENTITY_DEFAULT = "off"
MISTRAL_VIBE_CLIENT_IDENTITY_MODES: tuple[str, ...] = ("off", "vibe", "mcc")

# The Vibe release named when the operator pins none and the package index has
# not answered yet: the release the investigation read on 2026-12-03
# (``github.com/mistralai/mistral-vibe`` tag ``v3.2.1``). An invented version
# would be both a false claim and a fingerprint of its own, so the fallback is
# a release that exists and is overridable.
MISTRAL_VIBE_CLIENT_VERSION_FALLBACK = "3.2.1"

# What happens to a client's own Chat Completions ``metadata`` while the Vibe
# claim is on (8.85.0). ``merge`` -- the default -- keeps the client's keys and
# lets the claim win on a conflict, so a client cannot erase ``call_source``
# and drop the request back onto the raw API allowance mid-conversation.
# ``block`` drops the client's block; ``replace`` lets it win whole.
MISTRAL_VIBE_METADATA_POLICY_DEFAULT = "merge"
MISTRAL_VIBE_METADATA_POLICIES: tuple[str, ...] = ("merge", "block", "replace")

# Which Mistral host the built-in ``mistral_vibe`` card dials when its Base URL
# is empty (8.85.0). ``auto`` and ``global`` are the global host; the regional
# hosts are the ones Mistral publishes, unchanged from 8.31.0, and the mapping
# from a region name to a host is declared on the provider descriptor
# (``MISTRAL_VIBE_REGIONAL_BASES``). An explicit ``MISTRAL_VIBE_BASE_URL``
# always wins: an endpoint an operator typed is a statement about where their
# account is, and no default may overrule it.
MISTRAL_VIBE_REGION_DEFAULT = "auto"

# Non-secret marker stored in Settings when FCC owns a renewable Claude
# subscription OAuth credential (imported from Claude Code, or from signing in
# directly). See docs/ANTHROPIC-SUBSCRIPTION.md.
ANTHROPIC_OAUTH_MANAGED_CREDENTIAL_REFERENCE = "fcc-managed-anthropic-oauth"

# Non-secret marker stored in Settings when MCC owns a renewable Google
# Antigravity OAuth credential. The card reads "Not signed in" until this or a
# raw token is present; the store itself
# (``config/paths.antigravity_oauth_store_path``) is where the credential lives.
ANTIGRAVITY_OAUTH_MANAGED_CREDENTIAL_REFERENCE = "fcc-managed-antigravity-oauth"

# Which client Antigravity requests claim to be, and which declared identity
# profile is used. Mirrored here because ``config`` is a LEAF and may not import
# a provider package; ``tests/providers/test_antigravity_oauth.py`` pins the two
# spellings equal.
ANTIGRAVITY_CLIENT_IDENTITY_DEFAULT = "antigravity"
ANTIGRAVITY_CLIENT_PROFILE_DEFAULT = "cli"

# Fallback timing. These live here rather than beside the executor because
# Settings needs them and the application layer already reads Settings.
#
# All five deadline defaults are 0 -- no limit -- since 6.16.0. The measured
# numbers they used to ship as (180s first token, 600s budget, 180s floor,
# 180s stall, 450s thinking; first-token latency 4.5s at p50 and 181.7s at
# p99.9 over a 51,000-request log) were right for the traffic they were
# measured on and wrong for a model that legitimately thinks for half an hour:
# a deadline that ends real work is a worse failure than a stall that has to
# be noticed. MCC is configured by the operator who runs it, so the shipped
# value is the one that decides nothing and the operator sets the one that
# does. The consequence, stated plainly here and in every doc: with these
# zeros MCC never ends a silent or stalled upstream on its own, and the
# fallback chain moves only on an error the provider actually returns. Set
# FALLBACK_FIRST_TOKEN_TIMEOUT / FALLBACK_STALL_TIMEOUT /
# FALLBACK_TOTAL_TIMEOUT to get time-based failover back. An install that
# already sets any of these keys keeps its own value.
#
# One thing these zeros deliberately do NOT decide, since 6.41.0: how long
# the server may take to STOP. A request with no deadline of its own used to
# mean a shutdown with no deadline either -- the response cleanup, the
# provider drain and the ASGI lifespan all waited on that request forever.
# Those waits are now bounded by SERVER_GRACEFUL_SHUTDOWN_SECONDS, which is a
# property of the stop rather than of the request. Leaving every deadline
# here at 0 is still the shipped behaviour and still means MCC never ends a
# stalled upstream on its own; it no longer means the process cannot exit.
FALLBACK_FIRST_TOKEN_TIMEOUT_DEFAULT = 0.0
# Whole-request budget across every attempt, retry and recovery. 0 disables it,
# which also makes the share division below moot: with no budget there is
# nothing to divide.
FALLBACK_TOTAL_TIMEOUT_DEFAULT = 0.0
# Smallest first-token allowance an attempt may be cut down to by sharing the
# total budget. The share division exists because on a long chain the equal
# share silently replaced the deadline the operator had configured: 600s over
# an eight-model chain is 75s, so a box reading 120 produced "produced no
# first token after 74.9494s" in the log. The floor is what makes the box mean
# what it says, and it is CHAIN-side -- it bounds each model's first-token
# allowance, never a retry of the same model.
# 0 restores the pure equal share, and is moot anyway while the total budget
# is 0: there is no budget to divide, so nothing can undercut the first-token
# deadline. The trade an operator who sets both takes on, spelled out in
# RouteExecutionPolicy._attempt_deadline and on the Limits & Resilience page:
# N silent models can spend up to N x this before the total budget clamps
# them, leaving later models less than the floor.
# 3600 is a floor no interactive attempt reaches, which is the point: it is
# inert while FALLBACK_TOTAL_TIMEOUT is 0 (there is no budget to divide) and
# becomes a real floor only for an operator who sets a total budget.
FALLBACK_ATTEMPT_SHARE_FLOOR_DEFAULT = 3600.0
# Consecutive failures before routing skips a provider/model, and for how long.
# Failure kinds that end a route instead of moving to the next model.
#
# A malformed request is the caller's, not the model's: the same body fails
# identically on every model, so walking a three-model chain costs three round
# trips to arrive at the same 400. Everything else -- timeout, upstream,
# rate_limit, overloaded, authentication, unavailable -- is a property of the
# model or the moment, and is exactly what a chain exists for.
#
# A deny-list rather than an allow-list on purpose: a failure kind added later
# falls back by default, which is the safe direction. An allow-list would
# silently stop covering it.
# Seconds a stream that has already produced output may then say nothing.
#
# Deliberately the same number as the first-token deadline rather than a new
# one: it answers the same question -- how long may this model be silent --
# and mid-answer silence is if anything more suspicious than silence before
# the answer, which at least covers queueing and cold starts.
#
# Measured against 146,857 successful requests, the slowest of them averaged
# one output token every 2.27 seconds, so any value an operator picks here has
# a lot of room above the worst rate ever observed. Ships 0 -- disabled --
# with the rest of the deadlines: a stalled stream then runs until the
# transport read timeout ends it, not MCC.
FALLBACK_STALL_TIMEOUT_DEFAULT = 0.0

FALLBACK_SKIP_KINDS_DEFAULT = "invalid_request"

# Comma-separated globs deciding which provider/model refs are *listed*.
# Both empty by default, which lists everything the providers publish: a
# gateway's full catalogue is the honest default, and shrinking it is a
# preference, not a safety measure. Matching lives in core.model_visibility.
MODEL_VISIBILITY_ALLOW_DEFAULT = ""
MODEL_VISIBILITY_DENY_DEFAULT = ""

# Mirrors core.tier_refs.TIER_NAMESPACE and ModelTier. `config` is a leaf
# package by declared policy -- it imports nothing, not even core -- so the
# names are repeated here rather than imported, and
# tests/contracts/test_import_boundaries.py pins the two equal in both
# directions exactly as it does for FAILURE_KIND_NAMES. Two files need them on
# this side of the boundary: the per-harness tier store, which validates that a
# tier never points at another tier, and the provider registry, which reserves
# the namespace so a custom provider cannot shadow every alias.
TIER_NAMESPACE = "mcc"
MODEL_TIER_NAMES: tuple[str, ...] = (
    "cyber",
    "best",
    "good",
    "medium",
    "cheap",
    "vision",
)

# Mirrors providers.runtime.config.CREDENTIAL_ROTATION_POLICIES. `config` is a
# leaf package and may not import `providers` either, so the names are repeated
# here and tests/contracts/test_import_boundaries.py pins the two equal in both
# directions, exactly as it does for FAILURE_KIND_NAMES.
#
# The proxy chain store needs them because a chain rotates on the *same* four
# policies a credential pool does -- `single`, `round_robin`, `least_used`,
# `failover` -- and inventing a fifth name, or a second spelling of these four,
# would make two rotation controls on the same dashboard mean different things.
# `on_error` is the credential engine's own accepted alias of `failover`;
# it is normalised away on the way in rather than offered as a fifth choice.
ROTATION_POLICY_ORDER: tuple[str, ...] = (
    "single",
    "round_robin",
    "least_used",
    "failover",
)
ROTATION_POLICY_ALIASES: dict[str, str] = {"on_error": "failover"}

# Mirrors core.failures.FailureKind. `config` is a leaf package by declared
# policy -- it imports nothing, not even core -- so the names are repeated
# here rather than imported. A list that mirrors another file drifts, so
# tests/contracts/test_import_boundaries.py pins the two equal in both
# directions: a test, not discipline.
FAILURE_KIND_NAMES: frozenset[str] = frozenset(
    {
        "invalid_request",
        "model_rejected",
        "context_length",
        "authentication",
        "permission",
        "quota",
        "rate_limit",
        "overloaded",
        "timeout",
        "upstream",
        "unavailable",
        "free_tier",
    }
)

# Whether the route-level bench runs at all. Ships OFF: the bench was fed by
# request-shaped failures (a prompt too large for every model, a provider's
# 429s) and ejected the models that could actually have served the request,
# so a chain with healthy members answered with the last member's 400. Turn
# it on to have a model that keeps failing skipped for FALLBACK_EJECT_SECONDS.
FALLBACK_BENCH_ENABLED_DEFAULT = False

FALLBACK_EJECT_AFTER_FAILURES_DEFAULT = 3
# 10s, not 30s: a provider benched for half a minute outlives most of the
# sessions that benched it, so the chain keeps stepping over a model that
# recovered seconds after its one bad answer.
FALLBACK_EJECT_SECONDS_DEFAULT = 10.0
# Rate-based ejection policy: skip a model when at least this fraction of the
# last `FALLBACK_EJECT_WINDOW` requests have failed (with at least
# `FALLBACK_EJECT_MIN_SAMPLES` requests seen so the rate is meaningful).
# Consecutive-count mode (FALLBACK_BEHAVIOR=legacy) ignores these and uses
# `FALLBACK_EJECT_AFTER_FAILURES` + `FALLBACK_EJECT_SECONDS` instead.
FALLBACK_BEHAVIOR_DEFAULT = "rate_based"
FALLBACK_RETRY_FIRST_DEFAULT = "skip"
FALLBACK_EJECT_WINDOW_DEFAULT = 10
FALLBACK_EJECT_FAILURE_RATE_DEFAULT = 0.5
FALLBACK_EJECT_MIN_SAMPLES_DEFAULT = 8

# Resilience knobs that used to be module constants. Each one decides how long a
# failing model is allowed to hold a request, which is a deployment question,
# not a protocol fact.
# Tries one model gets on ONE key before the failure is handed to the chain.
# Since 6.20.0 this ladder covers only 5xx and transport faults: a 429 is
# answered by routing to another model, not by waiting, so it consumes none of
# these. 3 at 2s/4s covers a transient gateway blip; the 5 this shipped as
# spent ~24s per key on failures the chain could have stepped over.
# 2, not 3: the third try lands ~6s after the first on a provider that has
# already failed twice, and the chain behind it can answer sooner than that.
PROVIDER_RETRY_ATTEMPTS_DEFAULT = 2
STREAM_EARLY_RETRY_ATTEMPTS_DEFAULT = 5
STREAM_MIDSTREAM_RECOVERY_ATTEMPTS_DEFAULT = 5
# Output is held this long before it commits. While held, a failure can still
# fall back invisibly, so this is the width of the fallback window itself.
STREAM_COMMIT_HOLDBACK_SECONDS_DEFAULT = 0.75
# Visible characters that must also arrive before the window may close. The
# seconds above answer "has the model had time to fail yet"; this answers "has
# it said enough to be worth keeping", which is the question that matters when
# a model emits one word and dies. 0 asks only the clock, which is how the
# holdback has always behaved.
STREAM_COMMIT_HOLDBACK_CHARS_DEFAULT = 0
# Whether a stream that has emitted only reasoning may still fall back.
# True holds reasoning back like scaffolding, so a model that thinks and
# never answers leaves the route uncommitted and the chain can take over.
FALLBACK_ON_REASONING_ONLY_DEFAULT = True
# What a stream that has already reached the client does when it then fails.
# True closes the open block and sends a stop reason meaning "cut short", so
# the client receives a short but valid message instead of an API error printed
# under a half-written answer. False restores the error.
FALLBACK_END_CLEANLY_AFTER_COMMIT_DEFAULT = True
# Whether a stream that has already reached the client may be continued by the
# next model on the route rather than only ended. Ships on: every way the
# continuation can fail lands on the truncated message above, so the worst
# outcome is the behaviour of the setting before it.
FALLBACK_RESUME_AFTER_COMMIT_DEFAULT = True
# How long a model held at the reasoning boundary may think before the route
# gives up on it. Measured on 21 days of traffic: every one of the 499 budget
# exhaustions ran the *full* 600s, while 98% of slow reasoning successes had
# started answering by 300s -- so a value between the two separates them
# almost exactly, and 450 is the one this shipped as until 6.16.0. It ships 0
# now for the same reason as the rest: a model that thinks for an hour is
# doing the work asked of it, and the operator, not MCC, decides when that
# stops being worth waiting for.
FALLBACK_REASONING_ANSWER_TIMEOUT_DEFAULT = 0.0
STREAM_COMMIT_HOLDBACK_MAX_BYTES_DEFAULT = 65_536
# Egress keepalive: while a streaming response is silent -- no model has
# produced a frame yet, or one has and then gone quiet -- MCC writes a frame
# the client's protocol defines as meaningless (``event: ping`` on
# /v1/messages, an SSE comment elsewhere) so a byte-level idle timer in the
# client or in anything between it and MCC does not decide the model is dead.
# 30 s of silence before the first one: measured over 133,183 streamed
# requests, 90.4% produce their first byte inside 30 s, so nine requests in
# ten never see a keepalive and keep their exact byte sequence. 0 turns it off.
STREAM_KEEPALIVE_IDLE_SECONDS_DEFAULT = 30.0
# Spacing of the keepalives after the first, while the silence lasts.
STREAM_KEEPALIVE_INTERVAL_SECONDS_DEFAULT = 20.0
# How long one stretch of silence may be kept alive. After it MCC stops
# writing keepalives and the client's own idle timer runs exactly as it did
# before keepalives existed, so a request can never hang longer than it would
# have without them. 300 is the lower of the two client idle floors seen in
# the request log. 0 keeps a silent stream alive for as long as it stays open.
STREAM_KEEPALIVE_MAX_SECONDS_DEFAULT = 300.0
# What the keepalive is on /v1/messages. ``ping`` is Anthropic's own ``ping``
# event, which the official Anthropic SDK -- and therefore Claude Code --
# throws away before its idle timer sees it. ``frames`` is opt-in: while the
# model's own text or tool-call block is open, the keepalive is an EMPTY delta
# of that block (``text_delta`` with ``""``, ``input_json_delta`` with ``""``),
# which Claude Code's timer does count and which concatenates to nothing.
# Anywhere else -- before ``message_start``, between blocks, inside a thinking
# block -- it is still a ping. Never a fabricated thinking block. Every other
# surface keeps its SSE comment whatever this says. ``ping`` by default because
# ``frames`` changes the wire shape, even though it changes no content.
STREAM_KEEPALIVE_MODE_NAMES: frozenset[str] = frozenset({"ping", "frames"})
STREAM_KEEPALIVE_MODE_DEFAULT = "ping"
# Used only when a rate-limited provider sends no Retry-After to obey.
RATE_LIMIT_COOLDOWN_SECONDS_DEFAULT = 60.0
# How often the Usage page re-reads the providers whose own usage route MCC can
# read, while the page is open and the tab is visible. 30 s is the operator's
# choice (2026-11-02: "read and updated every 30 seconds"): a balance or a
# window that is half an hour old is a picture of a different moment.
#
# It is cheap for the reasons a naive timer would not be, and each one is
# enforced rather than assumed: the poller stops while the tab is hidden
# (visibilitychange, the same machinery Analytics uses), a provider's own
# Retry-After is obeyed, a per-provider read is skipped when the page's own gate
# says it was read recently enough, and repeated failures for one provider back
# off exponentially on that provider alone. A read never enters the credential
# pool, so no amount of polling can charge a key or bench a provider.
#
# 0 turns the auto-refresh off and leaves the page on-demand only.
USAGE_AUTO_REFRESH_SECONDS_DEFAULT = 30.0
# The floor on an operator-chosen interval. Below ten seconds an OAuth usage
# route is being asked faster than any implementation this was researched
# against does, and the two subscription routes are the ones third parties
# report as "rate-limit aggressively" (INVESTIGATION-USAGE-AND-CREDITS §3.6).
USAGE_AUTO_REFRESH_MIN_SECONDS = 10.0
# The ceiling. Above an hour the feature is indistinguishable from "off" while
# still spending requests, and the page's own stale bound is 30 minutes.
USAGE_AUTO_REFRESH_MAX_SECONDS = 3600.0

# 8.7.0 (USAGE-LAYOUTS): the five Usage page layouts, as one setting and one
# declared table. `specs/PR-USAGE-LAYOUTS-SPEC.md` §3 and §8.1 fix the
# vocabulary: previews 01, 02, 03, 05 and 06 ship, 04 does not, and `one_screen`
# (preview 06) is the default because it is the shortest at every width the
# spec measures.
#
# These five ids are spelled TWICE on purpose and pinned together by a contract
# test: here (a leaf `config` module may not read the dashboard's JavaScript)
# and in `api/admin_static/usage_layouts.js`'s `USAGE_LAYOUTS` table, which is
# what the page renders from. A word here with no registry row is refused by
# the page; a row with no word here is refused by the server before it can be
# saved -- exactly the `ADMIN_DESIGN_VALUES` posture beside it.
USAGE_LAYOUT_DEFAULT = "one_screen"
USAGE_LAYOUT_VALUES = (
    "one_screen",
    "ledger_rows",
    "meter_board",
    "dial_cards",
    "master_detail",
)
#: What an unknown value falls back to, and the ONE log line that says so. The
#: fallback is the default rather than a refusal because the layout is a view:
#: a `.env` naming a layout a later release removed must render the page, not
#: refuse to start the server. The setting's facade refuses a bad value on the
#: way in, which is where a reader can act on it.
USAGE_LAYOUT_FALLBACK = USAGE_LAYOUT_DEFAULT
# The ceiling on a wait a provider published in a header. 3600 was hard-coded
# as ``MAX_RATE_LIMIT_COOLDOWN_SECONDS`` until 7.22.0 and is the default here
# so that an install that says nothing behaves exactly as it did: an hour is
# the longest a per-request courtesy header is worth obeying, and beyond it a
# value is almost always a bug or a hostile number. 0 removes the ceiling and
# obeys whatever the host asked for.
RATE_LIMIT_COOLDOWN_MAX_SECONDS_DEFAULT = 3600.0
# What a 429 costs the credential that met it. ``provider`` is 7.21.0 exactly.
RATE_LIMIT_COOLDOWN_MODE_DEFAULT = "provider"
# Mirrors ``core.rate_limit.RATE_LIMIT_COOLDOWN_MODES``, which ``config`` -- a
# leaf package that imports nothing first-party -- may not import. Pinned in
# both directions by ``tests/contracts/test_import_boundaries.py``.
RATE_LIMIT_COOLDOWN_MODE_NAMES: tuple[str, ...] = ("provider", "fixed", "off")

# How often the background sweep re-reads every usable provider's ``/models``.
# Hourly is where the field converges (OpenCode 60 min, CLIProxyAPI 3 h,
# claude-code-router 10 min), and a catalogue that only ever changed at startup
# meant a model a gateway added this morning stayed invisible until a restart.
# 0 turns the sweep off entirely; the enforced floor below stops a typo turning
# it into a hot loop against 57 upstreams.
MODEL_DISCOVERY_REFRESH_SECONDS_DEFAULT = 3600.0
# The smallest interval the loop will honour once the sweep is on at all.
MODEL_DISCOVERY_REFRESH_MINIMUM_SECONDS = 300.0
# Whether catalog-only models from models.dev and LiteLLM are merged beside
# live provider listings (PR-D5, Obj 1 Q1=(a)). Off by default so live
# /models remains authoritative and /v1/models stays byte-identical (EC-2).
# When on, missing catalog rows are appended tagged
# "catalog-only (unverified on your key)" without overriding live S1 rows.
MODEL_DISCOVERY_CATALOG_SUPPLEMENT_DEFAULT = False
# Supported per-provider model discovery modes (PR-D5, Danube 032 parity).
DISCOVERY_MODES: tuple[str, ...] = (
    "live_listing",
    "models_dev",
    "litellm",
    "manual_only",
    "hybrid",
)
DEFAULT_DISCOVERY_MODE = "live_listing"
# Whether a model that appears in a sweep is probed unattended. Off: a sweep
# that found 40 new models overnight would otherwise be 40-120 upstream
# requests against credentials nobody is watching, and some hosts bill or 403
# before they validate a body.
MODEL_PROBE_NEW_MODELS_DEFAULT = False
# OpenRouter's own live model list as a metadata rung for every provider
# (7.84.0). On: the user asked for the rung (2026-10-08 21:00). Display, kind
# lists and agent catalogues only -- routing never reads it.
MODEL_METADATA_OPENROUTER_LIVE_DEFAULT = True
# LiteLLM's model map as a metadata rung (decoupled from billing, Obj 1 Q2).
# On by default (USER DECISIONS 2026-12-26): shares the single cached
# litellm-prices.json download with COST_SOURCE_LITELLM_ENABLED; metadata-only
# never alters request billing.
MODEL_METADATA_LITELLM_ENABLED_DEFAULT = True
# InferHub's keyless public market pages as a source of its market snapshot
# (7.109.0, the user's Q8): read hourly and on a models refresh, only while
# InferHub has a key. Off: the snapshot uses the keyed list's levels alone.
MARKETPLACE_PUBLIC_MARKET_DEFAULT = True
# Escalating bench for a credential the provider keeps rejecting with 401/403,
# indexed by consecutive auth failures and clamped at the last entry. Auth is
# the one failure a key can own outright, so it is the one ladder that stays.
CREDENTIAL_LOCKOUT_TIERS_DEFAULT = "300,3600,86400"

# Distinct models that must be simultaneously rate-limited on ONE key before
# the key itself is benched. A 429 is scoped to the (key, model) pair by
# default, because a gateway that limits one model says nothing about the
# key's others: measured on NVIDIA NIM, kimi-k3 429s on all three keys inside
# 0.1s while nemotron and minimax answer on the same keys in the same second,
# and 6.18.0 removed every NIM model from the route for 60s as a result.
# 1 restores that behaviour (never scope); 0 never escalates to the whole key.
CREDENTIAL_MODEL_BENCH_ESCALATION_DEFAULT = 2
# The most times one request may move to the next address in a provider's
# proxy chain. The ceiling for the whole install; each chain carries its own
# number inside it, and the smaller of the two applies. Every switch spends
# wall-clock inside a single attempt -- three dead addresses is three connect
# timeouts -- and the executor's deadlines do not move to make room, which is
# why 5 is a real bound rather than a formality. 2 means at most three
# addresses are tried per request.
PROXY_MAX_SWITCHES_PER_REQUEST_DEFAULT = 2
PROXY_MAX_SWITCHES_PER_REQUEST_MIN = 1
PROXY_MAX_SWITCHES_PER_REQUEST_MAX = 5
# How many entries one provider's chain may hold. 0 is UNLIMITED and is the
# shipped default: 7.19.0 removed the hard 12 that 7.13 shipped, because the
# operators who use this feature paste lists of hundreds of free addresses and
# a tool-invented ceiling was the wrong place to bound them. A ceiling an
# operator sets for themselves is still honoured -- the API refuses a longer
# chain with a message rather than silently truncating it.
PROXY_CHAIN_MAX_ENTRIES_DEFAULT = 0
# How many of a chain's legs may hold an open HTTP client at once. A leg is
# built on its first use and closed again when it has been idle longest, so a
# three-hundred-entry chain costs three hundred entries of memory rather than
# three hundred connection pools. 0 removes the bound and keeps every leg that
# was ever used open, which is what 7.13-7.18 effectively did.
PROXY_MAX_OPEN_LEGS_DEFAULT = 32
PROXY_MAX_OPEN_LEGS_MIN = 0
PROXY_MAX_OPEN_LEGS_MAX = 4096
# How many addresses may fail LIVE -- inside one request, carrying real
# traffic -- before the request stops walking the chain and goes out Direct.
# Distinct from the switch bound above, which counts only the switches an
# operator armed with a trigger chip. 0 removes the bound, and on a chain of
# three hundred dead addresses that is three hundred connect timeouts in one
# attempt, which is why it is not the default.
PROXY_MAX_LIVE_FAILURES_DEFAULT = 5
PROXY_MAX_LIVE_FAILURES_MIN = 0
PROXY_MAX_LIVE_FAILURES_MAX = 1000
# How long a *proxied* leg waits for the TCP/SOCKS handshake with its address
# before giving up on it. Only the connect step: the read, write and pool
# timeouts stay on the provider's own settings, and an unproxied client is not
# touched at all. A dead address is the common case on a public chain and the
# provider-wide connect timeout is sized for an origin, not for a stranger --
# one measured dead entry cost 21 s, and with no bound on how many a chain may
# hold that is the number that decides how long a request spends finding a live
# one.
PROXY_CONNECT_TIMEOUT_SECONDS_DEFAULT = 10.0
PROXY_CONNECT_TIMEOUT_SECONDS_MIN = 1.0
PROXY_CONNECT_TIMEOUT_SECONDS_MAX = 120.0
# How long a *proxied* leg keeps an idle pooled connection open for the next
# request (7.94.0). 0 -- what ships -- says nothing to the HTTP library, which
# closes an idle connection after its own 5 seconds, so every request more than
# five seconds after the last one through the same exit dials the proxy, runs
# the tunnel handshake and the TLS handshake again. Through a free proxy that
# handshake measured 2.8-51.9 s. A number here is handed to the clients of a
# chain leg that has an address and to nothing else: a direct rung, the Direct
# fallback, a single static proxy and a provider with no chain are built with
# exactly the arguments they had before. Opt-in, because a connection held open
# is one more socket held to a stranger's machine.
PROXY_KEEPALIVE_SECONDS_DEFAULT = 0.0
PROXY_KEEPALIVE_SECONDS_MIN = 0.0
PROXY_KEEPALIVE_SECONDS_MAX = 3600.0
# Whether the health re-prober runs. TRUE, and unlike the background *checker*
# above this is on by default because it is not a new outbound conversation:
# it re-tests only the addresses that have ALREADY failed while carrying this
# operator's traffic, against the provider host that operator already routes
# to, and it is the only way back into rotation now that a bench expiring no
# longer re-admits an address by itself. A disabled chain is never probed, so
# an install whose chains are all off makes no request from this loop at all.
PROXY_HEALTH_REPROBE_ENABLED_DEFAULT = True
# Whether the background proxy checker runs. OFF, and it stays off until an
# operator turns it on: a user who never opens the Proxying page must make no
# outbound request they did not ask for. The Test button on that page is always
# available and is one request the operator pressed a button for.
PROXY_CHECK_ENABLED_DEFAULT = False
# Minutes between background sweeps of the addresses in a chain. 0 is off even
# when the switch above is on. Thirty is a compromise: a free address that died
# is found inside half an hour, and a twelve-entry catalogue costs twelve
# HEAD requests in that time, which is less than one coding session sends to
# one provider.
PROXY_CHECK_INTERVAL_MINUTES_DEFAULT = 30
PROXY_CHECK_INTERVAL_MINUTES_MIN = 0
PROXY_CHECK_INTERVAL_MINUTES_MAX = 1440
# The URL the checker asks "what address did this request come from". EMPTY,
# and deliberately shipped empty: it proves a proxy really changed the source
# address, and it is an outbound request to a stranger. MCC names no default
# host for it; the operator types one or the check does not happen.
PROXY_CHECK_EXIT_IP_URL_DEFAULT = ""
# The loopback ports a WireGuard runner source (7.108.0) may listen on: its
# SOCKS5 port, its health port and one per in-tunnel exit, chosen once per
# source from this range and kept, so the addresses and their names survive
# every restart. Written "first-last". Only ports that bind on 127.0.0.1 when
# a source is imported are taken; on Windows, ranges `netsh int ipv4 show
# excludedportrange protocol=tcp` lists never bind.
PROXY_RUNNER_PORTS_DEFAULT = "41000-41999"
# Whether the named proxy feeds an operator switched on are re-read on a timer.
# OFF, and it is the second of two switches: this one only decides whether the
# reading happens without a button press. Which feeds may be read at all is a
# separate choice on the Proxying page, and it is empty on a fresh install, so
# an install where nobody touched either setting contacts no third party.
PROXY_FEED_REFRESH_ENABLED_DEFAULT = False
# Minutes between passes over the enabled feeds. 0 is off even when the switch
# above is on. Sixty is deliberately unhurried: these lists are other people's
# servers, the addresses on them churn over hours rather than seconds, and
# nothing in this product uses a candidate until an operator moves it into a
# chain by hand. The loop's own floor is 30 minutes regardless of this value.
PROXY_FEED_REFRESH_MINUTES_DEFAULT = 60
PROXY_FEED_REFRESH_MINUTES_MIN = 0
PROXY_FEED_REFRESH_MINUTES_MAX = 10080
# The floor the refresh loop applies whatever the setting above says. These
# lists are other people's servers and none of them re-tests anything faster
# than this, so a shorter interval buys no new addresses and only sends more
# requests to strangers.
PROXY_FEED_MINIMUM_MINUTES = 30
# How many addresses one fetch may test and keep on offer. 0 is UNLIMITED and
# is the shipped default: a chain has held any number of entries since 7.19.0,
# so an offer artificially trimmed to sixty was the tool inventing a ceiling
# the operator never asked for. A number an operator sets for themselves is
# honoured, and it is applied in rank order -- the best N are tested, not an
# arbitrary N.
PROXY_CANDIDATES_MAX_DEFAULT = 0
PROXY_CANDIDATES_MAX_MIN = 0
PROXY_CANDIDATES_MAX_MAX = 100000
# How many addresses a fetch tests at once. This sweep is not the Test button:
# it is hundreds of strangers' machines, most of which are no longer listening,
# and the slow half of each check is a TLS handshake that spends its time
# waiting on somebody else's network rather than on this CPU. The number here
# is also exactly how many sockets are open at one moment, because the
# semaphore that paces the sweep is what bounds them.
#
# A hundred, not the thirty-two that shipped in 7.21.0. That number was chosen
# before anybody had run this against a real catalogue: seven feeds offered
# 1,592 addresses, a dead one costs the whole connect timeout, and at 32 the
# sweep had tested 848 of them after 186 seconds. The work is waiting, not
# computing, so the ceiling is raised to 500 for an operator who wants a list
# of several thousand finished while they watch it.
PROXY_FETCH_TEST_CONCURRENCY_DEFAULT = 100
PROXY_FETCH_TEST_CONCURRENCY_MIN = 4
PROXY_FETCH_TEST_CONCURRENCY_MAX = 500
# How the number above is read. ``fixed`` is 7.21.0 exactly: it is a count of
# addresses. ``percent`` reads it as a percentage of however many addresses the
# feeds actually offered in this pass, resolved after they are merged, with the
# same floor and ceiling as the fixed number -- so one setting paces a list of
# two hundred and a list of five thousand alike.
#
# Mirrors ``application.proxy_fetch.FETCH_CONCURRENCY_MODES``, which ``config``
# -- a leaf package that imports nothing first-party -- may not import. Pinned
# in both directions by ``tests/contracts/test_import_boundaries.py``.
PROXY_FETCH_CONCURRENCY_MODE_DEFAULT = "fixed"
PROXY_FETCH_CONCURRENCY_MODE_NAMES: tuple[str, ...] = ("fixed", "percent")
# How far a fetch sweep's test of one address goes.
#
# ``tls`` stops at the thing the check is actually for: open the tunnel, finish
# a full TLS handshake to the provider's own host through it with ordinary
# strict trust, and close. A certificate that does not verify is an
# intercepting proxy and is refused exactly as before -- that control is
# unchanged -- but no HTTP request is ever sent. It is the default because a
# sweep of 1,592 addresses used to send about a thousand HEAD requests to the
# provider from a thousand different source addresses, which is a thing to do
# to somebody else's service only when it buys something, and the handshake
# already proves the tunnel.
#
# ``request`` is 7.22.1's check byte for byte: the same tunnel, then a HEAD to
# the destination. The Test and Add buttons -- and "Add all working" -- always
# use it whatever this says, because an address entering a chain is proven end
# to end rather than up to the handshake.
#
# Mirrors ``application.proxy_check.CHECK_DEPTHS``; same leaf-package rule,
# same both-directions pin.
PROXY_FETCH_CHECK_DEPTH_DEFAULT = "tls"
PROXY_FETCH_CHECK_DEPTH_NAMES: tuple[str, ...] = ("tls", "request")
# How long the TCP step of a fetch-test waits. Short on purpose and only for
# this sweep: the commonest thing in a public list is an address that has
# stopped listening, and five seconds is the difference between a dead address
# costing five seconds and costing the full check timeout. The HTTPS leg that
# follows keeps PROXY_CHECK_TIMEOUT_SECONDS -- a tunnel that answered deserves
# the time to finish its handshake.
PROXY_FETCH_CONNECT_TIMEOUT_SECONDS_DEFAULT = 5.0
PROXY_FETCH_CONNECT_TIMEOUT_SECONDS_MIN = 1.0
PROXY_FETCH_CONNECT_TIMEOUT_SECONDS_MAX = 60.0
# How long any single leg of an address check may take -- the HTTPS handshake
# through the tunnel, and the optional HEAD that follows it. Ten seconds is
# what every release up to 7.23.0 used and is therefore the default here: this
# setting exposes the number, it does not change it. Deliberately shorter than
# the request path's own connect timeout, because a checker that waits sixty
# seconds on a dead address turns a sweep of twelve into four minutes of
# nothing. Raise it for a chain that has to reach the other side of the world;
# lower it to write off a slow address sooner.
#
# Mirrored by ``application.proxy_check.PROXY_CHECK_TIMEOUT_SECONDS``, which is
# where the check reads it -- ``config`` is a leaf package and may not import
# ``application``, so the literal lives here and that module aliases it.
PROXY_CHECK_TIMEOUT_SECONDS_DEFAULT = 10.0
PROXY_CHECK_TIMEOUT_SECONDS_MIN = 1.0
PROXY_CHECK_TIMEOUT_SECONDS_MAX = 120.0
# How hard a check tries before it calls an address dead (7.53.0). A FETCH
# re-tests its screen failures in this many confirm rounds AFTER the screen
# (user decision 1: three). Measured on 1,000 feed addresses
# (specs/PR-PROXY-CHECK-VERDICTS-AND-SPEED-SPEC.md §4.2): of the 775 a shipped
# fetch called dead, three re-tests 30 s apart at the fetch's own pace found
# 82, then 33, then 47 working. The health re-prober, "Test all" and "Add all
# working" give an address this many tries IN TOTAL, the first included -- so
# 1 there is every release before 7.53.0. The single-row Test stays one try,
# because the operator pressed it and wants an answer now.
PROXY_CHECK_CONFIRM_ATTEMPTS_DEFAULT = 3
PROXY_CHECK_CONFIRM_ATTEMPTS_MIN = 1
PROXY_CHECK_CONFIRM_ATTEMPTS_MAX = 10
# Seconds between those tries. Thirty is the spacing the measurement above
# used; zero re-tests at once.
PROXY_CHECK_CONFIRM_SPACING_SECONDS_DEFAULT = 30.0
PROXY_CHECK_CONFIRM_SPACING_SECONDS_MIN = 0.0
PROXY_CHECK_CONFIRM_SPACING_SECONDS_MAX = 600.0
# Setup time (connect + tunnel + TLS) above which a working address is called
# "slow" rather than "working". A label, never a verdict: a slow address is
# stored and selectable. 3,000 ms marked the slowest ~35 % of shipped-fetch
# passes and ~58 % of the passes the re-tests recovered.
PROXY_CHECK_SLOW_MS_DEFAULT = 3000
PROXY_CHECK_SLOW_MS_MIN = 100
PROXY_CHECK_SLOW_MS_MAX = 60000
# Whether a fetch watches this machine's own connection while it sweeps: one
# direct TLS handshake (no proxy, no request) to the destination host before
# the sweep and every 15 s during it. A failure or a handshake over 5 s pauses
# the sweep and marks nothing dead until the link answers again.
PROXY_CHECK_LINK_GUARD_DEFAULT = True
# The shortest time between two speed orders MCC writes into one chain with
# "Keep the fastest healthy proxy first" on (7.56.0). A STABILITY choice with
# no measurement behind it: together with the 25 % / 500 ms margin it keeps a
# chain from flapping between two addresses of similar speed, and it bounds how
# often the automatic sort rebuilds that one provider. "Sort by speed now" is
# not bound by it.
PROXY_ORDER_RESORT_MINUTES_DEFAULT = 30
PROXY_ORDER_RESORT_MINUTES_MIN = 5
PROXY_ORDER_RESORT_MINUTES_MAX = 1440
# Recency in the speed order (7.94.0): the half-life, in minutes, of an
# address's standing since the last time a REAL request succeeded through it --
# an answered dial or a first token, never a health check alone. 0 -- what
# ships -- is the speed order exactly as 7.56.0 wrote it. A number makes an
# address that has not carried a successful request for one half-life rank as
# if it were twice as slow, two half-lives four times, and so on, measured from
# the most recently proven address of the same chain. It changes only the order
# MCC writes into a chain with "Keep the fastest healthy proxy first" on, or on
# "Sort by speed now"; never the selection engine, a bench or a health check.
PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES_DEFAULT = 0
PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES_MIN = 0
PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES_MAX = 1440
# How many addresses the background health re-prober has in flight. This is NOT
# the fetch sweep, and not the operator's Add either -- both of those are paced
# by PROXY_FETCH_TEST_CONCURRENCY. This one number belongs to the loop that
# re-tests benched addresses until they pass, which is its only consumer
# (``runtime.proxy_check_timer``).
#
# Four is what 7.19.0 through 7.23.0 used and is the default for that reason.
# The ceiling is 128 rather than the fetch sweep's 500 because these checks
# always send the full end-to-end request to a provider's own host, and a
# hundred of those at once from one machine is already a lot to ask of it.
PROXY_CHECK_MAX_CONCURRENCY_DEFAULT = 4
PROXY_CHECK_MAX_CONCURRENCY_MIN = 1
PROXY_CHECK_MAX_CONCURRENCY_MAX = 128
# How long one proxy feed has to answer before it is written off for that pass.
# Fifteen seconds is 7.20.0's number and the shipped default. Feeds are read
# one after another, so this bounds the Fetch button by the number of feeds
# rather than by the patience of the slowest list. Raise it for a big list on
# a slow mirror; a public list that cannot answer at all is not the one to
# build a chain on.
PROXY_FEED_TIMEOUT_SECONDS_DEFAULT = 15.0
PROXY_FEED_TIMEOUT_SECONDS_MIN = 1.0
PROXY_FEED_TIMEOUT_SECONDS_MAX = 300.0
# How many feed URLs the store will hold. Twenty is what the Proxying page has
# enforced since 7.20.0 and is the default. It is a bound on a list a person
# types, not on anything the network does: each feed is one request per refresh
# pass, so a hundred feeds is a hundred requests to strangers every time the
# loop runs. Raise it if you have the lists; the ceiling of 1000 is a sanity
# bound on a pasted document, not an opinion.
PROXY_FEED_MAX_DEFAULT = 20
PROXY_FEED_MAX_MIN = 1
PROXY_FEED_MAX_MAX = 1000
# How many addresses one bulk Add or Discard may carry. A hundred is 7.21.0's
# number and the default. It bounds a single HTTP request's body and the sweep
# it starts, not the number of addresses a chain may hold -- that has been
# unlimited since 7.19.0, and "Add all working" on a big fetch is exactly the
# press this ceiling used to refuse. Raise it to add a whole sweep at once.
PROXY_CANDIDATE_BULK_MAX_DEFAULT = 100
PROXY_CANDIDATE_BULK_MAX_MIN = 1
PROXY_CANDIDATE_BULK_MAX_MAX = 100000
# How often a running fetch writes what has passed so far. Five seconds is
# 7.22.0's number and the default. Since 7.22.0 a sweep persists in batches
# while it runs rather than only at the end, so a server killed mid-sweep
# keeps the addresses it had already proven; this is the longest a proven
# address may sit unwritten. Lower it to lose less to a crash, raise it to
# write the store less often while a long sweep runs.
PROXY_FETCH_PERSIST_INTERVAL_SECONDS_DEFAULT = 5.0
PROXY_FETCH_PERSIST_INTERVAL_SECONDS_MIN = 0.5
PROXY_FETCH_PERSIST_INTERVAL_SECONDS_MAX = 300.0
# How long an address is benched for a *triggering* failure -- the upstream
# answered with a class the operator armed -- when the provider published no
# wait of its own. Five minutes is what 7.19.0 through 7.31.0 used and is the
# default here: this setting exposes the number, it does not change it. Long
# enough that a per-address allowance has a chance of rolling over, short
# enough that a chain of two recovers inside one working session. 0 means an
# address is never benched for a trigger the provider did not time itself,
# the same reading RATE_LIMIT_COOLDOWN_SECONDS has for a credential.
#
# Mirrored by ``core.proxy_rotation.PROXY_COOLDOWN_SECONDS_DEFAULT``, which is
# where the engine reads it -- ``config`` is a leaf package and may not import
# ``core``, so the literal lives in both and is pinned in both directions.
PROXY_COOLDOWN_SECONDS_DEFAULT = 300.0
PROXY_COOLDOWN_SECONDS_MIN = 0.0
PROXY_COOLDOWN_SECONDS_MAX = 86400.0
# The ceiling on a wait the provider *did* publish for an address. An hour,
# not a day: the credential pool's day-long cap exists because a key the host
# refused until midnight really is refused until midnight, while an address is
# one of several and the cheap move is to try it again. 7.19.0's number,
# unchanged.
PROXY_COOLDOWN_MAX_SECONDS_DEFAULT = 3600.0
PROXY_COOLDOWN_MAX_SECONDS_MIN = 1.0
PROXY_COOLDOWN_MAX_SECONDS_MAX = 86400.0
# The reachability ladder: how long a *dead* address sits out before it is
# re-probed, one step per consecutive failure and clamped at the last entry.
# Comma-separated seconds, the same shape CREDENTIAL_LOCKOUT_TIERS uses.
# "60,300,3600" is 7.19.0's ladder written out, so the default changes nothing.
PROXY_REACHABILITY_TIERS_DEFAULT = "60,300,3600"
# What a 429 on a pooled credential means. False (the default since 7.78.10)
# follows the chain order: the same key is retried up to
# PROVIDER_RETRY_ATTEMPTS times with the backoff ladder in between, then the
# key is blocked for the provider's published wait and the (key, model) pair is
# benched, the next key gets the same tries, and only then does the chain move
# to its next entry, in order. That is 6.19.0's path. True benches the
# (key, model) pair and the executor tries a LATER model of the SAME provider
# first -- one key, no sleeps, no rotation -- because a gateway that limits one
# model usually still answers another on the same key in the same second; the
# chain entries it jumps over are not tried in that request. It shipped on from
# 6.20.0 to 7.78.9.
RATE_LIMIT_ROUTES_AROUND_MODEL_DEFAULT = False
# When the chain holds no other model on the rate-limited provider, one cheap
# question decides whether the 429 was about the model or about the key. It is
# bounded by its own clock, in the executor, and expiry means "inconclusive".
CREDENTIAL_PROBE_TIMEOUT_SECONDS_DEFAULT = 5.0
# The probe asks for nothing worth paying for: enough to see a status.
CREDENTIAL_PROBE_MAX_TOKENS = 16
# Stepping a cooled-down model over costs the chain a slot, so the wait has to
# outlive the hop it saves before routing is worth doing.
FALLBACK_COOLDOWN_STEP_OVER_FLOOR_DEFAULT = 5.0
# Exponential backoff between one provider's own retries of a 429 or 5xx:
# first wait, ceiling, and the random spread added to each so a pool of
# clients does not retry in lockstep. The ceiling is the longest SINGLE wait,
# and every one of those waits is spent before the fallback chain is consulted
# at all, so it is bounded by what a caller will wait rather than by what an
# upstream limit takes to clear: at 60 the ladder ran 2/4/8/16 per key, which
# measured ~100s across a three-key pool while the first-token deadline kept
# ticking. Since 6.20.0 only a 5xx or a transport fault ever walks it.
# The client-side pace MCC applies of its own accord, per provider, before a
# request is sent. 0 -- the default since 6.62.0 -- means it applies none.
# It shipped at 40 requests per 60 seconds against limits no provider had
# published, and because every routing attempt spends a slot, a route whose
# measured attempt count was 3.0 began throttling after ~13 client requests a
# minute: 24 concurrent requests measured p50 938 ms against p95 54 397 ms, all
# of it MCC waiting for its own window. Providers answer 429 with a Retry-After
# when they mean it, and the reactive block obeys that. A positive value is
# still honoured exactly as before, for a metered key an operator wants paced.
# 300 per 2s (150/s per provider) is far above any interactive volume, so it
# throttles nothing a person can generate while still capping a runaway loop.
PROVIDER_RATE_LIMIT_DEFAULT = 300
# The window a positive limit is counted over. Meaningless while the limit
# is 0, and 0 is not a window, so this one has no off value.
PROVIDER_RATE_WINDOW_DEFAULT = 2
PROVIDER_RETRY_BACKOFF_BASE_SECONDS_DEFAULT = 2.0
# A 10s backoff inside an interactive request is indistinguishable from a
# hang; 5s is the longest wait that still reads as "retrying". The jitter is
# kept below the backoff so spreading clients cannot outlast the wait itself.
PROVIDER_RETRY_BACKOFF_MAX_SECONDS_DEFAULT = 5.0
PROVIDER_RETRY_BACKOFF_JITTER_SECONDS_DEFAULT = 0.5

# Graceful shutdown budget (seconds). Since 6.41.0 this bounds the WHOLE stop,
# not one wait inside it: at the instant a stop is requested it becomes a single
# What the server does when its configured port is already held at start.
# ``always`` replaces a holder that is NOT answering -- the only rule that
# recovers from MCC's own leftovers without a human -- and, since 7.70.0 (user
# decision R5), backs off from a My Claude Code server that IS answering
# /health (healthy, busy or starting) instead of killing it: the start exits
# with PORT_ALREADY_SERVED_EXIT_CODE and stops nothing. ``mcc-only`` limits the
# replacing to processes this install can positively identify as its own, with
# the same back-off; ``never`` is the pre-6.59.0 behaviour, which was to
# diagnose and exit.
SERVER_PORT_TAKEOVER_DEFAULT = "always"
SERVER_PORT_TAKEOVER_CHOICES = ("always", "mcc-only", "never")

# The exit status of a start that found a live My Claude Code server answering
# on its port and backed off (7.70.0). 1, the same status as every other start
# that refused to bind: no caller branches on it (the desktop app shows it, the
# installers wait for /health), and the console line says which refusal it was.
PORT_ALREADY_SERVED_EXIT_CODE = 1

# How quiet another MCC server's heartbeat must go before this install will
# even use the word "stale" about it. The request log touches a session row
# every 30 seconds, so the default is thirty missed beats -- deliberately far
# past any plausible pause, because the cost of calling a busy server stale is
# a user's work stopped mid-flight and the cost of waiting is a log line.
SERVER_STALE_SESSION_SECONDS_DEFAULT = 900.0

# What the server does about OTHER My Claude Code servers it finds running when
# it starts, and what an install does about one holding a file it wants.
# ``report`` names them in the log and in the desktop status document and
# stops nothing at all -- the default, and the only safe default: a server that
# owns no listening socket in one scan may be starting, draining, or streaming
# an answer to a request it accepted before the socket closed. ``stop`` also
# stops the ones this install can *prove* are finished, which is a much smaller
# set than "owns no socket": see core/server_inventory.py for the two
# arguments that qualify.
SERVER_STALE_SERVER_ACTION_DEFAULT = "report"
SERVER_STALE_SERVER_ACTION_CHOICES = ("report", "stop")

# wall-clock deadline (core/stop_deadline.py) shared by uvicorn's connection
# drain, the streaming-response cleanup, the provider-generation drain and the
# ASGI lifespan shutdown. A small fixed teardown margin sits past it for the
# forced close, and a watchdog hard-exits the process one beat after that, so a
# stop takes at most this number plus a few seconds however the time was spent.
# New requests are refused with 503 from the same instant, so a busy client
# cannot extend the drain. This is a deployment choice, not a protocol fact, so
# it is a configurable, bounded Settings field (see config/limits.py).
#
# Grounding for the default: it used to be 300s, chosen to sit just over the
# p99.9 whole-request duration (255.7s) measured on a ~51,000-request log, so
# that a handoff let nearly every healthy request drain. That reasoning was
# sound while the number bounded only uvicorn's connection wait and the rest of
# the stop was unbounded anyway -- but as the bound on the whole stop it is the
# time an operator waits, staring at a tray icon, for a restart to happen. 20s
# is the trade taken instead: an update or reload completes in a handful of
# seconds, and the rare request still running at 20s is cut. Raise it if long
# requests matter more than a fast restart; the range is 1s to 600s.
SERVER_GRACEFUL_SHUTDOWN_SECONDS_DEFAULT = 20.0

# The exit status of a server that lost its listening socket while running
# (runtime/listener_guard.py): it said so on the console and in server.log,
# finished the requests it already had within the stop budget above, and
# exited so that whoever starts it -- the desktop app, a terminal, a service
# manager -- can start a fresh one. 75 is sysexits.h's EX_TEMPFAIL, "a
# temporary failure; try again", which is exactly what it means; it is distinct
# from 1 (refused to start, or a failed bind) and from 3 (the stop watchdog's
# hard exit, core/stop_deadline.HARD_EXIT_STATUS).
LISTENER_LOST_EXIT_CODE = 75

# Dashboard reconnect budget (seconds) the admin UI waits for the server to come
# back after a self-triggered update. Composed from the real phases of the handoff
# rather than a bare number: the install (uv tool install --force, up to 900s), the
# graceful drain of the old process (SERVER_GRACEFUL_SHUTDOWN_SECONDS_DEFAULT), and a
# startup/bind margin for the new process to come back. The old fixed 120s abandoned
# a healthy update mid-handoff, so the dashboard now reads this from the version
# status instead of hard-coding it.
DASHBOARD_RECONNECT_TIMEOUT_SECONDS = (
    900.0 + SERVER_GRACEFUL_SHUTDOWN_SECONDS_DEFAULT + 120.0
)

# Per-request cost estimation.
# How the pricing ladder may be walked. Mirrors ``application.cost.COST_MODES``,
# which cannot be imported here because ``config`` imports nothing.
COST_ESTIMATION_MODE_DEFAULT = "auto"
COST_ESTIMATION_MODES = ("auto", "reported_only", "computed_only")
# LiteLLM's price table as a second billing source (USER DECISIONS 2026-12-26,
# Obj 1 Q2): on by default, decoupled from MODEL_METADATA_LITELLM_ENABLED.
COST_SOURCE_LITELLM_ENABLED_DEFAULT = True

# The dashboard's appearance (8.1.0, specs/DESIGN-REVAMP-OPTIONS.md §13.2.3).
#
# Four settings, one per axis, because each is a separate decision a reader
# can change without disturbing the other three (§13.4: "Changing one never
# resets another"). They are the MACHINE/ACCOUNT default only: the dashboard
# also stores a per-viewer choice in the browser, and that one wins. Blank is
# the honest way to say "whatever the compiled default is", which is why the
# code default and the template's written default are the same word.
#
# The compiled defaults are the user's own instruction (round-4 Q4, Q9):
# Velvet in DARK, and Today in light until the light default is decided. The
# two are separate settings precisely so that instruction is expressible:
# ADMIN_THEME is a dark-mode default and ADMIN_MODE says which mode a fresh
# browser opens in.
ADMIN_DESIGN_DEFAULT = "today"
ADMIN_THEME_DEFAULT = "velvet"
ADMIN_MODE_DEFAULT = "dark"
ADMIN_DENSITY_DEFAULT = "design"
# Every legal value, published so the browser can refuse one before it is
# saved and so the contract tests read the vocabulary from one place.
# ``ADMIN_DENSITY=design`` means "whatever the selected design declares"
# (§13.2.1: per-design default with a Compact/Comfortable override).
# 8.2.0 appends the first real design to the registry (designs.js) and to
# this list. The two must agree in BOTH directions: a row with no entry here
# is refused by the server before it can be saved, and a word here with no
# registry row is refused by the page. `tests/contracts/test_admin_design_vocabulary.py`
# pins them together and reads the registry, so adding a design is still one
# CSS file + one shell + one registry row + this tuple.
ADMIN_DESIGN_VALUES = ("today", "hybrid")
ADMIN_THEME_VALUES = ("today", "midnight", "paper", "hc", "velvet", "navy", "own")
ADMIN_MODE_VALUES = ("light", "dark")
ADMIN_DENSITY_VALUES = ("design", "compact", "comfortable")

# Request log storage.
# Sized for a log worth reading months later rather than for the smallest
# possible file: the rows are zstd-compressed and 700k of them cost a few
# hundred megabytes, which is the right trade for a local proxy on a laptop.
REQUEST_LOG_MAX_ROWS_DEFAULT = 700_000
REQUEST_LOG_TEXT_MAX_CHARS_DEFAULT = 10_000_000
# How much of each outbound request body the log stores. The cap bounds the
# stored *message and tool structure* only: sampling and reasoning parameters
# are always stored whole, because a cut knob is unrecoverable and a cut turn
# list is not. Mirrors ``core.wire_capture.DEFAULT_WIRE_BODY_MAX_CHARS``,
# which cannot be imported here because ``core`` may not import ``config``.
REQUEST_LOG_WIRE_BODY_MAX_CHARS_DEFAULT = 8_000
# The largest tool call's arguments, in characters, that the reply tally treats
# as ordinary. Measured over 400,000 real ``tool_use`` blocks from 2,233
# transcripts: p99.99 = 46,162, max = 116,451, none above 131,072 -- and the
# smallest degenerate call measured on this machine carried 332,121. It bounds
# nothing the client sees: no call is truncated, refused or re-sent, and above
# the bound the arguments are not even parsed. 0 disables the bound. Mirrors
# ``core.wire_capture.DEFAULT_TOOL_ARGUMENT_MAX_CHARS``, which cannot be
# imported here because ``core`` may not import ``config``.
REQUEST_LOG_TOOL_ARGUMENT_MAX_CHARS_DEFAULT = 131_072
# How much of each upstream error body the retry ladder keeps, per try. Small
# on purpose: a ladder is bounded evidence, not a log. Mirrors
# ``core.upstream_ladder.DEFAULT_LADDER_BODY_MAX_CHARS``, which cannot be
# imported here because ``core`` may not import ``config``.
REQUEST_LOG_LADDER_BODY_MAX_CHARS_DEFAULT = 800
REQUEST_LOG_COMPRESSION_LEVEL_DEFAULT = 9
REQUEST_LOG_QUEUE_MAX_SIZE_DEFAULT = 10_000
# Longest edge of the thumbnail kept for an image a request carried. A pasted
# screenshot is megabytes; at 512px it is tens of kilobytes and still legible,
# and identical images are stored once however many turns re-send them.
REQUEST_LOG_IMAGE_MAX_PIXELS_DEFAULT = 512

# Desktop tray/window process timing and sizing. mcc-desktop is a separate
# process from the server: it calls get_settings() at launch, so a change
# made in the dashboard applies to the next mcc-desktop start, not to a tray
# already running. See config/limits.py for the bounds and their reasons.
DESKTOP_HEALTH_CHECK_INTERVAL_DEFAULT = 0.25
DESKTOP_SERVER_START_TIMEOUT_DEFAULT = 20.0
# How many *extra* start attempts follow the first one when a spawned server
# has not answered inside ``DESKTOP_SERVER_START_TIMEOUT_DEFAULT``. Two, so a
# start gets 3 x 20 s = 60 s of probing before anything that looks like a
# failure is shown -- a real configuration here takes 22-25 s to bind, which a
# single 20 s budget cannot fit, and the window used to park on a Retry button
# the moment that budget expired. Retries never mean "spawn again": a child
# that is still running is still coming up, and a second server would only
# lose the bind race. Zero restores the pre-6.58.1 single attempt.
DESKTOP_SERVER_START_RETRIES_DEFAULT = 2
DESKTOP_ADMIN_REQUEST_TIMEOUT_DEFAULT = 5.0
DESKTOP_ACTIVATION_POLL_SECONDS_DEFAULT = 1.0
# How often mcc-desktop probes a server that is answering. 30 s since 7.70.0
# (decision 5 of the self-inflicted-load investigation): a healthy server needs
# no more watching than that, and every probe is one more request on its loop.
DESKTOP_HEALTH_POLL_SECONDS_DEFAULT = 30.0
# The fixed fast cadence once a probe has failed (or before the first one):
# the 5 s every probe used to run at, kept so an outage is noticed exactly as
# quickly as before. A cadence constant, like the desktop app's paint tick --
# not a setting -- and never slower than DESKTOP_HEALTH_POLL_SECONDS.
DESKTOP_HEALTH_RETRY_SECONDS = 5.0
DESKTOP_HEALTH_FAILURE_THRESHOLD_DEFAULT = 3
# How often a client waiting out a restart re-reads the whole status document
# instead of only re-probing /health. 30s is roughly every sixth poll at the
# 5s retry cadence: often enough that a server nobody is going to restart
# is noticed in well under a minute, rare enough that a 17-minute reconnect
# costs about 34 short-lived child processes rather than 200.
DESKTOP_RECONNECT_RESTATUS_SECONDS_DEFAULT = 30.0
# The desktop app's lifecycle tick: how often it probes the server, and -- when
# the server is dead -- how often it starts one. Decision Q4 (2026-09-08), and
# the number is the user's: "probe every 10 seconds forever; if the server is
# dead, FORCE start it on that tick." There is no attempt cap above it and no
# exponential backoff beyond it, which is why the page can honestly say "next
# start attempt in M s" instead of parking on a Retry button.
# How often the server measures its own event loop, in milliseconds. One task
# asks for this much sleep and records how much later than that it woke; the
# difference is the only honest measure of how long a gesture held the loop.
# Ten times a second is small enough that half a second of lateness is five
# missed beats rather than a rounding error, and cheap enough to be free.
HEALTH_HEARTBEAT_INTERVAL_MS_DEFAULT = 100
# How late that beat has to be before /health says so. Half a second is well
# above any healthy scheduling jitter on the machines this runs on and well
# below the shortest probe timeout any client uses, so a busy answer means the
# loop really was held. 0 turns the marker off entirely without touching the
# beat, which is the measurement.
HEALTH_BUSY_LAG_MS_DEFAULT = 500
# The stuck-request watchdog. On by default, because the whole point of it is
# to be already running the next time a request goes quiet: the 2026-09-16 park
# is unexplained precisely because nothing was watching and the log that would
# have said rotated away.
REQUEST_WATCHDOG_ENABLED_DEFAULT = True
# How long a request may make no progress at all before its stack is written
# down. Chosen from this operator's own log rather than from taste: legitimate
# first-token waits reach 190 s and streams run past 300 s, and the client's
# own stream-idle watchdog is 300 s -- so a request that has been *completely
# still* for five minutes has already outlived the deadline its own client
# would have applied. Lower it to 5 or 10 when reproducing a stall on purpose;
# 0 stops the watchdog reporting without stopping the registry, so
# ``/admin/api/tasks/stacks`` still answers.
REQUEST_WATCHDOG_STALL_SECONDS_DEFAULT = 300
# How often the watchdog looks. One pass is a dict snapshot plus one cheap
# progress read per in-flight request, and it builds a stack only for a request
# that has already crossed the threshold; thirty seconds is a tenth of the
# default threshold, which is fine granularity for a five-minute fact.
REQUEST_WATCHDOG_INTERVAL_SECONDS_DEFAULT = 30
# How large ``logs/stuck-requests.jsonl`` may grow before it is rotated, in
# megabytes. Bounded for the same reason the start log was bounded in 7.10.1:
# a diagnostic file that nobody prunes is a diagnostic file that eventually
# fills a disk. Rotated copies are kept under ``SERVER_LOG_RETAIN_FILES``, the
# cap that already governs every other file in that directory. 0 keeps the
# WARNING line in ``server.log`` and writes no JSONL at all.
REQUEST_WATCHDOG_LOG_MAX_MB_DEFAULT = 5

DESKTOP_TICK_SECONDS_DEFAULT = 10.0
# The shortest gap between two starts. Equal to the tick on purpose: Q4 asks
# for one attempt per tick. An operator whose server crash-loops on start can
# raise this without slowing the probe -- the two used to be the same knob and
# could not be separated.
DESKTOP_START_BACKOFF_SECONDS_DEFAULT = 10.0
# How long one /health probe may take. One number, in one place, replacing the
# two constants that were meant to be equal and were not: the launchers used
# 1.5 s and the desktop shell compiled in its own 1.5 s, so changing one moved
# only half the behaviour.
DESKTOP_HEALTH_PROBE_TIMEOUT_DEFAULT = 1.5
# How long an unidentifiable process may hold the port before the desktop app
# calls it foreign and stops starting servers into it (audit BUG-5). Longer
# than a normal start, because an unidentifiable holder during our own startup
# is overwhelmingly us -- which is the mistake this window used to make, on
# this user's machine, about this user's own python.exe.
DESKTOP_FOREIGN_GRACE_SECONDS_DEFAULT = 45.0
# How long the desktop app leaves a server of its own alone after it last
# answered, whatever a later probe says. The 2026-09-18 report is this number:
# a 300-address bulk add held the server's event loop for longer than one
# 1.5 s /health probe, the window read a single late answer as "the server is
# gone", started a second one, and the second took the port from the first by
# pid. Six times between 09-16 and 09-18, with no crash anywhere in the logs.
# A server that answered a moment ago is busy, and busy is not a reason to
# replace anything. Fifteen seconds is the floor; the escalating ladder below
# is where the rest of the tolerance comes from. Zero restores the old
# behaviour exactly.
DESKTOP_BUSY_GRACE_SECONDS_DEFAULT = 15.0
# The escalating /health timeouts the desktop app uses once it has seen a
# server answer: one per consecutive failed probe, the last repeating for
# ever after. 5 + 10 + 15 is about thirty seconds of patience before a server
# whose process is alive is called gone -- roughly twice the longest
# event-loop hold measured on the reporting machine (1.6-9.7 s per sweep).
#
# It does not replace DESKTOP_HEALTH_PROBE_TIMEOUT. That one still times every
# probe taken before the window has ever seen this server answer, so a cold
# start, a refused connection and a genuinely dead server all cost exactly
# what they cost today.
DESKTOP_HEALTH_PROBE_TIMEOUTS_DEFAULT = "5,10,15"

# How long the desktop app may wait for one `mcc-desktop --print-status` before
# it gives up on that read and paints something. Out of the shell's binary in
# 6.61.0 (audit S5.4): it decides whether a slow machine gets a window at all,
# which is a property of the machine and not of the binary.
DESKTOP_STATUS_WALL_SECONDS_DEFAULT = 15.0
DESKTOP_WINDOW_WIDTH_DEFAULT = 1400
DESKTOP_WINDOW_HEIGHT_DEFAULT = 900

# Tool-result trimming (Read / Grep / Glob). Off by default: this layer changes
# what the model sees, so a fresh install must behave exactly as it did before
# the layer existed.
#
# Grounding for the size default, measured rather than chosen. Rendering every
# source, doc and config file in this repository the way Claude Code's `Read`
# renders one (a right-aligned line number, a tab, the line) gives 970 whole-file
# results: p50 3,012 chars, p75 8,534, p90 20,735, p99 93,433, max 374,612. The
# default sits at that p90, so roughly nine reads in ten are never touched --
# while the tenth holds 59.6% of all the bytes, because size distribution here is
# extremely long-tailed. A threshold is a real setting rather than a constant in
# code precisely because that distribution is per-repository.
TOOL_RESULT_TRIM_THRESHOLD_CHARS_DEFAULT = 20_000
# Kept from each end of a trimmed body. 4,000 each means a trimmed result still
# carries more text than the p50 whole-file read (3,012 chars) at both its head
# and its tail, so the opening structure and the closing lines both survive.
TOOL_RESULT_TRIM_KEEP_HEAD_CHARS_DEFAULT = 4_000
TOOL_RESULT_TRIM_KEEP_TAIL_CHARS_DEFAULT = 4_000
# Newest attributable results never trimmed. The result the model just received
# is the one it is reasoning about now, and it is also the cheapest to keep: an
# old result is re-sent on every later turn, the newest is sent once. 2 covers
# the common Read-then-act and Grep-then-Read pairs. 0 protects nothing.
TOOL_RESULT_TRIM_PROTECT_RECENT_DEFAULT = 2

# Mirrors core.anthropic.tool_result_trimming.TrimMode. `config` is a leaf
# package by declared policy -- it imports nothing, not even core -- so the
# names are repeated here rather than imported, and
# tests/contracts/test_import_boundaries.py pins the two equal in both
# directions exactly as it does for FAILURE_KIND_NAMES.
TRIM_MODE_NAMES: frozenset[str] = frozenset({"off", "observe", "on"})

# How an image a tool handed back travels to a non-Anthropic model.
# `auto` follows the model's own published capability -- attach unless the
# model is known to reject images -- which is the same `is not False` test
# vision routing applies. `attach` always sends it, `strip` never does.
# There is deliberately no value for the pre-6.49.0 behaviour of sending
# the base64 as text: nobody should be able to ask for that.
TOOL_RESULT_IMAGE_DELIVERY_NAMES: frozenset[str] = frozenset(
    {"auto", "attach", "strip"}
)
TOOL_RESULT_IMAGE_DELIVERY_DEFAULT = "auto"

# How much fidelity an OpenAI-family host is asked to spend on one picture.
# `auto` emits no `detail` key at all, which is what every release before
# 6.53.0 sent and what OpenAI applies when the field is absent. `low` bills the
# base tokens only and the model sees a thumbnail, so it is a large, silent
# fidelity cut and can never be the default. The value never reaches the token
# estimator: an estimate keyed on a field the Anthropic protocol does not carry
# is how LiteLLM ends up charging every Anthropic image a flat 85 tokens.
IMAGE_DETAIL_NAMES: frozenset[str] = frozenset({"auto", "low", "high"})
IMAGE_DETAIL_DEFAULT = "auto"

# How long a host should keep this request's prompt cache, in minutes, when MCC
# is the one choosing (7.104.0). `client` -- the shipped default of the global
# `PROMPT_CACHE_TTL` -- means MCC chooses nothing: the client's own
# `cache_control` markers, and the lifetimes on them, go exactly as sent.
# `inherit` -- the shipped default of each `PROMPT_CACHE_TTL_<TIER>` -- means
# "the global setting decides". A number asks for that many minutes, which the
# provider layer adapts to the lifetimes the destination host accepts
# (`config/prompt_cache_lifetimes.py`); it is never sent as a number.
PROMPT_CACHE_TTL_CLIENT = "client"
PROMPT_CACHE_TTL_INHERIT = "inherit"
PROMPT_CACHE_TTL_DEFAULT = PROMPT_CACHE_TTL_CLIENT
PROMPT_CACHE_TTL_TIER_DEFAULT = PROMPT_CACHE_TTL_INHERIT
PROMPT_CACHE_TTL_MIN_MINUTES = 1
PROMPT_CACHE_TTL_MAX_MINUTES = 60

# Whether a Responses request asks the host for parallel tool calls (8.15.0).
#
# One setting for every Responses door -- the ChatGPT subscription and the
# shared transport OpenCode Zen/Go are served on -- because it is a property of
# the protocol, not of a host: `parallel_tool_calls` is a field of the Responses
# body and every host that takes the body takes the field.
#
# True, by the user's decision (2026-11-08, "parallel tool calls should be full
# adapter level setting or option we can toggle on or off (default on)").
# Before 8.15.0 both senders hard-coded `false`, which is what the reference
# client does *not* do -- Codex CLI sets it from its own config -- and the cost
# was measurable: 0.4% of ChatGPT OAuth turns carried more than one tool block
# against 23.2% on the Anthropic door (INVESTIGATION-REASONING-CONTINUITY-PER-
# DOOR.md 6.2), a 58x difference on a door where Claude Code's own prompting
# asks for batched calls.
#
# `false` is not a degraded mode: it reproduces every byte v8.14.3 sent, which
# is what the equality contracts pin. The builder's own keyword default stays
# `False` for the same reason -- a caller that says nothing keeps those bytes.
RESPONSES_PARALLEL_TOOL_CALLS_DEFAULT = True

# Whether adaptive extended thinking is preferred ("on"), forced off into manual
# budget/effort ("off"), or left to existing client/tier policy ("client", the
# shipped default). Read per request so Settings -> Reasoning changes take
# effect immediately without restart.
REASONING_ADAPTIVE_DEFAULT = "client"
REASONING_ADAPTIVE_CHOICES: tuple[str, ...] = ("client", "on", "off")

# Whether a Responses body carries the host's own opaque reasoning item back to
# it on the next turn (8.16.0). `RESPONSES_CARRIER_REPLAY`.
#
# The Responses API returns an `encrypted_content` blob beside a reasoning item
# and, on a `store: false` conversation, that blob is the only way the reasoning
# survives to the next turn. Until 8.16.0 MCC asked for it (`include:
# ["reasoning.encrypted_content"]`) and threw it away: `history_thinking_omitted`
# on 13,856 of 26,566 measured ChatGPT OAuth attempts (52.2 %), 96.5 % of
# `gpt-6.1-sol` and 93.5 % of `gpt-6-luna`.
#
# **On by default since 8.16.2.** It shipped off in 8.16.0 because three
# preconditions were unmet on that day, and all three are now met:
#
# 1. **The provenance guard shipped** (8.16.1). A carrier minted for one host is
#    dropped at any destination that did not mint it, on all three seams, so a
#    provider switch can no longer send our envelope to Anthropic.
# 2. **The fail-soft shipped** (8.16.0): `FACT_RESPONSES_REASONING_ITEM_REJECTED`
#    matches a 400 that faults an item in `input[]` and names a reasoning item,
#    and `replay_origin` then returns `None` so body and stream agree from one
#    switch. The worst case is one refused request per (provider, model), after
#    which the host is never sent one again.
# 3. **The cache cost is measured** (8.16.0): the first request after the flip is
#    one miss per conversation, and every later turn is a strict prefix of the
#    previous one.
#
# IV.7's "bodies byte-identical with no new preference set" was the reason for
# `False`, and it is the one rule this flip knowingly overrides: a feature that
# is off by default does nothing, and reasoning continuity is the whole purpose
# of the arc. The setting still exists; with it explicitly `false` every body is
# still byte-identical to v8.15.1, and the equality contracts pin that state.
#
# The A/B that settles whether the backend accepts its own item id on replay has
# NOT run. It measures benefit, not safety; the guard and the fail-soft are what
# make the default safe.
RESPONSES_CARRIER_REPLAY_DEFAULT = True

# Whether a Responses body replays an earlier turn's *readable* reasoning back
# to the model as a summary-only `reasoning` item (8.17.0).
# `RESPONSES_PLAINTEXT_REPLAY`.
#
# The carrier above replays the host's own opaque item, and it only helps a host
# that encrypted its reasoning and only when the client round-trips the
# envelope. A model's reasoning can also be plain text -- a `thinking` block's
# text, or an assistant turn's top-level `reasoning_content` -- and on this door
# MCC threw that away unconditionally: `RESPONSES_REASONING_REPLAY` is
# `ReasoningReplayMode.DISABLED`, which is the 7.58.1 fix. So a fallback INTO
# the Responses door lost the previous model's readable reasoning completely,
# carrier or no carrier, on every model. That is the largest remaining
# continuity gap in the arc.
#
# The rule is dynamic by content, never by a model list: an item carrying
# `encrypted_content` takes the carrier path; a plaintext block takes this one;
# neither is invented. A block whose carrier was *refused* (foreign or
# malformed) still has its text replayed here, because the envelope is
# host-bound and the text is not.
#
# The text lands in a structured `reasoning` item's `summary`, never in output
# text and never in a think tag, so the 7.58.1 echo class stays closed.
#
# **On by default**, by the user's ROUND 9 decision ("nothing is lost", "all
# toggleable"): a feature that defaults off does nothing. `false` reproduces
# every byte v8.16.3 sent, and the equality contracts pin that state.
#
# One assumption is UNVERIFIED: whether the ChatGPT/Codex backend accepts a
# summary-only `reasoning` item. Three shipped implementations build exactly
# this shape, and the learned refusal above bounds the cost to one refused
# request per (provider, model).
RESPONSES_PLAINTEXT_REPLAY_DEFAULT = True

# Whether the response direction applies the *wider* reasoning-detail rules on
# a Chat host that declares `structured_reasoning_details` (8.20.0).
# `CHAT_STRUCTURED_REASONING`.
#
# Two different things, two different homes (IV.6 -- scope is declared data):
#
# * `OpenAIChatProfile.structured_reasoning_details` is per-host data. It says
#   "this host returns structured `reasoning_details` and they must be
#   surfaced". It was set on `cline` and `zenmux` and read by nothing until
#   8.20.0; it is now read, and `openrouter_gateway_profile` declares it too,
#   which reaches `open_router`, `nous_portal` and `kilo` in one line.
# * This setting is the operator's. It says "run the wider rules", and it is
#   the one IV.7's opt-in rule applies to.
#
# The wider rules are the three the dead `StructuredReasoningStream` carried and
# the live hook did not: a detail carrying a `signature` is preserved as a
# `redacted_thinking` block instead of being flattened to text; a detail with
# no text and no marker is preserved instead of vanishing; a `summary` detail
# that also carries text emits both.
#
# **Off by default**, by the user's Q7 decision ("both new settings OFF"). Off
# is v8.19.0 byte for byte: the OpenRouter-dialect gateways keep the narrow
# rules they have always run, and every profile that declares nothing keeps
# producing no events at all. Turning it off is therefore never a regression,
# which is why this gate selects wide-versus-narrow rather than
# run-versus-not -- a gate that switched the gateways' existing behaviour off
# would remove output the client receives today.
CHAT_STRUCTURED_REASONING_DEFAULT = False

# The longest edge, in pixels, an outbound image may have. The default is the
# number Anthropic itself resizes to and the number Claude Code ships
# (`maxTargetPx: 1568`, `maxTargetTokens: 1568`); combined with the destination
# family's own token budget it turns a 1920x1080 screenshot into 1456x819,
# which is the size Anthropic would have billed for anyway. 0 turns resizing
# off entirely and sends what the client sent, byte for byte.
IMAGE_MAX_LONG_EDGE_DEFAULT = 1568

# JPEG quality for a re-encode on the way out. 0 -- the default -- means never
# change the format: a PNG stays a PNG. The images in question are screenshots
# of text and code, which is the worst case for JPEG ringing, so this is opt-in
# only, and it is skipped outright for any image carrying an alpha channel.
IMAGE_JPEG_QUALITY_DEFAULT = 0

# The largest file a media request may upload, in MB (7.95.0): an image to
# edit, audio to transcribe, a video's reference frame. 0 -- the default --
# sets no limit of MCC's own, and the provider's applies, exactly as before
# the setting existed. A user's ceiling, never an invented one (Part IV §1).
MEDIA_UPLOAD_MAX_MB_DEFAULT = 0

# The least time, in seconds, between two requests of the keyless DuckDuckGo
# hop of the web search route (the `legacy` entry, 7.119.0). 0 -- the default
# -- sends them back to back, as every release before it did: no invented
# throttle (Part IV §1). Other projects space theirs by about 3 s (octos) or a
# random 0.5-2 s (Crush); those are references, the value is the operator's.
WEBSEARCH_LEGACY_MIN_INTERVAL_SECONDS_DEFAULT = 0.0

# Track 5 PR2 (8.33.0, T5-Q1/T5-Q3/T5-Q5): dedicated search chain skip kinds
# (decoupled from LLM FALLBACK_SKIP_KINDS), dedicated search quota cooldown
# duration (1800s default for 402/432/433 exhaustion), and empty-200 fallback.
WEB_SEARCH_ENABLED_DEFAULT = True
WEB_SEARCH_CHAIN_DEFAULT = "ddgs,legacy"
WEB_SEARCH_CHAIN_SKIP_KINDS_DEFAULT = ""
WEB_SEARCH_QUOTA_COOLDOWN_SECONDS_DEFAULT = 1800.0
WEB_SEARCH_FALLBACK_ON_EMPTY_DEFAULT = True
WEB_SEARCH_CACHE_TTL_SECONDS_DEFAULT = 60

# What web_fetch makes of an HTML page's text (7.120.0; RESEARCH-DDG-WEBSEARCH.md
# R3, USER DECISIONS Q6/Q7). `trafilatura` -- the new default -- keeps the
# page's main content as markdown with links and tables; it is imported on the
# first fetch that needs it, never at startup. `basic` is the extractor every
# release before 7.120.0 used (every text node, one per line) and exists as the
# escape hatch: it reproduces those releases' bytes exactly, with no marker.
WEB_FETCH_EXTRACTOR_NAMES: frozenset[str] = frozenset({"trafilatura", "basic"})
WEB_FETCH_EXTRACTOR_DEFAULT = "trafilatura"

# Which apps get MCC's media MCP server (7.99.0): a comma list of app ids, set
# by each card's Add / Remove MCP server button on the Coding agents page.
# Empty -- the default -- adds it nowhere, and every generated document and
# launch line is byte-identical to a release without it (opt-in, IV.7).
MCP_MEDIA_APPS_DEFAULT = ""
# Extra directories MCC's stdio media MCP server (``mcc-mcp``) may read from
# or write ``save_to`` results into (8.103.0). Comma- or semicolon-separated
# paths (never ``:``, so Windows drive letters survive). Empty keeps normal
# reads (minus secret/config files) and default ``save_to`` roots
# (``out_dir``, ``cwd``, and OS temp dir).
MCC_MCP_ALLOWED_INPUT_DIRS_DEFAULT = ""
MCC_MCP_ALLOWED_OUTPUT_DIRS_DEFAULT = ""
# Opt-in pure-FastAPI Streamable HTTP MCP endpoint at ``POST /v1/mcp/media``
# (8.105.0, Q3=(a)/Q6=(a)). Disabled by default so existing routes and startup
# stay unchanged; local filesystem reads/writes stay disabled over HTTP unless
# explicitly opted into.
MEDIA_MCP_HTTP_ENABLED_DEFAULT = False
MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES_DEFAULT = False

# What the vision adapter does with a request whose images the route's own
# model is published as unable to read.
# `route` sends the whole request to MODEL_VISION and lets that model answer
# -- the behaviour every release up to 6.50.1 had, and the default, because a
# mode toggle that changes what happens on upgrade is a surprise rather than a
# toggle. `describe` asks MODEL_VISION what each picture shows, puts its words
# in the picture's place, and lets the model the route actually picked answer
# the question it was asked.
VISION_ADAPTER_MODE_NAMES: frozenset[str] = frozenset({"route", "describe"})
VISION_ADAPTER_MODE_DEFAULT = "route"

# How many images of one request describe mode has in flight at once. Three is
# what 6.51.0 through 7.31.0 used and is the default here: the setting exposes
# the number, it does not change it. Concurrency is what keeps a
# five-screenshot turn from costing five round trips in series; the bound is
# what keeps it from opening five upstream connections on a provider that
# meters by concurrency. 1 describes them strictly one at a time.
DESCRIBE_CONCURRENCY_DEFAULT = 3
DESCRIBE_CONCURRENCY_MIN = 1
DESCRIBE_CONCURRENCY_MAX = 64

# --------------------------------------------------------------------------
# Catalogue caches and learned facts
#
# Every number below is the literal the module that reads it shipped with, so
# exposing them moves nothing. They are the two model catalogues MCC keeps on
# disk and the three clocks the learned-fact store runs.
# --------------------------------------------------------------------------
# How long the models.dev catalogue on disk is treated as fresh. A day is what
# 6.x through 7.31.0 used. Past it the next refresh revalidates with the
# server's ETag rather than re-downloading blindly, so a longer TTL saves a
# conditional request and a shorter one asks more often; nothing is deleted
# either way. 0 means "always stale", i.e. revalidate on every pass.
MODELS_DEV_CACHE_TTL_SECONDS_DEFAULT = 86_400
MODELS_DEV_CACHE_TTL_SECONDS_MIN = 0
MODELS_DEV_CACHE_TTL_SECONDS_MAX = 31_536_000
# How long one models.dev fetch may take before that pass is written off. Ten
# seconds, unchanged. The catalogue is a convenience, never the request path,
# so the honest failure is "this pass did not land" rather than a long wait.
MODELS_DEV_FETCH_TIMEOUT_SECONDS_DEFAULT = 10.0
MODELS_DEV_FETCH_TIMEOUT_SECONDS_MIN = 1.0
MODELS_DEV_FETCH_TIMEOUT_SECONDS_MAX = 300.0
# The same two numbers for the LiteLLM price table, which is the other half of
# what a request costs. Identical defaults, separate settings: the price table
# is 2.3 MB and the catalogue is not, and an operator who wants prices checked
# more often rarely wants capabilities checked more often too.
LITELLM_CACHE_TTL_SECONDS_DEFAULT = 86_400
LITELLM_CACHE_TTL_SECONDS_MIN = 0
LITELLM_CACHE_TTL_SECONDS_MAX = 31_536_000
LITELLM_FETCH_TIMEOUT_SECONDS_DEFAULT = 10.0
LITELLM_FETCH_TIMEOUT_SECONDS_MIN = 1.0
LITELLM_FETCH_TIMEOUT_SECONDS_MAX = 300.0
# The three clocks of the learned-fact store, one per evidence class. A fact
# older than its class's TTL stops being applied and is asked again.
#
# STATED: a cap or an enum the host published in its own sentence. Thirty days.
# INFERRED: a refusal proven by a retry that worked once a field was dropped.
# Seven days -- weaker evidence, shorter clock.
# WITHHELD: a model id that went missing from a catalogue. Seventy-two hours,
# the weakest negative here: a 404 that was really an outage, or a model the
# vendor has since launched, must not be a permanent hole in the catalogue.
#
# All three are read per fact rather than at startup, so a change applies to
# the next row the store reads without a restart.
STATED_FACT_TTL_SECONDS_DEFAULT = 2_592_000.0
INFERRED_FACT_TTL_SECONDS_DEFAULT = 604_800.0
WITHHELD_FACT_TTL_SECONDS_DEFAULT = 259_200.0
# One shared bound for all three. The floor is 60 rather than 0 because a TTL
# of zero would expire every fact the instant it was written, which is not
# "learn less" but "never learn"; the ceiling is a year.
FACT_TTL_SECONDS_MIN = 60.0
FACT_TTL_SECONDS_MAX = 31_536_000.0

# Nous Portal rejects an API-key request that carries no `tags` array with a
# `user=` entry: HTTP 400 "This request is not valid. Check the model name and
# other parameters. Additional info: missing tags". OAuth callers are identified
# by their bearer token instead, which is why the requirement is undocumented in
# the OpenAPI spec. The value after `user=` is free-form; only the prefix is
# mandatory. Enforcement began 2026-08-27, when every previously-working
# `tencent/hy3:free` request started failing.
NOUS_PORTAL_USER_TAG_DEFAULT = "user=my-claude-code"

# Seconds a launcher gives the server to build a harness catalogue document
# that is not on disk yet. It is deliberately NOT the health-preflight budget:
# ``GET /health`` answers in milliseconds and 1.5s is a generous budget for it,
# while ``GET /admin/api/catalogue-models`` serialises every registered
# harness's document from the resolution ladder and, measured on a real install
# with 292 routable models, takes 1.8-4.0s. Sharing the preflight constant made
# that fetch fail on every single launch, and because only the launcher could
# create the file and the server's fan-out only refreshed files that already
# existed, the failure was permanent rather than transient.
#
# 20s because it is a cold-start cost paid at most once per harness -- the
# steady state reads the file the server maintains and issues no request at all
# -- and because the same route on a cold models.dev index measured 5s of
# provenance work before that walk was made opt-in. A budget that fails on a
# first run of a busy install buys nothing; a launch that waits a few seconds
# once and then never again costs nothing worth naming.
CATALOGUE_FETCH_TIMEOUT_SECONDS = 20.0


# Which client MCC presents itself as to OpenCode Zen and OpenCode Go.
#
# Those two hosts are the first this proxy has met that read identity headers
# off the request and act on them. Measured 2026-09-10: the Zen free tier
# answers a request carrying only a bearer token with 400 MissingSessionID,
# and the same request carrying the identity with 200. So this is not a
# preference -- without it the free tier does not answer at all.
#
# The header the host was measured acting on is the conversation id, which
# both settings below send. What this one chooses is the *claim*: `opencode`
# presents the official client's user-agent and client id, `mcc` presents this
# proxy's own name and version. A deliberately invalid client id was answered
# 200, so the truthful answer is not known to cost anything -- but the vendor
# documents no rule either way, so the choice is written down here rather
# than assumed, and the default is the one that reproduces a working client.
OPENCODE_CLIENT_IDENTITY_DEFAULT = "opencode"
OPENCODE_CLIENT_IDENTITY_CHOICES = ("opencode", "mcc")

# The OpenCode release MCC names when it cannot read one off this machine.
#
# A version string in a user-agent is only worth sending if it is a version
# that exists: an invented one is both a false claim and a fingerprint. So the
# value is read from the installed `opencode-ai` package when there is one, and
# this pinned constant -- the release verified on 2026-09-10, whose own binary
# emits `opencode/1.18.30` -- is what a machine without OpenCode installed
# sends. `OPENCODE_CLIENT_VERSION` overrides both.
OPENCODE_CLIENT_VERSION_FALLBACK = "1.18.30"

# An operator's pin for the version above. Empty -- the default -- means "read
# it from this machine, and fall back to the pinned release".
OPENCODE_CLIENT_VERSION_DEFAULT = ""

# The other two segments of the real client's user-agent.
#
# `opencode/<ver>` is the only segment the client's own source writes. The
# other two are appended underneath by the ai-sdk fetch wrapper, which sets
# `user-agent` to `[existing, "ai-sdk/provider-utils/<ver>",
# runtimeEnvironmentUserAgent()].join(" ")`. Captured off the real
# `opencode-ai@1.18.31` wire on 2026-09-19 (scratch HOME, provider baseURL
# pointed at a local recorder):
#
#     opencode/1.18.31 ai-sdk/provider-utils/4.0.40 runtime/bun/1.3.14
#
# Neither segment can be read off this machine: the ai-sdk version lives
# inside the compiled bundle and the bun version is the runtime that bundle
# was built with, so unlike the release above there is nothing on disk to
# prefer. They are pinned, and overridable, for the reason the survey in
# `specs/INVESTIGATION-ZEN-403-FREETIER.md` gives: one env var is the whole
# cost of following the vendor the next time the floor moves.
#
# Sending them is not what lifts the 403 -- probe B says the three-segment
# form alone is still refused -- it removes the last known divergence between
# what MCC puts on the wire and what the client it names puts on the wire.
OPENCODE_CLIENT_AI_SDK_VERSION_FALLBACK = "4.0.40"
OPENCODE_CLIENT_RUNTIME_FALLBACK = "bun/1.3.14"

# Operator pins for the two segments above. Empty -- the default -- means
# "send the pinned segment". A single space or any other blank-looking value
# is normalised away rather than emitted into a header.
OPENCODE_CLIENT_AI_SDK_VERSION_DEFAULT = ""
OPENCODE_CLIENT_RUNTIME_DEFAULT = ""

# The Zen and Go models that are on the free tier without saying so in their
# id.
#
# The free-tier gate (2026-09-18, see
# `providers/openai_chat/opencode_catalogue.py`) refuses any request whose
# tool catalogue is not OpenCode's own, and MCC answers it by translating tool
# names -- but only for models actually on that tier, because every other
# model is entitled to the request MCC has always sent. Most free Zen models
# carry `-free` in the id and need no help. `big-pickle` is free and untagged,
# which is why this list exists and why it is a setting rather than a
# constant: the vendor's free roster changes without a release, and so should
# this.
OPENCODE_FREE_TIER_MODELS_DEFAULT = "big-pickle"

# Which credential a *free* Zen model is fetched with.
#
# OpenCode's free-usage limiter is keyed on the API key, not on the source
# address: on 2026-09-20 one machine, one exit IP and one minute produced a
# 429 on the operator's key at 00:43:49Z, a 200 on `public` at 00:44:16Z and
# another 429 on the operator's key at 00:44:56Z
# (`specs/INVESTIGATION-ZEN-429-FREEUSAGELIMIT.md`). The official client with
# no credential configured sends the literal key `public` and prunes every
# priced model -- `apiKey:"public"` appears twice in `opencode-ai@1.18.31` --
# so `public` is the vendor's own anonymous tenant rather than a trick.
#
# `public` (the default) spends that shared anonymous bucket on free models
# and leaves the operator's own free allowance unspent; `key` is the opt-out
# for an operator who would rather spend their own. Paid models are never
# affected: `public` cannot buy them, and the operator's key is what makes
# them reachable at all.
OPENCODE_FREE_TIER_CREDENTIAL_DEFAULT = "public"

# The one value of `OPENCODE_FREE_TIER_CREDENTIAL` that turns the anonymous
# slot off. Anything else reads as `public`
# (`config.settings.configured_opencode_free_tier_credential`), so this is the
# only spelling the Providers card has to recognise to know that a keyless
# OpenCode Zen cannot serve anything at all.
OPENCODE_FREE_TIER_CREDENTIAL_OPT_OUT = "key"

# What a FRESH install's Mythos, Fable, Opus and Sonnet routes point at (7.78.0).
#
# OpenCode Zen's free Muse Spark model. It answers on OpenCode's own anonymous
# credential with no key at all (7.34.0), so a new install can serve Claude
# Code's big tiers before the operator has added a single provider key.
# Spelled the way models.dev's registry and the free-tier catalogue spell it.
# The vendor rotates its free roster without notice; a withdrawn free model
# answers 401 "not supported", which is not a key problem.
#
# Written ONLY by a first start, into the `.env` it creates
# (`config.env_template.render_default_env`). It is deliberately NOT the
# `Settings` default of those four fields. A `.env` is written once and never
# back-filled, so an install first started before 7.2.0 has no `MODEL_MYTHOS`
# line at all (and one from before Fable has no `MODEL_FABLE` line): a changed
# code default would silently repoint every such install. Blank and absent both
# keep meaning "follow MODEL". `MODEL_HAIKU` and `MODEL` are not on this list.
FRESH_INSTALL_ROUTE_MODEL = "opencode/muse-spark-1.3-contributor-free"
FRESH_INSTALL_ROUTE_KEYS = (
    "MODEL_MYTHOS",
    "MODEL_FABLE",
    "MODEL_OPUS",
    "MODEL_SONNET",
)

# Multi-door web search orchestration, opt-in endpoint toggles, and HTTP MCP (8.26.0 / 8.27.0).
WEB_SEARCH_DOOR_MODE_VALUES: tuple[str, ...] = ("local", "passthrough", "auto")
WEB_SEARCH_DOOR_MODE_DEFAULT = "local"
WEB_SEARCH_TOOL_LOOP_MAX_STEPS_DEFAULT = 5
WEB_SEARCH_GEMINI_ENABLED_DEFAULT = True
WEB_SEARCH_CHAT_ENABLED_DEFAULT = True

# Opt-in standalone /v1/websearch adapter backed by ChatGPT/Codex OAuth (8.70.0, IV.24).
# Disabled by default so standalone search/tool loops never silently spend Codex
# subscription inference quotas.
CHATGPT_OAUTH_WEBSEARCH_ENABLED_DEFAULT = False

# Non-registry client attribution vocabulary mirrored from
# ``core.client_fingerprint`` (``config`` is a leaf package and may not import
# ``core``; ``tests/contracts/test_import_boundaries.py`` pins both sets and
# label maps equal in both directions).
NON_REGISTRY_HARNESS_LABELS: dict[str, str] = {
    "claude_agent_sdk": "Claude Agent SDK",
    "anthropic_sdk": "Anthropic SDK",
    "openai_sdk": "OpenAI SDK",
    "google_sdk": "Google GenAI SDK",
    "ai_sdk": "Vercel AI SDK",
    "script": "Script or curl",
    "unknown": "Unknown",
}
NON_REGISTRY_HARNESS_IDS: frozenset[str] = frozenset(NON_REGISTRY_HARNESS_LABELS)

# Programmatic SDK client ids that appear on the Coding agents page and can
# carry per-(harness, provider) wire-surface preferences (``harness_surfaces``).
# ``script`` and ``unknown`` remain non-selectable attribution buckets.
SDK_HARNESS_IDS: tuple[str, ...] = (
    "claude_agent_sdk",
    "anthropic_sdk",
    "openai_sdk",
    "google_sdk",
    "ai_sdk",
)
SELECTABLE_SDK_HARNESS_IDS: frozenset[str] = frozenset(SDK_HARNESS_IDS)

# Remote Control (/rc) defaults. Opt-in OFF by default so existing installs keep
# identical startup, routing, and Admin UI behaviour until explicitly enabled.
RC_ENABLED_DEFAULT = False
RC_PERMISSION_MODE_VALUES: tuple[str, ...] = ("ask", "auto_edits", "yolo")
RC_PERMISSION_MODE_DEFAULT = "ask"
RC_ALLOWED_DIRS_DEFAULT = ""
RC_MAX_SESSIONS_DEFAULT = 12
RC_TUNNEL_MODE_VALUES: tuple[str, ...] = (
    "off",
    "tailscale_serve",
    "tailscale_local",
    "cloudflare",
)
RC_TUNNEL_MODE_DEFAULT = "off"
RC_TAILSCALE_BINARY_DEFAULT = ""
RC_TAILSCALE_HOSTNAME_DEFAULT = ""
RC_CLOUDFLARE_BINARY_DEFAULT = ""
RC_CLOUDFLARE_TUNNEL_TOKEN_DEFAULT = ""
RC_CLOUDFLARE_PUBLIC_HOSTNAME_DEFAULT = ""
RC_SESSION_SECRET_DEFAULT = ""
RC_MESSAGING_ALERTS_DEFAULT = False
RC_REASONING_EFFORT_VALUES: tuple[str, ...] = (
    "off",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
    "auto",
)

# Media parameter recovery & translation (8.62.0).
MEDIA_PARAM_RECOVERY_MODE_DEFAULT = "lossless"
MEDIA_PARAM_RECOVERY_MODES: tuple[str, ...] = ("lossless", "strip_optional", "off")
MEDIA_APPROXIMATE_PARAM_MAPPING_DEFAULT = False
MEDIA_RETRY_AMBIGUOUS_POST_DEFAULT = False

# Opt-in chat inline attachment fallback (8.102.0). Off by default so chat
# requests remain byte-identical until explicitly enabled (IV.7).
CHAT_AUDIO_FALLBACK_MODE_OFF = "off"
CHAT_AUDIO_FALLBACK_MODE_ASR = "asr"
CHAT_AUDIO_FALLBACK_MODES: tuple[str, ...] = (
    CHAT_AUDIO_FALLBACK_MODE_OFF,
    CHAT_AUDIO_FALLBACK_MODE_ASR,
)
CHAT_AUDIO_FALLBACK_MODE_DEFAULT = CHAT_AUDIO_FALLBACK_MODE_OFF

CHAT_PDF_FALLBACK_MODE_OFF = "off"
CHAT_PDF_FALLBACK_MODE_OCR = "ocr"
CHAT_PDF_FALLBACK_MODES: tuple[str, ...] = (
    CHAT_PDF_FALLBACK_MODE_OFF,
    CHAT_PDF_FALLBACK_MODE_OCR,
)
CHAT_PDF_FALLBACK_MODE_DEFAULT = CHAT_PDF_FALLBACK_MODE_OFF

# Optional mapping of NVIDIA NIM Riva ASR model slugs to NVCF UUID function IDs
# (JSON object or comma-separated ``model=uuid`` entries).
NIM_ASR_FUNCTION_IDS_ENV = "NIM_ASR_FUNCTION_IDS"

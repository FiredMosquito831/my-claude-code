"""Ranges for the numeric limits, and what each end of a range means.

One table, read by three places that must agree: Settings clamps to it so the
server always starts, the admin manifest publishes it so a number input can
refuse before saving, and the validator quotes it back when someone is outside.
Three separate copies of "sensible" would drift, and the disagreement would show
up as a form that accepts a value the server then quietly changes.

Bounds are deliberately wide. They exist to rule out values that cannot work --
a zstd level the compressor rejects, a retry count that never tries -- not to
express a preference about how anyone should run their proxy.
"""

from dataclasses import dataclass

# zstd rejects anything above this outright, so a higher setting would fail on
# every single body write rather than merely compressing badly.
ZSTD_MAX_LEVEL = 22


@dataclass(frozen=True, slots=True)
class LimitRange:
    """Bounds for one numeric setting, with the reason a bound exists."""

    minimum: float
    maximum: float
    # What the low end means when it is a real value rather than a floor,
    # e.g. "0 waits indefinitely". Empty when the minimum is just a floor.
    minimum_note: str = ""

    def clamp(self, value: float) -> float:
        return min(max(value, self.minimum), self.maximum)

    def contains(self, value: float) -> bool:
        return self.minimum <= value <= self.maximum


HOUR = 3600.0
DAY = 86400.0

LIMIT_RANGES: dict[str, LimitRange] = {
    # --- how many tokens one answer may be ---------------------------------
    # The upper bound is the largest output limit anything in the models.dev
    # catalogue publishes, rounded up to a power of two. It is a sanity bound
    # on a hand-typed number, not an opinion about model capacity: a real
    # per-model limit is read from the model, never from this table.
    # 0 is the only value that means something other than a budget: it sends
    # no max_tokens at all when nothing published a limit, which is what an
    # operator on a provider that sizes its own answers wants. Its four
    # neighbours already read 0 as "off"; two adjacent boxes meaning different
    # things by the same number is the trap this removes.
    "max_output_tokens_unknown_default": LimitRange(
        0, 1_048_576, "0 sends no max_tokens when nothing published a limit"
    ),
    # The smallest allowance a request is sent with, bounded by the routed
    # model's own published limit. 0 applies no minimum, which is 6.46.0's
    # behaviour.
    "max_output_tokens_floor": LimitRange(0, 1_048_576, "0 applies no minimum"),
    # 0 lifts the head entirely. Needed because the field now ships set, and
    # a blank value resolves to the default rather than to "unset".
    "max_output_tokens_ceiling": LimitRange(
        0, 1_048_576, "0 lifts the ceiling entirely"
    ),
    # 0 turns the reservation off, which is only sane if you trust FCC's token
    # count to match the upstream's exactly.
    "max_output_tokens_context_margin": LimitRange(
        0, 65_536, "0 reserves nothing for the prompt"
    ),
    # 0 restores the pre-floor behaviour: any positive headroom is sent, however
    # small. The upper bound is the same catalogue-wide output maximum used
    # above -- a floor larger than that would reject every bounded request.
    "max_output_tokens_context_floor": LimitRange(
        0, 1_048_576, "0 sends any positive headroom, however small"
    ),
    # 0 lets thinking take the whole output allowance, which is the
    # unreconciled behaviour this setting exists to remove.
    "reasoning_answer_floor_max": LimitRange(
        0, 1_048_576, "0 leaves no tokens reserved for the answer"
    ),
    # The per-profile last resort, reached only when nothing published a limit
    # for the routed model *and* the client sent no max_tokens of its own.
    "anthropic_default_max_output_tokens": LimitRange(
        0, 1_048_576, "0 sends no max_tokens at all"
    ),
    # --- when to stop waiting ---------------------------------------------
    "fallback_first_token_timeout": LimitRange(
        0.0, HOUR, "0 waits indefinitely for the first token"
    ),
    "fallback_total_timeout": LimitRange(0.0, DAY, "0 disables the budget"),
    "fallback_attempt_share_floor": LimitRange(
        0.0, HOUR, "0 divides the budget equally with no floor"
    ),
    "fallback_stall_timeout": LimitRange(
        0.0, HOUR, "0 allows an unlimited pause mid-answer"
    ),
    "fallback_eject_after_failures": LimitRange(0, 1_000, "0 never benches a model"),
    "fallback_eject_seconds": LimitRange(0.0, DAY),
    # A provider has to be allowed to try once, so the floor is 1 attempt.
    "provider_retry_attempts": LimitRange(1, 20),
    "stream_early_retry_attempts": LimitRange(1, 20),
    "stream_midstream_recovery_attempts": LimitRange(0, 20, "0 disables recovery"),
    # Above a few seconds the holdback is no longer a recovery window, it is
    # just latency the client cannot explain.
    "stream_commit_holdback_seconds": LimitRange(
        0.0, 30.0, "0 commits the first chunk immediately"
    ),
    # A character count, not a byte cap: the buffer's own 65,536-byte ceiling
    # still ends the window whatever this says, so a model that writes a novel
    # in one frame cannot be held indefinitely.
    "stream_commit_holdback_chars": LimitRange(
        0, 8_192, "0 uses the holdback clock alone"
    ),
    # How often the Usage page re-reads a provider's own usage route. 0 is the
    # only value that means something other than "this often": it turns the
    # automatic refresh off and leaves the page on demand only, which is how
    # 8.5.0 shipped. The floor is ten seconds because below it MCC would ask
    # the two OAuth routes faster than any implementation this was researched
    # against does, and the ceiling is an hour because above it the feature is
    # indistinguishable from "off" while still spending requests -- the page's
    # own stale bound is 30 minutes.
    "usage_auto_refresh_seconds": LimitRange(
        0.0, HOUR, "0 turns the automatic refresh off (Read now only)"
    ),
    # An hour of silence before the first keepalive is already longer than any
    # client idle timer this was built for; above it the setting is "off" by
    # another name.
    "stream_keepalive_idle_seconds": LimitRange(0.0, HOUR, "0 never sends one"),
    # A floor, not a preference: at 0 the keepalive would be written in a
    # tight loop for as long as the stream stayed silent.
    "stream_keepalive_interval_seconds": LimitRange(1.0, HOUR),
    "stream_keepalive_max_seconds": LimitRange(
        0.0, DAY, "0 keeps a silent stream alive for as long as it is open"
    ),
    "rate_limit_cooldown_seconds": LimitRange(0.0, DAY, "0 does not pause"),
    # The ceiling on a wait a provider published in a header. A day, because
    # that is already the bound on the only other host-stated number MCC
    # obeys, and because a ceiling above the longest wait it could ever cap
    # is indistinguishable from having none.
    "rate_limit_cooldown_max_seconds": LimitRange(0.0, DAY, "0 applies no ceiling"),
    # The proactive per-provider pace. 0 is the default and the only value that
    # means something other than a rate. The ceiling is a sanity bound on a
    # hand-typed number: above it the window can no longer be the thing that
    # holds a request back, so it is indistinguishable from 0 while still
    # costing a queue.
    "provider_rate_limit": LimitRange(0, 100_000, "0 applies no proactive limit"),
    # A sweep of 57 providers is 57 upstream fetches; a day is the longest
    # interval that still counts as "kept current". 0 is the only value that
    # means something other than an interval, and the loop enforces its own
    # 300-second floor above it -- a clamp here could not express both.
    "model_discovery_refresh_seconds": LimitRange(
        0.0, DAY, "0 turns the background catalogue refresh off"
    ),
    # Below this a cooldown is not worth spending a chain slot on; the ceiling
    # is ten minutes, past which nothing would ever be stepped over.
    "fallback_cooldown_step_over_floor": LimitRange(
        0.0, 600.0, "0 steps over any cooldown at all"
    ),
    # Backoff between a provider's own retries. 0 retries immediately, which
    # is a real choice for a local runtime that has no rate limit to respect.
    "provider_retry_backoff_base_seconds": LimitRange(
        0.0, 60.0, "0 retries immediately"
    ),
    "provider_retry_backoff_max_seconds": LimitRange(0.0, HOUR),
    "provider_retry_backoff_jitter_seconds": LimitRange(
        0.0, 60.0, "0 makes every client retry in lockstep"
    ),
    # --- how much of a tool result to keep ---------------------------------
    # Longest a single Read/Grep/Glob result may be before a trim rule looks at
    # it. 0 would mean "consider everything", which is exactly the setting most
    # likely to hurt an answer, so the floor is deliberately not 0: the smallest
    # accepted threshold still leaves room for a head, a tail and the marker
    # that explains the hole between them. The ceiling is the point past which
    # no realistic tool result would ever qualify.
    "tool_result_trim_threshold_chars": LimitRange(2_000, 10_000_000),
    # Kept from each end of a trimmed body. 0 is allowed and means "keep no
    # head" / "keep no tail" -- a real choice for Glob, where the tail is as
    # informative as the head. The ceiling matches the threshold ceiling; the
    # transform itself refuses any combination that would not shrink the body.
    "tool_result_trim_keep_head_chars": LimitRange(
        0, 10_000_000, "0 keeps nothing before the elision"
    ),
    "tool_result_trim_keep_tail_chars": LimitRange(
        0, 10_000_000, "0 keeps nothing after the elision"
    ),
    # Newest attributable results never trimmed.
    "tool_result_trim_protect_recent_results": LimitRange(
        0, 1_000, "0 leaves even the result the model just received trimmable"
    ),
    # --- what to keep ------------------------------------------------------
    "request_log_max_rows": LimitRange(0, 100_000_000, "0 keeps every request"),
    "request_log_text_max_chars": LimitRange(0, 10_000_000, "0 stores no text"),
    "request_log_wire_body_max_chars": LimitRange(
        0, 1_000_000, "0 stores the knobs only, with no message or tool structure"
    ),
    "request_log_tool_argument_max_chars": LimitRange(
        0, 10_000_000, "0 disables the bound; nothing is ever truncated"
    ),
    "request_log_compression_level": LimitRange(1, ZSTD_MAX_LEVEL),
    # Longest edge of a stored image thumbnail. The ceiling is a full-HD edge:
    # past that it stops being a thumbnail and starts being the original.
    "request_log_image_max_pixels": LimitRange(
        0, 1920, "0 records that an image arrived without storing any pixels"
    ),
    # Below a few hundred a burst drops records; the queue is a buffer, not a
    # throttle.
    "request_log_queue_max_size": LimitRange(100, 10_000_000),
    # Graceful shutdown budget for one server generation, and since 6.41.0 the
    # bound on the whole stop: the drain, the response cleanup, the provider
    # close and the lifespan all measure against this one deadline, and the
    # process hard-exits a few seconds past it. The floor is 1s because uvicorn
    # treats 0 as an immediate, no-drain shutdown rather than "wait forever".
    # The ceiling is 600s: above that a stop stops being a budget and becomes
    # the hang this bound exists to end -- an operator waiting ten minutes for a
    # tray restart has a broken product, whatever the number says.
    "server_graceful_shutdown_seconds": LimitRange(
        1.0,
        600.0,
        "1s minimum drain before connections are force-closed; uvicorn treats 0 as immediate shutdown, not infinite",
    ),
    # How long another server's heartbeat must have been silent before this
    # install will call it stale. The floor is 60s -- the request log touches a
    # session row every 30 seconds, so anything below two missed beats would
    # call a healthy server stale on a slow disk. The ceiling is a day, past
    # which the answer is always "leave it alone", which is what ``report``
    # already does.
    "server_stale_session_seconds": LimitRange(
        60.0,
        86400.0,
        "60s minimum: the session heartbeat is every 30s, so less than two missed beats proves nothing",
    ),
    # A launcher's one cold-start fetch of a harness catalogue document. The
    # floor is 1s because ``urlopen(timeout=0)`` fails before the connection is
    # made rather than waiting indefinitely, so 0 here would mean "never build a
    # missing document" -- exactly the deadlock this budget exists to end. The
    # ceiling is an hour: a value larger than that is a hang, not a budget.
    "catalogue_fetch_timeout_seconds": LimitRange(
        1.0,
        HOUR,
        "1s minimum; 0 would fail the fetch outright rather than wait forever",
    ),
    # --- desktop tray/window process (mcc-desktop) --------------------------
    # mcc-desktop is a separate process from the server; it reads these via
    # get_settings() once, at launch, so a change here applies to the next
    # tray start, not to one already running.
    #
    # The tight poll used while waiting for a spawned server to become
    # healthy. Below the floor this becomes a busy loop; above a couple of
    # seconds "tight" stops meaning anything.
    "desktop_health_check_interval": LimitRange(
        0.05, 5.0, "0.05s floor keeps this from becoming a busy loop"
    ),
    # How long to wait for a spawned mcc-server child to answer healthy before
    # giving up and reporting a start failure.
    "desktop_server_start_timeout": LimitRange(1.0, 300.0),
    # Extra start attempts after the first. 0 is the old single-attempt
    # behaviour and is a legitimate thing to want; the ceiling stops a typo
    # from turning a start into an hour of probing before the window says
    # anything at all.
    "desktop_server_start_retries": LimitRange(0, 20),
    # Timeout for one loopback call to the server's admin API.
    "desktop_admin_request_timeout": LimitRange(0.5, 60.0),
    # How often the tray polls the activation file that a second launch
    # writes to say "show my window". The floor keeps this from becoming a
    # busy loop; the file-based doorbell design already tolerates a slow poll.
    "desktop_activation_poll_seconds": LimitRange(
        0.1, HOUR, "0.1s floor keeps this from becoming a busy loop"
    ),
    # How often the tray's background thread probes the server for the
    # ongoing health monitor (distinct from the tight startup poll above).
    "desktop_health_poll_seconds": LimitRange(
        0.5, HOUR, "0.5s floor keeps this from becoming a busy loop"
    ),
    # Consecutive failed health probes before the tray reports an outage. The
    # floor is 1 (report on the first failed probe); this is what keeps a
    # self-update restart -- one or two missed probes while the server
    # replaces its own process -- from being read as death.
    "desktop_health_failure_threshold": LimitRange(1, 1_000),
    # How often a reconnecting client re-reads the status document. Each
    # re-read runs a short-lived mcc-desktop --print-status, so the 5s floor is
    # about not turning a reconnect into a process storm; the ceiling is an
    # hour because a value larger than any reconnect budget simply switches the
    # behaviour off, which is a legitimate thing to want.
    "desktop_reconnect_restatus_seconds": LimitRange(
        5.0, HOUR, "5s floor keeps a reconnect from becoming a process storm"
    ),
    # Desktop window size, in CSS pixels, for the app-mode/embedded window.
    # The floor keeps the dashboard usable; the ceiling is an 8K edge, past
    # which this stops being a window size and starts being a typo.
    # The longest edge an outbound image may have. The ceiling is an 8K edge,
    # past which this stops being a resize target and starts being a typo; 0
    # is the sentinel that turns resizing off rather than a size of nothing.
    "image_max_long_edge": LimitRange(0, 7680, "0 sends the client's image untouched"),
    # JPEG quality for an opt-in re-encode. 0 is the sentinel meaning "never
    # change the format"; the floor of the real range is 1 and 100 is JPEG's
    # own maximum.
    "image_jpeg_quality": LimitRange(0, 100, "0 never re-encodes"),
    "desktop_window_width": LimitRange(640, 7680),
    "desktop_window_height": LimitRange(480, 4320),
    # The desktop app's lifecycle tick: how often it checks the server and,
    # when the server is dead, how often it starts one (decision Q4). The 1s
    # floor is not a policy, it is a guard against turning the loop into a
    # process storm; the ceiling is an hour, past which a window that "never
    # gives up" would be indistinguishable from one that has.
    "desktop_tick_seconds": LimitRange(
        1.0, HOUR, "1s floor keeps the lifecycle loop from becoming a storm"
    ),
    # The shortest gap between two starts. Equal to the tick by default;
    # raising it is how an operator whose server fails on start slows the
    # retries without slowing the health check.
    "desktop_start_backoff_seconds": LimitRange(1.0, HOUR),
    # How long one /health probe may take before it counts as no answer. The
    # floor is a tenth of a second because a loopback probe that has not
    # answered in that time is answering something else; the ceiling is a
    # minute, past which the probe outlives the tick it is inside.
    "desktop_health_probe_timeout": LimitRange(0.1, 60.0),
    # How long an unidentified holder may keep the port before the window
    # calls it a conflict. 0 means "report it at once", which is the right
    # setting on a machine where the port is never anyone else's.
    "desktop_foreign_grace_seconds": LimitRange(
        0.0, HOUR, "0 reports a conflict on the first unidentified holder"
    ),
    # How long the desktop app leaves a server of its own alone after it last
    # answered, whatever a later health check says. 0 restores the pre-7.26.0
    # behaviour: one missed check is enough to start a replacement. The upper
    # bound is an hour because the trade is the operator's -- a longer grace
    # is a server that genuinely wedges being restarted later.
    "desktop_busy_grace_seconds": LimitRange(
        0.0, HOUR, "0 restarts on the first missed check, as before 7.26.0"
    ),
    # How long the desktop app waits for one --print-status before painting
    # something anyway. Out of the shell's binary in 6.61.0: it decides whether
    # a slow machine gets a window at all.
    "desktop_status_wall_seconds": LimitRange(1.0, 600.0),
    # How often the server measures its own event loop. The floor is 10 ms
    # because a beat faster than that measures the beat rather than the loop;
    # the ceiling is ten seconds because a beat slower than the shortest client
    # probe timeout cannot notice a hold before somebody else does.
    "health_heartbeat_interval_ms": LimitRange(10.0, 10_000.0),
    # How late the loop has to be before /health marks itself busy. 0 turns the
    # marker off without touching the measurement.
    "health_busy_lag_ms": LimitRange(
        0.0, 60_000.0, "0 never marks an answer busy, however late the loop is"
    ),
    # How still a request has to be before the watchdog writes its stack down.
    # The floor is 0 -- which stops the reporting, not the registry -- and the
    # ceiling is a day, because a request that has been silent for longer than
    # that is a fact about a process, not about a request.
    "request_watchdog_stall_seconds": LimitRange(
        0.0, 86_400.0, "0 reports nothing; /admin/api/tasks/stacks still answers"
    ),
    # How often it looks. The floor is one second because a watchdog that runs
    # more often than that is measuring itself, and the ceiling is an hour
    # because a check slower than that cannot see a stall the operator can.
    "request_watchdog_interval_seconds": LimitRange(1.0, 3_600.0),
    # How large logs/stuck-requests.jsonl may grow before it rotates, in MB.
    # 0 writes no file at all; the ceiling is a gigabyte, which is far more
    # than any stall record set can honestly need.
    "request_watchdog_log_max_mb": LimitRange(
        0.0, 1_024.0, "0 writes no JSONL; the WARNING line in server.log stays"
    ),
    # The largest file a media request may upload (7.95.0). 0 sets no limit of
    # MCC's own; the ceiling is the media store cap's, a sanity bound on a
    # hand-typed number and not an opinion about any provider's limit.
    "media_upload_max_mb": LimitRange(
        0.0, 10_000_000.0, "0 sets no limit; the provider's own applies"
    ),
    # The spacing of the keyless DuckDuckGo hop's requests (7.119.0). 0 waits
    # for nothing; the hour is a sanity bound on a hand-typed number, the same
    # one the watchdog interval uses, not an opinion about DuckDuckGo.
    "websearch_legacy_min_interval_seconds": LimitRange(
        0.0, 3_600.0, "0 sends the requests back to back"
    ),
    # Dedicated bench duration for exhausted search keys (402 / 432 / 433 /
    # search quota refusals, 8.33.0). 0 disables quota benching; 86400 caps
    # hand-typed values at one day without interfering with 429 windows.
    "web_search_quota_cooldown_seconds": LimitRange(
        0.0, 86_400.0, "0 disables quota benching; default 1800s (30 min)"
    ),
    "web_search_cache_ttl_seconds": LimitRange(
        0, 3_600, "0 disables search deduplication cache; default 60s"
    ),
    "web_search_tool_loop_max_steps": LimitRange(
        1, 25, "bounds multi-door web search tool loop steps"
    ),
    "rc_max_sessions": LimitRange(1, 64, "1 session minimum; 64 maximum"),
}


def range_for(settings_attr: str | None) -> LimitRange | None:
    """Return the range for a settings attribute, if it has one."""

    if settings_attr is None:
        return None
    return LIMIT_RANGES.get(settings_attr)


def describe_range(limit: LimitRange, *, unit: str = "") -> str:
    """Return a short human range, for a field description or an error."""

    def fmt(value: float) -> str:
        return str(int(value)) if float(value).is_integer() else str(value)

    suffix = f" {unit}" if unit else ""
    text = f"{fmt(limit.minimum)} to {fmt(limit.maximum)}{suffix}"
    if limit.minimum_note:
        text = f"{text} ({limit.minimum_note})"
    return text

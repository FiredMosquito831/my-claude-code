"""The one durable home for what MCC has learned about a host.

``~/.mcc/learned_facts.json``, one document, written atomically, loaded once at
startup into the in-memory shapes that already exist. This is an adapter, not a
rewrite: :class:`~my_claude_code.providers.recovery.memory.RecoveryMemory` keeps
its exact public API and every consumer of it is untouched -- a provider asks
the store for a memory instead of constructing an empty one, and the memory
calls back here when it learns something.

Why not the request-log database, which is already durable:

1. ``RequestLog.clear()`` deletes the image-blob rows, and the dashboard has a
   button for it. A learned fact must not be collateral damage of "Clear log".
2. Retention prunes orphaned blobs, so time destroys it too.
3. ``core`` may not import ``config``, and the store keys on provider ids that
   only ``config.provider_registry`` knows.
4. The log has a background writer with a bounded queue; a fact learned during
   shutdown could be dropped at the queue limit. An ``os.replace`` cannot be
   half-written.

**Persistence is opt-in and off until :meth:`LearnedFactStore.enable_persistence`
is called.** A store nobody pointed at a file is an ordinary in-memory store,
which is what every test and every embedded use gets; only the application
runtime turns writing on, and it does so at exactly one place.
"""

import asyncio
import contextlib
import json
import threading
from collections.abc import Iterable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from loguru import logger

from my_claude_code.config.atomic_json import write_json_document_atomically_if_changed
from my_claude_code.config.paths import learned_facts_path

from .facts import (
    ALLOWED_FACT_KINDS,
    DOCUMENT_VERSION,
    FACT_EFFORT_ENUM,
    FACT_EFFORT_VALUE_REJECTED,
    FACT_HISTORY_THINKING_REJECTED,
    FACT_MODEL_WITHHELD,
    FACT_MODELS_ETAG,
    FACT_OUTPUT_CAP,
    FACT_REASONING_CHANNEL,
    FACT_REASONING_FIELD_REJECTED,
    FACT_RESPONSES_REASONING_ITEM_REJECTED,
    FACT_RESPONSES_TOOL_CHOICE_AUTO_ONLY,
    FACT_RESPONSES_TOOL_NAME_MAX_LENGTH,
    FACT_RESPONSES_TOOL_SCHEMA_KEYWORD,
    FACT_RESPONSES_TOOLS_MAX_COUNT,
    FACT_STREAM_USAGE_UNSUPPORTED,
    FACT_STRUCTURED_OUTPUT_UNSUPPORTED,
    FACTS_KEY,
    MAX_FACT_ROWS,
    PROVIDER_WIDE_MODEL_ID,
    SOURCE_OBSERVATION,
    SOURCE_PROBE,
    SOURCE_REJECTION,
    VERSION_KEY,
    FactSink,
    LearnedFact,
    bounded_evidence,
    document_version_of,
    fact_from_row,
    parse_timestamp,
    superseded_kinds,
    utc_now_iso,
)
from .memory import RecoveryMemory
from .reasoning_reject import complaint_is_about_the_body

#: The reasoning field of the Anthropic Messages dialect, as its learner
#: records it in a fact's ``detail``.
_ANTHROPIC_THINKING_FIELD = "thinking"

#: How long a burst of newly learned facts is allowed to coalesce before the
#: document is rewritten. A learned fact must never make a request wait on a
#: disk write, and a chain of 400s across a fallback ladder can produce several
#: within the same second.
FLUSH_DEBOUNCE_SECONDS = 5.0

#: F-MEM-4: the longest a synchronous ``flush()`` waits for a debounced write
#: already in flight before giving up *this* attempt. Loop callers use
#: ``flush_async`` (R02), which awaits the same write on the loop without
#: blocking it; this bound belongs to the synchronous consumer only. A local
#: atomic write is a few milliseconds; 2 s is generous for a slow disk under
#: load and short enough that a stalled write cannot hold a sync caller for
#: its whole duration. Giving up never drops the facts: they stay in memory
#: marked dirty and the debounce task (or the next flush / ``close``) writes
#: the same document.
FLUSH_WRITE_WAIT_SECONDS = 2.0


class LearnedFactStore:
    """Every learned fact this process holds, and how they reach the disk."""

    def __init__(
        self,
        *,
        path: Path | None = None,
        flush_debounce_seconds: float = FLUSH_DEBOUNCE_SECONDS,
        flush_wait_seconds: float = FLUSH_WRITE_WAIT_SECONDS,
    ) -> None:
        self._path = path
        self._debounce = max(0.0, flush_debounce_seconds)
        self._flush_wait = max(0.0, flush_wait_seconds)
        # Owned by the event loop: every write below runs on it, and a worker
        # thread is only ever handed an immutable snapshot of it.
        self._facts: dict[tuple[str, str, str, str], LearnedFact] = {}
        self._dirty = False
        self._flush_task: asyncio.Task[None] | None = None
        #: The write a debounced flush handed to a worker and is still waiting
        #: on -- or one ``flush_async`` started. ``close`` awaits it rather
        #: than racing it to the file, and the next serialised writer waits
        #: for it before taking its own snapshot.
        self._write_in_flight: asyncio.Future[bool | None] | None = None
        #: Set by that worker's own thread the moment its write is finished.
        #: A synchronous ``flush`` waits on this bounded event (off the loop;
        #: a blocking wait cannot be cancelled); the loop-facing
        #: ``flush_async`` awaits the future instead.
        self._write_finished_event: threading.Event | None = None
        #: R02: one serialised writer step at a time across awaits. Both the
        #: debounced task and ``flush_async`` take it around "await the write
        #: in flight -> snapshot -> start the write"; it is released as soon as
        #: the write is started and the returned in-flight future carries the
        #: wait for that write to finish. Serialising snapshot + start is what
        #: keeps an older snapshot from being installed after a newer one, now
        #: that the loop-facing path no longer blocks the loop while it waits.
        #: (The comment used to say the lock covered "write -> await that
        #: write"; it does not -- PR556-C-3.)
        self._write_lock = asyncio.Lock()
        self._memories: dict[str, RecoveryMemory] = {}

    # -- lifecycle ------------------------------------------------------

    @property
    def path(self) -> Path | None:
        """Where this store writes, or ``None`` while it is memory-only."""

        return self._path

    def enable_persistence(self, path: Path | None = None) -> None:
        """Point this store at a file and read whatever is already there."""

        self._path = path if path is not None else learned_facts_path()
        self.load()

    def load(self) -> None:
        """Read the document, treating every failure as "nothing learned yet".

        A corrupt or unreadable file is a decline, never a startup failure: the
        worst honest outcome is that MCC re-pays one 400 per model, which is
        exactly what 6.51.0 did on every restart.
        """

        path = self._path
        if path is None:
            return
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return
        except OSError as exc:
            logger.warning("LEARNED FACTS: cannot read {}: {}", path, exc)
            return
        if not raw.strip():
            return
        try:
            document = json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.warning("LEARNED FACTS: cannot parse {}: {}", path, exc)
            return
        self.load_document(document)

    def load_document(self, document: object) -> None:
        """Adopt a parsed document, dropping every row it cannot use."""

        if not isinstance(document, Mapping):
            logger.warning("LEARNED FACTS: top-level JSON value is not an object")
            return
        rows = document.get(FACTS_KEY)
        if not isinstance(rows, list):
            logger.warning("LEARNED FACTS: '{}' is not a list; ignoring it", FACTS_KEY)
            return
        # The migration is a read-time drop, not a rewrite: the next flush
        # writes the current version out, so an older document is upgraded by
        # being adopted rather than by a separate pass that could half-finish.
        stored_version = document_version_of(document)
        superseded = superseded_kinds(stored_version)
        dropped = 0
        superseded_rows = 0
        unknown_kinds: set[str] = set()
        about_the_body: list[str] = []
        for row in rows:
            fact = fact_from_row(row)
            if fact is None:
                dropped += 1
                if isinstance(row, Mapping):
                    kind = str(row.get("fact_kind") or "")
                    if kind and kind not in ALLOWED_FACT_KINDS:
                        unknown_kinds.add(kind)
                continue
            if fact.fact_kind in superseded:
                superseded_rows += 1
                continue
            if _learned_from_the_body(fact):
                about_the_body.append(f"{fact.provider_id}/{fact.model_id}")
                continue
            self._facts[fact.key] = fact
        if about_the_body:
            # Rewritten without them at the next flush -- at the latest the
            # one ``close`` runs -- like any other change to the store.
            self._dirty = True
            logger.info(
                "LEARNED FACTS: forgot {} reasoning refusal(s) learned from a 400 "
                "that faulted the request body, not the model ({}); the model "
                "never refused it",
                len(about_the_body),
                ", ".join(sorted(about_the_body)),
            )
        if superseded_rows:
            logger.info(
                "LEARNED FACTS: document is version {} (this build writes {}); "
                "dropped {} row(s) of kind(s) {} that the older shape could not "
                "state precisely -- they will be relearned at most once per model",
                stored_version,
                DOCUMENT_VERSION,
                superseded_rows,
                ", ".join(sorted(superseded)),
            )
        if dropped:
            logger.warning(
                "LEARNED FACTS: dropped {} unusable row(s){}",
                dropped,
                (
                    f"; unknown fact kinds: {', '.join(sorted(unknown_kinds))}"
                    if unknown_kinds
                    else ""
                ),
            )
        logger.info("LEARNED FACTS: loaded {} fact(s)", len(self._facts))

    async def close(self) -> None:
        """Cancel any pending debounce and write once, on the way out."""

        task = self._flush_task
        self._flush_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        write = self._write_in_flight
        if write is not None and not write.done():
            # Cancelling the timer does not stop a write already handed to a
            # worker: it would finish anyway, possibly after the final write
            # below, and put an older document back on disk. ``wait`` never
            # raises the write's own outcome; ``_write_finished`` handles that.
            await asyncio.wait({write})
        # R02: the final write is the same serialised, worker-thread write the
        # loop-facing flush uses -- no synchronous disk write on the loop.
        await self.flush_async()

    # -- reads ----------------------------------------------------------

    def all_facts(self) -> tuple[LearnedFact, ...]:
        """Every stored fact, stale ones included."""

        return tuple(self._facts.values())

    def facts_for_provider(self, provider_id: str) -> tuple[LearnedFact, ...]:
        """Every fact about one provider, stale ones included."""

        return tuple(
            fact for fact in self._facts.values() if fact.provider_id == provider_id
        )

    def facts_for_model(
        self, provider_id: str, model_id: str
    ) -> tuple[LearnedFact, ...]:
        """Every fact about one model, stale ones included."""

        return tuple(
            fact
            for fact in self._facts.values()
            if fact.provider_id == provider_id and fact.model_id == model_id
        )

    def fresh_facts_for_provider(
        self, provider_id: str, *, now: datetime | None = None
    ) -> tuple[LearnedFact, ...]:
        """Only the facts that are still applied."""

        moment = now or datetime.now(UTC)
        return tuple(
            fact
            for fact in self.facts_for_provider(provider_id)
            if not fact.is_stale(moment)
        )

    # -- writes ---------------------------------------------------------

    def record(
        self,
        provider_id: str,
        model_id: str,
        fact_kind: str,
        value: Any,
        *,
        source: str = SOURCE_REJECTION,
        detail: str = "",
        evidence: str = "",
    ) -> LearnedFact | None:
        """Establish or re-confirm one fact, and schedule a write.

        ``learned_at`` is never touched again after the first time: the two
        timestamps answer different questions, and a re-confirmation that
        overwrote the first one would make a fact MCC has believed for a month
        look like it was discovered a second ago.
        """

        provider_id = provider_id.strip()
        model_id = model_id.strip()
        if not provider_id or not model_id or fact_kind not in ALLOWED_FACT_KINDS:
            logger.debug(
                "LEARNED FACTS: refusing an unusable fact provider={} model={} kind={}",
                provider_id,
                model_id,
                fact_kind,
            )
            return None
        now_iso = utc_now_iso()
        excerpt = bounded_evidence(evidence)
        key = (provider_id, model_id, fact_kind, detail)
        existing = self._facts.get(key)
        if existing is not None:
            fact = existing.confirmed(value=value, evidence=excerpt, now_iso=now_iso)
        else:
            fact = LearnedFact(
                provider_id=provider_id,
                model_id=model_id,
                fact_kind=fact_kind,
                value=value,
                learned_at=now_iso,
                last_confirmed_at=now_iso,
                source=source,
                detail=detail,
                evidence=excerpt,
            )
        self._facts[key] = fact
        self._evict_if_over_capacity()
        self.schedule_flush()
        return fact

    def retire_model(self, provider_id: str, model_id: str) -> int:
        """Stop applying a vanished model's facts, without deleting them.

        A model that disappeared from a provider's catalogue took its
        deployment with it, and a cap measured against a deployment that is
        gone is not evidence about whatever replaces it. The rows stay so the
        page can still say what MCC used to believe.
        """

        retired = 0
        for key, fact in list(self._facts.items()):
            if fact.provider_id != provider_id or fact.model_id != model_id:
                continue
            if fact.retired:
                continue
            self._facts[key] = replace(fact, retired=True)
            retired += 1
        if retired:
            self.schedule_flush()
        return retired

    def forget(
        self,
        provider_id: str,
        model_id: str,
        fact_kind: str = "",
        detail: str | None = None,
    ) -> int:
        """Forget one row, or every row about one model.

        ``detail`` (7.98.0) narrows a kind to one subject -- one media request
        field among several a model's host named. ``None``, the default,
        forgets every row of the kind, exactly as before it existed.
        """

        removed = [
            key
            for key, fact in self._facts.items()
            if fact.provider_id == provider_id
            and fact.model_id == model_id
            and (not fact_kind or fact.fact_kind == fact_kind)
            and (detail is None or fact.detail == detail)
        ]
        for key in removed:
            del self._facts[key]
        if removed:
            logger.info(
                "LEARNED FACTS: forgot {} fact(s) for {}/{}{}",
                len(removed),
                provider_id,
                model_id,
                f" ({fact_kind})" if fact_kind else "",
            )
            self._resync_memories()
            self.schedule_flush()
        return len(removed)

    def forget_provider(self, provider_id: str) -> int:
        """Forget everything learned about one provider."""

        removed = [
            key for key, fact in self._facts.items() if fact.provider_id == provider_id
        ]
        for key in removed:
            del self._facts[key]
        if removed:
            logger.info(
                "LEARNED FACTS: forgot {} fact(s) for provider {}",
                len(removed),
                provider_id,
            )
            self._resync_memories()
            self.schedule_flush()
        return len(removed)

    def forget_all(self) -> int:
        """Forget every learned fact this process holds."""

        count = len(self._facts)
        self._facts.clear()
        if count:
            logger.info("LEARNED FACTS: forgot all {} fact(s)", count)
            self._resync_memories()
            self.schedule_flush()
        return count

    # -- flushing -------------------------------------------------------

    def as_document(self) -> dict[str, Any]:
        """The exact document this store would write."""

        return _document_of(tuple(self._facts.values()))

    def schedule_flush(self) -> None:
        """Mark the document dirty and coalesce a write onto a short timer."""

        self._dirty = True
        if self._path is None or self._debounce <= 0:
            return
        if self._flush_task is not None and not self._flush_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No loop: a synchronous caller, or shutdown. ``flush`` still runs
            # from ``close``, so nothing is lost -- it is simply not debounced.
            return
        self._flush_task = loop.create_task(self._flush_after_debounce())

    async def _flush_after_debounce(self) -> None:
        # The facts belong to the event loop, which is the thread that records
        # and forgets them. A worker that iterated the live dict could meet one
        # of those writes mid-iteration -- "dictionary changed size during
        # iteration" -- so the loop takes the snapshot, one tuple of immutable
        # rows, and the worker only renders and writes it.
        #
        # R02: the snapshot and the start of its write happen under
        # ``_write_lock`` after the write already in flight has been awaited
        # through the loop (``_serialised_write``), so an older snapshot can
        # never be installed after a newer one.
        while True:
            await asyncio.sleep(self._debounce)
            write = await self._serialised_write()
            if write is None:
                return
            await asyncio.wait({write})
            if _write_failed(write):
                # Already re-marked dirty and logged once; the next fact, or
                # ``close``, writes it. Not retried on a timer here: a disk
                # that refuses one write would refuse the next one too.
                return
            if not self._dirty:
                return
            # Something was learned while the write was in flight. Its own
            # ``schedule_flush`` found this task still running and left it to
            # us, so go round again rather than leave it unwritten.

    def _take_snapshot(self) -> tuple[Path, tuple[LearnedFact, ...]] | None:
        """What to write and where, taken on the caller's thread; clears dirty."""

        if not self._dirty or self._path is None:
            return None
        self._dirty = False
        return self._path, tuple(self._facts.values())

    def _start_write(
        self, path: Path, facts: tuple[LearnedFact, ...]
    ) -> asyncio.Future[bool | None]:
        finished = threading.Event()
        self._write_finished_event = finished
        write = asyncio.ensure_future(
            asyncio.to_thread(_persist_facts_when_done, path, facts, finished)
        )
        self._write_in_flight = write
        write.add_done_callback(self._write_finished)
        return write

    def _write_finished(self, write: asyncio.Future[bool | None]) -> None:
        """On the loop, before anything awaiting the write wakes."""

        if self._write_in_flight is write:
            self._write_in_flight = None
        if write.cancelled():
            self._dirty = True
            return
        exc = write.exception()
        if exc is not None:
            # ``_persist_facts`` catches what a write can raise; this is the
            # net under it, so the task never ends on an exception nobody reads.
            logger.warning(
                "LEARNED FACTS: cannot write {}: {}: {}",
                self._path,
                type(exc).__name__,
                exc,
            )
            self._dirty = True
            return
        if write.result() is None:
            self._dirty = True

    def _wait_for_the_write_in_flight(self) -> bool:
        """Let a debounced write finish before this flush writes its own.

        The worker holds an OLDER snapshot of the same document. Without this
        wait the two writes overlap and, whichever replace ran last, the other
        writer's bytes could be replaced by the older document a moment later
        -- and the flush would have returned claiming its document was durable.
        ``close`` and ``flush_async`` await :attr:`_write_in_flight` through
        the loop; this synchronous path cannot await a loop-owned future from
        a sync caller, so it waits on the worker's completion event, set on
        the worker's thread just before the asyncio future can complete. That
        wait is bounded by one local file write, which is what the flush's own
        write costs.

        F-MEM-4: the wait is now bounded by :data:`FLUSH_WRITE_WAIT_SECONDS`
        (``flush_wait_seconds``) instead of waiting forever. Returns True when
        no write is in flight (or it finished in time) and the caller may
        write; on timeout it returns False after marking the store dirty and
        arranging another flush, so the facts are never dropped -- only this
        synchronous write waits for a later one. (R02: an event-loop caller
        uses ``flush_async`` instead, which awaits the write without blocking
        the loop.)
        """

        if self._write_in_flight is None:
            return True
        finished = self._write_finished_event
        if finished is None:
            return True
        if finished.wait(self._flush_wait):
            return True
        self._dirty = True
        logger.warning(
            "LEARNED FACTS: the write in flight to {} did not finish within "
            "{:.1f} s; the change stays pending for the next flush",
            self._path,
            self._flush_wait,
        )
        self.schedule_flush()
        return False

    def flush(self) -> bool:
        """Write the document now, if anything changed. Never raises.

        The synchronous path, for a sync consumer (``close`` uses the async
        path now). A write that fails leaves the store dirty, so the next
        flush writes the same facts again rather than the fact being dropped
        until something else is learned.
        """

        if not self._wait_for_the_write_in_flight():
            return False
        snapshot = self._take_snapshot()
        if snapshot is None:
            return False
        written = _persist_facts(*snapshot)
        if written is None:
            self._dirty = True
            return False
        return written

    async def flush_async(self) -> bool:
        """Write the document now from the event loop without blocking it.

        R02: the loop-facing path (the admin probes, and ``close``). It awaits
        the write already in flight through the loop (never a blocking
        ``threading.Event.wait``), takes the snapshot only after that wait and
        under :attr:`_write_lock`, and hands the persistence itself to a
        worker thread. The write is the store's own future, so a caller that
        is cancelled while it waits cannot drop a persistence that already
        started: the worker finishes it, and a failed write re-marks the store
        dirty for the next attempt.

        Returns True once the newest facts are durable (nothing was pending,
        or the snapshot written covered everything recorded before the call);
        False on a failed write, leaving the store dirty.
        """

        write = await self._serialised_write()
        if write is None:
            # Nothing was pending: no path, or nothing recorded since the last
            # durable write, so memory already matches the disk.
            return self._path is not None and not self._dirty
        await asyncio.wait({write})
        return not _write_failed(write)

    async def _serialised_write(self) -> asyncio.Future[bool | None] | None:
        """Take the next snapshot and start its write, one writer at a time.

        R02: the debounced task and ``flush_async`` both come through
        :attr:`_write_lock`. A writer first awaits the write already in flight
        -- through the loop, never with a blocking event -- so the older
        snapshot lands first; only then does it take its snapshot (clearing
        dirty) and hand the write to a worker. The write is the store's own
        future (``_write_in_flight``), so a caller cancelled after this point
        cannot drop a persistence that already started, and the next writer
        waits for it. Returns None when there is nothing to write.
        """

        async with self._write_lock:
            while True:
                pending = self._write_in_flight
                if pending is None:
                    break
                await asyncio.wait({pending})
            snapshot = self._take_snapshot()
            if snapshot is None:
                return None
            return self._start_write(*snapshot)

    def _evict_if_over_capacity(self) -> None:
        if len(self._facts) <= MAX_FACT_ROWS:
            return
        surplus = len(self._facts) - MAX_FACT_ROWS
        ordered = sorted(
            self._facts.items(),
            key=lambda item: (
                parse_timestamp(item[1].last_confirmed_at)
                or datetime.fromtimestamp(0, UTC)
            ),
        )
        for key, _fact in ordered[:surplus]:
            del self._facts[key]
        # F-MEM-4: an evicted row must stop being applied too. Before this the
        # handed-out RecoveryMemory kept the evicted fact (a cap, a refused
        # field, a set membership) until a forget or a restart, while the store
        # no longer held the row it came from. Rebuild the memories from what
        # remains -- the same resync forget already runs, so every non-evicted
        # fact answers exactly as a freshly populated memory does.
        self._resync_memories()
        logger.warning(
            "LEARNED FACTS: at the {}-row ceiling; evicted {} least recently "
            "confirmed row(s)",
            MAX_FACT_ROWS,
            surplus,
        )

    # -- adapters onto the in-memory shapes ------------------------------

    def memory_for(self, provider_id: str) -> RecoveryMemory:
        """Return this provider's recovery memory, pre-loaded and write-through.

        One memory per provider id, shared by every instance the manager
        rebuilds: a config apply used to forget a cap without a restart, and a
        fact about a deployment does not stop being true because the process
        rebuilt an HTTP client.
        """

        memory = self._memories.get(provider_id)
        if memory is None:
            memory = RecoveryMemory()
            memory.sink = _sink_for(self, provider_id)
            self._memories[provider_id] = memory
            self._populate_memory(provider_id, memory)
        return memory

    def withheld_model_ids(
        self, provider_id: str, *, now: datetime | None = None
    ) -> frozenset[str]:
        """The still-applicable model ids this provider refused by name."""

        moment = now or datetime.now(UTC)
        return frozenset(
            fact.model_id
            for fact in self.facts_for_provider(provider_id)
            if fact.fact_kind == FACT_MODEL_WITHHELD and not fact.is_stale(moment)
        )

    def models_validators(self, provider_id: str) -> dict[str, str]:
        """The conditional-GET validators last seen on this provider's /models."""

        fact = self._facts.get(
            (provider_id, PROVIDER_WIDE_MODEL_ID, FACT_MODELS_ETAG, "")
        )
        if fact is None or not isinstance(fact.value, Mapping):
            return {}
        return {
            str(name): str(value)
            for name, value in fact.value.items()
            if isinstance(value, str) and value
        }

    def _populate_memory(self, provider_id: str, memory: RecoveryMemory) -> None:
        now = datetime.now(UTC)
        for fact in self.facts_for_provider(provider_id):
            if fact.is_stale(now):
                continue
            if fact.fact_kind == FACT_OUTPUT_CAP and isinstance(fact.value, int):
                memory.output_caps[fact.model_id] = fact.value
            elif fact.fact_kind == FACT_REASONING_FIELD_REJECTED and fact.detail:
                memory.rejected_reasoning_fields.setdefault(fact.model_id, {})[
                    fact.detail
                ] = fact.last_confirmed_at[:10]
            elif fact.fact_kind == FACT_EFFORT_VALUE_REJECTED and fact.detail:
                # ``detail`` is ``"<field>=<value>"``. A detail without an
                # ``=`` is from no version of this code and is skipped rather
                # than guessed at.
                field_name, separator, value = fact.detail.partition("=")
                if separator and field_name and value:
                    memory.rejected_effort_values.setdefault(
                        fact.model_id, {}
                    ).setdefault(field_name, set()).add(value)
            elif fact.fact_kind == FACT_STREAM_USAGE_UNSUPPORTED:
                memory.stream_usage_unsupported.add(fact.model_id)
            elif fact.fact_kind == FACT_STRUCTURED_OUTPUT_UNSUPPORTED:
                memory.structured_output_unsupported.add(fact.model_id)
            elif fact.fact_kind == FACT_HISTORY_THINKING_REJECTED:
                memory.history_thinking_rejected.add(fact.model_id)
            elif fact.fact_kind == FACT_RESPONSES_REASONING_ITEM_REJECTED:
                memory.responses_reasoning_item_rejected.add(fact.model_id)
            elif fact.fact_kind == FACT_RESPONSES_TOOL_NAME_MAX_LENGTH and isinstance(
                fact.value, int
            ):
                # Narrowest wins, the same rule the memory itself applies when
                # it learns one: two rows can only differ because the host
                # revised its own answer downward.
                known = memory.responses_tool_name_max_length
                memory.responses_tool_name_max_length = (
                    fact.value if known is None else min(known, fact.value)
                )
            elif fact.fact_kind == FACT_RESPONSES_TOOLS_MAX_COUNT and isinstance(
                fact.value, int
            ):
                # Narrowest wins, for the tool-name ceiling's reason above.
                known = memory.responses_tools_max_count
                memory.responses_tools_max_count = (
                    fact.value if known is None else min(known, fact.value)
                )
            elif fact.fact_kind == FACT_RESPONSES_TOOL_CHOICE_AUTO_ONLY:
                memory.responses_tool_choice_auto_only[fact.model_id] = (
                    fact.last_confirmed_at[:10]
                )
            elif fact.fact_kind == FACT_RESPONSES_TOOL_SCHEMA_KEYWORD and fact.detail:
                # ``detail`` is ``"<keyword>:<construct>"`` and carries the
                # whole subject of the fact; a row without one is from no
                # version of this code and is skipped rather than guessed at,
                # because guessing would sweep a keyword no host named.
                memory.responses_tool_schema_keywords[fact.detail] = (
                    fact.last_confirmed_at[:10]
                )
            elif (
                fact.fact_kind == FACT_REASONING_CHANNEL
                and isinstance(fact.value, str)
                and fact.value in ("reasoning_content", "reasoning", "think_tags")
            ):
                memory.reasoning_channels.setdefault(fact.model_id, {})[fact.detail] = (
                    fact.value
                )
            elif fact.fact_kind == FACT_EFFORT_ENUM and isinstance(
                fact.value, list | tuple
            ):
                words = tuple(
                    w.strip().lower()
                    for w in fact.value
                    if isinstance(w, str) and w.strip()
                )
                if words:
                    memory.effort_enums[fact.model_id] = words

    def _resync_memories(self) -> None:
        """Rebuild the handed-out memories after a forget.

        Forgetting has to reach the live provider, or "Forget this fact" would
        remove a row from a page while the clamp it describes kept firing until
        the next restart.
        """

        for provider_id, memory in self._memories.items():
            memory.output_caps.clear()
            memory.rejected_reasoning_fields.clear()
            memory.rejected_effort_values.clear()
            memory.stream_usage_unsupported.clear()
            memory.structured_output_unsupported.clear()
            memory.history_thinking_rejected.clear()
            memory.responses_reasoning_item_rejected.clear()
            memory.reasoning_channels.clear()
            memory.effort_enums.clear()
            memory.responses_tool_name_max_length = None
            memory.responses_tools_max_count = None
            memory.responses_tool_choice_auto_only.clear()
            memory.responses_tool_schema_keywords.clear()
            self._populate_memory(provider_id, memory)


def _learned_from_the_body(fact: LearnedFact) -> bool:
    """A reasoning refusal whose own evidence shows the 400 faulted the body.

    Before 7.102.2 the strip rung's acceptance remembered any 400 that named
    the field's word. ``anthropic_oauth / claude-haiku-5-5`` "rejects
    ``thinking``" was learned that way, from ``thinking.adaptive.enabled:
    Extra inputs are not permitted`` -- a key MCC itself put in the object.
    The learner no longer writes such a fact, and this forgets the ones it
    already wrote, keyed on the reason the row itself records: no user step,
    and a refusal learned from the model's own words is kept.

    Scoped to :data:`_ANTHROPIC_THINKING_FIELD`, the one field the tightened
    learner (the Anthropic Messages family's) owns: a fact another family's
    learner wrote is never touched here.
    """

    return (
        fact.fact_kind == FACT_REASONING_FIELD_REJECTED
        and fact.detail == _ANTHROPIC_THINKING_FIELD
        and complaint_is_about_the_body(fact.evidence, fact.detail)
    )


def _document_of(facts: tuple[LearnedFact, ...]) -> dict[str, Any]:
    """The on-disk document for one snapshot of facts."""

    rows = sorted(
        (fact.as_row() for fact in facts),
        key=lambda row: (
            str(row["provider_id"]),
            str(row["model_id"]),
            str(row["fact_kind"]),
            str(row.get("detail", "")),
        ),
    )
    return {VERSION_KEY: DOCUMENT_VERSION, FACTS_KEY: rows}


def _persist_facts(path: Path, facts: tuple[LearnedFact, ...]) -> bool | None:
    """Write one snapshot: rewritten, unchanged, or ``None`` when it failed.

    Safe on a worker thread: it touches nothing but its own arguments, and a
    :class:`LearnedFact` is frozen. The failure is logged here, once; the
    caller re-marks the store dirty so the facts are written next time.
    """

    try:
        return write_json_document_atomically_if_changed(path, _document_of(facts))
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("LEARNED FACTS: cannot write {}: {}", path, exc)
        return None


def _persist_facts_when_done(
    path: Path, facts: tuple[LearnedFact, ...], finished: threading.Event
) -> bool | None:
    """Write one snapshot, then release any synchronous flush waiting on it.

    ``finished`` is set HERE, on the worker thread, in a ``finally``: the
    asyncio future's completion is a loop callback, and the loop is exactly
    what the waiting flush is holding.
    """

    try:
        return _persist_facts(path, facts)
    finally:
        finished.set()


def _write_failed(write: asyncio.Future[bool | None]) -> bool:
    if write.cancelled() or write.exception() is not None:
        return True
    return write.result() is None


_SINK_FACT_SOURCES: Mapping[str, str] = {
    FACT_EFFORT_ENUM: SOURCE_PROBE,
    FACT_REASONING_CHANNEL: SOURCE_OBSERVATION,
}


def _sink_for(store: LearnedFactStore, provider_id: str) -> FactSink:
    def sink(
        fact_kind: str, model_id: str, value: Any, detail: str, evidence: str
    ) -> None:
        store.record(
            provider_id,
            model_id,
            fact_kind,
            value,
            source=_SINK_FACT_SOURCES.get(fact_kind, SOURCE_REJECTION),
            detail=detail,
            evidence=evidence,
        )

    return sink


_STORE: LearnedFactStore | None = None


def learned_fact_store() -> LearnedFactStore:
    """The process-wide store.

    A module singleton for the same reason ``WITHHELD_MODEL_IDS`` is one: a
    provider instance is rebuilt on every config apply, while what the host
    said about itself is not.
    """

    global _STORE
    if _STORE is None:
        _STORE = LearnedFactStore()
    return _STORE


def set_learned_fact_store(store: LearnedFactStore) -> None:
    """Install a store, for the runtime and for tests."""

    global _STORE
    _STORE = store


def reset_learned_fact_store() -> None:
    """Drop the process-wide store, so the next read builds an empty one."""

    global _STORE
    _STORE = None


def withheld_ids_from(facts: Iterable[LearnedFact]) -> frozenset[str]:
    """The model ids among these facts that are withheld from listings."""

    return frozenset(
        fact.model_id for fact in facts if fact.fact_kind == FACT_MODEL_WITHHELD
    )

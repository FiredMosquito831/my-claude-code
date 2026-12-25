"""Keep every materialised harness catalogue in step with the ladder.

Replaces the single Codex publisher. Driven by the same trigger --
``ProviderManager.cache_model_infos`` and ``warm_referenced_model_cache`` both
call ``_publish_model_catalog`` -- but fanned out over the harness registry, so
adding a harness with a catalogue file needs no change here.

Two rules shape it.

**Every MCC-owned document is materialised**, at startup and on every publish.
It did not used to be: a file was created by that harness's own launcher on the
first ``mcc-<id>`` run and only *refreshed* here, on the reasoning that writing
a catalogue for a CLI the user does not use leaves MCC's files behind for a tool
they never installed. That rule cost a user every OpenCode session they tried to
start. The launcher was the only thing that could create
``~/.mcc/opencode-config.json``; its fetch was given the ``/health`` preflight's
1.5 s budget for a route that measured 1.8-4.0 s; so the fetch failed, the file
was never created, this publisher never refreshed a file that did not exist, and
the next launch failed identically. A deadlock, not a flake.

The concern the old rule answered was real but misplaced: these files live under
``~/.mcc``, which is MCC's own directory, not inside any CLI's configuration.
Nothing is left in a tool's own directory by materialising them, and the file
being there is what makes a launch cost no HTTP at all.

A *merge* target is the exception, and is stricter than ever. Command Code reads
only its own ``~/.commandcode/providers.json``, so MCC owns one key inside a
document the user wrote, and the file existing proves nothing about whether MCC
was ever invited into it. The test is therefore the presence of MCC's own key,
never the file: a ``provider.mcc`` block must never appear in someone's config
because a provider key rotated on a server they left running.

**One CLI's failure is one CLI's failure.** Each serialiser and each write is
isolated: a bug in one harness's mapping must not abort the others, and must
never take down the provider refresh that triggered it. The whole call is also
wrapped by ``_run_model_catalog_publication``'s swallow-and-log, which stays.

Because the records come from the resolution ladder rather than from
``/v1/models``, a capability change with no change to the model list re-emits
every catalogue -- which was not true of the old publisher and is the point of
the exercise.
"""

import asyncio
import contextlib
import functools
import itertools
import json
import os
import threading
from collections.abc import Callable, Generator, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from my_claude_code.application.catalogue_model import (
    CatalogueModel,
    catalogue_build_steps,
)
from my_claude_code.application.catalogue_snapshot import (
    catalogue_snapshot_key,
    store_catalogue_snapshot,
)
from my_claude_code.application.catalogues import serialise, serialise_sidecar
from my_claude_code.application.catalogues.inbound_protocol import (
    apply_inbound_protocol,
    inbound_protocol_base_url_shape,
)
from my_claude_code.application.ports import RequestRuntimePort
from my_claude_code.config.atomic_json import write_json_document_atomically_if_changed
from my_claude_code.config.harness_attribution import with_harness_id
from my_claude_code.config.harness_base_url import with_root_base_url, with_v1_base_url
from my_claude_code.config.harness_cline import (
    strip_mcc_keys,
    with_api_key,
    with_selected_model,
)
from my_claude_code.config.harness_config_merge import (
    configure_owned_block,
    merge_config_path,
    merge_owned_block,
    owned_block,
    owned_block_names,
    with_base_url,
)
from my_claude_code.config.harness_tiers import current_harness_tiers
from my_claude_code.config.harness_toml import (
    with_kimi_credentials,
    write_toml_document_atomically_if_changed,
)
from my_claude_code.config.harnesses import (
    CLINE_PROVIDER_ID,
    HarnessCatalogue,
    HarnessSpec,
    harness_specs,
)
from my_claude_code.config.mcp_media import mcp_media_document
from my_claude_code.config.model_overrides import current_model_overrides
from my_claude_code.config.paths import harness_catalogue_path
from my_claude_code.config.proxy_auth import proxy_auth_token
from my_claude_code.config.server_urls import local_proxy_root_url
from my_claude_code.config.settings import Settings
from my_claude_code.providers.runtime.models_dev import pinned_models_dev_generation

# ---------------------------------------------------- publication ordering --
#
# R20: a harness document write is a worker-thread flight that a cancelled
# owner cannot cancel. Ordering is therefore owned by the publication, not by
# the asyncio task that happened to start it:
#
# * every publication reserves a monotonically newer epoch per path it will
#   write (the file it owns and, for a two-document harness, its sidecar); a
#   newer publication for the same path always has a newer epoch;
# * commits to one path are serialised by that path's own lock (never a
#   global lock), and the epoch is re-checked under that lock immediately
#   before the (atomic) write helper runs -- a superseded publication skips
#   the write and logs it instead of overwriting a newer document.
#
# Process-local by design: independent publishers in this process (two
# publisher instances, the no-loop synchronous path on a worker thread) share
# this registry, while a second server process shares the user document only
# through its own ownership rules (existing behaviour, unchanged).

_EPOCH_LOCK = threading.Lock()
_EPOCH_COUNTER = itertools.count(1)
_LATEST_PATH_EPOCH: dict[Path, int] = {}
_COMMIT_LOCKS_GUARD = threading.Lock()
_PATH_COMMIT_LOCKS: dict[Path, threading.RLock] = {}


def _reserve_publication_epochs(paths: Iterable[Path]) -> dict[Path, int]:
    """Give each path a fresh epoch for one publication (the newest wins)."""

    tokens: dict[Path, int] = {}
    with _EPOCH_LOCK:
        for path in paths:
            token = next(_EPOCH_COUNTER)
            _LATEST_PATH_EPOCH[path] = token
            tokens[path] = token
    return tokens


def _epoch_is_latest(path: Path, token: int | None) -> bool:
    if token is None:
        return True
    with _EPOCH_LOCK:
        return _LATEST_PATH_EPOCH.get(path) == token


def _path_commit_lock(path: Path) -> threading.RLock:
    # Re-entrant: a harness's sidecar document is committed inside that same
    # harness's primary commit window, and a test override may even resolve
    # both to one path.
    with _COMMIT_LOCKS_GUARD:
        lock = _PATH_COMMIT_LOCKS.get(path)
        if lock is None:
            lock = threading.RLock()
            _PATH_COMMIT_LOCKS[path] = lock
        return lock


async def _await_worker_flight(future: asyncio.Future[Any]) -> None:
    """Await an off-loop publication write; cancellation waits for settlement.

    R20: the worker thread cannot be cancelled. A cancelled owner must not be
    treated as finished while its write still runs, so cancellation is held
    here until the flight settles and is then restored to the caller.
    """

    try:
        await asyncio.shield(future)
        return
    except asyncio.CancelledError as cancelled:
        while not future.done():
            try:
                await asyncio.shield(future)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if future.done() and not future.cancelled():
            with contextlib.suppress(BaseException):
                future.exception()
        raise cancelled


@dataclass(slots=True)
class _HarnessPublication:
    """One harness document the sliced walk has decided to write.

    The walk (the ladder, the models.dev pin and the shared/per-harness model
    tuples) stays on the caller's thread; the step itself -- serialising and
    every read/write of the harness's document -- is handed to the driver so
    the event-loop path can run it on a worker thread (F-SW-7 / R15).
    """

    spec: HarnessSpec
    path: Path
    models: tuple[CatalogueModel, ...]
    proxy_root_url: str
    settings: Settings


class HarnessCatalogueFanoutPublisher:
    """Refresh every already-materialised harness catalogue from the ladder."""

    def __init__(self, catalogue_paths: Mapping[str, Path] | None = None) -> None:
        #: Per-harness path override, for tests. Production resolves through
        #: ``harness_catalogue_path`` so every generated file stays under
        #: ``~/.mcc``.
        self._catalogue_paths = dict(catalogue_paths or {})
        #: R20: the worker-flight future currently owned for each path, kept
        #: referenced until it settles.
        self._inflight: dict[Path, asyncio.Future[Any]] = {}

    def ensure_exists(self, runtime: RequestRuntimePort) -> None:
        """Write every MCC-owned catalogue at startup, creating what is absent."""

        self._drain(runtime)

    def publish(self, runtime: RequestRuntimePort) -> None:
        """Rewrite every MCC-owned catalogue from the current ladder state."""

        self._drain(runtime)

    async def ensure_exists_async(self, runtime: RequestRuntimePort) -> None:
        """:meth:`ensure_exists` with the ladder walk sliced across the loop."""

        await self._publish_sliced(runtime)

    async def publish_async(self, runtime: RequestRuntimePort) -> None:
        """:meth:`publish` with the ladder walk sliced across the loop.

        The walk is the cost this exists for: 810 ms warm and 2 818 ms cold on
        a 1 200-model catalogue, measured wholly on the event loop (LOOP
        BLOCKERS L-03). Driving the same steps generator as the synchronous
        path, one ``await asyncio.sleep(0)`` per slice, hands the loop back
        every :data:`~my_claude_code.application.catalogue_model.CATALOGUE_BUILD_YIELD_EVERY`
        models without changing one byte of what is written.
        """

        await self._publish_sliced(runtime)

    def _drain(self, runtime: RequestRuntimePort) -> None:
        """Run every step without yielding -- a caller with no loop to protect."""

        settings = runtime.current_settings()
        proxy_root_url, targets = self._plan(settings)
        epochs = _reserve_publication_epochs(self._target_paths(targets))
        for step in self._publish_steps(runtime, settings, proxy_root_url, targets):
            if isinstance(step, _HarnessPublication):
                self._publish_one(
                    step.spec,
                    step.path,
                    step.models,
                    step.proxy_root_url,
                    step.settings,
                    epochs=epochs,
                )

    def _target_paths(self, targets: list[tuple[HarnessSpec, Path]]) -> list[Path]:
        """Every primary document path one publication may write.

        The bundle's second document (aider's sidecar) is written inside its
        harness's own commit window, so the harness's primary path serialises
        and orders that pair too; it needs no channel of its own.
        """

        return [path for _spec, path in targets]

    def _commit_document(
        self,
        spec_id: str,
        path: Path,
        token: int | None,
        write: Callable[[], object],
    ) -> bool:
        """Run one document write while this publication is newest for *path*.

        The per-path lock serialises in-process commits to that file; the
        epoch is checked while holding it, right before the atomic write helper
        runs. A superseded publication skips the write and says so (R20).
        """

        with _path_commit_lock(path):
            if not _epoch_is_latest(path, token):
                logger.info(
                    "Harness catalogue publication superseded; skipping stale "
                    "write: harness={} path={}",
                    spec_id,
                    path,
                )
                return False
            write()
            return True

    async def _publish_sliced(self, runtime: RequestRuntimePort) -> None:
        # Settings first: a merge target's write is gated on whether the file
        # already names *this* server, which is a read of the user's document.
        # Both that check and every per-harness document read/write run on a
        # worker thread here (F-SW-7 / R15): one worker flight per harness, a
        # loop turn after each, so a slow or shared config file cannot hold the
        # event loop -- and the documents are still written one at a time, in
        # registry order, byte for byte as before.
        settings = runtime.current_settings()
        proxy_root_url, targets = await asyncio.to_thread(self._plan, settings)
        if not targets:
            return
        epochs = _reserve_publication_epochs(self._target_paths(targets))
        loop = asyncio.get_running_loop()
        steps = self._publish_steps(runtime, settings, proxy_root_url, targets)
        try:
            while True:
                try:
                    step = next(steps)
                except StopIteration:
                    return
                if isinstance(step, _HarnessPublication):
                    future = loop.run_in_executor(
                        None,
                        functools.partial(
                            self._publish_one,
                            step.spec,
                            step.path,
                            step.models,
                            step.proxy_root_url,
                            step.settings,
                            epochs=epochs,
                        ),
                    )
                    self._inflight[step.path] = future
                    try:
                        await _await_worker_flight(future)
                    finally:
                        if self._inflight.get(step.path) is future:
                            del self._inflight[step.path]
                await asyncio.sleep(0)
        finally:
            # A cancelled publication must run the generator's own cleanup --
            # the per-walk models.dev pin is a ``with`` the generator holds
            # across its yields, and abandoning it unclosed would leave that
            # context set in this task for the rest of its life.
            steps.close()

    def _plan(self, settings: Settings) -> tuple[str, list[tuple[HarnessSpec, Path]]]:
        """This server's proxy root and the harnesses it may write right now."""

        proxy_root_url = local_proxy_root_url(settings)
        targets = [
            (spec, path)
            for spec in harness_specs()
            if (path := self._path_for(spec)) is not None
            and self._is_writable_target(spec, path, proxy_root_url)
        ]
        return proxy_root_url, targets

    def _publish_steps(
        self,
        runtime: RequestRuntimePort,
        settings: Settings,
        proxy_root_url: str,
        targets: list[tuple[HarnessSpec, Path]],
    ) -> Generator[_HarnessPublication | None]:
        if not targets:
            return

        harness_tiers = current_harness_tiers()
        # The key these records are about to be built from, taken BEFORE the
        # walk: ``store_catalogue_snapshot`` re-reads the inputs afterwards and
        # drops the tuple if one moved while the ladder ran (8.21.0). The
        # snapshot is filled here, where the tuple already exists, so
        # ``/v1/models`` never pays for a second resolution of the same
        # catalogue.
        snapshot_key = catalogue_snapshot_key(runtime, harness_tiers)
        # One models.dev stat for the whole walk instead of one per ladder
        # lookup (the models.dev index was stat'ed once per field, per model:
        # ~10 000 file stats on a 1 200-model catalogue). The pin is per walk
        # and never across walks -- the snapshot key below re-stats the file,
        # so a refresh that lands mid-walk still drops the stale tuple.
        with pinned_models_dev_generation():
            models = yield from catalogue_build_steps(
                settings, runtime, harness_tiers=harness_tiers
            )
        if not models:
            # Preserve every last-known-good file rather than replacing them
            # with an empty picker during a provider outage.
            raise ValueError("Harness catalogues contain no routable models.")
        store_catalogue_snapshot(runtime, harness_tiers, snapshot_key, models)

        for spec, path in targets:
            # One shared build for the common case, a second one only for an
            # agent that actually has tier overrides. Thirteen full builds would
            # re-walk the whole resolution ladder thirteen times to produce
            # thirteen identical lists on the install that has never opened the
            # Tiers section -- which is every install until somebody does.
            if harness_tiers.for_harness(spec.id):
                with pinned_models_dev_generation():
                    per_harness = yield from catalogue_build_steps(
                        settings,
                        runtime,
                        harness_id=spec.id,
                        harness_tiers=harness_tiers,
                    )
            else:
                per_harness = models
            # One document per slice as well: serialising and writing thirteen
            # harness files back to back is tens of milliseconds of work that
            # would otherwise land in one hold after the last model. The
            # driver runs this step on a worker for the loop path (F-SW-7).
            yield _HarnessPublication(
                spec=spec,
                path=path,
                models=per_harness,
                proxy_root_url=proxy_root_url,
                settings=settings,
            )

    def _is_writable_target(
        self, spec: HarnessSpec, path: Path, proxy_root_url: str
    ) -> bool:
        """Return whether this publisher may write this harness's document.

        For a document MCC owns under ``~/.mcc`` the answer is always yes: the
        file is the launcher's whole input, and one that does not exist is a
        launch with no MCC models in the picker. For a merge target the file
        belongs to the *user*, so its existence proves nothing -- a Command Code
        user who has never run ``mcc-commandcode`` already has a
        ``providers.json``, and finding a ``provider.mcc`` block appear in it
        because an unrelated provider key rotated on a server they left running
        is exactly the behaviour this asymmetry exists to prevent.

        Presence of MCC's key is necessary and no longer sufficient. The merge
        target's path follows ``HOME``, so every MCC server on a machine
        resolves the same file, and the write substitutes the *writing*
        server's proxy root into ``baseURL`` -- so two servers ping-ponged that
        value on every publish, and a scratch server rewrote a user's real
        ``~/.commandcode/providers.json`` on 2026-09-12. The file has one
        owner and the file itself says who: a server that does not already find
        its own address in MCC's block is not the owner, leaves the bytes alone
        and says so in the log. Claiming and re-claiming stay with the explicit
        ``mcc-<harness>`` launcher, which is a thing the user ran on purpose,
        so a deliberate ``PORT`` change still works with one command.
        """

        catalogue = spec.catalogue
        if catalogue is None:
            return False
        if catalogue.merge is not None:
            merge = catalogue.merge
            if owned_block_names(
                path,
                merge.owned_key_path,
                proxy_root_url,
                key=merge.base_url_key,
                sentinel=merge.base_url_sentinel,
                preserve_bytes=merge.preserve_bytes,
                document_format=merge.document_format,
                accept_root=bool(spec.switchable_protocols),
            ):
                return True
            logger.debug(
                "{} catalogue at {} names another server, not {}; leaving it "
                "untouched. Run `{}` to claim it for this one.",
                spec.display_name,
                path,
                proxy_root_url,
                spec.command or f"mcc-{spec.id}",
            )
            return False
        return catalogue.filename is not None

    def _publish_one(
        self,
        spec: HarnessSpec,
        path: Path,
        models: tuple[CatalogueModel, ...],
        proxy_root_url: str,
        settings: Settings,
        *,
        epochs: Mapping[Path, int] | None = None,
    ) -> None:
        catalogue = spec.catalogue
        if catalogue is None:
            return
        token = None if epochs is None else epochs.get(path)
        try:
            document, defaulted = serialise(catalogue.format_id, models)
            # Before the branch, not inside one: the harness-id sentinel can
            # appear in a merged block, a TOML document or a JSON one, and the
            # serialiser that wrote it does not know which harness this is --
            # ``opencode``, ``opencode2`` and ``kilo`` all reach here through
            # the same two serialisers. The launch path resolves it in
            # ``cli/harnesses/catalogue_client.harness_catalogue``.
            document = with_harness_id(document, spec.id)
            # 7.99.0: MCC's media MCP server, for an app whose Add MCP server
            # button is on -- added here, after and outside ``serialise()``,
            # so the desktop apps' Configure documents, which come from the
            # same serialisers, never carry a launcher's switch (risk R13).
            # Off, the document is unchanged, key for key.
            document = dict(
                mcp_media_document(
                    spec.id,
                    document,
                    apps_value=settings.mcp_media_apps,
                    environ=os.environ,
                )
            )
            inbound_override = current_model_overrides().harness_protocol(spec.id)
            if inbound_override is not None:
                document = apply_inbound_protocol(
                    catalogue.format_id,
                    document,
                    inbound_override,
                    proxy_root_url=proxy_root_url,
                )
            if catalogue.merge is not None:
                merge = catalogue.merge
                if merge.preserve_bytes:
                    # OpenClaw: the document is edited as text, so every byte
                    # MCC does not own -- comments, indentation, key order --
                    # survives the refresh, and the replaced default model is
                    # left alone (``claim=False``): it is the user's choice of
                    # model, and a provider refresh must not move it back.
                    # The token is passed rather than resolved inside the
                    # engine so this write and the launcher's cannot disagree
                    # about which settings object they mean (8.20.3).
                    def _write_merge_preserve() -> None:
                        configure_owned_block(
                            merge=merge,
                            path=path,
                            document=document,
                            proxy_root_url=proxy_root_url,
                            subject=spec.id,
                            claim=False,
                            proxy_token=settings.anthropic_auth_token,
                        )

                    self._commit_document(spec.id, path, token, _write_merge_preserve)
                else:
                    block = with_base_url(
                        owned_block(document, merge.owned_key_path), proxy_root_url
                    )

                    def _write_merge() -> None:
                        merge_owned_block(
                            path=path,
                            owned_key_path=merge.owned_key_path,
                            block=block,
                            backup_suffix=merge.backup_suffix,
                        )

                    self._commit_document(spec.id, path, token, _write_merge)
            elif catalogue.document_format == "toml":
                # Kimi Code's ``config.toml`` is the one generated document
                # that is not JSON, and the one whose provider block carries
                # the proxy token literally: its schema has no ``"$VAR"``
                # form and its environment overrides skip the ``anthropic``
                # provider type entirely. The file is MCC's own, under
                # ``~/.mcc`` beside the ``.env`` that already holds the same
                # value; nothing is written into a file the user owns.
                toml_document = with_kimi_credentials(
                    document,
                    proxy_root_url=proxy_root_url,
                    api_key=proxy_auth_token(settings.anthropic_auth_token),
                )
                self._commit_document(
                    spec.id,
                    path,
                    token,
                    functools.partial(
                        write_toml_document_atomically_if_changed,
                        path,
                        toml_document,
                    ),
                )
            else:
                if catalogue.base_url_sentinel is not None:
                    # Qwen Code, Crush and Droid substitute nothing of their
                    # own into a base-URL field, and the document is MCC's own
                    # file rather than one key inside the user's, so the real
                    # proxy URL is written wherever the sentinel sits. Which
                    # shape it takes is the harness's own: an Anthropic SDK
                    # appends ``/v1/messages`` to a root, an OpenAI one
                    # appends ``chat/completions`` to ``<root>/v1``.
                    shape = (
                        inbound_protocol_base_url_shape(
                            catalogue.format_id, inbound_override
                        )
                        if inbound_override is not None
                        else catalogue.base_url_shape
                    )
                    resolve = with_v1_base_url if shape == "v1" else with_root_base_url
                    document = resolve(
                        document, catalogue.base_url_sentinel, proxy_root_url
                    )
                if spec.id == CLINE_HARNESS_ID:
                    # Cline stores a literal key and carries the selected
                    # model's limits in the provider block. A background
                    # refresh cannot know which model the next session will
                    # ask for, so it preserves the one already on disk.
                    document = with_api_key(
                        document,
                        CLINE_PROVIDER_ID,
                        proxy_auth_token(settings.anthropic_auth_token),
                    )
                    document = with_selected_model(
                        document, CLINE_PROVIDER_ID, _selected_model_on_disk(path)
                    )
                    # Cline discards the whole file on any unrecognised root
                    # key, so MCC's bookkeeping never reaches disk.
                    document = strip_mcc_keys(document)

                def _write_json() -> None:
                    write_json_document_atomically_if_changed(path, document)
                    # Aider's second document is part of the same harness
                    # commit window, so the harness's primary epoch/path lock
                    # orders and serialises the pair too.
                    self._publish_sidecar(catalogue, models, spec_id=spec.id)

                self._commit_document(spec.id, path, token, _write_json)
        except Exception as exc:
            logger.warning(
                "Harness catalogue publication failed: harness={} exc_type={}",
                spec.id,
                type(exc).__name__,
            )
            return
        if defaulted.model_count:
            logger.debug(
                "Harness catalogue published with CLI defaults: harness={} models={}",
                spec.id,
                defaulted.model_count,
            )

    def _publish_sidecar(
        self,
        catalogue: HarnessCatalogue,
        models: tuple[CatalogueModel, ...],
        *,
        spec_id: str = "",
    ) -> None:
        """Write the second document, for the one harness that reads two."""

        if catalogue.sidecar_filename is None:
            return
        sidecar = serialise_sidecar(catalogue.format_id, models)
        if sidecar is None:
            return
        sidecar_path = harness_catalogue_path(catalogue.sidecar_filename)
        self._commit_document(
            spec_id or catalogue.sidecar_filename,
            sidecar_path,
            None,
            functools.partial(
                write_json_document_atomically_if_changed, sidecar_path, sidecar
            ),
        )

    def _path_for(self, spec: HarnessSpec) -> Path | None:
        catalogue = spec.catalogue
        if catalogue is None:
            return None
        override = self._catalogue_paths.get(spec.id)
        if override is not None:
            return override
        if catalogue.merge is not None:
            return merge_config_path(catalogue.merge, os.environ)
        if catalogue.filename is None:
            return None
        return harness_catalogue_path(catalogue.filename)


#: The harness whose generated document carries both a literal credential and
#: a per-session model selection. Named here rather than imported as a
#: launcher constant because ``runtime`` may not depend on ``cli``.
CLINE_HARNESS_ID = "cline_cli"


def _selected_model_on_disk(path: Path) -> str | None:
    """Return the model the last ``mcc-cline`` launch selected, if any.

    A background refresh must not silently move a running session onto a
    different model's limits, so the model already in the file wins over the
    serialiser's "first routable" default.
    """

    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    if not isinstance(document, Mapping):
        return None
    providers = document.get("providers")
    if not isinstance(providers, Mapping):
        return None
    entry = providers.get(CLINE_PROVIDER_ID)
    if not isinstance(entry, Mapping):
        return None
    settings = entry.get("settings")
    if not isinstance(settings, Mapping):
        return None
    model = settings.get("model")
    return model if isinstance(model, str) and model else None

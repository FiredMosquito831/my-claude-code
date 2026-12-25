"""The harness catalogue publication's document I/O runs off the event loop (F-SW-7 / R15).

``runtime/harness_catalogues.py`` used to read and write every harness
document -- plus the merge-target ownership read -- on the event loop. The
sliced driver now sends the merge-target check and each harness's
``_publish_one`` step to a worker thread with ``asyncio.to_thread``, one
harness at a time in registry order, and keeps the ladder walk, the
models.dev pin and the catalogue-snapshot store on the loop.

Three things are pinned:

* every document read/write during ``publish_async`` happens on a worker
  thread, not the loop thread;
* the write order and each file's bytes are identical to the synchronous
  (no-loop) publication;
* the loop actually runs while a harness document write is blocked -- a write
  put back on the loop would hold it for the whole write.
"""

import asyncio
import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.application.model_metadata import ProviderModelInfo
from my_claude_code.config.harnesses import harness_specs
from my_claude_code.config.server_urls import local_proxy_root_url
from my_claude_code.config.settings import Settings
from my_claude_code.runtime import harness_catalogues
from my_claude_code.runtime.harness_catalogues import HarnessCatalogueFanoutPublisher
from tests.runtime.test_catalogue_fanout import FakeRuntime


def _runtime() -> FakeRuntime:
    settings = Settings().model_copy(update={"model": "nvidia_nim/configured"})
    return FakeRuntime(
        settings=settings,
        cached_infos=(ProviderModelInfo("open_router/discovered"),),
    )


@pytest.fixture(autouse=True)
def _catalogues_land_in_tmp_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Every harness resolves under ``tmp_path``, never the developer's config dir."""
    monkeypatch.setattr(
        harness_catalogues,
        "harness_catalogue_path",
        lambda name: tmp_path / "catalogues" / name,
    )


def _under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


@pytest.mark.asyncio
async def test_async_publication_runs_document_io_on_a_worker_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No harness-document read/write (or merge-target read) runs on the loop."""
    codex = tmp_path / "codex-model-catalog.json"
    opencode = tmp_path / "opencode-config.json"
    commandcode = tmp_path / "commandcode-providers.json"
    publisher = HarnessCatalogueFanoutPublisher(
        {
            "codex": codex,
            "opencode": opencode,
            "commandcode_cli": commandcode,
        }
    )
    loop_thread = threading.get_ident()
    records: list[tuple[str, int, str]] = []
    originals: dict[str, Any] = {
        name: getattr(Path, name)
        for name in ("read_bytes", "read_text", "write_bytes", "write_text")
    }

    def spy(name: str) -> Any:
        original = originals[name]

        def record(self: Path, *args: Any, **kwargs: Any) -> Any:
            if _under(self, tmp_path):
                records.append((name, threading.get_ident(), str(self)))
            return original(self, *args, **kwargs)

        return record

    for name in originals:
        monkeypatch.setattr(Path, name, spy(name))
    original_replace = os.replace

    def replace_record(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        if _under(Path(dst), tmp_path):
            records.append(("replace", threading.get_ident(), str(dst)))
        return original_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace_record)

    await publisher.publish_async(_runtime())

    assert codex.exists()
    assert opencode.exists()
    assert not commandcode.exists()
    loop_records = [record for record in records if record[1] == loop_thread]
    assert loop_records == [], (
        "harness document I/O ran on the event loop thread: "
        + ", ".join(f"{name} {path}" for name, _, path in loop_records)
    )
    # Anti-vacuity: the instrumentation saw the reads and the writes.
    assert any(name == "replace" and path == str(codex) for name, _, path in records)
    assert any(
        name == "read_text" and path == str(commandcode) for name, _, path in records
    )


@pytest.mark.asyncio
async def test_write_order_and_bytes_match_the_synchronous_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One harness at a time, registry order, byte-identical to ``publish()``."""
    serial_root = tmp_path / "serial"
    loop_root = tmp_path / "loop"
    overrides = {
        "codex": "codex-model-catalog.json",
        "opencode": "opencode-config.json",
        "kimi_code": "kimi-code-config.toml",
        "cline_cli": "cline-providers.json",
        "aider": "aider-model-metadata.json",
        "commandcode_cli": "commandcode-providers.json",
    }
    serial = HarnessCatalogueFanoutPublisher(
        {harness_id: serial_root / name for harness_id, name in overrides.items()}
    )
    loop_publisher = HarnessCatalogueFanoutPublisher(
        {harness_id: loop_root / name for harness_id, name in overrides.items()}
    )
    order: list[str] = []
    original_replace = os.replace

    def record_order(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        if _under(Path(dst), loop_root):
            order.append(str(Path(dst).relative_to(loop_root)))
        return original_replace(src, dst, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(
            harness_catalogues,
            "harness_catalogue_path",
            lambda name: serial_root / "catalogues" / name,
        )
        serial.publish(_runtime())
    monkeypatch.setattr(os, "replace", record_order)
    with monkeypatch.context() as patch:
        patch.setattr(
            harness_catalogues,
            "harness_catalogue_path",
            lambda name: loop_root / "catalogues" / name,
        )
        await loop_publisher.publish_async(_runtime())

    serial_files = sorted(
        str(path.relative_to(serial_root))
        for path in serial_root.rglob("*")
        if path.is_file()
    )
    loop_files = sorted(
        str(path.relative_to(loop_root))
        for path in loop_root.rglob("*")
        if path.is_file()
    )
    assert loop_files == serial_files
    assert loop_files, "the publication wrote nothing"
    for relative in loop_files:
        assert (loop_root / relative).read_bytes() == (
            serial_root / relative
        ).read_bytes()

    # Registry order for every written harness, skipping the three merge
    # targets (none was invited); the aider sidecar follows its harness.
    expected: list[str] = []
    for spec in harness_specs():
        catalogue = spec.catalogue
        if catalogue is None or catalogue.merge is not None:
            continue
        override = overrides.get(spec.id)
        if override is not None:
            expected.append(str(Path(override)))
        elif catalogue.filename is not None:
            expected.append(str(Path("catalogues") / catalogue.filename))
        else:
            continue
        if catalogue.sidecar_filename is not None:
            expected.append(str(Path("catalogues") / catalogue.sidecar_filename))
    assert order == expected


@pytest.mark.asyncio
async def test_the_event_loop_runs_while_a_harness_write_is_in_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A blocked harness write must not hold the loop.

    The writer thread asks the loop to run a callback (``call_soon_threadsafe``)
    and waits for it; if the write were executing on the loop thread itself the
    callback could not run until the write returned, and the wait would time
    out. A worker thread leaves the loop free, so the callback runs at once.
    """
    codex = tmp_path / "codex-model-catalog.json"
    publisher = HarnessCatalogueFanoutPublisher({"codex": codex})
    loop = asyncio.get_running_loop()
    loop_ran = threading.Event()
    observed: list[bool] = []
    original_write = Path.write_bytes

    def blocked_write(self: Path, data: Any) -> Any:
        if self.parent == tmp_path and self.name.startswith("codex-model-catalog.json"):
            loop.call_soon_threadsafe(loop_ran.set)
            observed.append(loop_ran.wait(5.0))
        return original_write(self, data)

    monkeypatch.setattr(Path, "write_bytes", blocked_write)

    await publisher.publish_async(_runtime())

    assert codex.exists()
    assert observed, "the codex document was never written"
    assert observed == [True] * len(observed), (
        "the event loop did not run while a harness document was being written; "
        "the write is back on the loop"
    )


# ------------------------------------------------------------------ R20


class _LogRecorder:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def _record(self, message: Any, *args: Any, **kwargs: Any) -> None:
        self.messages.append(str(message).format(*args))

    info = _record
    debug = _record
    warning = _record
    error = _record


def _settings_for_r20() -> Settings:
    return Settings().model_copy(update={"model": "nvidia_nim/configured"})


def _publication_models(
    publisher: HarnessCatalogueFanoutPublisher, runtime: FakeRuntime
) -> tuple[Any, list[Any]]:
    """The planned codex publication step for one runtime state."""

    settings = runtime.current_settings()
    proxy_root_url, targets = publisher._plan(settings)
    steps = publisher._publish_steps(runtime, settings, proxy_root_url, targets)
    found: list[Any] = []
    try:
        for step in steps:
            if (
                isinstance(step, harness_catalogues._HarnessPublication)
                and step.spec.id == "codex"
            ):
                found.append(step)
                break
    finally:
        steps.close()
    assert found, "the codex harness publication was never planned"
    return proxy_root_url, found


@pytest.mark.asyncio
async def test_cancelled_publication_waits_for_inflight_worker_before_settling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex = tmp_path / "codex-model-catalog.json"
    publisher = HarnessCatalogueFanoutPublisher({"codex": codex})
    worker_started = threading.Event()
    release_worker = threading.Event()
    original_write = Path.write_bytes

    def blocked_write(self: Path, data: Any) -> Any:
        if self.parent == tmp_path and self.name.startswith("codex-model-catalog.json"):
            worker_started.set()
            assert release_worker.wait(5.0)
        return original_write(self, data)

    monkeypatch.setattr(Path, "write_bytes", blocked_write)
    task = asyncio.create_task(publisher.publish_async(_runtime()))
    try:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5.0
        while not worker_started.is_set():
            assert loop.time() < deadline
            await asyncio.sleep(0.005)
        task.cancel()
        for _ in range(5):
            await asyncio.sleep(0)
        # The owner is cancelled but must not settle while its worker write
        # is still running, and the file is not presented as written yet.
        assert not task.done()
        assert not codex.exists()
    finally:
        release_worker.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5.0)
    # By the time cancellation reaches the caller the worker's write landed
    # completely (a valid document, no staged leftover).
    assert codex.exists()
    assert json.loads(codex.read_text(encoding="utf-8"))
    assert not list(tmp_path.glob("codex-model-catalog.json.fcc-tmp.*"))


@pytest.mark.asyncio
async def test_cancelled_then_new_publication_newest_bytes_win(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "opencode-config.json"
    settings = _settings_for_r20()
    old_runtime = FakeRuntime(
        settings=settings,
        cached_infos=(ProviderModelInfo("nvidia_nim/old-model"),),
    )
    new_runtime = FakeRuntime(
        settings=settings,
        cached_infos=(ProviderModelInfo("nvidia_nim/new-model"),),
    )
    reference_path = tmp_path / "reference" / "opencode-config.json"
    reference_publisher = HarnessCatalogueFanoutPublisher({"opencode": reference_path})
    reference_publisher.publish(new_runtime)
    reference_bytes = reference_path.read_bytes()
    assert b"new-model" in reference_bytes
    assert b"old-model" not in reference_bytes

    publisher = HarnessCatalogueFanoutPublisher({"opencode": path})
    worker_started = threading.Event()
    release_worker = threading.Event()
    original_write = Path.write_bytes

    def blocked_old_write(self: Path, data: Any) -> Any:
        # Block only the OLD snapshot's worker, just before its atomic write.
        if (
            self.parent == tmp_path
            and self.name.startswith("opencode-config.json")
            and isinstance(data, bytes | bytearray)
            and b"old-model" in data
        ):
            worker_started.set()
            assert release_worker.wait(5.0)
        return original_write(self, data)

    monkeypatch.setattr(Path, "write_bytes", blocked_old_write)
    old_task = asyncio.create_task(publisher.publish_async(old_runtime))
    try:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5.0
        while not worker_started.is_set():
            assert loop.time() < deadline
            await asyncio.sleep(0.005)
        old_task.cancel()
        await asyncio.sleep(0)
        # New publication under the newer state, while the cancelled old
        # worker is still in flight.
        new_task = asyncio.create_task(publisher.publish_async(new_runtime))
        # Give the newer publication time to commit where the path is free.
        # On the fixed implementation its worker is serialised behind the old
        # worker's commit lock, so this bounded wait simply elapses.
        settle_deadline = loop.time() + 3.0
        while loop.time() < settle_deadline:
            if new_task.done():
                break
            if path.exists() and b"new-model" in path.read_bytes():
                break
            await asyncio.sleep(0.01)
    finally:
        release_worker.set()
    await asyncio.wait_for(new_task, 5.0)
    try:
        await asyncio.wait_for(old_task, 5.0)
    except asyncio.CancelledError:
        pass
    else:  # pragma: no cover
        pytest.fail("the cancelled publication did not re-raise CancelledError")
    # The newest snapshot wins: the stale in-flight write never overwrites it.
    assert path.read_bytes() == reference_bytes


def test_stale_plan_cannot_overwrite_newer_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex = tmp_path / "codex-model-catalog.json"
    publisher = HarnessCatalogueFanoutPublisher({"codex": codex})
    settings = _settings_for_r20()
    stale_runtime = FakeRuntime(
        settings=settings,
        cached_infos=(ProviderModelInfo("nvidia_nim/old-model"),),
    )
    fresh_runtime = FakeRuntime(
        settings=settings,
        cached_infos=(ProviderModelInfo("nvidia_nim/new-model"),),
    )
    # A stale publication's epoch was reserved before the fresh one's.
    stale_token = harness_catalogues._reserve_publication_epochs([codex])[codex]
    publisher.publish(fresh_runtime)
    fresh_bytes = codex.read_bytes()
    assert b"new-model" in fresh_bytes

    _proxy_root_url, steps = _publication_models(publisher, stale_runtime)
    step = steps[0]
    recorder = _LogRecorder()
    monkeypatch.setattr(harness_catalogues, "logger", recorder)
    publisher._publish_one(
        step.spec,
        codex,
        step.models,
        step.proxy_root_url,
        step.settings,
        epochs={codex: stale_token},
    )
    # The atomic replace was skipped: the newer bytes are still on disk and
    # the superseded publication was logged.
    assert codex.read_bytes() == fresh_bytes
    assert any("superseded" in message for message in recorder.messages)


@pytest.mark.asyncio
async def test_external_user_keys_untouched_and_registry_order_and_sidecar_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _runtime()
    overrides = {
        "codex": "codex-model-catalog.json",
        "opencode": "opencode-config.json",
        "aider": "aider-model-metadata.json",
        "commandcode_cli": "commandcode-providers.json",
    }
    serial_root = tmp_path / "serial"
    loop_root = tmp_path / "loop"
    invited = f"{local_proxy_root_url(runtime.current_settings())}/v1"
    for root in (serial_root, loop_root):
        root.mkdir(parents=True, exist_ok=True)
        (root / "commandcode-providers.json").write_text(
            json.dumps(
                {
                    "provider": {
                        "ollama": {"baseURL": "http://x/v1"},
                        "mcc": {
                            "baseURL": invited,
                            "models": {"stale/model": {}},
                        },
                    },
                    "theme": "dark",
                }
            ),
            encoding="utf-8",
        )
    serial_publisher = HarnessCatalogueFanoutPublisher(
        {harness_id: serial_root / name for harness_id, name in overrides.items()}
    )
    loop_publisher = HarnessCatalogueFanoutPublisher(
        {harness_id: loop_root / name for harness_id, name in overrides.items()}
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            harness_catalogues,
            "harness_catalogue_path",
            lambda name: serial_root / "catalogues" / name,
        )
        serial_publisher.publish(runtime)
    monkeypatch.setattr(
        harness_catalogues,
        "harness_catalogue_path",
        lambda name: loop_root / "catalogues" / name,
    )
    await loop_publisher.publish_async(runtime)

    serial_files = sorted(
        str(path.relative_to(serial_root))
        for path in serial_root.rglob("*")
        if path.is_file()
    )
    loop_files = sorted(
        str(path.relative_to(loop_root))
        for path in loop_root.rglob("*")
        if path.is_file()
    )
    assert loop_files == serial_files
    assert any(name.endswith("aider-model-settings.yml") for name in loop_files)
    for relative in loop_files:
        assert (loop_root / relative).read_bytes() == (
            serial_root / relative
        ).read_bytes()
    # Every user-owned key in the invited merge target survives, and the
    # registry order of the documents written is registry order.
    for root in (serial_root, loop_root):
        document = json.loads(
            (root / "commandcode-providers.json").read_text(encoding="utf-8")
        )
        assert document["theme"] == "dark"
        assert document["provider"]["ollama"] == {"baseURL": "http://x/v1"}
        assert "stale/model" not in document["provider"]["mcc"]["models"]
        assert document["provider"]["mcc"]["baseURL"] == invited

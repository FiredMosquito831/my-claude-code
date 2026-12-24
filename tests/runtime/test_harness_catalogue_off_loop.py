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
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.application.model_metadata import ProviderModelInfo
from my_claude_code.config.harnesses import harness_specs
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

"""One staging file per write, so two writers of one document cannot collide.

``write_json_document_atomically`` stages every document as a sibling and
``os.replace``-es it in. The staging name used to be the fixed
``<target>.fcc-tmp``, shared by every writer of that target: two interleaved
writes truncated each other's staging file, one replace installed whatever
bytes were there, and the other met a path that was already gone. The writer
now appends a per-write uuid token to the same suffix; the document bytes,
the final name and the replace are unchanged.
"""

import json
import os
import threading
from pathlib import Path

import pytest

from my_claude_code.config.atomic_json import (
    ATOMIC_TEMP_SUFFIX,
    write_json_document_atomically,
)


def _staging_files(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.glob(f"*{ATOMIC_TEMP_SUFFIX}*"))


def test_two_interleaved_writes_to_one_target_each_install_one_whole_document(
    tmp_path: Path, monkeypatch
) -> None:
    """Both writers stage before either replaces, which one fixed name loses.

    The barrier is the interleaving itself: each writer has finished staging
    when it reaches ``os.replace``, so with the old shared name the second
    staging write had already overwritten the first, and the loser's replace
    raised. With a name per write both replace their own file and the target
    ends as one of the two documents, whole.
    """

    target = tmp_path / "settings.json"
    documents = [
        {"writer": "first", "rows": [str(index) for index in range(400)]},
        {"writer": "second", "rows": ["short"]},
    ]
    whole = {
        (json.dumps(document, indent=2) + "\n").encode("utf-8")
        for document in documents
    }
    staged: list[Path] = []
    barrier = threading.Barrier(2, timeout=10)
    # The barrier puts both staging writes before either swap -- the shared
    # name's failure. The swap itself is serialised: two ``os.replace`` calls
    # against one destination at once can meet a Windows sharing violation,
    # which is a different race and not the one this case is about.
    swap = threading.Lock()
    real_replace = os.replace

    class _ReplaceSpy:
        @staticmethod
        def replace(source, destination):
            staged.append(Path(source))
            barrier.wait()
            with swap:
                return real_replace(source, destination)

    monkeypatch.setattr("my_claude_code.config.atomic_json.os", _ReplaceSpy)
    failures: list[Exception] = []

    def write_one(document: dict) -> None:
        try:
            write_json_document_atomically(target, document)
        except Exception as exc:
            failures.append(exc)

    threads = [
        threading.Thread(target=write_one, args=(document,)) for document in documents
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30.0)

    assert not [thread for thread in threads if thread.is_alive()]
    assert failures == [], f"a writer lost its replace: {failures[0]!r}"
    # The point of the fix: two writes, two staging names.
    assert len(set(staged)) == 2
    assert target.read_bytes() in whole
    assert _staging_files(tmp_path) == []


def test_a_normal_write_leaves_no_staging_file_and_the_pinned_bytes(
    tmp_path: Path,
) -> None:
    target = tmp_path / "cache" / "catalogue.json"
    document = {"version": 1, "rows": ["a", "b", "c"], "nested": {"ok": True}}

    write_json_document_atomically(target, document)

    assert target.read_bytes() == (json.dumps(document, indent=2) + "\n").encode(
        "utf-8"
    )
    assert _staging_files(target.parent) == []


def test_a_failed_replace_leaves_the_target_untouched_and_no_staging_file(
    tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "settings.json"
    write_json_document_atomically(target, {"version": 1})
    before = target.read_bytes()

    class _FailingReplace:
        @staticmethod
        def replace(source, destination):
            raise PermissionError(13, "simulated: another process holds the file")

    monkeypatch.setattr("my_claude_code.config.atomic_json.os", _FailingReplace)

    with pytest.raises(PermissionError):
        write_json_document_atomically(target, {"version": 2})

    assert target.read_bytes() == before
    assert _staging_files(tmp_path) == []

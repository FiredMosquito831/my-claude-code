"""A lock release removes only the directory this holder created (R3).

The lock is a bare directory: ``mkdir`` acquires it, the mtime is the
liveness heartbeat, and a holder that stalls past the stale window has its
directory *replaced* by whoever breaks it. ``rmdir`` by path alone would
therefore delete the new holder's lock, and a third process could then
acquire it and refresh beside the second -- with a single-use refresh token,
one of the two POSTs presents a spent token.

The fix keeps the artefact exactly as it is -- a bare directory with an mtime
heartbeat, nothing inside it -- and compares the directory's identity
(``st_dev``, ``st_ino`` and, as the witness, ``st_ctime_ns``) before removing
it. These tests use scratch directories only; no credential file and no
network is involved.
"""

import os
import time
from pathlib import Path

import pytest

from my_claude_code.providers import oauth_file_lock


def _timing(*, heartbeat: float = 0.0) -> oauth_file_lock.LockTiming:
    """A budget in milliseconds: these tests never wait on a live owner."""

    return oauth_file_lock.LockTiming(
        stale_seconds=0.25,
        heartbeat_seconds=heartbeat,
        retries=0,
        retry_min_seconds=0.01,
        retry_max_seconds=0.01,
        backoff=True,
        liveness_seconds=0.0,
    )


def _warnings() -> tuple[list[str], int]:
    """Capture ``WARNING`` records; return the list and the sink id."""

    from loguru import logger

    messages: list[str] = []
    sink_id = logger.add(lambda record: messages.append(record), level="WARNING")
    return messages, sink_id


def _stop(sink_id: int) -> None:
    from loguru import logger

    logger.remove(sink_id)


def test_the_lock_stays_a_bare_directory_and_its_own_release_removes_it(
    tmp_path: Path,
) -> None:
    """The artefact is unchanged: a directory with nothing inside it."""

    lock = tmp_path / "store.json.refresh.lock"
    held = oauth_file_lock.try_acquire(lock, _timing())
    assert held is not None
    try:
        assert lock.is_dir()
        assert list(lock.iterdir()) == [], "the lock must never hold a file"
        assert held._identity is not None
    finally:
        held.release()
    assert not lock.exists(), "a non-stalled holder's release removes its own lock"


def test_a_stalled_holders_release_leaves_the_lock_a_later_holder_created(
    tmp_path: Path,
) -> None:
    """The defect: a release by path deleted the replacement holder's lock.

    The first holder's directory is broken exactly the way ``_try_mkdir``
    breaks a stale one -- ``rmdir`` then ``mkdir`` -- so the second holder's
    directory carries a different identity. The first holder's ``release()``
    must leave it in place (and say so once); the third process then cannot
    acquire a lock that is still held.
    """

    lock = tmp_path / "store.json.refresh.lock"
    stalled = oauth_file_lock.try_acquire(lock, _timing())
    assert stalled is not None
    lock.rmdir()  # the stale break ...
    lock.mkdir()  # ... and the new holder's own directory
    later = oauth_file_lock.try_acquire(lock, _timing())
    assert later is None, "a directory created a moment ago is not stale"

    messages, sink_id = _warnings()
    try:
        stalled.release()
        assert lock.exists(), "the stalled holder removed a live owner's lock"
        stalled.release()  # safe to call twice, and silent the second time
        assert lock.exists()
    finally:
        _stop(sink_id)
    assert len(messages) == 1, messages
    assert "Left the lock" in messages[0] and str(lock) in messages[0]

    comebacker = oauth_file_lock.try_acquire(lock, _timing())
    assert comebacker is None, "a third process acquired a still-held lock"


def test_a_reentrant_double_hold_releases_only_at_the_outermost(tmp_path: Path) -> None:
    """Capture happens once, at the outermost acquire; release only there."""

    lock = tmp_path / "store.json.refresh.lock"
    with oauth_file_lock.hold_sync_reentrant(lock, _timing()) as outer:
        assert outer._identity is not None
        with oauth_file_lock.hold_sync_reentrant(lock, _timing()) as inner:
            assert inner is outer, "the nested hold joins the outer one"
            assert oauth_file_lock.held_lock(lock) is outer
        assert lock.exists(), "the nested exit removed the lock"
    assert not lock.exists(), "the outermost exit did not remove it"
    assert oauth_file_lock.held_lock(lock) is None


def test_a_release_after_the_directory_is_already_gone_is_not_an_error(
    tmp_path: Path,
) -> None:
    """Somebody else broke our stale lock and released theirs: nothing to do."""

    lock = tmp_path / "store.json.refresh.lock"
    held = oauth_file_lock.try_acquire(lock, _timing())
    assert held is not None
    lock.rmdir()
    messages, sink_id = _warnings()
    try:
        held.release()
    finally:
        _stop(sink_id)
    assert messages == [], "an absent directory is not a stranger's lock"


def test_the_heartbeat_notices_a_directory_replaced_under_it(tmp_path: Path) -> None:
    """``touch`` is where a takeover becomes ``compromised``."""

    lock = tmp_path / "store.json.refresh.lock"
    with oauth_file_lock.hold_sync_reentrant(lock, _timing(heartbeat=0.01)) as held:
        lock.rmdir()
        lock.mkdir()
        future = time.time() + 30.0
        os.utime(lock, (future, future))
        held.touch()
        assert held.compromised, "the heartbeat accepted a directory it did not create"
        assert not oauth_file_lock.writes_allowed(held, label="a test store")
    # The replacement holder's directory is not ours to remove, compromised or
    # not: the release compares identity, never the flag.
    assert lock.exists()


def test_a_compromised_hold_refuses_every_write_and_logs_once(tmp_path: Path) -> None:
    """The gate's contract: ``False``, one warning, and the reentrant path."""

    lock = tmp_path / "store.json.refresh.lock"
    with oauth_file_lock.hold_sync_reentrant(lock, _timing()) as held:
        held.compromised = True
        messages, sink_id = _warnings()
        try:
            assert not oauth_file_lock.writes_allowed(held, label="a test store")
            assert not oauth_file_lock.writes_allowed(held, label="a test store")
        finally:
            _stop(sink_id)
        assert len(messages) == 1, messages
        assert "Not writing a test store" in messages[0]
        # The nested store writer joins the outer hold and inherits its
        # verdict: it must not be told it may write.
        with oauth_file_lock.hold_sync_or_skip(lock, _timing()) as allowed:
            assert allowed is False
        held.compromised = False
        with oauth_file_lock.hold_sync_or_skip(lock, _timing()) as allowed:
            assert allowed is True


@pytest.mark.parametrize("error", [FileNotFoundError, PermissionError])
def test_a_release_that_cannot_read_the_directory_does_not_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[OSError]
) -> None:
    """Never a crash in a ``finally``: an unreadable path is left alone."""

    lock = tmp_path / "store.json.refresh.lock"
    held = oauth_file_lock.try_acquire(lock, _timing())
    assert held is not None
    real_stat = Path.stat

    def refusing(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if self == lock:
            raise error(13, "simulated")
        return real_stat(self, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", refusing)
    held.release()
    monkeypatch.undo()
    assert lock.exists(), "an unreadable lock is never removed blindly"
    held.release()
    assert not lock.exists()

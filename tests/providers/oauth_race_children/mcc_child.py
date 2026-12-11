"""One MCC server process, asking for its OAuth credential for a real request.

Started by ``tests/providers/test_oauth_refresh_race_process.py``, with
``HOME``, ``MCC_CONFIG_DIR``, ``CLAUDE_CONFIG_DIR`` and ``CODEX_HOME`` all
inside the test's ``tmp_path``. MCC's real code runs unmodified except for
four seams every child sets before the race starts:

* the token URLs point at the fake endpoint on 127.0.0.1 (its port is read
  from ``--port-file``);
* the lock waiting budget is shrunk (``--stale`` and friends) so a race costs
  seconds, not the real 60 s / 5 x 1-2 s;
* the POST function is wrapped to *count* calls -- it still posts;
* a held lock's heartbeat and release are wrapped to *measure* how old the
  lock got (``max_heartbeat_gap``) -- they still beat and release. Above
  ``--stale`` this process was descheduled long enough for its lock to be
  stale by the protocol, so another racer was allowed to break it.

Modes (``--mode``):

``claude``
    ``AnthropicOAuthAuth(account_id=...).current_tokens(purpose="request")``.
    Whether that credential is SHARED (the fallback to Claude Code's file, or
    an imported record) or NATIVE (MCC's own store) is decided by the files
    the test laid out, exactly as in production.
``codex``
    ``--codex-import`` first imports Codex's ``auth.json`` (which must never
    POST), then ``load_chatgpt_oauth_credentials(purpose="request")``.
``codex-load``
    A pure LOAD during somebody else's refresh: waits for ``--wait-for`` (the
    endpoint's ``inflight-1``), reads MCC's ChatGPT store throughout to prove
    every document it can see is whole, then resolves one pinned account with
    ``load_chatgpt_oauth_credentials``. When ``--gate`` is given, the store
    write it may make waits for that file before landing -- that is how the
    test proves a stale let-go of the store cannot overwrite a refresh's
    rotated token without the write lock.

The race starts when ``<sync>/go`` exists; ``--wait-for`` delays this child
until another marker exists too. Prints one JSON line: the final access
token's ``sha256[:16]``, the POSTs this process made and the decision codes it
logged. Never a token.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tests.support.token_host_block import install_token_host_block

install_token_host_block()


def main() -> int:
    import argparse
    import hashlib
    import json
    import time
    import traceback
    from collections.abc import Callable
    from typing import Any

    main_started = time.monotonic()
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "src"))

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("claude", "codex", "codex-load", "hold"), required=True
    )
    parser.add_argument("--name", required=True)
    parser.add_argument("--port-file", required=True)
    parser.add_argument("--sync-dir", required=True)
    parser.add_argument("--account-id", default="")
    parser.add_argument("--wait-for", default="")
    parser.add_argument("--notify", default="")
    parser.add_argument("--gate", default="")
    parser.add_argument("--stall-after-lock", type=float, default=0.0)
    parser.add_argument("--codex-import", action="store_true")
    parser.add_argument("--stale", type=float, required=True)
    parser.add_argument("--heartbeat", type=float, required=True)
    parser.add_argument("--retries", type=int, required=True)
    parser.add_argument("--retry-min", type=float, required=True)
    parser.add_argument("--retry-max", type=float, required=True)
    parser.add_argument("--liveness", type=float, required=True)
    args = parser.parse_args()
    sync = Path(args.sync_dir)

    result: dict[str, Any] = {
        "role": "mcc",
        "name": args.name,
        "mode": args.mode,
        "ok": False,
        "posts": 0,
        "statuses": [],
        "posts_before_go": 0,
        "decisions": [],
        "max_heartbeat_gap": 0.0,
    }

    def fingerprint(token: str | None) -> str:
        return hashlib.sha256((token or "").encode("utf-8")).hexdigest()[:16]

    def wait_for(path: Path, seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while not path.exists():
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.005)
        return True

    def read_port(path: Path, seconds: float) -> int | None:
        """The endpoint's port, once its file exists AND opens.

        The endpoint writes it with ``os.replace``; on Windows a file renamed a
        moment ago can refuse an open (``PermissionError``) while the rename's
        handle closes or a scanner holds it -- under load, 2026-10-31.
        """
        deadline = time.monotonic() + seconds
        while True:
            try:
                return int(path.read_text(encoding="utf-8"))
            except FileNotFoundError, PermissionError:
                if time.monotonic() >= deadline:
                    return None
                time.sleep(0.005)

    def patch(owner: object, name: str, value: object) -> None:
        """``monkeypatch.setattr`` for a child: the seam must already exist."""
        if not hasattr(owner, name):
            raise AttributeError(f"{owner!r} has no seam {name!r}")
        setattr(owner, name, value)

    def claude_mode(base: str, timing: object) -> Callable[[], None]:
        """Point the Claude provider at the endpoint; return the race's call."""
        import asyncio

        import httpx

        from my_claude_code.providers.anthropic_oauth import credentials as creds
        from my_claude_code.providers.anthropic_oauth import shared
        from my_claude_code.providers.anthropic_oauth.auth import (
            AnthropicOAuthAuth,
        )

        patch(creds, "TOKEN_URL", f"{base}/v1/oauth/token")
        patch(creds, "LEGACY_TOKEN_URL", f"{base}/legacy/v1/oauth/token")
        # Bound by name at import in both modules, so both are patched. The
        # store write lock shares the refresh lock's directory, so it gets the
        # same shrunken budget (and the same stale window).
        patch(creds, "REFRESH_LOCK_TIMING", timing)
        patch(creds, "STORE_WRITE_LOCK_TIMING", timing)
        patch(shared, "REFRESH_LOCK_TIMING", timing)
        patch(shared, "LEGACY_LOCK_TIMING", timing)

        real_post = creds._post_refresh

        async def counting_post(refresh_token: str) -> httpx.Response:
            result["posts"] += 1
            response = await real_post(refresh_token)
            result["statuses"].append(response.status_code)
            return response

        patch(creds, "_post_refresh", counting_post)

        def run() -> None:
            auth = AnthropicOAuthAuth(account_id=args.account_id)
            tokens = asyncio.run(auth.current_tokens(purpose="request"))
            result["credential_mode"] = auth.mode
            result["final_access_fp"] = fingerprint(tokens.access_token)
            result["final_refresh_fp"] = fingerprint(tokens.refresh_token)

        return run

    def codex_mode(base: str, timing: object) -> Callable[[], None]:
        """Point the ChatGPT provider at the endpoint; import; return the call."""
        from my_claude_code.providers.chatgpt_oauth import credentials as creds

        patch(creds, "CODEX_OAUTH_TOKEN_URL", f"{base}/oauth/token")
        patch(creds, "REFRESH_LOCK_TIMING", timing)
        # Store writes share the refresh lock's directory and budget.
        patch(creds, "STORE_WRITE_LOCK_TIMING", timing)

        real_post = creds._refresh_access_token

        def counting_post(
            refresh_token: str,
        ) -> tuple[str, str | None, int | None, str | None]:
            result["posts"] += 1
            try:
                answer = real_post(refresh_token)
            except creds.ChatGPTOAuthRefreshError as error:
                result["statuses"].append(error.status_code)
                raise
            result["statuses"].append(200)
            return answer

        patch(creds, "_refresh_access_token", counting_post)
        if args.codex_import:
            creds.import_codex_cli_tokens()

        def run() -> None:
            credentials = creds.load_chatgpt_oauth_credentials(purpose="request")
            result["credential_mode"] = "shared"
            result["final_access_fp"] = fingerprint(credentials.access_token)
            result["final_refresh_fp"] = fingerprint(credentials.refresh_token)
            result["account_id"] = credentials.account_id

        return run

    def hold_mode(timing: Any) -> Callable[[], None]:
        """Hold MCC's refresh lock, stall past its stale window, release.

        The sleep blocks this process's event loop, so the lock's heartbeat
        never runs -- the process is descheduled, exactly the >60 s stall the
        defect needs, shrunk to the test's budget. Another MCC process is then
        allowed to break the directory and make its own. What this child
        reports is whether its release removed the *other* holder's lock: it
        must not. ``--stall-after-lock`` is required for this mode.
        """
        import asyncio

        from my_claude_code.providers.anthropic_oauth import credentials as creds
        from my_claude_code.providers.oauth_file_lock import hold_reentrant

        if args.stall_after_lock <= 0:
            raise RuntimeError("--mode hold needs --stall-after-lock S")
        lock = creds.native_refresh_lock_path()

        def run() -> None:
            async def hold_then_stall() -> None:
                async with hold_reentrant(lock, timing):
                    # Tells the breaker the directory is this child's before it
                    # starts retrying: the break must happen later, on the
                    # stale directory, not on a first-come mkdir race.
                    (sync / f"lock-held-{args.name}").write_text("1", encoding="utf-8")
                    result["stalled"] = True
                    # Blocking the loop starves the heartbeat task on purpose:
                    # a suspended process does not get to touch its directory.
                    time.sleep(args.stall_after_lock)

            asyncio.run(hold_then_stall())
            result["lock_present_after_release"] = lock.exists()
            result["own_lock_removed"] = not lock.exists()

        return run

    def codex_load_mode(base: str, timing: object) -> Callable[[], None]:
        """Load one pinned account while another process refreshes the store."""
        from my_claude_code.providers.chatgpt_oauth import credentials as creds

        patch(creds, "CODEX_OAUTH_TOKEN_URL", f"{base}/oauth/token")
        patch(creds, "REFRESH_LOCK_TIMING", timing)
        patch(creds, "STORE_WRITE_LOCK_TIMING", timing)

        observed = {"documents": 0, "torn": 0}
        store = creds.chatgpt_oauth_auth_path()
        gate = Path(args.gate) if args.gate else None
        real_write = creds._atomic_write_private_json

        def gated_write(path: Path, payload: dict[str, Any]) -> None:
            # Held a moment open on purpose: the refresh this child races has
            # saved by the time this returns, so a store write that is not
            # serialized lands *after* the rotated token it must not lose.
            if gate is not None and not wait_for(gate, 30.0):
                raise RuntimeError(f"the store-write gate {gate} never opened")
            real_write(path, payload)

        patch(creds, "_atomic_write_private_json", gated_write)

        def read_store_text() -> str | None:
            """One read; a refused open (a rename in flight) is retried.

            Windows can refuse an open while the winner replaces the file.
            That is not a torn document -- only a readable document that is
            not whole counts -- so it is retried a bounded number of times.
            """

            for _ in range(50):
                try:
                    return store.read_text(encoding="utf-8")
                except FileNotFoundError, PermissionError:
                    time.sleep(0.005)
            return None

        def read_until_the_refresh_is_in_flight() -> None:
            marker = Path(args.wait_for)
            deadline = time.monotonic() + 60.0
            while True:
                # Read BEFORE checking the marker, so at least one whole
                # document is always observed even when the POST is already
                # in flight when this child starts.
                text = read_store_text()
                if text is not None:
                    try:
                        document = json.loads(text)
                    except ValueError:
                        document = None
                    accounts = (
                        document.get("accounts") if isinstance(document, dict) else None
                    )
                    if not isinstance(accounts, list) or len(accounts) != 2:
                        observed["torn"] += 1
                    else:
                        observed["documents"] += 1
                if marker.exists():
                    return
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"{marker} never appeared")
                time.sleep(0.005)

        def run() -> None:
            read_until_the_refresh_is_in_flight()
            result["documents"] = observed["documents"]
            result["torn"] = observed["torn"]
            (sync / f"load-start-{args.name}").write_text("1", encoding="utf-8")
            # ``_load_json`` reports a refused open as a credential error; a
            # sharing violation while somebody replaces the file is retried
            # here rather than read as a failure of the load path.
            credentials: Any = None
            for attempt in range(200):
                try:
                    credentials = creds.load_chatgpt_oauth_credentials(
                        pinned_account_id=args.account_id or None,
                        purpose="request",
                    )
                    break
                except creds.ChatGPTOAuthError as error:
                    if "Could not read" not in str(error) or attempt == 199:
                        raise
                    time.sleep(0.005)
            assert credentials is not None
            result["credential_mode"] = "shared"
            result["final_access_fp"] = fingerprint(credentials.access_token)
            result["final_refresh_fp"] = fingerprint(credentials.refresh_token)
            result["account_id"] = credentials.account_id

        return run

    try:
        from loguru import logger

        from my_claude_code.providers import oauth_file_lock

        # -- decisions: record_decision logs one line per code --------------
        prefix = "OAuth credential decision: "

        def capture(message: Any) -> None:
            text = str(message.record["message"])
            if text.startswith(prefix):
                result["decisions"].append(text[len(prefix) :].split(" ", 1)[0])

        logger.remove()
        logger.add(sys.stderr, level="WARNING")
        logger.add(capture, level="INFO", format="{message}")

        # -- a race in seconds: the lock budget, shrunk ---------------------
        timing = oauth_file_lock.LockTiming(
            stale_seconds=args.stale,
            heartbeat_seconds=args.heartbeat,
            retries=args.retries,
            retry_min_seconds=args.retry_min,
            retry_max_seconds=args.retry_max,
            backoff=False,
            liveness_seconds=args.liveness,
            liveness_poll_seconds=0.05,
        )
        patch(oauth_file_lock, "REFRESH_LOCK_TIMING", timing)

        # -- how old a held lock got: measured, never changed ----------------
        # Before each heartbeat (and before the release of a lock that beat):
        # the time since this process last touched it. Only heartbeated locks
        # count -- the storage-write lock never beats -- and a lock somebody
        # else took (``compromised``) is no longer measured.
        beating: set[int] = set()
        real_touch = oauth_file_lock.HeldLock.touch
        real_release = oauth_file_lock.HeldLock.release

        def measure(held: Any) -> None:
            if held._last_touch and not held.compromised:
                age = time.time() - held._last_touch
                result["max_heartbeat_gap"] = round(
                    max(result["max_heartbeat_gap"], age), 3
                )

        def touch(held: Any) -> None:
            measure(held)
            beating.add(id(held))
            real_touch(held)

        def release(held: Any) -> None:
            if id(held) in beating:
                measure(held)
            real_release(held)

        patch(oauth_file_lock.HeldLock, "touch", touch)
        patch(oauth_file_lock.HeldLock, "release", release)

        port = read_port(Path(args.port_file), 60.0)
        if port is None:
            raise RuntimeError("the fake token endpoint never reported its port")
        base = f"http://127.0.0.1:{port}"
        if args.mode == "claude":
            run = claude_mode(base, timing)
        elif args.mode == "codex-load":
            run = codex_load_mode(base, timing)
        elif args.mode == "hold":
            run = hold_mode(timing)
        else:
            run = codex_mode(base, timing)

        result["posts_before_go"] = result["posts"]
        result["startup_seconds"] = round(time.monotonic() - main_started, 3)
        (sync / f"ready-{args.name}").write_text("1", encoding="utf-8")
        if not wait_for(sync / "go", 60.0):
            raise RuntimeError("the go file never appeared")
        if args.wait_for and not wait_for(Path(args.wait_for), 30.0):
            raise RuntimeError(f"{args.wait_for} never appeared")
        started = time.monotonic()
        run()
        if args.notify:
            # Written only after the run returned: for a refresh that means
            # its store write has landed, which is what the gate waits for.
            Path(args.notify).write_text("1", encoding="utf-8")
        result["elapsed"] = round(time.monotonic() - started, 3)
        result["ok"] = True
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        traceback.print_exc()
    print(json.dumps(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

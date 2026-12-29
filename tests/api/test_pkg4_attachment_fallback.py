"""PKG-4 Commit 4 tests: attachment fallback integrity (R-06) & N-B10a-e."""

import asyncio
import base64
import json
import sqlite3
import threading
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from my_claude_code.api import chat_attachment_fallback as bridge
from my_claude_code.application.media import attachment_fallback as fb
from my_claude_code.application.media.attachment_fallback import (
    AttachmentConversionOutcome,
    _decode_b64,
    apply_chat_attachment_fallback,
)
from my_claude_code.application.media.ports import MediaProviderPort
from my_claude_code.application.media.request import (
    MediaAttempt,
    MediaChunk,
    MediaRail,
    MediaRequest,
    MediaResponse,
)
from my_claude_code.application.model_metadata import (
    DeclaredModalities,
    ProviderModelDeclaration,
    ProviderModelInfo,
)
from my_claude_code.application.routing import ResolvedModel
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.config.settings import Settings
from my_claude_code.core.model_ids import ResolutionTier
from my_claude_code.core.openai_chat_completions import OpenAIChatCompletionRequest
from my_claude_code.core.request_log import (
    RequestLogStore,
    get_request_log_store,
    set_request_log_path,
)


@pytest.fixture(autouse=True)
def _isolated_logs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / ".mcc"))
    set_request_log_path(tmp_path / "requests.db")
    yield
    store = get_request_log_store()
    if store is not None:
        store.close()
    set_request_log_path(None)


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "CHAT_AUDIO_FALLBACK_MODE": "asr",
        "CHAT_PDF_FALLBACK_MODE": "ocr",
        "REQUEST_LOG_ENABLED": True,
        "COST_ESTIMATION_ENABLED": True,
    }
    base.update(overrides)
    return Settings.model_validate(base)


def test_r06_empty_asr_and_blank_ocr_preserve_original_blocks() -> None:
    s = _settings()
    audio_b64 = base64.b64encode(b"audio-bytes-1").decode("ascii")
    pdf_b64 = base64.b64encode(b"%PDF-1.4-bytes").decode("ascii")
    audio_block = {
        "type": "input_audio",
        "input_audio": {"data": audio_b64, "format": "wav"},
    }
    pdf_block = {
        "type": "document",
        "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": pdf_b64,
        },
    }
    messages = [{"role": "user", "content": [audio_block, pdf_block]}]

    async def empty_asr(_raw: bytes, _mime: str, _fn: str) -> str:
        return ""

    async def blank_ocr(
        _raw: bytes, _mime: str, _fn: str
    ) -> AttachmentConversionOutcome:
        return AttachmentConversionOutcome(status="empty", text="   \n\t  ")

    res = asyncio.run(
        apply_chat_attachment_fallback(
            messages,
            settings=s,
            transcribe=empty_asr,
            ocr=blank_ocr,
            supports_native_audio=False,
            supports_native_pdf=False,
        )
    )
    assert res.changed is False
    assert res.audio_converted == 0
    assert res.pdf_converted == 0
    assert res.messages is messages
    assert res.messages[0]["content"] == [audio_block, pdf_block]


def test_r06_per_request_dedup_converts_repeated_attachment_once() -> None:
    s = _settings()
    audio_b64 = base64.b64encode(b"same-audio-bytes").decode("ascii")
    pdf_b64 = base64.b64encode(b"%PDF-same-pdf-bytes").decode("ascii")
    audio_block = {
        "type": "input_audio",
        "input_audio": {"data": audio_b64, "format": "wav"},
    }
    pdf_block = {
        "type": "document",
        "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": pdf_b64,
        },
    }
    # 2 turns x 3 copies = 6 occurrences of each attachment in ONE request
    messages = [
        {"role": "user", "content": [audio_block, audio_block, audio_block]},
        {"role": "user", "content": [pdf_block, pdf_block, pdf_block]},
        {"role": "user", "content": [audio_block, audio_block, audio_block]},
        {"role": "user", "content": [pdf_block, pdf_block, pdf_block]},
    ]
    calls = {"asr": 0, "ocr": 0}

    async def fake_asr(_raw: bytes, _mime: str, _fn: str) -> str:
        calls["asr"] += 1
        return "hello dedup"

    async def fake_ocr(_raw: bytes, _mime: str, _fn: str) -> str:
        calls["ocr"] += 1
        return "pdf dedup"

    res = asyncio.run(
        apply_chat_attachment_fallback(
            messages,
            settings=s,
            transcribe=fake_asr,
            ocr=fake_ocr,
            supports_native_audio=False,
            supports_native_pdf=False,
        )
    )
    assert res.changed is True
    assert res.audio_converted == 6
    assert res.pdf_converted == 6
    assert calls == {"asr": 1, "ocr": 1}
    assert all(
        b["text"] == "[Audio transcript: hello dedup]"
        for b in res.messages[0]["content"]
    )
    assert all(
        b["text"] == "[Document text: pdf dedup]" for b in res.messages[1]["content"]
    )


def test_nb10a_bare_model_name_resolves_native_modalities() -> None:
    native_info = ProviderModelInfo(
        model_id="gemini/gemini-2.5-flash",
        declared=ProviderModelDeclaration(
            modalities=DeclaredModalities(
                inputs=("text", "audio", "pdf"), outputs=("text",)
            )
        ),
    )

    class _ReqSvc:
        def cached_prefixed_model_infos(self) -> tuple[ProviderModelInfo, ...]:
            return (native_info,)

        def model_modalities_lookup(self) -> Any:
            return lambda _p, _m: (None, None)

    services: Any = type("Svc", (), {"requests": _ReqSvc()})()
    assert bridge._native_input_modalities(services, "gemini-2.5-flash") == (True, True)
    assert bridge._native_input_modalities(services, "gemini/gemini-2.5-flash") == (
        True,
        True,
    )

    # Disagreeing providers on bare tail -> None (unknown, never guess)
    other_info = ProviderModelInfo(
        model_id="other/gemini-2.5-flash",
        declared=ProviderModelDeclaration(
            modalities=DeclaredModalities(inputs=("text",), outputs=("text",))
        ),
    )

    class _ConflictSvc:
        def cached_prefixed_model_infos(self) -> tuple[ProviderModelInfo, ...]:
            return (native_info, other_info)

        def model_modalities_lookup(self) -> Any:
            return lambda _p, _m: (None, None)

    conflict_svc: Any = type("Svc", (), {"requests": _ConflictSvc()})()
    assert bridge._native_input_modalities(conflict_svc, "gemini-2.5-flash") == (
        None,
        None,
    )

    # Ladder fallback when declared modalities are absent on cached info
    bare_cache = ProviderModelInfo(model_id="open_router/google/gemini-2.5-pro")

    class _LadderSvc:
        def cached_prefixed_model_infos(self) -> tuple[ProviderModelInfo, ...]:
            return (bare_cache,)

        def model_modalities_lookup(self) -> Any:
            def _lookup(provider: str, model: str) -> Any:
                if (provider, model) == ("open_router", "google/gemini-2.5-pro"):
                    return (
                        DeclaredModalities(inputs=("text", "audio"), outputs=("text",)),
                        ResolutionTier.OPENROUTER_EXACT,
                    )
                return None, None

            return _lookup

    ladder_svc: Any = type("Svc", (), {"requests": _LadderSvc()})()
    assert bridge._native_input_modalities(ladder_svc, "google/gemini-2.5-pro") == (
        True,
        False,
    )


def test_nb10b_zero_attachment_request_skips_model_dump() -> None:
    s = _settings(MODEL_ASR="openai/whisper-1", MODEL_OCR="mistral/ocr-1")
    req = OpenAIChatCompletionRequest.model_validate(
        {
            "model": "openai/gpt-4o",
            "messages": [{"role": "user", "content": "plain text only"}],
        }
    )
    msg_cls = type(req.messages[0])
    services: Any = type("Svc", (), {"requests": object(), "media": None})()
    with patch.object(
        msg_cls,
        "model_dump",
        side_effect=AssertionError("model_dump must not run when no attachments exist"),
    ):
        out = asyncio.run(
            bridge.maybe_rewrite_chat_completion_attachments(
                services, s, req, request_id="parent-0"
            )
        )
    assert out is req


def test_nb10c_large_base64_decodes_and_hashes_off_event_loop() -> None:
    payload = b"A" * 24_000
    b64 = base64.b64encode(payload).decode("ascii")
    assert len(b64) >= fb._OFFLOAD_B64_THRESHOLD_CHARS
    loop_tid = threading.get_ident()
    seen_tids: list[int] = []

    orig = fb._decode_b64_and_hash

    def _spy(data: str) -> tuple[bytes, str] | None:
        seen_tids.append(threading.get_ident())
        return orig(data)

    async def _run() -> tuple[bytes, str] | None:
        with patch.object(fb, "_decode_b64_and_hash", _spy):
            return await fb._decode_and_hash_async(b64)

    result = asyncio.run(_run())
    assert result is not None
    assert result[0] == payload
    assert seen_tids and all(tid != loop_tid for tid in seen_tids)


def test_nb10d_fallback_asr_and_ocr_log_attributable_child_rows(
    tmp_path: Path,
) -> None:
    class _FakeMediaProvider(MediaProviderPort):
        @property
        def credential_label(self) -> str | None:
            return "fake"

        def throttle_remaining(self, model: str | None = None) -> float:
            return 0.0

        def supports(self, request: MediaRequest) -> bool:
            return True

        def preflight(self, attempt: MediaAttempt) -> None:
            return None

        async def execute(
            self, attempt: MediaAttempt, *, request_id: str | None = None
        ) -> AsyncIterator[MediaChunk]:
            if attempt.request.rail is MediaRail.ASR:
                body = json.dumps({"text": "child transcript"}).encode("utf-8")
            else:
                body = json.dumps({"text": "child ocr text"}).encode("utf-8")
            yield MediaResponse(
                status_code=200,
                body=body,
                content_type="application/json",
                media_surface="openai_transcriptions",
            )

    class _FakeMedia:
        def resolver(self, _settings: Settings) -> Any:
            return lambda _pid: _FakeMediaProvider()

    class _FakePlan:
        def model_refs(self) -> tuple[str, ...]:
            return ("openai/whisper-1",)

    s = _settings(MODEL_ASR="openai/whisper-1", MODEL_OCR="mistral/ocr-1")
    services: Any = type("Svc", (), {"media": _FakeMedia(), "requests": object()})()

    class _FakeExec:
        def __init__(self, _resolver: Any) -> None:
            pass

        async def execute(
            self,
            plan: Any,
            *,
            request_id: str | None = None,
            on_attempt: Any = None,
            on_attempt_result: Any = None,
        ) -> AsyncIterator[MediaChunk]:
            async for chunk in _FakeMediaProvider().execute(
                MediaAttempt(
                    request=MediaRequest(
                        operation="transcribe",
                        rail=MediaRail.ASR,
                        model="whisper-1",
                        body={},
                    ),
                    resolved=ResolvedModel(
                        original_model="openai/whisper-1",
                        provider_id="openai",
                        provider_model="whisper-1",
                        provider_model_ref="openai/whisper-1",
                        reasoning_preference=ReasoningPreference.INHERIT,
                    ),
                ),
                request_id=request_id,
            ):
                yield chunk

    async def _run() -> None:
        with (
            patch.object(bridge, "MediaExecutor", _FakeExec),
            patch.object(
                bridge,
                "MediaRouter",
                return_value=type("R", (), {"plan": lambda _s, _r: _FakePlan()})(),
            ),
        ):
            asr = bridge._make_asr_converter(services, s, request_id="parent-req-123")
            assert asr is not None
            outcome = await asr(b"audio", "audio/wav", "clip.wav")
            assert outcome == AttachmentConversionOutcome(
                status="ok", text="child transcript"
            )

    asyncio.run(_run())
    # Flush cleanly via close() (matches RequestLogStore lifecycle)
    store = get_request_log_store()
    assert store is not None
    store.close()
    db_path = tmp_path / "requests.db"
    reader = RequestLogStore(db_path)
    try:
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                "SELECT id, protocol, media_operation, status FROM requests"
            ).fetchall()
        assert len(rows) == 1
        child_id, protocol, media_op, status = rows[0]
        assert child_id != "parent-req-123"
        assert protocol == "chat_attachment_fallback"
        assert media_op == "transcribe"
        assert status == "success"
        detail = reader.get_request(child_id)
        assert detail is not None
        params = detail["params"]
        assert isinstance(params, dict)
        assert params["media"]["parent_request_id"] == "parent-req-123"
        assert params["media"]["origin"] == "chat_attachment_fallback"
    finally:
        reader.close()


def test_nb10e_strict_base64_rejects_garbage_allows_mime_wrapping() -> None:
    # Malformed non-base64 chars embedded inside valid-length base64 MUST be
    # rejected under validate=True (validate=False silently strips punctuation
    # and returns b"abcdef"!).
    assert _decode_b64("YWJj$ZGVm") is None
    assert _decode_b64("YWJj!ZGVm") is None
    assert _decode_b64("YWJj$GVm") is None
    assert _decode_b64("ab!c") is None
    assert _decode_b64("!!!@@@###===") is None
    # Legitimate wrapped MIME base64 still decodes cleanly
    wrapped = "YWJj\r\n  ZGVm\n"
    assert _decode_b64(wrapped) == b"abcdef"


def test_default_off_returns_exact_same_object_identity() -> None:
    s_off = Settings.model_validate(
        {"CHAT_AUDIO_FALLBACK_MODE": "off", "CHAT_PDF_FALLBACK_MODE": "off"}
    )
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    calls = 0

    async def _never(*_args: Any) -> str:
        nonlocal calls
        calls += 1
        return "nope"

    res = asyncio.run(
        apply_chat_attachment_fallback(
            messages, settings=s_off, transcribe=_never, ocr=_never
        )
    )
    assert res.messages is messages
    assert res.changed is False
    assert calls == 0

"""Regression tests for PKG-3: async job normalization, CDN policy, FAL 2-step & driver fixes."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from my_claude_code.api import media_video_routes as vr
from my_claude_code.application.media.request import (
    MediaRail,
    MediaRequest,
    MediaResponse,
)
from my_claude_code.application.route_health import RouteHealthRegistry
from my_claude_code.config.media_drivers import (
    MEDIA_DRIVERS,
    driver_spec_for_shape,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_RETRIEVE,
    MEDIA_SHAPE_AGNES_ASYNC,
    MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS,
    MEDIA_SHAPE_CUSTOM_ASYNC_JSON,
    MEDIA_SHAPE_FAL_QUEUE,
    MEDIA_SHAPE_GEMINI_VEO_LRO,
    MEDIA_SHAPE_KLING_TASKS,
    MEDIA_SHAPE_LUMA_GENERATIONS,
    MEDIA_SHAPE_MINIMAX_MEDIA,
    MEDIA_SHAPE_OPENAI_VIDEOS,
    MEDIA_SHAPE_REPLICATE_PREDICTIONS,
    MEDIA_SHAPE_RUNWAY_TASKS,
    MediaSurface,
)
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.media.jobs import PinnedMediaClient
from my_claude_code.providers.media.leaf import MediaLeaf, parse_driver_job
from my_claude_code.providers.rate_limit import ProviderRateLimiter


# ---------------------------------------------------------------- Commit 1: N-B5, N-B6, N-B3


def test_parse_driver_job_int_one_percent_stays_one() -> None:
    """N-B5: explicit progress_unit prevents progress=1 from scaling to 100%."""

    oai_spec = driver_spec_for_shape(MEDIA_SHAPE_OPENAI_VIDEOS)
    assert oai_spec is not None
    assert oai_spec.progress_unit == "percent"
    oai_int = parse_driver_job(
        json.dumps({"id": "oai-1", "status": "in_progress", "progress": 1}).encode(),
        oai_spec,
    )
    assert oai_int is not None
    assert oai_int.progress == 1
    oai_float = parse_driver_job(
        json.dumps({"id": "oai-1", "status": "in_progress", "progress": 1.0}).encode(),
        oai_spec,
    )
    assert oai_float is not None
    assert oai_float.progress == 1

    veo_spec = driver_spec_for_shape(MEDIA_SHAPE_GEMINI_VEO_LRO)
    assert veo_spec is not None
    assert veo_spec.progress_unit == "percent"
    veo_int = parse_driver_job(
        json.dumps(
            {
                "name": "models/veo/operations/veo-1",
                "done": False,
                "metadata": {"progressPercent": 1},
            }
        ).encode(),
        veo_spec,
    )
    assert veo_int is not None
    assert veo_int.progress == 1

    rw_spec = driver_spec_for_shape(MEDIA_SHAPE_RUNWAY_TASKS)
    assert rw_spec is not None
    assert rw_spec.progress_unit == "fraction"
    rw_75 = parse_driver_job(
        json.dumps({"id": "rw-1", "status": "RUNNING", "progress": 0.75}).encode(),
        rw_spec,
    )
    assert rw_75 is not None
    assert rw_75.progress == 75
    rw_100 = parse_driver_job(
        json.dumps({"id": "rw-1", "status": "RUNNING", "progress": 1.0}).encode(),
        rw_spec,
    )
    assert rw_100 is not None
    assert rw_100.progress == 100
    rw_29 = parse_driver_job(
        json.dumps({"id": "rw-1", "status": "RUNNING", "progress": 0.29}).encode(),
        rw_spec,
    )
    assert rw_29 is not None
    assert rw_29.progress == 29

    # Percent drivers never multiply fractional values either.
    for shape in (
        MEDIA_SHAPE_OPENAI_VIDEOS,
        MEDIA_SHAPE_GEMINI_VEO_LRO,
        MEDIA_SHAPE_AGNES_ASYNC,
        MEDIA_SHAPE_CUSTOM_ASYNC_JSON,
    ):
        assert MEDIA_DRIVERS[shape].progress_unit == "percent"


def test_minimax_success_envelope_has_no_error_and_failure_keeps_message() -> None:
    """N-B6: MiniMax base_resp.status_msg='success' must not become error on ok."""

    mm_spec = driver_spec_for_shape(MEDIA_SHAPE_MINIMAX_MEDIA)
    assert mm_spec is not None
    for raw_status, expected_status in (
        ("Preparing", "queued"),
        ("Queueing", "queued"),
        ("Processing", "in_progress"),
        ("Success", "completed"),
    ):
        parsed = parse_driver_job(
            json.dumps(
                {
                    "task_id": "mm-1",
                    "status": raw_status,
                    "base_resp": {"status_code": 0, "status_msg": "success"},
                }
            ).encode(),
            mm_spec,
        )
        assert parsed is not None
        assert parsed.status == expected_status
        assert parsed.error_message is None

    failed = parse_driver_job(
        json.dumps(
            {
                "task_id": "mm-1",
                "status": "Fail",
                "base_resp": {"status_code": 1001, "status_msg": "quota exceeded"},
            }
        ).encode(),
        mm_spec,
    )
    assert failed is not None
    assert failed.status == "failed"
    assert failed.error_message == "quota exceeded"

    # Non-zero status_code surfaces error even before status flips to Fail.
    nonzero = parse_driver_job(
        json.dumps(
            {
                "task_id": "mm-1",
                "status": "Processing",
                "base_resp": {
                    "status_code": 1008,
                    "status_msg": "insufficient balance",
                },
            }
        ).encode(),
        mm_spec,
    )
    assert nonzero is not None
    assert nonzero.error_message == "insufficient balance"


def test_kling_success_msg_ignored_when_ok_and_all_driver_status_maps_complete() -> (
    None
):
    """N-B3: verify complete status normalization and error extraction across drivers."""

    cases = [
        (MEDIA_SHAPE_FAL_QUEUE, {"request_id": "f1", "status": "IN_QUEUE"}, "queued"),
        (
            MEDIA_SHAPE_FAL_QUEUE,
            {"request_id": "f1", "status": "IN_PROGRESS"},
            "in_progress",
        ),
        (
            MEDIA_SHAPE_FAL_QUEUE,
            {"request_id": "f1", "status": "COMPLETED"},
            "completed",
        ),
        (MEDIA_SHAPE_FAL_QUEUE, {"request_id": "f1", "status": "FAILED"}, "failed"),
        (
            MEDIA_SHAPE_REPLICATE_PREDICTIONS,
            {"id": "r1", "status": "starting"},
            "queued",
        ),
        (
            MEDIA_SHAPE_REPLICATE_PREDICTIONS,
            {"id": "r1", "status": "processing"},
            "in_progress",
        ),
        (
            MEDIA_SHAPE_REPLICATE_PREDICTIONS,
            {"id": "r1", "status": "succeeded"},
            "completed",
        ),
        (
            MEDIA_SHAPE_REPLICATE_PREDICTIONS,
            {"id": "r1", "status": "canceled"},
            "failed",
        ),
        (MEDIA_SHAPE_RUNWAY_TASKS, {"id": "rw1", "status": "THROTTLED"}, "queued"),
        (MEDIA_SHAPE_RUNWAY_TASKS, {"id": "rw1", "status": "PENDING"}, "queued"),
        (MEDIA_SHAPE_RUNWAY_TASKS, {"id": "rw1", "status": "RUNNING"}, "in_progress"),
        (MEDIA_SHAPE_RUNWAY_TASKS, {"id": "rw1", "status": "SUCCEEDED"}, "completed"),
        (MEDIA_SHAPE_RUNWAY_TASKS, {"id": "rw1", "status": "CANCELLED"}, "failed"),
        (
            MEDIA_SHAPE_KLING_TASKS,
            {"code": 0, "data": {"task_id": "k1", "task_status": "submitted"}},
            "queued",
        ),
        (
            MEDIA_SHAPE_KLING_TASKS,
            {"code": 0, "data": {"task_id": "k1", "task_status": "pending"}},
            "queued",
        ),
        (
            MEDIA_SHAPE_KLING_TASKS,
            {"code": 0, "data": {"task_id": "k1", "task_status": "processing"}},
            "in_progress",
        ),
        (
            MEDIA_SHAPE_KLING_TASKS,
            {"code": 0, "data": {"task_id": "k1", "task_status": "succeed"}},
            "completed",
        ),
        (
            MEDIA_SHAPE_KLING_TASKS,
            {
                "code": 0,
                "data": {
                    "task_id": "k1",
                    "task_status": "failed",
                    "task_status_msg": "Prompt rejected",
                },
            },
            "failed",
        ),
        (MEDIA_SHAPE_LUMA_GENERATIONS, {"id": "l1", "state": "queued"}, "queued"),
        (
            MEDIA_SHAPE_LUMA_GENERATIONS,
            {"id": "l1", "state": "dreaming"},
            "in_progress",
        ),
        (
            MEDIA_SHAPE_LUMA_GENERATIONS,
            {"id": "l1", "state": "completed"},
            "completed",
        ),
        (
            MEDIA_SHAPE_LUMA_GENERATIONS,
            {"id": "l1", "state": "failed", "failure_reason": "NSFW prompt"},
            "failed",
        ),
        (
            MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS,
            {"id": "a1", "status": "error", "error": "Bad audio"},
            "failed",
        ),
    ]
    for shape, payload, expected in cases:
        spec = driver_spec_for_shape(shape)
        parsed = parse_driver_job(json.dumps(payload).encode(), spec)
        assert parsed is not None
        assert parsed.status == expected, f"{shape}: {payload} -> {parsed.status}"

    kling_ok = parse_driver_job(
        json.dumps(
            {
                "code": 0,
                "data": {
                    "task_id": "k1",
                    "task_status": "succeed",
                    "task_status_msg": "success",
                },
            }
        ).encode(),
        driver_spec_for_shape(MEDIA_SHAPE_KLING_TASKS),
    )
    assert kling_ok is not None
    assert kling_ok.error_message is None


# ---------------------------------------------------------------- Commit 2: R-04, R-05, N-B1, N-B2, N-B12d


async def _empty_stream():
    if False:
        yield None


_ALL_11_ASYNC_CASES = [
    (
        MEDIA_SHAPE_FAL_QUEUE,
        {
            "request_id": "fal-1",
            "status": "IN_QUEUE",
            "status_url": "https://queue.fal.run/fal-ai/kling/requests/fal-1/status",
            "response_url": "https://queue.fal.run/fal-ai/kling/requests/fal-1",
        },
        "fal-1",
        "queued",
        {"request_id": "fal-1", "status": "IN_PROGRESS"},
        "in_progress",
        0,
        {"request_id": "fal-1", "status": "COMPLETED"},
        "completed",
        {"request_id": "fal-1", "status": "FAILED", "error": "fal boom"},
        "fal boom",
    ),
    (
        MEDIA_SHAPE_REPLICATE_PREDICTIONS,
        {"id": "rep-1", "status": "starting"},
        "rep-1",
        "queued",
        {"id": "rep-1", "status": "processing"},
        "in_progress",
        0,
        {
            "id": "rep-1",
            "status": "succeeded",
            "output": "https://replicate.delivery/out.mp4",
        },
        "completed",
        {"id": "rep-1", "status": "failed", "error": "rep boom"},
        "rep boom",
    ),
    (
        MEDIA_SHAPE_RUNWAY_TASKS,
        {"id": "rw-1", "status": "PENDING"},
        "rw-1",
        "queued",
        {"id": "rw-1", "status": "RUNNING", "progress": 0.75},
        "in_progress",
        75,
        {
            "id": "rw-1",
            "status": "SUCCEEDED",
            "output": ["https://dnznrvs05pmza.cloudfront.net/rw.mp4"],
        },
        "completed",
        {"id": "rw-1", "status": "FAILED", "failure": "Content policy"},
        "Content policy",
    ),
    (
        MEDIA_SHAPE_KLING_TASKS,
        {"code": 0, "data": {"task_id": "kl-1", "task_status": "submitted"}},
        "kl-1",
        "queued",
        {"code": 0, "data": {"task_id": "kl-1", "task_status": "processing"}},
        "in_progress",
        0,
        {
            "code": 0,
            "data": {
                "task_id": "kl-1",
                "task_status": "succeed",
                "task_result": {"videos": [{"url": "https://cdn.klingai.com/v.mp4"}]},
            },
        },
        "completed",
        {
            "code": 0,
            "data": {
                "task_id": "kl-1",
                "task_status": "failed",
                "task_status_msg": "Prompt rejected",
            },
        },
        "Prompt rejected",
    ),
    (
        MEDIA_SHAPE_LUMA_GENERATIONS,
        {"id": "luma-1", "state": "queued"},
        "luma-1",
        "queued",
        {"id": "luma-1", "state": "dreaming"},
        "in_progress",
        0,
        {
            "id": "luma-1",
            "state": "completed",
            "assets": {"video": "https://storage.cdn-luma.com/out.mp4"},
        },
        "completed",
        {"id": "luma-1", "state": "failed", "failure_reason": "NSFW prompt"},
        "NSFW prompt",
    ),
    (
        MEDIA_SHAPE_MINIMAX_MEDIA,
        {
            "task_id": "mm-1",
            "status": "Preparing",
            "base_resp": {"status_code": 0, "status_msg": "success"},
        },
        "mm-1",
        "queued",
        {
            "task_id": "mm-1",
            "status": "Queueing",
            "base_resp": {"status_code": 0, "status_msg": "success"},
        },
        "queued",
        0,
        {
            "task_id": "mm-1",
            "status": "Success",
            "video_url": "https://minimax.io/v.mp4",
            "base_resp": {"status_code": 0, "status_msg": "success"},
        },
        "completed",
        {
            "task_id": "mm-1",
            "status": "Fail",
            "base_resp": {"status_code": 1001, "status_msg": "quota exceeded"},
        },
        "quota exceeded",
    ),
    (
        MEDIA_SHAPE_ASSEMBLYAI_TRANSCRIPTS,
        {"id": "aai-1", "status": "queued"},
        "aai-1",
        "queued",
        {"id": "aai-1", "status": "processing"},
        "in_progress",
        0,
        {"id": "aai-1", "status": "completed", "text": "hello"},
        "completed",
        {"id": "aai-1", "status": "error", "error": "Bad audio"},
        "Bad audio",
    ),
    (
        MEDIA_SHAPE_AGNES_ASYNC,
        {"id": "ag-1", "status": "pending"},
        "ag-1",
        "queued",
        {"id": "ag-1", "status": "in_progress", "progress": 50},
        "in_progress",
        50,
        {
            "id": "ag-1",
            "status": "completed",
            "video_url": "https://cdn.agnes-cdn.com/out.mp4",
        },
        "completed",
        {"id": "ag-1", "status": "failed", "error": "agnes boom"},
        "agnes boom",
    ),
    (
        MEDIA_SHAPE_CUSTOM_ASYNC_JSON,
        {"id": "cu-1", "status": "queued"},
        "cu-1",
        "queued",
        {"id": "cu-1", "status": "processing"},
        "in_progress",
        0,
        {
            "id": "cu-1",
            "status": "completed",
            "result_url": "https://custom.example/cu-1.mp4",
        },
        "completed",
        {"id": "cu-1", "status": "failed", "error": "cu boom"},
        "cu boom",
    ),
    (
        MEDIA_SHAPE_OPENAI_VIDEOS,
        {"id": "oai-1", "status": "queued", "progress": 0},
        "oai-1",
        "queued",
        {"id": "oai-1", "status": "in_progress", "progress": 1},
        "in_progress",
        1,
        {"id": "oai-1", "status": "completed", "progress": 100, "seconds": 8},
        "completed",
        {"id": "oai-1", "status": "failed", "error": "oai boom"},
        "oai boom",
    ),
    (
        MEDIA_SHAPE_GEMINI_VEO_LRO,
        {"name": "models/veo/operations/veo-1", "done": False},
        "models/veo/operations/veo-1",
        "in_progress",
        {
            "name": "models/veo/operations/veo-1",
            "done": False,
            "metadata": {"progressPercent": 1},
        },
        "in_progress",
        1,
        {
            "name": "models/veo/operations/veo-1",
            "done": True,
            "response": {
                "generateVideoResponse": {
                    "generatedSamples": [
                        {
                            "video": {
                                "uri": "https://generativelanguage.googleapis.com/v1/files/x"
                            }
                        }
                    ]
                }
            },
        },
        "completed",
        {
            "name": "models/veo/operations/veo-1",
            "done": True,
            "error": {"message": "veo boom"},
        },
        "veo boom",
    ),
]


def test_all_11_async_drivers_create_and_poll_via_canonical_job() -> None:
    """R-04, R-05, N-B1, N-B2, N-B3, N-B5, N-B6 across all 11 async shapes."""

    async def run() -> None:
        for (
            shape,
            create_payload,
            expected_id,
            expected_create_status,
            run_payload,
            expected_run_status,
            expected_run_progress,
            done_payload,
            expected_done_status,
            fail_payload,
            expected_error,
        ) in _ALL_11_ASYNC_CASES:
            spec = driver_spec_for_shape(shape)
            create_body = json.dumps(create_payload).encode()
            create_job = parse_driver_job(create_body, spec)
            assert create_job is not None and create_job.id == expected_id
            store = MagicMock()
            capture = SimpleNamespace(
                request_id="req-1",
                proxy_label=None,
                routed=SimpleNamespace(
                    resolved=SimpleNamespace(
                        provider_id="custom_a", provider_model="fixture"
                    )
                ),
                set_job=MagicMock(),
                set_diagnostics_outputs=MagicMock(),
                finish=AsyncMock(),
                finish_answered=AsyncMock(),
            )
            req = MediaRequest(
                operation="video_create",
                rail=MediaRail.VIDEO,
                model="custom_a/fixture",
                body={"prompt": "test"},
            )
            complete = vr._video_complete(MagicMock(), req)
            with (
                patch.object(
                    vr, "store_from_settings_off_loop", AsyncMock(return_value=store)
                ),
                patch.object(vr, "answering_key", return_value=(0, "k0", "fp0")),
            ):
                resp = await complete(
                    MediaResponse(
                        200,
                        "application/json",
                        create_body,
                        media_surface=shape,
                        poll_url=create_job.poll_url,
                        content_url=create_job.content_url,
                        job=create_job,
                    ),
                    _empty_stream(),
                    SimpleNamespace(settings=object(), release=AsyncMock()),
                    capture,
                    MagicMock(),
                )
            assert resp.status_code == 200, f"{shape} create failed: {resp.body}"
            assert store.insert_media_job.call_count == 1, shape
            record = store.insert_media_job.call_args.args[0]
            assert record.upstream_id == expected_id, shape
            assert record.status == expected_create_status, shape
            if shape == MEDIA_SHAPE_MINIMAX_MEDIA:
                assert record.error is None

            # Poll running / done / failed
            for payload, exp_status, exp_prog, exp_err in (
                (run_payload, expected_run_status, expected_run_progress, None),
                (done_payload, expected_done_status, 100, None),
                (fail_payload, "failed", 0, expected_error),
            ):
                pbody = json.dumps(payload).encode()
                pjob = parse_driver_job(pbody, spec)
                assert pjob is not None
                row = {
                    "job_id": "video_abc",
                    "request_id": "req-1",
                    "provider": "custom_a",
                    "model": "fixture",
                    "upstream_id": expected_id,
                    "status": "queued",
                    "progress": 0,
                    "job_dialect": shape,
                    "poll_url": None,
                    "content_url": None,
                }
                client = SimpleNamespace(
                    call=AsyncMock(
                        return_value=MediaResponse(
                            200,
                            "application/json",
                            pbody,
                            poll_url=pjob.poll_url,
                            content_url=pjob.content_url,
                            job=pjob,
                        )
                    )
                )
                updated, upstream = await vr._poll(MagicMock(), client, row, "req-2")
                assert updated["status"] == exp_status, (shape, payload, updated)
                assert upstream.status == exp_status, (shape, payload, upstream)
                assert updated["progress"] == exp_prog, (shape, payload, updated)
                assert updated.get("error") == exp_err, (shape, payload, updated)

    asyncio.run(run())


def test_pinned_client_populates_job_off_loop_and_resolves_create_surface_id() -> None:
    """N-B12d: jobs.py offloads parse_driver_job via to_thread and matches create surface_id."""

    seen_on_thread: list[bool] = []
    surfaces = (
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            shape=MEDIA_SHAPE_RUNWAY_TASKS,
            path="v1/image_to_video",
            surface_id="rw_create_id",
        ),
        MediaSurface(
            operation=MEDIA_OPERATION_VIDEO_RETRIEVE,
            shape=MEDIA_SHAPE_RUNWAY_TASKS,
            path="v1/tasks/{id}",
            surface_id="rw_retrieve_id",
        ),
    )

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"id": "rw-99", "status": "RUNNING", "progress": 0.75}
        )

    def spy_parse(body: bytes, spec=None):
        try:
            asyncio.get_running_loop()
            seen_on_thread.append(False)
        except RuntimeError:
            seen_on_thread.append(True)
        return parse_driver_job(body, spec)

    async def run() -> None:
        leaf = MediaLeaf(
            provider_id="runway_test",
            config=ProviderConfig(
                api_key="rk",
                base_url="https://api.dev.runwayml.com",
                http_connect_timeout=5.0,
                http_read_timeout=5.0,
                http_write_timeout=5.0,
            ),
            surfaces=surfaces,
            rate_limiter=ProviderRateLimiter(
                rate_limit=0,
                rate_window=1.0,
                max_concurrency=2,
                max_retries=0,
                backoff_base_seconds=0.01,
                backoff_max_seconds=0.01,
                backoff_jitter_seconds=0.0,
            ),
            transport=httpx.MockTransport(handler),
        )
        pinned = PinnedMediaClient(
            leaf, key_index=0, state=None, health=RouteHealthRegistry()
        )
        try:
            with patch(
                "my_claude_code.providers.media.jobs.parse_driver_job",
                side_effect=spy_parse,
            ):
                resp = await pinned.call(
                    MEDIA_OPERATION_VIDEO_RETRIEVE,
                    "rw-99",
                    model="gen4_turbo",
                    request_id="req-99",
                    job_dialect="rw_create_id",
                )
        finally:
            await leaf.cleanup()
        assert seen_on_thread == [True]
        assert resp.job is not None
        assert resp.job.id == "rw-99"
        assert resp.job.status == "in_progress"
        assert resp.job.progress == 75

    asyncio.run(run())

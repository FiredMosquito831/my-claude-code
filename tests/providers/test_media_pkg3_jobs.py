"""Regression tests for PKG-3: async job normalization, CDN policy, FAL 2-step & driver fixes."""

import json
from my_claude_code.config.media_drivers import (
    MEDIA_DRIVERS,
    driver_spec_for_shape,
)
from my_claude_code.config.media_surfaces import (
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
)
from my_claude_code.providers.media.leaf import parse_driver_job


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

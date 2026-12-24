"""F-MEM-4: bounds on the models.dev catalogue caches.

Measured on the operator's 7.92 MB cache (scratch copy, read-only): the parsed
payload is 28.06 MB and every index derived from it adds more (flattened 2.18,
cross-provider 4.39, reasoning 4.07, 3 field indexes 1.4, 2 field cross
indexes 0.96, rows 3.15 MB; description field index 3.59 MB walked);
_field_answer_cache (20,000 entries) and _display_fact_cache (50,000) were
bounded only by entry count. Now: the parsed payloads share a 64 MiB byte
budget beside the 4-path cap and evicting one forgets every index derived from
it; every path-keyed derived index keeps at most four paths; the two answer
memos add an 8 MiB byte budget with LRU eviction. All of these are pure caches:
a miss recomputes the same answer from the same payload.
"""

import json
import time
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.providers.runtime import models_dev
from my_claude_code.providers.runtime.models_dev import (
    CONTEXT_LENGTH_FIELD,
    DESCRIPTION_FIELD,
    _cached_field_index,
    _cached_reasoning_index,
    _flatten_index,
    model_display_facts_lookup,
    model_reasoning_capability_from_models_dev,
    read_models_dev_cache,
)


def _write_cache(
    path: Path,
    *,
    model: str = "acme-1",
    description: str = "a model",
    price: float = 1.0,
) -> int:
    payload: dict[str, Any] = {
        "fetched_at": "2026-01-01T00:00:00+00:00",
        "index": {
            "acme": {
                "id": "acme",
                "models": {
                    model: {
                        "id": model,
                        "description": description,
                        "limit": {"context": 128000, "output": 8192},
                        "reasoning": True,
                        "tool_call": True,
                        "modalities": {"input": ["text", "image"]},
                        "cost": {"input": price, "output": price * 2},
                    }
                },
            }
        },
    }
    text = json.dumps(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return len(text)


def test_payload_byte_budget_evicts_the_oldest_path_and_forgets_its_indexes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dev.reset_models_dev_payload_cache()
    first = tmp_path / "a" / "models-dev.json"
    second = tmp_path / "b" / "models-dev.json"
    third = tmp_path / "c" / "models-dev.json"
    length = _write_cache(first, model="acme-a")
    _write_cache(second, model="acme-b")
    _write_cache(third, model="acme-c")
    # One source byte -> one estimated payload byte, and room for two payloads
    # only: the third insert must evict the oldest path.
    monkeypatch.setattr(models_dev, "_PAYLOAD_ESTIMATE_PER_SOURCE_BYTE", 1.0)
    monkeypatch.setattr(models_dev, "_PAYLOAD_CACHE_MAX_BYTES", 2 * length + 1)

    cache = read_models_dev_cache(first)
    assert cache is not None
    flattened = _flatten_index(cache.index)
    assert flattened
    assert _cached_reasoning_index(first)
    assert list(models_dev._reasoning_index_cache) == [first]
    assert second not in models_dev._payload_cache

    read_models_dev_cache(second)
    assert set(models_dev._payload_cache) == {first, second}

    read_models_dev_cache(third)
    # 3 payloads exceed the budget: the oldest path is gone, with every index
    # derived from its payload (the flattened cache held a strong reference to
    # its index and the reasoning index was built from it).
    assert set(models_dev._payload_cache) == {second, third}
    assert first not in models_dev._reasoning_index_cache
    assert models_dev._FLATTENED_CACHE is None
    assert models_dev._payload_sizes.keys() == models_dev._payload_cache.keys()

    # The evicted path still answers identically: re-parsed from its file.
    reparsed = read_models_dev_cache(first)
    assert reparsed is not None
    assert reparsed.index["acme"]["models"]["acme-a"]["cost"]["input"] == 1.0
    capability = model_reasoning_capability_from_models_dev("acme", "acme-a", first)
    assert capability is not None
    assert capability.can_reason is True
    assert set(models_dev._payload_cache) == {first, third}


def test_path_keyed_index_caches_keep_at_most_four_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dev.reset_models_dev_payload_cache()
    paths = []
    for index in range(5):
        path = tmp_path / f"cache-{index}" / "models-dev.json"
        _write_cache(path, model=f"acme-{index}")
        paths.append(path)
    monkeypatch.setattr(models_dev, "_PAYLOAD_CACHE_MAX_PATHS", 4)
    for path in paths:
        assert _cached_reasoning_index(path)
        assert _cached_field_index(CONTEXT_LENGTH_FIELD, path)
    assert list(models_dev._reasoning_index_cache) == paths[1:]
    field_paths = list(dict.fromkeys(key[0] for key in models_dev._field_index_cache))
    assert field_paths == paths[1:]


def test_answer_memos_evict_oldest_past_the_byte_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_dev.reset_models_dev_payload_cache()
    path = tmp_path / "models-dev.json"
    _write_cache(path, model="acme-1", description="d" * 2000)
    # A second model on the same frozen file.
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["index"]["acme"]["models"]["acme-2"] = {
        "id": "acme-2",
        "description": "e" * 2000,
        "limit": {"context": 128000, "output": 8192},
        "reasoning": False,
        "tool_call": True,
        "modalities": {"input": ["text"]},
        "cost": {"input": 1.0, "output": 2.0},
    }
    payload["index"]["acme"]["models"]["acme-3"] = {
        "id": "acme-3",
        "description": "f" * 2000,
        "limit": {"context": 128000, "output": 8192},
        "reasoning": False,
        "tool_call": True,
        "modalities": {"input": ["text"]},
        "cost": {"input": 1.0, "output": 2.0},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    models_dev.reset_models_dev_payload_cache()

    first = models_dev._model_field_tiered(DESCRIPTION_FIELD, "acme", "acme-1", path)
    second = models_dev._model_field_tiered(DESCRIPTION_FIELD, "acme", "acme-2", path)
    assert first[0] == "d" * 2000
    assert second[0] == "e" * 2000
    assert len(models_dev._field_answer_cache) == 2

    # With a byte budget smaller than one answer, a new entry evicts the older
    # ones (never the newest just stored) instead of the memo being cleared
    # wholesale.
    monkeypatch.setattr(models_dev, "_FIELD_ANSWER_CACHE_MAX_BYTES", 10)
    third = models_dev._model_field_tiered(DESCRIPTION_FIELD, "acme", "acme-3", path)
    assert third[0] == "f" * 2000
    assert len(models_dev._field_answer_cache) == 1
    assert models_dev._field_answer_bytes == models_dev._answer_bytes(third)
    # A miss recomputes the identical answer from the same payload.
    again = models_dev._model_field_tiered(DESCRIPTION_FIELD, "acme", "acme-1", path)
    assert again == first
    assert len(models_dev._field_answer_cache) == 1
    assert (
        models_dev._model_field_tiered(DESCRIPTION_FIELD, "acme", "acme-2", path)
        == second
    )

    # Display facts: four facts per model, same byte budget, same answers.
    lookup = model_display_facts_lookup(path)
    fresh = lookup("acme", "acme-1")
    assert len(models_dev._display_fact_cache) >= 1
    monkeypatch.setattr(models_dev, "_DISPLAY_FACT_CACHE_MAX_BYTES", 10)
    models_dev.reset_display_fact_cache()
    queried = lookup("acme", "acme-1")
    assert queried == fresh
    assert len(models_dev._display_fact_cache) == 1
    assert models_dev._display_fact_bytes == models_dev._answer_bytes(
        next(iter(models_dev._display_fact_cache.values()))
    )
    # And the next model still answers what an empty memo answers.
    queried_second = lookup("acme", "acme-2")
    models_dev.reset_display_fact_cache()
    empty_memo = model_display_facts_lookup(path)
    assert queried_second == empty_memo("acme", "acme-2")


def test_cross_provider_match_cache_is_bounded_per_generation_with_same_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "models-dev.json"
    payload: dict[str, Any] = {"fetched_at": "2026-01-01T00:00:00+00:00", "index": {}}
    for bucket in ("alpha", "beta"):
        payload["index"][bucket] = {
            "id": bucket,
            "models": {
                f"shared-model-{index}": {
                    "id": f"shared-model-{index}",
                    "limit": {"context": 100000, "output": 1000 + index},
                    "reasoning": True,
                    "tool_call": True,
                }
                for index in range(1, 4)
            },
        }
    path.write_text(json.dumps(payload), encoding="utf-8")
    models_dev.reset_models_dev_payload_cache()
    monkeypatch.setattr(models_dev, "_CROSS_PROVIDER_MATCH_CACHE_MAX", 2)
    matches = {
        name: models_dev.cross_provider_match("custom_x", name, path)
        for name in ("shared-model-1", "shared-model-2", "shared-model-3")
    }
    assert all(match is not None for match in matches.values())
    cached = models_dev._cross_provider_match_cache[path]
    entries = cached.entries
    # Oldest evicted: only the two newest remain under the entry cap.
    assert list(entries) == [
        ("custom_x", "shared-model-2"),
        ("custom_x", "shared-model-3"),
    ]
    # A miss recomputes the identical answer.
    models_dev._cross_provider_match_cache.clear()
    again = models_dev.cross_provider_match("custom_x", "shared-model-1", path)
    assert again == matches["shared-model-1"]
    assert list(models_dev._cross_provider_match_cache[path].entries) == [
        ("custom_x", "shared-model-1")
    ]
    # A new generation of the same path starts a fresh bounded map.
    time.sleep(0.02)
    payload["index"]["alpha"]["models"]["shared-model-1"]["limit"]["output"] = 5000
    path.write_text(json.dumps(payload) + " ", encoding="utf-8")
    refreshed = models_dev.cross_provider_match("custom_x", "shared-model-1", path)
    assert refreshed is not None
    fresh_cached = models_dev._cross_provider_match_cache[path]
    assert fresh_cached.mtime == models_dev._cache_mtime(path)
    assert fresh_cached.mtime != cached.mtime
    assert list(fresh_cached.entries) == [("custom_x", "shared-model-1")]
    # Byte cap beside the entry cap: a tiny budget keeps only the newest entry.
    models_dev._cross_provider_match_cache.clear()
    monkeypatch.setattr(models_dev, "_CROSS_PROVIDER_MATCH_CACHE_MAX", 4096)
    monkeypatch.setattr(models_dev, "_CROSS_PROVIDER_MATCH_CACHE_MAX_BYTES", 10)
    first_match = models_dev.cross_provider_match("custom_x", "shared-model-1", path)
    second_match = models_dev.cross_provider_match("custom_x", "shared-model-2", path)
    assert first_match is not None
    assert second_match is not None
    tiny = models_dev._cross_provider_match_cache[path].entries
    assert list(tiny) == [("custom_x", "shared-model-2")]
    models_dev._cross_provider_match_cache.clear()
    assert (
        models_dev.cross_provider_match("custom_x", "shared-model-1", path)
        == first_match
    )

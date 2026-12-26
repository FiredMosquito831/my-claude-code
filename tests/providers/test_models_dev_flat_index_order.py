"""The flat index must answer the same whatever order models.dev was serialised in (8.18.0, Q4).

`_flatten_index_uncached` accumulates field by field, and `_merge_metadata`
keeps the FIRST writer's value — so for a provider with no models.dev bucket of
its own, *which* value the flat index answers was decided by whichever bucket
appeared first in the document's serialisation order.

Measured on the operator's catalogue before the fix: 168 of 4,931 flat-index
keys have carriers that disagree about vision, and **31** of their records flip
their answer when the bucket list is reversed. This test is the direct proof of
the property the investigation used to find them: resolve every key twice, once
with the index as stored and once with its buckets reversed, and require the
same answer.

Two things this is NOT, both measured and rejected:

* **a True-favouring OR** — it moves 24 records ``False -> True`` on the
  operator's catalogue, including ``gpt-3.5-turbo``, ``o3-mini`` and
  ``gpt-3.5-turbo-instruct``, which are certainly text-only. A stranger's
  ``True`` is not evidence.
* **withholding everything a namesake says** — a key whose carriers AGREE is
  still answered, and that is most of the index.
"""

import asyncio
import itertools
from collections.abc import Mapping
from typing import Any, ClassVar

from my_claude_code.application.model_metadata import ProviderModelInfo
from my_claude_code.providers.runtime import models_dev
from my_claude_code.providers.runtime.models_dev import (
    _flatten_index_uncached,
    enrich_model_infos,
)

#: Two buckets that claim one id and disagree about vision, plus a third that
#: claims it and agrees with the first. The third is what makes a two-writer
#: implementation look order-independent while still being order-decided.
DISAGREEING_INDEX: dict[str, Any] = {
    "alpha": {"models": {"shared-name": {"modalities": {"input": ["text", "image"]}}}},
    "beta": {"models": {"shared-name": {"modalities": {"input": ["text"]}}}},
    "gamma": {"models": {"shared-name": {"modalities": {"input": ["text", "image"]}}}},
}


def _reversed(index: Mapping[str, Any]) -> dict[str, Any]:
    return {key: index[key] for key in reversed(list(index))}


def _answer(index: Mapping[str, Any], model_id: str) -> Any:
    metadata = models_dev._match_metadata(_flatten_index_uncached(index), model_id)
    return None if metadata is None else metadata.supports_vision


def test_a_disagreement_is_withheld_under_every_order() -> None:
    for index in (DISAGREEING_INDEX, _reversed(DISAGREEING_INDEX)):
        assert _answer(index, "shared-name") is None


def test_the_property_holds_over_every_permutation() -> None:
    """Not just the reversed order: every order gives the same answer."""

    names = list(DISAGREEING_INDEX)
    answers = set()
    for permutation in itertools.permutations(names):
        index = {name: DISAGREEING_INDEX[name] for name in permutation}
        answers.add(_answer(index, "shared-name"))
    assert answers == {None}


def test_carriers_that_agree_are_still_answered() -> None:
    """Withholding is for a disagreement, never for a namesake."""

    agreeing = {
        "alpha": {
            "models": {"shared-name": {"modalities": {"input": ["text", "image"]}}}
        },
        "beta": {
            "models": {"shared-name": {"modalities": {"input": ["text", "image"]}}}
        },
    }
    for index in (agreeing, _reversed(agreeing)):
        assert _answer(index, "shared-name") is True

    silent = {"alpha": {"models": {"shared-name": {}}}}
    assert _answer(silent, "shared-name") is None


def test_one_silent_carrier_does_not_withhold() -> None:
    """A carrier that states nothing is not a disagreement."""

    index = {
        "alpha": {
            "models": {"shared-name": {"modalities": {"input": ["text", "image"]}}}
        },
        "beta": {"models": {"shared-name": {"limit": {"context": 8_000}}}},
    }
    for order in (index, _reversed(index)):
        assert _answer(order, "shared-name") is True


def test_all_four_fields_are_order_independent() -> None:
    """PR-D1 (v8.96.23) extends order-independent withholding to all four fields.

    Two carriers that agree keep the value; one silent carrier plus one stating
    carrier keeps the stated value; two carriers that disagree withhold ``None``
    regardless of bucket order, and a third carrier never resurrects it.
    """

    disagreeing = {
        "alpha": {
            "models": {
                "shared-name": {
                    "modalities": {"input": ["text", "image"]},
                    "limit": {"context": 8_000},
                    "cost": {"input": 1.0, "output": 2.0},
                }
            }
        },
        "beta": {
            "models": {
                "shared-name": {
                    "modalities": {"input": ["text"]},
                    "limit": {"context": 128_000},
                    "cost": {"input": 1.5, "output": 3.0},
                }
            }
        },
        "gamma": {
            "models": {
                "shared-name": {
                    "modalities": {"input": ["text", "image"]},
                    "limit": {"context": 8_000},
                    "cost": {"input": 1.0, "output": 2.0},
                }
            }
        },
    }
    forward = models_dev._match_metadata(
        _flatten_index_uncached(disagreeing), "shared-name"
    )
    backward = models_dev._match_metadata(
        _flatten_index_uncached(_reversed(disagreeing)), "shared-name"
    )
    assert forward is not None and backward is not None
    assert forward == backward
    assert forward.supports_vision is None
    assert forward.context_length is None
    assert forward.input_price is None
    assert forward.output_price is None

    agreeing = {
        "alpha": {
            "models": {
                "shared-name": {
                    "modalities": {"input": ["text", "image"]},
                    "limit": {"context": 128_000},
                    "cost": {"input": 1.0, "output": 2.0},
                }
            }
        },
        "beta": {
            "models": {
                "shared-name": {
                    "limit": {"context": 128_000},
                    "cost": {"input": 1.0},
                }
            }
        },
    }
    fwd_ok = models_dev._match_metadata(
        _flatten_index_uncached(agreeing), "shared-name"
    )
    rev_ok = models_dev._match_metadata(
        _flatten_index_uncached(_reversed(agreeing)), "shared-name"
    )
    assert fwd_ok == rev_ok
    assert fwd_ok is not None
    assert fwd_ok.supports_vision is True
    assert fwd_ok.context_length == 128_000
    assert fwd_ok.input_price == 1.0
    assert fwd_ok.output_price == 2.0


def test_a_record_still_reads_the_withheld_answer_as_unknown() -> None:
    """End to end: a provider with no bucket of its own gets ``None``, not a guess."""

    (info,) = enrich_model_infos(
        (ProviderModelInfo(model_id="shared-name"),),
        DISAGREEING_INDEX,
        "some-gateway",
    )
    assert info.supports_vision is None


def test_models_dev_fetch_hardening_ua_shrink_guard_and_socks_wrapper(
    tmp_path: Any, monkeypatch: Any
) -> None:
    """PR-D1: explicit UA, bound_socks_handshake, and 0.5 shrink guard."""

    seen_headers: list[dict[str, str]] = []
    socks_called: list[bool] = []

    class _FakeResponse:
        status_code = 200
        headers: ClassVar[dict[str, str]] = {"etag": '"v2"'}

        def __init__(self, payload: Any) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._payload

    class _FakeClient:
        payload: ClassVar[Any] = {}

        def __init__(self, **kwargs: object) -> None:
            pass

        async def __aenter__(self) -> _FakeClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def get(self, url: str, headers: dict[str, str] | None = None) -> Any:
            seen_headers.append(dict(headers or {}))
            return _FakeResponse(self.payload)

    def _spy_socks(client: Any) -> Any:
        socks_called.append(True)
        return client

    monkeypatch.setattr(models_dev.httpx, "AsyncClient", _FakeClient)
    monkeypatch.setattr(models_dev, "bound_socks_handshake", _spy_socks)

    cache_path = tmp_path / "models-dev.json"
    healthy = {
        f"bucket-{i}": {"models": {f"m-{i}-{j}": {} for j in range(3)}}
        for i in range(4)
    }
    models_dev.write_models_dev_cache(healthy, cache_path, etag='"v1"')
    before_bytes = cache_path.read_bytes()

    # Truncated bucket count (<50%) must be rejected without overwriting cache.
    _FakeClient.payload = {"bucket-0": {"models": {"m-0-0": {}}}}
    assert (
        asyncio.run(models_dev.refresh_models_dev_cache(cache_path, force=True))
        is False
    )
    assert cache_path.read_bytes() == before_bytes
    assert socks_called == [True]
    assert seen_headers[0]["User-Agent"].startswith("MyClaudeCode-Catalogue/")
    assert seen_headers[0]["Accept"] == "application/json"

    # Same bucket count but truncated model count (<50%) must also be rejected.
    sparse = {
        f"bucket-{i}": {"models": {"m-0": {}} if i == 0 else {}} for i in range(4)
    }
    _FakeClient.payload = sparse
    assert (
        asyncio.run(models_dev.refresh_models_dev_cache(cache_path, force=True))
        is False
    )
    assert cache_path.read_bytes() == before_bytes

    # Empty dict must be rejected.
    assert not models_dev.models_dev_payload_passes_integrity({}, healthy)

    # Healthy >=50% payload is accepted.
    updated = {
        f"bucket-{i}": {"models": {f"m-{i}-{j}": {} for j in range(3)}}
        for i in range(3)
    }
    _FakeClient.payload = updated
    assert (
        asyncio.run(models_dev.refresh_models_dev_cache(cache_path, force=True)) is True
    )
    assert cache_path.read_bytes() != before_bytes

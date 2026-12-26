"""Exact-match LiteLLM provider alias & IV.24 isolation tests (PR-D1)."""

from pathlib import Path

from my_claude_code.providers.runtime.litellm_prices import (
    LITELLM_PINNED_URL,
    LITELLM_PROVIDER_ALIASES,
    _provider_agrees,
    litellm_rate_card,
    write_litellm_cache,
)


def _seed(path: Path, index: dict) -> Path:
    write_litellm_cache(index, path, etag='"d1"', source_url=LITELLM_PINNED_URL)
    return path


def _reversed(index: dict) -> dict:
    return {k: index[k] for k in reversed(list(index))}


def test_opencode_and_opencode_go_are_strictly_isolated(tmp_path: Path) -> None:
    """EC-3 (IV.24): Zen and Go never cross-read under either key order."""

    index = {
        "opencode/shared-model": {
            "litellm_provider": "opencode",
            "input_cost_per_token": 1e-06,
        },
        "opencode_go/shared-model": {
            "litellm_provider": "opencode_go",
            "input_cost_per_token": 2e-06,
        },
        "bare-go-only": {
            "litellm_provider": "opencode_go",
            "input_cost_per_token": 3e-06,
        },
        "bare-zen-only": {
            "litellm_provider": "opencode",
            "input_cost_per_token": 4e-06,
        },
    }
    for name, ordered in (("fwd", index), ("rev", _reversed(index))):
        path = _seed(tmp_path / f"{name}.json", ordered)
        zen = litellm_rate_card("opencode", "shared-model", path)
        go = litellm_rate_card("opencode_go", "shared-model", path)
        assert zen is not None and zen.input_price == 1e-06
        assert go is not None and go.input_price == 2e-06
        assert litellm_rate_card("opencode", "bare-go-only", path) is None
        assert litellm_rate_card("opencode_go", "bare-zen-only", path) is None


def test_sibling_prefix_collisions_are_eliminated() -> None:
    """No bidirectional prefix matching: every sibling pair stays isolated."""

    assert not _provider_agrees("opencode", "opencode_go")
    assert not _provider_agrees("opencode_go", "opencode")
    assert not _provider_agrees("anthropic", "anthropic_google_cloud")
    assert not _provider_agrees("mistral_vibe", "mistral")
    assert not _provider_agrees("mistral_codestral", "mistral")
    assert not _provider_agrees("ollama", "ollama_chat")
    assert not _provider_agrees("ollama_cloud", "ollama")
    assert not _provider_agrees("qwencloud_coding", "qwencloud")
    assert not _provider_agrees("alibaba_coding", "dashscope")
    assert not _provider_agrees("alibaba_coding_cn", "dashscope")
    assert not _provider_agrees("kimi_coding", "moonshot")
    assert not _provider_agrees("unknown_custom", "unknown_custom_pro")
    assert not _provider_agrees("unknown_custom_pro", "unknown_custom")


def test_explicit_aliases_match_prefixed_and_bare_entries(tmp_path: Path) -> None:
    """Legitimate LiteLLM aliases resolve accurately without prefix heuristics."""

    index = {
        "moonshot/kimi-k2.5": {
            "litellm_provider": "moonshot",
            "input_cost_per_token": 5e-07,
        },
        "kimi-bare": {
            "litellm_provider": "moonshot",
            "input_cost_per_token": 6e-07,
        },
        "dashscope/qwen-max": {
            "litellm_provider": "dashscope",
            "input_cost_per_token": 7e-07,
        },
        "vertex-gemini": {
            "litellm_provider": "vertex_ai-language-models",
            "input_cost_per_token": 1.25e-06,
        },
        "or-model": {
            "litellm_provider": "openrouter",
            "input_cost_per_token": 8e-07,
        },
    }
    path = _seed(tmp_path / "aliases.json", index)

    kimi_pref = litellm_rate_card("kimi", "kimi-k2.5", path)
    kimi_bare = litellm_rate_card("kimi", "kimi-bare", path)
    assert kimi_pref is not None and kimi_pref.input_price == 5e-07
    assert kimi_bare is not None and kimi_bare.input_price == 6e-07
    assert litellm_rate_card("kimi_coding", "kimi-k2.5", path) is None

    ali = litellm_rate_card("alibaba", "qwen-max", path)
    ali_cn = litellm_rate_card("alibaba_cn", "qwen-max", path)
    assert ali is not None and ali.input_price == 7e-07
    assert ali_cn is not None and ali_cn.input_price == 7e-07
    assert litellm_rate_card("alibaba_coding", "qwen-max", path) is None

    assert litellm_rate_card("vertex", "vertex-gemini", path) is not None
    assert litellm_rate_card("open_router", "or-model", path) is not None
    assert _provider_agrees("anthropic_oauth", "anthropic")
    assert _provider_agrees("bedrock", "bedrock_converse")
    assert _provider_agrees("bedrock", "bedrock_mantle")
    assert _provider_agrees("cohere", "cohere_chat")
    assert _provider_agrees("fireworks", "fireworks_ai-embedding-models")
    assert _provider_agrees("together", "together_ai")
    assert LITELLM_PROVIDER_ALIASES["mistral_vibe"] == frozenset()

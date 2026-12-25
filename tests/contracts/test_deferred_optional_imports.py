"""Optional dependencies import on first use, not on the server/CLI import path (F-START-4).

``jsonschema`` (tool-input validation), ``markdown_it`` (the dashboard Docs
renderer and the messaging renderers) and ``ddgs`` with the web-search adapter
package were imported at module scope. Building the ASGI app, importing the
runtime composition root and ``cli.commands``, and merely importing
``websearch.registry`` -- which ``admin_routes`` does at module scope -- all
paid for packages nothing on those paths called.

Each import now lives inside the function that uses it. Both halves are pinned
here: a fresh interpreter importing a path does not load the deferred package,
and the first real caller still validates, renders and builds a provider.
"""

import json
import os
import subprocess
import sys

import pytest

#: Target module -> top-level packages its import must not load.
_DEFERRED_ON: dict[str, tuple[str, ...]] = {
    "my_claude_code.api.app": (
        "jsonschema",
        "markdown_it",
        "ddgs",
        "my_claude_code.websearch.adapters",
    ),
    "my_claude_code.runtime.application": (
        "jsonschema",
        "markdown_it",
        "ddgs",
        "my_claude_code.websearch.adapters",
    ),
    "my_claude_code.cli.commands": (
        "jsonschema",
        "markdown_it",
        "ddgs",
        "my_claude_code.websearch.adapters",
    ),
    "my_claude_code.websearch.registry": (
        "jsonschema",
        "markdown_it",
        "ddgs",
        "my_claude_code.websearch.adapters",
    ),
    "my_claude_code.api.docs_render": ("markdown_it",),
    "my_claude_code.core.anthropic.streaming.recovery": ("jsonschema",),
    "my_claude_code.core.anthropic.tool_schema": ("jsonschema",),
    "my_claude_code.messaging.workflow": ("markdown_it",),
}


@pytest.mark.local_serial
@pytest.mark.parametrize("target", sorted(_DEFERRED_ON))
def test_a_fresh_import_path_does_not_load_deferred_packages(target: str) -> None:
    """Importing the target in a fresh interpreter loads none of the deferred packages."""
    forbidden = list(_DEFERRED_ON[target])
    script = "\n".join(
        (
            "import importlib, json, sys",
            f"importlib.import_module({target!r})",
            f"names = {forbidden!r}",
            "print(json.dumps([n for n in names if n in sys.modules]))",
        )
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    loaded = json.loads(completed.stdout.strip())
    assert loaded == [], (
        f"importing {target} eagerly loaded deferred packages: " + ", ".join(loaded)
    )


def test_tool_input_validation_still_answers_after_the_deferral() -> None:
    """Both jsonschema callers validate, reject and tolerate an invalid schema."""
    from my_claude_code.core.anthropic.streaming.recovery import (
        ToolSchema,
        validate_tool_input,
    )
    from my_claude_code.core.anthropic.tool_schema import arguments_match_schema

    schema: dict[str, object] = {
        "type": "object",
        "properties": {"x": {"type": "integer"}},
        "required": ["x"],
    }
    schemas = {"demo": ToolSchema(name="demo", input_schema=schema)}

    assert validate_tool_input("demo", {"x": 1}, schemas) is True
    assert validate_tool_input("demo", {"x": "not-an-integer"}, schemas) is False
    assert validate_tool_input("unknown", {}, schemas) is True
    # A malformed schema is skipped (accepted), as before the deferral.
    broken = {"demo": ToolSchema(name="demo", input_schema={"type": 12345})}
    assert validate_tool_input("demo", {}, broken) is True

    assert arguments_match_schema({"x": 1}, schema) is True
    assert arguments_match_schema({"x": "not-an-integer"}, schema) is False
    assert arguments_match_schema({}, {"type": 12345}) is True


def test_docs_renderer_still_renders_after_the_deferral() -> None:
    """The first render builds the parser once and produces the same HTML."""
    from my_claude_code.api import docs_render

    html = docs_render._render_markdown("# Title\n\n**bold** and `code`\n")
    assert "<h1" in html
    assert "<strong>bold</strong>" in html
    assert docs_render._parser() is docs_render._parser()


def test_messaging_renderers_still_render_after_the_deferral() -> None:
    """Discord and Telegram renderers build their parser on first render."""
    from my_claude_code.messaging.rendering import discord_markdown, telegram_markdown

    assert "**hi**" in discord_markdown.render_markdown_to_discord("**hi**")
    assert "*hi*" in telegram_markdown.render_markdown_to_mdv2("**hi**")
    assert discord_markdown._parser() is discord_markdown._parser()
    assert telegram_markdown._parser() is telegram_markdown._parser()


def test_first_websearch_provider_still_resolves_its_adapter() -> None:
    """``build_provider`` imports the adapter registry on its first real use."""
    from my_claude_code.config.settings import Settings
    from my_claude_code.websearch import registry
    from my_claude_code.websearch.adapters import ADAPTER_CLASSES

    provider = registry.build_provider(Settings(), "ddgs")

    assert provider.PROVIDER_ID == "ddgs"
    assert ADAPTER_CLASSES["ddgs"] is type(provider)


# ------------------------------------------------ first-use placement (R24a)
# The deferral moved a first-use import from startup onto the first caller.
# PR #551's claim that none of it lands on a model request door was refuted:
# the tool salvage/recovery path in providers/openai_chat reaches
# validate_tool_input -> import jsonschema, and the first server-side
# web_search builds a runtime provider -> the websearch.adapters package
# (ddgs, primp). These two pins freeze that reality so it cannot be
# re-asserted silently: the model-door caller does load the deferred package
# on first use, and the provider build does so on a worker thread (R24a).

_TOOL_SALVAGE_PROBE = "\n".join(
    (
        "import json, sys",
        "import my_claude_code.providers.openai_chat.tool_calls as tool_calls",
        "before = 'jsonschema' in sys.modules",
        "from my_claude_code.core.anthropic.models import Message, MessagesRequest",
        "from my_claude_code.core.anthropic.streaming import AnthropicStreamLedger",
        "ledger = AnthropicStreamLedger('msg_1', 'model')",
        "ledger.start_tool_block(0, 'toolu_1', 'Read')",
        'ledger.emit_tool_delta(0, \'{"path": "a.txt"}\')',
        "request = MessagesRequest(",
        "    model='model',",
        "    max_tokens=8,",
        "    messages=[Message(role='user', content='hi')],",
        "    tools=[{",
        "        'name': 'Read',",
        "        'input_schema': {",
        "            'type': 'object',",
        "            'properties': {'path': {'type': 'string'}},",
        "        },",
        "    }],",
        ")",
        "complete = tool_calls.all_emitted_tools_complete(ledger, request)",
        "print(json.dumps({",
        "    'before': before,",
        "    'complete': complete,",
        "    'after': 'jsonschema' in sys.modules,",
        "}))",
    )
)


@pytest.mark.local_serial
def test_the_tool_salvage_path_imports_jsonschema_on_first_use() -> None:
    """``all_emitted_tools_complete`` (the salvage path) loads jsonschema."""
    completed = subprocess.run(
        [sys.executable, "-c", _TOOL_SALVAGE_PROBE],
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    result = json.loads(completed.stdout.strip())
    assert result == {"before": False, "complete": True, "after": True}


_FIRST_WEBSEARCH_BUILD_PROBE = "\n".join(
    (
        "import asyncio, json, sys, threading",
        "import my_claude_code.api.web_tools.search_providers as search_providers",
        "before = {",
        "    'adapters': 'my_claude_code.websearch.adapters' in sys.modules,",
        "    'ddgs': 'ddgs' in sys.modules,",
        "}",
        "seen = []",
        "real_build = search_providers.build_provider",
        "def spy(settings, provider_id):",
        "    try:",
        "        asyncio.get_running_loop()",
        "        on_loop = True",
        "    except RuntimeError:",
        "        on_loop = False",
        "    seen.append({",
        "        'main_thread': threading.current_thread() is threading.main_thread(),",
        "        'on_loop': on_loop,",
        "    })",
        "    return real_build(settings, provider_id)",
        "search_providers.build_provider = spy",
        "from my_claude_code.config.settings import Settings",
        "async def main():",
        "    provider = await search_providers.runtime_provider(Settings(), 'ddgs')",
        "    provider_id = provider.PROVIDER_ID",
        "    await search_providers.reset_runtime_providers()",
        "    return provider_id",
        "provider_id = asyncio.run(main())",
        "after = {",
        "    'adapters': 'my_claude_code.websearch.adapters' in sys.modules,",
        "    'ddgs': 'ddgs' in sys.modules,",
        "}",
        "print(json.dumps({",
        "    'before': before,",
        "    'after': after,",
        "    'provider_id': provider_id,",
        "    'seen': seen,",
        "}))",
    )
)


@pytest.mark.local_serial
def test_the_first_web_search_provider_build_imports_the_adapters(
    tmp_path,
) -> None:
    """``runtime_provider`` loads the adapters on first use, off the event loop."""
    config = tmp_path / "config"
    config.mkdir()
    environment = dict(os.environ)
    environment["MCC_CONFIG_DIR"] = str(config)
    environment["HOME"] = str(tmp_path)
    environment["USERPROFILE"] = str(tmp_path)
    environment["PORT"] = "8199"
    environment["HOST"] = "127.0.0.1"

    completed = subprocess.run(
        [sys.executable, "-c", _FIRST_WEBSEARCH_BUILD_PROBE],
        capture_output=True,
        check=False,
        text=True,
        env=environment,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    result = json.loads(completed.stdout.strip())
    assert result["before"] == {"adapters": False, "ddgs": False}
    assert result["after"] == {"adapters": True, "ddgs": True}
    assert result["provider_id"] == "ddgs"
    assert result["seen"] == [{"main_thread": False, "on_loop": False}]

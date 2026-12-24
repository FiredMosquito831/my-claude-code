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

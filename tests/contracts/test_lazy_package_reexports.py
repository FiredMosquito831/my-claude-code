"""``my_claude_code.cli`` and ``my_claude_code.config`` re-export lazily (F-SH-2).

Both packages used to import their re-exported names eagerly, so any submodule
import paid for them: ``cli/__init__`` pulled ``cli.managed`` (and through it
``config.settings``, pydantic and pydantic-settings) into every ``mcc-help``,
``--version`` and ``--help`` run, and ``config/__init__`` pulled
``config.settings`` into every ``config.*`` submodule -- ``mcc-help`` alone
loaded 371 modules in ~590 ms because of it.

PEP 562 ``__getattr__`` resolves the names on first attribute access instead.
These tests pin the behaviour the change must preserve:

* importing either package, or ``config.harnesses``, loads neither
  ``config.settings`` nor ``cli.managed`` (a fresh interpreter);
* ``from my_claude_code.config import Settings``, ``from my_claude_code.cli
  import ManagedClaudeSession`` and ``import *`` return the very same objects
  the defining modules export;
* ``__all__``, ``dir()`` and the ``config.settings`` / ``cli.managed``
  submodule attributes still answer as before, and an unknown name still
  raises ``AttributeError``.
"""

import json
import subprocess
import sys
from importlib import import_module

import pytest

_FRESH_IMPORT = "\n".join(
    (
        "import json, sys",
        "import my_claude_code.cli",
        "import my_claude_code.config",
        "import my_claude_code.config.harnesses",
        "careful = ['my_claude_code.cli.managed', 'my_claude_code.config.settings',"
        " 'pydantic', 'pydantic_settings', 'my_claude_code.cli.commands']",
        "print(json.dumps([name for name in careful if name in sys.modules]))",
    )
)


@pytest.mark.local_serial
def test_importing_the_packages_loads_neither_settings_nor_managed_code() -> None:
    """A fresh interpreter imports the packages and ``config.harnesses`` only."""
    completed = subprocess.run(
        [sys.executable, "-c", _FRESH_IMPORT],
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    loaded = json.loads(completed.stdout.strip())
    assert loaded == [], (
        "importing my_claude_code.cli / my_claude_code.config / "
        "my_claude_code.config.harnesses eagerly loaded: " + ", ".join(loaded)
    )


def test_cli_reexports_are_the_managed_classes() -> None:
    """``from my_claude_code.cli import ...`` hands back the defining objects."""
    import my_claude_code.cli as facade

    managed = import_module("my_claude_code.cli.managed")

    from my_claude_code.cli import ManagedClaudeSession, ManagedClaudeSessionManager

    assert ManagedClaudeSession is managed.ManagedClaudeSession
    assert ManagedClaudeSessionManager is managed.ManagedClaudeSessionManager
    assert facade.__all__ == ["ManagedClaudeSession", "ManagedClaudeSessionManager"]
    assert set(facade.__all__) <= set(dir(facade))
    submodule_name = "managed"
    assert getattr(facade, submodule_name) is managed
    assert submodule_name in dir(facade)


def test_config_reexports_are_the_settings_objects() -> None:
    """``from my_claude_code.config import ...`` hands back the defining objects."""
    import my_claude_code.config as facade

    settings = import_module("my_claude_code.config.settings")

    from my_claude_code.config import Settings, get_settings

    assert Settings is settings.Settings
    assert get_settings is settings.get_settings
    assert facade.__all__ == ["Settings", "get_settings"]
    assert set(facade.__all__) <= set(dir(facade))
    submodule_name = "settings"
    assert getattr(facade, submodule_name) is settings
    assert submodule_name in dir(facade)


def test_star_imports_expose_exactly_the_public_names() -> None:
    """``import *`` consults ``__all__`` and resolves every name lazily."""
    config_namespace: dict[str, object] = {}
    exec("from my_claude_code.config import *", config_namespace)
    settings = import_module("my_claude_code.config.settings")
    assert config_namespace["Settings"] is settings.Settings
    assert config_namespace["get_settings"] is settings.get_settings

    cli_namespace: dict[str, object] = {}
    exec("from my_claude_code.cli import *", cli_namespace)
    managed = import_module("my_claude_code.cli.managed")
    assert cli_namespace["ManagedClaudeSession"] is managed.ManagedClaudeSession
    assert cli_namespace["ManagedClaudeSessionManager"] is (
        managed.ManagedClaudeSessionManager
    )


@pytest.mark.local_serial
@pytest.mark.parametrize(
    ("package", "submodule"),
    [
        ("my_claude_code.cli", "managed"),
        ("my_claude_code.config", "settings"),
    ],
)
def test_submodule_attributes_still_resolve_from_the_package(
    package: str, submodule: str
) -> None:
    """The eager import bound ``cli.managed`` / ``config.settings``; ``__getattr__`` still does."""
    script = "\n".join(
        (
            "import importlib",
            f"import {package} as pkg",
            f"attr = getattr(pkg, {submodule!r})",
            f"assert attr is importlib.import_module({f'{package}.{submodule}'!r})",
            "print('ok')",
        )
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    assert completed.stdout.strip() == "ok"


@pytest.mark.parametrize(
    ("module_name", "unknown"),
    [
        ("my_claude_code.cli", "not_a_cli_export"),
        ("my_claude_code.config", "not_a_config_export"),
    ],
)
def test_unknown_names_still_raise_attribute_error(
    module_name: str, unknown: str
) -> None:
    """``__getattr__`` refuses anything it does not own, as the import system did."""
    facade = import_module(module_name)

    with pytest.raises(AttributeError):
        getattr(facade, unknown)


_FRESH_DIR = "\n".join(
    (
        "import json",
        "import my_claude_code.cli as cli",
        "import my_claude_code.config as config",
        "before = {'cli': sorted(dir(cli)), 'config': sorted(dir(config))}",
        "from my_claude_code.config import Settings, get_settings",
        "from my_claude_code.cli import ManagedClaudeSession, ManagedClaudeSessionManager",
        "assert Settings is not None and get_settings is not None",
        "assert ManagedClaudeSession and ManagedClaudeSessionManager",
        "print(json.dumps({",
        "    'before': before,",
        "    'config_has_settings': 'settings' in dir(config),",
        "    'cli_has_managed': 'managed' in dir(cli),",
        "    'config_all': config.__all__,",
        "    'cli_all': cli.__all__,",
        "}))",
    )
)


@pytest.mark.local_serial
def test_introspection_matches_before_the_first_access() -> None:
    """``dir()`` lists the exported names and submodules before they load."""
    completed = subprocess.run(
        [sys.executable, "-c", _FRESH_DIR],
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    result = json.loads(completed.stdout.strip())
    assert set(result["config_all"]) <= set(result["before"]["config"])
    assert set(result["cli_all"]) <= set(result["before"]["cli"])
    assert "settings" in result["before"]["config"]
    assert "managed" in result["before"]["cli"]
    assert result["config_has_settings"] is True
    assert result["cli_has_managed"] is True


# --------------------------------------------- introspection compatibility (R24b)
# No source change (R24b: no defect). These pin the introspection surface the
# PEP 562 modules promise: ``typing.get_type_hints`` over either package sees
# no public export (the TYPE_CHECKING imports are not runtime annotations),
# a reloaded package still resolves every export lazily, and an attribute
# set on the package (monkeypatch / ``patch.object``) wins over the lazy
# resolution.

_RELOAD_PROBE = "\n".join(
    (
        "import importlib, json",
        "import my_claude_code.cli as cli",
        "import my_claude_code.config as config",
        "reloaded = [importlib.reload(cli) is cli, importlib.reload(config) is config]",
        "import my_claude_code.cli.managed as managed",
        "import my_claude_code.config.settings as settings",
        "from my_claude_code.cli import ManagedClaudeSession, ManagedClaudeSessionManager",
        "from my_claude_code.config import Settings, get_settings",
        "unknown = []",
        "for module, name in ((cli, 'not_a_cli_export'), (config, 'not_a_config_export')):",
        "    try:",
        "        getattr(module, name)",
        "    except AttributeError:",
        "        unknown.append(True)",
        "    else:",
        "        unknown.append(False)",
        "print(json.dumps({",
        "    'reloaded': reloaded,",
        "    'cli_objects': [",
        "        ManagedClaudeSession is managed.ManagedClaudeSession,",
        "        ManagedClaudeSessionManager is managed.ManagedClaudeSessionManager,",
        "    ],",
        "    'config_objects': [",
        "        Settings is settings.Settings,",
        "        get_settings is settings.get_settings,",
        "    ],",
        "    'cli_all': cli.__all__,",
        "    'config_all': config.__all__,",
        "    'dir_has': [",
        "        set(cli.__all__) <= set(dir(cli)),",
        "        set(config.__all__) <= set(dir(config)),",
        "    ],",
        "    'unknown_attr_error': unknown,",
        "}))",
    )
)


@pytest.mark.local_serial
def test_importlib_reload_keeps_the_lazy_reexports_resolvable() -> None:
    """A reloaded package resolves its exports lazily and identically."""
    completed = subprocess.run(
        [sys.executable, "-c", _RELOAD_PROBE],
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    result = json.loads(completed.stdout.strip())
    assert result == {
        "reloaded": [True, True],
        "cli_objects": [True, True],
        "config_objects": [True, True],
        "cli_all": ["ManagedClaudeSession", "ManagedClaudeSessionManager"],
        "config_all": ["Settings", "get_settings"],
        "dir_has": [True, True],
        "unknown_attr_error": [True, True],
    }


_PATCH_PROBE = "\n".join(
    (
        "import importlib, json",
        "from unittest.mock import patch",
        "import my_claude_code.cli as cli",
        "import my_claude_code.config as config",
        "import my_claude_code.cli.managed as managed",
        "import my_claude_code.config.settings as settings",
        "fake = object()",
        "inside = []",
        "with patch.object(cli, 'ManagedClaudeSession', fake):",
        "    inside.append(cli.ManagedClaudeSession is fake)",
        "    importlib.reload(cli)",
        "    inside.append(cli.ManagedClaudeSession is fake)",
        "with patch.object(config, 'Settings', fake):",
        "    inside.append(config.Settings is fake)",
        "    importlib.reload(config)",
        "    inside.append(config.Settings is fake)",
        "print(json.dumps({",
        "    'inside': inside,",
        "    'restored': [",
        "        cli.ManagedClaudeSession is managed.ManagedClaudeSession,",
        "        config.Settings is settings.Settings,",
        "    ],",
        "    'all_intact': [",
        "        cli.__all__,",
        "        config.__all__,",
        "    ],",
        "}))",
    )
)


@pytest.mark.local_serial
def test_a_patched_package_attribute_wins_and_survives_reload() -> None:
    """``patch.object`` on the package wins over ``__getattr__`` and undo restores.

    ``importlib.reload`` re-executes the package's own code in the same module
    dict: a name already bound there (a resolved export or a patch) is not
    deleted by the reload, so the patched value keeps winning until the patch
    exits, and then the defining object is visible again.
    """
    completed = subprocess.run(
        [sys.executable, "-c", _PATCH_PROBE],
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr or completed.stdout
    result = json.loads(completed.stdout.strip())
    assert result == {
        "inside": [True, True, True, True],
        "restored": [True, True],
        "all_intact": [
            ["ManagedClaudeSession", "ManagedClaudeSessionManager"],
            ["Settings", "get_settings"],
        ],
    }


def test_get_type_hints_sees_no_lazy_export_on_either_package() -> None:
    """Only the package's own runtime annotations exist; exports are not among them."""
    from typing import get_type_hints

    import my_claude_code.cli as cli
    import my_claude_code.config as config

    cli_hints = get_type_hints(cli)
    config_hints = get_type_hints(config)

    assert not set(cli.__all__) & set(cli_hints)
    assert not set(config.__all__) & set(config_hints)
    assert not set(cli.__all__) & set(getattr(cli, "__annotations__", {}))
    assert not set(config.__all__) & set(getattr(config, "__annotations__", {}))
    # The re-exported class itself still resolves its own annotations.
    settings_module = import_module("my_claude_code.config.settings")
    hints = get_type_hints(settings_module.Settings)
    assert isinstance(hints, dict)
    assert "model" in hints

"""Configuration management.

The two public names below resolve on first attribute access (PEP 562) rather
than when the package is imported. Every ``config`` submodule import runs this
package's ``__init__`` implicitly, and ``mcc-help``, ``--version`` and
``config.admin.manifest`` only need the package's pure-data submodules -- while
``config.settings`` pulls pydantic, pydantic-settings and the whole Settings
model (~540 ms and ~290 modules, measured 2026-12-21). Importing the package,
``from my_claude_code.config import Settings``, ``__all__`` and ``dir()`` all
still answer exactly as before; the settings module is simply loaded the first
time one of its names (or the submodule itself) is asked for.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .settings import Settings, get_settings

__all__ = ["Settings", "get_settings"]

#: Public name -> the submodule that owns it.
_EXPORTS: dict[str, str] = {
    "Settings": "settings",
    "get_settings": "settings",
}

#: Submodules the eager import used to bind on this package as a side effect.
_SUBMODULES: frozenset[str] = frozenset({"settings"})


def __getattr__(name: str) -> object:
    """Resolve a re-exported name by importing only the submodule that owns it."""
    from importlib import import_module

    if name in _EXPORTS:
        value = getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        module = import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, *_SUBMODULES})

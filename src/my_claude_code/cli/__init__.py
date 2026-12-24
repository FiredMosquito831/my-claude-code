"""CLI integration for installed launchers and managed Claude Code.

The two public names below resolve on first attribute access (PEP 562) rather
than when the package is imported. Importing any ``cli`` submodule runs this
package's ``__init__`` first, and ``mcc-help``, ``--version`` and every
``--help`` path only need ``cli.entrypoints`` -- while ``cli.managed`` reaches
manager/session code and, through it, ``config.settings``. Importing the
package, ``from my_claude_code.cli import ManagedClaudeSession``, ``__all__``
and ``dir()`` all still answer exactly as before; the managed module is loaded
the first time one of its names (or the submodule itself) is asked for.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .managed import ManagedClaudeSession, ManagedClaudeSessionManager

__all__ = ["ManagedClaudeSession", "ManagedClaudeSessionManager"]

#: Public name -> the submodule that owns it.
_EXPORTS: dict[str, str] = {
    "ManagedClaudeSession": "managed",
    "ManagedClaudeSessionManager": "managed",
}

#: Submodules the eager import used to bind on this package as a side effect.
_SUBMODULES: frozenset[str] = frozenset({"managed"})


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

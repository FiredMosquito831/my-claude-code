"""OS- and install-mode-aware remediation text for optional voice extras."""

import importlib.metadata
import importlib.util
import json
import sys
from pathlib import Path
from typing import Literal

VoiceExtra = Literal["voice", "voice_local"]

_PACKAGE_NAME = "my-claude-code"
_WHEEL_MARKERS = ("installers", "docs_bundle", "skills_bundle")


def is_editable_checkout() -> bool:
    """Return True when running from an editable/source checkout rather than a wheel."""

    try:
        dist = importlib.metadata.distribution(_PACKAGE_NAME)
        raw_direct_url = dist.read_text("direct_url.json")
        if raw_direct_url:
            parsed = json.loads(raw_direct_url)
            if isinstance(parsed, dict):
                dir_info = parsed.get("dir_info")
                if isinstance(dir_info, dict) and "editable" in dir_info:
                    return bool(dir_info["editable"])
                if "archive_info" in parsed or "vcs_info" in parsed:
                    return False
    except importlib.metadata.PackageNotFoundError, OSError, ValueError, TypeError:
        pass

    package_root = Path(__file__).resolve().parent.parent
    if any((package_root / marker).is_dir() for marker in _WHEEL_MARKERS):
        return False
    repo_root = package_root.parent.parent
    return (repo_root / "pyproject.toml").is_file() and (
        package_root.parent.name == "src"
    )


def is_riva_client_installed() -> bool:
    """Return True when ``nvidia-riva-client`` (``riva.client``) can be imported."""

    if "riva.client" in sys.modules:
        return sys.modules["riva.client"] is not None
    if "riva" in sys.modules and sys.modules["riva"] is None:
        return False
    try:
        if importlib.util.find_spec("riva") is None:
            return False
        return importlib.util.find_spec("riva.client") is not None
    except ModuleNotFoundError, ValueError, AttributeError:
        return False


def voice_extra_remediation(
    extra: VoiceExtra,
    *,
    platform: str | None = None,
    editable: bool | None = None,
) -> str:
    """Format an actionable install instruction for ``voice`` or ``voice_local``."""

    is_editable = is_editable_checkout() if editable is None else editable
    if is_editable:
        return f"Install with: uv sync --extra {extra}"

    target_platform = sys.platform if platform is None else platform
    if target_platform == "win32":
        if extra == "voice":
            return (
                "Stop any running mcc-server process, then re-run install.ps1 -VoiceNim "
                "(or -VoiceAll) from PowerShell — or run: "
                "uv tool install --force --with nvidia-riva-client my-claude-code — "
                "to avoid Windows file-lock errors (os error 32)."
            )
        return (
            "Stop any running mcc-server process, then re-run install.ps1 -VoiceLocal "
            "(or -VoiceAll) from PowerShell to avoid Windows file-lock errors (os error 32)."
        )

    flag = "--voice-nim" if extra == "voice" else "--voice-local"
    return f"Re-run install.sh {flag} (or --voice-all) to install the {extra} extra."


__all__ = [
    "VoiceExtra",
    "is_editable_checkout",
    "is_riva_client_installed",
    "voice_extra_remediation",
]

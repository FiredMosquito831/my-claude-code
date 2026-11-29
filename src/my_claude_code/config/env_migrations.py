"""One-time dotenv key migrations for FCC-owned config files."""

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

from dotenv import dotenv_values
from loguru import logger

from .env_files import explicit_env_path, repo_env_path
from .paths import managed_env_path
from .websearch_catalog import (
    LEGACY_WEB_SEARCH_FALLBACK_POLICIES,
    LEGACY_WEB_SEARCH_PROVIDER_CHOICES,
    configured_auto_select_websearch_providers,
    resolve_legacy_websearch_route,
)

LEGACY_HUGGINGFACE_TOKEN_ENV = "HF_TOKEN"
HUGGINGFACE_API_KEY_ENV = "HUGGINGFACE_API_KEY"
LEGACY_WEB_SEARCH_PROVIDER_ENV = "WEB_SEARCH_PROVIDER"
LEGACY_WEB_SEARCH_FALLBACK_POLICY_ENV = "WEB_SEARCH_FALLBACK_POLICY"
WEB_SEARCH_ENABLED_ENV = "WEB_SEARCH_ENABLED"
WEB_SEARCH_CHAIN_ENV = "WEB_SEARCH_CHAIN"

_DOTENV_ASSIGNMENT_RE = re.compile(
    r"^(?P<prefix>\s*(?:export\s+)?)(?P<key>[A-Za-z_][A-Za-z0-9_]*)(?P<suffix>\s*(?:=|$))"
)


@dataclass(frozen=True, slots=True)
class EnvKeyMigration:
    """A dotenv key rename migration."""

    old_key: str
    new_key: str
    value_map: tuple[tuple[str, str], ...] = ()


HUGGINGFACE_TOKEN_MIGRATION = EnvKeyMigration(
    old_key=LEGACY_HUGGINGFACE_TOKEN_ENV,
    new_key=HUGGINGFACE_API_KEY_ENV,
)

_LEGACY_TRUE_VALUES = ("1", "true", "t", "on", "yes", "y")
_LEGACY_FALSE_VALUES = ("0", "false", "f", "off", "no", "n")
_LEGACY_REASONING_BOOLEAN_MAP = (
    *((value, "client") for value in _LEGACY_TRUE_VALUES),
    *((value, "off") for value in _LEGACY_FALSE_VALUES),
)

REASONING_MIGRATIONS = (
    EnvKeyMigration(
        "ENABLE_MODEL_THINKING",
        "REASONING_POLICY",
        _LEGACY_REASONING_BOOLEAN_MAP,
    ),
    *(
        EnvKeyMigration(
            f"ENABLE_{route}_THINKING",
            f"REASONING_{route}",
            (("", "inherit"), *_LEGACY_REASONING_BOOLEAN_MAP),
        )
        for route in ("FABLE", "OPUS", "SONNET", "HAIKU")
    ),
)

ENV_MIGRATIONS = (HUGGINGFACE_TOKEN_MIGRATION, *REASONING_MIGRATIONS)


def migrate_owned_env_files() -> tuple[Path, ...]:
    """Apply key migrations to repo and managed dotenv files."""

    paths = _unique_paths((repo_env_path(), managed_env_path()))
    shared_values: dict[str, str] = {}
    for path in paths:
        if path.is_file():
            try:
                parsed = dotenv_values(
                    stream=StringIO(path.read_text(encoding="utf-8")),
                    interpolate=False,
                )
            except OSError:
                continue
            shared_values.update(
                {key: value for key, value in parsed.items() if value is not None}
            )

    changed_paths: list[Path] = []
    for path in paths:
        changed = False
        for migration in ENV_MIGRATIONS:
            changed = migrate_env_key_in_file(path, migration) or changed
        changed = (
            migrate_websearch_env_in_file(path, extra_values=shared_values) or changed
        )
        if changed:
            changed_paths.append(path.resolve())
    return tuple(changed_paths)


def explicit_env_file_migration_warning(
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Return a warning when an explicit env file uses a retired setting."""

    path = explicit_env_path(env)
    if path is None or not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    pending = tuple(
        migration
        for migration in ENV_MIGRATIONS
        if env_text_needs_migration(text, migration)
    )
    needs_ws = websearch_env_needs_migration(text)
    if not pending and not needs_ws:
        return None
    rename_parts = [
        f"{migration.old_key} to {migration.new_key}" for migration in pending
    ]
    if needs_ws:
        rename_parts.append(
            f"{LEGACY_WEB_SEARCH_PROVIDER_ENV} / {LEGACY_WEB_SEARCH_FALLBACK_POLICY_ENV} "
            f"to {WEB_SEARCH_ENABLED_ENV} and {WEB_SEARCH_CHAIN_ENV}"
        )
    renames = ", ".join(rename_parts)
    return (
        f"Explicit MCC_ENV_FILE {path} uses retired settings. Rename {renames}; "
        "explicit env files are not rewritten automatically."
    )


def websearch_env_needs_migration(text: str) -> bool:
    """Return whether dotenv text defines retired websearch selection keys."""

    return _defines_key(text, LEGACY_WEB_SEARCH_PROVIDER_ENV) or _defines_key(
        text, LEGACY_WEB_SEARCH_FALLBACK_POLICY_ENV
    )


def migrate_websearch_env_in_file(
    path: Path, *, extra_values: Mapping[str, str] | None = None
) -> bool:
    """Translate retired ``WEB_SEARCH_PROVIDER`` / ``WEB_SEARCH_FALLBACK_POLICY`` in ``path``."""

    if not path.is_file():
        return False
    original = path.read_text(encoding="utf-8")
    migrated, changed = migrate_websearch_env_in_text(
        original, extra_values=extra_values
    )
    if not changed:
        return False
    if _has_unterminated_quote(original):
        logger.warning(
            "ENV MIGRATION: {} has an unterminated quoted value; migrate {} manually",
            path,
            LEGACY_WEB_SEARCH_PROVIDER_ENV,
        )
        return False
    _write_text_atomically(path, migrated)
    return True


def migrate_websearch_env_in_text(
    text: str,
    *,
    extra_values: Mapping[str, str] | None = None,
) -> tuple[str, bool]:
    """Translate retired websearch selection keys in dotenv text losslessly."""

    if not websearch_env_needs_migration(text):
        return text, False

    parsed = {
        key: ("" if value is None else value)
        for key, value in dotenv_values(
            stream=StringIO(text), interpolate=False
        ).items()
    }
    raw_provider = parsed.get(LEGACY_WEB_SEARCH_PROVIDER_ENV)
    raw_policy = parsed.get(LEGACY_WEB_SEARCH_FALLBACK_POLICY_ENV)
    norm_provider = raw_provider.strip().lower() if raw_provider is not None else ""
    norm_policy = raw_policy.strip().lower() if raw_policy is not None else ""
    if norm_provider and norm_provider not in LEGACY_WEB_SEARCH_PROVIDER_CHOICES:
        return text, False
    if norm_policy and norm_policy not in LEGACY_WEB_SEARCH_FALLBACK_POLICIES:
        return text, False

    merged_values: dict[str, str] = dict(extra_values or {})
    merged_values.update(parsed)
    configured = configured_auto_select_websearch_providers(merged_values)
    target_enabled, target_chain = resolve_legacy_websearch_route(
        norm_provider or "auto",
        norm_policy or "auto",
        configured_auto_select=configured,
    )

    has_enabled = _defines_key(text, WEB_SEARCH_ENABLED_ENV)
    has_chain = _defines_key(text, WEB_SEARCH_CHAIN_ENV)
    existing_chain = (parsed.get(WEB_SEARCH_CHAIN_ENV) or "").strip()
    chain_already_set = has_chain and bool(existing_chain)

    lines = text.splitlines(keepends=True)
    default_newline = "\r\n" if "\r\n" in text else "\n"
    out_lines: list[str] = []
    inserted = False
    changed = False

    for line in lines:
        if line.lstrip().startswith("#"):
            out_lines.append(line)
            continue
        match = _DOTENV_ASSIGNMENT_RE.match(line)
        if match is None:
            out_lines.append(line)
            continue
        key = match.group("key")
        if key in (
            LEGACY_WEB_SEARCH_PROVIDER_ENV,
            LEGACY_WEB_SEARCH_FALLBACK_POLICY_ENV,
        ):
            changed = True
            if not inserted:
                inserted = True
                line_body = line.rstrip("\r\n")
                newline = line[len(line_body) :]
                prefix = match.group("prefix")
                emit_lines: list[str] = []
                if not has_enabled:
                    enabled_str = "true" if target_enabled else "false"
                    emit_lines.append(f"{prefix}{WEB_SEARCH_ENABLED_ENV}={enabled_str}")
                if not has_chain:
                    emit_lines.append(f"{prefix}{WEB_SEARCH_CHAIN_ENV}={target_chain}")
                for idx, entry_text in enumerate(emit_lines):
                    end = (
                        newline
                        if idx == len(emit_lines) - 1
                        else (newline or default_newline)
                    )
                    out_lines.append(f"{entry_text}{end}")
            continue
        if key == WEB_SEARCH_CHAIN_ENV and not chain_already_set:
            line_body = line.rstrip("\r\n")
            newline = line[len(line_body) :]
            remainder = line_body[match.end() :]
            _raw_val, sep, comment = remainder.partition("#")
            comment_suffix = f" #{comment}" if sep else ""
            out_lines.append(
                f"{match.group('prefix')}{WEB_SEARCH_CHAIN_ENV}={target_chain}"
                f"{comment_suffix}{newline}"
            )
            changed = True
            continue
        out_lines.append(line)

    if not changed:
        return text, False
    return "".join(out_lines), True


def migrate_env_key_in_file(path: Path, migration: EnvKeyMigration) -> bool:
    """Rename a dotenv key in ``path`` when the new key is absent."""

    if not path.is_file():
        return False
    original = path.read_text(encoding="utf-8")
    migrated, changed = migrate_env_key_in_text(original, migration)
    if not changed:
        return False
    if _has_unterminated_quote(original):
        # A rename inside an unterminated multiline value would be decided by
        # line-based matching that cannot see where the value ends, so the key
        # it writes can land inside the quoted text and surface as a phantom
        # entry when dotenv parses the file. Skip and say so instead.
        logger.warning(
            "ENV MIGRATION: {} has an unterminated quoted value; rename {} manually",
            path,
            migration.old_key,
        )
        return False
    _write_text_atomically(path, migrated)
    return True


def _write_text_atomically(path: Path, text: str) -> None:
    """Stage as a sibling ``<name>.fcc-tmp`` and swap in one rename.

    These files hold credentials; a torn write must never leave a truncated
    dotenv behind, and ``os.replace`` is atomic on every supported filesystem.
    """
    staging = path.with_name(f"{path.name}.fcc-tmp")
    staging.write_text(text, encoding="utf-8")
    os.replace(staging, path)


def _has_unterminated_quote(text: str) -> bool:
    """Whether any quoted value is still open at end of file.

    Only a quote that opens a value (first character after ``=``) may span
    lines, so apostrophes inside bare values never trip this. An opener left
    unclosed means line-based key matching cannot tell where values end --
    exactly when a blind rename risks writing a phantom key.
    """
    open_quote: str | None = None
    for line in text.splitlines():
        if open_quote is None:
            if line.lstrip().startswith("#"):
                continue
            match = _DOTENV_ASSIGNMENT_RE.match(line)
            if match is None:
                continue
            stripped = line[match.end() :].lstrip()
            if not stripped or stripped[0] not in "\"'":
                continue
            if stripped[1:].rfind(stripped[0]) != -1:
                continue  # opened and closed on the same line
            open_quote = stripped[0]
        elif line.rfind(open_quote) != -1:
            open_quote = None
    return open_quote is not None


def migrate_env_key_in_text(
    text: str,
    migration: EnvKeyMigration,
) -> tuple[str, bool]:
    """Return text with ``old_key`` renamed to ``new_key`` when safe."""

    if _defines_key(text, migration.new_key):
        return text, False

    lines = text.splitlines(keepends=True)
    changed = False
    for index, line in enumerate(lines):
        match = _DOTENV_ASSIGNMENT_RE.match(line)
        if match is None or match.group("key") != migration.old_key:
            continue
        remainder = line[match.end() :]
        if migration.value_map:
            remainder = _mapped_value(remainder, migration.value_map)
        lines[index] = (
            f"{match.group('prefix')}{migration.new_key}{match.group('suffix')}"
            f"{remainder}"
        )
        changed = True
    if not changed:
        return text, False
    return "".join(lines), True


def env_text_needs_migration(text: str, migration: EnvKeyMigration) -> bool:
    """Return whether text defines old key without new key."""

    return _defines_key(text, migration.old_key) and not _defines_key(
        text, migration.new_key
    )


def _defines_key(text: str, key: str) -> bool:
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        match = _DOTENV_ASSIGNMENT_RE.match(line)
        if match is not None and match.group("key") == key:
            return True
    return False


def _mapped_value(value: str, mapping: tuple[tuple[str, str], ...]) -> str:
    """Map a simple dotenv value while preserving comments and line endings."""

    line = value.rstrip("\r\n")
    newline = value[len(line) :]
    raw_value, separator, comment = line.partition("#")
    normalized = raw_value.strip().strip("'\"").lower()
    replacement = dict(mapping).get(normalized)
    if replacement is None:
        return value
    suffix = f" #{comment}" if separator else ""
    return f"{replacement}{suffix}{newline}"


def _unique_paths(paths: tuple[Path, ...]) -> tuple[Path, ...]:
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in paths:
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(path)
    return tuple(unique)

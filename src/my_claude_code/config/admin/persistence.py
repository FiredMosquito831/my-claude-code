"""Managed env persistence, validation preview, and rendering.

The managed file records **choices**, never defaults. A field the user has
never touched is rendered as a commented placeholder (``# KEY=``) carrying the
code default, so the file says what was decided and nothing more. Consequences
of that contract, in the order they matter:

* Saving one field cannot write a value for any other field.
* A default that changes in a later release reaches every install that never
  overrode it, because there is no stored value in the way.
* Clearing a field removes its line, and the layer underneath (the repo
  ``.env``, else the code default) shows through again. The one exception is a
  key the repo ``.env`` also sets: only an explicit ``KEY=`` outranks it, and
  that is written only where the Settings type accepts a blank -- otherwise the
  line is dropped and the save reports a warning.
* A value equal to the default is still kept once it was chosen: an explicit
  choice has to survive a later change of that default.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from my_claude_code.config.model_refs import parse_model_ref_chain
from my_claude_code.config.paths import managed_env_path
from my_claude_code.config.settings import Settings

from .env_io import (
    keep_previous_copy,
    note_settings_read,
    read_settings_bytes,
    remove_quietly,
    replace_settings_file,
)
from .manifest import FIELD_BY_KEY, FIELDS, SECTIONS, ConfigFieldSpec
from .sources import (
    dotenv_values_from_bytes,
    dotenv_values_from_file,
    is_locked_source,
    repo_env_path,
)
from .validation import (
    WEB_SEARCH_EMPTY_CHAIN_ERROR,
    _web_search_enabled_in_values,
    settings_from_values,
)
from .values import (
    MASKED_SECRET,
    blank_is_accepted,
    is_delete_intent,
    load_value_state,
    normalize_field_value,
    normalize_for_env,
    prune_paused_refs,
)


class UnmarkedClearError(Exception):
    """A save refused because it would blank settings nobody cleared (7.121.3).

    ``str()`` is the sentence the dashboard shows. ``keys`` names every setting
    the request would have removed a line for, in the order the request lists
    them, so a refusal on a request that mixes an edit with five accidental
    blanks names all five rather than the first.
    """

    def __init__(self, keys: Iterable[str]) -> None:
        self.keys = tuple(keys)
        plural = "s" if len(self.keys) > 1 else ""
        # Accurate for every client that can get here: a page from 7.121.0 or
        # earlier sends blanks for values it could not display, and one from
        # 7.121.1/7.121.2 sends a deliberate "Use default" without the list.
        # Either way a reloaded page sends what the reader meant.
        super().__init__(
            f"Not saved: this request would clear {len(self.keys)} setting{plural} "
            f"without saying so: {', '.join(self.keys)}. Nothing was changed. "
            "Reload the dashboard and make the change again (a page opened before "
            "7.121.3 cannot say which settings you cleared)."
        )


def cleared_keys_in(updates: Mapping[str, Any]) -> list[str]:
    """The keys this request would blank -- the same test the save itself uses.

    ``target_values_with_updates`` reads ``""`` as "the user chose the default"
    and removes the line; a secret's blank is a value, not a clear. A request
    that names one of these keys in ``cleared`` meant it. One that does not may
    not have: until 7.121.1 that was how the dashboard wiped settings it could
    not display, so the caller refuses the whole request (7.121.3).

    The check is deliberately the save's own (``is_delete_intent``), so a
    chain of nothing but commas and a ``null`` are caught by the same rule that
    would have written them. A key no field owns is never a clear: the route
    drops it before the save.
    """

    return [
        key
        for key, value in updates.items()
        if (field := FIELD_BY_KEY.get(key)) is not None
        and is_delete_intent(field, value)
    ]


def refuse_unmarked_clears(
    updates: Mapping[str, Any], cleared: Iterable[str] = ()
) -> None:
    """Refuse a request that blanks a setting it did not mark as cleared.

    Called before anything is read or written, so a refusal leaves the managed
    file, its ``.env.previous`` copy and every other line exactly as they were
    -- including the valid half of a mixed request (the save is all-or-nothing
    since 7.69.7, and so is its refusal). A key named in ``cleared`` that the
    request also sets to a value is not a clear; it is saved as given.
    """

    permitted = set(cleared)
    unmarked = [key for key in cleared_keys_in(updates) if key not in permitted]
    if unmarked:
        logger.warning(
            "SETTINGS SAVE REFUSED: unmarked clear of {}; nothing was changed.",
            ", ".join(unmarked),
        )
        raise UnmarkedClearError(unmarked)


@dataclass(frozen=True, slots=True)
class PreparedAdminUpdate:
    """Validated Admin update ready for an atomic managed-file commit."""

    target_values: dict[str, str]
    settings: Settings | None
    errors: tuple[str, ...]
    pending_fields: tuple[str, ...]
    path: Path
    warnings: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return self.settings is not None

    def validation_response(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "env_preview": render_env_file(
                self.target_values,
                mask_secrets=True,
                preserved=unmanaged_env_values(),
            ),
        }

    def applied_response(self, env_preview: str | None = None) -> dict[str, Any]:
        """The response a committed update returns.

        ``env_preview`` lets the commit hand back the masked text it already
        rendered beside the file it wrote. The two differ only in that secrets
        are masked, so rendering them from one walk of the manifest and one
        read of the unmanaged entries is the same answer for half the work --
        and, more to the point, it is one answer: a preview rendered from a
        second, later read of the file cannot disagree with what was written.
        """

        if not self.valid:
            return self.validation_response() | {
                "applied": False,
                "pending_fields": [],
            }
        return {
            "applied": True,
            "valid": True,
            "errors": [],
            "warnings": list(self.warnings),
            "env_preview": (
                render_env_file(
                    self.target_values,
                    mask_secrets=True,
                    preserved=unmanaged_env_values(),
                )
                if env_preview is None
                else env_preview
            ),
            "path": str(self.path),
            "pending_fields": list(self.pending_fields),
        }


def target_values_with_updates(
    updates: Mapping[str, Any],
    *,
    strict: bool = False,
) -> tuple[dict[str, str], tuple[str, ...]]:
    """Return the managed env values after applying admin updates, and warnings.

    The result holds only keys somebody set: what the managed file already
    carried, plus what this save changed, minus what this save cleared. It
    starts from the file rather than from the template because the template
    carries defaults, and a default written into the file is indistinguishable
    from a choice for the rest of the file's life.

    ``strict`` is what a save passes: a file that exists but cannot be read
    raises ``SettingsFileBusyError`` instead of starting the result from
    nothing (7.69.7).
    """

    state = load_value_state(strict=strict)
    managed_values = dotenv_values_from_file(managed_env_path(), strict=strict)
    values = {
        key: value for key, value in managed_values.items() if key in FIELD_BY_KEY
    }

    # First write on an install that configured itself through a repo .env:
    # those are real choices and are migrated into the managed file. Template
    # and code defaults are not choices, so they are deliberately not seeded.
    if not managed_values:
        for key, entry in state.items():
            if entry["source"] == "repo_env":
                values[key] = str(entry["value"])

    repo_values = dotenv_values_from_file(repo_env_path(), strict=strict)
    warnings: list[str] = []
    for key, value in updates.items():
        field = FIELD_BY_KEY.get(key)
        if field is None:
            continue
        if is_locked_source(state[key]["source"]):
            continue
        if field.secret and value == MASKED_SECRET:
            continue
        # The clear is decided by one definition, shared with the refusal the
        # two flat-map routes run first (7.121.3), so a request that refusal let
        # through and the write that follows it always agree.
        if is_delete_intent(field, value):
            _unset_field(field, values, repo_values, warnings)
            continue
        values[key] = normalize_field_value(field, value)
    # A route's pause list is only meaningful next to the route it belongs to,
    # and this is the first point where both halves of every rail are known.
    prune_paused_refs(
        values,
        {key: str(entry["value"]) for key, entry in state.items()},
        updates.keys(),
    )
    return values, tuple(warnings)


def _unset_field(
    field: ConfigFieldSpec,
    values: dict[str, str],
    repo_values: Mapping[str, str],
    warnings: list[str],
) -> None:
    """Clear one field, choosing between removing the line and blanking it."""

    if field.key not in repo_values:
        # Nothing underneath to mask: dropping the line is the honest way to
        # say "unset", and it lets a future change of the default through.
        values.pop(field.key, None)
        return
    if blank_is_accepted(field):
        values[field.key] = ""
        return
    # A bool or an int with no blank validator cannot be written as ``KEY=``
    # without stopping the server from starting. Say so instead of pretending.
    values.pop(field.key, None)
    warnings.append(
        f"{field.key}: cannot be blanked while the repo .env sets it; remove it there"
    )


def effective_values_for_validation(
    target_values: Mapping[str, str],
    *,
    strict: bool = False,
) -> dict[str, str]:
    """Return values validated after preserving locked external sources."""

    values = dict(target_values)
    for key, entry in load_value_state(strict=strict).items():
        if is_locked_source(entry["source"]):
            values[key] = str(entry["value"])
    return values


def validate_updates(updates: Mapping[str, Any]) -> dict[str, Any]:
    """Validate partial admin updates and return a masked generated env preview.

    A preview writes nothing, so it keeps the lenient read.
    """

    return prepare_admin_update(updates, strict=False).validation_response()


def changed_pending_fields(
    updates: Mapping[str, Any],
    *,
    settings: Settings,
    messaging_running: bool = True,
    strict: bool = False,
) -> list[str]:
    """Return changed fields that require manual runtime action.

    ``messaging_running`` says whether a Telegram or Discord bot is running in
    this process. A field whose ``restart_scope`` is ``messaging`` is read only
    by that bot, once, when it starts; with no bot running nothing holds the
    old value, so the save applies without a restart. It defaults to ``True``
    -- the answer that never under-reports -- for a caller with no runtime to
    ask, such as a validation preview.
    """

    state = load_value_state(strict=strict)
    pending: list[str] = []
    for key, value in updates.items():
        field = FIELD_BY_KEY.get(key)
        if field is None or is_locked_source(state[key]["source"]):
            continue
        if field.secret and value == MASKED_SECRET:
            continue
        requires_restart = field.session_sensitive or (
            field.restart_required
            and (field.restart_scope != "messaging" or messaging_running)
        )
        if not requires_restart:
            requires_restart = _active_voice_credential(settings) == key
        if not requires_restart:
            continue
        if normalize_for_env(value) == str(state[key]["value"]):
            continue
        pending.append(key)
    return pending


def _active_voice_credential(settings: Settings) -> str | None:
    if not settings.voice_note_enabled:
        return None
    if settings.whisper_device == "nvidia_nim":
        return "NVIDIA_NIM_API_KEY"
    return "HUGGINGFACE_API_KEY"


def prepare_admin_update(
    updates: Mapping[str, Any],
    *,
    messaging_running: bool = True,
    strict: bool = True,
) -> PreparedAdminUpdate:
    """Validate an update and construct its prospective Settings snapshot.

    Strict by default because a prepared update is what a save commits: every
    settings file it reads must be read, or the save is refused with
    ``SettingsFileBusyError`` before anything is built. Only the validation
    preview, which writes nothing, passes ``strict=False``.
    """

    target_values, warnings = target_values_with_updates(updates, strict=strict)
    effective_values = effective_values_for_validation(target_values, strict=strict)
    if (
        "WEB_SEARCH_CHAIN" in updates
        and not parse_model_ref_chain(
            normalize_for_env(updates["WEB_SEARCH_CHAIN"]).lower()
        )
        and _web_search_enabled_in_values(effective_values)
    ):
        return PreparedAdminUpdate(
            target_values=target_values,
            settings=None,
            errors=(WEB_SEARCH_EMPTY_CHAIN_ERROR,),
            pending_fields=(),
            path=managed_env_path(),
            warnings=warnings,
        )
    settings, errors = settings_from_values(effective_values)
    pending_fields = (
        tuple(
            changed_pending_fields(
                updates,
                settings=settings,
                messaging_running=messaging_running,
                strict=strict,
            )
        )
        if settings is not None
        else ()
    )
    return PreparedAdminUpdate(
        target_values=target_values,
        settings=settings,
        errors=tuple(errors),
        pending_fields=pending_fields,
        path=managed_env_path(),
        warnings=warnings,
    )


def commit_prepared_admin_update(prepared: PreparedAdminUpdate) -> dict[str, Any]:
    """Atomically persist a previously validated Admin update.

    Raises ``SettingsFileBusyError`` -- with the file exactly as it was --
    when the file cannot be read, its previous copy cannot be kept, or the
    replace is refused on every attempt (7.69.7).
    """

    if not prepared.valid:
        raise ValueError("Cannot commit an invalid Admin update")

    path = prepared.path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    # The file as it is now, read once and strictly: the entries no admin field
    # owns are written back from it, and the same bytes become the previous
    # copy. A read that fails refuses the save here, before anything is
    # written; it used to read as "no entries" and drop every one of them.
    current = read_settings_bytes(path)
    existing = {} if current is None else dotenv_values_from_bytes(path, current)
    # One walk of the manifest, one read of the unmanaged entries, two texts:
    # the file, and the masked preview the response carries. They were rendered
    # by two separate calls either side of the write until 7.31.0, which read
    # the managed file twice more for the same ``preserved`` mapping -- the
    # entries are written back verbatim, so the read after the write and the
    # read before it are the same entries by construction.
    written, preview = render_env_pair(
        prepared.target_values,
        preserved=unmanaged_values_from(existing),
    )
    try:
        temp_path.write_text(written, encoding="utf-8")
        if current is not None and current.strip():
            # Immediately before the replace, the file as it was is kept
            # beside it as ``.env.previous`` -- only bytes that were read and
            # hold settings, so the copy is never an empty or failed read.
            keep_previous_copy(path, current)
        replace_settings_file(temp_path, path)
    finally:
        remove_quietly(temp_path)
    note_settings_read(path, written.encode("utf-8"))
    return prepared.applied_response(preview)


def quote_env_value(value: str) -> str:
    """Quote a value when dotenv syntax requires it."""

    if value == "":
        return ""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    if any(char.isspace() for char in value) or any(
        char in value for char in ('"', "#", "=", "$")
    ):
        return f'"{escaped}"'
    return value


# Project-owned env prefixes. Keys under this prefix (e.g. MCC_SMOKE_*) are
# real, settable environment variables that belong to this project even when no
# admin field or Settings alias reads them -- developer tooling such as smoke/
# reads them straight from os.environ. A populated value here is a deliberate
# user choice and must survive a save the same way an admin-managed field
# would; an empty value configures nothing and is safe to drop.
#
# ``FCC_`` was recognised alongside it until 7.0.0. It is gone: nothing in the
# product reads an ``FCC_*`` name any more, so persisting one would preserve a
# line that configures nothing. A managed ``.env`` that still carries such keys
# is rewritten to the ``MCC_*`` names ONCE, before anything reads the file, by
# ``config.legacy_env_rewrite`` -- so no configured value reaches this function
# under the old name and is dropped.
_OWNED_ENV_PREFIXES = ("MCC_",)


def settings_env_aliases() -> frozenset[str]:
    """Env names Settings still reads.

    A key that configures nothing is stale -- a provider option that became
    fixed, say -- and rewriting it forever would be its own kind of wrong. A key
    that Settings still reads but no admin field shows is the opposite: live
    configuration this UI simply does not offer, and deleting it loses a setting
    the user chose.
    """

    from pydantic import AliasChoices

    def _alias_key(name: str, field) -> str:
        alias = field.validation_alias
        if alias is None:
            return name.upper()
        # ``AliasChoices`` lists the canonical name first; key on that.
        if isinstance(alias, AliasChoices):
            return str(alias.choices[0]).upper()
        return str(alias)

    return frozenset(
        _alias_key(name, field) for name, field in Settings.model_fields.items()
    )


def superseded_env_aliases() -> frozenset[str]:
    """Legacy env names that a canonical name on the same field replaces.

    When a field declares ``AliasChoices(canonical, older...)`` the canonical
    name wins whenever both are set, and ``settings_env_aliases`` keys on the
    first choice -- so an older name is not in the managed set and would survive
    a Save on the owned-prefix rule alone, leaving the file carrying two lines
    for one setting with the one the user last edited in the dashboard silently
    overriding the one they may still be reading. Writing the canonical key
    retires the older one.

    Empty since 7.0.0: the last multi-choice alias on any field was
    ``FCC_OPEN_BROWSER``, removed with the rest of the ``FCC_*`` surface. The
    rule stays because it is the contract for the next alias anyone adds, and
    ``tests/config/test_env_aliases.py`` proves it still fires.
    """

    from pydantic import AliasChoices

    superseded: set[str] = set()
    for field in Settings.model_fields.values():
        alias = field.validation_alias
        if isinstance(alias, AliasChoices) and len(alias.choices) > 1:
            superseded.update(str(choice).upper() for choice in alias.choices[1:])
    return frozenset(superseded)


def unmanaged_env_values(path: Path | None = None) -> dict[str, str]:
    """Return entries in the managed env file that no admin field owns.

    The file is rendered from the manifest, so anything the manifest does not
    know about used to disappear the next time anyone pressed Save -- silently,
    and including hand-written operational settings. Reading them back means a
    save can only change what the UI actually showed.

    The exception is a legacy alias of a name we are about to write ourselves
    (see ``superseded_env_aliases``): keeping it would leave the file holding
    two lines for one setting, one of which is dead.
    """

    return unmanaged_values_from(dotenv_values_from_file(path or managed_env_path()))


def unmanaged_values_from(existing: Mapping[str, str]) -> dict[str, str]:
    """The entries of an already-parsed managed file that no admin field owns.

    :func:`unmanaged_env_values` for values a caller has already read, so a
    save can take them from the same bytes it keeps as the previous copy.
    """

    managed = {field.key for field in FIELDS}
    aliases = settings_env_aliases()
    superseded = superseded_env_aliases()
    return {
        key: value
        for key, value in existing.items()
        if key not in managed
        and key not in superseded
        and value is not None
        and (key in aliases or (key.startswith(_OWNED_ENV_PREFIXES) and value != ""))
    }


def render_env_file(
    values: Mapping[str, str],
    *,
    mask_secrets: bool = False,
    preserved: Mapping[str, str] | None = None,
) -> str:
    """Render a complete grouped env file.

    A field present in ``values`` is written as ``KEY=value`` -- someone chose
    it. A field that is absent is written as a commented placeholder naming its
    default, so the file still documents every setting the dashboard offers
    without any of those lines being read as configuration. ``dotenv`` sees
    only the set keys, which is exactly what the contract promises.

    ``preserved`` carries entries this UI does not manage. They are written back
    verbatim so saving a form cannot delete a setting the form never showed.
    """

    return _render_env_lines(values, preserved=preserved, masked=mask_secrets)[0]


def render_env_pair(
    values: Mapping[str, str],
    *,
    preserved: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Render the file and its masked preview from one walk.

    Returns ``(plain, masked)``. Each is byte-for-byte what
    :func:`render_env_file` returns for the same arguments -- the two texts
    differ only at the secret lines, which is the one place the walk branches.
    """

    plain, masked = _render_env_lines(values, preserved=preserved, masked=None)
    assert masked is not None
    return plain, masked


def _render_env_lines(
    values: Mapping[str, str],
    *,
    preserved: Mapping[str, str] | None,
    masked: bool | None,
) -> tuple[str, str | None]:
    """The one renderer. ``masked=None`` means "render both texts at once"."""

    both = masked is None
    mask_secrets = bool(masked)
    lines: list[str] = [
        "# Managed by My Claude Code /admin.",
        "# Edit in the server UI when possible.",
        "",
    ]
    fields_by_section: dict[str, list[ConfigFieldSpec]] = {
        section.section_id: [] for section in SECTIONS
    }
    for field in FIELDS:
        fields_by_section.setdefault(field.section_id, []).append(field)

    masked_lines: list[str] | None = list(lines) if both else None

    for section in SECTIONS:
        label = f"# {section.label}"
        lines.append(label)
        if masked_lines is not None:
            masked_lines.append(label)
        for field in fields_by_section.get(section.section_id, []):
            if field.key not in values:
                line = _placeholder_line(field)
                lines.append(line)
                if masked_lines is not None:
                    masked_lines.append(line)
                continue
            value = values[field.key]
            if masked_lines is not None:
                lines.append(f"{field.key}={quote_env_value(value)}")
                masked_lines.append(
                    f"{field.key}="
                    f"{quote_env_value(MASKED_SECRET if field.secret and value else value)}"
                )
                continue
            if mask_secrets and field.secret and value:
                value = MASKED_SECRET
            lines.append(f"{field.key}={quote_env_value(value)}")
        lines.append("")
        if masked_lines is not None:
            masked_lines.append("")

    if preserved:
        tail = ["# Not shown in the admin UI, kept exactly as written."]
        tail.extend(
            f"{key}={quote_env_value(preserved[key])}" for key in sorted(preserved)
        )
        tail.append("")
        lines.extend(tail)
        if masked_lines is not None:
            masked_lines.extend(tail)
    plain = "\n".join(lines).rstrip() + "\n"
    if masked_lines is None:
        return plain, None
    return plain, "\n".join(masked_lines).rstrip() + "\n"


def _placeholder_line(field: ConfigFieldSpec) -> str:
    """Render an unset field as a comment that names what it falls back to."""

    if field.secret or not field.default:
        return f"# {field.key}="
    return f"# {field.key}= (default: {field.default})"

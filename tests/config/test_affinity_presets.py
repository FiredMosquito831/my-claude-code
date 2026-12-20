"""Cache-affinity / session preset rows: inert prefill data (8.90.0, PR-2).

The owner's 2026-12-19 decisions (Q2, Q3): a preset prefills fields only --
it never activates a policy, never saves and never overwrites a saved choice.
Since 8.93.0 (owner decision 2026-12-21, Q2 B) a cache-affinity row also
carries the mode it fills into the form (and `section` names which concept a
row belongs to). This file pins the table itself: unique stable ids, the
required rows, every name passing the PR-1 validators, the
CommandCode-Session-Id ownership rule, the three support tiers, the mode and
section of every row, the plain-data API echo, and that the module is data
with no provider branching and no model names.
"""

import ast
from pathlib import Path

import pytest

from my_claude_code.config.affinity_policy import (
    AFFINITY_DEFAULT_BODY_KEY,
    AFFINITY_DEFAULT_HEADER_NAME,
    AFFINITY_FIELD_HEADER,
    AFFINITY_FIELD_SESSION,
    AFFINITY_POLICY_MODES,
    DOCUMENTED_SESSION_HEADER_NAMES,
    body_key_problem,
    effective_affinity_policy,
    header_name_problem,
    load_affinity_policies,
    normalize_affinity_policy,
)
from my_claude_code.config.affinity_presets import (
    AFFINITY_PRESET_SECTION_CACHE,
    AFFINITY_PRESET_SECTION_SESSION,
    AFFINITY_PRESET_SECTIONS,
    AFFINITY_PRESET_SUPPORT_DOCUMENTED,
    AFFINITY_PRESET_SUPPORT_LABELS,
    AFFINITY_PRESET_SUPPORT_OBSERVED,
    AFFINITY_PRESET_SUPPORTS,
    AFFINITY_PRESETS,
    AFFINITY_PRESETS_BY_ID,
    AffinityPreset,
    affinity_preset_support_labels,
    affinity_presets_payload,
)

PRESET_MODULE = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "my_claude_code"
    / "config"
    / "affinity_presets.py"
)

#: The rows the brief names: these must exist (more may be added).
REQUIRED_ROWS = {
    "commandcode",
    "mistral",
    "openai_compatible",
    "generic_session",
    "session_affinity",
    "codex_session",
    "generic_cache",
    "session_id_underscore",
    "deepseek_harness",
    "x_claude_code_session",
    "agent_session",
    "recommended_both",
}

#: Rows that must carry each tier, by the evidence the docs give. The Command
#: Code fallback rows are documented (for Command Code only) since 8.93.0
#: (owner Q5 B: consistent documented/observed/unverified tiers).
EXPECTED_SUPPORT = {
    "recommended_both": AFFINITY_PRESET_SUPPORT_OBSERVED,
    "commandcode": AFFINITY_PRESET_SUPPORT_DOCUMENTED,
    "openai_compatible": AFFINITY_PRESET_SUPPORT_DOCUMENTED,
    "mistral": AFFINITY_PRESET_SUPPORT_OBSERVED,
    "generic_cache": AFFINITY_PRESET_SUPPORT_OBSERVED,
    "generic_session": AFFINITY_PRESET_SUPPORT_DOCUMENTED,
    "session_affinity": AFFINITY_PRESET_SUPPORT_DOCUMENTED,
    "codex_session": AFFINITY_PRESET_SUPPORT_DOCUMENTED,
    "session_id_underscore": AFFINITY_PRESET_SUPPORT_DOCUMENTED,
    "deepseek_harness": AFFINITY_PRESET_SUPPORT_DOCUMENTED,
    "x_claude_code_session": AFFINITY_PRESET_SUPPORT_DOCUMENTED,
    "agent_session": AFFINITY_PRESET_SUPPORT_DOCUMENTED,
}

#: Every row's (mode, section): a cache-affinity row fills one of the three
#: non-off modes; a session row never touches the mode.
EXPECTED_MODE_SECTION = {
    "recommended_both": ("both", AFFINITY_PRESET_SECTION_CACHE),
    "mistral": ("both", AFFINITY_PRESET_SECTION_CACHE),
    "openai_compatible": ("body", AFFINITY_PRESET_SECTION_CACHE),
    "generic_cache": ("header", AFFINITY_PRESET_SECTION_CACHE),
    "commandcode": (None, AFFINITY_PRESET_SECTION_SESSION),
    "generic_session": (None, AFFINITY_PRESET_SECTION_SESSION),
    "session_affinity": (None, AFFINITY_PRESET_SECTION_SESSION),
    "codex_session": (None, AFFINITY_PRESET_SECTION_SESSION),
    "session_id_underscore": (None, AFFINITY_PRESET_SECTION_SESSION),
    "deepseek_harness": (None, AFFINITY_PRESET_SECTION_SESSION),
    "x_claude_code_session": (None, AFFINITY_PRESET_SECTION_SESSION),
    "agent_session": (None, AFFINITY_PRESET_SECTION_SESSION),
}

ECHO_KEYS = {
    "id",
    "label",
    "mode",
    "section",
    "header_name",
    "body_key",
    "session_header",
    "support",
    "note",
}

ROWS_BY_ID = {preset.id: preset for preset in AFFINITY_PRESETS}


# ----------------------------------------------------------------- rows ----


def test_the_required_rows_exist_and_no_made_up_session_name_does() -> None:
    assert set(ROWS_BY_ID) >= REQUIRED_ROWS
    # No provider documents "provider-session-id"; it must not be a row.
    dumped = affinity_presets_payload()
    for row in dumped:
        assert "provider-session-id" not in str(row).lower()
    assert "provider-session-id" not in ROWS_BY_ID
    assert "provider_session_id" not in ROWS_BY_ID


def test_preset_ids_are_unique_and_the_index_matches_the_table() -> None:
    ids = [preset.id for preset in AFFINITY_PRESETS]
    assert len(ids) == len(set(ids))
    assert [preset.id.lower() for preset in AFFINITY_PRESETS] == ids
    assert set(AFFINITY_PRESETS_BY_ID) == set(ids)
    for preset in AFFINITY_PRESETS:
        assert AFFINITY_PRESETS_BY_ID[preset.id] is preset


def test_every_row_names_the_commandcode_header_the_mistral_pair_and_openai() -> None:
    commandcode = ROWS_BY_ID["commandcode"]
    assert commandcode.session_header == "CommandCode-Session-Id"
    assert commandcode.header_name is None
    assert commandcode.body_key is None

    mistral = ROWS_BY_ID["mistral"]
    assert mistral.header_name == "x-affinity"
    assert mistral.body_key == "prompt_cache_key"
    assert mistral.session_header is None

    openai_compatible = ROWS_BY_ID["openai_compatible"]
    assert openai_compatible.body_key == "prompt_cache_key"
    assert openai_compatible.header_name is None
    assert openai_compatible.session_header is None

    # The two optional CommandCode fallback rows the brief allows.
    assert ROWS_BY_ID["session_id_underscore"].session_header == "session_id"
    assert (
        ROWS_BY_ID["deepseek_harness"].session_header == "x-deepseek-harness-session-id"
    )


def test_the_two_missing_documented_rows_and_the_recommended_row_exist() -> None:
    # 8.93.0 (owner Q5 A+B): the two documented Command Code fallback session
    # headers that had no row yet, and the neutral recommended Both preset.
    x_claude = ROWS_BY_ID["x_claude_code_session"]
    assert x_claude.session_header == "x-claude-code-session-id"
    assert x_claude.header_name is None
    assert x_claude.body_key is None
    assert x_claude.support == AFFINITY_PRESET_SUPPORT_DOCUMENTED
    assert x_claude.mode is None
    assert x_claude.section == AFFINITY_PRESET_SECTION_SESSION
    assert "Preserve incoming" in x_claude.note
    assert "Claude Code session identity" in x_claude.note

    agent = ROWS_BY_ID["agent_session"]
    assert agent.session_header == "agent-session-id"
    assert agent.header_name is None
    assert agent.body_key is None
    assert agent.support == AFFINITY_PRESET_SUPPORT_DOCUMENTED
    assert agent.mode is None
    assert agent.section == AFFINITY_PRESET_SECTION_SESSION

    recommended = ROWS_BY_ID["recommended_both"]
    assert recommended.mode == "both"
    assert recommended.header_name == "x-affinity"
    assert recommended.body_key == "prompt_cache_key"
    assert recommended.session_header is None
    assert recommended.section == AFFINITY_PRESET_SECTION_CACHE
    assert recommended.support == AFFINITY_PRESET_SUPPORT_OBSERVED
    assert "recommended" in recommended.label.lower()


def test_every_documented_session_header_is_a_preset_row() -> None:
    # 2026-12-21 Q5 A: all eight documented session headers are presets
    # (compared case-insensitively: CommandCode-Session-Id is capitalised).
    session_rows = {
        preset.session_header.lower()
        for preset in AFFINITY_PRESETS
        if preset.session_header is not None
    }
    assert session_rows == set(DOCUMENTED_SESSION_HEADER_NAMES)


def test_the_command_code_fallback_rows_are_documented_for_command_code_only() -> None:
    # 8.93.0 (owner Q5 B): consistent tiers -- the Command Code documented
    # fallback session headers carry `documented` and say for whom.
    fallback_ids = (
        "generic_session",
        "session_affinity",
        "codex_session",
        "session_id_underscore",
        "deepseek_harness",
        "x_claude_code_session",
        "agent_session",
    )
    for preset_id in fallback_ids:
        row = ROWS_BY_ID[preset_id]
        assert row.support == AFFINITY_PRESET_SUPPORT_DOCUMENTED, preset_id
        assert "documented for command code only" in row.note.lower(), preset_id
        assert row.section == AFFINITY_PRESET_SECTION_SESSION, preset_id


def test_every_row_has_its_mode_and_section() -> None:
    # 8.93.0: `mode` and `section` on every row -- the table is complete and
    # each cache row carries one of the three non-off modes while each session
    # row leaves the mode alone (None).
    assert AFFINITY_PRESET_SECTIONS == ("cache", "session")
    assert set(EXPECTED_MODE_SECTION) == set(ROWS_BY_ID)
    for preset_id, (mode, section) in EXPECTED_MODE_SECTION.items():
        row = ROWS_BY_ID[preset_id]
        assert row.mode == mode, preset_id
        assert row.section == section, preset_id
        assert row.section in AFFINITY_PRESET_SECTIONS
        if row.section == AFFINITY_PRESET_SECTION_CACHE:
            assert row.mode in ("body", "header", "both")
            assert row.mode in AFFINITY_POLICY_MODES
            assert row.header_name or row.body_key
            assert row.session_header is None, preset_id
        else:
            assert row.mode is None
            assert row.session_header is not None
            assert row.header_name is None and row.body_key is None, preset_id


# ------------------------------------------------------- the validators ----


@pytest.mark.parametrize("preset", AFFINITY_PRESETS, ids=lambda p: p.id)
def test_every_row_name_passes_the_shared_validators(preset: AffinityPreset) -> None:
    assert preset.label.strip()
    assert preset.note.strip()
    assert preset.id and preset.id == preset.id.strip().lower()
    assert preset.header_name or preset.body_key or preset.session_header
    if preset.header_name is not None:
        assert (
            header_name_problem(preset.header_name, field=AFFINITY_FIELD_HEADER) is None
        )
    if preset.body_key is not None:
        assert body_key_problem(preset.body_key) is None
    if preset.session_header is not None:
        assert (
            header_name_problem(preset.session_header, field=AFFINITY_FIELD_SESSION)
            is None
        )
    # The whole row, as the card would submit it, passes the strict path too.
    policy = normalize_affinity_policy(
        "groq",
        mode="both",
        header_name=preset.header_name,
        body_key=preset.body_key,
        session_header=preset.session_header,
    )
    assert policy.header_name == (preset.header_name or AFFINITY_DEFAULT_HEADER_NAME)
    assert policy.body_key == (preset.body_key or AFFINITY_DEFAULT_BODY_KEY)
    assert policy.session_header == preset.session_header


def test_commandcode_session_header_is_owned_and_never_a_generic_header() -> None:
    row = ROWS_BY_ID["commandcode"]
    assert row.session_header == "CommandCode-Session-Id"
    # Allowed as a session header (its documented role)...
    assert (
        header_name_problem("CommandCode-Session-Id", field=AFFINITY_FIELD_SESSION)
        is None
    )
    # ...refused as a generic affinity header, on every provider.
    assert (
        header_name_problem("CommandCode-Session-Id", field=AFFINITY_FIELD_HEADER)
        is not None
    )
    with pytest.raises(ValueError):
        normalize_affinity_policy(
            "groq", mode="header", header_name="CommandCode-Session-Id"
        )
    # And Command Code's own card keeps its session header owned by its own
    # setting: the generic session header is refused there.
    with pytest.raises(ValueError):
        normalize_affinity_policy("commandcode", session_header="x-session-id")


# ---------------------------------------------------------- evidence tiers --


def test_support_labels_are_the_three_evidence_tiers_and_cover_every_row() -> None:
    assert AFFINITY_PRESET_SUPPORTS == (
        "documented",
        "observed",
        "unverified",
    )
    for tier in AFFINITY_PRESET_SUPPORTS:
        assert AFFINITY_PRESET_SUPPORT_LABELS[tier]
    for preset in AFFINITY_PRESETS:
        assert preset.support in AFFINITY_PRESET_SUPPORTS
        assert preset.note and len(preset.note) > 20
    for preset_id, tier in EXPECTED_SUPPORT.items():
        assert ROWS_BY_ID[preset_id].support == tier
    labels = affinity_preset_support_labels()
    assert labels == AFFINITY_PRESET_SUPPORT_LABELS
    # The copy is a copy: mutating it cannot change the table.
    labels["documented"] = "changed"
    assert AFFINITY_PRESET_SUPPORT_LABELS["documented"] == "Documented"


# ------------------------------------------------------------- API echo ----


def test_the_echo_is_plain_data_with_exactly_the_nine_fields() -> None:
    payload = affinity_presets_payload()
    assert len(payload) == len(AFFINITY_PRESETS)
    assert payload == [preset.as_payload() for preset in AFFINITY_PRESETS]
    for entry, preset in zip(payload, AFFINITY_PRESETS, strict=True):
        assert set(entry) == ECHO_KEYS
        assert entry["id"] == preset.id
        assert entry["label"] == preset.label
        assert entry["mode"] == preset.mode
        assert entry["section"] == preset.section
        assert entry["header_name"] == preset.header_name
        assert entry["body_key"] == preset.body_key
        assert entry["session_header"] == preset.session_header
        assert entry["support"] == preset.support
        assert entry["note"] == preset.note
        assert isinstance(entry["note"], str) and entry["note"]


def test_the_echo_is_pure_data_a_fresh_copy_on_every_call() -> None:
    first = affinity_presets_payload()
    first[0]["label"] = "mutated"
    first.append({"id": "injected"})
    second = affinity_presets_payload()
    assert second != first
    assert second == [preset.as_payload() for preset in AFFINITY_PRESETS]
    assert all(entry["id"] != "injected" for entry in second)


def test_reading_the_presets_changes_no_policy_and_no_store(tmp_path: Path) -> None:
    document = tmp_path / "cache_affinity.json"
    affinity_presets_payload()
    assert not document.exists()
    assert load_affinity_policies(document) == {}
    assert effective_affinity_policy("groq", policies={}) is None
    assert effective_affinity_policy("commandcode", policies={}) is None


# -------------------------------------------------------------- is data ----


def test_the_module_is_data_with_no_branching_and_no_model_names() -> None:
    source = PRESET_MODULE.read_text(encoding="utf-8")
    tree = ast.parse(source)
    banned_nodes = (ast.If, ast.IfExp, ast.Match)
    found = [
        type(node).__name__ for node in ast.walk(tree) if isinstance(node, banned_nodes)
    ]
    assert found == [], f"preset data must not branch: {found}"

    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None
            imported.add(node.module)
    assert imported <= {
        "dataclasses",
        "typing",
        "my_claude_code.config.affinity_policy",
    }, imported
    assert not any(module.startswith("my_claude_code.providers") for module in imported)

    lowered = source.lower()
    # No model ids in the data. The vendor's documented header names are not
    # model names, even when a fragment looks like one: strip
    # ``x-claude-code-session-id`` (8.93.0) before the scan, as
    # ``x-deepseek-harness-session-id`` never matched a fragment.
    scanned = lowered.replace("x-claude-code-session-id", "")
    for model_fragment in ("gpt-", "claude-", "llama", "gemini-", "kimi"):
        assert model_fragment not in scanned, model_fragment

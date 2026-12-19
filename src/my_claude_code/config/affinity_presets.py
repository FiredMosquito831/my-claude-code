"""Cache-affinity / session preset rows: inert data that prefills fields (8.90.0, PR-2).

The owner's 2026-12-19 decisions (Q2, Q3) ask for presets that **prefill only**:
choosing one fills the form fields it names and nothing else. A preset never
activates a policy, never sets a mode, never saves, and never overwrites a
saved choice -- the operator still presses Save, and what is stored is the
explicit values the card shows. No request-path module reads this table, so it
has zero wire effect until a policy is saved (IV.7).

Each row is data, keyed by its own stable ``id`` (IV.6 -- no provider
branching, no model names):

* ``header_name`` / ``body_key`` / ``session_header`` -- the form fields the
  preset fills; ``None`` means "not defined by this preset" and the field is
  left exactly as the operator had it;
* ``support`` -- the evidence tier the card shows beside the note:

  - ``documented``: a vendor's own public documentation names the field;
  - ``observed``: seen on a real client's wire, not documented by the vendor;
  - ``unverified``: a generic name nobody documents for this use;

* ``note`` -- one plain sentence (or two) saying what is documented, what is
  only observed or unverified, and any caveat.

Rows cover the fields an operator asked for: Command Code's documented
``CommandCode-Session-Id`` session header and the vendor's documented fallback
session headers, Mistral's shipped ``x-affinity`` + ``prompt_cache_key`` pair,
OpenAI's documented ``prompt_cache_key`` body field for OpenAI-compatible
hosts, the generic session-header names, and the observed ``x-affinity``
cache-affinity header. ``provider-session-id`` is deliberately NOT a row: no
provider documents that name, and free text remains the escape hatch.

Leaf module: imports no first-party package outside ``config`` (only the
validator's default names from ``config.affinity_policy``), and does no
branching of its own.
"""

from dataclasses import dataclass
from typing import Any

from my_claude_code.config.affinity_policy import (
    AFFINITY_DEFAULT_BODY_KEY,
    AFFINITY_DEFAULT_HEADER_NAME,
)

#: The three evidence tiers a preset row can carry.
AFFINITY_PRESET_SUPPORT_DOCUMENTED = "documented"
AFFINITY_PRESET_SUPPORT_OBSERVED = "observed"
AFFINITY_PRESET_SUPPORT_UNVERIFIED = "unverified"
AFFINITY_PRESET_SUPPORTS: tuple[str, ...] = (
    AFFINITY_PRESET_SUPPORT_DOCUMENTED,
    AFFINITY_PRESET_SUPPORT_OBSERVED,
    AFFINITY_PRESET_SUPPORT_UNVERIFIED,
)

#: What each evidence tier is called on the card (IV.16: an unverified support
#: is not an unsupported one, and an observed-wire field is not a documented
#: guarantee).
AFFINITY_PRESET_SUPPORT_LABELS: dict[str, str] = {
    AFFINITY_PRESET_SUPPORT_DOCUMENTED: "Documented",
    AFFINITY_PRESET_SUPPORT_OBSERVED: "Observed on the wire",
    AFFINITY_PRESET_SUPPORT_UNVERIFIED: "Unverified",
}


@dataclass(frozen=True, slots=True)
class AffinityPreset:
    """One preset row: what it fills, how sure the evidence is, and why.

    Every fillable field is ``str | None``; ``None`` means the preset does not
    define that field, so selecting it leaves the form's value untouched.
    """

    id: str
    label: str
    header_name: str | None
    body_key: str | None
    session_header: str | None
    support: str
    note: str

    def as_payload(self) -> dict[str, Any]:
        """The plain JSON object the admin API echoes for this row."""
        return {
            "id": self.id,
            "label": self.label,
            "header_name": self.header_name,
            "body_key": self.body_key,
            "session_header": self.session_header,
            "support": self.support,
            "note": self.note,
        }


#: The preset rows, in the order the selector lists them.
AFFINITY_PRESETS: tuple[AffinityPreset, ...] = (
    AffinityPreset(
        id="commandcode",
        label="Command Code session (CommandCode-Session-Id)",
        header_name=None,
        body_key=None,
        session_header="CommandCode-Session-Id",
        support=AFFINITY_PRESET_SUPPORT_DOCUMENTED,
        note=(
            "Command Code's Provider API documents this session header on "
            "/v1/chat/completions, /v1/responses and /v1/messages: 1-256 "
            "printable ASCII characters, one stable value per conversation, "
            "required for GOAT/Pro/Max from 2026-12-23 00:00 UTC (HTTP 400 "
            "session_id_required when missing, not charged). MCC's Command "
            "Code card already sends it by default (COMMANDCODE_SESSION_IDENTITY)."
        ),
    ),
    AffinityPreset(
        id="mistral",
        label="Mistral (x-affinity + prompt_cache_key)",
        header_name=AFFINITY_DEFAULT_HEADER_NAME,
        body_key=AFFINITY_DEFAULT_BODY_KEY,
        session_header=None,
        support=AFFINITY_PRESET_SUPPORT_OBSERVED,
        note=(
            "prompt_cache_key is documented by Mistral; x-affinity is observed "
            "on the Mistral Vibe CLI wire and is not a documented routing "
            "guarantee. The Mistral cards' own MISTRAL_PROMPT_CACHE_AFFINITY "
            "setting is protected and this preset never changes it."
        ),
    ),
    AffinityPreset(
        id="openai_compatible",
        label="OpenAI-compatible (prompt_cache_key)",
        header_name=None,
        body_key=AFFINITY_DEFAULT_BODY_KEY,
        session_header=None,
        support=AFFINITY_PRESET_SUPPORT_DOCUMENTED,
        note=(
            "prompt_cache_key is documented by OpenAI for Chat Completions and "
            "Responses. Other OpenAI-compatible gateways vary: some honour it "
            "and some ignore or reject an unknown body field."
        ),
    ),
    AffinityPreset(
        id="generic_session",
        label="Generic session header (x-session-id)",
        header_name=None,
        body_key=None,
        session_header="x-session-id",
        support=AFFINITY_PRESET_SUPPORT_UNVERIFIED,
        note=(
            "A generic session-header guess, not documented as a cache-affinity "
            "or session control by any vendor. It is one of the fallback "
            "session headers the Command Code Provider API recognises."
        ),
    ),
    AffinityPreset(
        id="session_affinity",
        label="Generic session affinity (x-session-affinity)",
        header_name=None,
        body_key=None,
        session_header="x-session-affinity",
        support=AFFINITY_PRESET_SUPPORT_UNVERIFIED,
        note=(
            "A generic session-header guess, not documented as a cache-affinity "
            "control by any vendor; MCC lists it among inbound session headers "
            "and the Command Code Provider API recognises it as a fallback "
            "session header."
        ),
    ),
    AffinityPreset(
        id="codex_session",
        label="Codex session header (session-id)",
        header_name=None,
        body_key=None,
        session_header="session-id",
        support=AFFINITY_PRESET_SUPPORT_UNVERIFIED,
        note=(
            "The Codex CLI's session header and one of the Command Code "
            "Provider API's recognised fallback session headers; generic "
            "support elsewhere is unverified. MCC sends its own conversation "
            "digest in the header, never a client value."
        ),
    ),
    AffinityPreset(
        id="generic_cache",
        label="Generic cache affinity header (x-affinity)",
        header_name=AFFINITY_DEFAULT_HEADER_NAME,
        body_key=None,
        session_header=None,
        support=AFFINITY_PRESET_SUPPORT_OBSERVED,
        note=(
            "x-affinity is observed on the Mistral Vibe CLI wire as a "
            "cache-affinity header and is MCC's default affinity header name; "
            "no vendor documents it as a routing guarantee."
        ),
    ),
    AffinityPreset(
        id="session_id_underscore",
        label="Command Code fallback session header (session_id)",
        header_name=None,
        body_key=None,
        session_header="session_id",
        support=AFFINITY_PRESET_SUPPORT_DOCUMENTED,
        note=(
            "One of the fallback session headers the Command Code Provider API "
            "documents (used by Codex CLI before 0.131); documented for "
            "Command Code only."
        ),
    ),
    AffinityPreset(
        id="deepseek_harness",
        label="Command Code fallback session header (x-deepseek-harness-session-id)",
        header_name=None,
        body_key=None,
        session_header="x-deepseek-harness-session-id",
        support=AFFINITY_PRESET_SUPPORT_DOCUMENTED,
        note=(
            "One of the fallback session headers the Command Code Provider API "
            "documents; documented for Command Code only."
        ),
    ),
)

#: Row lookup by preset id (lower-case, as the selector submits it).
AFFINITY_PRESETS_BY_ID: dict[str, AffinityPreset] = {
    preset.id: preset for preset in AFFINITY_PRESETS
}


def affinity_presets_payload() -> list[dict[str, Any]]:
    """The presets as plain JSON data for the admin API's one echo.

    A fresh list of fresh dicts on every call: callers may keep or mutate it
    without touching the table above.
    """
    return [preset.as_payload() for preset in AFFINITY_PRESETS]


def affinity_preset_support_labels() -> dict[str, str]:
    """The card's wording for each evidence tier (a copy of the table)."""
    return dict(AFFINITY_PRESET_SUPPORT_LABELS)


__all__ = [
    "AFFINITY_PRESETS",
    "AFFINITY_PRESETS_BY_ID",
    "AFFINITY_PRESET_SUPPORTS",
    "AFFINITY_PRESET_SUPPORT_DOCUMENTED",
    "AFFINITY_PRESET_SUPPORT_LABELS",
    "AFFINITY_PRESET_SUPPORT_OBSERVED",
    "AFFINITY_PRESET_SUPPORT_UNVERIFIED",
    "AffinityPreset",
    "affinity_preset_support_labels",
    "affinity_presets_payload",
]

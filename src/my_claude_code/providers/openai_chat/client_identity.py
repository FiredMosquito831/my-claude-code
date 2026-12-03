"""The client identity one profile puts on every outbound request.

Most hosts do not care who is calling: a bearer token is the whole of the
claim, and the twenty-odd profiles in :mod:`.profiles` declare nothing here.
A few do care, and OpenCode Zen is the first of them this proxy has met -- its
free tier reads a set of identity headers its own client sends and gives a
smaller daily allowance to requests that arrive without them, while its Go
endpoint requires the conversation header outright.

The shape below is deliberately *declarative* rather than a branch. A profile
either declares a :class:`ClientIdentity` or it does not, and
:func:`~my_claude_code.providers.openai_chat.create_openai_chat_provider` reads
the declaration; nothing in the construction path names a provider or a model.
That rule is what keeps this file from becoming the place every host's quirk
accumulates -- the same rule that keeps the reasoning dialects honest.

Two lifetimes, because the values have two lifetimes:

* the **constant** half (which program, which version, which project) is the
  same for every request this provider will ever make, so it is built once and
  handed to the SDK as ``default_headers``;
* the **per-request** half (which conversation, which call) changes, so it
  rides on ``extra_headers`` of the create call.

Both halves are produced by the *same* declaration, in one order, so the
identity cannot drift into two disagreeing halves. The constant half also
carries a fallback value for the per-request names, which is what a request
made outside any client request -- model discovery, a token count -- sends:
those calls have no conversation, and a header that is present with a stable
value is closer to the identified client than a header that vanishes.
"""

import hashlib
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

#: The alphabet OpenCode's own id generator uses for the random tail of an id.
BASE62_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

#: Length of the random tail on an OpenCode-shaped identifier.
ID_SUFFIX_CHARS = 14

#: Length of the time-ordered hexadecimal head of an OpenCode-shaped identifier.
ID_TIME_CHARS = 12

#: Bound on the text taken into a derived conversation key. A conversation is
#: identified by how it *starts*, and the opening of a system prompt plus the
#: opening of the first user turn is both stable across turns and far more than
#: enough to separate two conversations. Bounding it also keeps the cost of the
#: derivation flat as a conversation grows.
MAX_CONVERSATION_KEY_CHARS = 4_096

#: How many conversations' session ids one process remembers. Past it the
#: conversation least recently seen is forgotten, and mints a new id if it
#: comes back.
MAX_REMEMBERED_SESSIONS = 4_096

#: The time head is the low 48 bits of the client's descending clock.
_TIME_HEAD_MASK = (1 << (4 * ID_TIME_CHARS)) - 1

_session_ids: OrderedDict[tuple[str, bytes], str] = OrderedDict()
_session_ids_lock = threading.Lock()
#: Guarded by ``_session_ids_lock``: the millisecond of the last mint and how
#: many ids were minted in it.
_last_mint_ms = 0
_mint_counter = 0


def _base62(value: int, length: int) -> str:
    """Render ``value`` in base 62, left-padded to ``length`` characters."""
    digits: list[str] = []
    remaining = value
    for _ in range(length):
        remaining, index = divmod(remaining, 62)
        digits.append(BASE62_ALPHABET[index])
    return "".join(reversed(digits))


def _random_suffix() -> str:
    """A fresh random base62 tail, the way the identified client mints one."""
    return _base62(int.from_bytes(os.urandom(16), "big"), ID_SUFFIX_CHARS)


def _descending_time_head() -> str:
    """The twelve-hex head the identified client stamps on a new session id.

    The low 48 bits of ``~(milliseconds * 0x1000 + counter)``, where the
    counter restarts at one each millisecond: a clock that counts *down*, so
    a later session sorts first. Being a clock, it can be read back, and the
    host does read it.
    """
    global _last_mint_ms, _mint_counter
    now_ms = int(time.time() * 1000)
    if now_ms != _last_mint_ms:
        _last_mint_ms = now_ms
        _mint_counter = 0
    _mint_counter += 1
    return f"{~(now_ms * 0x1000 + _mint_counter) & _TIME_HEAD_MASK:012x}"


def derived_session_id(conversation_key: str, *, prefix: str = "ses") -> str:
    """The identifier for one conversation, in the identified client's shape.

    The client this proxy identifies as mints a session id as ``ses_``, a
    twelve-hex head that is its clock counting down (see
    :func:`_descending_time_head`) and a fourteen-character random tail. A
    proxy has no conversations of its own, so it mints that id the first time
    this process sees a conversation and remembers it: the same conversation
    carries the same id on every turn for the life of the process (a restart
    mints a new one), and two conversations carry different ids.

    Until 7.92.1 the id was a digest of the conversation forced to begin
    ``ses_f``, read off a sample in which every real id did. That ``f`` was
    the clock, not the shape: the real head's first digit has been ``e`` since
    2026-10-03 04:22 UTC, and OpenCode Zen reads the head as a creation time.
    From 2026-10-13 its free tier refused every digest id, all of which read
    as weeks old, with ``403 FreeTierError``.
    """
    # Remembered by digest: the map holds 32 bytes per conversation however
    # long the text that names it.
    key = (prefix, hashlib.sha256(conversation_key.encode("utf-8")).digest())
    with _session_ids_lock:
        known = _session_ids.get(key)
        if known is not None:
            _session_ids.move_to_end(key)
            return known
        minted = f"{prefix}_{_descending_time_head()}{_random_suffix()}"
        _session_ids[key] = minted
        while len(_session_ids) > MAX_REMEMBERED_SESSIONS:
            _session_ids.popitem(last=False)
        return minted


def new_message_id(*, prefix: str = "msg") -> str:
    """A fresh per-call identifier, in the identified client's ascending shape.

    Message ids count *up* -- the head is the wall clock in milliseconds --
    and unlike the session id, which is minted once per conversation, this
    one is minted on every call: it really is a new thing at a new time.
    """
    head = f"{int(time.time() * 1000) & 0xFFFFFFFFFFFF:012x}"
    return f"{prefix}_{head}{_random_suffix()}"


def _text_of(content: object) -> str:
    """Flatten one message's content to text, whatever shape it arrived in."""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def conversation_key_from_messages(messages: object) -> str:
    """Derive a conversation's identity from how it opens.

    Used only when the inbound client supplied no conversation id of its own.
    The system prompt and the first user turn are the two things that do not
    change as a conversation grows, which is exactly the property the header
    needs: the host uses it for provider stickiness and prompt caching, and an
    id that changed every turn would be worse than no id at all.
    """
    if not isinstance(messages, Sequence) or isinstance(messages, str | bytes):
        return ""
    system_text = ""
    first_user_text = ""
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        role = message.get("role")
        if role == "system" and not system_text:
            system_text = _text_of(message.get("content"))
        elif role == "user" and not first_user_text:
            first_user_text = _text_of(message.get("content"))
        if system_text and first_user_text:
            break
    combined = f"{system_text}\x00{first_user_text}"
    return combined[:MAX_CONVERSATION_KEY_CHARS]


@dataclass(frozen=True, slots=True)
class ClientIdentity:
    """One profile's outbound identity, declared once and built twice.

    ``constant`` names the headers whose values never change for the life of a
    provider and produces them; ``session_header`` and ``request_header`` name
    the two that vary and are filled per request. ``order`` is the sequence the
    identified client emits them in, and every header set this class builds is
    emitted in it, so the two halves cannot disagree about shape.
    """

    #: Header names in the order the identified client sends them.
    order: tuple[str, ...]
    #: Produces the never-changing half. Called per construction, and again by
    #: the per-request path, so an operator's choice can follow a config apply.
    constant: Callable[[], Mapping[str, str]]
    #: The header carrying the conversation id, or ``None``.
    session_header: str | None = None
    #: Further headers the identified client fills with the *same* conversation
    #: id, under another name. Each carries exactly the value
    #: ``session_header`` carries on that request -- one id, never a second
    #: one minted beside it. Empty, the default, sends ``session_header`` alone.
    session_mirror_headers: tuple[str, ...] = ()
    #: The exact shape of a conversation id the identified client mints itself,
    #: or ``None``. When the inbound client *is* that client and names its
    #: conversation with an id of this shape, the id is sent on verbatim instead
    #: of a derived one: the host then sees the session its own client opened.
    #: Matched whole; anything else -- another client's id, a truncated or
    #: padded one -- is derived exactly as before.
    inbound_session_pattern: re.Pattern[str] | None = None
    #: The header carrying the per-call id, or ``None``.
    request_header: str | None = None
    #: The header a probe deliberately leaves off, to ask whether this host
    #: acts on the identity at all. ``None`` -- the default -- means the
    #: question cannot be asked of this host and no probe traffic is spent
    #: trying.
    #:
    #: It names the header the host was *measured* refusing without, not
    #: the one that looks most like an identity. Those turned out to be
    #: different headers: on 2026-09-10 OpenCode Zen answered a request
    #: carrying a deliberately invalid ``x-opencode-client`` with 200 and a
    #: request carrying no ``x-opencode-session`` with 400. A probe aimed
    #: at the first would have recorded *no difference observed* on a host
    #: that was refusing us outright.
    probe_omit_header: str | None = None
    #: What a call made outside any client request uses as its conversation
    #: key. Not a conversation -- a name for "no conversation" -- and stated as
    #: such rather than left to look like one.
    context_free_key: str = "mcc:no-conversation"
    #: How one conversation's id is minted. ``None`` -- every identity but
    #: Mistral Vibe's -- mints the OpenCode-shaped ``ses_<clock><tail>`` id
    #: through :func:`derived_session_id`. A host whose own client mints a
    #: different shape declares its own factory here, so the shape is a
    #: property of the declaration rather than a branch in this file.
    session_factory: Callable[[str], str] | None = None
    #: The body half of the same claim, when a host reads one there. ``None``
    #: -- every identity but Mistral Vibe's -- adds no body field, which is
    #: what every release before 8.85.0 sent. The callable receives the body
    #: the provider built and attaches whatever this program puts in it; it is
    #: called only by a door that declares it, so a header claim is never
    #: stretched onto a body it was not measured on.
    body_claim: Callable[[dict[str, Any]], None] | None = None
    #: Whether this identity is presented at all, read per request. ``None``
    #: -- every identity but Mistral Vibe's -- is always on, which is what
    #: every release before it sent. A host whose claim is an operator's
    #: opt-in reads the operator's answer here, so the answer can follow a
    #: dashboard save on the very next request instead of waiting for a
    #: provider rebuild; a disabled identity sends no header and no default.
    enabled: Callable[[], bool] | None = None

    def is_enabled(self) -> bool:
        """Whether the operator wants this identity presented right now."""
        return True if self.enabled is None else bool(self.enabled())

    def _ordered(self, values: Mapping[str, str]) -> dict[str, str]:
        """Return ``values`` in this identity's declared header order."""
        ordered = {name: values[name] for name in self.order if name in values}
        # A value produced for a name the order does not mention is a bug in
        # the declaration, not something to drop silently.
        for name, value in values.items():
            if name not in ordered:
                ordered[name] = value
        return ordered

    def headers_for(
        self, conversation_key: str, *, inbound_sessions: Sequence[str | None] = ()
    ) -> dict[str, str]:
        """The whole identity, for one conversation and one call.

        Built as one thing rather than two halves stitched together at the
        call site: the constant half is re-read every time, so an operator
        who changes which identity MCC presents sees it on the next request
        rather than on the next provider rebuild.

        ``inbound_sessions`` are conversation ids the inbound client itself
        sent, in preference order; see :meth:`passthrough_session`.
        """
        if not self.is_enabled():
            return {}
        values = dict(self.constant())
        values.update(
            self.request_headers(conversation_key, inbound_sessions=inbound_sessions)
        )
        return self._ordered(values)

    def default_headers(self) -> dict[str, str]:
        """The set as it stands with no request in flight.

        Handed to the SDK once, which is what fixes the order every later
        request is emitted in: replacing a header the client already knows
        keeps its position, while a new name is appended. It is also what a
        call made outside any client request -- model discovery, a token
        count -- actually sends.
        """
        return self.headers_for(self.context_free_key)

    def request_headers(
        self, conversation_key: str, *, inbound_sessions: Sequence[str | None] = ()
    ) -> dict[str, str]:
        """The half that varies, for one conversation and one call."""
        if not self.is_enabled():
            return {}
        values: dict[str, str] = {}
        if self.session_header is not None:
            mint = self.session_factory or derived_session_id
            session = self.passthrough_session(inbound_sessions) or mint(
                conversation_key or self.context_free_key
            )
            values[self.session_header] = session
            for name in self.session_mirror_headers:
                values[name] = session
        if self.request_header is not None:
            values[self.request_header] = new_message_id()
        return self._ordered(values)

    def passthrough_session(self, inbound_sessions: Sequence[str | None]) -> str | None:
        """The first inbound id in the identified client's own shape, or ``None``.

        ``None`` for an identity that declares no shape, so every other host
        derives its id exactly as it always has. A candidate is trusted only
        when it matches the declared shape *whole*.
        """
        pattern = self.inbound_session_pattern
        if pattern is None:
            return None
        for candidate in inbound_sessions:
            if isinstance(candidate, str) and pattern.fullmatch(candidate):
                return candidate
        return None

    def session_header_names(self) -> tuple[str, ...]:
        """Every header that carries the conversation id, the primary first."""
        if self.session_header is None:
            return ()
        return (self.session_header, *self.session_mirror_headers)

    def header_names(self) -> tuple[str, ...]:
        """Every header name this identity can put on the wire."""
        return self.order


def identity_headers_for_body(
    identity: ClientIdentity | None,
    body: Mapping[str, Any],
    conversation_id: str | None,
    *,
    inbound_sessions: Sequence[str | None] = (),
) -> dict[str, str]:
    """The per-request half for one outbound body, or an empty mapping.

    ``conversation_id`` is what the inbound client called this conversation,
    when it named one. ``inbound_sessions`` are the ids an inbound client of
    the identified program sent for it (empty for every other client); one in
    the declared shape is sent on as it came, and otherwise the id is derived
    as before. Nothing here reads the model, the provider or the credential:
    the only inputs are the declaration and the conversation.
    """
    if identity is None:
        return {}
    key = conversation_id or conversation_key_from_messages(body.get("messages"))
    return identity.headers_for(key, inbound_sessions=inbound_sessions)


__all__ = [
    "BASE62_ALPHABET",
    "ID_SUFFIX_CHARS",
    "ID_TIME_CHARS",
    "MAX_CONVERSATION_KEY_CHARS",
    "MAX_REMEMBERED_SESSIONS",
    "ClientIdentity",
    "conversation_key_from_messages",
    "derived_session_id",
    "identity_headers_for_body",
    "new_message_id",
]

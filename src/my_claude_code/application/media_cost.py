"""What one media request cost, from the same ladder a chat request walks.

``application.cost`` prices tokens. A media answer is also measured in the
units its sources publish prices in -- images, seconds, characters -- so this
module carries those beside the token counters and walks the same rungs in the
same order: the host's own figure, then models.dev, then LiteLLM when the
operator turned it on, then the cross-provider vote, then nothing.

The rules are chat's, unchanged (7.69.0):

* **No price lives here.** Every rate arrives on a :class:`MediaRateCard` that
  a fetcher built from a cached, revalidated source with provenance.
* **Units are the source's own.** A per-image rate multiplies an image count, a
  per-second rate multiplies seconds, a per-character rate multiplies
  characters, a per-token rate multiplies tokens. Nothing is converted into
  another unit: seconds are never turned into tokens, and a per-second rate is
  never turned into a per-minute one.
* **Each unit rate is read only for the operation it measures.** A
  transcription is priced by the seconds of audio it heard; a transcript has no
  seconds, so an entry's *output* per-second rate never applies to one. Speech
  is priced by the characters it was asked to speak, else by the seconds of
  audio it produced; a video by the seconds of video it produced; an image
  request by the images it returned.
* **Unknown is NULL, never $0.** A rung that computes zero has not priced
  anything -- "listed free" is not a source -- and the walk moves on. What no
  rung prices is stored as ``unpriced`` with no amount.
* **One rung prices a request whole.** A card is never patched with another
  card's rate.
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from my_claude_code.application.cost import (
    MODE_AUTO,
    MODE_COMPUTED_ONLY,
    MODE_REPORTED_ONLY,
    SOURCE_CROSS_PROVIDER,
    SOURCE_MODELS_DEV,
    SOURCE_PROVIDER,
    SOURCE_UNPRICED,
    CostResult,
    RateCard,
    TokenUsage,
    compute_from_rates,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_IMAGE_VARIATION,
    MEDIA_OPERATION_MUSIC_GENERATE,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_SFX_GENERATE,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_TRANSLATE,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_EDIT,
)
from my_claude_code.core.model_ids import ResolutionTier

_IMAGE_OPERATIONS = frozenset(
    {
        MEDIA_OPERATION_IMAGE_GENERATE,
        MEDIA_OPERATION_IMAGE_EDIT,
        MEDIA_OPERATION_IMAGE_VARIATION,
    }
)
_TRANSCRIPT_OPERATIONS = frozenset(
    {MEDIA_OPERATION_TRANSCRIBE, MEDIA_OPERATION_TRANSLATE}
)
_VIDEO_OPERATIONS = frozenset(
    {MEDIA_OPERATION_VIDEO_CREATE, MEDIA_OPERATION_VIDEO_EDIT}
)
_AUDIO_GEN_OPERATIONS = frozenset(
    {MEDIA_OPERATION_MUSIC_GENERATE, MEDIA_OPERATION_SFX_GENERATE}
)

#: Strict canonical tier matchers -- never guess, interpolate or convert tiers.
_VIDEO_TIER_RE = re.compile(r"^(\d+(?:p|k))$", re.IGNORECASE)
_IMAGE_TIER_RE = re.compile(r"^(\d+(?:\.\d+)?k|\d+)$", re.IGNORECASE)

#: Where a host's usage block itemises audio/image tokens, in the spellings the
#: OpenAI answers use (a transcription says ``input_token_details``, an image
#: answer ``input_tokens_details``, a chat-shaped one ``prompt_tokens_details``).
_INPUT_DETAIL_KEYS = (
    "input_token_details",
    "input_tokens_details",
    "prompt_tokens_details",
)
_OUTPUT_DETAIL_KEYS = (
    "output_token_details",
    "output_tokens_details",
    "completion_tokens_details",
)
_AUDIO_TOKENS_KEY = "audio_tokens"
_IMAGE_TOKENS_KEY = "image_tokens"


def normalize_video_resolution_tier(value: Any) -> str | None:
    """Normalize an exact video resolution tier (e.g. ``'720P'`` -> ``'720p'``).

    Returns ``None`` for anything that is not an explicit ``<N>p`` or ``<N>k``
    token -- never guesses or converts dimensions like ``'1280x720'``.
    """
    if not isinstance(value, str):
        return None
    cleaned = value.strip().lower()
    return cleaned if _VIDEO_TIER_RE.match(cleaned) else None


def normalize_image_tier(value: Any) -> str | None:
    """Normalize an exact image tier (e.g. ``'2k'`` -> ``'2K'``, ``'1024'`` -> ``'1024'``).

    Returns ``None`` for anything that is not an explicit ``<N>K`` or pixel
    tier token -- never guesses or converts dimensions like ``'1024x1024'``.
    """
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not _IMAGE_TIER_RE.match(cleaned):
        return None
    return cleaned[:-1] + "K" if cleaned[-1] in {"k", "K"} else cleaned


def _positive(value: Any) -> float | None:
    """Finite strictly-positive float (never bool, 0, negative, NaN or inf)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        return None
    return number


def _has_positive_rate(mapping: Mapping[str, float] | None) -> bool:
    return bool(mapping) and any(_positive(v) is not None for v in mapping.values())


def _has_positive_nested_rate(
    mapping: Mapping[str, Mapping[str, float]] | None,
) -> bool:
    return bool(mapping) and any(
        _has_positive_rate(inner) for inner in mapping.values()
    )


@dataclass(frozen=True, slots=True)
class MediaUsage:
    """What one media request measured, in every unit a source may price.

    Each field is ``None`` when nothing measured it. The token counters are
    the host's own; ``input_audio_tokens`` / ``output_audio_tokens`` and
    ``input_image_tokens`` / ``output_image_tokens`` are the parts of them the
    host itemised as audio/image, never estimates.
    """

    operation: str
    tokens_in: int | None = None
    tokens_out: int | None = None
    input_audio_tokens: int | None = None
    output_audio_tokens: int | None = None
    images_out: int | None = None
    input_chars: int | None = None
    input_audio_seconds: float | None = None
    output_audio_seconds: float | None = None
    output_video_seconds: float | None = None
    pages: int | None = None
    images_in: int | None = None
    pixels_out: int | None = None
    resolution_tier: str | None = None
    video_clips_out: int | None = None
    output_chars: int | None = None
    requests: float | None = None
    input_image_tokens: int | None = None
    output_image_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class MediaRateCard:
    """One source's rates for one media model.

    ``tokens`` is the chat rate card (USD per single token, normalised by its
    fetcher). The audio/image-token rates are USD per single token and refine
    only the part a host itemised: a card without one prices those tokens at
    its own input/output rate, exactly as a card without a reasoning rate
    prices reasoning as output. The unit rates are USD per image, per input
    image, per pixel, per character, per page, per video/clip, per request, and
    per second -- as the source publishes them. Tiered mappings require an
    exact tier match and never fall back across tiers.
    """

    source: str
    tokens: RateCard | None = None
    input_audio_price: float | None = None
    output_audio_price: float | None = None
    per_image: float | None = None
    per_character: float | None = None
    per_input_second: float | None = None
    per_output_second: float | None = None
    tier_label: str | None = None
    per_page: float | None = None
    per_annotation_page: float | None = None
    per_input_image: float | None = None
    per_pixel: float | None = None
    per_output_character: float | None = None
    per_video: float | None = None
    per_video_clip: float | None = None
    per_input_video_second: float | None = None
    per_output_video_second: float | None = None
    per_input_audio_second: float | None = None
    per_request: float | None = None
    input_image_token_price: float | None = None
    output_image_token_price: float | None = None
    per_second_by_tier: Mapping[str, float] | None = None
    per_image_by_tier: Mapping[str, float] | None = None
    per_video_clip_by_tier: Mapping[str, Mapping[str, float]] | None = None

    @property
    def is_empty(self) -> bool:
        """Whether the card could price nothing at all."""
        if self.tokens is not None and not self.tokens.is_empty:
            return False
        if any(
            _positive(rate) is not None
            for rate in (
                self.input_audio_price,
                self.output_audio_price,
                self.input_image_token_price,
                self.output_image_token_price,
                self.per_image,
                self.per_character,
                self.per_input_second,
                self.per_output_second,
                self.per_page,
                self.per_input_image,
                self.per_pixel,
                self.per_output_character,
                self.per_video,
                self.per_video_clip,
                self.per_input_video_second,
                self.per_output_video_second,
                self.per_input_audio_second,
                self.per_request,
            )
        ):
            return False
        return not (
            _has_positive_rate(self.per_second_by_tier)
            or _has_positive_rate(self.per_image_by_tier)
            or _has_positive_nested_rate(self.per_video_clip_by_tier)
        )


def _count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _detail_count(
    usage: Mapping[str, Any], keys: Sequence[str], token_key: str
) -> int | None:
    for key in keys:
        details = usage.get(key)
        if isinstance(details, Mapping):
            found = _count(details.get(token_key))
            if found is not None:
                return found
    return None


def reported_audio_tokens(
    usage: Mapping[str, Any] | None,
) -> tuple[int | None, int | None]:
    """``(audio tokens in, audio tokens out)`` a usage block itemised, or None each."""
    if usage is None:
        return None, None
    return (
        _detail_count(usage, _INPUT_DETAIL_KEYS, _AUDIO_TOKENS_KEY),
        _detail_count(usage, _OUTPUT_DETAIL_KEYS, _AUDIO_TOKENS_KEY),
    )


def reported_image_tokens(
    usage: Mapping[str, Any] | None,
) -> tuple[int | None, int | None]:
    """``(image tokens in, image tokens out)`` a usage block itemised, or None each."""
    if usage is None:
        return None, None
    return (
        _detail_count(usage, _INPUT_DETAIL_KEYS, _IMAGE_TOKENS_KEY),
        _detail_count(usage, _OUTPUT_DETAIL_KEYS, _IMAGE_TOKENS_KEY),
    )


def _times(quantity: float | None, rate: float | None) -> float | None:
    """``quantity`` units at ``rate`` per unit; None unless both are strictly positive."""
    q = _positive(quantity)
    r = _positive(rate)
    if q is None or r is None:
        return None
    return q * r


def _video_clip_tier_cost(usage: MediaUsage, card: MediaRateCard) -> float | None:
    """Exact ``(duration_s, resolution_tier)`` clip price, never guessing a tier."""
    tiers = card.per_video_clip_by_tier
    if not tiers:
        return None
    seconds = _positive(usage.output_video_seconds)
    tier = normalize_video_resolution_tier(usage.resolution_tier)
    if seconds is None or tier is None or not seconds.is_integer():
        return None
    duration_key = f"{int(seconds)}s"
    by_res = tiers.get(duration_key)
    if not by_res:
        return None
    clips = usage.video_clips_out if usage.video_clips_out is not None else 1
    return _times(clips, by_res.get(tier))


def unit_cost(usage: MediaUsage, card: MediaRateCard) -> float | None:
    """The operation's own unit at the card's rate for that unit, or None."""
    operation = usage.operation
    cost: float | None = None
    if operation == MEDIA_OPERATION_OCR:
        cost = _times(usage.pages, card.per_page)
    elif operation in _IMAGE_OPERATIONS:
        out_cost: float | None = None
        image_tier = normalize_image_tier(usage.resolution_tier)
        if image_tier is not None and card.per_image_by_tier:
            out_cost = _times(usage.images_out, card.per_image_by_tier.get(image_tier))
        if out_cost is None:
            out_cost = _times(usage.images_out, card.per_image)
        if out_cost is None:
            out_cost = _times(usage.pixels_out, card.per_pixel)
        in_cost = _times(usage.images_in, card.per_input_image)
        if out_cost is not None:
            cost = out_cost + (in_cost or 0.0)
        elif in_cost is not None:
            cost = in_cost
    elif operation == MEDIA_OPERATION_SPEECH:
        cost = _times(usage.input_chars, card.per_character)
        if cost is None:
            cost = _times(usage.output_audio_seconds, card.per_output_second)
        if cost is None:
            cost = _times(usage.output_chars, card.per_output_character)
    elif operation in _TRANSCRIPT_OPERATIONS:
        cost = _times(usage.input_audio_seconds, card.per_input_second)
        if cost is None:
            cost = _times(usage.input_audio_seconds, card.per_input_audio_second)
    elif operation in _AUDIO_GEN_OPERATIONS:
        cost = _times(usage.output_audio_seconds, card.per_output_second)
    elif operation in _VIDEO_OPERATIONS:
        video_tier = normalize_video_resolution_tier(usage.resolution_tier)
        if video_tier is not None and card.per_second_by_tier:
            cost = _times(
                usage.output_video_seconds, card.per_second_by_tier.get(video_tier)
            )
        if cost is None:
            cost = _times(usage.output_video_seconds, card.per_output_video_second)
        if cost is None:
            cost = _times(usage.output_video_seconds, card.per_output_second)
        if cost is None:
            cost = _video_clip_tier_cost(usage, card)
        if cost is None:
            cost = _times(usage.video_clips_out, card.per_video_clip)
        if cost is None:
            clips = (
                usage.video_clips_out
                if usage.video_clips_out is not None
                else (
                    1.0 if _positive(usage.output_video_seconds) is not None else None
                )
            )
            cost = _times(clips, card.per_video)
    if cost is None:
        cost = _times(usage.requests, card.per_request)
    return cost


def _modality_token_cost(
    usage: MediaUsage,
    in_audio_rate: float | None,
    out_audio_rate: float | None,
    in_image_rate: float | None,
    out_image_rate: float | None,
) -> float | None:
    total = 0.0
    priced_any = False
    for count, rate in (
        (usage.input_audio_tokens, in_audio_rate),
        (usage.output_audio_tokens, out_audio_rate),
        (usage.input_image_tokens, in_image_rate),
        (usage.output_image_tokens, out_image_rate),
    ):
        sub = _times(count, rate)
        if sub is not None:
            total += sub
            priced_any = True
    return total if priced_any else None


def token_cost(usage: MediaUsage, card: MediaRateCard) -> float | None:
    """The host's token counts at the card's token rates, or None.

    Audio and image tokens the host itemised are taken out of the totals and
    priced at the card's own rate for that modality and direction, when it
    states one; otherwise they stay in the totals and price at the card's text
    rate. Standalone modality token rates (e.g. an image-output model with no
    text token card) price only the itemised modality tokens.
    """
    rates = card.tokens
    in_audio_rate = _positive(card.input_audio_price)
    out_audio_rate = _positive(card.output_audio_price)
    in_image_rate = _positive(card.input_image_token_price)
    out_image_rate = _positive(card.output_image_token_price)
    if rates is None or rates.is_empty:
        return _modality_token_cost(
            usage, in_audio_rate, out_audio_rate, in_image_rate, out_image_rate
        )
    tokens_in = usage.tokens_in or 0
    tokens_out = usage.tokens_out or 0
    if not tokens_in and not tokens_out:
        # N-B11g: still price standalone modality tokens when text totals are 0/absent.
        return _modality_token_cost(
            usage, in_audio_rate, out_audio_rate, in_image_rate, out_image_rate
        )
    audio_in = (
        min(usage.input_audio_tokens or 0, tokens_in)
        if in_audio_rate is not None
        else 0
    )
    image_in = (
        min(usage.input_image_tokens or 0, max(tokens_in - audio_in, 0))
        if in_image_rate is not None
        else 0
    )
    audio_out = (
        min(usage.output_audio_tokens or 0, tokens_out)
        if out_audio_rate is not None
        else 0
    )
    image_out = (
        min(usage.output_image_tokens or 0, max(tokens_out - audio_out, 0))
        if out_image_rate is not None
        else 0
    )
    base = compute_from_rates(
        TokenUsage(
            tokens_in=tokens_in - audio_in - image_in,
            tokens_out=tokens_out - audio_out - image_out,
        ),
        rates,
    )
    if base is None:
        return None
    total = base
    if in_audio_rate is not None:
        total += audio_in * in_audio_rate
    if image_in and in_image_rate is not None:
        total += image_in * in_image_rate
    if out_audio_rate is not None:
        total += audio_out * out_audio_rate
    if image_out and out_image_rate is not None:
        total += image_out * out_image_rate
    return total


def card_cost(usage: MediaUsage, card: MediaRateCard) -> float | None:
    """What one card prices this request at, or None when it cannot.

    The operation's own unit first, then tokens: a unit rate is the price the
    source publishes for exactly what the operation produced, while a token
    rate on a multimodal entry is usually its text rate. A zero from either is
    not a price ("listed free" is not a source), so it falls through.
    """
    for amount in (unit_cost(usage, card), token_cost(usage, card)):
        if amount is not None and amount > 0:
            return amount
    return None


def resolve_media_cost(
    *,
    reported_usd: float | None,
    usage: MediaUsage,
    cards: Sequence[MediaRateCard],
    mode: str = MODE_AUTO,
) -> CostResult:
    """Walk the ladder once: reported, then each card in order, then unpriced.

    ``cards`` are the computed rungs in ladder order -- models.dev, LiteLLM
    (only when the operator turned it on), OpenRouter live (when on, exact
    ``open_router`` slug only), the cross-provider vote. The mode is chat's:
    ``reported_only`` stops after the host, ``computed_only`` skips it. What
    nothing prices comes back as ``unpriced`` with no amount.
    """
    if mode != MODE_COMPUTED_ONLY and reported_usd is not None:
        return CostResult(cost_usd=reported_usd, cost_source=SOURCE_PROVIDER)
    if mode != MODE_REPORTED_ONLY:
        for card in cards:
            if card.is_empty:
                continue
            amount = card_cost(usage, card)
            if amount is not None:
                return CostResult(
                    cost_usd=amount,
                    cost_source=card.source,
                    tier_label=card.tier_label,
                )
    return CostResult(cost_source=SOURCE_UNPRICED)


_MODELS_DEV_PRICE_FIELDS: tuple[tuple[str, str], ...] = (
    ("input_price", "input_price"),
    ("output_price", "output_price"),
    ("cache_read_price", "cache_read_price"),
    ("cache_write_price", "cache_write_price"),
    ("reasoning_price", "reasoning_price"),
)
_MODELS_DEV_PER_MILLION = 1_000_000.0


def split_models_dev_media_cards(
    prices: Mapping[str, tuple[float | None, ResolutionTier | None]],
    audio: Mapping[str, tuple[float | None, ResolutionTier | None]],
) -> tuple[MediaRateCard | None, MediaRateCard | None]:
    """Build authoritative ``models_dev`` and voted ``cross_provider`` cards.

    Preserves audio-only ``models.dev`` cards when text token prices are absent
    so runtime policy checks and dry-run previews share one card list.
    """

    exact_tokens: dict[str, float | None] = {}
    approx_tokens: dict[str, float | None] = {}
    exact_tier: ResolutionTier | None = None
    approx_tier: ResolutionTier | None = None
    for source_field, card_field in _MODELS_DEV_PRICE_FIELDS:
        value, tier = prices.get(source_field, (None, None))
        if value is None or tier is None:
            exact_tokens[card_field] = None
            approx_tokens[card_field] = None
            continue
        rate = value / _MODELS_DEV_PER_MILLION
        if tier.is_approximate:
            approx_tokens[card_field] = rate
            exact_tokens[card_field] = None
            if approx_tier is None or tier > approx_tier:
                approx_tier = tier
        else:
            exact_tokens[card_field] = rate
            approx_tokens[card_field] = rate
            if exact_tier is None or tier > exact_tier:
                exact_tier = tier
            if approx_tier is None or tier > approx_tier:
                approx_tier = tier

    audio_exact: dict[str, float] = {}
    audio_approx: dict[str, float] = {}
    for field in ("input_audio_price", "output_audio_price"):
        value, tier = audio.get(field, (None, None))
        if value is None or tier is None:
            continue
        rate = value / _MODELS_DEV_PER_MILLION
        audio_approx[field] = rate
        if not tier.is_approximate:
            audio_exact[field] = rate

    exact_rate_card = RateCard(
        source=SOURCE_MODELS_DEV,
        tier_label=None if exact_tier is None else exact_tier.name.lower(),
        cache_write_1h=None,
        **exact_tokens,
    )
    approx_rate_card = RateCard(
        source=SOURCE_CROSS_PROVIDER,
        tier_label=None if approx_tier is None else approx_tier.name.lower(),
        cache_write_1h=None,
        **approx_tokens,
    )
    exact_media = (
        MediaRateCard(
            source=SOURCE_MODELS_DEV,
            tokens=None if exact_rate_card.is_empty else exact_rate_card,
            input_audio_price=audio_exact.get("input_audio_price"),
            output_audio_price=audio_exact.get("output_audio_price"),
            tier_label=exact_rate_card.tier_label,
        )
        if (not exact_rate_card.is_empty or audio_exact)
        else None
    )
    approx_media = (
        MediaRateCard(
            source=SOURCE_CROSS_PROVIDER,
            tokens=None if approx_rate_card.is_empty else approx_rate_card,
            input_audio_price=audio_approx.get("input_audio_price"),
            output_audio_price=audio_approx.get("output_audio_price"),
            tier_label=approx_rate_card.tier_label,
        )
        if (not approx_rate_card.is_empty or audio_approx)
        else None
    )
    return exact_media, approx_media


__all__ = [
    "MediaRateCard",
    "MediaUsage",
    "card_cost",
    "normalize_image_tier",
    "normalize_video_resolution_tier",
    "reported_audio_tokens",
    "reported_image_tokens",
    "resolve_media_cost",
    "split_models_dev_media_cards",
    "token_cost",
    "unit_cost",
]

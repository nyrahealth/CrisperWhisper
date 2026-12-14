"""Decode-time repair of skipped speech (verbatim retakes).

When a speaker restarts a sentence ("bei gleicher Last im ..., bei gleicher
Last im vierzehn-Zoll-Modell habe ich ..."), the greedy decode can treat the
second take as already transcribed and jump past it:

* **at a chunk boundary** -- the continuation context matches the *later* copy
  of the repeated phrase in the overlap audio, so the chunk starts after it;
* **inside a chunk** -- the retake is folded into the take that follows.

Either way the word timeline shows the same signature: a long jump between two
consecutive words with speech-active audio in between. This module finds that
jump and re-decodes a window that starts where the previous word ended:

* at a boundary with **no context** -- the trained "absent context" case, so
  the model transcribes from the window start instead of re-anchoring on the
  repeated phrase;
* inside a chunk with the last ``context_words`` words as context.

The re-decode is kept only if its first word starts inside the gap (a gap that
holds music, noise or background voices re-decodes to the same resume point and
is left alone). An echo of the last confirmed word at the very start of the
window (word ends from attention timing run early) is dropped.

Verbatim only: the intended transcript leaves retakes out on purpose, so a
speech gap there is correct output.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

from crisperwhisper.result import WordTimestamp

logger = logging.getLogger(__name__)

MEL_FRAME_S = 0.01  # log-mel hop (10 ms)


@dataclass
class SkipRepairConfig:
    """Thresholds for :func:`repair_skips`.

    * ``min_gap`` -- seconds between a word's end and the next word's start
      (or between the previous chunk's last confirmed word and this chunk's
      first word) for the gap to be checked.
    * ``min_speech`` -- speech-active seconds (mel-energy gate) the gap must
      hold to count as skipped speech rather than a pause.
    * ``context_words`` -- context for an interior re-decode. A boundary
      re-decode always runs without context.
    * ``max_repairs`` -- repairs per chunk and mode.
    * ``resume_slack`` -- the re-decode must start at least this much before
      the original resume point to count as having recovered something.
    * ``echo_window`` -- an echo of the last confirmed word starting within
      this many seconds of the re-decode window start is dropped.
    """

    enabled: bool = True
    min_gap: float = 1.5
    min_speech: float = 1.0
    context_words: int = 2
    max_repairs: int = 3
    resume_slack: float = 0.5
    echo_window: float = 0.3

    def __post_init__(self) -> None:
        if self.min_gap <= 0 or self.min_speech < 0:
            raise ValueError("min_gap must be > 0 and min_speech >= 0.")
        if self.min_speech > self.min_gap:
            raise ValueError("min_speech cannot exceed min_gap.")
        if self.context_words < 0 or self.max_repairs < 0:
            raise ValueError("context_words and max_repairs must be >= 0.")


@dataclass
class TimedWord:
    """A chunk word in global audio time (``start``/``end`` None if unplaced)."""

    word: str
    start: Optional[float]
    end: Optional[float]
    local: WordTimestamp  # the word as timed in its own decode window


def speech_seconds_between(mel, lo_s: float, hi_s: float) -> float:
    """Speech-active seconds of *mel* in ``[lo_s, hi_s)``.

    Same percentile energy gate as the early-EOT and temperature-fallback
    checks: a frame is speech when its mean log-mel energy sits 20 % of the way
    from the chunk's 10th to its 95th percentile.
    """
    if mel is None:
        return 0.0
    m = mel[0] if getattr(mel, "ndim", 2) == 3 else mel
    m = np.asarray(m)
    if m.size == 0:
        return 0.0
    energy = m.mean(axis=0).astype(np.float32)
    floor = float(np.percentile(energy, 10))
    peak = float(np.percentile(energy, 95))
    if peak - floor < 1e-3:
        return 0.0
    thr = floor + 0.2 * (peak - floor)
    lo = max(int(lo_s / MEL_FRAME_S), 0)
    hi = min(int(hi_s / MEL_FRAME_S), energy.shape[0])
    if hi <= lo:
        return 0.0
    return float(np.sum(energy[lo:hi] > thr)) * MEL_FRAME_S


def lift(words: Sequence[WordTimestamp], offset: float) -> list[TimedWord]:
    """Window-local word timings -> :class:`TimedWord` in global time."""
    return [
        TimedWord(
            word=w.word,
            start=None if w.start is None else offset + float(w.start),
            end=None if w.end is None else offset + float(w.end),
            local=w,
        )
        for w in words
    ]


def _key(word: str) -> str:
    return re.sub(r"\W", "", word.lower())


def find_skip(
    items: Sequence[TimedWord],
    *,
    prev_end: Optional[float],
    chunk_start: float,
    chunk_dur: float,
    mel,
    config: SkipRepairConfig,
    scan_from: int = 0,
) -> Optional[tuple[int, float, float, float]]:
    """First suspected skip at or after ``scan_from``.

    Returns ``(k, gap_start, gap_end, speech_s)`` in global seconds, where
    ``items[k]`` is the word that resumed after the gap, or ``None``. A gap
    before ``items[0]`` is a boundary skip and is only checked against
    ``prev_end`` (the previous chunk's last confirmed word).
    """
    last_end = prev_end
    for it in items[:scan_from]:
        if it.end is not None:
            last_end = it.end
    for k in range(scan_from, len(items)):
        it = items[k]
        if it.start is None:
            continue
        if last_end is not None and it.start - last_end >= config.min_gap:
            lo = max(last_end - chunk_start, 0.0)
            hi = min(it.start - chunk_start, chunk_dur)
            speech = speech_seconds_between(mel, lo, hi)
            if speech >= config.min_speech:
                return k, last_end, it.start, speech
        if it.end is not None:
            last_end = it.end
    return None


def repair_skips(
    items: list[TimedWord],
    *,
    confirmed: Sequence[str],
    prev_end: Optional[float],
    chunk_start: float,
    chunk_dur: float,
    mel,
    config: SkipRepairConfig,
    decode_window: Callable[[float, Optional[str]], tuple[list[WordTimestamp], float]],
) -> tuple[list[TimedWord], float]:
    """Find and re-decode skipped speech in one chunk's words.

    ``decode_window(start_s, context_text)`` decodes the window that starts at
    global ``start_s`` (never before ``chunk_start``) and returns its window-local word timings plus the
    window's end in global seconds (``None`` context = no context).

    Returns the (possibly repaired) words and the furthest global time any
    decode of this chunk covered -- past the chunk end when a repair window
    ran beyond it, which the caller must account for at the boundary drop.
    """
    covered_end = chunk_start + chunk_dur
    if not config.enabled or config.max_repairs == 0:
        return items, covered_end
    scan_from = 0
    for _ in range(config.max_repairs):
        hit = find_skip(
            items, prev_end=prev_end, chunk_start=chunk_start, chunk_dur=chunk_dur,
            mel=mel, config=config, scan_from=scan_from,
        )
        if hit is None:
            break
        k, gap_start, gap_end, speech = hit
        history = list(confirmed) + [it.word for it in items[:k]]
        boundary = k == 0
        if boundary or config.context_words == 0 or not history:
            context = None
        else:
            context = " ".join(history[-config.context_words:])
        # Never start before the chunk: anything earlier belonged to the
        # previous window, and starting here keeps the whole chunk covered.
        win_start = max(gap_start, chunk_start)
        window_words, window_end = decode_window(win_start, context)
        if (
            window_words and history and window_words[0].start is not None
            and float(window_words[0].start) < config.echo_window
            and _key(window_words[0].word)
            and _key(window_words[0].word) == _key(history[-1])
        ):
            window_words = window_words[1:]
        new = lift(window_words, win_start)
        first = next((w.start for w in new if w.start is not None), None)
        accepted = first is not None and first < gap_end - config.resume_slack
        logger.info(
            "Skip repair (%s): gap %.2f-%.2fs with %.1fs speech, re-decode starts at %s -> %s",
            "boundary" if boundary else "interior", gap_start, gap_end, speech,
            "none" if first is None else f"{first:.2f}s",
            "accepted" if accepted else "rejected",
        )
        if not accepted:
            break
        items = items[:k] + new
        covered_end = max(covered_end, window_end)
        scan_from = k + 1
    return items, covered_end


def confirm_index(
    items: Sequence[TimedWord],
    *,
    next_start: float,
    drop_words: int,
    covered_end: float,
    chunk_end: float,
    is_last: bool,
    overlap_drop: Callable[[list[WordTimestamp]], int],
) -> int:
    """How many of ``items`` to confirm at this chunk's boundary.

    Without a repair past the chunk end this is the regular overlap-aware drop
    (``overlap_drop`` on chunk-local timings). When a repair window decoded
    beyond the chunk end, every word starting at or after ``next_start`` (where
    the next window begins and re-transcribes) is dropped, uncapped, so no
    audio is transcribed twice.
    """
    if is_last:
        return len(items)
    if covered_end > chunk_end + 1e-3:
        for idx, it in enumerate(items):
            if it.start is not None and it.start >= next_start:
                return idx
        return len(items)
    return overlap_drop([it.local for it in items])

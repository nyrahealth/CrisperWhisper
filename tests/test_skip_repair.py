"""Unit tests for verbatim skip repair (crisperwhisper.longform.skip_repair)."""

import numpy as np
import pytest

from crisperwhisper.longform.continuation import _context_text, _overlap_drop_index
from crisperwhisper.longform.skip_repair import (
    SkipRepairConfig,
    TimedWord,
    confirm_index,
    find_skip,
    lift,
    repair_skips,
    speech_seconds_between,
)
from crisperwhisper.result import WordTimestamp

FRAME = 0.01


def _mel(total_s: float, speech: list[tuple[float, float]]):
    """[80, T] log-mel: loud frames inside the ``speech`` intervals, quiet elsewhere."""
    n = int(round(total_s / FRAME))
    energy = np.full(n, -10.0, dtype=np.float32)
    for lo, hi in speech:
        energy[int(lo / FRAME):int(hi / FRAME)] = 0.0
    return np.tile(energy, (80, 1))


def _wt(word, start, end):
    return WordTimestamp(word=word, start=start, end=end)


def _items(words, offset=0.0):
    return lift([_wt(*w) for w in words], offset)


def test_speech_seconds_between_counts_only_loud_frames():
    mel = _mel(10, [(2, 5)])
    assert speech_seconds_between(mel, 0, 10) == pytest.approx(3.0, abs=0.02)
    assert speech_seconds_between(mel, 5, 10) == pytest.approx(0.0, abs=0.02)
    assert speech_seconds_between(mel, 4, 3) == 0.0


def test_find_skip_interior_gap_with_speech():
    mel = _mel(30, [(0, 25)])  # quiet tail: the gate needs a noise floor
    items = _items([("a", 1.0, 1.5), ("b", 1.6, 2.0), ("c", 5.0, 5.4)])
    hit = find_skip(items, prev_end=None, chunk_start=0.0, chunk_dur=30.0,
                    mel=mel, config=SkipRepairConfig())
    assert hit is not None
    k, lo, hi, speech = hit
    assert (k, lo, hi) == (2, 2.0, 5.0)
    assert speech == pytest.approx(3.0, abs=0.02)


def test_find_skip_ignores_pause_without_speech():
    mel = _mel(30, [(0, 2.0), (5.0, 30)])
    items = _items([("a", 1.0, 2.0), ("b", 5.0, 5.4)])
    assert find_skip(items, prev_end=None, chunk_start=0.0, chunk_dur=30.0,
                     mel=mel, config=SkipRepairConfig()) is None


def test_find_skip_ignores_short_gap():
    mel = _mel(30, [(0, 25)])  # quiet tail: the gate needs a noise floor
    items = _items([("a", 1.0, 2.0), ("b", 3.0, 3.4)])  # 1.0 s < 1.5 s
    assert find_skip(items, prev_end=None, chunk_start=0.0, chunk_dur=30.0,
                     mel=mel, config=SkipRepairConfig()) is None


def test_find_skip_boundary_gap_uses_previous_chunk_end():
    mel = _mel(30, [(0, 25)])  # quiet tail: the gate needs a noise floor
    # chunk starts at 78 s; previous chunk's last confirmed word ended at 80.5 s
    items = _items([("inneren", 6.4, 6.6), ("sogar", 6.6, 7.0)], offset=78.0)
    hit = find_skip(items, prev_end=80.5, chunk_start=78.0, chunk_dur=30.0,
                    mel=mel, config=SkipRepairConfig())
    assert hit is not None and hit[0] == 0
    assert hit[1] == pytest.approx(80.5) and hit[2] == pytest.approx(84.4)
    # no previous chunk -> no boundary check
    assert find_skip(items, prev_end=None, chunk_start=78.0, chunk_dur=30.0,
                     mel=mel, config=SkipRepairConfig()) is None


def _decoder(words_from, calls, end=None):
    """decode_window stub: returns window-local words for a window start."""
    def decode(start, ctx):
        calls.append((round(start, 3), ctx))
        return [_wt(w, s - start, e - start) for w, s, e in words_from(start)], end or start + 30.0
    return decode


def test_boundary_repair_runs_without_context_and_replaces_words():
    mel = _mel(30, [(0, 25)])  # quiet tail: the gate needs a noise floor
    items = _items([("inneren", 6.4, 6.6), ("sogar", 6.6, 7.0)], offset=78.0)
    calls = []
    decode = _decoder(lambda s: [("Inneren,", 80.6, 81.0), ("sondern", 81.2, 81.6),
                                 ("aufgrund", 82.3, 82.8), ("im", 83.6, 83.8),
                                 ("inneren", 84.4, 84.6), ("sogar", 84.6, 85.0)], calls)
    out, covered = repair_skips(
        items, confirmed=["Kühlkörpers", "im"], prev_end=80.5, chunk_start=78.0,
        chunk_dur=30.0, mel=mel, config=SkipRepairConfig(), decode_window=decode,
    )
    assert calls == [(80.5, None)]
    assert [w.word for w in out] == ["Inneren,", "sondern", "aufgrund", "im", "inneren", "sogar"]
    assert out[0].start == pytest.approx(80.6)
    assert covered == pytest.approx(110.5)


def test_interior_repair_uses_last_context_words():
    mel = _mel(30, [(0, 25)])  # quiet tail: the gate needs a noise floor
    items = _items([("bei", 1.0, 1.2), ("Last", 1.3, 1.6), ("habe", 5.0, 5.3)])
    calls = []
    decode = _decoder(lambda s: [("habe,", 1.7, 2.0), ("bei", 2.2, 2.4), ("Last", 3.2, 3.6),
                                 ("habe", 5.0, 5.3)], calls)
    out, _ = repair_skips(
        items, confirmed=["x", "y"], prev_end=None, chunk_start=0.0, chunk_dur=30.0,
        mel=mel, config=SkipRepairConfig(), decode_window=decode,
    )
    assert calls == [(1.6, "bei Last")]
    assert [w.word for w in out] == ["bei", "Last", "habe,", "bei", "Last", "habe"]


def test_repair_rejected_when_redecode_resumes_at_same_point():
    mel = _mel(30, [(0, 25)])  # quiet tail: the gate needs a noise floor
    items = _items([("a", 1.0, 2.0), ("b", 5.0, 5.4), ("c", 5.5, 6.0)])
    decode = _decoder(lambda s: [("b", 5.0, 5.4), ("c", 5.5, 6.0)], [])
    out, covered = repair_skips(
        items, confirmed=[], prev_end=None, chunk_start=0.0, chunk_dur=30.0,
        mel=mel, config=SkipRepairConfig(), decode_window=decode,
    )
    assert out is items
    assert covered == pytest.approx(30.0)


def test_echo_of_last_confirmed_word_is_dropped():
    mel = _mel(30, [(0, 25)])  # quiet tail: the gate needs a noise floor
    items = _items([("inneren", 6.4, 6.6)], offset=78.0)
    decode = _decoder(lambda s: [("Im", s + 0.05, s + 0.2), ("Inneren,", 80.7, 81.0)], [])
    out, _ = repair_skips(
        items, confirmed=["Kühlkörpers", "im"], prev_end=80.5, chunk_start=78.0,
        chunk_dur=30.0, mel=mel, config=SkipRepairConfig(), decode_window=decode,
    )
    assert out[0].word == "Inneren,"


def test_window_never_starts_before_chunk():
    mel = _mel(30, [(0, 25)])  # quiet tail: the gate needs a noise floor
    items = _items([("x", 3.0, 3.4)], offset=52.0)
    calls = []
    decode = _decoder(lambda s: [("w", s + 0.2, s + 0.5), ("x", 55.0, 55.4)], calls)
    repair_skips(
        items, confirmed=["v"], prev_end=50.0, chunk_start=52.0, chunk_dur=30.0,
        mel=mel, config=SkipRepairConfig(), decode_window=decode,
    )
    assert calls[0][0] == pytest.approx(52.0)


def test_disabled_or_zero_repairs_is_noop():
    mel = _mel(30, [(0, 25)])  # quiet tail: the gate needs a noise floor
    items = _items([("a", 1.0, 2.0), ("b", 5.0, 5.4)])
    calls = []
    decode = _decoder(lambda s: [("z", s, s + 0.2)], calls)
    for cfg in (SkipRepairConfig(enabled=False), SkipRepairConfig(max_repairs=0)):
        out, _ = repair_skips(items, confirmed=[], prev_end=None, chunk_start=0.0,
                              chunk_dur=30.0, mel=mel, config=cfg, decode_window=decode)
        assert out is items
    assert calls == []


def _drop(is_last):
    return lambda local: _overlap_drop_index(
        local, stride_sec=26.0, drop_words=2, timestamp_aware_drop=True, is_last=is_last,
    )


def test_confirm_index_regular_drop_without_repair():
    items = _items([("a", 10, 11), ("b", 26.5, 27), ("c", 27.5, 28), ("d", 28.5, 29)])
    keep = confirm_index(items, next_start=26.0, drop_words=2, covered_end=30.0,
                         chunk_end=30.0, is_last=False, overlap_drop=_drop(False))
    assert keep == 2  # capped at the last two words


def test_confirm_index_after_repair_drops_everything_next_window_recovers():
    items = [TimedWord(w, s, e, _wt(w, s, e)) for w, s, e in
             [("a", 10, 11), ("b", 26.5, 27), ("c", 27.5, 28), ("d", 28.5, 29), ("e", 31, 32)]]
    keep = confirm_index(items, next_start=26.0, drop_words=2, covered_end=40.0,
                         chunk_end=30.0, is_last=False, overlap_drop=_drop(False))
    assert keep == 1
    assert confirm_index(items, next_start=26.0, drop_words=2, covered_end=40.0,
                         chunk_end=30.0, is_last=True, overlap_drop=_drop(True)) == 5


def test_context_text_zero_words_is_no_context():
    words = ["eins", "zwei", "drei"]
    assert _context_text(words, 0) is None
    assert _context_text([], 12) is None
    assert _context_text(words, 2) == "zwei drei"


def test_config_validation():
    with pytest.raises(ValueError):
        SkipRepairConfig(min_gap=0)
    with pytest.raises(ValueError):
        SkipRepairConfig(min_gap=1.0, min_speech=1.5)
    with pytest.raises(ValueError):
        SkipRepairConfig(context_words=-1)

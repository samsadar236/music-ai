import numpy as np

from core import grid as G
from core.sections import find_boring_section
from evals import synth

SR = 44100


def _grid(ref, y):
    return G.build_grid(ref.beats, ref.downbeats, None, SR, 16, len(y) / SR)


def test_finds_the_quiet_breakdown_and_is_confident():
    y, ref = synth.structured(bars=16, quiet_bars=(9, 12), sr=SR)
    r = find_boring_section(y, _grid(ref, y))
    assert r.confident and (r.best.bar_lo, r.best.bar_hi) == (9, 12)
    assert r.best.contrast >= 0.75 and "z-scored" in r.heuristic
    assert 0 < r.best.t_start < r.best.t_end


def test_uniform_track_is_not_confident_so_the_caller_must_ask():
    y, ref = synth.constant_tempo(120.0, 40.0, first_beat_s=0.4, sr=SR)
    r = find_boring_section(y, _grid(ref, y))
    assert not r.confident and r.candidates  # still offers candidates to ask about


def test_too_short_clip_is_not_confident():
    y, ref = synth.constant_tempo(120.0, 8.0, first_beat_s=0.4, sr=SR)
    r = find_boring_section(y, _grid(ref, y))
    assert not r.confident and "too short" in r.reason


def test_never_proposes_the_first_or_last_bars():
    y, ref = synth.structured(bars=16, quiet_bars=(1, 2), sr=SR)  # quiet INTRO: must not be proposed
    r = find_boring_section(y, _grid(ref, y))
    assert all(c.bar_lo >= 3 and c.bar_hi <= 14 for c in r.candidates)

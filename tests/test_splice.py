"""splice.py: no discontinuity at joins, timeline preserved, sr/bit-depth preserved."""
import numpy as np
import pytest
import soundfile as sf

from core import io as aio
from core.splice import apply_fade, apply_gain, snap_to_zero_crossing, splice_pieces

SR = 44100


def sine(f=440.0, dur=2.0, amp=0.8, phase=0.3, sr=SR):
    t = np.arange(int(dur * sr)) / sr
    return (amp * np.sin(2 * np.pi * f * t + phase)).astype(np.float32)


def max_step(x, centre, half=200):
    seg = x[max(1, centre - half) : centre + half]
    return float(np.abs(np.diff(seg)).max())


def assert_no_discontinuity(y, a, b, res):
    """
    A crossfade between two different phases of a tone has slope ~ (level difference)/(window),
    so for very low tones it can exceed the tone's own slope a little. The click criterion is:
    never more than 2x the source's own largest sample step, and - wherever a hard cut at the
    same place WOULD click (jump > 3x the source step) - at least 2x smaller than that jump.
    """
    hard = np.concatenate([y[:a], y[b:]])
    src_step = float(np.abs(np.diff(y)).max())
    hard_step = max_step(hard, a)
    spl_step = max_step(res.audio, res.joins[0])
    assert spl_step <= 2.0 * src_step, (spl_step, src_step)
    if hard_step > 3 * src_step:
        assert spl_step < hard_step / 2, (spl_step, hard_step)
    return hard_step, spl_step, src_step


def test_hard_cut_has_a_discontinuity_but_splice_does_not():
    y = sine()
    a, b = int(0.5 * SR) + 17, int(1.2 * SR) + 41  # arbitrary phase
    res = splice_pieces(y, [(0, a), (b, len(y))], SR)
    hard_step, spl_step, src_step = assert_no_discontinuity(y, a, b, res)
    assert hard_step > 3 * src_step  # the thing we are fixing really is a click for this cut


@pytest.mark.parametrize("f", [60.0, 440.0, 3000.0])
def test_join_is_smooth_across_frequencies(f):
    y = sine(f)
    a, b = int(0.4 * SR) + 5, int(1.0 * SR) + 333
    res = splice_pieces(y, [(0, a), (b, len(y))], SR)
    assert_no_discontinuity(y, a, b, res)


def test_timeline_is_preserved_exactly():
    """Output length = sum of piece lengths; a beat inside piece 2 keeps its offset to the cut."""
    y = np.random.default_rng(0).standard_normal(SR * 3).astype(np.float32) * 0.1
    a, b = SR, 2 * SR
    res = splice_pieces(y, [(0, a), (b, 3 * SR)], SR)
    assert len(res.audio) == sum(p.length for p in res.pieces)
    # piece 2 maps source sample b+k to out_start + k - (snap shift): content really is the source's
    p = res.pieces[1]
    k = SR // 2
    assert np.allclose(res.audio[p.out_start + k], y[p.src_start + k], atol=1e-6)
    # cut A->B shifted both sides identically: nominal timeline kept
    assert res.pieces[1].out_start - res.pieces[0].length == 0
    assert (res.pieces[0].src_end - a) == (res.pieces[1].src_start - b)


def test_adjacent_ranges_merge_with_no_processing():
    y = sine()
    res = splice_pieces(y, [(0, 1000), (1000, 5000)], SR)
    assert np.array_equal(res.audio, y[:5000]) and res.joins == []


def test_stereo_and_dtype_preserved():
    y = np.stack([sine(300), sine(500)], 1)
    res = splice_pieces(y, [(0, 20000), (40000, 60000)], SR)
    assert res.audio.dtype == y.dtype and res.audio.ndim == 2 and res.audio.shape[1] == 2
    assert max_step(res.audio[:, 0], res.joins[0]) <= 2.0 * float(np.abs(np.diff(y[:, 0])).max())


def test_edges_without_handles_do_not_crash():
    y = sine(dur=0.2)
    res = splice_pieces(y, [(0, 1000), (1100, 1200), (1300, len(y))], SR)
    assert len(res.audio) == 1000 + 100 + len(y) - 1300


def test_snap_lands_on_a_zero_crossing():
    y = sine(100.0)
    i = snap_to_zero_crossing(y, 1234, SR, max_search_ms=6)
    assert abs(y[i]) < 0.05 * 0.8 + 0.01 and abs(i - 1234) <= int(0.006 * SR)


def test_samplerate_and_bitdepth_preserved_through_write(tmp_path):
    y = sine()
    res = splice_pieces(y, [(0, 30000), (50000, len(y))], SR)
    for depth, sub in [(16, "PCM_16"), (24, "PCM_24")]:
        p = aio.write_audio(tmp_path / f"o{depth}.wav", res.audio, SR, depth)
        info = sf.info(p)
        assert info.samplerate == SR and info.subtype == sub


def test_fade_out_reaches_silence_and_fade_in_starts_silent():
    y = np.ones(10000, dtype=np.float32)
    o = apply_fade(y, 2000, 6000, "out")
    assert o[2000] > 0.99 and o[5999] < 0.01 and np.all(o[6000:] == 0) and np.all(o[:2000] == 1)
    i = apply_fade(y, 2000, 6000, "in")
    assert i[2000] < 0.01 and i[5999] > 0.99 and np.all(i[:2000] == 0) and np.all(i[6000:] == 1)
    assert np.all(np.diff(o[2000:6000]) <= 1e-9)  # monotonic


def test_gain_is_smooth_at_the_edges():
    y = np.ones(20000, dtype=np.float32)
    g = apply_gain(y, 5000, 15000, -6.0, SR)
    assert g[10000] == pytest.approx(10 ** (-6 / 20), rel=1e-4)
    assert np.abs(np.diff(g)).max() < 0.01  # ramped, no step
    assert g[0] == 1 and g[-1] == 1


def test_joining_a_file_edge_to_a_file_edge_is_click_free_and_exact_length():
    """Regression: looping the WHOLE clip (end -> start) has no handles; it used to produce a wrong-length output."""
    y = sine(220.0, dur=1.0 + 0.5 / 220.0, phase=0.9)  # ends half a cycle off where it started: a hard join would click
    n = len(y)
    res = splice_pieces(y, [(0, n), (0, n)], SR)
    assert len(res.audio) == 2 * n and len(res.joins) == 1
    hard_step = abs(float(y[0]) - float(y[-1]))
    spl = max_step(res.audio, res.joins[0])
    assert hard_step > 0.3  # a plain concatenation clicks
    assert spl <= 2.0 * float(np.abs(np.diff(y)).max())


def test_edge_cut_with_one_sided_handles_keeps_length():
    y = sine(dur=0.5)
    res = splice_pieces(y, [(0, 6000), (0, 6000)], SR)  # B starts at file start: no pre-handle
    assert len(res.audio) == 12000
    assert max_step(res.audio, res.joins[0]) <= 2.0 * float(np.abs(np.diff(y)).max())

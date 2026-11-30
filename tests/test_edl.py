"""EDL schema, dry-run validator and pure apply functions."""
import numpy as np
import pytest

from core import edl as E
from core import grid as G

SR = 44100
BPM = 120.0
PERIOD = 60 / BPM
PREROLL = 0.25


def make_track(bars=16, bpb=4, sr=SR):
    """Each beat i is a tone of frequency 300+20*i (so any output beat's source index is readable by FFT)."""
    n_beats = bars * bpb
    first = PREROLL
    total = first + n_beats * PERIOD + 0.4
    y = np.zeros(int(total * sr), dtype=np.float32)
    t = np.arange(int(PERIOD * sr)) / sr
    pre = np.arange(int(first * sr)) / sr
    y[: len(pre)] = 0.2 * np.sin(2 * np.pi * 100 * pre)
    for i in range(n_beats):
        s = int(round((first + i * PERIOD) * sr))
        seg = 0.5 * np.sin(2 * np.pi * (300 + 20 * i) * t)
        y[s : s + len(seg)] += seg[: len(y) - s]
    beats = first + PERIOD * np.arange(n_beats)
    g = G.build_grid(beats, beats[::bpb], None, sr, 16, len(y) / sr)
    return y, g


def beat_ids(audio, grid):
    """Which source beat does each beat of `grid` sound like? (FFT peak of the middle of each beat)"""
    sr = grid.sample_rate
    out = []
    for b in grid.beats:
        a, z = int((b.t + 0.1) * sr), int((b.t + 0.4) * sr)
        seg = audio[a:z]
        if len(seg) < 1000:
            out.append(None)
            continue
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        f = np.argmax(spec) * sr / len(seg)
        out.append(int(round((f - 300) / 20)))
    return out


@pytest.fixture(scope="module")
def track():
    return make_track()


def run(track, *ops):
    y, g = track
    return E.apply_edl(y, g, {"operations": list(ops)})


# ------------------------------------------------------------------- ops
def test_remove_bar_drops_exactly_those_beats(track):
    y, g = track
    r = run(track, {"op": "remove", "unit": "bar", "start": 5, "end": 5})
    assert beat_ids(r.audio, r.grid) == list(range(16)) + list(range(20, 64))
    assert len(r.audio) == pytest.approx(len(y) - 4 * PERIOD * SR, abs=2)
    assert G.n_bars(r.grid) == 15
    assert r.grid.duration_s == pytest.approx(len(r.audio) / SR, abs=1e-4)
    assert r.grid.beats[0].t == pytest.approx(PREROLL, abs=1e-3)  # pre-roll untouched


def test_remove_multi_bar_and_beat_unit_inclusive(track):
    r = run(track, {"op": "remove", "unit": "beat", "start": 16, "end": 32})  # 17 beats, inclusive
    assert beat_ids(r.audio, r.grid) == list(range(16)) + list(range(33, 64))
    assert r.resolved[0].n_beats == 17


def test_keep_only(track):
    r = run(track, {"op": "keep_only", "unit": "bar", "start": 2, "end": 3})
    assert beat_ids(r.audio, r.grid) == list(range(4, 12))
    assert G.n_bars(r.grid) == 2 and r.grid.beats[0].is_downbeat and r.grid.beats[0].bar == 1
    assert len(r.audio) == pytest.approx(8 * PERIOD * SR, abs=2)


def test_repeat_total_vs_extra(track):
    tot = run(track, {"op": "repeat", "unit": "beat", "start": 4, "end": 7, "times": 2})
    assert beat_ids(tot.audio, tot.grid)[:16] == [0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10, 11]
    ext = run(track, {"op": "repeat", "unit": "beat", "start": 4, "end": 7, "times": 2, "count_mode": "extra"})
    assert beat_ids(ext.audio, ext.grid)[:16] == [0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7]
    assert len(tot.audio) == pytest.approx(len(track[0]) + 4 * PERIOD * SR, abs=2)


def test_loop_is_an_alias_of_repeat(track):
    a = run(track, {"op": "loop", "unit": "bar", "start": 1, "end": 1, "times": 3})
    b = run(track, {"op": "repeat", "unit": "bar", "start": 1, "end": 1, "times": 3})
    assert np.array_equal(a.audio, b.audio) and G.n_bars(a.grid) == 16 + 2


def test_move_before_target(track):
    r = run(track, {"op": "move", "unit": "bar", "start": 1, "end": 1, "to": 3})
    assert beat_ids(r.audio, r.grid)[:12] == [4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11]
    back = run(track, {"op": "move", "unit": "bar", "start": 3, "end": 3, "to": 1})
    assert beat_ids(back.audio, back.grid)[:12] == [8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7]
    assert len(r.audio) == len(track[0])


def test_move_to_end(track):
    r = run(track, {"op": "move", "unit": "bar", "start": 1, "end": 1, "to": "end"})
    ids = beat_ids(r.audio, r.grid)
    assert ids[:4] == [4, 5, 6, 7] and ids[-4:] == [0, 1, 2, 3]


def test_insert_copies_without_removing(track):
    r = run(track, {"op": "insert", "unit": "bar", "start": 1, "end": 1, "to": 4})
    ids = beat_ids(r.audio, r.grid)
    assert ids[:17] == list(range(12)) + [0, 1, 2, 3] + [12] and G.n_bars(r.grid) == 17


def test_fade_out_last_beats_negative_indices(track):
    y, g = track
    r = run(track, {"op": "fade", "unit": "beat", "start": -8, "end": -1, "dir": "out"})
    assert len(r.audio) == len(y) and G.n_beats(r.grid) == G.n_beats(g)  # envelope ops don't move beats
    s = int(round(g.beats[-8].t * SR))
    assert np.abs(r.audio[s - 4000 : s - 100]).max() == pytest.approx(np.abs(y[s - 4000 : s - 100]).max(), rel=1e-4)
    assert np.abs(r.audio[-int(0.02 * SR) :]).max() < 1e-3  # ends in silence (the last beat spans to the end of the audio)
    seg = np.abs(r.audio[s : s + 8 * int(PERIOD * SR)])
    assert seg[: len(seg) // 4].max() > seg[-len(seg) // 4 :].max()  # monotone-ish decay


def test_gain_scales_only_the_range_and_reports_clipping(track):
    y, g = track
    r = run(track, {"op": "gain", "unit": "bar", "start": 2, "end": 2, "gain_db": -6})
    s, e = int(round(g.beats[4].t * SR)), int(round(g.beats[8].t * SR))
    mid = slice(s + 3000, e - 3000)
    assert np.allclose(r.audio[mid], y[mid] * 10 ** (-6 / 20), atol=1e-5)
    assert np.array_equal(r.audio[: s - 500], y[: s - 500])
    loud = run(track, {"op": "gain", "unit": "bar", "start": 2, "end": 2, "gain_db": 12})
    assert np.abs(loud.audio).max() <= 1.0 and any("clipped" in w for w in loud.warnings)


def test_ops_are_sequential_addresses_refer_to_current_track(track):
    r = run(track, {"op": "remove", "unit": "bar", "start": 2, "end": 2}, {"op": "remove", "unit": "bar", "start": 2, "end": 2})
    assert beat_ids(r.audio, r.grid) == list(range(4)) + list(range(12, 64))  # original bars 2 AND 3 gone


def test_mid_bar_edit_leaves_an_irregular_bar_with_correct_indexing(track):
    r = run(track, {"op": "remove", "unit": "beat", "start": 2, "end": 3})
    g = r.grid
    assert [b.bar for b in g.beats[:6]] == [1, 1, 2, 2, 2, 2]
    assert [b.pos_in_bar for b in g.beats[:6]] == [1, 2, 1, 2, 3, 4]
    assert [b.beat for b in g.beats] == list(range(len(g.beats)))


# ------------------------------------------------------------------ grid
def test_grid_is_rederived_and_stays_regular_and_true(track):
    y, g = track
    r = run(track, {"op": "remove", "unit": "bar", "start": 5, "end": 6}, {"op": "repeat", "unit": "bar", "start": 1, "end": 2, "times": 2})
    t = G.beat_times(r.grid)
    assert np.ptp(np.diff(t)) < 1e-3 and r.grid.tempo_type == "constant"
    assert r.grid.tempo_bpm == pytest.approx(BPM, abs=0.05)
    # the grid is true: every beat of the edited grid carries the tone of its source beat, in order
    ids = beat_ids(r.audio, r.grid)
    assert ids[:8] == [0, 1, 2, 3, 4, 5, 6, 7] and None not in ids
    assert (r.grid.sample_rate, r.grid.bit_depth) == (g.sample_rate, g.bit_depth)


def test_original_inputs_are_not_mutated(track):
    y, g = track
    y0, g0 = y.copy(), g.model_copy(deep=True)
    run(track, {"op": "remove", "unit": "bar", "start": 3, "end": 4})
    assert np.array_equal(y, y0) and g == g0


def test_individual_apply_functions_are_pure_and_directly_callable(track):
    y, g = track
    a, g2 = E.apply_remove(y, g, {"unit": "bar", "start": 5, "end": 5})
    assert G.n_bars(g2) == 15
    a2, g3 = E.APPLY["repeat"](y, g, E.RepeatOp(op="repeat", unit="bar", start=1, end=1, times=2))
    assert G.n_bars(g3) == 17


# ------------------------------------------------------------- validation
def test_delete_bars_200_210_on_a_short_clip_is_a_clean_structured_error(track):
    y, g = track
    v = E.validate_edl(g, {"operations": [{"op": "remove", "unit": "bar", "start": 200, "end": 210}]}, len(y))
    assert not v.ok
    e = v.error
    assert e.error is True and e.code == "RANGE_OUT_OF_BOUNDS"
    assert e.message == "Bars 200–210 requested but the track has 16 bars."
    assert e.context == {"requested": [200, 210], "available_bars": 16, "available_beats": 64}
    assert any("1–16" in r for r in e.recovery) and any("last bar" in r for r in e.recovery)
    with pytest.raises(E.EdlException):  # apply refuses and touches nothing
        E.apply_edl(y, g, {"operations": [{"op": "remove", "unit": "bar", "start": 200, "end": 210}]})


def test_partial_overrun_is_rejected_not_silently_clamped(track):
    v = E.validate_edl(track[1], {"operations": [{"op": "remove", "unit": "bar", "start": 15, "end": 20}]})
    assert v.error.code == "RANGE_OUT_OF_BOUNDS" and any("15–16" in r for r in v.error.recovery)


@pytest.mark.parametrize(
    "op,code",
    [
        ({"op": "remove", "unit": "bar", "start": 0, "end": 2}, "INVALID_INDEX"),
        ({"op": "remove", "unit": "bar", "start": 5, "end": 3}, "RANGE_REVERSED"),
        ({"op": "remove", "unit": "beat", "start": 10, "end": 500}, "RANGE_OUT_OF_BOUNDS"),
        ({"op": "move", "unit": "bar", "start": 2, "end": 4, "to": 3}, "TARGET_INSIDE_RANGE"),
        ({"op": "move", "unit": "bar", "start": 2, "end": 2, "to": 99}, "TARGET_OUT_OF_BOUNDS"),
        ({"op": "remove", "unit": "bar", "start": 1, "end": -1}, "NO_BEATS_LEFT"),
        ({"op": "remove", "unit": "bar", "start": 1, "end": 1, "start_s": 3.0}, "TIME_IN_EDL"),
        ({"op": "remove", "unit": "bar", "start": 1, "end": 1, "seconds": 3.0}, "TIME_IN_EDL"),
        ({"op": "explode", "unit": "bar", "start": 1, "end": 1}, "UNKNOWN_OP"),
        ({"op": "repeat", "unit": "bar", "start": 1, "end": 1, "times": 0}, "SCHEMA_INVALID"),
        ({"op": "repeat", "unit": "bar", "start": 1, "end": 1, "times": 1000}, "SCHEMA_INVALID"),
        ({"op": "remove", "unit": "bar", "start": 1.5, "end": 2}, "SCHEMA_INVALID"),
        ({"op": "remove", "unit": "minute", "start": 1, "end": 2}, "SCHEMA_INVALID"),
        ({"op": "gain", "unit": "bar", "start": 1, "end": 1, "gain_db": 900}, "SCHEMA_INVALID"),
        ({"op": "fade", "unit": "bar", "start": 1, "end": 1}, "SCHEMA_INVALID"),
    ],
)
def test_bad_edits_return_structured_errors_never_crash(track, op, code):
    v = E.validate_edl(track[1], {"operations": [op]})
    assert not v.ok and v.error.code == code, v.error
    assert v.error.error is True and v.error.message and v.error.recovery


def test_garbage_input_never_crashes_the_validator(track):
    for junk in ["not json", "{", 42, None, [], {"operations": []}, {"operations": [None]}, {"nope": 1}, [{"op": "remove"}]]:
        v = E.validate_edl(track[1], junk)
        assert not v.ok and v.error.code in ("SCHEMA_INVALID", "UNKNOWN_OP", "TIME_IN_EDL")


def test_invalid_second_op_blocks_the_whole_edl_atomically(track):
    y, g = track
    edl = {"operations": [
        {"op": "remove", "unit": "bar", "start": 1, "end": 1},
        {"op": "remove", "unit": "bar", "start": 90, "end": 91},
    ]}
    v = E.validate_edl(g, edl, len(y))
    assert not v.ok and v.error.op_index == 1 and v.error.message.startswith("Operation 2")
    with pytest.raises(E.EdlException):
        E.apply_edl(y, g, edl)


def test_validation_uses_the_progressively_edited_grid(track):
    """After removing 8 bars only 8 remain, so a later 'bar 10' is out of range even though the ORIGINAL had 16."""
    edl = {"operations": [
        {"op": "remove", "unit": "bar", "start": 1, "end": 8},
        {"op": "remove", "unit": "bar", "start": 10, "end": 10},
    ]}
    v = E.validate_edl(track[1], edl)
    assert v.error.code == "RANGE_OUT_OF_BOUNDS" and v.error.context["available_bars"] == 8


def test_noop_repeat_warns(track):
    v = E.validate_edl(track[1], {"operations": [{"op": "repeat", "unit": "bar", "start": 1, "end": 1, "times": 1}]})
    assert v.ok and any("changes nothing" in w for w in v.warnings)


def test_resolved_ops_carry_beats_bars_and_seconds(track):
    v = E.validate_edl(track[1], {"operations": [{"op": "remove", "unit": "bar", "start": 5, "end": 6}]})
    r = v.resolved[0]
    assert (r.beat_lo, r.beat_hi, r.bar_lo, r.bar_hi, r.n_beats) == (16, 23, 5, 6, 8)
    assert r.t_start == pytest.approx(PREROLL + 16 * PERIOD) and r.t_end == pytest.approx(PREROLL + 24 * PERIOD)
    assert r.bars_before == 16 and r.bars_after == 14
    assert r.duration_after_s == pytest.approx(r.duration_before_s - 4.0, abs=1e-2)


def test_works_on_a_non_4_4_grid():
    y, g = make_track(bars=12, bpb=3)
    r = E.apply_edl(y, g, {"operations": [{"op": "remove", "unit": "bar", "start": 2, "end": 2}]})
    assert G.n_bars(r.grid) == 11 and G.beats_per_bar(r.grid) == 3

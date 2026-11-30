"""Grid Refiner tests: drift on a synthetic constant click track, variable tempo, indexing."""
import numpy as np
import pytest

from core import grid as G
from core.evaluate import evaluate_grid
from evals import synth

SR = 44100


def tracker_like(true_beats, rng, frame=0.02, jitter=0.006, miss=0.0, double=0.0):
    """What a 50 fps tracker hands us: quantised to 20 ms frames, jittery, with misses/doubles."""
    t = np.asarray(true_beats) + rng.normal(0, jitter, len(true_beats))
    t = np.round(t / frame) * frame
    keep = rng.random(len(t)) >= miss
    t = t[keep]
    extra = t[rng.random(len(t)) < double] + 0.05
    return np.sort(np.concatenate([t, extra]))


def _grid_from(beats, downs, tempo_dur=None):
    return G.build_grid(beats, downs, None, SR, 16, duration_s=tempo_dur or float(beats[-1] + 1))


def test_constant_six_minute_drift_within_10ms():
    """Raw tracker times wander by tens of ms; the regenerated grid must stay <= 10 ms over 6 minutes."""
    rng = np.random.default_rng(1)
    bpm, first = 128.0, 0.374
    period = 60 / bpm
    truth = first + period * np.arange(int(360 / period))
    raw = tracker_like(truth, rng)
    downs = truth[::4]
    grid = _grid_from(raw, downs, 362.1)

    assert grid.tempo_type == "constant"
    assert grid.time_signature == "4/4"
    assert abs(grid.tempo_bpm - bpm) < 0.01
    got = G.beat_times(grid)
    # compare to truth at matched beats
    idx = np.rint((got - truth[0]) / period).astype(int)
    ok = (idx >= 0) & (idx < len(truth))
    drift_ms = np.abs(got[ok] - truth[idx[ok]]).max() * 1000
    assert drift_ms <= 10.0, f"drift {drift_ms:.2f} ms"
    assert drift_ms < 2.0  # the regenerated grid is far tighter than the 10 ms target
    # perfectly regular: no jitter stored
    assert np.ptp(np.diff(got)) < 1e-4


def test_regenerated_grid_is_regular_not_raw():
    rng = np.random.default_rng(2)
    truth = 0.5 + 0.5 * np.arange(200)
    raw = tracker_like(truth, rng, jitter=0.01)
    assert np.ptp(np.diff(raw)) > 0.02  # raw is jittery
    grid = _grid_from(raw, truth[::4])
    assert np.ptp(np.diff(G.beat_times(grid))) < 1e-4


def test_missed_and_double_beats_do_not_corrupt_fit():
    rng = np.random.default_rng(3)
    truth = 0.4 + 0.46875 * np.arange(300)  # 128 bpm
    raw = tracker_like(truth, rng, miss=0.05, double=0.03)
    grid = _grid_from(raw, truth[::4])
    assert grid.tempo_type == "constant"
    assert abs(grid.tempo_bpm - 128.0) < 0.05
    got = G.beat_times(grid)
    idx = np.rint((got - truth[0]) / 0.46875).astype(int)
    ok = (idx >= 0) & (idx < len(truth))
    assert np.abs(got[ok] - truth[idx[ok]]).max() < 0.01
    # gaps are filled: contiguous beat indices
    assert [b.beat for b in grid.beats] == list(range(len(grid.beats)))


def test_variable_tempo_step_is_segmented_piecewise():
    rng = np.random.default_rng(4)
    p1, p2 = 60 / 100, 60 / 125
    t1 = 0.3 + p1 * np.arange(120)
    t2 = t1[-1] + p1 + p2 * np.arange(160)
    truth = np.concatenate([t1, t2])
    raw = tracker_like(truth, rng)
    grid = _grid_from(raw, truth[::4])
    assert grid.tempo_type == "variable"
    got = G.beat_times(grid)
    n = min(len(got), len(truth))
    assert np.abs(got[:n] - truth[:n]).max() < 0.03
    bpm = G.local_tempo_bpm(grid)
    assert abs(np.median(bpm[:100]) - 100) < 1.0
    assert abs(np.median(bpm[-100:]) - 125) < 1.0
    assert np.all(np.diff(got) > 0)


def test_slow_ramp_is_not_called_constant():
    """A gentle accelerando has a small per-beat CV but a large global-fit residual."""
    rng = np.random.default_rng(5)
    ibi = np.linspace(0.6, 0.5, 400)
    truth = 0.3 + np.concatenate([[0], np.cumsum(ibi)])
    raw = tracker_like(truth, rng)
    grid = _grid_from(raw, truth[::4])
    assert grid.tempo_type == "variable"
    n = min(len(G.beat_times(grid)), len(truth))
    assert np.abs(G.beat_times(grid)[:n] - truth[:n]).max() < 0.04


def test_downbeat_voting_survives_a_missed_and_a_wrong_downbeat():
    truth = 0.2 + 0.5 * np.arange(120)
    downs = list(truth[::4])
    del downs[5]  # missed
    downs.append(truth[2 + 4 * 10])  # spurious, wrong phase
    grid = _grid_from(truth, np.array(sorted(downs)))
    assert grid.time_signature == "4/4"
    assert [b.pos_in_bar for b in grid.beats[:5]] == [1, 2, 3, 4, 1]
    assert all(b.is_downbeat == (b.beat % 4 == 0) for b in grid.beats)


def test_bar_and_position_indexing_conventions():
    truth = 1.0 + 0.5 * np.arange(40)
    grid = _grid_from(truth, truth[1::4])  # downbeats on beats 1,5,9,...
    first_down = grid.beats[1]
    assert first_down.is_downbeat and first_down.bar == 1 and first_down.pos_in_bar == 1
    assert grid.beats[0].bar == 0 and grid.beats[0].pos_in_bar == 4  # pickup before bar 1
    assert [b.beat for b in grid.beats] == list(range(40))  # 0-based beat index
    assert G.n_bars(grid) == 10
    assert G.bar_first_beat(grid, 2) == 5 and G.bar_last_beat(grid, 2) == 8
    assert grid.downbeats == [b.t for b in grid.beats if b.is_downbeat]


@pytest.mark.parametrize("bpb,feel,expected", [
    (4, None, "4/4"), (3, None, "3/4"), (2, None, "2/4"), (5, None, "5/4"),
    (6, None, "6/8"), (2, "triple", "6/8"), (4, "triple", "12/8"), (3, "triple", "9/8"),
    (4, "duple", "4/4"),
])
def test_time_signature_inference(bpb, feel, expected):
    assert G.infer_time_signature(bpb, feel) == expected


def test_six_eight_detected_from_subdivision_feel():
    y, ref = synth.six_eight(80.0, bars=24, sr=22050)
    feel = G.subdivision_feel(y, 22050, ref.beats)
    assert feel == "triple"
    grid = G.build_grid(ref.beats, ref.downbeats, None, 22050, 16, duration_s=len(y) / 22050, y_analysis=y)
    assert grid.time_signature == "6/8"
    assert G.beats_per_bar(grid) == 2  # dotted-quarter pulses


def test_duple_feel_stays_simple_meter():
    y, ref = synth.constant_tempo(110.0, 30.0, sr=22050)
    assert G.subdivision_feel(y, 22050, ref.beats) == "duple"
    grid = G.build_grid(ref.beats, ref.downbeats, None, 22050, 16, duration_s=30.0, y_analysis=y)
    assert grid.time_signature == "4/4"


def test_too_few_beats_is_a_clean_error():
    with pytest.raises(G.GridError):
        G.build_grid([0.5, 1.0], [0.5], None, SR, 16)


def test_grid_json_roundtrip(tmp_path):
    truth = 0.3 + 0.5 * np.arange(64)
    grid = _grid_from(truth, truth[::4])
    p = G.save_grid(grid, tmp_path / "grid.json")
    assert G.load_grid(p) == grid


def test_evaluate_reports_drift_against_truth():
    truth = 0.3 + 0.5 * np.arange(200)
    grid = _grid_from(truth + 0.004, truth[::4] + 0.004)  # constant 4 ms offset
    row = evaluate_grid(grid, truth, truth[::4], clip_id="x", analysis_time_s=1.0)
    assert row.beat_f_measure == pytest.approx(1.0)
    assert row.downbeat_f_measure == pytest.approx(1.0)
    assert row.max_drift_ms == pytest.approx(4.0, abs=0.2)


def test_bar_length_from_downbeat_activation_beats_gap_mode():
    """Regression: a loud mid-bar kick tagged as a downbeat ~half the time made the gap-mode vote say 2/4."""
    from core.tracker import Activations

    n = 400
    truth = 0.4 + 0.5 * np.arange(n)
    act = np.zeros(n)
    act[0::4] = 0.995  # true downbeats
    act[2::4] = 0.54  # mid-bar kick: middling activation
    fps = 50.0
    frames = np.zeros(int((truth[-1] + 1) * fps))
    d_act = frames.copy()
    for t, a in zip(truth, act):
        d_act[int(round(t * fps))] = a
    acts = Activations(fps=fps, beat=np.where(d_act >= 0, 0.9, 0), downbeat=d_act)
    # tracker downbeats: every true downbeat plus every other mid-bar beat (so gaps are mostly 2)
    raw_downs = np.sort(np.concatenate([truth[0::4], truth[2::8]]))
    g = G.build_grid(truth, raw_downs, acts, SR, 16, duration_s=float(truth[-1] + 1))
    assert g.time_signature == "4/4"
    assert G.beats_per_bar(g) == 4
    assert [b.beat for b in g.beats if b.is_downbeat][:3] == [0, 4, 8]


def test_drift_stats_splits_phase_offset_from_drift():
    from core.evaluate import drift_stats

    ref = 0.5 * np.arange(100)
    est = ref + 0.008 + np.linspace(0, 0.001, 100)  # constant +8 ms plus 1 ms of slow drift
    d = drift_stats(est, ref)
    assert d["max_ms"] == pytest.approx(9.0, abs=0.05)
    assert d["phase_offset_ms"] == pytest.approx(8.5, abs=0.1)
    assert d["detrended_max_ms"] < 0.6

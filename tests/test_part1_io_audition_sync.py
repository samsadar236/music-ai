"""io / audition / onsets / sync tests (synthetic clips with exact ground truth)."""
import numpy as np
import pytest
import soundfile as sf

from core import grid as G
from core import io as aio
from core.audition import render_click_audition
from core.onsets import kick_offsets, kick_onsets
from core.sync import SyncError, sync
from evals import synth

SR = 44100


def _grid(ref, dur, sr=SR, depth=16):
    return G.build_grid(ref.beats, ref.downbeats, None, sr, depth, dur)


# ----------------------------------------------------------------------- io
@pytest.mark.parametrize("subtype,depth", [("PCM_16", 16), ("PCM_24", 24), ("FLOAT", 32)])
def test_native_rate_and_depth_preserved_and_analysis_copy(tmp_path, subtype, depth):
    y, _ = synth.constant_tempo(120, 8, sr=48000)
    p = tmp_path / "in.wav"
    sf.write(p, np.stack([y, y * 0.5], 1), 48000, subtype=subtype)
    native, sr, bd, ana = aio.load_audio(p)
    assert sr == 48000 and bd == depth and native.shape[1] == 2
    assert ana.ndim == 1 and abs(len(ana) - len(native) * 22050 / 48000) <= 2  # mono 22.05 kHz analysis copy
    out = aio.write_audio(tmp_path / "out.wav", native, sr, bd)
    info = sf.info(out)
    assert info.samplerate == 48000 and info.subtype == subtype


def test_flac_loads(tmp_path):
    y, _ = synth.constant_tempo(120, 4, sr=44100)
    p = tmp_path / "x.flac"
    sf.write(p, y, 44100, subtype="PCM_24")
    _, sr, bd, _ = aio.load_audio(p)
    assert (sr, bd) == (44100, 24)


def test_original_is_never_overwritten(tmp_path):
    y, _ = synth.constant_tempo(120, 3, sr=44100)
    p = tmp_path / "orig.wav"
    sf.write(p, y, 44100)
    before = p.read_bytes()
    native, sr, bd, _ = aio.load_audio(p)
    with pytest.raises(aio.OriginalOverwriteError):
        aio.write_audio(p, native, sr, bd)
    assert p.read_bytes() == before


def test_missing_file_is_a_clean_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        aio.load_audio(tmp_path / "nope.wav")


# ---------------------------------------------------------------- audition
def test_click_audition_puts_clicks_on_beats_and_accents_downbeats():
    sr = 44100
    ref = synth.constant_tempo(120, 12, first_beat_s=0.5, sr=sr)[1]
    g = _grid(ref, 12.0)
    silent = np.zeros(12 * sr, dtype=np.float32)
    out = render_click_audition(silent, sr, g)
    env = np.abs(out)
    for b in g.beats[:12]:
        i = int(round(b.t * sr))
        peak = env[i : i + int(0.02 * sr)].max()
        assert peak > 0.05, f"no click at beat {b.beat}"
        quiet_before = env[max(0, i - int(0.02 * sr)) : max(1, i - 5)]
        assert quiet_before.size == 0 or quiet_before.max() < peak
    down = max(env[int(round(b.t * sr)) : int(round(b.t * sr)) + 800].max() for b in g.beats if b.is_downbeat)
    plain = max(env[int(round(b.t * sr)) : int(round(b.t * sr)) + 800].max() for b in g.beats if not b.is_downbeat)
    assert down > plain  # accented
    assert out.shape == silent.shape and np.abs(out).max() <= 1.0


# ------------------------------------------------------------------ onsets
def test_kick_onsets_are_sample_accurate_on_synthetic_kicks():
    y, ref = synth.constant_tempo(120, 20, sr=SR)
    on = kick_onsets(y, SR)
    assert len(on) >= len(ref.kicks) - 1
    d = np.array([np.abs(on - k).min() for k in ref.kicks[2:-2]])
    assert np.abs(d - np.median(d)).max() < 0.004  # consistent to a few ms


def test_kick_offsets_detects_a_known_shift():
    y, ref = synth.constant_tempo(120, 20, sr=SR)
    shifted = np.concatenate([np.zeros(int(0.012 * SR), np.float32), y])[: len(y)]
    k = kick_offsets(y, shifted, SR)
    assert k.median_ms == pytest.approx(12.0, abs=1.5)
    assert k.matched_fraction > 0.9


def test_misaligned_pair_reports_low_match_fraction_not_a_perfect_score():
    a, _ = synth.constant_tempo(124, 30, sr=SR)
    b, _ = synth.constant_tempo(128, 30, sr=SR)
    k = kick_offsets(a, b, SR)
    assert k.matched_fraction < 0.5  # a vacuous 'median 0 ms' must be visible as such


# -------------------------------------------------------------------- sync
@pytest.fixture(scope="module")
def pair():
    yA, rA = synth.constant_tempo(124.0, 80.0, first_beat_s=0.45, sr=SR)
    yB, rB = synth.constant_tempo(128.0, 80.0, first_beat_s=0.20, sr=SR, seed=3)
    return yA, _grid(rA, 80.0), yB, _grid(rB, 80.0)


def test_sync_constant_tempo_meets_kick_targets(pair, tmp_path):
    yA, gA, yB, gB = pair
    r = sync(yA, gA, yB, gB, anchor_bar=3, overlap_s=60, out_path=tmp_path / "ov.wav")
    assert r.kicks.matched_fraction > 0.9
    assert r.kicks.median_ms <= 5.0 and r.kicks.max_ms <= 15.0, (r.kicks.median_ms, r.kicks.max_ms)
    assert abs(len(r.mix) / SR - 60.0) < 0.01
    assert sf.info(tmp_path / "ov.wav").samplerate == SR
    assert r.ratios.mean() == pytest.approx(128 / 124, rel=1e-3)  # B slowed to A's tempo


def test_sync_anchors_downbeats_on_the_same_sample(pair):
    yA, gA, yB, gB = pair
    r = sync(yA, gA, yB, gB, anchor_bar=3, overlap_s=20)
    on_a, on_b = kick_onsets(r.a_segment, SR), kick_onsets(r.b_stretched, SR)
    assert abs(on_a[0] - on_b[0]) * 1000 < 2.0  # bar-1 downbeat of B on A's bar-3 downbeat


def test_sync_variable_tempo_slave_is_locked_per_beat():
    """B changes tempo mid-clip; a single global ratio would flam, the per-beat map must not."""
    yA, rA = synth.constant_tempo(120.0, 80.0, first_beat_s=0.3, sr=SR)
    yB, rB = synth.variable_tempo([(100, 60), (132, 140)], first_beat_s=0.25, sr=SR, seed=5)
    gA, gB = _grid(rA, 80.0), G.build_grid(rB.beats, rB.downbeats, None, SR, 16, float(rB.beats[-1] + 1))
    assert gB.tempo_type == "variable"
    r = sync(yA, gA, yB, gB, anchor_bar=1, overlap_s=60)
    assert r.kicks.matched_fraction > 0.9
    assert r.kicks.median_ms <= 5.0 and r.kicks.max_ms <= 15.0, (r.kicks.median_ms, r.kicks.max_ms)
    assert r.ratios.max() - r.ratios.min() > 0.2  # it really did stretch differently per segment


def test_sync_bad_anchor_bar_is_a_clean_error(pair):
    yA, gA, yB, gB = pair
    with pytest.raises(SyncError) as e:
        sync(yA, gA, yB, gB, anchor_bar=999)
    assert e.value.code == "ANCHOR_OUT_OF_RANGE" and e.value.recovery

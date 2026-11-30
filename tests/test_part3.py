"""Part 3: score building, the page, real-Chromium offline renders, transcription accuracy."""
import json
import os

import numpy as np
import pytest

from core import grid as G
from core.evaluate import note_f_measure, onset_timing
from core.page import build_page
from core.score import Score, build_score
from core.transcribe import band_onsets, transcribe_drums
from evals import synth

SR = 44100

try:  # the render tests need Playwright + a Chromium
    from evals.render import CHROMIUM, render_score  # noqa: F401
    from playwright.sync_api import sync_playwright  # noqa: F401

    HAVE_BROWSER = True
except Exception:  # pragma: no cover
    HAVE_BROWSER = False
needs_browser = pytest.mark.skipif(not HAVE_BROWSER, reason="playwright/chromium unavailable")


def one_note_score(voice, pitch, start=0.0, vel=100, bars=1, tempo=120):
    return {"tempo_bpm": tempo, "time_signature": "4/4", "bars": bars, "tracks": [{"name": "t", "voice": voice, "notes": [{"start": start, "dur": 0.4, "pitch": pitch, "vel": vel}]}]}


# ------------------------------------------------------------------ score
def _grid(bpm=120.0, bars=4, first=0.5, bpb=4, pickup=0):
    n = bars * bpb + pickup
    beats = first + (60 / bpm) * np.arange(n)
    return G.build_grid(beats, beats[pickup::bpb], None, SR, 16, float(beats[-1] + 60 / bpm))


def test_build_score_shifts_to_bar_one_and_takes_tempo_from_the_grid():
    g = _grid(first=0.5)
    tracks = {"drums": dict(voice="kit808", notes=[(0.5, 0.1, 36, 100), (1.0, 0.1, 38, 90), (0.1, 0.1, 42, 80)])}  # last is before bar 1
    s = build_score(g, tracks)
    assert s.tempo_bpm == pytest.approx(120.0, abs=0.01) and s.bars == 4 and s.time_signature == "4/4" and s.beats_per_bar == 4
    assert [n.start for n in s.tracks[0].notes] == [0.0, 0.5]  # shifted by bar 1's downbeat; the pre-bar-1 note dropped


def test_build_score_drops_notes_past_the_last_whole_bar_and_empty_tracks():
    g = _grid(bars=2)
    s = build_score(g, {"a": dict(voice="saw_bass", notes=[(0.5 + 3.9, 0.2, 40, 90), (0.5 + 4.1, 0.2, 40, 90)]), "empty": dict(voice="pluck", notes=[])})
    assert s.bars == 2 and [t.name for t in s.tracks] == ["a"] and len(s.tracks[0].notes) == 1


def test_build_score_handles_six_eight_via_beats_per_bar():
    g = _grid(bpm=80, bars=4, bpb=2)
    g = g.model_copy(update={"time_signature": "6/8"})
    s = build_score(g, {"d": dict(voice="kit808", notes=[(0.5, 0.1, 36, 100)])})
    assert s.beats_per_bar == 2 and s.loop_seconds() == pytest.approx(4 * 2 * 60 / 80, rel=1e-3)


def test_score_model_rejects_out_of_range_values():
    with pytest.raises(Exception):
        Score(tempo_bpm=500, bars=4)
    with pytest.raises(Exception):
        Score(tempo_bpm=120, bars=100)


# ------------------------------------------------------------------- page
def test_page_is_self_contained_and_the_score_cannot_break_out_of_its_block():
    evil = {"tempo_bpm": 120, "bars": 1, "time_signature": "4/4", "tracks": [{"name": "</script><script>window.pwned=1</script>", "voice": "kit808", "notes": [{"start": 0, "pitch": 36}]}]}
    html = build_page(evil)
    assert "src=" not in html and "http://" not in html and "https://" not in html  # no external loads at all
    assert html.count("</script>") == html.count("<script")  # the injected </script> did not add a tag
    assert "BeatSynth" in html and 'id="score"' in html


@needs_browser
def test_a_page_given_a_non_score_refuses_to_play_instead_of_running_anything():
    from playwright.sync_api import sync_playwright

    html = build_page({"hello": "world"})
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=CHROMIUM, args=["--no-sandbox"]) if CHROMIUM else p.chromium.launch()
        pg = b.new_page()
        pg.set_content(html)
        assert "Cannot play" in pg.inner_text("#warn")
        assert pg.evaluate("() => typeof window.__score") == "undefined"
        b.close()


# ----------------------------------------------------------- offline render
@needs_browser
def test_every_voice_is_in_a_sane_level_window_and_hats_are_not_buried():
    """Uneven voice levels were the headline bug in the reference synth; assert them, don't eyeball."""
    peaks = {}
    for name, (voice, pitch) in {"kick": ("kit808", 36), "snare": ("kit808", 38), "hat": ("kit808", 42), "open_hat": ("kit808", 46), "clap": ("kit808", 39),
                                 "bass": ("saw_bass", 40), "lead": ("square_lead", 72), "pluck": ("pluck", 60)}.items():
        y, _ = render_score(one_note_score(voice, pitch), tail_s=0.5)
        peaks[name] = 20 * np.log10(np.abs(y).max() + 1e-9)
    for name, db in peaks.items():
        assert -12.0 <= db <= -1.5, (name, peaks)
    assert peaks["snare"] - peaks["hat"] <= 8.0, peaks  # the hat is audibly present next to the snare
    assert max(peaks.values()) - min(peaks.values()) <= 9.0, peaks


@needs_browser
def test_stacked_loud_hits_do_not_clip():
    notes = [{"start": 0.0, "dur": 0.3, "pitch": p, "vel": 127} for p in (36, 38, 42, 46, 39)]
    sc = {"tempo_bpm": 120, "bars": 1, "time_signature": "4/4", "tracks": [
        {"name": "d", "voice": "kit808", "notes": notes},
        {"name": "b", "voice": "saw_bass", "notes": [{"start": 0, "dur": 0.4, "pitch": 40, "vel": 127}]},
        {"name": "l", "voice": "square_lead", "notes": [{"start": 0, "dur": 0.4, "pitch": 72, "vel": 127}]}]}
    y, _ = render_score(sc, tail_s=0.5)
    assert np.abs(y).max() <= 1.0 and np.isfinite(y).all()


@needs_browser
def test_render_is_deterministic():
    sc = one_note_score("kit808", 38)
    a, _ = render_score(sc)
    b, _ = render_score(sc)
    # Chromium is bit-identical on most runs but occasionally differs at float rounding level
    # (measured: ~1.8e-7, ~-135 dBFS, a few dozen samples), so compare to 1e-6, not exactly.
    assert np.allclose(a, b, atol=1e-6)


@needs_browser
@pytest.mark.parametrize("pitch,cls", [(36, "kick"), (38, "snare"), (42, "hat")])
def test_a_note_lands_at_its_score_time_to_within_two_ms(pitch, cls):
    """No hidden latency: the master bus must not delay hits (a DynamicsCompressor did, by ~6 ms)."""
    y, sr = render_score(one_note_score("kit808", pitch, start=0.5), tail_s=0.5)
    on = band_onsets(y, sr, cls)
    assert on, cls
    assert abs(on[0][0] - 0.5) < 0.002, (cls, on[0][0])


@needs_browser
def test_loop_is_seamless_and_has_the_planned_length():
    sc = {"tempo_bpm": 120, "time_signature": "4/4", "bars": 1, "tracks": [
        {"name": "b", "voice": "saw_bass", "notes": [{"start": 0.0, "dur": 1.9, "pitch": 40, "vel": 100}]},  # tail runs over the loop end
        {"name": "d", "voice": "kit808", "notes": [{"start": 0.0, "pitch": 36}, {"start": 1.0, "pitch": 38}]}]}
    y, sr = render_score(sc, loops=3, tail_s=0.0)
    L = int(round(2.0 * sr))  # 1 bar x 4 beats x 0.5 s
    assert abs(len(y) - 3 * L) <= 1
    seam = np.abs(np.diff(y[L - 200 : L + 200])).max()
    typical = np.percentile(np.abs(np.diff(y)), 99.5)
    assert seam <= 2.0 * typical + 1e-3, (seam, typical)  # nothing cut off at the loop point
    # Every loop repeats the same music. Not bit-identical: Chromium starts an oscillator's phase
    # relative to the 128-sample render quantum, so a loop boundary that falls at a different
    # offset in the quantum gets a slightly different phase (timing is exact; measured).
    segs = [y[i * L : (i + 1) * L] for i in range(3)]
    rms = [float(np.sqrt((s_ ** 2).mean())) for s_ in segs]
    assert max(rms) / min(rms) < 1.12, rms  # within ~1 dB
    onsets = [int(np.argmax(np.abs(s_[:4000]) > 0.01)) for s_ in segs]
    assert max(onsets) - min(onsets) <= 1, onsets  # the downbeat lands on the same sample every loop


# ------------------------------------------------------------ transcription
def test_drum_transcription_finds_every_hit_with_few_false_positives_on_a_drum_loop():
    y, truth = synth.music(bpm=110.0, bars=4, sr=SR, bass_line=(40,))
    # drums only: render the same drums without the bass by re-synthesising with no bass line weight
    yd, ref = synth.constant_tempo(110.0, 12.0, first_beat_s=0.4, sr=SR)
    est = [(n[0], n[2]) for n in transcribe_drums(yd, SR)]
    kicks_ref = [(t, 36) for t in ref.kicks]
    f = note_f_measure(kicks_ref, [e for e in est if e[1] == 36])
    assert f["recall"] >= 0.95 and f["precision"] >= 0.8, f


def test_onset_timing_metric_reports_match_counts_and_a_known_shift():
    y, ref = synth.constant_tempo(120.0, 10.0, first_beat_s=0.4, sr=SR)
    shifted = np.concatenate([np.zeros(int(0.008 * SR), np.float32), y])[: len(y)]
    r = onset_timing(y, shifted, SR)
    assert r["kick"]["median_ms"] == pytest.approx(8.0, abs=1.5) and r["kick"]["matched"] >= 0.8 * r["kick"]["n_orig"]


def test_note_f_measure_is_onset_only_with_pitch_tolerance():
    ref = [(1.0, 0.5, 40), (2.0, 0.5, 43)]
    assert note_f_measure(ref, [(1.03, 0.2, 40), (2.02, 0.2, 43)])["f_measure"] == 1.0  # within 50 ms; offsets ignored
    assert note_f_measure(ref, [(1.08, 0.5, 40), (2.0, 0.5, 43)])["recall"] == 0.5  # 80 ms late: missed
    assert note_f_measure(ref, [(1.0, 0.5, 41), (2.0, 0.5, 43)])["recall"] == 0.5  # wrong pitch
    assert note_f_measure([], ref)["f_measure"] == 0.0


@pytest.mark.skipif(not os.environ.get("RUN_SLOW"), reason="set RUN_SLOW=1: needs Demucs weights + several seconds")
def test_end_to_end_demo_with_stems(tmp_path):
    from core.part3 import make_demo, run_part3

    path, ref = make_demo(tmp_path)
    rep = run_part3(path, tmp_path, ref, use_demucs=True, cache_dir=str(tmp_path / "gc"))
    assert rep["separation"].startswith("demucs")
    assert rep["note_f_measure_onset_only_50ms"]["drums"]["f_measure"] >= 0.9
    assert rep["note_f_measure_onset_only_50ms"]["bass"]["f_measure"] >= 0.8
    for cls, v in rep["onset_timing_vs_original"].items():
        assert v["median_ms"] <= 5.0 and v["matched"] >= 0.7 * v["n_orig"], (cls, v)

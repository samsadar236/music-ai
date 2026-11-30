"""
Synthetic drum clips with EXACT ground truth (used by unit tests and the demo).

Every clip returns ``(y, ref)`` where ``ref`` holds the true beat / downbeat
times it was rendered from, so grid drift and sync offsets can be measured
against truth rather than against another model. These are *synthetic* clips:
they prove the maths (regeneration, drift, stretch, splice), not real-music
tracking accuracy - the README says so too.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class Reference:
    beats: np.ndarray
    downbeats: np.ndarray
    kicks: np.ndarray
    beats_per_bar: int


def _kick(sr: int, dur: float = 0.18, f0: float = 140.0, f1: float = 48.0) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    f = f1 + (f0 - f1) * np.exp(-t * 35)
    phase = 2 * np.pi * np.cumsum(f) / sr
    return np.sin(phase) * np.exp(-t * 18)


def _hat(sr: int, rng, dur: float = 0.04) -> np.ndarray:
    n = int(dur * sr)
    x = rng.standard_normal(n)
    x = np.diff(x, prepend=0)  # crude high-pass
    return x * np.exp(-np.arange(n) / sr * 90) * 0.5


def _snare(sr: int, rng, dur: float = 0.12) -> np.ndarray:
    n = int(dur * sr)
    t = np.arange(n) / sr
    return (rng.standard_normal(n) * 0.5 + np.sin(2 * np.pi * 190 * t) * 0.5) * np.exp(-t * 30)


def _bass(sr: int, dur: float = 0.45, f: float = 55.0) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    return np.sin(2 * np.pi * f * t) * np.exp(-t * 5)


def _crash(sr: int, rng, dur: float = 0.35) -> np.ndarray:
    n = int(dur * sr)
    x = np.diff(rng.standard_normal(n), prepend=0)
    return x * np.exp(-np.arange(n) / sr * 9) * 0.6


def _place(y: np.ndarray, hit: np.ndarray, t: float, sr: int, gain: float) -> None:
    i = int(round(t * sr))
    if i < 0 or i >= len(y):
        return
    j = min(len(y), i + len(hit))
    y[i:j] += hit[: j - i] * gain


def render(
    beat_times: Sequence[float],
    beats_per_bar: int = 4,
    sr: int = 44100,
    tail_s: float = 0.5,
    lead_s: float = 0.0,
    compound: bool = False,
    seed: int = 0,
    jitter_ms: float = 0.0,
    bar_accent: bool = False,
) -> Tuple[np.ndarray, Reference]:
    """
    Render a drum pattern on the given exact beat times (beat 0 is a downbeat).

    Pattern per bar (position p = 1..N): kick on 1 (loud) and on the middle beat,
    snare on the other even beats, hats on every sub-division (8ths, or
    triplets when ``compound``). ``jitter_ms`` humanises hit times only; the
    returned reference stays the exact grid.
    """
    rng = np.random.default_rng(seed)
    beat_times = np.asarray(beat_times, float) + lead_s
    n = int((beat_times[-1] + tail_s) * sr)
    y = np.zeros(n)
    kick, snare = _kick(sr), _snare(sr, rng)
    bass, crash = _bass(sr), _crash(sr, rng)
    hat = _hat(sr, rng)
    kicks, downs = [], []
    mid = beats_per_bar // 2
    sub = 3 if compound else 2
    for i, t in enumerate(beat_times):
        pos = i % beats_per_bar
        jit = rng.normal(0, jitter_ms / 1000) if jitter_ms else 0.0
        if pos == 0:
            if bar_accent:
                _place(y, bass, t + jit, sr, 0.9)
                _place(y, crash, t + jit, sr, 0.5)
            _place(y, kick, t + jit, sr, 1.0)
            kicks.append(t)
            downs.append(t)
        elif pos == mid and beats_per_bar % 2 == 0:
            _place(y, kick, t + jit, sr, 0.7)
            kicks.append(t)
        elif pos % 2 == 1:
            _place(y, snare, t + jit, sr, 0.6)
        if i + 1 < len(beat_times):
            ibi = beat_times[i + 1] - t
            for k in range(sub):
                _place(y, hat, t + ibi * k / sub + jit, sr, 0.35 if k == 0 else 0.22)
    y /= max(1e-9, np.abs(y).max()) / 0.8
    return y.astype(np.float32), Reference(
        beats=beat_times.copy(), downbeats=np.array(downs), kicks=np.array(kicks), beats_per_bar=beats_per_bar
    )


def constant_tempo(
    bpm: float = 120.0, duration_s: float = 60.0, first_beat_s: float = 0.3, **kw
) -> Tuple[np.ndarray, Reference]:
    period = 60.0 / bpm
    n = int((duration_s - first_beat_s) / period)
    return render(first_beat_s + period * np.arange(n), **kw)


def variable_tempo(
    segments: Sequence[Tuple[float, int]], first_beat_s: float = 0.3, **kw
) -> Tuple[np.ndarray, Reference]:
    """segments = [(bpm, n_beats), ...] with an instantaneous tempo step between them."""
    times: List[float] = []
    t = first_beat_s
    for bpm, n in segments:
        for _ in range(n):
            times.append(t)
            t += 60.0 / bpm
    return render(times, **kw)


def six_eight(bpm_dotted_quarter: float = 80.0, bars: int = 24, first_beat_s: float = 0.3, **kw):
    """6/8 felt in two (dotted-quarter pulses, triplet sub-division)."""
    period = 60.0 / bpm_dotted_quarter
    return render(first_beat_s + period * np.arange(bars * 2), beats_per_bar=2, compound=True, **kw)


def structured(bpm: float = 120.0, bars: int = 16, quiet_bars=(9, 12), first_beat_s: float = 0.4, sr: int = 44100, seed: int = 0, **kw):
    """
    A clip with a clear breakdown: bars in ``quiet_bars`` (1-based, inclusive) are a sparse, quiet
    version of the groove (kick only at low level, no hats/snare). Returns (y, ref).
    """
    period = 60.0 / bpm
    y, ref = constant_tempo(bpm, first_beat_s + bars * 4 * period + 0.2, first_beat_s=first_beat_s, sr=sr, seed=seed, **kw)
    lo = int((first_beat_s + (quiet_bars[0] - 1) * 4 * period) * sr)
    hi = int((first_beat_s + quiet_bars[1] * 4 * period) * sr)
    seg = y[lo:hi].astype(np.float64)
    # keep only the low band (the kick) and attenuate: a sparse, quiet breakdown
    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, 150.0, btype="low", fs=sr, output="sos")
    y[lo:hi] = (sosfiltfilt(sos, seg) * 0.25).astype(np.float32)
    return y, ref


def _saw_bass(sr: int, midi: int, dur: float) -> np.ndarray:
    """A plucky filtered saw: a bass note with a known MIDI pitch."""
    from scipy.signal import butter, sosfilt

    f = 440.0 * 2 ** ((midi - 69) / 12)
    n = int(dur * sr)
    t = np.arange(n) / sr
    saw = 2 * ((t * f) % 1.0) - 1
    sos = butter(2, min(900.0, sr / 2 - 100), "low", fs=sr, output="sos")
    env = np.minimum(1.0, t / 0.005) * np.exp(-t * 2.2) * np.minimum(1.0, (dur - t) / 0.03)
    return sosfilt(sos, saw) * env


def music(bpm: float = 110.0, bars: int = 4, first_beat_s: float = 0.4, sr: int = 44100, seed: int = 0, bass_line=(40, 43, 45, 43)):
    """
    Drums + bass with exact ground truth. Returns (y, truth) where truth =
    {"drums": [(t, gm_pitch)], "bass": [(t, dur, midi)], "beats": [...], "downbeats": [...], "bpm", "bars"}.
    Drums: kick on 1 and the 'and' of 2, snare on 2 and 4, hats on 8ths. Bass: two notes per bar.
    """
    rng = np.random.default_rng(seed)
    period = 60.0 / bpm
    n_beats = bars * 4
    beats = first_beat_s + period * np.arange(n_beats)
    y = np.zeros(int((beats[-1] + 2 * period + 0.5) * sr))
    kick, snare, hat = _kick(sr), _snare(sr, rng), _hat(sr, rng)
    drums = []
    for b in range(n_beats):
        pos = b % 4
        t = beats[b]
        if pos == 0:
            _place(y, kick, t, sr, 1.0); drums.append((t, 36))
        if pos == 1:
            _place(y, snare, t, sr, 0.7); drums.append((t, 38))
            tk = t + period * 0.5
            _place(y, kick, tk, sr, 0.8); drums.append((tk, 36))
        if pos == 3:
            _place(y, snare, t, sr, 0.7); drums.append((t, 38))
        for k in range(2):
            th = t + period * k / 2
            _place(y, hat, th, sr, 0.4 if k == 0 else 0.25); drums.append((th, 42))
    bass = []
    for bar in range(bars):
        for j, off in enumerate((0, 2)):
            midi = bass_line[(bar * 2 + j) % len(bass_line)]
            t = beats[bar * 4 + off]
            d = period * 1.8
            _place(y, _saw_bass(sr, midi, d), t, sr, 0.7)
            bass.append((t, d, midi))
    y /= max(1e-9, np.abs(y).max()) / 0.85
    drums.sort()
    return y.astype(np.float32), dict(drums=drums, bass=bass, beats=beats, downbeats=beats[::4], bpm=bpm, bars=bars)

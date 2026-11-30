"""
Measured section finding for ambiguous requests like "chop out the boring part".

"Boring" has no measured meaning, so we DEFINE it (and say so every time it is used):

    boring = the run of consecutive interior bars with the lowest combined
             loudness (RMS, dB) and onset activity (mean spectral-flux novelty),
             each z-scored across the track's bars.

It is only offered as a confident answer when that run sits clearly below the
rest (>= ``MIN_CONTRAST`` standard deviations under the average bar). Otherwise
the caller must ASK the user, listing the candidates. The first and last
``EDGE_BARS`` bars are never proposed (intros/outros are quiet by design).

Pure signal processing, no LLM: the LLM may *request* this, never invent the bars.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from . import grid as G
from .io import analysis_copy
from .schemas import BeatGrid

EDGE_BARS = 2
MIN_BARS_FOR_STRUCTURE = 8
MIN_CONTRAST = 0.75  # std-devs below the average bar
# z-scoring always manufactures a spread (even a perfectly uniform track has a "lowest" window),
# so the contrast must ALSO be a real, absolute drop vs the median bar:
MIN_DROP_DB = 3.0  # window at least this much quieter than the median bar, or
MIN_ACTIVITY_DROP = 0.25  # ... this fraction less onset activity

HEURISTIC = (
    "lowest combined loudness (RMS) and onset activity (spectral flux) over {w} consecutive interior bars, "
    "z-scored across the track's bars"
)


@dataclass
class Candidate:
    bar_lo: int
    bar_hi: int
    contrast: float  # std-devs below the average bar (higher = more clearly boring)
    rms_db: float
    activity: float
    drop_db: float  # how much quieter than the median bar
    activity_drop: float  # fraction less onset activity than the median bar
    t_start: float
    t_end: float


@dataclass
class BoringResult:
    confident: bool
    best: Optional[Candidate]
    candidates: List[Candidate] = field(default_factory=list)
    heuristic: str = ""
    reason: str = ""
    window_bars: int = 0


def bar_features(audio: np.ndarray, sr: int, grid: BeatGrid):
    """Per-bar (rms_db, activity) arrays, index 0 = bar 1."""
    import librosa

    nb = G.n_bars(grid)
    y22 = analysis_copy(audio, sr)
    hop = 512
    env = librosa.onset.onset_strength(y=y22, sr=22050, hop_length=hop)
    mono = audio if audio.ndim == 1 else audio.mean(axis=1)
    rms, act = [], []
    for b in range(1, nb + 1):
        i0 = G.bar_first_beat(grid, b)
        i1 = G.bar_last_beat(grid, b) + 1
        t0 = grid.beats[i0].t
        t1 = grid.beats[i1].t if i1 < len(grid.beats) else grid.duration_s
        seg = mono[int(t0 * sr) : int(t1 * sr)]
        rms.append(20 * np.log10(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-12) + 1e-9) if len(seg) else -120.0)
        f0, f1 = int(t0 * 22050 / hop), max(int(t0 * 22050 / hop) + 1, int(t1 * 22050 / hop))
        act.append(float(env[f0:f1].mean()) if f1 <= len(env) or f0 < len(env) else 0.0)
    return np.array(rms), np.array(act)


def _z(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def find_boring_section(audio: np.ndarray, grid: BeatGrid, window_bars: Optional[int] = None, top_k: int = 3) -> BoringResult:
    nb = G.n_bars(grid)
    w = window_bars or max(2, min(4, nb // 4))
    heur = HEURISTIC.format(w=w)
    if nb < MIN_BARS_FOR_STRUCTURE:
        return BoringResult(False, None, [], heur, f"only {nb} bars: too short to tell a section from the rest", w)
    rms, act = bar_features(audio, grid.sample_rate, grid)
    score = 0.5 * (_z(rms) + _z(act))  # low = boring
    lo_bound, hi_bound = EDGE_BARS, nb - EDGE_BARS  # 0-based bar index range [lo_bound, hi_bound)
    wins = []
    for i in range(lo_bound, hi_bound - w + 1):
        wins.append((float(score[i : i + w].mean()), i))
    if not wins:
        return BoringResult(False, None, [], heur, "no interior window of that size", w)
    wins.sort()
    chosen, taken = [], np.zeros(nb, bool)
    for m, i in wins:
        if taken[i : i + w].any():
            continue
        taken[i : i + w] = True
        b0, b1 = i + 1, i + w
        t0 = grid.beats[G.bar_first_beat(grid, b0)].t
        e1 = G.bar_last_beat(grid, b1) + 1
        t1 = grid.beats[e1].t if e1 < len(grid.beats) else grid.duration_s
        w_rms, w_act = float(rms[i : i + w].mean()), float(act[i : i + w].mean())
        chosen.append(
            Candidate(
                b0, b1, round(-m / (score.std() + 1e-9), 2), round(w_rms, 1), round(w_act, 3),
                round(float(np.median(rms)) - w_rms, 1), round(1 - w_act / (float(np.median(act)) + 1e-9), 2),
                round(t0, 3), round(t1, 3),
            )
        )
        if len(chosen) >= top_k:
            break
    best = chosen[0]
    real_drop = best.drop_db >= MIN_DROP_DB or best.activity_drop >= MIN_ACTIVITY_DROP
    ok = bool(best.contrast >= MIN_CONTRAST and real_drop)
    reason = (
        f"bars {best.bar_lo}–{best.bar_hi} are {best.drop_db:.1f} dB quieter and {best.activity_drop:.0%} less active than the median bar "
        f"({best.contrast:.1f} std-devs below average)"
        if ok
        else f"no section clearly stands out (best is bars {best.bar_lo}–{best.bar_hi}: {best.drop_db:.1f} dB quieter, "
        f"{best.activity_drop:.0%} less active than the median bar)"
    )
    return BoringResult(ok, best, chosen, heur, reason, w)

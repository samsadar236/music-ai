"""
Kick-onset detection & sync verifier.

Detect kick onsets in A and stretched-B (low-band onset detector), match
nearest pairs over the overlap, return median/max offset for the sync accuracy
report (targets: median <= 5 ms, max <= 15 ms).

The detector is deliberately simple and *identical* for both signals, so any
systematic detector bias cancels in the A-vs-B offset. Onset time is the point
where the low-band energy envelope first reaches 25 % of the transient's peak,
walked back at sample resolution (not a frame grid), so it can resolve the
millisecond offsets we're verifying.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

MATCH_TOL_S = 0.030  # a B kick further than this from every A kick is "unmatched", not an offset


@dataclass
class KickOffsets:
    median_ms: float
    max_ms: float
    n_matched: int
    n_a: int
    n_b: int
    offsets_ms: List[float] = field(default_factory=list)  # signed, b - a

    @property
    def matched_fraction(self) -> float:
        return self.n_matched / self.n_a if self.n_a else 0.0


def _mono(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    return y if y.ndim == 1 else y.mean(axis=1)


def kick_onsets(y: np.ndarray, sr: int, fmax: float = 150.0, min_gap_s: float = 0.15, rel_height: float = 0.3) -> np.ndarray:
    """Kick onset times (seconds) from the sub-``fmax`` band."""
    from scipy.signal import butter, find_peaks, sosfiltfilt

    x = _mono(y)
    if len(x) < sr // 10:
        return np.array([])
    sos = butter(4, fmax, btype="low", fs=sr, output="sos")
    low = sosfiltfilt(sos, x)  # zero-phase: no filter delay to bias the onset
    win = max(1, int(0.004 * sr))
    env = np.sqrt(np.convolve(low * low, np.ones(win) / win, mode="same"))
    top = np.percentile(env, 99.5)
    if top <= 1e-6:
        return np.array([])
    peaks, props = find_peaks(env, height=rel_height * top, distance=max(1, int(min_gap_s * sr)))
    out = []
    for p, h in zip(peaks, props["peak_heights"]):
        lo = max(0, p - int(0.08 * sr))
        seg = env[lo : p + 1]
        below = np.where(seg < 0.25 * h)[0]
        i = lo + (below[-1] + 1 if len(below) else 0)
        out.append(i / sr)
    return np.array(out)


def match_offsets(a_on: np.ndarray, b_on: np.ndarray, tol_s: float = MATCH_TOL_S) -> KickOffsets:
    offs = []
    for t in a_on:
        if len(b_on) == 0:
            break
        j = int(np.argmin(np.abs(b_on - t)))
        d = b_on[j] - t
        if abs(d) <= tol_s:
            offs.append(d * 1000.0)
    if not offs:
        return KickOffsets(float("nan"), float("nan"), 0, len(a_on), len(b_on))
    a = np.abs(offs)
    return KickOffsets(float(np.median(a)), float(a.max()), len(offs), len(a_on), len(b_on), [round(o, 3) for o in offs])


def kick_offsets(a: np.ndarray, b_stretched: np.ndarray, sr: int, tol_s: float = MATCH_TOL_S) -> KickOffsets:
    """
    Median / max |kick offset| (ms) between ``a`` and ``b_stretched`` (same timeline & rate).
    Always read it with ``n_matched``/``matched_fraction``: a B kick farther than ``tol_s``
    from every A kick is dropped, so a badly misaligned pair would otherwise look "perfect".
    """
    return match_offsets(kick_onsets(a, sr), kick_onsets(b_stretched, sr), tol_s)

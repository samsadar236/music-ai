"""
Click-free joins for the Part 2 apply engine.

* **Zero-crossing snap** - a cut is nudged (<= ``snap_ms``) to where the signal is
  near zero. Both sides of a join are shifted by the SAME amount (a joint snap),
  so the music's timeline - and therefore every beat position - is preserved
  exactly: we cut at ``a + d`` in the outgoing audio and resume at ``b + d`` in the
  incoming audio, instead of moving the two cut points independently (which would
  stretch the beat spacing across the join by up to 2 * snap_ms).
* **Short equal-power crossfade** (default 8 ms, within the 5-10 ms the docs call for),
  centred on the join and built from audio "handles" on either side of the cut, so
  the output length is exactly the sum of the pieces: nothing shifts later. Where a cut
  sits at a file edge there is no handle to cross-fade with (e.g. looping the whole clip),
  so both sides dip to zero in place instead - still click-free, timeline still exact.
* Sample rate, channel layout and dtype are untouched; bit depth is applied at write time.

``splice_pieces`` is pure (arrays in, arrays out) and LLM-free.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np

DEFAULT_FADE_MS = 8.0  # docs ask for ~5-10 ms; longer = smoother (slope ~ level difference / window)
DEFAULT_SNAP_MS = 3.0


@dataclass
class PieceMap:
    """Where one source range landed: source [src_start, src_end) -> output starting at out_start (samples)."""

    src_start: int
    src_end: int
    out_start: int

    @property
    def length(self) -> int:
        return self.src_end - self.src_start


@dataclass
class SpliceResult:
    audio: np.ndarray
    pieces: List[PieceMap]
    joins: List[int] = field(default_factory=list)  # output sample index of each join
    fade_samples: int = 0


def _mono(y: np.ndarray) -> np.ndarray:
    return y if y.ndim == 1 else y.mean(axis=1)


def snap_to_zero_crossing(y: np.ndarray, idx: int, sr: int, max_search_ms: float = DEFAULT_SNAP_MS) -> int:
    """Nearest sample index to ``idx`` (within the window) where the signal changes sign; ``idx`` if none."""
    x = _mono(y)
    n = len(x)
    w = int(sr * max_search_ms / 1000)
    lo, hi = max(1, idx - w), min(n - 1, idx + w)
    if hi <= lo:
        return int(idx)
    seg = x[lo - 1 : hi + 1]
    cross = np.where(np.signbit(seg[:-1]) != np.signbit(seg[1:]))[0]
    if len(cross) == 0:
        return int(idx)
    cand = lo + cross  # crossing sits between cand-1+1.. i.e. at sample `cand`
    return int(cand[np.argmin(np.abs(cand - idx))])


def _joint_shift(y: np.ndarray, a: int, b: int, sr: int, snap_ms: float, limit: int) -> int:
    """
    Shift d (|d| <= window) minimising |x[a+d]| + |x[b+d]|, so both sides of the join are
    near a zero crossing at once. 0 if there is no usable signal.
    """
    x = _mono(y)
    w = min(int(sr * snap_ms / 1000), limit)
    if w <= 0:
        return 0
    d = np.arange(-w, w + 1)
    ia, ib = np.clip(a + d, 0, len(x) - 1), np.clip(b + d, 0, len(x) - 1)
    # prefer true sign changes (zero crossings) by using the smaller neighbour magnitude
    ia2, ib2 = np.clip(ia + 1, 0, len(x) - 1), np.clip(ib + 1, 0, len(x) - 1)
    cost = np.minimum(np.abs(x[ia]), np.abs(x[ia2])) + np.minimum(np.abs(x[ib]), np.abs(x[ib2]))
    if cost.max() < 1e-9:
        return 0
    # tie-break towards the smallest shift
    cost = cost + 1e-9 * np.abs(d)
    return int(d[int(np.argmin(cost))])


def splice_pieces(
    y: np.ndarray,
    ranges: Sequence[Tuple[int, int]],
    sr: int,
    fade_ms: float = DEFAULT_FADE_MS,
    snap_ms: float = DEFAULT_SNAP_MS,
    snap: bool = True,
) -> SpliceResult:
    """
    Concatenate ``y[s:e]`` for each (s, e) in ``ranges`` (output order), joining with a
    jointly zero-crossing-snapped, equal-power crossfade. Adjacent source ranges
    (e_j == s_{j+1}) are merged - no join, no processing.
    """
    n = len(y)
    merged: List[List[int]] = []
    for s, e in ranges:
        s, e = int(max(0, min(s, n))), int(max(0, min(e, n)))
        if e <= s:
            continue
        if merged and merged[-1][1] == s:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    if not merged:
        return SpliceResult(y[:0].copy(), [], [], 0)

    h = max(1, int(round(sr * fade_ms / 1000 / 2)))  # half-window in samples
    W = int(sr * snap_ms / 1000)
    deltas: List[int] = []
    for j in range(len(merged) - 1):
        a, b = merged[j][1], merged[j + 1][0]
        shortest = min(merged[j][1] - merged[j][0], merged[j + 1][1] - merged[j + 1][0])
        # a joint snap needs audio handles on both sides of both cut points
        roomy = snap and a + h + W <= n and b - h - W >= 0 and shortest // 4 - h > 0
        d = _joint_shift(y, a, b, sr, snap_ms, shortest // 4 - h) if roomy else 0
        deltas.append(int(d))
    eff = [list(m) for m in merged]
    for j, d in enumerate(deltas):
        eff[j][1] += d
        eff[j + 1][0] += d

    lengths = [e - s for s, e in eff]
    out = np.concatenate([y[s:e] for s, e in eff], axis=0).astype(np.float64, copy=True)
    pieces, joins, pos = [], [], 0
    for (s, e), ln in zip(eff, lengths):
        pieces.append(PieceMap(s, e, pos))
        pos += ln
    for j in range(len(eff) - 1):
        p = pieces[j + 1].out_start  # join position in the output
        a_end, b_start = eff[j][1], eff[j + 1][0]
        hh = min(h, lengths[j] // 2, lengths[j + 1] // 2)
        joins.append(p)
        if hh < 1:
            continue
        t = (np.arange(2 * hh) + 0.5) / (2 * hh)  # 0..1 across the window
        if a_end + hh <= n and b_start - hh >= 0:
            # true crossfade built from audio on both sides of both cuts (length-preserving)
            w_out, w_in = np.cos(0.5 * np.pi * t), np.sin(0.5 * np.pi * t)
            if y.ndim == 2:
                w_out, w_in = w_out[:, None], w_in[:, None]
            a_ext = y[a_end - hh : a_end + hh].astype(np.float64)
            b_ext = y[b_start - hh : b_start + hh].astype(np.float64)
            out[p - hh : p + hh] = a_ext * w_out + b_ext * w_in
        else:
            # a cut at a file edge (e.g. looping the whole clip) has no audio beyond it to
            # cross-fade with: dip both sides to zero in place - still click-free, timeline untouched
            ramp = np.sin(0.5 * np.pi * (np.arange(hh) + 0.5) / hh)
            if y.ndim == 2:
                ramp = ramp[:, None]
            out[p - hh : p] *= ramp[::-1]
            out[p : p + hh] *= ramp
    return SpliceResult(out.astype(y.dtype, copy=False), pieces, joins, 2 * h)


# ------------------------------------------------------------ envelopes
def _shape(m: int, curve: str) -> np.ndarray:
    """Rising 0 -> 1 curve over ``m`` samples."""
    t = (np.arange(m) + 0.5) / max(1, m)
    if curve == "linear":
        return t
    if curve == "cosine":  # raised cosine: smooth start and end
        return 0.5 - 0.5 * np.cos(np.pi * t)
    if curve == "equal_power":  # pairs with its mirror so power is constant
        return np.sin(0.5 * np.pi * t)
    raise ValueError(f"unknown curve {curve!r}")


def apply_fade(y: np.ndarray, start: int, end: int, direction: str, curve: str = "cosine") -> np.ndarray:
    """
    Fade ``y[start:end]`` in (0 -> 1) or out (1 -> 0). A fade OUT is a fade to silence, so
    it holds silence after ``end``; a fade IN is silent before ``start``.
    """
    out = y.astype(np.float64, copy=True)
    start, end = max(0, start), min(len(y), end)
    if end <= start:
        return y.copy()
    up = _shape(end - start, curve)
    env = up if direction == "in" else up[::-1]
    if y.ndim == 2:
        env = env[:, None]
    out[start:end] *= env
    if direction == "out":
        out[end:] = 0.0
    else:
        out[:start] = 0.0
    return out.astype(y.dtype, copy=False)


def apply_gain(y: np.ndarray, start: int, end: int, gain_db: float, sr: int, ramp_ms: float = 5.0) -> np.ndarray:
    """Scale ``y[start:end]`` by ``gain_db``; the gain ramps in/out over ``ramp_ms`` inside the range (no clicks)."""
    start, end = max(0, start), min(len(y), end)
    if end <= start:
        return y.copy()
    g = 10 ** (gain_db / 20.0)
    env = np.ones(len(y))
    env[start:end] = g
    r = min(int(sr * ramp_ms / 1000), (end - start) // 2)
    if r > 0:
        env[start : start + r] = np.linspace(1.0, g, r)
        env[end - r : end] = np.linspace(g, 1.0, r)
    if y.ndim == 2:
        env = env[:, None]
    return (y.astype(np.float64) * env).astype(y.dtype, copy=False)

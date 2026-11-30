"""
Two-track sync (Part 1). Per-bar beat-match, not a single global ratio.

Method (verified against pyCrossfade + Vande Veire & De Bie 2018):
1. From grid_A, grid_B get downbeat/beat times.
2. Pick overlap: A's bars [anchor_bar ..] for ``overlap_s`` seconds, B's first bars.
3. Build a time-map mapping every beat of B onto A's corresponding beat time;
   pyrubberband.timemap_stretch(B) -> phase-locks B to A's grid (pitch preserved).
   Collapses to a near-uniform stretch for constant-tempo clips.
4. Sample-level anchor: B's first downbeat is cropped to sample 0 of the stretch
   and placed at A's anchor-bar downbeat sample, so both downbeats share one sample.
5. Render the overlap = A[overlap] + B_stretched[overlap] (with headroom).
6. Verify kick-onset median/max offset (onsets.py).

Nothing here measures tempo or beats: both grids are consumed as-is.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .grid import bar_first_beat, beat_times, beats_per_bar, n_bars
from .io import write_audio
from .onsets import MATCH_TOL_S, KickOffsets, kick_offsets
from .schemas import BeatGrid, SyncReport

MIX_GAIN = 0.7  # headroom for summing two full-scale signals
# Rubber Band "crisp 6" (short windows, transient-preserving). Measured on a synthetic
# 124<-128 bpm sync: median 1.6 ms / max 3.5 ms kick offset vs 3.4 / 6.9 ms for the
# default and a constant ~-15 ms for the R3 `--fine` engine. See DECISIONS.md.
DEFAULT_RBARGS = {"-c": "6"}
MIN_MATCH_FRACTION = 0.8


class SyncError(ValueError):
    """Sync is impossible as requested (bad anchor bar, too few beats, ...)."""

    def __init__(self, message: str, code: str = "SYNC_ERROR", recovery: Optional[List[str]] = None):
        super().__init__(message)
        self.code, self.recovery = code, recovery or []


@dataclass
class SyncResult:
    mix: np.ndarray
    a_segment: np.ndarray
    b_stretched: np.ndarray
    sr: int
    report: SyncReport
    kicks: KickOffsets
    ratios: np.ndarray
    n_beats_mapped: int
    warnings: List[str] = field(default_factory=list)


def _match_format(b: np.ndarray, sr_b: int, sr: int, channels: Optional[int]) -> np.ndarray:
    b = np.asarray(b, dtype=np.float32)
    if sr_b != sr:
        import soxr

        b = soxr.resample(b, sr_b, sr).astype(np.float32)
    b_ch = 1 if b.ndim == 1 else b.shape[1]
    want = 1 if channels is None else channels
    if b_ch != want:
        mono = b if b.ndim == 1 else b.mean(axis=1)
        b = mono if want == 1 else np.tile(mono[:, None], (1, want))
    return b


def build_time_map(tA: np.ndarray, tB: np.ndarray, sr: int, d_a: int, d_b: int, K: int):
    """Per-beat (src_sample, dst_sample) pairs mapping B's beats d_b..d_b+K onto A's d_a..d_a+K."""
    src = np.rint((tB[d_b : d_b + K + 1] - tB[d_b]) * sr).astype(np.int64)
    dst = np.rint((tA[d_a : d_a + K + 1] - tA[d_a]) * sr).astype(np.int64)
    return [(int(s), int(d)) for s, d in zip(src, dst)]


def sync(
    a: np.ndarray,
    grid_a: BeatGrid,
    b: np.ndarray,
    grid_b: BeatGrid,
    anchor_bar: int = 1,
    overlap_s: float = 60,
    out_path=None,
    rbargs: Optional[Dict[str, str]] = None,
) -> SyncResult:
    """Beat-match B (slave) to A (master) from A's ``anchor_bar`` and render the overlap."""
    import pyrubberband as pyrb

    sr = grid_a.sample_rate
    if n_bars(grid_a) < 1 or n_bars(grid_b) < 1:
        raise SyncError("both tracks need at least one bar in their grid", "GRID_EMPTY")
    if not (1 <= anchor_bar <= n_bars(grid_a)):
        raise SyncError(
            f"anchor bar {anchor_bar} is outside track A's bars 1-{n_bars(grid_a)}",
            "ANCHOR_OUT_OF_RANGE",
            [f"Pick an anchor bar within 1-{n_bars(grid_a)}"],
        )
    tA, tB = beat_times(grid_a), beat_times(grid_b)
    d_a, d_b = bar_first_beat(grid_a, anchor_bar), bar_first_beat(grid_b, 1)
    tA0 = tA[d_a]
    warnings: List[str] = []

    # how many beats of A fit in the overlap (+1 to reach the boundary beat)
    end_a = min(tA0 + overlap_s, grid_a.duration_s)
    M = int(np.searchsorted(tA[d_a:], end_a, side="right"))  # beats with t <= end_a
    K = min(M, len(tA) - d_a - 1, len(tB) - d_b - 1)
    if K < 2:
        raise SyncError(
            "not enough beats after the anchor to build an overlap",
            "OVERLAP_TOO_SHORT",
            ["Choose an earlier anchor bar", "Use longer clips"],
        )
    if grid_a.time_signature != grid_b.time_signature or beats_per_bar(grid_a) != beats_per_bar(grid_b):
        warnings.append(
            f"time signatures differ (A {grid_a.time_signature}, B {grid_b.time_signature}): beats are locked, bars may not line up musically"
        )

    channels = None if a.ndim == 1 else a.shape[1]
    b = _match_format(b, grid_b.sample_rate, sr, channels)
    if grid_b.sample_rate != sr:
        warnings.append(f"B resampled {grid_b.sample_rate}->{sr} Hz to match A")

    tmap = build_time_map(tA, tB, sr, d_a, d_b, K)
    base = int(round(tB[d_b] * sr))  # sample-level downbeat anchor in B
    end_src = base + tmap[-1][0]
    b_crop = b[base:end_src]
    if len(b_crop) != tmap[-1][0]:  # B ran short of its own last mapped beat
        tmap = [(s, d) for s, d in tmap if s <= len(b_crop)]
        tmap[-1] = (len(b_crop), tmap[-1][1])
        warnings.append("B shorter than its grid; overlap truncated")
    ratios = np.array([(tmap[i + 1][1] - tmap[i][1]) / (tmap[i + 1][0] - tmap[i][0]) for i in range(len(tmap) - 1)])

    b_st = pyrb.timemap_stretch(b_crop, sr, tmap, rbargs=dict(DEFAULT_RBARGS if rbargs is None else rbargs))
    target = tmap[-1][1]
    if len(b_st) < target:
        pad = np.zeros((target - len(b_st),) + b_st.shape[1:], dtype=b_st.dtype)
        b_st = np.concatenate([b_st, pad])
    b_st = b_st[:target]

    sA0 = int(round(tA0 * sr))
    L = min(int(round(overlap_s * sr)), len(b_st), len(a) - sA0)
    a_seg = np.asarray(a[sA0 : sA0 + L], dtype=np.float32)
    b_seg = b_st[:L].astype(np.float32)
    if L < int(round(overlap_s * sr)):
        warnings.append(f"overlap is {L / sr:.1f}s (< requested {overlap_s}s): a track ran out of beats")
    mix = (a_seg + b_seg) * MIX_GAIN
    peak = float(np.abs(mix).max()) if len(mix) else 0.0
    if peak > 0.99:
        mix = mix * (0.99 / peak)

    kicks = kick_offsets(a_seg, b_seg, sr)
    if kicks.matched_fraction < MIN_MATCH_FRACTION:
        warnings.append(
            f"only {kicks.n_matched}/{kicks.n_a} A-kicks have a B-kick within {MATCH_TOL_S * 1000:.0f} ms: "
            "the offset figures cover few kicks (kick patterns may differ, or the sync is off)"
        )
    local_b = 60.0 / np.diff(tB[d_b : d_b + K + 1])
    local_a = 60.0 / np.diff(tA[d_a : d_a + K + 1])
    summary = (
        f"B {np.median(local_b):.2f} -> {np.median(local_a):.2f} bpm via per-beat time-map "
        f"(stretch x{ratios.mean():.4f}, per-beat {ratios.min():.4f}-{ratios.max():.4f}); "
        f"{K} beats of B phase-locked to A from bar {anchor_bar}; B bar 1 downbeat on A's bar-{anchor_bar} downbeat sample {sA0}; pitch preserved; kick offsets over {kicks.n_matched}/{kicks.n_a} matched kicks"
    )
    path = ""
    if out_path is not None:
        path = str(write_audio(out_path, mix, sr, grid_a.bit_depth))
    report = SyncReport(
        stretch_summary=summary,
        kick_offset_median_ms=round(kicks.median_ms, 3),
        kick_offset_max_ms=round(kicks.max_ms, 3),
        overlap_path=path,
    )
    return SyncResult(mix, a_seg, b_seg, sr, report, kicks, ratios, K, warnings)

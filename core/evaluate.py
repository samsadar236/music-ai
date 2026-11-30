"""
Evaluation (mir_eval). One results row per clip.

- mir_eval.beat.f_measure (+-70 ms) for beats.
- downbeat F-measure (+-70 ms) - same metric applied to the downbeat lists.
- grid drift: max |grid_beat - ref_beat| over the clip (matched beats only; the
  matched fraction is reported alongside so a missing region can't hide).
Reports must match the files - never claim a target you did not measure.

We evaluate the WHOLE clip: unlike mir_eval's MIREX-style ``evaluate()`` we do
not discard the first 5 seconds (stricter, and our clips are short).
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .grid import beat_times, downbeat_times
from .schemas import BeatGrid, GridEvalRow

F_TOLERANCE_S = 0.07


def _f(ref: np.ndarray, est: np.ndarray) -> float:
    import mir_eval

    ref, est = np.sort(np.asarray(ref, float)), np.sort(np.asarray(est, float))
    if len(ref) == 0 or len(est) == 0:
        return 0.0
    return float(mir_eval.beat.f_measure(ref, est, f_measure_threshold=F_TOLERANCE_S))


def drift_stats(est_beats: Sequence[float], ref_beats: Sequence[float]) -> Dict[str, float]:
    """Signed nearest-beat offsets of ``est`` vs ``ref`` within the 70 ms matching window."""
    est = np.sort(np.asarray(est_beats, float))
    ref = np.sort(np.asarray(ref_beats, float))
    if len(est) == 0 or len(ref) == 0:
        return dict(max_ms=float("nan"), mean_ms=float("nan"), matched_fraction=0.0)
    j = np.clip(np.searchsorted(est, ref), 1, len(est) - 1)
    left, right = est[j - 1], est[j]
    nearest = np.where(np.abs(ref - left) <= np.abs(ref - right), left, right)
    off = nearest - ref
    ok = np.abs(off) <= F_TOLERANCE_S
    if not ok.any():
        return dict(max_ms=float("nan"), mean_ms=float("nan"), matched_fraction=0.0)
    return dict(
        max_ms=float(np.abs(off[ok]).max() * 1000),
        mean_ms=float(off[ok].mean() * 1000),
        matched_fraction=float(ok.mean()),
    )


def evaluate_grid(
    grid: BeatGrid,
    ref_beats: Sequence[float],
    ref_downbeats: Sequence[float],
    clip_id: str = "",
    analysis_time_s: float = 0.0,
) -> GridEvalRow:
    est_b, est_d = beat_times(grid), downbeat_times(grid)
    return GridEvalRow(
        clip_id=clip_id,
        beat_f_measure=round(_f(np.asarray(ref_beats), est_b), 4),
        downbeat_f_measure=round(_f(np.asarray(ref_downbeats), est_d), 4),
        max_drift_ms=round(drift_stats(est_b, ref_beats)["max_ms"], 3),
        analysis_time_s=round(float(analysis_time_s), 3),
    )


def format_row(row: GridEvalRow) -> str:
    return (
        f"{row.clip_id or '-':<24} beatF={row.beat_f_measure:.3f}  downbeatF={row.downbeat_f_measure:.3f}  "
        f"drift={row.max_drift_ms:.2f}ms  analysis={row.analysis_time_s:.1f}s"
    )

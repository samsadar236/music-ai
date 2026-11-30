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
    """
    Nearest-beat offsets of ``est`` vs ``ref`` within the 70 ms matching window.
    ``max_ms`` is the schema's drift (max |offset|); ``phase_offset_ms`` (median signed
    offset) and ``detrended_max_ms`` (max |offset - median|) split out the constant part.
    """
    est = np.sort(np.asarray(est_beats, float))
    ref = np.sort(np.asarray(ref_beats, float))
    nan = dict(max_ms=float("nan"), mean_ms=float("nan"), matched_fraction=0.0, phase_offset_ms=float("nan"), detrended_max_ms=float("nan"))
    if len(est) == 0 or len(ref) == 0:
        return nan
    j = np.clip(np.searchsorted(est, ref), 1, len(est) - 1)
    left, right = est[j - 1], est[j]
    nearest = np.where(np.abs(ref - left) <= np.abs(ref - right), left, right)
    off = nearest - ref
    ok = np.abs(off) <= F_TOLERANCE_S
    if not ok.any():
        return nan
    o = off[ok] * 1000
    return dict(
        max_ms=float(np.abs(o).max()),  # the schema's max_drift_ms: max |grid_beat - ref_beat|
        mean_ms=float(o.mean()),
        matched_fraction=float(ok.mean()),
        # decomposition: a constant phase offset (tracker/annotation convention) is not drift
        phase_offset_ms=float(np.median(o)),
        detrended_max_ms=float(np.abs(o - np.median(o)).max()),
    )


def evaluate_times(
    est_beats: Sequence[float],
    est_downbeats: Sequence[float],
    ref_beats: Sequence[float],
    ref_downbeats: Sequence[float],
    clip_id: str = "",
    analysis_time_s: float = 0.0,
) -> GridEvalRow:
    """Score any beat/downbeat lists (raw tracker output or a grid) against a reference."""
    return GridEvalRow(
        clip_id=clip_id,
        beat_f_measure=round(_f(np.asarray(ref_beats), np.asarray(est_beats)), 4),
        downbeat_f_measure=round(_f(np.asarray(ref_downbeats), np.asarray(est_downbeats)), 4),
        max_drift_ms=round(drift_stats(est_beats, ref_beats)["max_ms"], 3),
        analysis_time_s=round(float(analysis_time_s), 3),
    )


def evaluate_grid(
    grid: BeatGrid,
    ref_beats: Sequence[float],
    ref_downbeats: Sequence[float],
    clip_id: str = "",
    analysis_time_s: float = 0.0,
) -> GridEvalRow:
    return evaluate_times(beat_times(grid), downbeat_times(grid), ref_beats, ref_downbeats, clip_id, analysis_time_s)


def format_row(row: GridEvalRow) -> str:
    return (
        f"{row.clip_id or '-':<24} beatF={row.beat_f_measure:.3f}  downbeatF={row.downbeat_f_measure:.3f}  "
        f"drift={row.max_drift_ms:.2f}ms  analysis={row.analysis_time_s:.1f}s"
    )


def load_reference(path):
    """
    Load ground-truth annotations. Accepts ``*.json`` (``{"beats": [...], "downbeats": [...]}``)
    or ``*.beats`` / ``*.txt`` (one beat per line: ``time [position_in_bar]``; position 1 = downbeat).
    Returns ``(beats, downbeats)`` as float arrays.
    """
    import json
    from pathlib import Path

    p = Path(path)
    if p.suffix.lower() == ".json":
        d = json.loads(p.read_text())
        return np.asarray(d["beats"], float), np.asarray(d.get("downbeats", []), float)
    beats, downs = [], []
    for line in p.read_text().splitlines():
        parts = line.replace(",", " ").split()
        if not parts:
            continue
        t = float(parts[0])
        beats.append(t)
        if len(parts) > 1 and float(parts[1]) == 1.0:
            downs.append(t)
    return np.asarray(beats, float), np.asarray(downs, float)

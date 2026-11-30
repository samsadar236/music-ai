"""
Part 1 pipeline: audio file -> cached BeatGrid.

``analyze`` is the ONLY place a tracker runs. Everything downstream (audition,
sync, evals, Part 2) takes the BeatGrid it returns. Results are cached by the
SHA-1 of the audio bytes + tracker name, so reruns skip the slow analysis.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from . import grid as G
from .io import file_fingerprint, load_audio
from .schemas import BeatGrid
from .tracker import BeatTracker, TrackerOutput, get_tracker

DEFAULT_CACHE_DIR = "grid_cache"


@dataclass
class Analysis:
    path: Path
    y: np.ndarray
    sr: int
    bit_depth: int
    grid: BeatGrid
    analysis_time_s: float
    from_cache: bool
    raw: Optional[TrackerOutput] = None  # only present on a fresh (non-cached) run


def analyze(path, tracker="beat_this", cache_dir=DEFAULT_CACHE_DIR, force: bool = False) -> Analysis:
    """Load ``path`` and return its BeatGrid (cached)."""
    path = Path(path)
    tr: BeatTracker = get_tracker(tracker) if isinstance(tracker, str) else tracker
    y, sr, depth, y22 = load_audio(path)
    cpath = G.cache_path(cache_dir, file_fingerprint(path), tr.name)
    meta = cpath.with_suffix(".meta.json")
    if cpath.exists() and not force:
        t = json.loads(meta.read_text()).get("analysis_time_s", 0.0) if meta.exists() else 0.0
        return Analysis(path, y, sr, depth, G.load_grid(cpath), t, True)
    t0 = time.perf_counter()
    raw = tr.track(y22, 22050)
    grid = G.build_grid(
        raw.beat_times, raw.downbeat_times, raw.activations, sr, depth,
        duration_s=len(y) / sr, tracker=tr.name, y_analysis=y22,
    )
    elapsed = time.perf_counter() - t0
    G.save_grid(grid, cpath)
    meta.write_text(json.dumps({"analysis_time_s": round(elapsed, 3), "source": path.name}))
    return Analysis(path, y, sr, depth, grid, elapsed, False, raw)

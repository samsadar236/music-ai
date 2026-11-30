"""
Click audition export (pure consumer of grid.json).

Mix a click on every beat + an ACCENTED (higher-pitched, louder) click on
downbeats onto the original audio. This is how a human verifies the grid in
ten seconds. Uses librosa.clicks(). No new analysis.

The output keeps the source's native sample rate and bit depth.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from .grid import beat_times, downbeat_times
from .io import write_audio
from .schemas import BeatGrid

BEAT_HZ, DOWNBEAT_HZ = 1000.0, 1800.0
BEAT_GAIN, DOWNBEAT_GAIN = 0.35, 0.6
SOURCE_GAIN = 0.8  # leave headroom for the clicks


def render_click_audition(y: np.ndarray, sr: int, grid: BeatGrid) -> np.ndarray:
    """Return ``y`` with clicks mixed in (same shape / sample rate as ``y``)."""
    import librosa

    n = len(y)
    beats = beat_times(grid)
    downs = downbeat_times(grid)
    is_down = np.isin(np.round(beats, 6), np.round(downs, 6))
    plain = beats[~is_down]
    clicks = np.zeros(n, dtype=np.float64)
    if len(plain):
        clicks += BEAT_GAIN * librosa.clicks(times=plain, sr=sr, length=n, click_freq=BEAT_HZ, click_duration=0.05)
    if len(downs):
        clicks += DOWNBEAT_GAIN * librosa.clicks(times=downs, sr=sr, length=n, click_freq=DOWNBEAT_HZ, click_duration=0.06)
    base = np.asarray(y, dtype=np.float64) * SOURCE_GAIN
    mix = base + (clicks if base.ndim == 1 else clicks[:, None])
    peak = np.abs(mix).max()
    if peak > 0.99:
        mix = mix * (0.99 / peak)
    return mix.astype(np.float32)


def export_click_audition(y, sr, grid, out_path, bit_depth: Optional[int] = None) -> Path:
    bit_depth = bit_depth or grid.bit_depth
    return write_audio(out_path, render_click_audition(y, sr, grid), sr, bit_depth)

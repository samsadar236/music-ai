"""
Grid Refiner - the brains of Part 1. Produces the canonical grid.json.

- Constant-vs-variable tempo detection (coefficient of variation of inter-beat
  intervals).
- Constant-tempo model: fit a single (bpm, phase) by least squares, then
  REGENERATE a perfectly regular grid -> this is what hits the <=10 ms drift
  target over 6 minutes. Do NOT store the tracker's jittery raw times.
- Variable-tempo path: segment at the tempo change, keep a piecewise grid.
- Bar / position-in-bar indexing; time-signature inference from downbeat spacing.
- Per-beat confidence from model activations.
- Caches grid.json so reruns skip the slow analysis.
"""

def build_grid(beat_times, downbeat_times, activations, sr, bit_depth):
    """Return a BeatGrid (see schemas.py). TODO."""
    raise NotImplementedError

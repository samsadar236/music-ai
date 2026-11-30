"""
Evaluation (mir_eval). One results row per clip.

- mir_eval.beat.f_measure (+-70 ms) for beats.
- downbeat F-measure (+-70 ms).
- grid drift: max |grid_beat - ref_beat| over the clip.
Reports must match the files - never claim a target you did not measure.
"""

def evaluate_grid(grid, ref_beats, ref_downbeats):
    raise NotImplementedError

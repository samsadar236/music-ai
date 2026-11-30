"""
Two-track sync (Part 1). Per-bar beat-match, not a single global ratio.

Method (verified against pyCrossfade + Vande Veire & De Bie 2018):
1. From grid_A, grid_B get downbeat/beat times.
2. Pick overlap: A's bars [anchor_bar .. anchor_bar+N], B's first N bars.
3. Build a time-map mapping every beat of B onto A's corresponding beat time;
   pyrubberband.timemap_stretch(B) -> phase-locks B to A's grid (pitch preserved).
   Collapses to a near-uniform stretch for constant-tempo clips.
4. Sample-level anchor: snap B's anchor downbeat to A's anchor-bar downbeat sample.
5. Render 60 s overlap = A[overlap] + B_stretched[overlap] (with headroom).
6. Verify kick-onset median/max offset (onsets.py).
"""

def sync(a, grid_a, b, grid_b, anchor_bar=1, overlap_s=60):
    raise NotImplementedError

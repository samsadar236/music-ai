"""
Kick-onset detection & sync verifier.

Detect kick onsets in A and stretched-B (low-band onset detector, or on Demucs
drum stems), match nearest pairs over the overlap, return median/max offset for
the sync accuracy report (targets: median <= 5 ms, max <= 15 ms).
"""

def kick_offsets(a, b_stretched, sr):
    raise NotImplementedError

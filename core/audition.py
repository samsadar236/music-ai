"""
Click audition export (pure consumer of grid.json).

Mix a click on every beat + an ACCENTED (higher-pitched) click on downbeats onto
the original audio. This is how a human verifies the grid in ten seconds.
Uses librosa.clicks(). No new analysis.
"""

def export_click_audition(y, sr, grid, out_path):
    raise NotImplementedError

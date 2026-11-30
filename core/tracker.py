"""
Beat/downbeat tracking behind a swappable interface.

Primary: BeatThisTracker (Beat This!, ISMIR 2024 - SOTA, CPU-friendly).
Baselines for the eval table: MadmomTracker, LibrosaTracker.
Each returns RAW beat times + downbeat times. This is the only place beats are
"detected" - nothing downstream re-analyses.
"""

class BeatTracker:
    def track(self, y, sr):
        """Return (beat_times, downbeat_times, activations). TODO."""
        raise NotImplementedError

class BeatThisTracker(BeatTracker):
    pass  # TODO: wrap beat_this.inference.File2Beats

class MadmomTracker(BeatTracker):
    pass  # TODO: DBNDownBeatTrackingProcessor (baseline / comparison)

class LibrosaTracker(BeatTracker):
    pass  # TODO: librosa.beat.beat_track (documented baseline to beat)

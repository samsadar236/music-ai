"""
Beat/downbeat tracking behind a swappable interface.

Primary: BeatThisTracker (Beat This!, ISMIR 2024 - SOTA, CPU-friendly).
Baselines for the eval table: MadmomTracker, LibrosaTracker.
Each returns RAW beat times + downbeat times. This is the only place beats are
"detected" - nothing downstream re-analyses.

All trackers take the 22.05 kHz mono analysis copy (``core.io.analysis_copy``)
and return a :class:`TrackerOutput`, which unpacks like the original skeleton's
``(beat_times, downbeat_times, activations)`` tuple.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy as np


@dataclass
class Activations:
    """Framewise beat / downbeat probabilities in [0, 1] at ``fps`` frames per second."""

    fps: float
    beat: Optional[np.ndarray] = None
    downbeat: Optional[np.ndarray] = None

    def at(self, times: np.ndarray, which: str = "beat", window_s: float = 0.04) -> np.ndarray:
        """Max activation within +-``window_s`` of each time (the 'activation around a beat')."""
        act = getattr(self, which)
        times = np.asarray(times, dtype=float)
        if act is None or len(act) == 0 or len(times) == 0:
            return np.full(len(times), np.nan)
        w = max(1, int(round(window_s * self.fps)))
        centres = np.round(times * self.fps).astype(int)
        out = np.empty(len(times))
        for i, c in enumerate(centres):
            lo, hi = max(0, c - w), min(len(act), c + w + 1)
            out[i] = act[lo:hi].max() if hi > lo else 0.0
        return out


class TrackerOutput(NamedTuple):
    beat_times: np.ndarray
    downbeat_times: np.ndarray
    activations: Optional[Activations]


class TrackerUnavailable(RuntimeError):
    """The tracker's dependency (or model weights) is missing or broken."""


class BeatTracker:
    name = "base"

    def track(self, y: np.ndarray, sr: int) -> TrackerOutput:
        """Return ``(beat_times, downbeat_times, activations)`` for mono ``y`` at ``sr``."""
        raise NotImplementedError


def _refine_subframe(beats: np.ndarray, downs: np.ndarray, logits: np.ndarray, fps: float):
    """
    Move each picked beat from its 20 ms frame to the parabolic peak of the beat
    logits around it (sub-frame time). Downbeats follow their nearest beat.
    """
    out = beats.copy()
    for i, t in enumerate(beats):
        k0 = int(round(t * fps))
        lo, hi = max(1, k0 - 1), min(len(logits) - 2, k0 + 1)
        if hi < lo:
            continue
        k = lo + int(np.argmax(logits[lo : hi + 1]))
        a, b, c = logits[k - 1], logits[k], logits[k + 1]
        den = a - 2 * b + c
        delta = 0.0 if den >= -1e-9 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        out[i] = (k + delta) / fps
    new_downs = np.array([out[int(np.argmin(np.abs(beats - d)))] for d in downs]) if len(downs) else downs
    return out, np.unique(new_downs)


class BeatThisTracker(BeatTracker):
    """Beat This! (Foscarin et al., ISMIR 2024). Transformer, 50 fps, beats + downbeats."""

    name = "beat_this"

    def __init__(self, checkpoint: str = "final0", device: str = "cpu", subframe: bool = True):
        self.checkpoint = checkpoint
        self.device = device
        self.subframe = subframe  # parabolic peak interpolation (beats are otherwise on a 20 ms grid)
        self._frames = None
        self._post = None

    def _load(self):
        if self._frames is not None:
            return
        try:
            from beat_this.inference import Audio2Frames
            from beat_this.model.postprocessor import Postprocessor
        except Exception as e:  # pragma: no cover - environment dependent
            raise TrackerUnavailable(
                "beat_this is not installed (pip install beat-this); "
                f"import failed: {e}"
            ) from e
        try:
            self._frames = Audio2Frames(checkpoint_path=self.checkpoint, device=self.device)
        except Exception as e:  # pragma: no cover - environment dependent
            raise TrackerUnavailable(
                "Beat This! checkpoint could not be loaded (needs network access to "
                f"cloud.cp.jku.at on first use, or a local path): {e}"
            ) from e
        self._post = Postprocessor(type="minimal", fps=50)

    def track(self, y: np.ndarray, sr: int) -> TrackerOutput:
        self._load()
        import torch

        beat_logits, down_logits = self._frames(np.asarray(y, dtype=np.float32), sr)
        beats, downs = self._post(beat_logits, down_logits)
        if self.subframe and len(beats):
            beats, downs = _refine_subframe(np.asarray(beats, float), np.asarray(downs, float), beat_logits.cpu().numpy(), 50.0)
        act = Activations(
            fps=50.0,
            beat=torch.sigmoid(beat_logits).cpu().numpy(),
            downbeat=torch.sigmoid(down_logits).cpu().numpy(),
        )
        return TrackerOutput(np.asarray(beats, float), np.asarray(downs, float), act)


class MadmomTracker(BeatTracker):
    """
    madmom RNN + DBN downbeat tracker (Böck et al. 2016), baseline for the eval table.

    NOTE: written against madmom's documented API but NOT exercised in the build
    environment: madmom 0.16.1 (PyPI) fails to import on Python 3.13 / numpy 2.x
    (``collections.MutableSequence``). Install madmom from git on a supported Python.
    """

    name = "madmom"

    def __init__(self, beats_per_bar=(3, 4), fps: int = 100):
        self.beats_per_bar = list(beats_per_bar)
        self.fps = fps

    def track(self, y: np.ndarray, sr: int) -> TrackerOutput:
        try:
            from madmom.features.downbeats import (
                DBNDownBeatTrackingProcessor,
                RNNDownBeatProcessor,
            )
        except Exception as e:
            raise TrackerUnavailable(f"madmom is unavailable in this environment: {e}") from e
        from madmom.audio.signal import Signal

        sig = Signal(np.asarray(y, dtype=np.float32), sample_rate=sr, num_channels=1)
        act = RNNDownBeatProcessor()(sig)  # (frames, 2): [beat-not-downbeat, downbeat]
        proc = DBNDownBeatTrackingProcessor(beats_per_bar=self.beats_per_bar, fps=self.fps)
        out = proc(act)  # rows of (time, position_in_bar)
        beats = out[:, 0]
        downs = out[out[:, 1] == 1][:, 0]
        a = Activations(fps=float(self.fps), beat=np.clip(act[:, 0] + act[:, 1], 0, 1), downbeat=act[:, 1])
        return TrackerOutput(np.asarray(beats, float), np.asarray(downs, float), a)


class LibrosaTracker(BeatTracker):
    """
    librosa dynamic-programming beat tracker: the documented baseline to beat.

    librosa has no downbeat model, so downbeats are a deliberately naive
    4/4 assumption: the phase (0-3) whose beats carry the most low-band onset energy.
    """

    name = "librosa"

    def __init__(self, beats_per_bar: int = 4, hop_length: int = 512):
        self.beats_per_bar = beats_per_bar
        self.hop = hop_length

    def track(self, y: np.ndarray, sr: int) -> TrackerOutput:
        import librosa

        y = np.asarray(y, dtype=np.float32)
        env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=self.hop)
        _, frames = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=self.hop)
        beats = librosa.frames_to_time(frames, sr=sr, hop_length=self.hop)
        low = librosa.onset.onset_strength(
            y=y, sr=sr, hop_length=self.hop, fmax=200.0, feature=librosa.feature.melspectrogram
        )
        downs = np.array([])
        if len(frames) >= self.beats_per_bar:
            e = low[np.clip(frames, 0, len(low) - 1)]
            scores = [e[p :: self.beats_per_bar].mean() for p in range(self.beats_per_bar)]
            phase = int(np.argmax(scores))
            downs = beats[phase :: self.beats_per_bar]
        norm = env / (env.max() + 1e-9)
        return TrackerOutput(np.asarray(beats, float), np.asarray(downs, float), Activations(sr / self.hop, beat=norm))


TRACKERS = {"beat_this": BeatThisTracker, "madmom": MadmomTracker, "librosa": LibrosaTracker}


def get_tracker(name: str = "beat_this") -> BeatTracker:
    try:
        return TRACKERS[name]()
    except KeyError:
        raise ValueError(f"unknown tracker {name!r}; choose from {sorted(TRACKERS)}") from None

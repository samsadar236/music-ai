"""
Transcription: drums from band-split onsets, pitched notes from Basic Pitch.

Everything here is signal processing / a trained model - no LLM. Rhythm first: onset
timing is what we optimise; timbre classes are coarse (kick / snare / hat).

Drums: the signal is split into three bands and onsets are picked per band, so a kick
and a hat on the same beat are both found (a single-onset-then-classify design drops one):
    low  (< 150 Hz)      -> kick  (36)
    mid  (1.2 - 5 kHz)   -> snare (38)
    high (> 7 kHz)       -> hat   (42, or 46 if its tail is long)
Each onset time is refined at sample resolution (first point where the band envelope
reaches 25 % of its peak), the same definition core.onsets uses to verify sync.
"""
from __future__ import annotations

import os
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np

from .score import DRUM_HAT, DRUM_KICK, DRUM_OPEN_HAT, DRUM_SNARE

Note = Tuple[float, float, int, float]  # start_s, dur_s, pitch, vel

REL_STRENGTH = 0.35  # keep hits at least this fraction of the band's 90th-percentile hit
MIN_DECAY_S = 0.02  # kick/snare blips decaying faster than this are leakage / clicks, not hits

BANDS = {
    "kick": dict(kind="low", f=150.0, pitch=DRUM_KICK, gap=0.10, floor=0.12),
    "snare": dict(kind="band", f=(1200.0, 5000.0), pitch=DRUM_SNARE, gap=0.08, floor=0.12),
    "hat": dict(kind="high", f=7000.0, pitch=DRUM_HAT, gap=0.04, floor=0.10),
}


def _mono(y: np.ndarray) -> np.ndarray:
    return np.asarray(y if y.ndim == 1 else y.mean(axis=1), dtype=np.float64)


def _band(y: np.ndarray, sr: int, spec) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    if spec["kind"] == "low":
        sos = butter(4, spec["f"], "low", fs=sr, output="sos")
    elif spec["kind"] == "high":
        sos = butter(4, min(spec["f"], sr / 2 - 100), "high", fs=sr, output="sos")
    else:
        sos = butter(4, [spec["f"][0], min(spec["f"][1], sr / 2 - 100)], "band", fs=sr, output="sos")
    return sosfiltfilt(sos, y)


def _envelope(x: np.ndarray, sr: int, ms: float = 3.0) -> np.ndarray:
    win = max(1, int(sr * ms / 1000))
    return np.sqrt(np.convolve(x * x, np.ones(win) / win, mode="same"))


def band_onsets(y: np.ndarray, sr: int, name: str) -> List[Tuple[float, float, float]]:
    """Onsets in one band: [(time_s, strength 0..1 within the band, decay_s, abs_peak)]; abs_peak is the
    band-limited envelope peak in signal units (comparable ACROSS bands, unlike ``strength``)."""
    from scipy.signal import find_peaks

    spec = BANDS[name]
    x = _band(_mono(y), sr, spec)
    env = _envelope(x, sr)
    top = np.percentile(env, 99.7)
    if top <= 1e-6:
        return []
    # novelty = positive rise of the log-ish envelope over ~6 ms, so a hit on a sustained tone still counts
    lag = max(1, int(0.006 * sr))
    rise = np.maximum(0.0, env[lag:] - env[:-lag])
    rise = np.concatenate([np.zeros(lag), rise])
    pk, props = find_peaks(rise, height=spec["floor"] * top * 0.6, distance=max(1, int(spec["gap"] * sr)))
    cand = []
    for p in pk:
        # the true attack start: walk back to where the envelope first reaches 25% of this hit's peak
        hi = min(len(env), p + int(0.03 * sr))
        peak = env[p:hi].max() if hi > p else env[p]
        if peak < spec["floor"] * top:
            continue
        lo = max(0, p - int(0.04 * sr))
        seg = env[lo : p + 1]
        below = np.where(seg < 0.25 * peak)[0]
        i = lo + (below[-1] + 1 if len(below) else 0)
        # decay: time for the envelope to fall to 20 % of the peak after it
        tail = env[p : min(len(env), p + int(0.6 * sr))]
        k = np.where(tail < 0.2 * peak)[0]
        cand.append((i / sr, float(min(1.0, peak / top)), (k[0] / sr) if len(k) else 0.6, float(peak)))
    if not cand:
        return []
    # Judge each hit against the LOUDEST hits of its own band: leakage from other drums / bass
    # shows up as many weak, very short blips (measured: real hits >= 0.92, leaks <= 0.31 with
    # < 25 ms decay on a separated stem), which an absolute floor cannot tell apart.
    ref = np.percentile([c[1] for c in cand], 90)
    out = [c for c in cand if c[1] >= REL_STRENGTH * ref and (name == "hat" or c[2] >= MIN_DECAY_S)]
    return out


def transcribe_drums(y: np.ndarray, sr: int, stems: Optional[Dict[str, np.ndarray]] = None) -> List[Note]:
    """Drum notes (GM pitches) from the drum stem if given, else the full mix."""
    src = stems["drums"] if stems and "drums" in stems else y
    notes: List[Note] = []
    found = {name: band_onsets(src, sr, name) for name in BANDS}
    # velocity from the ABSOLUTE band level (sqrt-compressed, relative to the loudest hit overall),
    # so the kit's loudness balance survives; a per-band strength would make every hat full velocity
    top = max((o[3] for v in found.values() for o in v), default=1.0)
    for name, spec in BANDS.items():
        for t, strength, decay, peak in found[name]:
            pitch = spec["pitch"]
            if name == "hat" and decay > 0.18:
                pitch = DRUM_OPEN_HAT
            vel = 127 * float(np.clip(np.sqrt(peak / top), 0.25, 1.0))
            notes.append((float(t), 0.1 if name != "hat" else min(decay, 0.4), pitch, vel))
    # a snare-band detection that is just a kick's click (same instant, much weaker) is not a snare
    kicks = np.array([n[0] for n in notes if n[2] == DRUM_KICK])
    snare_str = {n[0]: n[3] for n in notes if n[2] == DRUM_SNARE}
    keep = []
    for n in notes:
        if n[2] == DRUM_SNARE and len(kicks) and np.min(np.abs(kicks - n[0])) < 0.012 and snare_str[n[0]] < 70:
            continue
        keep.append(n)
    return sorted(keep, key=lambda n: (n[0], n[2]))


def basic_pitch_notes(y: np.ndarray, sr: int, onset_threshold: float = 0.5, frame_threshold: float = 0.3, min_len_ms: float = 80.0) -> List[Note]:
    """Pitched notes via Basic Pitch (bundled ONNX model; no TensorFlow needed)."""
    import soundfile as sf

    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    mono = _mono(y).astype(np.float32)
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        sf.write(path, mono, sr, subtype="PCM_16")
        _, _, events = predict(path, str(ICASSP_2022_MODEL_PATH), onset_threshold=onset_threshold, frame_threshold=frame_threshold, minimum_note_length=min_len_ms)
    finally:
        os.unlink(path)
    return [(float(s), float(e - s), int(p), 40 + 87 * float(a)) for s, e, p, a, *_ in events]


def transcribe_pitched(y: np.ndarray, sr: int, stems: Optional[Dict[str, np.ndarray]] = None, drum_notes: Optional[List[Note]] = None) -> Dict[str, List[Note]]:
    """
    {"bass": notes, "lead": notes}. With stems: bass from the bass stem, lead from 'other'.
    Without: one pass on the mix, split by register, and notes that are just a drum's low
    thump (short, on a kick onset) are removed - so the bass line is not polluted by kicks.
    """
    if stems and "bass" in stems:
        bass = basic_pitch_notes(stems["bass"], sr)
        lead = basic_pitch_notes(stems["other"], sr) if "other" in stems else []
        return {"bass": [n for n in bass if n[2] <= 60], "lead": [n for n in lead if n[2] > 52]}
    notes = basic_pitch_notes(y, sr)
    kicks = np.array([n[0] for n in (drum_notes or []) if n[2] == DRUM_KICK])
    def thump(n):
        return len(kicks) > 0 and n[1] < 0.2 and np.min(np.abs(kicks - n[0])) < 0.05
    notes = [n for n in notes if not thump(n)]
    return {"bass": [n for n in notes if n[2] <= 52], "lead": [n for n in notes if n[2] > 52]}

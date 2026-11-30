"""
Audio I/O & preprocessing.

Responsibilities:
- Load WAV / MP3 / FLAC (soundfile first, librosa/audioread as a fallback).
- Record and preserve the NATIVE sample rate and bit depth (needed for Part 2's
  "keep input format" rule). Never overwrite the user's original file.
- Produce a 22.05 kHz mono *analysis copy* for the tracker only.

Conventions
-----------
* Native audio is float32 in [-1, 1], shaped ``(n,)`` for mono or ``(n, ch)``
  for multichannel (soundfile's layout). Float32 holds 16- and 24-bit PCM
  exactly, so a load -> write round trip is lossless at the original depth.
* ``bit_depth`` is the depth of the *source encoding*. Lossy formats with no
  native depth (MP3) report 16, which is also the depth we write them back at.
* Originals are protected: every path passed to :func:`load_audio` is
  registered, and :func:`write_audio` refuses to write to a registered path.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf

ANALYSIS_SR = 22050

# soundfile subtype -> (bit depth, subtype to write it back with)
_SUBTYPE_DEPTH = {
    "PCM_S8": 8,
    "PCM_U8": 8,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": 32,
    "FLOAT": 32,
    "DOUBLE": 64,
}
_DEPTH_SUBTYPE = {8: "PCM_S8", 16: "PCM_16", 24: "PCM_24", 32: "FLOAT", 64: "DOUBLE"}

_PROTECTED: set[str] = set()


class OriginalOverwriteError(RuntimeError):
    """Raised when something tries to write over a file we loaded as input."""


def _key(path) -> str:
    return str(Path(path).expanduser().resolve())


def protect(path) -> None:
    """Mark ``path`` as an original that must never be overwritten."""
    _PROTECTED.add(_key(path))


def bit_depth_of(path) -> int:
    """Native bit depth of ``path`` (16 for lossy formats with no native depth)."""
    try:
        subtype = sf.info(str(path)).subtype
    except Exception:
        return 16
    return _SUBTYPE_DEPTH.get(subtype, 16)


def _read_native(path: Path) -> Tuple[np.ndarray, int]:
    try:
        y, sr = sf.read(str(path), dtype="float32", always_2d=False)
        return y, int(sr)
    except Exception:
        # Formats libsndfile can't decode (older builds without MP3, etc.).
        import librosa

        y, sr = librosa.load(str(path), sr=None, mono=False)
        y = np.asarray(y, dtype=np.float32)
        if y.ndim == 2:
            y = y.T
        return y, int(sr)


def to_mono(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    return y if y.ndim == 1 else y.mean(axis=1)


def analysis_copy(y: np.ndarray, sr: int, target_sr: int = ANALYSIS_SR) -> np.ndarray:
    """Mono, ``target_sr`` copy used only for analysis. Never written back."""
    mono = to_mono(y).astype(np.float32, copy=False)
    if sr == target_sr:
        return mono.copy()
    import soxr

    return soxr.resample(mono, sr, target_sr).astype(np.float32)


def load_audio(path):
    """Load ``path``; return ``(y_native, sr_native, bit_depth, y_analysis_mono_22k)``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"audio file not found: {p}")
    protect(p)
    y, sr = _read_native(p)
    if y.size == 0:
        raise ValueError(f"audio file is empty: {p}")
    return y, sr, bit_depth_of(p), analysis_copy(y, sr)


def write_audio(path, y: np.ndarray, sr: int, bit_depth: int = 16) -> Path:
    """
    Write ``y`` at ``sr`` / ``bit_depth`` (WAV, or FLAC for 8/16/24-bit if the
    extension says so). Refuses to overwrite a protected original. Samples are
    clipped to [-1, 1] for integer formats.
    """
    p = Path(path)
    if _key(p) in _PROTECTED:
        raise OriginalOverwriteError(f"refusing to overwrite original input: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    subtype = _DEPTH_SUBTYPE.get(int(bit_depth), "PCM_16")
    data = np.asarray(y)
    if subtype not in ("FLOAT", "DOUBLE"):
        data = np.clip(data, -1.0, 1.0)
    fmt = "FLAC" if p.suffix.lower() == ".flac" and subtype in ("PCM_S8", "PCM_16", "PCM_24") else "WAV"
    sf.write(str(p), data, int(sr), subtype=subtype, format=fmt)
    return p


def file_fingerprint(path, chunk: int = 1 << 20) -> str:
    """SHA-1 of the raw bytes of ``path`` (used as the grid-cache key)."""
    import hashlib

    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

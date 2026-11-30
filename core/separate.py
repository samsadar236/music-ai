"""Stem separation (Demucs v4). Optional: returns None if the model cannot be loaded, and the
caller transcribes the full mix instead (and says so)."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


def separate_stems(y: np.ndarray, sr: int, model_name: str = "htdemucs") -> Tuple[Optional[Dict[str, np.ndarray]], str]:
    """Return ({drums, bass, other, vocals} as mono float32 at ``sr``, note) or (None, why-not)."""
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
    except Exception as e:
        return None, f"demucs unavailable ({type(e).__name__}: {str(e)[:80]})"
    try:
        model = get_model(model_name)
    except Exception as e:
        return None, f"demucs weights could not be loaded ({type(e).__name__}); transcribing the full mix"
    import soxr

    model.eval()
    mono = y if y.ndim == 1 else y.mean(axis=1)
    x = soxr.resample(mono.astype(np.float32), sr, model.samplerate) if sr != model.samplerate else mono.astype(np.float32)
    wav = torch.tensor(np.stack([x, x]))[None]  # (1, 2, n): the model is stereo
    with torch.no_grad():
        out = apply_model(model, wav, device="cpu", split=True, overlap=0.25, progress=False)[0]
    stems = {}
    for name, s in zip(model.sources, out):
        m = s.mean(0).numpy()
        stems[name] = (soxr.resample(m, model.samplerate, sr) if sr != model.samplerate else m).astype(np.float32)[: len(mono)]
    return stems, f"demucs {model_name}"

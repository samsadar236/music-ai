"""
Audio I/O & preprocessing.

Responsibilities:
- Load WAV / MP3 / FLAC (soundfile / librosa).
- Record and preserve the NATIVE sample rate and bit depth (needed for Part 2's
  "keep input format" rule). Never overwrite the user's original file.
- Produce a 22.05 kHz mono *analysis copy* for the tracker only.
"""

def load_audio(path):
    """Return (y_native, sr_native, bit_depth, y_analysis_mono_22k). TODO."""
    raise NotImplementedError

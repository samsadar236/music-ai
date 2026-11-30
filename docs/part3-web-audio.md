# Part 3 — Audio to playable Web Audio

_To be written. Push your plan & mechanisms here._

Skeleton to fill:

- **Goal** — recreate a short clip (2–16 bars) with synthesis only. Fidelity order: rhythm → pitch → timbre.
- **Score contract** (`core/score.py` / `schemas.py`) — tempo, time signature, tracks, notes (start, duration, pitch, velocity). Notes from transcription models, not the LLM.
- **Transcription** — Demucs (stems) → Basic Pitch (pitched) + ADTLib/onsets (drums) → Score JSON.
- **Player** (`web/`) — one self-contained HTML; play/stop; seamless loop; synthesis only (oscillators, filtered noise, envelopes, FM, wavetables). No embedded original audio; no network requests.
- **≥ two parts** — drums + one pitched part.
- **Offline render** — Playwright drives `OfflineAudioContext` → WAV for measurement.
- **Accuracy report** — note-level F-measure vs reference MIDI (onset-only ±50 ms, mir_eval) + onset timing vs original.
- **Should-have** — chat tweaks ("mute drums", "brighter bass", "play at 140"); per-track mixer.
- **Decision** — LLM should NOT write the JS; ship a fixed audited synth engine and inject the Score JSON.

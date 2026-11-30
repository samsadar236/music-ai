# Part 3 — Audio to playable Web Audio

**Goal.** Given a short clip (2–16 bars), produce a page that recreates it with
**synthesis only**. Fidelity order is explicit: **rhythm first, then pitch, then
timbre**. A drum loop that grooves with approximate sounds beats a perfect-sounding
kick in the wrong place. (If the project runs short, this is the part to cut —
finish Parts 1 & 2 properly first.)

## Guiding idea

Analysis produces a **Score JSON** (the only intermediate); a fixed, audited synth
engine *consumes* it and makes sound. The engine never sees the original audio. This
"score decouples analysis from playback" is what the rubric's Architecture axis rewards,
and the engine design is adapted from driftbox (voices as pure data, no DOM in the
engine, renders to live **or** `OfflineAudioContext`).

```
clip ─▶ [1] Demucs (stems: drums / bass / other)
             │
             ├─▶ [2a] Drum transcription (ADTLib / onset+classifier) ─▶ drum notes
             └─▶ [2b] Basic Pitch (pitched stem) ───────────────────▶ pitched notes
                          │
                          ▼
                 [3] Score Builder ─▶ score.json  (tempo, time-sig, tracks, notes)
                          │
                          ▼
   [4] Web Audio page (self-contained HTML): decodeScore → synth engine → play/stop, seamless loop
                          │
             ┌────────────┴─────────────┐
             ▼                          ▼
  [5] Offline render (Playwright    [6] Accuracy report (mir_eval note F-measure vs
      + OfflineAudioContext → WAV)       reference MIDI, onset-only ±50 ms; + onset timing vs original)
```

## Components

| # | Module | Responsibility |
|---|--------|----------------|
| 1 | separation | Demucs v4 → drums / bass / other stems (cleaner transcription). |
| 2a | drum transcription | ADTLib or onset-detector + classifier → kick/snare/hat onsets. |
| 2b | pitched transcription | Basic Pitch → notes (start, dur, pitch, velocity) for bass/melody. |
| 3 | `core/score.py` | Fold stems into `score.json`. Notes come from models, **not** the LLM. |
| 4 | `web/recreation.html` | Self-contained page: synth engine + player (play/stop, seamless loop); should-have: per-track mixer + chat tweaks. |
| 5 | `evals/render.py` | Playwright drives `OfflineAudioContext` → WAV for measurement. |
| 6 | `core/evaluate.py` | Note-level F-measure vs reference MIDI + rendered-onset timing vs original. |

## Data contract — `score.json`

```json
{
  "tempo_bpm": 120, "time_signature": "4/4", "bars": 4,
  "tracks": [
    {"name": "drums", "voice": "kit808",
     "notes": [{"start": 0.0, "dur": 0.10, "pitch": 36, "vel": 100}]},
    {"name": "bass",  "voice": "saw_bass",
     "notes": [{"start": 0.0, "dur": 0.50, "pitch": 40, "vel": 90}]}
  ]
}
```
`pitch` uses MIDI note numbers; drums map pitch→voice (36 kick, 38 snare, 42 hat).

## Synth engine (adopted from driftbox)

- **Voices are pure data.** Each voice is a function from params → a `VoiceSpec`
  (oscillators, filtered noise, envelopes, filters). A separate renderer turns the
  spec into Web Audio nodes — nothing touches an `AudioContext` until that last step.
  → the same engine renders to a live context *or* an `OfflineAudioContext`, which is
  exactly what the offline WAV eval needs.
- **No DOM in the engine** — embeddable and testable in Node.
- **decodeScore treats JSON as untrusted** — clamp, fill defaults, drop unreadable
  parts, reject non-scores. (Graceful, and relevant if an LLM ever touches the score.)
- **Lookahead scheduling** — a timer schedules each hit against the audio clock ahead
  of time (plain `setInterval` is too jittery). Sample-accurate timing.

### Synthesis recipes (driftbox / Dev.Opera TR-808)
- **Kick** = sine with a fast pitch-drop envelope + a short filtered-noise click.
- **Snare** = two tuned oscillators + noise, balanced by a "snappy" control.
- **Hats** = square oscillators at inharmonic ratios (or high-passed noise), very short decay.
- **Bass / melody** = oscillator (saw/square) → filter → ADSR.

### Seamless looping
Loop length = `bars × beats_per_bar × (60 / tempo_bpm)` seconds, scheduled a bar
ahead so note tails don't cut; a tiny crossfade at the seam if a tail overruns.
(driftbox documents bar-based loops but not sample-level seams — handle this ourselves.)

## Offline render & verification (adopted from driftbox)
Render the page's graph on an `OfflineAudioContext` inside headless Chromium via
Playwright, read back the WAV, and measure. driftbox caught **uneven voice levels and
clipping** exactly this way and turned each into an assertion — a good model for our
eval harness (and an honest AI_USAGE story).

## Key decisions (promote to root DECISIONS.md)
- **The LLM does NOT write the JavaScript.** Ship a fixed, audited synth engine and
  *inject the Score JSON*. Reinforced by driftbox's pure-data `VoiceSpec` + fixed
  renderer. Generated JS running in a user's browser is an injection/correctness risk
  and is hard to measure.
- **Separate → transcribe → synthesize** — decouples analysis from playback.
- **Rhythm first** — prioritise onset accuracy over timbre fidelity.
- **P4 (dense full mix) will sound nothing like the original — expected.** Report what
  the system got right (rhythm), what it couldn't (timbre/polyphony), and why.

## References
- Basic Pitch (Bittner et al., ICASSP 2022) — https://arxiv.org/abs/2203.09893 · https://github.com/spotify/basic-pitch
- Demucs v4 / HT Demucs (Rouard et al., 2022) — https://arxiv.org/abs/2211.08553 · https://github.com/adefossez/demucs
- ADTLib — drum transcription — https://github.com/CarlSouthall/ADTLib
- driftbox — pure-data synth + OfflineAudioContext/Playwright render — https://github.com/emmettl/driftbox
- MDN Web Audio: OfflineAudioContext · Advanced sequencing — https://developer.mozilla.org/docs/Web/API/OfflineAudioContext
- Dev.Opera — synthesising drum sounds — https://dev.opera.com/articles/drum-sounds-webaudio/

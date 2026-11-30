# Beat Agent — Soundverse AI assignment

One chat-driven agent that does three things with a piece of audio:

1. **Beat alignment & sync** — detect tempo/beats/downbeats accurately enough to beat-match two tracks like a DJ.
2. **Chat editing on the grid** — apply instructions like *"cut beat 16–32 and repeat it twice"* cleanly.
3. **Audio → playable Web Audio** — recreate a short clip as a self-contained HTML page that re-synthesises it.

> **Core rule:** the LLM *interprets*; the code *measures and executes*. Tempo, beat positions and notes come from signal processing and models — never from the LLM's guess.

## Architecture

A hard line between two layers, visible in the folders:

- **`core/`** — the measurement & execution layer (no LLM calls). Beat tracking, grid refinement, click audition, sync, splicing, transcription, evaluation.
- **`agent/`** — the interpretation layer. The LLM turns chat messages into typed operations (an EDL for Part 2; a sync request for Part 1); `core/` executes them deterministically.
- **`web/`** — the Part 3 Web Audio recreation page + the Part 2 preview player.
- **`evals/`** — the harness that runs every clip and chat session headlessly, plus a results table and rendered artifacts.
- **`audio/`** — the royalty-free clips we source + the ground-truth annotations we build (see `docs/`).
- **`docs/`** — per-part plans & mechanisms (markdown). Start with `docs/part1-beat-alignment-and-sync.md`.

Three canonical JSON contracts decouple the layers (defined in `core/schemas.py`):
`BeatGrid` (Part 1) · `EDL` (Part 2) · `Score` (Part 3).

## Run (one command)

```bash
cp .env.example .env     # add your own LLM key
make demo                # or: docker compose up
```

## Status

| Area | State |
|------|-------|
| Part 1 — beat grid (io, Beat This!, refiner, cache) | ✅ done on synthetic clips: 6-min constant clip drift 8.2 ms max (7.7 ms of it constant phase offset; detrended 0.05 ms), 11.6 s analysis on CPU. ⚠️ Not measured on real music (no test pack). |
| Part 1 — trackers: madmom / librosa baselines | 🟡 partial: librosa runs; madmom code written but **not runnable** here (madmom 0.16.1 fails to import on Python 3.13) |
| Part 1 — click audition | ✅ done (unit-tested; not yet listened to by a human) |
| Part 1 — two-track sync | ✅ done on synthetic clips: median 1.6 ms / max 3.5 ms kick offset (constant) and ≤5/≤15 ms with a variable-tempo slave. ⚠️ Synthetic only. |
| Part 1 — accuracy report (mir_eval) | ✅ done (`python -m core.part1 --demo`); real-audio numbers missing |
| Part 2 — EDL, validator, apply, splice, echo, history | ✅ done, 115 unit tests |
| Part 2 — LLM interpreter (`agent/llm_tools.py`) | 🟡 partial: implemented and tested against a **scripted stub client only**; never run against the live API (no key / no network here) |
| Part 2 — offline rules interpreter, headless sessions | ✅ `python -m agent.cli --sessions evals/sessions/part2_sessions.json`; 20/20 expectations pass (all expectations hold after fixing my own wrong one) |
| Run Part 1 | `python -m core.part1 --demo --out out` (or `--audio file`) |
| Run Part 2 | `python -m agent.cli --sessions evals/sessions/part2_sessions.json --llm rules` |
| Part 3 — audio → Score → synth page → offline render | ✅ pipeline works end to end on a synthetic drums+bass clip (Demucs → band-split drum onsets + Basic Pitch → `score.json` → self-contained page → Playwright `OfflineAudioContext` render). Drum note F 1.0, bass F 0.89, rendered-vs-original onset offset ≤1 ms (median). ⚠️ One synthetic clip, thresholds tuned on it; 4 false 'lead' notes; not tried on real music or a dense mix (P4). Page has play/stop + per-track mixer; chat tweaks not built. |
| Run Part 3 | `python -m core.part3 --demo --out out/p3` (or `--audio clip.wav [--ref-midi ref.mid] [--no-demucs]`) · tests: `pytest` and `node --test tests/js/*.test.mjs` |
| Evals harness (full) | ⬜ not started |

_Update this table honestly as things land. A partial build with an honest README beats a polished one that overclaims._

## Docs

- [`docs/part1-beat-alignment-and-sync.md`](docs/part1-beat-alignment-and-sync.md) — full Part 1 architecture & mechanisms
- [`docs/part2-chat-editing.md`](docs/part2-chat-editing.md) — full Part 2 architecture (EDL, apply engine, agent)
- [`docs/part3-web-audio.md`](docs/part3-web-audio.md) — full Part 3 architecture (transcription → score → synth → offline render)

See also [`DECISIONS.md`](DECISIONS.md) and [`AI_USAGE.md`](AI_USAGE.md).

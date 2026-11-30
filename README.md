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
| Part 1 — beat grid | 🚧 scaffolding |
| Part 1 — click audition | ⬜ not started |
| Part 1 — two-track sync | ⬜ not started |
| Part 1 — accuracy report (mir_eval) | ⬜ not started |
| Part 2 — chat editing | ⬜ not started |
| Part 3 — Web Audio recreation | ⬜ not started |
| Evals harness | ⬜ not started |

_Update this table honestly as things land. A partial build with an honest README beats a polished one that overclaims._

## Docs

- [`docs/part1-beat-alignment-and-sync.md`](docs/part1-beat-alignment-and-sync.md) — full Part 1 architecture & mechanisms
- [`docs/part2-chat-editing.md`](docs/part2-chat-editing.md) — full Part 2 architecture (EDL, apply engine, agent)
- [`docs/part3-web-audio.md`](docs/part3-web-audio.md) — full Part 3 architecture (transcription → score → synth → offline render)

See also [`DECISIONS.md`](DECISIONS.md) and [`AI_USAGE.md`](AI_USAGE.md).

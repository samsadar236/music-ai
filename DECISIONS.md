# DECISIONS

The 5–10 most important decisions: option considered, choice, trade-off, and what
would change my mind. Plus every assumption made where the brief or a chat command
was unclear, and what was chosen *not* to build. (Seeded for Part 1; extend as you go.)

## 1. Beat This! as the primary tracker (not librosa)
- **Options:** librosa dynamic-programming tracker · madmom RNN+DBN · BeatNet · Beat This! (transformer, ISMIR 2024).
- **Choice:** Beat This! primary; madmom + librosa kept behind a `BeatTracker` interface as measured baselines.
- **Trade-off:** heavier dependency than librosa, but SOTA F1 and the brief explicitly calls librosa "a baseline to beat, not an endpoint."
- **Changes my mind:** if Beat This! can't hit <60 s on a 6-min CPU run, fall back to madmom.

## 2. Regenerate the grid from a fitted tempo model for constant-tempo tracks
- **Choice:** fit a single `(bpm, phase)` and regenerate a perfectly regular grid instead of storing raw beat times.
- **Trade-off:** slightly less faithful to micro-timing; but the ≤10 ms drift-over-6-min target is unreachable from jittery raw times.
- **Changes my mind:** a clip that is "constant" but has intentional micro-timing the graders expect preserved.

## 3. Grid as the single source of truth
- **Choice:** click audition, sync, and evals all consume one `grid.json`; nothing re-analyses.
- **Why:** guarantees reported numbers match what you hear; keeps it fast.

## 4. Per-bar beat-match for sync (not a single global ratio)
- **Choice:** map every beat of B onto A's grid via `pyrubberband.timemap_stretch` + sample-level downbeat anchor.
- **Why:** humanised/live tracks vary in bar length — a global ratio flams. Verified against pyCrossfade's approach.
- **Trade-off:** more moving parts than a one-shot stretch; collapses to near-uniform on steady clips, so low risk.

## 5. Adopt pyCrossfade's method, not its tracker
- pyCrossfade uses madmom; we keep Beat This!. We borrow its per-bar matching, downbeat-based cropping, and annotation caching.

## 6. Ground truth is self-built (no test pack)
- **Assumption:** the official A1–A7 / P1–P4 test pack is not shared (per the hiring email), so we source royalty-free audio and build annotations ourselves.
- **Method:** where possible, render Part-3 clips from MIDI so the MIDI is exact ground truth; self-annotate beats/downbeats for the rest and label them approximate in the README.

## 7. Part 2 — EDL addressed in beats/bars, never seconds
- **Choice:** the LLM emits a typed EDL in musical units; `core/edl.py` resolves ranges to samples via the grid. Pattern adapted from CutAgent (machine-first JSON, dry-run before mutation, structured recoverable errors).
- **Trade-off:** one more indirection, but it removes the entire class of "LLM guessed a timestamp" bugs and makes the apply engine unit-testable without the LLM.

## 8. Part 2 — full snapshot undo/redo (CutAgent has none)
- **Choice:** immutable `(audio, grid, EDL)` snapshots per turn; undo/redo move a pointer.
- **Why:** the brief requires undo/redo; snapshots are simpler and safer than inverse-ops for short clips.

## 9. Part 2 — structured errors with code + recovery hints (from CutAgent)
- Out-of-range/impossible/unclear → `{error, code, message, recovery[], context}`, no crash. Satisfies "graceful errors" and the "Delete bars 200–210" eval session.

## 10. Part 3 — the LLM does NOT write the JavaScript
- **Choice:** ship a fixed, audited synth engine (pure-data `VoiceSpec` → Web Audio nodes, from driftbox) and inject the Score JSON. The LLM never emits JS.
- **Why:** generated JS in a user's browser is an injection/correctness risk and is hard to measure; the fixed engine renders to a live context *or* `OfflineAudioContext` for the eval.
- **Changes my mind:** if a should-have "chat tweak" genuinely needs code-gen, sandbox it — but parameter changes are enough.

## 11. Part 3 — separate → transcribe → synthesize; rhythm first
- Demucs stems → Basic Pitch (pitched) + ADTLib/onsets (drums) → `score.json`. Prioritise onset accuracy over timbre. P4 (dense mix) is expected to sound unlike the original; report what's right.

## Assumptions on ambiguous commands (Part 2)
- "beat 16–32" range bounds → **inclusive**; the agent echoes the resolved seconds.
- "repeat it twice" → decide play-2×-total vs append-2-copies and echo which.
- `insert`/`move` reference point → insert *before* the target beat.

## Chose NOT to build (so far)
- pyCrossfade-style ramped stretch + EQ crossfade — DJ-transition aesthetics, out of scope for a clean 60 s overlap.
- Part 3 LLM code-generation of the synth page — replaced by Score-JSON injection into a fixed engine.

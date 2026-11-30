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

## Assumptions on ambiguous commands (extend for Part 2)
- "beat 16–32" range bounds → **inclusive**; the agent echoes the resolved seconds.
- (add more here as chat commands are implemented)

## Chose NOT to build (so far)
- pyCrossfade-style ramped stretch + EQ crossfade — DJ-transition aesthetics, out of scope for a clean 60 s overlap.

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


---
## Added while building Parts 1 & 2

### Part 1
- **Variable tempo = continuous piecewise-linear t(n).** Knots are chosen greedily in *beat-position* space (OMP-style, BIC-like stop), not by change-point tests on the interval series, which cannot resolve a slow ramp (caught by a unit test). Zero knots is the constant `(bpm, phase)` model, so one code path serves both. Measured: 6 min constant clip 8.2 ms max drift (7.7 ms constant phase offset, 0.05 ms detrended); noisy accelerando ~20 ms (input is 20 ms-quantised).
- **Constant-vs-variable** uses BOTH robust CV (<0.03) and the p95 residual of a plain (non-rejecting) global fit (<35 ms). The residual test is what catches ramps.
- **Bar length from downbeat activation**, not the mode of tracker downbeat gaps: pick the smallest bar length whose best-phase beats are within 90% of the best mean activation. Gap-mode read our 4/4 clip as 2/4. Gap-mode stays as a fallback for trackers with no activations. Limitation: a loop identical on every beat is genuinely ambiguous (Beat This! says 2/4 for our 8-bar kick-1-and-3 loop), so demo clips use `bar_accent`.
- **Sub-frame beat peaks** (parabolic on logits) in `BeatThisTracker`: raw spread 6.5 -> 3.7 ms, grid wander 1.0 -> 0.1 ms.
- **Drift is reported with its decomposition** (constant phase offset vs detrended). `max_drift_ms` keeps the schema meaning (max |grid - ref|). No 5 s trim in F-measure.
- **Grid spans the detected beats only** (not extrapolated to the file edges). Pickup beats before the first downbeat are bar 0.
- **6/8**: bar length 2/3/4 + triple sub-beat feel (onset energy at 1/3, 2/3 vs 1/2) -> 6/8, 9/8, 12/8; 6 beats/bar -> 6/8. `beats_per_bar(grid)` is derived from bars, never from the string.
- **Sync engine**: Rubber Band crisp-6 (`-c 6`). Measured on 124<-128 BPM: default 3.4/6.9 ms, crisp-6 1.6/3.5 ms, R3 `--fine` a constant ~-15 ms. pyrubberband round-trips through a 16-bit temp WAV. The kick verifier always reports matched count and warns below 80% matched (otherwise a misaligned pair reads as a perfect 0 ms). Self-sync of a humanised clip shows ~3 ms median: that is source jitter, not sync error.
- **Tooling**: madmom 0.16.1 imports fail on Python 3.13/numpy 2 (`MutableSequence`); baseline is written but unrun here. Beat This! installed from PyPI (`beat-this`); weights need `cloud.cp.jku.at`.

### Part 2
- **Beat numbers are the grid's 0-based global beat index**; bars 1-based; negatives count from the end; ranges inclusive (so `beats 16-32` is 17 beats; the echo says so and suggests `16-31`).
- **`repeat.times` = total plays** by default; `count_mode: "extra"` for "N more times". "loop" is an alias.
- **"cut X and repeat it twice" = extract X, play it twice** (keep_only + repeat); the reply states this reading and undo reverts.
- **Ops are sequential** on the current track, grid re-derived after each; validation walks the progressively edited grid. Apply is atomic: an invalid later op blocks the whole EDL.
- **EDL schema lives in `core/edl.py`**, not `schemas.py` (BeatGrid shape unchanged). Unknown/time-like fields (`start_s`, `seconds`...) -> `TIME_IN_EDL`.
- **Splice**: joint zero-crossing snap (same shift on both sides of a cut) keeps every beat position exact; 8 ms equal-power crossfade from audio handles; at file edges (no handles) both sides dip to zero in place.
- **"Boring part"**: lowest combined RMS + spectral-flux over consecutive interior bars (z-scored); confident only with >=0.75 std AND >=3 dB or >=25% activity drop vs the median bar (z-scoring alone makes a uniform track look like it has a boring part). Otherwise the agent asks. Applied edits state the heuristic; undo is available.
- **LLM only interprets**: seconds from a user go through the `locate_seconds` tool run by code. Offline `rules` interpreter exists for headless runs and is labelled as not an LLM.
- **Verification**: `--verify` re-tracks the edited audio and compares to the re-derived grid (beat F 0.985-1.0 in the demo sessions).
- **Not built**: live-LLM evaluation (no key/network here), Part 3, full eval harness.
- Known edge: a tracker beat on the very last sample (no audio) is dropped by any edit; the 8-bar demo clip shows 9 bars before and 7 after removing bar 3 for this reason.


### Part 3
- **Engine is fixed, the page only injects a Score.** `web/engine.js` (no DOM) + `web/template.html`; `core/page.py` inlines the engine and embeds the score as an inert JSON block (`<` escaped). `decodeScore` treats it as untrusted: clamp, default, drop, reject non-scores, keep only known fields. The page has no external loads.
- **Voices are pure data (`VoiceSpec`); one renderer turns them into nodes**, so the same engine runs live or on an `OfflineAudioContext`. Lookahead scheduler (25 ms tick, 120 ms ahead) against the audio clock.
- **Master bus is a zero-latency soft clipper, not a DynamicsCompressor.** The compressor's built-in ~6 ms lookahead delayed every hit by 5.6 ms against the original (measured); the clipper brought the offset to <1 ms. Test: a note lands within 2 ms of its score time.
- **Voice levels are measured and asserted** (peak at velocity 100 between -12 and -1.5 dBFS; snare within 8 dB of hat). Initial hats/claps were -14 dBFS against snare -1.7.
- **Seamless loop = scheduled tails, no crossfade.** Notes are scheduled at `cycle*loop + t` as independent nodes, so tails that overrun the loop end simply continue into the next cycle; there is nothing to cut. Loop length = bars x beats-per-bar x 60/tempo (beats-per-bar from the grid, compound meters felt in dotted quarters). Loops are not bit-identical: Chromium starts oscillator phase relative to the 128-sample render quantum (timing is exact; measured). Renders agree to ~1e-7 (float rounding), so tests use a 1e-6 tolerance.
- **Drum transcription is band-split onsets (kick <150 Hz, snare 1.2-5 kHz, hat >7 kHz), not ADTLib** (not installable here; this needs no model). Per-band so simultaneous kick+hat both survive. Onset time is refined at sample resolution (25%-of-peak), the same definition core.onsets uses. Hits are kept only if >= 0.35x the band's 90th-percentile hit and (kick/snare) decay >= 20 ms: on the demo, real hits scored >= 0.92 and leakage <= 0.31. **These thresholds were chosen by looking at this synthetic clip, so the F=1.0 there is optimistic.** Known limitation: a hat simultaneous with a snare is not separated.
- **Velocity from the absolute band level** (sqrt-compressed, relative to the loudest hit), otherwise per-band normalisation made every hat full velocity.
- **Basic Pitch via its bundled ONNX model** (`pip install --no-deps basic-pitch` + `onnxruntime`; the package pins an old TensorFlow/numpy that does not build here). Pitched notes split bass (<= MIDI 52 / bass stem) vs lead. Without stems, short notes on a kick onset are dropped as thumps.
- **Demucs is optional and reported**: if weights cannot load the pipeline transcribes the full mix and says so in the report. Weights need `dl.fbaipublicfiles.com`.
- **Metrics**: note F-measure is onset-only (+-50 ms, pitch within 50 cents, offsets ignored) via mir_eval; timing compares the recreation's DRUMS-only render to the drum stem with the same detector so bias cancels, and reports matched counts.
- **Not built**: per-track chat tweaks, tempo/volume UI beyond sliders, real-music evaluation, dense-mix (P4) handling, swing/quantisation (times are kept raw).

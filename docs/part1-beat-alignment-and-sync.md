# Part 1 — Beat alignment & sync

**Goal.** Given an audio file (WAV/MP3/FLAC), produce a beat grid a DJ app could
trust, then use it to beat-match two tracks. This is the foundation — Parts 2
and 3 consume the grid, so it must be solid first.

## Guiding idea

One analysis pass produces a single canonical object — the **beat grid** — and
everything else (click audition, sync, evals) is a pure consumer of it. Fast
(each track analysed once) and honest (every reported number traces back to the
same grid).

```
audio file ──▶ [1] Loader/Preproc ──▶ [2] Grid Builder (Beat This!) ──▶ raw beats+downbeats
                                                   │
                                                   ▼
                                     [3] Grid Refiner  ──▶  grid.json  ◀── canonical object
                                                   │                │
                        ┌──────────────────────────┼────────────────┼───────────────────┐
                        ▼                           ▼                ▼                   ▼
                [4] Click Audition         [5] Sync Engine     [6] Eval (mir_eval)   (Part 2/3
                 → audition.wav         (needs grid of A & B)   → report.json        consume grid)
                                                   │
                                                   ▼
                                        [7] Kick-Onset Verifier → sync metrics
```

The LLM touches none of this except one spot: parsing a chat command like
*"sync A7 to A1 starting at A1's bar 33"* into `SyncRequest{master, slave,
anchor_bar}`. Everything measured stays in code.

## Components

| # | Module | Responsibility |
|---|--------|----------------|
| 1 | `core/io.py` | Decode audio; preserve native sample rate + bit depth; emit a 22.05 kHz mono analysis copy. Never overwrite originals. |
| 2 | `core/tracker.py` | **Beat This!** (primary) → beats + downbeats at 50 fps. madmom / librosa as swappable baselines for the eval table. Only place beats are detected. |
| 3 | `core/grid.py` | Grid Refiner → `grid.json`. The brains (see below). |
| 4 | `core/audition.py` | Click on every beat + accented click on downbeats, mixed on original. |
| 5 | `core/sync.py` | Per-bar beat-match B to A; render 60 s overlap. |
| 6 | `core/evaluate.py` | `mir_eval` beat/downbeat F-measure + drift. |
| 7 | `core/onsets.py` | Kick-onset verifier → sync metrics. |

### Grid Refiner (the part that wins targets)

- **Constant-vs-variable detection:** coefficient of variation of inter-beat
  intervals; below a threshold → constant.
- **Constant-tempo model → the 10 ms drift target:** fit a single `(bpm, phase)`
  by least squares to the detected beats, then **regenerate** a perfectly regular
  grid: `beat[n] = phase + n·(60/bpm)`. Over 6 minutes this stays within
  milliseconds; raw tracker output won't. (Slightly less faithful to micro-timing
  — the correct trade-off for a DJ-trustable grid.)
- **Variable-tempo path (A5):** detect the step in the inter-beat-interval series,
  segment, keep a piecewise grid.
- **Bar / position indexing:** increment bar at each downbeat; infer time
  signature from downbeat spacing (handle the 6/8 case).
- **Confidence:** mean model activation around each beat.
- **Cache** `grid.json` so reruns skip the slow analysis.

## Data contract — `grid.json`

Defined in `core/schemas.py` (`BeatGrid`). Freeze early; everything downstream depends on it.

```json
{
  "sample_rate": 44100, "bit_depth": 16, "duration_s": 362.1,
  "tempo_bpm": 128.0, "time_signature": "4/4",
  "tempo_type": "constant", "confidence": 0.94, "tracker": "beat_this",
  "conventions": {"beat_index":"0-based","bar_index":"1-based",
                  "bar1_starts_at":"first_downbeat","range_bounds":"inclusive"},
  "beats": [{"t":0.374,"beat":0,"bar":1,"pos_in_bar":1,"is_downbeat":true}],
  "downbeats": [0.374, 2.249]
}
```

## Sync Engine — per-bar beat-match

A single global tempo ratio is **not** enough: humanised / live performances vary
in bar length (verified from pyCrossfade; see DECISIONS), so match **per bar**.

```
sync(A, B, anchor_bar):
  1. From grid_A, grid_B: downbeat/beat times of both.
  2. Overlap: A's bars [anchor_bar .. anchor_bar+N], B's first N bars.
  3. Time-map: for each beat k of B, map src=grid_B.beat[k].t → dst=grid_A.beat[k'].t
     (bar-aligned to A). pyrubberband.timemap_stretch(B, sr, time_map)  # pitch preserved
     → phase-locks every beat of B onto A's grid.
     (Collapses to a near-uniform stretch for constant-tempo clips.)
  4. Sample-level anchor: snap B's anchor downbeat to A's anchor-bar downbeat sample.
  5. Render 60 s overlap = A[overlap] + B_stretched[overlap]  (with headroom).
  6. Verify kick-onset median/max offset over the overlap (onsets.py).
```

One sync routine that is exact on steady tracks and robust on live/variable ones.

## Targets → technique

| Target | What hits it |
|---|---|
| Beat F ≥ 0.90 / Downbeat F ≥ 0.80 | Beat This! (SOTA tracker) |
| Grid drift ≤ 10 ms over 6 min | constant-tempo `(bpm, phase)` refit + regenerated grid |
| Sync kick offset ≤ 5 ms median / ≤ 15 ms max | per-bar timemap + sample-level downbeat anchor + kick verifier |
| Variable-tempo correctness (A5) | piecewise grid + `timemap_stretch` |
| Speed < 60 s / 6 min on CPU | single analysis pass, 22.05 kHz mono, cached grid.json |

## Key decisions (promote to root DECISIONS.md)

- Regenerate the grid from a fitted tempo model for constant tracks — the drift
  target is unreachable from raw beat times.
- Grid as single source of truth — click audition, sync, evals never re-analyse.
- Tracker behind an interface — Beat This! primary; madmom/librosa as measured
  baselines in the eval table (shows judgment).
- Rubber Band over librosa phase-vocoder — better transient/pitch preservation,
  which the kick-offset metric rewards.
- Adopt pyCrossfade's *method* (per-bar matching, downbeat cropping, annotation
  caching) but keep Beat This! as the tracker (stronger than its madmom).

## Open questions / assumptions

- Range bounds for chat commands ("beat 16–32" inclusive vs exclusive) — decided
  inclusive; echo the resolved seconds so the user can see.
- Time-signature inference for 6/8 (A6) needs special handling.
- Without the official test pack, ground truth is self-built — see README / audio/.

## References

- Beat This! (Foscarin et al., ISMIR 2024) — https://arxiv.org/abs/2407.21658 · https://github.com/CPJKU/beat_this
- Böck et al., Joint Beat & Downbeat Tracking with RNNs (ISMIR 2016) — https://archives.ismir.net/ismir2016/paper/000186.pdf
- Vande Veire & De Bie, Automatic DJ mixing (2018) — https://asmp-eurasipjournals.springeropen.com/articles/10.1186/s13636-018-0134-8
- pyCrossfade — https://github.com/dtmfgold/pyCrossfade
- pyrubberband — https://pyrubberband.readthedocs.io/ · mir_eval — https://mir-eval.readthedocs.io/

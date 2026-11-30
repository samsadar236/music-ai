# Part 2 — Chat editing on the beat grid

**Goal.** The user edits the analysed track by chatting in beats and bars. The LLM
turns each message into typed edit operations; deterministic code applies them to
the audio. The hard part is *deciding what the sentence means* and executing it
cleanly — not parsing it.

## Guiding idea

The LLM only ever emits a typed **EDL** (edit decision list) addressed in beats/bars
— it never touches samples or invents times. Deterministic code resolves the EDL
against the current `grid.json` and applies it. This is the "LLM interprets / code
executes" line made concrete, and it is directly adapted from how CutAgent builds an
agent-first editor (machine-first JSON, declarative edits, dry-run before mutation,
structured recoverable errors).

```
chat msg ─▶ [1] LLM Interpreter ─▶ EDL (typed JSON, beats/bars)
                                      │
                           [2] Validator (dry-run) ──invalid──▶ structured error {code, recovery}
                                      │ valid
                                      ▼
                       [3] Echo: restate in beats, bars, AND seconds ──▶ user sees what was understood
                                      │
                                      ▼
              [4] Apply Engine (pure ops; resolve beats→samples via grid)
                 remove · keep-only · repeat/loop · move/insert · fade · gain
                                      │
             [5] Splice (zero-cross snap + equal-power crossfade; keep sr/bit-depth)
                                      ▼
        edited audio ─▶ [6] Grid re-export (grid stays true) ─▶ [7] History snapshot (undo/redo)
                                      │
                      next command is interpreted against the NEW grid
```

## Components

| # | Module | Responsibility |
|---|--------|----------------|
| 1 | `agent/llm_tools.py` | LLM interpreter. Tool/function schemas (one per op); system prompt forbids inventing times — the LLM addresses only beats/bars. Returns an EDL. |
| 2 | `core/edl.py` (validate) | Dry-run validation: resolve every range against the grid, check bounds/feasibility *before* touching audio. |
| 3 | `agent/echo.py` | Echo-before-cut: restate each op in beats, bars, and resulting seconds. |
| 4 | `core/edl.py` (apply) | Pure op functions `(audio, grid, params) → (audio, grid)`. Independent of the LLM, unit-testable. |
| 5 | `core/splice.py` | Click-free joins: nearest zero-crossing + short (≈5–10 ms) equal-power crossfade; preserve sample rate & bit depth. |
| 6 | `core/grid.py` | Re-derive/re-export the grid for the edited audio. |
| 7 | `agent/history.py` | Per-turn snapshot stack → undo/redo. |

## Data contract — the EDL

Shape adapted from CutAgent (`version` + ordered `operations` + explicit output), but
addressed in **musical units** instead of seconds:

```json
{
  "version": "1.0",
  "target": "trackA",
  "operations": [
    {"op": "repeat",  "unit": "beat", "start": 16, "end": 32, "times": 2},
    {"op": "fade",    "unit": "beat", "start": -8, "end": -1, "dir": "out"},
    {"op": "remove",  "unit": "bar",  "start": 5,  "end": 5}
  ]
}
```

Minimum op set (brief): `remove`, `keep_only`, `repeat`/`loop`, `move`/`insert`,
`fade`, `gain`. Each carries `unit` (`beat`|`bar`), `start`, `end`, plus op-specific
params. Operations run in order; the grid is re-derived after the whole EDL applies.

## Structured errors (adopted from CutAgent)

Out-of-range / impossible / unclear requests return an object, never a crash:

```json
{ "error": true, "code": "RANGE_OUT_OF_BOUNDS",
  "message": "Bars 200–210 requested but the track has 82 bars.",
  "recovery": ["Pick a range within 1–82", "Say 'last bar' for bar 82"],
  "context": {"requested": [200, 210], "available_bars": 82} }
```

This maps directly to the brief's "graceful errors" requirement and the eval session
*"Delete bars 200–210"* on a short clip.

## Agent / execution separation

- **Agent layer:** `agent/` — the LLM, the tool schemas, the echo. Produces/validates an EDL.
- **Execution layer:** `core/edl.py` + `core/splice.py` + `core/grid.py` — pure, LLM-free, testable.
- Mirrors CutAgent's split (CLI + JSON contract vs `engine.py`/`operations.py`).

## Key decisions (promote to root DECISIONS.md)

- **EDL in beats/bars, never seconds** — the LLM addresses musical units; code resolves them via the grid. Removes the whole class of "LLM guessed a timestamp" bugs.
- **Dry-run validation before mutation** (from CutAgent) — bounds/feasibility checked before any audio is touched.
- **Structured errors with `code` + `recovery` hints** (from CutAgent) — turns "graceful errors" into a concrete contract.
- **Full snapshot undo/redo** — CutAgent has no undo; the brief requires it. Clips are short, so immutable `(audio, grid, EDL)` snapshots are simpler and safer than inverse-ops.
- **Grid re-derived after every edit** — the next command is interpreted against the edited track.
- **Zero-cross + equal-power crossfade splicing** — the standard click-free join.

## Ambiguity & pushback (where the points are)

- *"Chop out the boring part"* — no measured meaning. Either pick a documented heuristic
  (detect a low-energy / low-novelty section and **name the bars** it will cut) and say so,
  or ask the user. Design this as first-class behaviour; show it in the demo.
- *"cut beat 16–32"* — range bounds are ambiguous (inclusive/exclusive). Decided **inclusive**;
  echo the resolved seconds so the user can verify.

## Open questions / assumptions
- "repeat it twice" = play the range 2× total, or append 2 extra copies (3× total)? Pick one, echo it.
- `move`/`insert` reference point: insert *before* the target beat. Document it.

## References
- CutAgent — agent-first JSON EDL + structured errors — https://github.com/DaKev/cutagent
- WavCraft (Liang et al., ICLR 2024 WS) — LLM → typed audio ops — https://arxiv.org/abs/2403.09527 · https://github.com/JinhuaLiang/WavCraft
- Equal-power crossfade / zero-crossing splicing — standard click-free edit technique

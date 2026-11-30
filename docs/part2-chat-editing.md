# Part 2 — Chat editing on the beat grid

_To be written. Push your plan & mechanisms here._

Skeleton to fill:

- **Goal** — edit the analysed track by chatting in beats/bars. LLM → typed EDL; code applies it.
- **EDL schema** (`core/edl.py` / `schemas.py`) — remove, keep-only, repeat/loop, move/insert, fade, gain; addressed in beats or bars.
- **Apply engine** — pure functions `(audio, grid, params) → (audio, grid)`; resolve beats→samples via the grid.
- **Clean splicing** (`core/splice.py`) — zero-crossing snap + short equal-power crossfade; keep sample rate & bit depth.
- **Echo before you cut** — restate op in beats, bars, and resulting seconds.
- **Grid stays true** — re-export grid after each edit; next command interpreted against it.
- **Undo/redo** — snapshot stack per turn.
- **Graceful errors** — out-of-range / impossible / ambiguous → clear reply, no crash.
- **Ambiguity & pushback** — e.g. "chop out the boring part": pick a documented heuristic and name the bars, or ask.

"""
One chat session on one track: interpret -> validate (dry run) -> echo -> apply -> snapshot.

The loop is the whole Part 2 contract in one place:

    message ─▶ interpreter (LLM or offline rules) ─▶ EDL
             ─▶ core.edl.validate_edl   (structured error, nothing touched, on failure)
             ─▶ agent.echo               (beats, bars AND seconds, BEFORE applying)
             ─▶ core.edl.apply_edl       (pure; grid re-derived)
             ─▶ agent.history snapshot   (undo/redo)

The next message is interpreted against the NEW grid.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from core import grid as G
from core.edl import EDL, EdlError, EdlException, apply_edl, validate_edl
from core.io import write_audio
from core.schemas import BeatGrid

from .echo import echo_error, echo_validation
from .history import History
from .llm_tools import Interpretation, TrackContext


@dataclass
class TurnResult:
    user: str
    kind: str  # edl | error | clarify | undo | redo | message
    text: str
    applied: bool = False
    edl: Optional[EDL] = None
    error: Optional[EdlError] = None
    warnings: List[str] = field(default_factory=list)
    interpreter: str = ""
    bars: int = 0
    duration_s: float = 0.0
    audio_path: Optional[str] = None
    verify: Optional[Dict[str, Any]] = None
    options: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k not in ("edl", "error")}
        d["edl"] = self.edl.model_dump(exclude_none=True) if self.edl else None
        d["error"] = self.error.model_dump() if self.error else None
        return d


class Session:
    def __init__(self, audio: np.ndarray, grid: BeatGrid, interpreter, out_dir=None, prefix: str = "track", verifier=None):
        self.interpreter = interpreter
        self.history = History(audio, grid)
        self.chat_log: List[Dict[str, str]] = []
        self.out_dir = Path(out_dir) if out_dir else None
        self.prefix = prefix
        self.verifier = verifier
        self.turns: List[TurnResult] = []

    # ------------------------------------------------------------- state
    @property
    def audio(self) -> np.ndarray:
        return self.history.current.audio

    @property
    def grid(self) -> BeatGrid:
        return self.history.current.grid

    def _state(self) -> Dict[str, Any]:
        return dict(bars=G.n_bars(self.grid), duration_s=round(self.grid.duration_s, 3))

    def _export(self, tag: str) -> Optional[str]:
        if not self.out_dir:
            return None
        p = self.out_dir / f"{self.prefix}_turn{self.history.current.turn:02d}_{tag}.wav"
        return str(write_audio(p, np.asarray(self.audio), self.grid.sample_rate, self.grid.bit_depth))

    # -------------------------------------------------------------- turn
    def turn(self, message: str) -> TurnResult:
        ctx = TrackContext(np.asarray(self.audio), self.grid)
        try:
            it: Interpretation = self.interpreter.interpret(message, ctx, self.chat_log)
        except Exception as e:  # an interpreter outage must never crash or corrupt the session
            it = Interpretation("message", text=f"The interpreter failed ({type(e).__name__}: {e}). Nothing was changed.", interpreter=getattr(self.interpreter, "name", "?"))
        res = self._dispatch(message, it)
        self.chat_log += [{"role": "user", "content": message}, {"role": "assistant", "content": res.text.split("\n")[0][:300]}]
        self.turns.append(res)
        return res

    def _dispatch(self, message: str, it: Interpretation) -> TurnResult:
        base = dict(user=message, interpreter=it.interpreter, **self._state())
        if it.kind == "undo":
            snap = self.history.undo()
            if snap is None:
                return TurnResult(kind="undo", text="Nothing to undo.", **{**base, **self._state()})
            return TurnResult(kind="undo", text=f"Undid: {snap.label}. Track is back to {G.n_bars(self.grid)} bars, {self.grid.duration_s:.2f} s.", applied=True, audio_path=self._export("undo"), **{**base, **self._state()})
        if it.kind == "redo":
            snap = self.history.redo()
            if snap is None:
                return TurnResult(kind="redo", text="Nothing to redo.", **{**base, **self._state()})
            return TurnResult(kind="redo", text=f"Redid: {snap.label}. Track is {G.n_bars(self.grid)} bars, {self.grid.duration_s:.2f} s.", applied=True, audio_path=self._export("redo"), **{**base, **self._state()})
        if it.kind == "clarify":
            opts = "".join(f"\n  {i + 1}. {o}" for i, o in enumerate(it.options))
            return TurnResult(kind="clarify", text=f"{it.question}{opts}", options=it.options, **base)
        if it.kind == "error":
            return TurnResult(kind="error", text=echo_error(it.error), error=it.error, **base)
        if it.kind != "edl" or it.edl is None:
            return TurnResult(kind="message", text=it.text, **base)

        audio, grid = self.audio, self.grid
        v = validate_edl(grid, it.edl, len(audio))
        if not v.ok:
            return TurnResult(kind="error", text=echo_error(v.error), error=v.error, edl=it.edl, **base)
        echo = echo_validation(v)  # shown BEFORE the cut is made
        try:
            out = apply_edl(np.asarray(audio), grid, it.edl)
        except EdlException as e:  # validation passed but apply refused: still no crash, still no change
            return TurnResult(kind="error", text=echo_error(e.error), error=e.error, edl=it.edl, **base)
        label = "; ".join(f"{r.op} {r.unit}s {r.bar_lo}–{r.bar_hi}" if r.unit == "bar" else f"{r.op} beats {r.beat_lo}–{r.beat_hi}" for r in out.resolved)
        self.history.push(out.audio, out.grid, it.edl, label)
        lines = [echo]
        if it.text:
            lines.append(it.text)
        lines += [f"Warning: {w}" for w in out.warnings if not w.startswith("op ")]
        lines.append(f"Applied. Track is now {G.n_bars(out.grid)} bars, {out.grid.duration_s:.2f} s (grid re-derived). Say 'undo' to revert.")
        res = TurnResult(kind="edl", text="\n".join(lines), applied=True, edl=it.edl, warnings=out.warnings, interpreter=it.interpreter, audio_path=self._export("edit"), user=message, **self._state())
        if self.verifier:
            res.verify = self.verifier(out.audio, out.grid)
        return res


def verify_against_tracker(audio: np.ndarray, grid: BeatGrid, tracker=None) -> Dict[str, Any]:
    """
    Proof that 'the grid stays true' after an edit: run an INDEPENDENT tracker pass on the
    edited audio and compare it with the re-derived grid (beat F-measure at +-70 ms, and the
    constant phase offset / detrended drift between the two). Slow-ish; opt-in (``--verify``).
    """
    from core.evaluate import _f, drift_stats
    from core.io import analysis_copy
    from core.tracker import BeatThisTracker

    tr = tracker or BeatThisTracker()
    raw = tr.track(analysis_copy(np.asarray(audio), grid.sample_rate), 22050)
    est = G.beat_times(grid)
    ds = drift_stats(est, raw.beat_times)
    return dict(
        beat_f_vs_fresh_tracker=round(_f(raw.beat_times, est), 4),
        phase_offset_ms=round(ds["phase_offset_ms"], 2),
        detrended_max_ms=round(ds["detrended_max_ms"], 2),
        grid_beats=len(est), tracker_beats=len(raw.beat_times),
    )

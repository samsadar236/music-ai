"""
LLM interpreter (tool calling): chat message + current grid -> a typed EDL.

The line this file holds: the LLM only INTERPRETS. It addresses audio in beats and
bars through one tool per EDL op; it never emits seconds, never estimates tempo or
beat positions. Anything that needs a measurement is a tool that CODE executes:

* ``find_boring_section`` - measured low-energy/low-activity bars (core.sections)
* ``locate_seconds``      - when the USER speaks in seconds, code converts to beats/bars

The client is anything with an Anthropic-style ``client.messages.create(...)`` (the real
SDK, or a scripted stub in tests). The API key comes from the environment / .env.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from core import grid as G
from core.edl import EDL, EdlError, EdlException, OP_MODELS, parse_edl
from core.schemas import BeatGrid
from core.sections import find_boring_section

DEFAULT_MODEL = "claude-sonnet-5-5"


class LLMUnavailable(RuntimeError):
    """No API key / SDK / network: use the offline rules interpreter instead."""


@dataclass
class TrackContext:
    audio: np.ndarray
    grid: BeatGrid


@dataclass
class Interpretation:
    kind: str  # "edl" | "clarify" | "undo" | "redo" | "message" | "error"
    edl: Optional[EDL] = None
    text: str = ""
    question: str = ""
    options: List[str] = field(default_factory=list)
    heuristic: Optional[Dict[str, Any]] = None
    error: Optional[EdlError] = None
    interpreter: str = ""


# ------------------------------------------------------------------ prompt
SYSTEM_PROMPT = """\
You are the interpreter inside an audio editing agent. The user edits one music track by chatting.
Your ONLY job is to turn each message into tool calls. Deterministic code measures the audio and
executes the edit; you never touch samples.

HARD RULES
1. NEVER invent, estimate or output times. No seconds, no timestamps, no tempo or beat-position
   guesses. Every edit is addressed in BEATS or BARS with integer start/end. Tempo, bar counts and
   beat positions are measured by code and given to you in TRACK STATE; do not re-derive them.
2. If the user speaks in seconds ("remove 0:30 to 0:45"), call locate_seconds and use the bars/beats
   it returns. Do not convert yourself.
3. If a request is out of range ("delete bars 200-210" on a 16-bar track), still pass exactly what the
   user asked: code validates and returns a clear error. Do NOT clamp, shrink or "fix" the numbers.
4. If you are unsure what is meant, ask (ask_clarification) instead of guessing. Ask short, with
   concrete options. Do not ask when the request is clear.

CONVENTIONS (the same ones the code uses)
- Beats are numbered from 0 (the grid's global beat index); bars from 1. Ranges are INCLUSIVE:
  bars 5-8 is four bars; beats 16-32 is 17 beats. Negative numbers count from the end:
  beat -1 / bar -1 is the last one, so "the last 8 beats" is start -8, end -1.
- Use unit "bar" when the user says bars/measures, "beat" when they say beats.
- move/insert place material BEFORE the target beat/bar; to="end" puts it after the last one.
- repeat: times = how many times the section is heard IN TOTAL ("repeat it twice" -> times=2).
  If the user says "N more times" / "N extra copies", set count_mode="extra".
- One tool call per operation, in the order they should run. Each op runs on the track as the
  previous op left it, so addresses SHIFT after removals/moves. When removing several separate
  places, issue the later ones first so earlier addresses stay valid.
- "cut X and repeat it twice" means: extract X and play it twice. Do keep_only on X, then repeat the
  whole kept range (beats 0..n-1, or bars 1..n). Say in your reply that you read it that way.

AMBIGUOUS REQUESTS
- "chop out the boring part" has no measured meaning. Call find_boring_section. If it is confident,
  emit ONE remove op for the bars it returns, set note to the heuristic and reason it gives, and in
  your reply NAME the bars and the heuristic. If it is not confident, call ask_clarification and list
  its candidates as options. Never pick bars yourself.

OTHER
- "undo" / "go back" -> undo tool. "redo" -> redo tool.
- If the request is not an edit this agent can make (change pitch/key/tempo, EQ, add effects, etc.),
  say so briefly in text and call no tool.
- Keep any text to one or two short sentences. The system prints the exact resolved edit itself
  (beats, bars and seconds), so do not repeat numbers you were not given.
"""

_UNIT = {"type": "string", "enum": ["beat", "bar"], "description": "beat (0-based) or bar (1-based)"}
_INT = {"type": "integer"}
_NOTE = {"type": "string", "description": "Optional short reason, shown to the user."}


def _op_tool(name: str, desc: str, extra: Optional[Dict[str, Any]] = None, required: Optional[List[str]] = None) -> Dict[str, Any]:
    props = {
        "unit": _UNIT,
        "start": {**_INT, "description": "First beat/bar, inclusive. Negative counts from the end."},
        "end": {**_INT, "description": "Last beat/bar, inclusive. Negative counts from the end."},
        "note": _NOTE,
    }
    props.update(extra or {})
    return {"name": name, "description": desc, "input_schema": {"type": "object", "properties": props, "required": ["unit", "start", "end"] + (required or [])}}


_TO = {"description": "Insert BEFORE this beat/bar number (same unit), or the string \"end\" for after the last.", "anyOf": [{"type": "integer"}, {"type": "string", "enum": ["end"]}]}

TOOLS: List[Dict[str, Any]] = [
    _op_tool("remove", "Delete a range; the audio after it closes up the gap."),
    _op_tool("keep_only", "Keep only this range and drop everything else."),
    _op_tool(
        "repeat",
        "Repeat a range in place (alias: loop). times = total number of times it is heard.",
        {"times": {"type": "integer", "minimum": 1, "maximum": 64}, "count_mode": {"type": "string", "enum": ["total", "extra"], "description": "total (default): times is the total plays. extra: times is additional copies."}},
        ["times"],
    ),
    _op_tool("move", "Move a range so it sits before the target beat/bar (or at the end).", {"to": _TO}, ["to"]),
    _op_tool("insert", "Insert a COPY of a range before the target beat/bar (or at the end); the original stays.", {"to": _TO}, ["to"]),
    _op_tool(
        "fade", "Fade the range in or out.",
        {"dir": {"type": "string", "enum": ["in", "out"]}, "curve": {"type": "string", "enum": ["cosine", "linear", "equal_power"]}},
        ["dir"],
    ),
    _op_tool("gain", "Change loudness over a range by a number of dB (negative = quieter).", {"gain_db": {"type": "number", "minimum": -60, "maximum": 24}}, ["gain_db"]),
    {"name": "undo", "description": "Undo the previous edit.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "redo", "description": "Redo the edit that was just undone.", "input_schema": {"type": "object", "properties": {}}},
    {
        "name": "ask_clarification",
        "description": "Ask the user one short question when the request is genuinely ambiguous. Nothing is edited.",
        "input_schema": {"type": "object", "properties": {"question": {"type": "string"}, "options": {"type": "array", "items": {"type": "string"}}}, "required": ["question"]},
    },
    {
        "name": "find_boring_section",
        "description": "Code measures which consecutive bars are lowest in loudness and onset activity. Returns whether it is confident, the bars, and the heuristic used. Use for vague requests like 'the boring part'.",
        "input_schema": {"type": "object", "properties": {"window_bars": {"type": "integer", "minimum": 1, "maximum": 32}}},
    },
    {
        "name": "locate_seconds",
        "description": "Code converts a time span the USER gave in seconds into the beats and bars it covers. You never convert seconds yourself.",
        "input_schema": {"type": "object", "properties": {"start_s": {"type": "number"}, "end_s": {"type": "number"}}, "required": ["start_s", "end_s"]},
    },
]
OP_TOOLS = set(OP_MODELS) | {"loop"}
CONTROL_TOOLS = {"undo", "redo", "ask_clarification"}
ANALYSIS_TOOLS = {"find_boring_section", "locate_seconds"}


def state_summary(grid: BeatGrid) -> str:
    nb = G.n_bars(grid)
    return (
        "TRACK STATE (measured by code from the beat grid; do not re-estimate):\n"
        f"- {nb} bars (bars 1-{nb}), {len(grid.beats)} beats (beats 0-{len(grid.beats) - 1}), "
        f"{G.beats_per_bar(grid)} beats per bar, time signature {grid.time_signature}\n"
        f"- tempo {grid.tempo_bpm:.2f} BPM ({grid.tempo_type}); duration {grid.duration_s:.2f} s"
    )


# --------------------------------------------------------- analysis tools
def locate_seconds(grid: BeatGrid, start_s: float, end_s: float) -> Dict[str, Any]:
    """Seconds -> the beats/bars that span them (the beat containing each time; end is inclusive)."""
    if end_s < start_s:
        start_s, end_s = end_s, start_s
    t = G.beat_times(grid)
    if len(t) == 0 or end_s < 0 or start_s > grid.duration_s:
        return {"error": True, "message": f"{start_s}-{end_s} s is outside the track (0-{grid.duration_s:.2f} s)"}
    lo = int(max(0, np.searchsorted(t, start_s, side="right") - 1))
    hi = int(max(lo, np.searchsorted(t, min(end_s, grid.duration_s), side="left") - 1))
    hi = min(hi, len(t) - 1)
    return {
        "beats": [lo, hi], "bars": [grid.beats[lo].bar, grid.beats[hi].bar],
        "note": "range starts on the beat containing start_s and ends on the beat containing end_s; confirm bars to the user",
    }


def run_analysis_tool(name: str, args: Dict[str, Any], ctx: TrackContext) -> Dict[str, Any]:
    if name == "find_boring_section":
        r = find_boring_section(ctx.audio, ctx.grid, window_bars=args.get("window_bars"))
        cands = [
            {"bars": [c.bar_lo, c.bar_hi], "contrast_std": float(c.contrast), "db_below_median_bar": float(c.drop_db), "activity_drop": float(c.activity_drop)}
            for c in r.candidates
        ]
        return {"confident": bool(r.confident), "best_bars": [r.best.bar_lo, r.best.bar_hi] if r.best else None,
                "heuristic": r.heuristic, "reason": r.reason, "candidates": cands}
    if name == "locate_seconds":
        return locate_seconds(ctx.grid, float(args.get("start_s", 0)), float(args.get("end_s", 0)))
    return {"error": True, "message": f"unknown analysis tool {name}"}


# ------------------------------------------------------------ interpreter
def make_client():
    """Real Anthropic client. Key from ANTHROPIC_API_KEY (environment or a gitignored .env)."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        pass
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise LLMUnavailable("ANTHROPIC_API_KEY is not set (put it in .env, which is gitignored)")
    try:
        import anthropic
    except Exception as e:  # pragma: no cover
        raise LLMUnavailable(f"anthropic SDK not installed: {e}") from e
    return anthropic.Anthropic()


def _block_dict(b: Any) -> Dict[str, Any]:
    if hasattr(b, "model_dump"):
        return b.model_dump(exclude_none=True)
    d = {"type": b.type}
    for k in ("id", "name", "input", "text"):
        if hasattr(b, k):
            d[k] = getattr(b, k)
    return d


class LLMInterpreter:
    name = "llm"

    def __init__(self, client: Any = None, model: Optional[str] = None, max_rounds: int = 4, max_tokens: int = 1024):
        self._client = client
        self.model = model or os.environ.get("BEAT_AGENT_MODEL", DEFAULT_MODEL)
        self.max_rounds = max_rounds
        self.max_tokens = max_tokens

    @property
    def client(self):
        if self._client is None:
            self._client = make_client()
        return self._client

    def interpret(self, message: str, ctx: TrackContext, chat_log: Optional[List[Dict[str, str]]] = None) -> Interpretation:
        msgs: List[Dict[str, Any]] = [dict(m) for m in (chat_log or [])[-8:]]
        msgs.append({"role": "user", "content": f"{state_summary(ctx.grid)}\n\nUSER: {message}"})
        ops: List[Dict[str, Any]] = []
        texts: List[str] = []
        heuristic: Optional[Dict[str, Any]] = None
        for _ in range(self.max_rounds):
            resp = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=SYSTEM_PROMPT, tools=TOOLS, messages=msgs)
            blocks = list(resp.content)
            texts += [b.text for b in blocks if b.type == "text" and getattr(b, "text", "").strip()]
            uses = [b for b in blocks if b.type == "tool_use"]
            if not uses:
                break
            results, analysed, terminal = [], False, None
            for tu in uses:
                args = dict(tu.input or {})
                if tu.name in OP_TOOLS:
                    ops.append({"op": tu.name, **args})
                    results.append({"type": "tool_result", "tool_use_id": tu.id, "content": "recorded"})
                elif tu.name in ("undo", "redo"):
                    terminal = terminal or Interpretation(tu.name)
                    results.append({"type": "tool_result", "tool_use_id": tu.id, "content": "ok"})
                elif tu.name == "ask_clarification":
                    terminal = Interpretation("clarify", question=str(args.get("question", "")), options=[str(o) for o in args.get("options", [])])
                    results.append({"type": "tool_result", "tool_use_id": tu.id, "content": "asked"})
                elif tu.name in ANALYSIS_TOOLS:
                    out = run_analysis_tool(tu.name, args, ctx)
                    if tu.name == "find_boring_section":
                        heuristic = out
                    analysed = True
                    results.append({"type": "tool_result", "tool_use_id": tu.id, "content": json.dumps(out)})
                else:
                    results.append({"type": "tool_result", "tool_use_id": tu.id, "content": f"unknown tool {tu.name}", "is_error": True})
            if terminal is not None or not analysed:
                if terminal is not None:
                    terminal.text, terminal.interpreter = " ".join(texts), self.name
                    return terminal
                break
            msgs.append({"role": "assistant", "content": [_block_dict(b) for b in blocks]})
            msgs.append({"role": "user", "content": results})
        text = " ".join(texts).strip()
        if ops:
            try:
                edl = parse_edl({"operations": ops})
            except EdlException as e:
                return Interpretation("error", text=text, error=e.error, interpreter=self.name)
            _attach_heuristic_note(edl, heuristic)
            return Interpretation("edl", edl=edl, text=text, heuristic=heuristic, interpreter=self.name)
        return Interpretation("message", text=text or "I didn't find an edit in that.", heuristic=heuristic, interpreter=self.name)


def _attach_heuristic_note(edl: EDL, heuristic: Optional[Dict[str, Any]]) -> None:
    """If the section came from the measured heuristic, make sure the echo says so (even if the LLM forgot)."""
    if not heuristic or not heuristic.get("confident"):
        return
    for op in edl.operations:
        if op.unit == "bar" and [op.start, op.end] == heuristic.get("best_bars") and not op.note:
            op.note = f"{heuristic['reason']}; heuristic: {heuristic['heuristic']}"

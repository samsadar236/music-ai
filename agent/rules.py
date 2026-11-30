"""
Offline rules interpreter - a deliberately small regex parser, NOT the LLM.

It exists so sessions can run headlessly (CI, no API key, no network) and so the
pipeline can be tested end to end. It understands a handful of explicit phrasings and
refuses everything else with a pointer to the LLM interpreter. It emits the very same
typed EDL, and the vague "boring part" request goes through the same measured heuristic
(core.sections) - it never guesses bars.

Real phrase coverage is intentionally narrow: the LLM interpreter
(agent/llm_tools.py) is the actual interpreter for open-ended chat.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from core.edl import EDL, EdlException, parse_edl

from .llm_tools import Interpretation, TrackContext, _attach_heuristic_note, run_analysis_tool

NUM_WORDS = {"once": 1, "one": 1, "twice": 2, "two": 2, "thrice": 3, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
DASH = r"\s*(?:-|–|—|to|through|thru|until)\s*"
UNIT = r"(?P<unit>beats?|bars?|measures?)"
NUM = r"(\d+|" + "|".join(NUM_WORDS) + r")"


def _n(tok: str) -> int:
    t = tok.lower()
    return NUM_WORDS[t] if t in NUM_WORDS else int(t)


def _unit(u: str) -> str:
    return "bar" if u.lower().startswith(("bar", "measure")) else "beat"


def _range(m: "re.Match[str]") -> Dict[str, int]:
    a = int(m.group("a"))
    b = m.group("b")
    return {"start": a, "end": int(b) if b is not None else a}


_RANGE = rf"{UNIT}\s+(?P<a>-?\d+)(?:{DASH}(?P<b>-?\d+))?"
_TAIL = rf"(?P<which>first|last)\s+(?P<n>\d+)\s+{UNIT}"

P_UNDO = re.compile(r"^\s*(undo|go back|revert|take that back)\b", re.I)
P_REDO = re.compile(r"^\s*(redo|do that again|put it back)\b", re.I)
P_BORING = re.compile(r"\b(boring|dull|weakest|flattest|least interesting)\b", re.I)
P_CUT_REPEAT = re.compile(rf"\b(?:cut|extract|take|isolate)\s+(?:out\s+)?{_RANGE}\s+and\s+(?:then\s+)?(?:repeat|loop)\s+it\s+(?:(?P<k>\d+)\s+times?|(?P<w>twice|thrice))", re.I)
P_REMOVE = re.compile(rf"\b(?:delete|remove|cut\s+out|chop\s+out|cut|chop|drop|trim\s+out)\s+(?:out\s+)?(?:the\s+)?{_RANGE}", re.I)
P_KEEP = re.compile(rf"\bkeep\s+only\s+(?:the\s+)?{_RANGE}", re.I)
P_REPEAT = re.compile(rf"\b(?:repeat|loop)\s+(?:the\s+)?{_RANGE}\s+(?:(?P<extra>{NUM})\s+(?:more|extra|additional)\s+times?|{NUM}\s+times?|(?P<w>twice|thrice|once))", re.I)
P_FADE_T = re.compile(rf"\bfade\s+(?P<dir>in|out)\s+(?:the\s+)?{_TAIL}", re.I)
P_FADE_R = re.compile(rf"\bfade\s+(?P<dir>in|out)\s+(?:over\s+)?(?:the\s+)?{_RANGE}", re.I)
P_GAIN_A = re.compile(rf"\b(?P<verb>raise|boost|increase|lower|reduce|turn\s+down|turn\s+up)\s+(?:the\s+)?(?:volume|gain|level)?\s*(?:of\s+)?{_RANGE}\s+by\s+(?P<db>\d+(?:\.\d+)?)\s*db", re.I)
P_GAIN_B = re.compile(rf"\bgain\s+(?P<db>[+-]?\d+(?:\.\d+)?)\s*db\s+(?:on|over|for)\s+(?:the\s+)?{_RANGE}", re.I)
P_MOVE = re.compile(rf"\bmove\s+(?:the\s+)?{_RANGE}\s+(?:to|before)\s+(?:(?P<end>the\s+end)|(?P<start>the\s+(?:start|beginning))|(?:before\s+)?{UNIT.replace('unit', 'unit2')}\s+(?P<to>\d+))", re.I)
P_INSERT = re.compile(rf"\b(?:insert|duplicate|copy)\s+(?:a\s+copy\s+of\s+)?(?:the\s+)?{_RANGE}\s+(?:before|at|to)\s+(?:(?P<end>the\s+end)|(?:{UNIT.replace('unit', 'unit2')}\s+(?P<to>\d+)))", re.I)

SUPPORTED = (
    "remove/delete/cut bars|beats A-B · keep only bars A-B · repeat bars A-B twice|N times|N more times · "
    "cut bars A-B and repeat it twice · fade out the last N beats|bars · gain / raise|lower bars A-B by X dB · "
    "move bars A-B to before bar C · insert bars A-B before bar C · chop out the boring part · undo · redo"
)


class RulesInterpreter:
    name = "rules (offline, not an LLM)"

    def interpret(self, message: str, ctx: TrackContext, chat_log: Optional[List[Dict[str, str]]] = None) -> Interpretation:
        m = message.strip()
        if P_UNDO.search(m):
            return Interpretation("undo", interpreter=self.name)
        if P_REDO.search(m):
            return Interpretation("redo", interpreter=self.name)
        ops: Optional[List[Dict[str, Any]]] = None
        heuristic = None
        text = ""
        if P_BORING.search(m) and re.search(r"\b(cut|chop|remove|delete|trim|drop|lose|get rid)\b", m, re.I):
            out = run_analysis_tool("find_boring_section", {}, ctx)
            heuristic = out
            if out["confident"]:
                lo, hi = out["best_bars"]
                ops = [{"op": "remove", "unit": "bar", "start": lo, "end": hi, "note": f"{out['reason']}; heuristic: {out['heuristic']}"}]
                text = f"'Boring' isn't measurable, so I used a stated heuristic and picked bars {lo}–{hi}."
            else:
                opts = [f"bars {c['bars'][0]}–{c['bars'][1]} ({c['db_below_median_bar']:.1f} dB below the median bar)" for c in out["candidates"]]
                return Interpretation(
                    "clarify", interpreter=self.name, heuristic=heuristic,
                    question=f"I can't tell which part is boring: {out['reason']}. Which should I cut?", options=opts + ["tell me the bars yourself"],
                )
        elif mm := P_CUT_REPEAT.search(m):
            u = _unit(mm.group("unit"))
            r = _range(mm)
            times = int(mm.group("k")) if mm.group("k") else NUM_WORDS[mm.group("w").lower()]
            n = r["end"] - r["start"] + 1
            ops = [
                {"op": "keep_only", "unit": u, **r},
                {"op": "repeat", "unit": u, "start": 0 if u == "beat" else 1, "end": n - 1 if u == "beat" else n, "times": times},
            ]
            text = "I read 'cut … and repeat it' as: extract that section and play it that many times (the rest of the track is dropped; say 'undo' if you wanted it repeated in place)."
        elif mm := P_KEEP.search(m):
            ops = [{"op": "keep_only", "unit": _unit(mm.group("unit")), **_range(mm)}]
        elif mm := P_REPEAT.search(m):
            if mm.group("extra"):
                times, mode = _n(mm.group("extra")), "extra"
            else:
                tm = re.search(rf"(?:{NUM}\s+times?|(twice|thrice|once))\s*$", m.strip(" .!"), re.I)
                tok = (tm.group(1) or tm.group(2)) if tm else (mm.group("w") or "2")
                times, mode = _n(tok), "total"
            ops = [{"op": "repeat", "unit": _unit(mm.group("unit")), **_range(mm), "times": times, "count_mode": mode}]
        elif mm := P_FADE_T.search(m):
            u, n = _unit(mm.group("unit")), int(mm.group("n"))
            if mm.group("which").lower() == "last":
                r = {"start": -n, "end": -1}
            else:
                r = {"start": 0, "end": n - 1} if u == "beat" else {"start": 1, "end": n}
            ops = [{"op": "fade", "unit": u, **r, "dir": mm.group("dir").lower()}]
        elif mm := P_FADE_R.search(m):
            ops = [{"op": "fade", "unit": _unit(mm.group("unit")), **_range(mm), "dir": mm.group("dir").lower()}]
        elif (mm := P_GAIN_A.search(m)) or (mm := P_GAIN_B.search(m)):
            db = float(mm.group("db"))
            verb = (mm.groupdict().get("verb") or "").lower()
            if verb in ("lower", "reduce", "turn down"):
                db = -abs(db)
            ops = [{"op": "gain", "unit": _unit(mm.group("unit")), **_range(mm), "gain_db": db}]
        elif (mm := P_MOVE.search(m)) or (mm := P_INSERT.search(m)):
            kind = "move" if mm.re is P_MOVE else "insert"
            u2 = mm.groupdict().get("unit2")
            if u2 and _unit(u2) != _unit(mm.group("unit")):
                return Interpretation("clarify", interpreter=self.name, question="Please give the range and the destination in the same unit (both beats or both bars).", options=[])
            ops = [{"op": kind, "unit": _unit(mm.group("unit")), **_range(mm), "to": _target(mm)}]
        elif mm := P_REMOVE.search(m):
            ops = [{"op": "remove", "unit": _unit(mm.group("unit")), **_range(mm)}]
        if ops is None:
            return Interpretation("message", interpreter=self.name, text=f"(offline rules interpreter) I couldn't parse that. I understand: {SUPPORTED}. Set ANTHROPIC_API_KEY to use the LLM interpreter for open-ended requests.")
        try:
            edl = parse_edl({"operations": ops})
        except EdlException as e:
            return Interpretation("error", error=e.error, interpreter=self.name)
        _attach_heuristic_note(edl, heuristic)
        return Interpretation("edl", edl=edl, text=text, heuristic=heuristic, interpreter=self.name)


def _target(mm: "re.Match[str]"):
    if mm.group("end"):
        return "end"
    if mm.groupdict().get("start"):
        return 1 if _unit(mm.group("unit")) == "bar" else 0
    return int(mm.group("to"))

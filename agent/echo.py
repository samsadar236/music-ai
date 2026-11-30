"""
Echo-before-cut: restate each op in beats, bars AND seconds before it is applied,
so the user can verify what was understood (and what the range bounds resolved to).

Pure formatting of the validator's ``ResolvedOp`` records - no LLM, no audio.
"""
from __future__ import annotations

from typing import List

from core.edl import EdlError, ResolvedOp, Validation


def _s(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{t:.2f} s" if m < 1 else f"{int(m)}:{s:05.2f} ({t:.2f} s)"


def _span(r: ResolvedOp) -> str:
    bars = f"bar {r.bar_lo}" if r.bar_lo == r.bar_hi else f"bars {r.bar_lo}–{r.bar_hi}"
    beats = f"beat {r.beat_lo}" if r.beat_lo == r.beat_hi else f"beats {r.beat_lo}–{r.beat_hi}"
    return f"{bars} ({beats}) · {_s(r.t_start)} → {_s(r.t_end)} ({r.duration_s:.2f} s, {r.n_beats} beats)"


def _where(r: ResolvedOp) -> str:
    t = r.target or {}
    if t.get("where") == "end":
        return f"the end of the track ({_s(t['t'])})"
    bar = f"bar {t['bar']}, " if "bar" in t else ""
    return f"before {bar}beat {t['beat']} ({_s(t['t'])})"


def echo_op(r: ResolvedOp) -> str:
    p = r.params
    if r.op == "remove":
        head = f"Remove {_span(r)}"
    elif r.op == "keep_only":
        head = f"Keep only {_span(r)} and drop everything else"
    elif r.op == "repeat":
        c = p.get("copies_total", p.get("times", 2))
        extra = c - 1
        mode = f"{extra} extra {'copy' if extra == 1 else 'copies'}" if extra else "no extra copies"
        head = f"Repeat {_span(r)}: heard {c}× in total ({mode})"
    elif r.op == "move":
        head = f"Move {_span(r)} to {_where(r)}"
    elif r.op == "insert":
        head = f"Insert a copy of {_span(r)} at {_where(r)} (original stays)"
    elif r.op == "fade":
        head = f"Fade {p.get('dir', 'out')} ({p.get('curve', 'cosine')}) over {_span(r)}"
    elif r.op == "gain":
        head = f"Change gain by {p.get('gain_db', 0):+.1f} dB over {_span(r)}"
    else:  # pragma: no cover - schema guards this
        head = f"{r.op} {_span(r)}"
    tail = ""
    if r.duration_after_s != r.duration_before_s or r.bars_after != r.bars_before:
        tail = f" → track {r.duration_before_s:.2f} s → {r.duration_after_s:.2f} s, {r.bars_before} → {r.bars_after} bars"
    out = f"{r.index + 1}. {head}{tail}."
    if r.unit == "beat" and r.beats_per_bar and r.n_beats % r.beats_per_bar:
        out += (
            f" (Beat ranges are inclusive: that is {r.n_beats} beats, not a whole number of bars. "
            f"For exactly {r.n_beats - 1}, say 'beats {r.beat_lo}–{r.beat_hi - 1}'.)"
        )
    if r.note:
        out += f" Why: {r.note}"
    for w in r.warnings:
        out += f" Note: {w}"
    return out


def echo_validation(v: Validation) -> str:
    lines: List[str] = ["I understood:"] + [echo_op(r) for r in v.resolved]
    if v.result_duration_s is not None:
        lines.append(f"Result: {v.result_duration_s:.2f} s, {v.result_bars} bars.")
    return "\n".join(lines)


def echo_error(e: EdlError) -> str:
    lines = [f"I can't do that: {e.message}"]
    if e.recovery:
        lines.append("You could:")
        lines += [f"  - {r}" for r in e.recovery]
    return "\n".join(lines)

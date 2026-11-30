"""
The EDL (edit decision list): schema, dry-run validator, and pure apply functions.

The LLM only ever EMITS an EDL addressed in beats/bars. Nothing here calls an LLM.
Code resolves every range against the BeatGrid, validates it BEFORE touching audio
(structured, recoverable errors - no crashes), and applies it with pure functions
``(audio, grid, params) -> (audio, grid)``.

Conventions (frozen with the grid; echoed to the user):
* Beat indices are the grid's global 0-based ``beat`` index; bars are 1-based.
* Negative indices count from the end (beat -1 = last beat, bar -1 = last bar).
* Ranges are INCLUSIVE: ``bar 5..8`` = four bars, ``beat 16..32`` = 17 beats.
  A range covers from the start of its first beat to the start of the beat after
  its last one (to the end of the audio for the final beat).
* ``move`` / ``insert`` put material BEFORE the target beat/bar; target ``"end"`` (or
  ``n_beats`` / ``n_bars + 1``) means after the last one.
* ``repeat.times`` = how many times the range is heard IN TOTAL (``times: 2`` plays it
  twice). ``count_mode: "extra"`` makes ``times`` the number of ADDITIONAL copies.
* Operations run in order, each on the result of the previous one, so addresses always
  refer to the CURRENT track. The grid is re-derived after every step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from . import grid as G
from .schemas import BeatGrid
from .splice import DEFAULT_FADE_MS, DEFAULT_SNAP_MS, apply_fade, apply_gain, splice_pieces

MAX_REPEAT = 64
MAX_OPS = 32
MAX_OUTPUT_S = 3600.0

Unit = Literal["beat", "bar"]


# ===================================================================== errors
class EdlError(BaseModel):
    """Structured, recoverable error - returned, never raised at the validator boundary."""

    error: Literal[True] = True
    code: str
    message: str
    recovery: List[str] = []
    context: Dict[str, Any] = {}
    op_index: Optional[int] = None


class EdlException(Exception):
    """Internal carrier so deep helpers can bail out with a structured error."""

    def __init__(self, error: EdlError):
        super().__init__(error.message)
        self.error = error


def _err(code, message, recovery=(), **context) -> EdlException:
    return EdlException(EdlError(code=code, message=message, recovery=list(recovery), context=context))


# ===================================================================== schema
class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")
    unit: Unit
    start: int
    end: int
    note: Optional[str] = Field(None, description="Short human-readable reason, shown in the echo.")


class RemoveOp(_Base):
    op: Literal["remove"]


class KeepOnlyOp(_Base):
    op: Literal["keep_only"]


class RepeatOp(_Base):
    op: Literal["repeat"]
    times: int = Field(2, ge=1, le=MAX_REPEAT)
    count_mode: Literal["total", "extra"] = "total"


class MoveOp(_Base):
    op: Literal["move"]
    to: Union[int, Literal["end"]]


class InsertOp(_Base):
    op: Literal["insert"]
    to: Union[int, Literal["end"]]


class FadeOp(_Base):
    op: Literal["fade"]
    dir: Literal["in", "out"]
    curve: Literal["cosine", "linear", "equal_power"] = "cosine"


class GainOp(_Base):
    op: Literal["gain"]
    gain_db: float = Field(..., ge=-60.0, le=24.0)


Op = Annotated[Union[RemoveOp, KeepOnlyOp, RepeatOp, MoveOp, InsertOp, FadeOp, GainOp], Field(discriminator="op")]
OP_MODELS = {m.model_fields["op"].annotation.__args__[0]: m for m in (RemoveOp, KeepOnlyOp, RepeatOp, MoveOp, InsertOp, FadeOp, GainOp)}
_OP_ALIASES = {"loop": "repeat"}
_TIME_KEYS = {"t", "time", "times_s", "timestamp", "seconds", "sec", "secs", "ms", "start_s", "end_s", "start_ms", "end_ms", "at_s", "duration_s"}


class EDL(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal["1.0"] = "1.0"
    target: str = "trackA"
    operations: List[Op] = Field(..., min_length=1, max_length=MAX_OPS)
    rationale: Optional[str] = Field(None, description="Why these ops (used for heuristic edits).")

    @model_validator(mode="before")
    @classmethod
    def _aliases(cls, data):
        if isinstance(data, dict) and isinstance(data.get("operations"), list):
            ops = []
            for o in data["operations"]:
                if isinstance(o, dict) and o.get("op") in _OP_ALIASES:
                    o = {**o, "op": _OP_ALIASES[o["op"]]}
                ops.append(o)
            data = {**data, "operations": ops}
        return data


def parse_edl(obj: Any) -> EDL:
    """Dict / JSON-string / EDL -> EDL, or raise EdlException with a structured error (never a crash)."""
    import json

    if isinstance(obj, EDL):
        return obj
    if isinstance(obj, (str, bytes)):
        try:
            obj = json.loads(obj)
        except Exception as e:
            raise _err("SCHEMA_INVALID", f"The EDL is not valid JSON: {e}", ["Resend the edit as a JSON object with an 'operations' list"])
    if isinstance(obj, list):  # a bare operations list is fine
        obj = {"operations": obj}
    if not isinstance(obj, dict):
        raise _err("SCHEMA_INVALID", "The EDL must be an object with an 'operations' list.", ["Resend as {operations: [...]}"])
    # the LLM must address beats/bars only - flag any time-like field explicitly
    for i, o in enumerate(obj.get("operations") or []):
        if isinstance(o, dict):
            bad = sorted(k for k in o if k.lower() in _TIME_KEYS)
            if bad:
                raise _err(
                    "TIME_IN_EDL",
                    f"Operation {i + 1} uses time field(s) {bad}. Edits are addressed in beats or bars, never seconds.",
                    ["Re-express the range with unit 'beat' or 'bar' and integer start/end"],
                    op_index=i, fields=bad,
                )
            if "op" in o and o["op"] not in OP_MODELS and o["op"] not in _OP_ALIASES:
                raise _err(
                    "UNKNOWN_OP",
                    f"Operation {i + 1}: unknown op {o['op']!r}.",
                    [f"Use one of: {', '.join(sorted(OP_MODELS) + sorted(_OP_ALIASES))}"],
                    op_index=i,
                )
    try:
        return EDL.model_validate(obj)
    except ValidationError as e:
        first = e.errors()[0]
        loc = ".".join(str(x) for x in first["loc"])
        raise _err(
            "SCHEMA_INVALID",
            f"The EDL is malformed at '{loc}': {first['msg']}.",
            ["Check unit (beat|bar), integer start/end, and the op's required parameters"],
            problems=[{"loc": ".".join(map(str, x["loc"])), "msg": x["msg"]} for x in e.errors()[:5]],
        )


def parse_edl_safe(obj: Any) -> Tuple[Optional[EDL], Optional[EdlError]]:
    try:
        return parse_edl(obj), None
    except EdlException as e:
        return None, e.error


# =============================================================== resolution
@dataclass
class Span:
    """A resolved inclusive beat range, in beats, bars and samples."""

    lo: int
    hi: int
    s_sample: int
    e_sample: int
    bar_lo: int
    bar_hi: int
    t_start: float
    t_end: float

    @property
    def n_beats(self) -> int:
        return self.hi - self.lo + 1


def _norm_beat(i: int, n: int) -> int:
    return n + i if i < 0 else i


def _norm_bar(i: int, nb: int) -> int:
    return nb + i + 1 if i < 0 else i


def _bar_beats(grid: BeatGrid, bar: int) -> Tuple[int, int]:
    idx = [b.beat for b in grid.beats if b.bar == bar]
    return idx[0], idx[-1]


def _beat_sample(grid: BeatGrid, i: int, n_samples: int) -> int:
    if i >= len(grid.beats):
        return n_samples
    return int(min(n_samples, max(0, round(grid.beats[i].t * grid.sample_rate))))


def resolve_span(grid: BeatGrid, unit: str, start: int, end: int, n_samples: Optional[int] = None) -> Span:
    """Resolve ``unit start..end`` (inclusive, negatives from the end) or raise a structured error."""
    n_samples = n_samples if n_samples is not None else int(round(grid.duration_s * grid.sample_rate))
    nbeats, nbars = G.n_beats(grid), G.n_bars(grid)
    if nbeats == 0:
        raise _err("NO_GRID", "The track has no beat grid to address.", ["Analyse the track first"])
    if unit == "bar":
        if nbars == 0:
            raise _err("NO_BARS", "The grid has no bars (no downbeat found).", ["Address the edit in beats instead"])
        s, e = _norm_bar(start, nbars), _norm_bar(end, nbars)
        if start == 0 or end == 0:
            raise _err("INVALID_INDEX", "Bars are numbered from 1 (bar 0 does not exist).", ["Use bar 1 for the first bar", "Use -1 for the last bar"], requested=[start, end], available_bars=nbars)
        if not (1 <= s <= nbars and 1 <= e <= nbars):
            avail = f"1–{nbars}"
            rec = [f"Pick a range within {avail}", f"Say 'last bar' for bar {nbars}"]
            if 1 <= s <= nbars < e:
                rec.append(f"Use bars {start}–{nbars} to go to the end")
            raise _err(
                "RANGE_OUT_OF_BOUNDS",
                f"Bars {start}–{end} requested but the track has {nbars} bars.",
                rec, requested=[start, end], available_bars=nbars, available_beats=nbeats,
            )
        if s > e:
            raise _err("RANGE_REVERSED", f"Bar range {start}–{end} runs backwards.", [f"Did you mean bars {end}–{start}?"], requested=[start, end])
        lo, hi = _bar_beats(grid, s)[0], _bar_beats(grid, e)[1]
    else:
        s, e = _norm_beat(start, nbeats), _norm_beat(end, nbeats)
        if not (0 <= s < nbeats and 0 <= e < nbeats):
            rec = [f"Pick a range within 0–{nbeats - 1}", "Say 'last beat' for the final beat"]
            if 0 <= s < nbeats <= e:
                rec.append(f"Use beats {start}–{nbeats - 1} to go to the end")
            raise _err(
                "RANGE_OUT_OF_BOUNDS",
                f"Beats {start}–{end} requested but the track has {nbeats} beats (0–{nbeats - 1}).",
                rec, requested=[start, end], available_beats=nbeats, available_bars=nbars,
            )
        if s > e:
            raise _err("RANGE_REVERSED", f"Beat range {start}–{end} runs backwards.", [f"Did you mean beats {end}–{start}?"], requested=[start, end])
        lo, hi = s, e
    s_sample = _beat_sample(grid, lo, n_samples)
    e_sample = _beat_sample(grid, hi + 1, n_samples)
    if e_sample <= s_sample:
        raise _err("RANGE_EMPTY", "That range has no audio in it.", ["Pick a different range"], requested=[start, end])
    sr = grid.sample_rate
    return Span(lo, hi, s_sample, e_sample, grid.beats[lo].bar, grid.beats[hi].bar, s_sample / sr, e_sample / sr)


def resolve_target(grid: BeatGrid, unit: str, to: Union[int, str], n_samples: int) -> Tuple[int, dict]:
    """Resolve a move/insert target ("before beat/bar ``to``"; ``"end"`` = after the last) to a sample index."""
    nbeats, nbars = G.n_beats(grid), G.n_bars(grid)
    if to == "end":
        return n_samples, {"where": "end", "t": n_samples / grid.sample_rate}
    if unit == "bar":
        k = _norm_bar(int(to), nbars)
        if to == 0 or not (1 <= k <= nbars + 1):
            raise _err("TARGET_OUT_OF_BOUNDS", f"Target bar {to} is outside 1–{nbars + 1} (use {nbars + 1} or 'end' for the very end).", [f"Pick a target bar within 1–{nbars + 1}", "Use 'end' to place it after the last bar"], requested=to, available_bars=nbars)
        if k == nbars + 1:
            return n_samples, {"where": "end", "t": n_samples / grid.sample_rate}
        i = _bar_beats(grid, k)[0]
        return _beat_sample(grid, i, n_samples), {"bar": k, "beat": i, "t": grid.beats[i].t}
    k = _norm_beat(int(to), nbeats)
    if not (0 <= k <= nbeats):
        raise _err("TARGET_OUT_OF_BOUNDS", f"Target beat {to} is outside 0–{nbeats}.", [f"Pick a target beat within 0–{nbeats}", "Use 'end' to place it after the last beat"], requested=to, available_beats=nbeats)
    if k == nbeats:
        return n_samples, {"where": "end", "t": n_samples / grid.sample_rate}
    return _beat_sample(grid, k, n_samples), {"beat": k, "bar": grid.beats[k].bar, "t": grid.beats[k].t}


# =================================================================== planning
@dataclass
class Plan:
    """What an op will do, computed from the grid alone (so validation == execution)."""

    kind: Literal["pieces", "envelope"]
    span: Span
    out_samples: int
    pieces: List[Tuple[int, int]] = field(default_factory=list)  # source sample ranges in output order
    envelope: Dict[str, Any] = field(default_factory=dict)
    target: Optional[dict] = None
    copies: Optional[int] = None
    warnings: List[str] = field(default_factory=list)


def _coerce(op) -> Any:
    if isinstance(op, BaseModel):
        return op
    if isinstance(op, dict):
        return parse_edl({"operations": [op]}).operations[0]
    raise _err("SCHEMA_INVALID", f"Cannot interpret {type(op).__name__} as an op")


def plan_op(grid: BeatGrid, op, n_samples: Optional[int] = None) -> Plan:
    op = _coerce(op)
    N = n_samples if n_samples is not None else int(round(grid.duration_s * grid.sample_rate))
    sp = resolve_span(grid, op.unit, op.start, op.end, N)
    s, e = sp.s_sample, sp.e_sample
    if op.op == "remove":
        if s <= 0 and e >= N:
            raise _err("WOULD_EMPTY_TRACK", "That would remove the entire track.", ["Pick a smaller range", "Use keep_only to keep a section instead"], requested=[op.start, op.end])
        return Plan("pieces", sp, N - (e - s), pieces=[(0, s), (e, N)])
    if op.op == "keep_only":
        return Plan("pieces", sp, e - s, pieces=[(s, e)])
    if op.op == "repeat":
        copies = op.times if op.count_mode == "total" else op.times + 1
        warn = []
        if copies == 1:
            warn.append("This repeat plays the range once in total, so it changes nothing.")
        out = N + (copies - 1) * (e - s)
        if out / grid.sample_rate > MAX_OUTPUT_S:
            raise _err("RESULT_TOO_LONG", f"Repeating {copies}× would make the track {out / grid.sample_rate / 60:.0f} min long.", [f"Use fewer than {MAX_REPEAT} repeats or a shorter range"], copies=copies)
        return Plan("pieces", sp, out, pieces=[(0, s)] + [(s, e)] * copies + [(e, N)], copies=copies, warnings=warn)
    if op.op in ("move", "insert"):
        T, tinfo = resolve_target(grid, op.unit, op.to, N)
        warn: List[str] = []
        if op.op == "insert":
            return Plan("pieces", sp, N + (e - s), pieces=[(0, T), (s, e), (T, N)], target=tinfo, warnings=warn)
        if s < T < e:
            raise _err("TARGET_INSIDE_RANGE", "The destination is inside the range being moved.", ["Pick a destination before the range start or after its end"], range=[op.start, op.end], target=op.to)
        if T in (s, e):
            warn.append("The destination is where the range already is, so nothing moves.")
            return Plan("pieces", sp, N, pieces=[(0, N)], target=tinfo, warnings=warn)
        pieces = [(0, T), (s, e), (T, s), (e, N)] if T < s else [(0, s), (e, T), (s, e), (T, N)]
        return Plan("pieces", sp, N, pieces=pieces, target=tinfo, warnings=warn)
    if op.op == "fade":
        return Plan("envelope", sp, N, envelope=dict(kind="fade", dir=op.dir, curve=op.curve))
    if op.op == "gain":
        warn = ["Boosting gain can clip; any clipped samples will be reported."] if op.gain_db > 0 else []
        return Plan("envelope", sp, N, envelope=dict(kind="gain", gain_db=op.gain_db), warnings=warn)
    raise _err("UNKNOWN_OP", f"Unknown op {op.op!r}")


# ===================================================================== grid
def remap_grid(grid: BeatGrid, plan: Plan) -> BeatGrid:
    """Carry the grid through a pieces-plan (beats follow their audio) and re-derive it."""
    sr = grid.sample_rate
    src = np.array([round(b.t * sr) for b in grid.beats])
    times: List[float] = []
    flags: List[bool] = []
    conf: List[float] = []
    out_pos = 0
    for s, e in plan.pieces:
        if e <= s:
            continue
        sel = np.where((src >= s) & (src < e))[0]
        for i in sel:
            times.append((src[i] - s + out_pos) / sr)
            flags.append(grid.beats[i].is_downbeat)
            c = grid.beats[i].confidence
            conf.append(np.nan if c is None else c)
        out_pos += e - s
    if not times:
        raise _err("NO_BEATS_LEFT", "That edit would leave no beats in the track.", ["Keep at least one beat", "Pick a smaller range"])
    return G.rederive_grid(grid, times, flags, plan.out_samples / sr, np.array(conf))


def plan_grid(grid: BeatGrid, plan: Plan) -> BeatGrid:
    """The grid after ``plan``: re-derived for 'pieces' plans, unchanged for envelopes (fade/gain)."""
    return remap_grid(grid, plan) if plan.kind == "pieces" else grid


# ================================================================== resolved
class ResolvedOp(BaseModel):
    """An op with everything resolved to beats, bars AND seconds (what the echo prints)."""

    index: int
    op: str
    unit: str
    beat_lo: int
    beat_hi: int
    n_beats: int
    bar_lo: int
    bar_hi: int
    t_start: float
    t_end: float
    duration_s: float
    params: Dict[str, Any] = {}
    target: Optional[Dict[str, Any]] = None
    bars_before: int
    bars_after: int
    duration_before_s: float
    duration_after_s: float
    beats_per_bar: int
    note: Optional[str] = None
    warnings: List[str] = []


def _resolved(i: int, op, grid: BeatGrid, plan: Plan, new_grid: BeatGrid) -> ResolvedOp:
    sp = plan.span
    params = {k: v for k, v in op.model_dump().items() if k not in ("op", "unit", "start", "end", "note", "to")}
    if plan.copies is not None:
        params["copies_total"] = plan.copies
    return ResolvedOp(
        index=i, op=op.op, unit=op.unit, beat_lo=sp.lo, beat_hi=sp.hi, n_beats=sp.n_beats,
        bar_lo=sp.bar_lo, bar_hi=sp.bar_hi, t_start=round(sp.t_start, 3), t_end=round(sp.t_end, 3),
        duration_s=round(sp.t_end - sp.t_start, 3), params=params, target=plan.target,
        bars_before=G.n_bars(grid), bars_after=G.n_bars(new_grid),
        duration_before_s=round(grid.duration_s, 3), duration_after_s=round(plan.out_samples / grid.sample_rate, 3),
        beats_per_bar=G.beats_per_bar(grid), note=op.note, warnings=list(plan.warnings),
    )


# ================================================================ validation
class Validation(BaseModel):
    ok: bool
    error: Optional[EdlError] = None
    resolved: List[ResolvedOp] = []
    warnings: List[str] = []
    result_duration_s: Optional[float] = None
    result_bars: Optional[int] = None


def validate_edl(grid: BeatGrid, edl: Any, n_samples: Optional[int] = None) -> Validation:
    """
    Dry run: resolve every op against the (progressively edited) grid and check
    bounds/feasibility WITHOUT touching audio. Returns a Validation; never raises.
    """
    try:
        edl = parse_edl(edl)
    except EdlException as e:
        return Validation(ok=False, error=e.error)
    cur, N = grid, n_samples if n_samples is not None else int(round(grid.duration_s * grid.sample_rate))
    resolved: List[ResolvedOp] = []
    warnings: List[str] = []
    for i, op in enumerate(edl.operations):
        try:
            plan = plan_op(cur, op, N)
            nxt = plan_grid(cur, plan)
        except EdlException as e:
            err = e.error.model_copy(update={"op_index": i})
            err.message = f"Operation {i + 1} ({op.op}): {err.message}" if len(edl.operations) > 1 else err.message
            return Validation(ok=False, error=err, resolved=resolved)
        r = _resolved(i, op, cur, plan, nxt)
        resolved.append(r)
        warnings += [f"op {i + 1}: {w}" for w in plan.warnings]
        cur, N = nxt, plan.out_samples
    return Validation(ok=True, resolved=resolved, warnings=warnings, result_duration_s=round(N / grid.sample_rate, 3), result_bars=G.n_bars(cur))


# ==================================================================== apply
def _check_audio(audio: np.ndarray, grid: BeatGrid) -> None:
    if audio.ndim not in (1, 2) or len(audio) == 0:
        raise _err("BAD_AUDIO", "Audio must be a non-empty (n,) or (n, channels) array.")
    if abs(len(audio) - grid.duration_s * grid.sample_rate) > grid.sample_rate * 0.05:
        raise _err("GRID_AUDIO_MISMATCH", f"The grid says {grid.duration_s:.2f}s but the audio is {len(audio) / grid.sample_rate:.2f}s - they are out of sync.", ["Reload the track so the grid and audio match"])


def _apply_plan(audio: np.ndarray, grid: BeatGrid, plan: Plan, fade_ms: float, snap_ms: float) -> Tuple[np.ndarray, BeatGrid]:
    sr = grid.sample_rate
    if plan.kind == "pieces":
        res = splice_pieces(audio, plan.pieces, sr, fade_ms=fade_ms, snap_ms=snap_ms)
        if len(res.audio) != plan.out_samples:  # defensive: the plan and the splice must agree
            raise _err("INTERNAL_LENGTH_MISMATCH", f"Internal error: planned {plan.out_samples} samples, produced {len(res.audio)}.")
        return res.audio, remap_grid(grid, plan)
    env, sp = plan.envelope, plan.span
    if env["kind"] == "fade":
        out = apply_fade(audio, sp.s_sample, sp.e_sample, env["dir"], env["curve"])
    else:
        out = apply_gain(audio, sp.s_sample, sp.e_sample, env["gain_db"], sr)
    return out, grid


def _make_apply(opname: str):
    def apply(audio: np.ndarray, grid: BeatGrid, params, fade_ms: float = DEFAULT_FADE_MS, snap_ms: float = DEFAULT_SNAP_MS) -> Tuple[np.ndarray, BeatGrid]:
        op = _coerce(params if not isinstance(params, dict) else {"op": opname, **params})
        if op.op != opname:
            raise _err("SCHEMA_INVALID", f"apply_{opname} got a {op.op!r} op")
        _check_audio(audio, grid)
        plan = plan_op(grid, op, len(audio))
        return _apply_plan(audio, grid, plan, fade_ms, snap_ms)

    apply.__name__ = f"apply_{opname}"
    apply.__doc__ = f"Pure: ({opname}) ``(audio, grid, params) -> (audio, grid)``. Raises EdlException on invalid params (validate first)."
    return apply


apply_remove = _make_apply("remove")
apply_keep_only = _make_apply("keep_only")
apply_repeat = _make_apply("repeat")
apply_move = _make_apply("move")
apply_insert = _make_apply("insert")
apply_fade_op = _make_apply("fade")
apply_gain_op = _make_apply("gain")
APPLY = {
    "remove": apply_remove, "keep_only": apply_keep_only, "repeat": apply_repeat, "move": apply_move,
    "insert": apply_insert, "fade": apply_fade_op, "gain": apply_gain_op,
}


@dataclass
class ApplyResult:
    audio: np.ndarray
    grid: BeatGrid
    resolved: List[ResolvedOp]
    warnings: List[str] = field(default_factory=list)


def apply_edl(audio: np.ndarray, grid: BeatGrid, edl: Any, fade_ms: float = DEFAULT_FADE_MS, snap_ms: float = DEFAULT_SNAP_MS) -> ApplyResult:
    """
    Validate (dry run), then apply every op in order. Raises EdlException ONLY if the EDL is
    invalid - in which case NOTHING has been applied (audio is untouched). The grid in the
    result is the re-derived grid of the edited audio.
    """
    edl = parse_edl(edl)
    _check_audio(audio, grid)
    v = validate_edl(grid, edl, len(audio))
    if not v.ok:
        raise EdlException(v.error)
    cur_a, cur_g = audio, grid
    warnings = list(v.warnings)
    for op in edl.operations:
        plan = plan_op(cur_g, op, len(cur_a))
        cur_a, cur_g = _apply_plan(cur_a, cur_g, plan, fade_ms, snap_ms)
        if np.issubdtype(cur_a.dtype, np.floating):
            peak = float(np.abs(cur_a).max()) if len(cur_a) else 0.0
            if peak > 1.0:
                n_clip = int((np.abs(cur_a) > 1.0).sum())
                cur_a = np.clip(cur_a, -1.0, 1.0)
                warnings.append(f"{op.op}: {n_clip} samples exceeded full scale (peak {peak:.2f}) and were clipped.")
    return ApplyResult(cur_a, cur_g, v.resolved, warnings)

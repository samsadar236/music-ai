"""
Grid Refiner - the brains of Part 1. Produces the canonical grid.json.

- Constant-vs-variable tempo detection (coefficient of variation of inter-beat
  intervals, plus the residual of a single global fit so slow ramps that have a
  small per-beat CV are still caught).
- Constant-tempo model: fit a single (bpm, phase) by least squares, then
  REGENERATE a perfectly regular grid -> this is what hits the <=10 ms drift
  target over 6 minutes. We do NOT store the tracker's jittery raw times.
- Variable-tempo path: segment the inter-beat-interval series at tempo steps and
  fit a *continuous piecewise-linear* t(n) (hinge regression) -> piecewise grid.
  Zero knots == the constant model, so there is one code path for both.
- Bar / position-in-bar indexing; time-signature inference from downbeat spacing
  (and, for the 6/8 case, the sub-beat feel of the audio).
- Per-beat confidence from model activations.
- Caches grid.json so reruns skip the slow analysis.

Conventions (frozen in schemas.Conventions): beat index 0-based; bar index
1-based with bar 1 starting at the first downbeat; beats before the first
downbeat are a pickup and get bar 0.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .schemas import Beat, BeatGrid

# ---------------------------------------------------------------- thresholds
CV_MAX = 0.03  # robust CV of inter-beat intervals below which tempo is "steady"
RESIDUAL_P95_MAX_S = 0.035  # p95 |beat - global linear fit| below which a single (bpm, phase) holds
MIN_SEGMENT_BEATS = 6  # shortest tempo segment
SIGMA_FLOOR_S = 0.004  # position-noise floor (the tracker is quantised to 20 ms frames)
MIN_BEATS = 4


class GridError(ValueError):
    """Raised when a grid cannot be built (e.g. too few beats)."""


@dataclass
class FitReport:
    tempo_type: str
    cv: float
    residual_p95_ms: float
    knots: List[int]
    n_input: int
    n_dropped: int


# ------------------------------------------------------------------ fitting
def _clean_and_index(times: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Sort, drop spurious double detections, and assign each beat an integer index
    n (so a missed beat leaves a gap in n rather than corrupting the fit).
    Returns (times, n, n_dropped).
    """
    from scipy.ndimage import median_filter

    t = np.unique(np.asarray(times, dtype=float))
    dropped = 0
    for _ in range(3):
        if len(t) < 3:
            break
        dt = np.diff(t)
        local = median_filter(dt, size=9, mode="nearest")
        bad = np.where(dt < 0.5 * local)[0] + 1  # the later beat of a too-close pair
        if len(bad) == 0:
            break
        dropped += len(bad)
        t = np.delete(t, bad)
    if len(t) < MIN_BEATS:
        raise GridError(f"need at least {MIN_BEATS} beats to build a grid, got {len(t)}")
    dt = np.diff(t)
    local = median_filter(dt, size=9, mode="nearest")
    steps = np.maximum(1, np.rint(dt / local)).astype(int)
    n = np.concatenate([[0], np.cumsum(steps)])
    return t, n, dropped


def _select_knots(nf: np.ndarray, t: np.ndarray, max_knots: int = 80) -> List[int]:
    """
    Greedy forward selection of hinge knots for t(n), in POSITION space (where
    tempo drift accumulates and is easy to see - interval-space change-point
    tests cannot resolve a slow ramp whose per-beat step is below the noise).

    Each round adds the knot that most reduces the squared position error
    (orthogonal-matching-pursuit scoring), subject to a minimum segment length,
    and stops when the gain is no longer worth a parameter (BIC-style, with the
    noise sigma estimated robustly from second differences).
    """
    N = len(nf)
    lo, hi = int(np.ceil(nf[0])) + MIN_SEGMENT_BEATS, int(np.floor(nf[-1])) - MIN_SEGMENT_BEATS
    if hi < lo or N < 2 * MIN_SEGMENT_BEATS:
        return []
    cand = np.arange(lo, hi + 1)
    H = np.maximum(0.0, nf[:, None] - cand[None, :])
    step = np.diff(nf)
    ok = (step[:-1] == 1) & (step[1:] == 1)
    d2 = (t[2:] - 2 * t[1:-1] + t[:-2])[ok]
    sigma = SIGMA_FLOOR_S
    if len(d2) > 8:
        sigma = max(sigma, 1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6))
    thresh = 3.0 * np.log(N) * sigma**2
    cols = _design(nf, [])
    knots: List[int] = []
    allowed = np.ones(len(cand), dtype=bool)
    for _ in range(max_knots):
        Q, _r = np.linalg.qr(cols)
        r = t - Q @ (Q.T @ t)
        Hp = H - Q @ (Q.T @ H)
        nrm = np.maximum((Hp**2).sum(0), 1e-12)
        score = (Hp.T @ r) ** 2 / nrm
        score[~allowed] = -1.0
        k = int(np.argmax(score))
        if score[k] < thresh:
            break
        knots.append(int(cand[k]))
        cols = np.concatenate([cols, H[:, k : k + 1]], axis=1)
        allowed &= np.abs(cand - cand[k]) >= MIN_SEGMENT_BEATS
        if not allowed.any():
            break
    return sorted(knots)


def _design(n: np.ndarray, knots: Sequence[float]) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    return np.stack([np.ones_like(n), n] + [np.maximum(0.0, n - k) for k in knots], axis=1)


def _robust_fit(n: np.ndarray, t: np.ndarray, knots: Sequence[float], period: float):
    """Least squares t = f(n) with a few rounds of gross-outlier rejection. Returns (coef, inlier_mask)."""
    inl = np.ones(len(t), dtype=bool)
    coef = None
    for _ in range(4):
        A = _design(n, knots)
        if inl.sum() < A.shape[1] + 1:
            break
        coef, *_ = np.linalg.lstsq(A[inl], t[inl], rcond=None)
        res = t - A @ coef
        mad = np.median(np.abs(res[inl] - np.median(res[inl]))) * 1.4826
        lim = max(4 * mad, 0.1 * period, 0.03)
        new = np.abs(res) < lim
        if new.sum() < A.shape[1] + 1 or np.array_equal(new, inl):
            inl = new if new.sum() >= A.shape[1] + 1 else inl
            break
        inl = new
    if coef is None:
        A = _design(n, knots)
        coef, *_ = np.linalg.lstsq(A, t, rcond=None)
    return coef, inl


def fit_beat_model(raw_times: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, FitReport]:
    """
    Fit the tempo model to raw beat times and REGENERATE the beat positions.

    Returns (n_regen, t_regen, report) where ``n_regen`` are the contiguous
    integer beat indices spanned by the input (relative to the first beat) and
    ``t_regen`` their model times: ``t = phase + n*period`` for a constant
    track, a continuous piecewise-linear curve otherwise.
    """
    t, n, dropped = _clean_and_index(np.asarray(raw_times, float))
    nf = n.astype(float)
    period0 = float(np.median(np.diff(t) / np.maximum(1, np.diff(n))))

    # --- global single (bpm, phase) fit + the two constant-tempo tests.
    # The tests use PLAIN least squares with no outlier rejection: rejecting
    # beats far from the line would throw away exactly the late-segment beats
    # of a tempo step and make a variable track look constant.
    A0 = _design(nf, [])
    plain, *_ = np.linalg.lstsq(A0, t, rcond=None)
    res = t - A0 @ plain
    ibi = np.diff(t)[np.diff(n) == 1]
    cv = float(np.std(ibi) / np.mean(ibi)) if len(ibi) > 3 else 0.0
    resid_p95 = float(np.percentile(np.abs(res), 95))
    constant = cv < CV_MAX and resid_p95 < RESIDUAL_P95_MAX_S
    coef, inl = _robust_fit(nf, t, [], period0)

    knots: List[int] = []
    if not constant:
        knots = _select_knots(nf, t)
        if knots:
            kcoef, kinl = _robust_fit(nf, t, knots, period0)
            slopes = np.cumsum(kcoef[1:])  # period after each knot
            if np.all(slopes > 0.3 * period0):
                coef, inl = kcoef, kinl
            else:
                knots = []
        # else: failed the constant tests but no tempo segments are resolvable
        # (e.g. loose, humanised playing): keep the single (bpm, phase) fit
        # rather than invent structure; it is reported as "constant" with its
        # measured CV / residual in the FitReport.
    n_regen = np.arange(0, int(n[-1]) + 1)
    t_regen = _design(n_regen, knots) @ coef
    if np.any(np.diff(t_regen) <= 0):  # defensive: never emit a non-monotonic grid
        coef, _ = _robust_fit(nf, t, [], period0)
        knots = []
        t_regen = _design(n_regen, []) @ coef
    report = FitReport(
        tempo_type="variable" if knots else "constant",
        cv=cv,
        residual_p95_ms=resid_p95 * 1000,
        knots=knots,
        n_input=len(raw_times),
        n_dropped=dropped,
    )
    return n_regen, t_regen, report


# ---------------------------------------------------- downbeats & signature
def _mode(values: Sequence[int]) -> Optional[int]:
    if len(values) == 0:
        return None
    vals, counts = np.unique(np.asarray(values), return_counts=True)
    return int(vals[np.argmax(counts)])


BAR_CANDIDATES = range(2, 13)
ACT_KEEP = 0.9  # a smaller bar length is accepted if its mean activation is within 10 % of the best


def _vote_by_activation(act: np.ndarray) -> Optional[Tuple[int, int]]:
    """
    Pick (beats_per_bar, phase) from per-beat downbeat activation: the SMALLEST bar
    length whose best-phase beats are still (almost) as strongly activated as the
    best of any length. A loud mid-bar kick that the tracker sometimes tags as a
    downbeat has a middling activation, so bar length 2 loses to 4 (whereas simply
    taking the mode of the tracker's downbeat gaps picked 2 on our synthetic 4/4).
    """
    best = {}
    for B in BAR_CANDIDATES:
        if 2 * B > len(act):
            continue
        means = np.array([act[p::B].mean() for p in range(B)])
        p = int(np.argmax(means))
        best[B] = (float(means[p]), p)
    if not best:
        return None
    top = max(m for m, _ in best.values())
    if top < 0.2:  # no usable downbeat signal
        return None
    for B in sorted(best):
        if best[B][0] >= ACT_KEEP * top:
            return B, best[B][1]
    return None


def estimate_downbeat_indices(
    t_regen: np.ndarray, downbeat_times: Sequence[float], down_act: Optional[np.ndarray] = None
) -> Tuple[int, int, List[int]]:
    """
    Decide (beats_per_bar, phase) for the regenerated beats.

    With model downbeat activations (``down_act``, one value per regenerated beat) the
    bar length comes from :func:`_vote_by_activation`. Otherwise (madmom/librosa
    baselines, no activations) tracker downbeats are mapped onto beats and the mode of
    their gaps / phases wins. Returns (beats_per_bar, phase, mapped_indices).
    """
    ibi = float(np.median(np.diff(t_regen))) if len(t_regen) > 1 else 1.0
    idx = []
    for d in np.asarray(downbeat_times, float):
        j = int(np.argmin(np.abs(t_regen - d)))
        if abs(t_regen[j] - d) <= 0.5 * ibi:
            idx.append(j)
    idx = sorted(set(idx))
    if down_act is not None and np.all(np.isfinite(down_act)):
        voted = _vote_by_activation(np.asarray(down_act, float))
        if voted is not None:
            return voted[0], voted[1], idx
    if len(idx) < 2:
        return 4, (idx[0] % 4 if idx else 0), idx
    gaps = np.diff(idx)
    bpb = _mode([g for g in gaps if 2 <= g <= 12]) or 4
    phase = _mode([i % bpb for i in idx]) or 0
    return int(bpb), int(phase), idx


def subdivision_feel(y: np.ndarray, sr: int, beat_times: np.ndarray, hop: int = 256) -> Optional[str]:
    """
    'triple' (compound, 6/8-style) vs 'duple' feel: compare onset energy at 1/3 and 2/3
    of each beat interval against the 1/2 point. None if there is too little evidence.
    """
    import librosa

    if len(beat_times) < 8:
        return None
    env = librosa.onset.onset_strength(y=np.asarray(y, np.float32), sr=sr, hop_length=hop)
    fps = sr / hop
    tri, duo = [], []

    def e(t):
        c = int(round(t * fps))
        lo, hi = max(0, c - 1), min(len(env), c + 2)
        return env[lo:hi].max() if hi > lo else 0.0

    for a, b in zip(beat_times[:-1], beat_times[1:]):
        w = b - a
        tri.append(0.5 * (e(a + w / 3) + e(a + 2 * w / 3)))
        duo.append(e(a + w / 2))
    tri_m, duo_m = float(np.mean(tri)), float(np.mean(duo))
    if max(tri_m, duo_m) < 1e-6:
        return None
    if tri_m > 1.3 * duo_m:
        return "triple"
    if duo_m > 1.3 * tri_m:
        return "duple"
    return None


def infer_time_signature(beats_per_bar: int, feel: Optional[str] = None) -> str:
    """
    Beats-per-bar -> time-signature string.

    The tracker's beat is a quarter note in simple meters, but for compound
    meters (6/8, 9/8, 12/8) it is often the dotted-quarter pulse (2/3/4 per bar)
    - so a triple sub-division feel promotes 2->6/8, 3->9/8, 4->12/8. Six beats
    per bar (eighth-note pulse) is read as 6/8.
    """
    b = int(beats_per_bar)
    if feel == "triple" and b in (2, 3, 4):
        return {2: "6/8", 3: "9/8", 4: "12/8"}[b]
    if b == 6:
        return "6/8"
    return f"{b}/4"


# --------------------------------------------------------------- indexing
def index_beats(
    times: Sequence[float],
    is_downbeat: Sequence[bool],
    beats_per_bar: int,
    confidences: Optional[Sequence[float]] = None,
) -> List[Beat]:
    """Assign beat / bar / position indices. Bar 1 starts at the first downbeat; earlier beats are bar 0."""
    times = list(times)
    flags = [bool(f) for f in is_downbeat]
    if not any(flags) and times:
        flags[0] = True  # a grid needs a bar 1; promote the first beat
    first = flags.index(True) if flags else 0
    out: List[Beat] = []
    bar, pos = 0, 0
    for i, (t, d) in enumerate(zip(times, flags)):
        if i < first:
            bar, pos = 0, ((i - first) % beats_per_bar) + 1
        elif d:
            bar, pos = (1 if i == first else bar + 1), 1
        else:
            pos += 1
        out.append(
            Beat(
                t=round(float(t), 6),
                beat=i,
                bar=bar,
                pos_in_bar=pos,
                is_downbeat=d,
                confidence=None if confidences is None or not np.isfinite(confidences[i]) else round(float(confidences[i]), 4),
            )
        )
    return out


def _grid_confidence(beats: List[Beat]) -> float:
    c = [b.confidence for b in beats if b.confidence is not None]
    return round(float(np.mean(c)), 4) if c else 0.0


def _mean_tempo(t: np.ndarray) -> float:
    return float(60.0 * (len(t) - 1) / (t[-1] - t[0])) if len(t) > 1 else 0.0


# ------------------------------------------------------------------ builders
def build_grid(
    beat_times,
    downbeat_times,
    activations,
    sr: int,
    bit_depth: int,
    duration_s: float = 0.0,
    tracker: str = "beat_this",
    y_analysis: Optional[np.ndarray] = None,
    analysis_sr: int = 22050,
) -> BeatGrid:
    """
    Raw tracker output -> canonical BeatGrid (regenerated, indexed, confidence-scored).

    ``sr``/``bit_depth``/``duration_s`` describe the NATIVE audio (what the grid
    will be used against). ``y_analysis`` (optional) lets the 6/8 test look at
    the sub-beat feel.
    """
    n, t_regen, rep = fit_beat_model(beat_times)
    down_act = None
    if activations is not None and getattr(activations, "downbeat", None) is not None:
        down_act = activations.at(t_regen, "downbeat")
    bpb, phase, _ = estimate_downbeat_indices(t_regen, downbeat_times, down_act)
    is_down = [(i % bpb) == phase for i in range(len(t_regen))]
    feel = subdivision_feel(y_analysis, analysis_sr, t_regen) if y_analysis is not None else None
    conf = activations.at(t_regen, "beat") if activations is not None else None
    beats = index_beats(t_regen, is_down, bpb, conf)
    return BeatGrid(
        sample_rate=int(sr),
        bit_depth=int(bit_depth),
        duration_s=round(float(duration_s), 6),
        tempo_bpm=round(_mean_tempo(t_regen), 4),
        time_signature=infer_time_signature(bpb, feel),
        tempo_type=rep.tempo_type,
        confidence=_grid_confidence(beats),
        tracker=tracker,
        beats=beats,
        downbeats=[b.t for b in beats if b.is_downbeat],
    )


def rederive_grid(
    template: BeatGrid,
    beat_times: Sequence[float],
    is_downbeat: Sequence[bool],
    duration_s: float,
    confidences: Optional[Sequence[float]] = None,
) -> BeatGrid:
    """
    Re-derive a clean grid after an edit (Part 2). The beats come from the
    transformed old grid (no tracker run); we re-fit the tempo model so tiny
    splice/zero-crossing offsets don't accumulate, and KEEP the downbeat flags
    (an edit may deliberately leave an irregular bar).
    """
    times = np.asarray(beat_times, float)
    if len(times) < 2:
        beats = index_beats(times, is_downbeat, _beats_per_bar_hint(template), confidences)
        return template.model_copy(
            update=dict(duration_s=round(float(duration_s), 6), beats=beats, downbeats=[b.t for b in beats if b.is_downbeat])
        )
    if len(times) >= MIN_BEATS:
        _, t_regen, rep = fit_beat_model(times)
        if len(t_regen) == len(times):
            times, ttype = t_regen, rep.tempo_type
        else:  # fit disagreed about the beat count; keep measured times
            ttype = template.tempo_type
    else:
        ttype = template.tempo_type
    bpb = _beats_per_bar_hint(template)
    beats = index_beats(times, is_downbeat, bpb, confidences)
    return template.model_copy(
        update=dict(
            duration_s=round(float(duration_s), 6),
            tempo_bpm=round(_mean_tempo(np.asarray([b.t for b in beats])), 4),
            tempo_type=ttype,
            confidence=_grid_confidence(beats),
            beats=beats,
            downbeats=[b.t for b in beats if b.is_downbeat],
        )
    )


# --------------------------------------------------------------- accessors
def beat_times(grid: BeatGrid) -> np.ndarray:
    return np.array([b.t for b in grid.beats], dtype=float)


def downbeat_times(grid: BeatGrid) -> np.ndarray:
    return np.array([b.t for b in grid.beats if b.is_downbeat], dtype=float)


def _beats_per_bar_hint(grid: BeatGrid) -> int:
    """Beats per bar from the grid's own bars (works for 6/8 where it is 2, not 6)."""
    counts = {}
    for b in grid.beats:
        if b.bar >= 1:
            counts[b.bar] = counts.get(b.bar, 0) + 1
    if len(counts) >= 2:
        full = list(counts.values())[:-1] if len(counts) > 2 else list(counts.values())
        m = _mode(full)
        if m:
            return int(m)
    ts = grid.time_signature
    try:
        num, den = (int(x) for x in ts.split("/"))
    except Exception:
        return 4
    return {"6/8": 2, "9/8": 3, "12/8": 4}.get(ts, num)


def beats_per_bar(grid: BeatGrid) -> int:
    return _beats_per_bar_hint(grid)


def n_beats(grid: BeatGrid) -> int:
    return len(grid.beats)


def n_bars(grid: BeatGrid) -> int:
    """Number of bars (the last bar may be partial). 0 if there is no downbeat."""
    return max((b.bar for b in grid.beats), default=0)


def bar_first_beat(grid: BeatGrid, bar: int) -> int:
    """Index of the first beat of ``bar`` (1-based)."""
    for b in grid.beats:
        if b.bar == bar and b.is_downbeat:
            return b.beat
    raise KeyError(f"bar {bar} not in grid (1..{n_bars(grid)})")


def bar_last_beat(grid: BeatGrid, bar: int) -> int:
    last = None
    for b in grid.beats:
        if b.bar == bar:
            last = b.beat
    if last is None:
        raise KeyError(f"bar {bar} not in grid (1..{n_bars(grid)})")
    return last


def local_tempo_bpm(grid: BeatGrid) -> np.ndarray:
    t = beat_times(grid)
    if len(t) < 2:
        return np.array([grid.tempo_bpm])
    ibi = np.diff(t)
    ibi = np.concatenate([ibi, ibi[-1:]])
    return 60.0 / ibi


# --------------------------------------------------------------- persistence
def save_grid(grid: BeatGrid, path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(grid.model_dump_json(indent=1))
    return p


def load_grid(path) -> BeatGrid:
    return BeatGrid.model_validate(json.loads(Path(path).read_text()))


GRID_CACHE_VERSION = "v1"


def cache_path(cache_dir, fingerprint: str, tracker: str) -> Path:
    return Path(cache_dir) / f"{fingerprint}-{tracker}-{GRID_CACHE_VERSION}.json"

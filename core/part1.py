"""
Part 1 command line: one audio file -> grid.json + audition.wav + an accuracy row
(and, optionally, a beat-matched 60 s overlap with a second track).

    python -m core.part1 --audio clip.wav --out out/ [--ref clip.beats]
    python -m core.part1 --audio audio/            # every wav/mp3/flac in a folder
    python -m core.part1 --demo                    # synthetic clip with EXACT ground truth
    python -m core.part1 --audio a.wav --sync-with b.wav --anchor-bar 33

Accuracy is only reported when a reference is available (``--ref``, or a
``<stem>.beats`` / ``<stem>.ref.json`` next to the audio, or ``--demo``);
otherwise the row says so rather than inventing numbers.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

from . import grid as G
from .audition import export_click_audition
from .evaluate import evaluate_grid, evaluate_times, format_row, load_reference
from .io import write_audio
from .pipeline import DEFAULT_CACHE_DIR, analyze
from .schemas import GridEvalRow
from .tracker import TrackerUnavailable, get_tracker

AUDIO_EXT = {".wav", ".mp3", ".flac"}


def _find_ref(audio: Path) -> Optional[Path]:
    for suffix in (".beats", ".ref.json"):
        p = audio.with_suffix(suffix) if suffix == ".beats" else audio.with_name(audio.stem + suffix)
        if p.exists():
            return p
    return None


def _describe(grid) -> str:
    return (
        f"{grid.tempo_bpm:.2f} bpm ({grid.tempo_type}), {grid.time_signature}, "
        f"{len(grid.beats)} beats / {G.n_bars(grid)} bars, confidence {grid.confidence:.2f}"
    )


def run_one(audio: Path, out: Path, tracker: str, cache: str, ref: Optional[Path], baselines: bool, force: bool) -> List[GridEvalRow]:
    a = analyze(audio, tracker=tracker, cache_dir=cache, force=force)
    stem = audio.stem
    grid_path = G.save_grid(a.grid, out / f"{stem}.grid.json")
    aud_path = export_click_audition(a.y, a.sr, a.grid, out / f"{stem}.audition.wav")
    print(f"[{stem}] {_describe(a.grid)}")
    print(f"  grid.json     -> {grid_path}")
    print(f"  audition.wav  -> {aud_path}")
    print(f"  analysis time {a.analysis_time_s:.1f}s{' (cached)' if a.from_cache else ''}")

    rows: List[GridEvalRow] = []
    ref = ref or _find_ref(audio)
    if ref is None:
        print("  accuracy: NOT MEASURED (no reference annotations; pass --ref or use --demo)")
        return rows
    rb, rd = load_reference(ref)
    rows.append(evaluate_grid(a.grid, rb, rd, clip_id=f"{stem} [{tracker} refined]", analysis_time_s=a.analysis_time_s))
    if a.raw is not None:
        rows.append(evaluate_times(a.raw.beat_times, a.raw.downbeat_times, rb, rd, f"{stem} [{tracker} raw]", a.analysis_time_s))
    if baselines:
        import time as _t

        from .io import analysis_copy

        y22 = analysis_copy(a.y, a.sr)
        for name in ("librosa", "madmom"):
            try:
                t0 = _t.perf_counter()
                raw = get_tracker(name).track(y22, 22050)
                dt = _t.perf_counter() - t0
                rows.append(evaluate_times(raw.beat_times, raw.downbeat_times, rb, rd, f"{stem} [{name} raw]", dt))
            except TrackerUnavailable as e:
                print(f"  baseline {name}: unavailable ({str(e)[:90]})")
    print("  accuracy vs reference (+-70 ms; whole clip, no 5 s trim):")
    for r in rows:
        print("   ", format_row(r))
    from .evaluate import drift_stats
    from .grid import beat_times

    ds = drift_stats(beat_times(a.grid), rb)
    print(
        f"  refined-grid drift decomposition: constant phase offset {ds['phase_offset_ms']:+.2f} ms, "
        f"detrended max {ds['detrended_max_ms']:.2f} ms, matched {ds['matched_fraction']:.0%} of reference beats"
    )
    return rows


def run_sync(a_path: Path, b_path: Path, out: Path, tracker: str, cache: str, anchor_bar: int, overlap_s: int) -> None:
    from .sync import SyncError, sync

    A = analyze(a_path, tracker=tracker, cache_dir=cache)
    B = analyze(b_path, tracker=tracker, cache_dir=cache)
    print(f"[sync] A {a_path.name}: {_describe(A.grid)}\n       B {b_path.name}: {_describe(B.grid)}")
    try:
        res = sync(A.y, A.grid, B.y, B.grid, anchor_bar=anchor_bar, overlap_s=overlap_s,
                   out_path=out / f"sync_{b_path.stem}_to_{a_path.stem}_bar{anchor_bar}.wav")
    except SyncError as e:
        print(f"[sync] FAILED ({e.code}): {e}\n       recovery: {e.recovery}")
        return
    r = res.report
    print(f"  {r.stretch_summary}")
    print(f"  kick offset median {r.kick_offset_median_ms:.2f} ms (target <=5)  max {r.kick_offset_max_ms:.2f} ms (target <=15)")
    for w in res.warnings:
        print(f"  warning: {w}")
    print(f"  overlap.wav   -> {r.overlap_path}")


def make_demo(out: Path):
    from evals import synth

    sr = 44100
    y, ref = synth.constant_tempo(bpm=124.0, duration_s=360.0, first_beat_s=0.374, sr=sr, jitter_ms=3.0)
    p = out / "demo_124bpm_6min.wav"
    write_audio(p, y, sr, 16)
    (out / "demo_124bpm_6min.ref.json").write_text(
        json.dumps({"beats": ref.beats.tolist(), "downbeats": ref.downbeats.tolist()})
    )
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Beat Agent Part 1: grid + audition + accuracy (+ sync)")
    ap.add_argument("--audio", help="audio file or a folder of wav/mp3/flac")
    ap.add_argument("--out", default="out", help="output directory (originals are never overwritten)")
    ap.add_argument("--tracker", default="beat_this", choices=["beat_this", "madmom", "librosa"])
    ap.add_argument("--ref", help="reference annotations (.json or .beats) for a single file")
    ap.add_argument("--cache", default=DEFAULT_CACHE_DIR)
    ap.add_argument("--force", action="store_true", help="ignore the grid cache")
    ap.add_argument("--baselines", action="store_true", help="also score librosa/madmom raw output")
    ap.add_argument("--demo", action="store_true", help="generate a synthetic 6-minute clip with exact ground truth")
    ap.add_argument("--sync-with", help="second track B to beat-match onto --audio (A)")
    ap.add_argument("--anchor-bar", type=int, default=1)
    ap.add_argument("--overlap-s", type=int, default=60)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.demo:
        files = [make_demo(out)]
        print(f"[demo] synthetic clip with exact ground truth -> {files[0]}")
    elif args.audio:
        p = Path(args.audio)
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO_EXT) if p.is_dir() else [p]
        if not files:
            print(f"no audio files found in {p}", file=sys.stderr)
            return 2
    else:
        ap.error("give --audio or --demo")

    all_rows: List[GridEvalRow] = []
    try:
        for f in files:
            all_rows += run_one(f, out, args.tracker, args.cache, Path(args.ref) if args.ref else None, args.baselines, args.force)
        if args.sync_with:
            run_sync(files[0], Path(args.sync_with), out, args.tracker, args.cache, args.anchor_bar, args.overlap_s)
    except TrackerUnavailable as e:
        print(f"tracker unavailable: {e}", file=sys.stderr)
        return 3
    if all_rows:
        (out / "report.json").write_text(json.dumps([r.model_dump() for r in all_rows], indent=1))
        print(f"report -> {out / 'report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Part 3 command line + pipeline: clip -> Score JSON -> self-contained synth page -> offline render -> accuracy.

    python -m core.part3 --demo --out out/p3
    python -m core.part3 --audio clip.wav --out out/p3 [--ref-midi ref.mid] [--no-demucs]

Pipeline (all measured by models / DSP; no LLM anywhere):
    Part 1 grid (Beat This!)  ->  Demucs stems (optional)  ->  drum onsets + Basic Pitch
    ->  Score builder  ->  web page (fixed engine + injected score)  ->  Playwright render
    ->  note F-measure vs reference (if any) + rendered-vs-original onset timing
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import grid as G
from .evaluate import note_f_measure, onset_timing
from .io import write_audio
from .page import write_page
from .pipeline import analyze
from .score import DRUM_KICK, build_score
from .separate import separate_stems
from .transcribe import transcribe_drums, transcribe_pitched

VOICE = {"bass": "saw_bass", "lead": "square_lead"}


def load_reference_midi(path) -> Dict[str, List[tuple]]:
    """Reference notes from a MIDI file: {"drums": [(t, pitch)], "bass": [(t, dur, pitch)], "lead": [...]}."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(path))
    ref: Dict[str, List[tuple]] = {"drums": [], "bass": [], "lead": []}
    for inst in pm.instruments:
        for n in inst.notes:
            if inst.is_drum:
                ref["drums"].append((n.start, n.pitch))
            else:
                ref["bass" if n.pitch <= 52 else "lead"].append((n.start, n.end - n.start, n.pitch))
    return ref


def run_part3(audio_path, out_dir, ref: Optional[Dict[str, List[tuple]]] = None, use_demucs: bool = True, cache_dir: str = "grid_cache") -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(audio_path).stem
    timing: Dict[str, float] = {}
    t = time.perf_counter()
    a = analyze(audio_path, cache_dir=cache_dir)
    timing["grid_s"] = time.perf_counter() - t
    y, sr, grid = a.y, a.sr, a.grid
    mono = y if y.ndim == 1 else y.mean(axis=1)

    stems, sep_note = (None, "separation disabled (--no-demucs)")
    if use_demucs:
        t = time.perf_counter()
        stems, sep_note = separate_stems(mono, sr)
        timing["separation_s"] = time.perf_counter() - t

    t = time.perf_counter()
    drums = transcribe_drums(mono, sr, stems)
    pitched = transcribe_pitched(mono, sr, stems, drums)
    timing["transcription_s"] = time.perf_counter() - t

    tracks: Dict[str, Dict[str, Any]] = {"drums": dict(voice="kit808", notes=drums)}
    for name, notes in pitched.items():
        if notes:
            tracks[name] = dict(voice=VOICE[name], notes=notes)
    score = build_score(grid, tracks)
    sd = score.to_json_dict()
    (out / f"{stem}.score.json").write_text(json.dumps(sd, indent=1))
    page = write_page(sd, out / f"{stem}.recreation.html")

    from evals.render import render_score

    t = time.perf_counter()
    rendered, rsr = render_score(sd, loops=1)
    timing["render_s"] = time.perf_counter() - t
    wav = write_audio(out / f"{stem}.rendered.wav", rendered, rsr, 16)

    first_down = next((b.t for b in grid.beats if b.is_downbeat), 0.0)
    drum_src = stems["drums"] if stems else mono
    # fair comparison: the drum stem (or mix) vs the recreation's DRUMS track alone
    rendered_drums, _ = render_score(sd, loops=1, only_tracks=["drums"])
    report: Dict[str, Any] = dict(
        clip=Path(audio_path).name, separation=sep_note, tempo_bpm=score.tempo_bpm, time_signature=score.time_signature, bars=score.bars,
        notes={t_.name: len(t_.notes) for t_ in score.tracks}, files=dict(score=str(out / f"{stem}.score.json"), page=str(page), rendered=str(wav)),
        timing_s={k: round(v, 1) for k, v in timing.items()},
        onset_timing_vs_original=onset_timing(drum_src, rendered_drums, sr, orig_origin_s=first_down) if rsr == sr else "skipped: sample-rate mismatch",
    )
    if ref:
        est = {"drums": [(n[0], n[2]) for n in drums], "bass": pitched.get("bass", []), "lead": pitched.get("lead", [])}
        report["note_f_measure_onset_only_50ms"] = {k: note_f_measure(ref.get(k, []), est[k]) for k in ("drums", "bass", "lead") if ref.get(k)}
    (out / f"{stem}.part3_report.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def make_demo(out: Path):
    from evals import synth

    sr = 44100
    y, truth = synth.music(bpm=110.0, bars=4, sr=sr)
    p = out / "demo_music_4bars.wav"
    if not p.exists():
        write_audio(p, y, sr, 16)
    ref = dict(drums=[(t, pitch) for t, pitch in truth["drums"]], bass=[tuple(n) for n in truth["bass"]], lead=[])
    return p, ref


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Beat Agent Part 3: audio -> score.json -> playable Web Audio page")
    ap.add_argument("--audio")
    ap.add_argument("--out", default="out/part3")
    ap.add_argument("--ref-midi", help="reference MIDI for the note F-measure")
    ap.add_argument("--no-demucs", action="store_true")
    ap.add_argument("--demo", action="store_true", help="synthetic drums+bass clip with exact ground truth")
    ap.add_argument("--cache", default="grid_cache")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ref = None
    if args.demo:
        path, ref = make_demo(out)
    elif args.audio:
        path = Path(args.audio)
        if args.ref_midi:
            ref = load_reference_midi(args.ref_midi)
    else:
        ap.error("give --audio or --demo")
    rep = run_part3(path, out, ref, use_demucs=not args.no_demucs, cache_dir=args.cache)
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

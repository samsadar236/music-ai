"""
Part 2 command line: chat-edit a track, interactively or headlessly from a session file.

    python -m agent.cli --audio clip.wav                       # interactive REPL
    python -m agent.cli --clip demo:structured16               # same, on a synthetic demo clip
    python -m agent.cli --sessions evals/sessions/part2_sessions.json --out out/part2 [--verify]
    python -m agent.cli --sessions ... --only S2_out_of_range --llm rules

Interpreter: ``--llm auto`` (default) uses the LLM if ANTHROPIC_API_KEY is set, else the
offline rules parser (clearly labelled - it is NOT an LLM). The grid always comes from the
Part 1 pipeline (Beat This! -> grid.json); the LLM never sees or produces times.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from core import grid as G
from core.io import write_audio
from core.pipeline import analyze

from .llm_tools import LLMInterpreter, LLMUnavailable, make_client
from .rules import RulesInterpreter
from .session import Session, TurnResult, verify_against_tracker

DEMO_CLIPS = {
    "demo:structured16": "16 bars @120 BPM with a quiet breakdown in bars 9-12",
    "demo:uniform16": "16 bars @120 BPM, uniform groove (no standout section)",
    "demo:short8": "8 bars @120 BPM (short clip for out-of-range tests)",
}


def make_demo_clip(spec: str, out: Path) -> Path:
    from evals import synth

    sr = 44100
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    name = spec.split(":", 1)[1]
    p = clips / f"{name}_v2.wav"  # clips are deterministic; generate once (a loaded file is protected from overwrite)
    if p.exists():
        return p
    kw = dict(sr=sr, jitter_ms=1.5, bar_accent=True)
    if spec == "demo:structured16":
        y, _ = synth.structured(bars=16, quiet_bars=(9, 12), **kw)
    elif spec == "demo:uniform16":
        y, _ = synth.constant_tempo(120.0, 0.4 + 16 * 4 * 0.5 + 0.2, first_beat_s=0.4, **kw)
    elif spec == "demo:short8":
        y, _ = synth.constant_tempo(120.0, 0.4 + 8 * 4 * 0.5 + 0.2, first_beat_s=0.4, **kw)
    else:
        raise SystemExit(f"unknown demo clip {spec!r}; choose from {sorted(DEMO_CLIPS)}")
    write_audio(p, y, sr, 16)
    return p


def build_interpreter(kind: str):
    if kind in ("auto", "anthropic"):
        try:
            return LLMInterpreter(client=make_client()), None
        except LLMUnavailable as e:
            if kind == "anthropic":
                raise SystemExit(f"--llm anthropic needs a key: {e}")
            return RulesInterpreter(), f"[no LLM: {e}] using the offline rules interpreter (NOT an LLM)"
    return RulesInterpreter(), None


def check(expect: Dict[str, Any], r: TurnResult) -> List[str]:
    fails: List[str] = []
    if "kind" in expect and r.kind != expect["kind"]:
        fails.append(f"kind {r.kind!r} != {expect['kind']!r}")
    if "applied" in expect and r.applied != expect["applied"]:
        fails.append(f"applied {r.applied} != {expect['applied']}")
    if "error_code" in expect and (r.error.code if r.error else None) != expect["error_code"]:
        fails.append(f"error_code {r.error.code if r.error else None!r} != {expect['error_code']!r}")
    if "bars" in expect and r.bars != expect["bars"]:
        fails.append(f"bars {r.bars} != {expect['bars']}")
    if "duration_s" in expect and abs(r.duration_s - expect["duration_s"]) > expect.get("tol_s", 0.15):
        fails.append(f"duration {r.duration_s:.2f}s != {expect['duration_s']}s ±{expect.get('tol_s', 0.15)}")
    for s in expect.get("text_contains", []):
        if s not in r.text:
            fails.append(f"text missing {s!r}")
    for s in expect.get("text_not_contains", []):
        if s in r.text:
            fails.append(f"text unexpectedly has {s!r}")
    return fails


def _print_turn(i: int, r: TurnResult, fails: Optional[List[str]]) -> List[str]:
    lines = [f"[{i}] USER: {r.user}", f"    ({r.kind}{', applied' if r.applied else ''}; interpreter: {r.interpreter})"]
    lines += ["    " + ln for ln in r.text.splitlines()]
    if r.verify:
        lines.append(f"    verify (fresh tracker pass vs re-derived grid): {r.verify}")
    if fails is not None:
        lines.append("    expect: " + ("PASS" if not fails else "FAIL - " + "; ".join(fails)))
    print("\n".join(lines))
    return lines


def run_sessions(path: Path, out: Path, llm: str, verify: bool, only: Optional[str], cache: str) -> int:
    spec = json.loads(path.read_text())
    interp, note = build_interpreter(llm)
    if note:
        print(note)
    md: List[str] = [f"# Part 2 chat sessions ({path.name})", "", f"Interpreter: `{interp.name}`", ""]
    total = failed = 0
    results: List[Dict[str, Any]] = []
    for s in spec["sessions"]:
        if only and s["id"] != only:
            continue
        clip = s["clip"]
        audio_path = make_demo_clip(clip, out) if clip.startswith("demo:") else Path(clip)
        a = analyze(audio_path, cache_dir=cache)
        print(f"\n=== {s['id']}: {s['description']}\n    clip {audio_path.name}: {a.grid.tempo_bpm:.2f} BPM {a.grid.time_signature}, {G.n_bars(a.grid)} bars, {a.grid.duration_s:.2f} s")
        sess = Session(a.y, a.grid, interp, out_dir=out / s["id"], prefix=s["id"], verifier=verify_against_tracker if verify else None)
        md += [f"## {s['id']}", s["description"], "", f"Clip: `{audio_path.name}` — {a.grid.tempo_bpm:.2f} BPM {a.grid.time_signature}, {G.n_bars(a.grid)} bars, {a.grid.duration_s:.2f} s", "", "```"]
        for i, m in enumerate(s["messages"], 1):
            say, expect = (m, None) if isinstance(m, str) else (m["say"], m.get("expect"))
            r = sess.turn(say)
            fails = check(expect, r) if expect else None
            md += _print_turn(i, r, fails)
            results.append({"session": s["id"], "turn": i, **r.to_dict(), "expect_failures": fails})
            if fails is not None:
                total += 1
                failed += bool(fails)
        md += ["```", ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "transcript.md").write_text("\n".join(md))
    (out / "transcript.json").write_text(json.dumps(results, indent=1, default=str))
    print(f"\nexpectations: {total - failed}/{total} passed · transcript -> {out / 'transcript.md'}")
    return 1 if failed else 0


def repl(audio_path: Path, out: Path, llm: str, cache: str, verify: bool) -> int:
    interp, note = build_interpreter(llm)
    if note:
        print(note)
    a = analyze(audio_path, cache_dir=cache)
    sess = Session(a.y, a.grid, interp, out_dir=out, prefix=audio_path.stem, verifier=verify_against_tracker if verify else None)
    print(f"{audio_path.name}: {a.grid.tempo_bpm:.2f} BPM {a.grid.time_signature}, {G.n_bars(a.grid)} bars, {a.grid.duration_s:.2f} s. Type an edit, or 'quit'.")
    while True:
        try:
            msg = input("> ").strip()
        except EOFError:
            break
        if msg.lower() in ("quit", "exit", "q"):
            break
        if msg:
            print(sess.turn(msg).text)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Beat Agent Part 2: chat editing on the beat grid")
    ap.add_argument("--audio", help="audio file for the interactive REPL")
    ap.add_argument("--clip", help=f"demo clip for the REPL: {', '.join(DEMO_CLIPS)}")
    ap.add_argument("--sessions", help="JSON file of scripted chat sessions to run headlessly")
    ap.add_argument("--only", help="run just this session id")
    ap.add_argument("--out", default="out/part2")
    ap.add_argument("--llm", default="auto", choices=["auto", "anthropic", "rules"])
    ap.add_argument("--verify", action="store_true", help="after each edit, re-track the edited audio and compare it to the re-derived grid")
    ap.add_argument("--cache", default="grid_cache")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.sessions:
        return run_sessions(Path(args.sessions), out, args.llm, args.verify, args.only, args.cache)
    if args.clip:
        return repl(make_demo_clip(args.clip, out), out, args.llm, args.cache, args.verify)
    if args.audio:
        return repl(Path(args.audio), out, args.llm, args.cache, args.verify)
    ap.error("give --sessions, --audio or --clip")


if __name__ == "__main__":
    sys.exit(main())

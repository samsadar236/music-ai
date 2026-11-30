"""
Score JSON: the ONLY intermediate between analysis and playback (Part 3).

Notes come from models/signal processing, never from an LLM. The synth engine
(web/engine.js) consumes this and never sees the original audio.

Times are seconds from the clip's first downbeat (bar 1). Drums use General-MIDI
pitches (36 kick, 38 snare, 42 closed hat, 46 open hat).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from . import grid as G
from .schemas import BeatGrid

DRUM_KICK, DRUM_SNARE, DRUM_HAT, DRUM_OPEN_HAT = 36, 38, 42, 46
MAX_BARS = 64


class ScoreNote(BaseModel):
    start: float = Field(..., ge=0)
    dur: float = Field(0.25, ge=0.01, le=30)
    pitch: int = Field(..., ge=0, le=127)
    vel: int = Field(100, ge=1, le=127)


class ScoreTrack(BaseModel):
    name: str
    voice: str
    notes: List[ScoreNote] = []


class Score(BaseModel):
    tempo_bpm: float = Field(..., ge=30, le=300)
    time_signature: str = "4/4"
    bars: int = Field(..., ge=1, le=MAX_BARS)
    beats_per_bar: Optional[int] = Field(None, ge=1, le=16)
    tracks: List[ScoreTrack] = []

    def loop_seconds(self) -> float:
        return self.bars * (self.beats_per_bar or 4) * 60.0 / self.tempo_bpm

    def to_json_dict(self) -> Dict[str, Any]:
        return self.model_dump(exclude_none=True)


def _round_note(start: float, dur: float, pitch: int, vel: float) -> ScoreNote:
    return ScoreNote(start=round(max(0.0, start), 4), dur=round(max(0.01, min(30.0, dur)), 4), pitch=int(pitch), vel=int(max(1, min(127, round(vel)))))


def build_score(grid: BeatGrid, tracks: Dict[str, Dict[str, Any]], origin_s: Optional[float] = None) -> Score:
    """
    Fold transcribed notes into a Score aligned to the Part 1 grid.

    ``tracks`` = {name: {"voice": str, "notes": [(start_s, dur_s, pitch, vel), ...]}} with
    times in the ORIGINAL clip's timeline. They are shifted so bar 1's downbeat is t=0;
    notes before it (pickups) or after the last whole bar are dropped. Tempo, bar count
    and beats-per-bar come from the grid (measured), not from the notes.
    """
    bpb = G.beats_per_bar(grid)
    first = next((b.t for b in grid.beats if b.is_downbeat), grid.beats[0].t)
    t0 = first if origin_s is None else origin_s
    bar_s = bpb * 60.0 / grid.tempo_bpm
    bars = int(max(1, min(MAX_BARS, round((grid.duration_s - t0) / bar_s))))
    loop = bars * bar_s
    out: List[ScoreTrack] = []
    for name, spec in tracks.items():
        notes = []
        for s, d, p, v in spec["notes"]:
            s = s - t0
            if s < -0.02 or s >= loop:
                continue
            notes.append(_round_note(max(0.0, s), d, p, v))
        notes.sort(key=lambda n: (n.start, n.pitch))
        if notes:
            out.append(ScoreTrack(name=name, voice=spec["voice"], notes=notes))
    return Score(tempo_bpm=round(grid.tempo_bpm, 4), time_signature=grid.time_signature, bars=bars, beats_per_bar=bpb, tracks=out)

"""
Canonical data contracts for Beat Agent.

The BeatGrid is the single source of truth for a track: it is produced once by
the Grid Refiner and consumed (never re-analysed) by click audition, sync,
evals, and later by Part 2 edits. Freeze this early.
"""
from __future__ import annotations
from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class Beat(BaseModel):
    t: float = Field(..., description="Beat time in seconds")
    beat: int = Field(..., description="Global beat index (0-based)")
    bar: int = Field(..., description="Bar number (1-based; bar 1 = first downbeat)")
    pos_in_bar: int = Field(..., description="Position within the bar (1..N)")
    is_downbeat: bool = False
    confidence: Optional[float] = None


class Conventions(BaseModel):
    beat_index: str = "0-based"
    bar_index: str = "1-based"
    bar1_starts_at: str = "first_downbeat"
    range_bounds: str = "inclusive"  # how 'cut beat 16-32' is interpreted (Part 2)


class BeatGrid(BaseModel):
    sample_rate: int
    bit_depth: int
    duration_s: float
    tempo_bpm: float
    time_signature: str = "4/4"
    tempo_type: Literal["constant", "variable"] = "constant"
    confidence: float = 0.0
    tracker: str = "beat_this"
    conventions: Conventions = Conventions()
    beats: List[Beat] = []
    downbeats: List[float] = []


class SyncRequest(BaseModel):
    """Produced by the LLM from a chat command like 'sync A7 to A1 at bar 33'."""
    master: str
    slave: str
    anchor_bar: int = 1
    overlap_s: int = 60


class SyncReport(BaseModel):
    stretch_summary: str
    kick_offset_median_ms: float
    kick_offset_max_ms: float
    overlap_path: str


class GridEvalRow(BaseModel):
    clip_id: str
    beat_f_measure: float
    downbeat_f_measure: float
    max_drift_ms: float
    analysis_time_s: float

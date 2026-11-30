"""
Per-turn snapshot stack for undo/redo.

Full immutable ``(audio, grid, EDL)`` snapshots: clips are short, so this is simpler
and safer than inverse operations (CutAgent has no undo; the brief requires it).
Arrays are stored read-only so a later bug cannot silently corrupt history.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from core.edl import EDL
from core.schemas import BeatGrid


@dataclass(frozen=True)
class Snapshot:
    audio: np.ndarray
    grid: BeatGrid
    edl: Optional[EDL]
    label: str
    turn: int


def _freeze(a: np.ndarray) -> np.ndarray:
    a = np.array(a, copy=True)
    a.flags.writeable = False
    return a


class History:
    def __init__(self, audio: np.ndarray, grid: BeatGrid, label: str = "original"):
        self._stack: List[Snapshot] = [Snapshot(_freeze(audio), grid.model_copy(deep=True), None, label, 0)]
        self._i = 0

    @property
    def current(self) -> Snapshot:
        return self._stack[self._i]

    @property
    def can_undo(self) -> bool:
        return self._i > 0

    @property
    def can_redo(self) -> bool:
        return self._i < len(self._stack) - 1

    def push(self, audio: np.ndarray, grid: BeatGrid, edl: Optional[EDL], label: str) -> Snapshot:
        """Record a new state; anything that could be redone is discarded (a new edit forks history)."""
        del self._stack[self._i + 1 :]
        snap = Snapshot(_freeze(audio), grid.model_copy(deep=True), edl, label, self._stack[-1].turn + 1)
        self._stack.append(snap)
        self._i += 1
        return snap

    def undo(self) -> Optional[Snapshot]:
        """Step back; returns the snapshot that was UNDONE (so the caller can name it), or None."""
        if not self.can_undo:
            return None
        undone = self._stack[self._i]
        self._i -= 1
        return undone

    def redo(self) -> Optional[Snapshot]:
        """Step forward; returns the snapshot that was RE-APPLIED, or None."""
        if not self.can_redo:
            return None
        self._i += 1
        return self._stack[self._i]

    def labels(self) -> List[str]:
        return [f"{'>' if k == self._i else ' '} {s.turn}: {s.label}" for k, s in enumerate(self._stack)]

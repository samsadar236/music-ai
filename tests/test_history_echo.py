import numpy as np
import pytest

from agent.echo import echo_error, echo_op, echo_validation
from agent.history import History
from core import edl as E
from core import grid as G
from tests.test_edl import make_track


def test_history_undo_redo_roundtrip_and_fork():
    y, g = make_track()
    h = History(y, g)
    assert not h.can_undo and not h.can_redo
    a1, g1 = E.apply_remove(y, g, {"unit": "bar", "start": 2, "end": 2})
    a2, g2 = E.apply_remove(a1, g1, {"unit": "bar", "start": 2, "end": 2})
    h.push(a1, g1, None, "remove bar 2")
    h.push(a2, g2, None, "remove bar 2 again")
    assert G.n_bars(h.current.grid) == 14
    assert h.undo().label == "remove bar 2 again" and G.n_bars(h.current.grid) == 15
    assert np.array_equal(h.current.audio, a1)
    assert h.undo().label == "remove bar 2" and np.array_equal(h.current.audio, y) and not h.can_undo
    assert h.undo() is None
    assert h.redo().label == "remove bar 2" and h.redo().label == "remove bar 2 again" and h.redo() is None
    assert np.array_equal(h.current.audio, a2)
    h.undo()
    h.push(y, g, None, "different edit")  # forks: the old redo is gone
    assert not h.can_redo and h.current.label == "different edit"


def test_history_snapshots_are_immutable_copies():
    y, g = make_track()
    h = History(y, g)
    y[:10] = 99.0  # caller mutates its array afterwards
    assert h.current.audio[:10].max() < 1.0
    with pytest.raises(ValueError):
        h.current.audio[0] = 1.0


def test_echo_states_beats_bars_and_seconds():
    y, g = make_track()
    v = E.validate_edl(g, {"operations": [{"op": "repeat", "unit": "beat", "start": 16, "end": 32, "times": 2}]})
    txt = echo_validation(v)
    assert "beats 16–32" in txt and "bars 5–9" in txt and "s" in txt and "17 beats" in txt
    assert "heard 2× in total" in txt and "1 extra copy" in txt
    assert "inclusive" in txt and "beats 16–31" in txt  # warns that 17 beats is not a whole number of bars


def test_echo_names_target_and_note():
    y, g = make_track()
    v = E.validate_edl(g, {"operations": [{"op": "move", "unit": "bar", "start": 1, "end": 1, "to": 3, "note": "as asked"}]})
    t = echo_op(v.resolved[0])
    assert "before bar 3, beat 8" in t and "Why: as asked" in t


def test_echo_error_lists_recovery():
    y, g = make_track()
    v = E.validate_edl(g, {"operations": [{"op": "remove", "unit": "bar", "start": 200, "end": 210}]})
    t = echo_error(v.error)
    assert "Bars 200–210 requested but the track has 16 bars." in t and "1–16" in t and "last bar" in t

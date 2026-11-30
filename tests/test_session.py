"""End-to-end session behaviour (rules interpreter) + the LLM tool-calling plumbing (scripted stub client)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from agent.llm_tools import LLMInterpreter, TOOLS, SYSTEM_PROMPT, locate_seconds
from agent.rules import RulesInterpreter
from agent.session import Session
from core import edl as E
from core import grid as G
from evals import synth
from tests.test_edl import make_track

SR = 44100


@pytest.fixture()
def sess():
    y, g = make_track()
    return Session(y, g, RulesInterpreter())


def test_cut_and_repeat_session(sess):
    r = sess.turn("cut beat 16–32 and repeat it twice")
    assert r.applied and r.kind == "edl"
    assert "Keep only bar 5 (beat 16" in r.text or "Keep only" in r.text
    assert "heard 2× in total" in r.text and "Applied." in r.text
    assert r.duration_s == pytest.approx(17.0, abs=0.05)  # 17 beats x 0.5 s x 2 plays


def test_delete_bars_200_210_is_a_clean_out_of_range_error_and_changes_nothing(sess):
    before = (sess.audio.copy(), sess.grid.model_copy(deep=True))
    r = sess.turn("Delete bars 200–210")
    assert not r.applied and r.kind == "error" and r.error.code == "RANGE_OUT_OF_BOUNDS"
    assert "Bars 200–210 requested but the track has 16 bars." in r.text and "1–16" in r.text
    assert np.array_equal(sess.audio, before[0]) and sess.grid == before[1] and not sess.history.can_undo


def test_undo_redo_and_new_grid_is_used_for_the_next_command(sess):
    sess.turn("remove bar 2")
    assert G.n_bars(sess.grid) == 15
    r = sess.turn("delete bar 16")  # only valid on the ORIGINAL grid: must now fail
    assert r.kind == "error" and r.error.context["available_bars"] == 15
    assert sess.turn("undo").text.startswith("Undid: remove bars 2–2") and G.n_bars(sess.grid) == 16
    assert sess.turn("delete bar 16").applied  # valid again after the undo
    sess.turn("undo")
    assert sess.turn("redo").text.startswith("Redid") and G.n_bars(sess.grid) == 15
    assert sess.turn("redo").text == "Nothing to redo."
    sess2 = Session(*make_track(), RulesInterpreter())
    assert sess2.turn("undo").text == "Nothing to undo."


def test_echo_comes_with_beats_bars_and_seconds_before_applying(sess):
    r = sess.turn("fade out the last 8 beats")
    assert "beats 56–63" in r.text and "bars 15–16" in r.text and " s " in r.text


def test_vague_request_on_a_clip_with_a_breakdown_names_the_bars_and_heuristic():
    y, ref = synth.structured(bars=16, quiet_bars=(9, 12), sr=SR)
    g = G.build_grid(ref.beats, ref.downbeats, None, SR, 16, len(y) / SR)
    s = Session(y, g, RulesInterpreter())
    r = s.turn("chop out the boring part")
    assert r.applied and "bars 9–12" in r.text.replace("bars 9-12", "bars 9–12")
    assert "heuristic" in r.text and "z-scored" in r.text and "dB quieter" in r.text
    assert G.n_bars(s.grid) == 12


def test_vague_request_on_a_uniform_clip_asks_instead_of_guessing():
    y, ref = synth.constant_tempo(120.0, 40.0, first_beat_s=0.4, sr=SR)
    g = G.build_grid(ref.beats, ref.downbeats, None, SR, 16, len(y) / SR)
    s = Session(y, g, RulesInterpreter())
    r = s.turn("chop out the boring part")
    assert r.kind == "clarify" and not r.applied and r.options and "Which should I cut?" in r.text
    assert not s.history.can_undo  # nothing was edited


def test_unparseable_request_is_a_message_not_a_crash(sess):
    r = sess.turn("make it sound more funky")
    assert r.kind == "message" and not r.applied and "couldn't parse" in r.text


def test_interpreter_outage_never_corrupts_the_session():
    class Boom:
        name = "boom"

        def interpret(self, *a, **k):
            raise RuntimeError("network down")

    y, g = make_track()
    s = Session(y, g, Boom())
    r = s.turn("remove bar 2")
    assert r.kind == "message" and "Nothing was changed" in r.text and np.array_equal(s.audio, y)


def test_exports_keep_native_rate_and_depth(tmp_path):
    import soundfile as sf

    y, g = make_track()
    g = g.model_copy(update={"bit_depth": 24})
    s = Session(y, g, RulesInterpreter(), out_dir=tmp_path, prefix="t")
    r = s.turn("remove bar 2")
    info = sf.info(r.audio_path)
    assert info.samplerate == SR and info.subtype == "PCM_24"


# ---------------------------------------------------------------- LLM plumbing
class ScriptedClient:
    """Stands in for anthropic.Anthropic(): returns pre-written responses, records what it was sent."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        return self.responses.pop(0)


def tool(name, **inp):
    return NS(type="tool_use", id=f"tu_{name}", name=name, input=inp)


def say(text):
    return NS(type="text", text=text)


def resp(*blocks):
    return NS(content=list(blocks), stop_reason="tool_use")


def test_llm_tool_calls_become_a_validated_edl_and_run_through_the_session():
    y, g = make_track()
    client = ScriptedClient(resp(say("Done."), tool("remove", unit="bar", start=5, end=6), tool("fade", unit="beat", start=-8, end=-1, dir="out")))
    s = Session(y, g, LLMInterpreter(client=client))
    r = s.turn("drop bars 5 and 6 then fade the end")
    assert r.applied and [o.op for o in r.edl.operations] == ["remove", "fade"] and G.n_bars(s.grid) == 14
    sent = client.calls[0]
    assert sent["system"] == SYSTEM_PROMPT and sent["tools"] == TOOLS
    assert "TRACK STATE" in sent["messages"][-1]["content"] and "16 bars" in sent["messages"][-1]["content"]


def test_the_prompt_and_tools_forbid_and_cannot_express_seconds():
    assert "NEVER invent" in SYSTEM_PROMPT and "seconds" in SYSTEM_PROMPT
    op_tools = [t for t in TOOLS if t["name"] in ("remove", "keep_only", "repeat", "move", "insert", "fade", "gain")]
    assert len(op_tools) == 7  # one tool per op
    for t in op_tools:
        props = t["input_schema"]["properties"]
        assert set(props) >= {"unit", "start", "end"} and not any("sec" in k or k.endswith("_s") for k in props)
        assert props["start"]["type"] == "integer"


def test_llm_that_emits_seconds_anyway_is_stopped_by_the_schema():
    y, g = make_track()
    client = ScriptedClient(resp(tool("remove", unit="bar", start=1, end=2, start_s=12.5)))
    r = Session(y, g, LLMInterpreter(client=client)).turn("remove from 12.5 seconds")
    assert r.kind == "error" and r.error.code == "TIME_IN_EDL" and not r.applied


def test_llm_out_of_range_is_not_clamped():
    y, g = make_track()
    client = ScriptedClient(resp(tool("remove", unit="bar", start=200, end=210)))
    s = Session(y, g, LLMInterpreter(client=client))
    r = s.turn("delete bars 200-210")
    assert r.error.code == "RANGE_OUT_OF_BOUNDS" and np.array_equal(s.audio, y)


def test_llm_boring_part_uses_the_measured_tool_then_names_bars():
    y, ref = synth.structured(bars=16, quiet_bars=(9, 12), sr=SR)
    g = G.build_grid(ref.beats, ref.downbeats, None, SR, 16, len(y) / SR)
    client = ScriptedClient(
        resp(tool("find_boring_section")),
        resp(say("Cutting bars 9-12 (lowest energy)."), tool("remove", unit="bar", start=9, end=12)),
    )
    s = Session(y, g, LLMInterpreter(client=client))
    r = s.turn("chop out the boring part")
    assert r.applied and G.n_bars(s.grid) == 12
    assert "heuristic" in r.text  # note attached by code even though the (stub) LLM gave none
    # the tool result was fed back to the model, computed by code
    fed = client.calls[1]["messages"][-1]["content"][0]
    assert fed["type"] == "tool_result" and '"confident": true' in fed["content"] and "[9, 12]" in fed["content"]


def test_llm_clarification_and_undo_tools():
    y, g = make_track()
    client = ScriptedClient(
        resp(tool("ask_clarification", question="Which bars?", options=["1-2", "3-4"])),
        resp(tool("remove", unit="bar", start=2, end=2)),
        resp(tool("undo")),
    )
    s = Session(y, g, LLMInterpreter(client=client))
    r = s.turn("cut some of it")
    assert r.kind == "clarify" and "Which bars?" in r.text and not r.applied
    assert s.turn("bar 2").applied and G.n_bars(s.grid) == 15
    assert s.turn("take that back").kind == "undo" and G.n_bars(s.grid) == 16


def test_llm_text_only_reply_is_a_message():
    y, g = make_track()
    s = Session(y, g, LLMInterpreter(client=ScriptedClient(NS(content=[say("I can't change pitch.")], stop_reason="end_turn"))))
    r = s.turn("raise the pitch")
    assert r.kind == "message" and "can't change pitch" in r.text and not r.applied


def test_locate_seconds_is_done_by_code():
    y, g = make_track()
    out = locate_seconds(g, 8.3, 12.1)  # beats are 0.25 + 0.5*i
    assert out["beats"] == [16, 23] and out["bars"] == [5, 6]
    assert locate_seconds(g, 500, 600)["error"] is True

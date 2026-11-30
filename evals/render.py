"""
Offline render of the page's synth graph: headless Chromium (Playwright) runs the SAME
engine on an OfflineAudioContext and hands the samples back, so the recreation can be
measured without a speaker or a human.

    from evals.render import render_score
    y, sr = render_score(score_dict, loops=1)
"""
from __future__ import annotations

import base64
import os
from typing import Any, Dict, Tuple

import numpy as np

from core.page import build_page

SR = 44100
# The pip `playwright` may expect a different browser build than the one preinstalled in
# cloud sessions; point it at that binary when it exists (override with CHROMIUM_PATH).
CHROMIUM = os.environ.get("CHROMIUM_PATH") or ("/opt/pw-browsers/chromium" if os.path.exists("/opt/pw-browsers/chromium") else None)

_JS = """
async ({loops, sr, tail}) => {
  const score = window.__score;
  const L = BeatSynth.loopSeconds(score);
  const ctx = new OfflineAudioContext(1, Math.ceil((L * loops + tail) * sr), sr);
  const buf = await BeatSynth.renderOffline(ctx, score, {loops});
  const d = buf.getChannelData(0);
  const u8 = new Uint8Array(d.buffer, d.byteOffset, d.byteLength);
  let s = ""; for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return btoa(s);
}
"""


def render_score(score: Dict[str, Any], loops: int = 1, tail_s: float = 1.0, sr: int = SR, only_tracks=None) -> Tuple[np.ndarray, int]:
    """Render ``score`` through the real page. Returns (mono float32 samples, sample rate).
    ``only_tracks`` renders just those track names (e.g. drums alone, to compare with a drum stem)."""
    if only_tracks is not None:
        score = {**score, "tracks": [t for t in score["tracks"] if t["name"] in only_tracks]}
    from playwright.sync_api import sync_playwright

    html = build_page(score)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROMIUM, args=["--no-sandbox"]) if CHROMIUM else p.chromium.launch()
        try:
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.set_content(html)
            ok = page.evaluate("() => typeof window.__score !== 'undefined'")
            if not ok:
                raise RuntimeError("the page rejected the score: " + page.inner_text("#warn"))
            b64 = page.evaluate(_JS, {"loops": loops, "sr": sr, "tail": tail_s})
            if errors:
                raise RuntimeError("page errors: " + "; ".join(errors))
        finally:
            browser.close()
    return np.frombuffer(base64.b64decode(b64), dtype="<f4").copy(), sr

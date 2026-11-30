"""Build the self-contained Part 3 page: fixed audited engine + the Score JSON injected as data.

The LLM never writes JavaScript. The page is `web/template.html` with `web/engine.js`
inlined and the score embedded as an inert JSON block that the engine's decodeScore
treats as untrusted input.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

WEB = Path(__file__).resolve().parent.parent / "web"


def _safe_json(obj: Any) -> str:
    # keep "</script>" and HTML comment openers from ever terminating the block
    return json.dumps(obj, separators=(",", ":")).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def build_page(score: Dict[str, Any]) -> str:
    tpl = (WEB / "template.html").read_text()
    engine = (WEB / "engine.js").read_text().replace("</script", "<\\/script")
    return tpl.replace("/*SCORE*/", _safe_json(score)).replace("/*ENGINE*/", engine)


def write_page(score: Dict[str, Any], out_path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(build_page(score))
    return p

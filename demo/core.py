"""Shared demo logic: call the model, turn its answer into structured data and HTML.

Used by demo/app.py (web demo) and demo/mcp_server.py (agent tool).
"""

from __future__ import annotations

import base64
import html
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finparse.format import SCALE_TO_WORD, SYSTEM_PROMPT, USER_PROMPT, parse_output  # noqa: E402
from finparse.score import score_parsed  # noqa: E402


def image_to_data_url(img) -> str:
    """img: a path or a PIL image."""
    from PIL import Image

    im = (Image.open(img) if not hasattr(img, "save") else img).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def call_model(img, url: str, model: str, timeout: float = 120) -> str:
    """Ask a vLLM (OpenAI-compatible) server to parse one table image."""
    from openai import OpenAI

    client = OpenAI(base_url=url, api_key="EMPTY", timeout=timeout)
    r = client.chat.completions.create(
        model=model, temperature=0, max_tokens=1024,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_to_data_url(img)}},
                                               {"type": "text", "text": USER_PROMPT}]}])
    return r.choices[0].message.content or ""


def to_structured(text: str) -> dict:
    """Model answer -> {"units": ..., "scale": 10^k, "rows": [{"label", "values": {year: number}}]}."""
    p = parse_output(text)
    rows: dict[int, dict] = {}
    for c in p.cells:
        r = rows.setdefault(c.row_idx, {"label": c.row, "values": {}})
        r["values"][str(c.year) if c.year else "?"] = float(c.value)
    return {"units": p.units_word, "scale": None if p.scale is None else 10 ** p.scale,
            "years": [y for y in p.years], "rows": [rows[k] for k in sorted(rows)]}


def lookup(table: dict, row: str, year: int) -> dict:
    """Find one number in a structured table (see to_structured): fuzzy row match, then the year column.

    Returns the value in full units (scale applied), the value as printed, the units word and a
    citation of the row and year it came from, or {"error": ...} when nothing usable is found.
    Kept free of any model call so the MCP tool logic can be unit-tested offline.
    """
    from finparse.score import row_similarity

    if not table["rows"]:
        return {"error": "could not read a table from this image"}
    best = max(table["rows"], key=lambda r: row_similarity(row, r["label"]))
    sim = row_similarity(row, best["label"])
    v = best["values"].get(str(year))
    if v is None:
        return {"error": f"no value for {year} in row '{best['label']}'", "available_years": list(best["values"])}
    return {"value": v * (table["scale"] or 1), "as_printed": v, "units": table["units"],
            "citation": {"row": best["label"], "year": year, "row_match": round(sim, 2)}}


def table_html(text: str, record: dict | None = None) -> tuple[str, dict | None]:
    """HTML table of the model's answer. With a gold record, cells are colored:
    green = matches the SEC's XBRL value, red = wrong, grey = not in the gold table.
    Returns (html, metrics or None)."""
    p = parse_output(text)
    status = {}
    metrics = None
    missing = []
    if record is not None:
        s = score_parsed(p, record)
        correct = {f["pred_idx"] for f in s.per_fact if f["correct"]}
        # a predicted cell is "in scope" when some gold fact has a similar row and the same year
        from finparse.score import row_similarity
        for i, c in enumerate(p.cells):
            in_scope = any(row_similarity(f["row"], c.row) >= 0.85 and f["year"] == c.year for f in record["facts"])
            status[i] = "ok" if i in correct else ("bad" if in_scope else "extra")
        missing = [record["facts"][f["idx"]] for f in s.per_fact if not f["correct"] and f["error"] == "missing"]
        metrics = {"fact_accuracy": s.recall, "zero_error": s.zero_error, "errors": dict(s.errors),
                   "n_gold": s.n_gold, "tp": s.tp}
    years = p.years or sorted({c.year for c in p.cells if c.year}, reverse=True)
    grid: dict[int, dict] = {}
    for i, c in enumerate(p.cells):
        grid.setdefault(c.row_idx, {"label": c.row, "cells": {}})["cells"][c.year] = (c.value, status.get(i))
    color = {"ok": "#d6f5d6", "bad": "#ffd6d6", "extra": "#eeeeee", None: "white"}
    units = p.units_word or "?"
    out = [f"<div style='font-family:sans-serif'><b>UNITS:</b> {html.escape(units)}"
           f" <span style='color:#888'>(x{10 ** p.scale if p.scale is not None else '?'})</span>",
           "<table style='border-collapse:collapse;font-size:13px'>",
           "<tr><th style='text-align:left;padding:3px 8px'>Row</th>" +
           "".join(f"<th style='padding:3px 8px'>{y or ''}</th>" for y in years) + "</tr>"]
    for k in sorted(grid):
        r = grid[k]
        tds = []
        for y in years:
            v, st = r["cells"].get(y, (None, None))
            txt = "" if v is None else (f"({-v:,})" if v < 0 else f"{v:,}")
            tds.append(f"<td style='text-align:right;padding:3px 8px;background:{color[st]};color:#111'>{txt}</td>")
        out.append(f"<tr><td style='padding:3px 8px'>{html.escape(r['label'])}</td>{''.join(tds)}</tr>")
    out.append("</table>")
    if missing:
        out.append("<div style='color:#b00;margin-top:6px'><b>Missed:</b> " +
                   "; ".join(html.escape(f"{m['row']} {m['year']}") for m in missing[:8]) +
                   (" …" if len(missing) > 8 else "") + "</div>")
    out.append("</div>")
    return "\n".join(out), metrics


__all__ = ["call_model", "to_structured", "lookup", "table_html", "image_to_data_url", "SCALE_TO_WORD"]

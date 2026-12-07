"""FinParse as an MCP server, so any agent (Claude Desktop, Claude Code, ...) can read
financial tables it is handed and answer with a cell citation.

Tools
  parse_table(image_path)                -> units, scale, rows with values per year
  query_table(image_path, row, year)     -> one value, already multiplied by the scale,
                                            plus which row/column it came from

Needs a vLLM server running FinParse:
    FINPARSE_URL=http://localhost:8000/v1 FINPARSE_MODEL=runs/grpo1/merged python demo/mcp_server.py
Claude Desktop config (claude_desktop_config.json):
    {"mcpServers": {"finparse": {"command": "python", "args": ["/path/to/finparse/demo/mcp_server.py"],
                                 "env": {"FINPARSE_URL": "...", "FINPARSE_MODEL": "..."}}}}
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from demo.core import call_model, to_structured  # noqa: E402
from finparse.score import row_similarity  # noqa: E402

URL = os.environ.get("FINPARSE_URL", "http://localhost:8000/v1")
MODEL = os.environ.get("FINPARSE_MODEL", "finparse")
mcp = FastMCP("finparse")


@lru_cache(maxsize=64)
def _parse(image_path: str) -> dict:
    return to_structured(call_model(image_path, URL, MODEL))


@mcp.tool()
def parse_table(image_path: str) -> dict:
    """Read a financial table image (10-K style) and return it as structured data:
    units word, numeric scale (e.g. 1000000 for 'in millions'), and each row's values by year.
    Values are as printed (sign applied, scale NOT applied)."""
    return _parse(str(Path(image_path).expanduser()))


@mcp.tool()
def query_table(image_path: str, row: str, year: int) -> dict:
    """Look up one number in a financial table image. Fuzzy-matches the row label.
    Returns the value in full units (scale applied), the value as printed, and a citation."""
    t = _parse(str(Path(image_path).expanduser()))
    if not t["rows"]:
        return {"error": "could not read a table from this image"}
    best = max(t["rows"], key=lambda r: row_similarity(row, r["label"]))
    sim = row_similarity(row, best["label"])
    v = best["values"].get(str(year))
    if v is None:
        return {"error": f"no value for {year} in row '{best['label']}'", "available_years": list(best["values"])}
    return {"value": v * (t["scale"] or 1), "as_printed": v, "units": t["units"],
            "citation": {"row": best["label"], "year": year, "row_match": round(sim, 2)}}


if __name__ == "__main__":
    mcp.run()

"""Look inside "row" errors: is the right number under a misread label, or under a different (neighbouring) row?

For every gold fact scored as a row error, find the predicted cell with the same year and value
and compare its label with the gold labels:
  shifted   the predicted label matches ANOTHER gold row -> value placed on the wrong row
  misread   the predicted label matches no gold row      -> the label text itself was misread

    python eval/row_errors.py --data ../data --runs ../runs/eval --system sft --set t3
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finparse.format import parse_output
from finparse.score import row_similarity


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--system", default="sft")
    ap.add_argument("--set", default="t3")
    ap.add_argument("--show", type=int, default=15, help="examples to print")
    a = ap.parse_args(argv)
    src = "t3.jsonl" if a.set == "t3" else "test.jsonl"
    recs = {r["id"]: r for r in map(json.loads, open(a.data / src))}
    kinds, shown = Counter(), 0
    for r in map(json.loads, open(a.runs / a.system / f"{a.set}.jsonl")):
        rec = recs[r["id"]]
        cells = parse_output(r["output"]).cells
        gold_rows = {f["row"] for f in rec["facts"]}
        for pf in r["score"]["per_fact"]:
            if pf["error"] != "row":
                continue
            f = rec["facts"][pf["idx"]]
            hits = [c for c in cells if c.year == f["year"] and c.value == Decimal(str(f["shown"]))]
            if not hits:
                kinds["unclear"] += 1
                continue
            c = hits[0]
            other = max(gold_rows - {f["row"]}, key=lambda g: row_similarity(g, c.row), default=None)
            kind = "shifted" if other and row_similarity(other, c.row) >= 0.85 else "misread"
            kinds[kind] += 1
            if shown < a.show:
                shown += 1
                print(f"[{kind:7}] {r['id'][-10:]}  {f['year']}  {f['shown']:>12}  gold row: {f['row'][:45]!r}  ->  model row: {c.row[:45]!r}")
    print("\nrow errors by cause:", dict(kinds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

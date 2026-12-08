"""Error-analysis gallery: for each error type, a few real failures with the image
and the colored answer, for the base model and for FinParse. Becomes one slide and
one report section ("what still goes wrong, and why").

    python eval/gallery.py --data D --img-root D/rendered --runs runs/eval --systems base,grpo --out runs/eval/gallery
    (open runs/eval/gallery/index.html in a browser; images are copied next to it)
"""

from __future__ import annotations

import argparse
import html
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo.core import table_html  # noqa: E402

TYPES = ["sign", "scale", "period", "row", "digit", "missing"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--img-root", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--systems", default="base,sft")
    ap.add_argument("--set", default="test")
    ap.add_argument("--per-type", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    src_file = "t3.jsonl" if a.set == "t3" else "test.jsonl"   # t3: phone photos, images under the data folder
    recs = {json.loads(l)["id"]: json.loads(l) for l in open(a.data / src_file)}
    key = "image_degraded" if a.set == "test_deg" else "image"
    (a.out / "img").mkdir(parents=True, exist_ok=True)
    page = ["<html><meta charset='utf-8'><body style='font-family:sans-serif;max-width:1400px;margin:auto'>",
            "<h1>FinParse error gallery</h1>"]
    counts = {}
    for sysname in a.systems.split(","):
        rows = [json.loads(l) for l in open(a.runs / sysname / f"{a.set}.jsonl")]
        page.append(f"<h2>{html.escape(sysname)}</h2>")
        for t in TYPES:
            # tables whose dominant error is t
            cand = [r for r in rows if r["score"]["errors"].get(t, 0) > 0
                    and r["score"]["errors"][t] == max(r["score"]["errors"].values())]
            counts[(sysname, t)] = len(cand)
            random.Random(t).shuffle(cand)
            if not cand:
                continue
            page.append(f"<h3>{t}: {len(cand)} tables where it is the main error</h3>")
            for r in cand[: a.per_type]:
                rec = recs[r["id"]]
                src = a.img_root / rec[key]
                shutil.copy(src, a.out / "img" / src.name)
                h, m = table_html(r["output"], rec)
                page.append("<div style='display:flex;gap:16px;border-top:1px solid #ccc;padding:8px'>"
                            f"<img src='img/{src.name}' style='max-width:640px;max-height:520px'>"
                            f"<div><p><b>{html.escape(rec.get('ticker') or rec['cik'])}</b> · {r['id']} · "
                            f"{m['tp']}/{m['n_gold']} right · errors {m['errors']}</p>{h}</div></div>")
    page.append("</body></html>")
    (a.out / "index.html").write_text("\n".join(page))
    print("tables per dominant error type:")
    for (s, t), n in counts.items():
        print(f"  {s:10s} {t:8s} {n}")
    print("wrote", a.out / "index.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Build the demo's offline example pack from the evaluation outputs.

Why: a live demo depends on the cluster and the network. The pack lets the app
show real model outputs on real test tables with no GPU at all, so the talk works
even if the server is down. Picks examples that tell the story honestly:
mostly "base model wrong, ours fully right", a couple where both are right, and
a couple where ours still fails.

    python demo/make_cache.py --data D --img-root D/rendered --runs runs/eval --ours grpo --out demo_cache
    (zip demo_cache and download it to the laptop that runs the app)
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--img-root", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--ours", default="sft", help="system name in runs/eval to show as FinParse")
    ap.add_argument("--set", default="test", help="test or test_deg")
    ap.add_argument("--n-win", type=int, default=8)
    ap.add_argument("--n-both", type=int, default=2)
    ap.add_argument("--n-fail", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    recs = {json.loads(l)["id"]: json.loads(l) for l in open(a.data / "test.jsonl")}
    load = lambda s: {r["id"]: r for r in map(json.loads, open(a.runs / s / f"{a.set}.jsonl"))}
    base, ours = load("base"), load(a.ours)
    ids = sorted(set(base) & set(ours))
    rng = random.Random(0)
    rng.shuffle(ids)
    def ok(r):
        return r["score"]["zero_error"]
    groups = {"win": [i for i in ids if ok(ours[i]) and base[i]["score"]["recall"] < 0.8],
              "both": [i for i in ids if ok(ours[i]) and ok(base[i])],
              "fail": [i for i in ids if not ok(ours[i])]}
    want = {"win": a.n_win, "both": a.n_both, "fail": a.n_fail}
    # one table per company where possible, so the examples look varied
    picked, seen = [], set()
    for g, n in want.items():
        k = 0
        for i in groups[g]:
            if k >= n:
                break
            if recs[i]["cik"] in seen and len(groups[g]) > 3 * n:
                continue
            picked.append((g, i)); seen.add(recs[i]["cik"]); k += 1
    (a.out / "img").mkdir(parents=True, exist_ok=True)
    key = "image" if a.set == "test" else "image_degraded"
    with open(a.out / "examples.jsonl", "w") as fh:
        for g, i in picked:
            r = recs[i]
            src = a.img_root / r[key]
            dst = a.out / "img" / src.name
            shutil.copy(src, dst)
            fh.write(json.dumps({"id": i, "kind": g, "company": r.get("ticker") or r["cik"],
                                 "image": f"img/{src.name}", "record": r,
                                 "outputs": {"Base Qwen3-VL-4B": base[i]["output"],
                                             "FinParse": ours[i]["output"]}}) + "\n")
    print(f"wrote {len(picked)} examples to {a.out} ({', '.join(f'{g}: {sum(1 for x, _ in picked if x == g)}' for g in want)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Results table with honest uncertainty, from the files eval/run_eval.py wrote.

* 95% confidence intervals by CLUSTER bootstrap over companies: tables from one
  company share a layout, so resampling tables would overstate our certainty.
  Each of 1,000 resamples draws companies with replacement and recomputes the metric.
* Paired comparison of two systems (e.g. sft_grpo vs sft) on the same tables:
  bootstrap the DIFFERENCE over companies (CI that excludes 0 = a real gain), and
  McNemar's test on per-fact correctness (facts one system gets right and the
  other wrong; ties tell us nothing).

    python eval/stats.py --runs runs/eval --systems base,sft,sft_grpo --sets test,test_deg,t3 \
        --compare sft_grpo:sft,sft:base --out runs/eval/results.md
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path


def load(runs: Path, system: str, set_name: str) -> list[dict] | None:
    p = runs / system / f"{set_name}.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else None


def by_company(rows: list[dict]) -> dict[str, list[dict]]:
    g = defaultdict(list)
    for r in rows:
        g[r["cik"]].append(r)
    return g


def metrics(rows: list[dict]) -> dict:
    gold = sum(r["score"]["n_gold"] for r in rows)
    tp = sum(r["score"]["tp"] for r in rows)
    pred = sum(r["score"]["n_pred"] for r in rows)
    p, rec = (tp / pred if pred else 0.0), (tp / gold if gold else 0.0)
    return {"fact_acc": rec,
            "f1": 2 * p * rec / (p + rec) if tp else 0.0,
            "zero_err": sum(r["score"]["zero_error"] for r in rows) / max(1, len(rows))}


def bootstrap(groups: dict[str, list], fn, n: int = 1000, seed: int = 0) -> list:
    keys, rng = sorted(groups), random.Random(seed)
    out = []
    for _ in range(n):
        sample = [row for k in (rng.choice(keys) for _ in keys) for row in groups[k]]
        out.append(fn(sample))
    return out


def ci(vals: list[float]) -> tuple[float, float]:
    v = sorted(vals)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def mcnemar(a_rows: list[dict], b_rows: list[dict]) -> tuple[int, int, float]:
    """Exact two-sided McNemar on per-fact correctness. Returns (a_only, b_only, p)."""
    b_by_id = {r["id"]: r for r in b_rows}
    a_only = b_only = 0
    for ra in a_rows:
        rb = b_by_id.get(ra["id"])
        if not rb:
            continue
        for fa, fb in zip(ra["score"]["per_fact"], rb["score"]["per_fact"]):
            a_only += fa["correct"] and not fb["correct"]
            b_only += fb["correct"] and not fa["correct"]
    n, k = a_only + b_only, min(a_only, b_only)
    if n == 0:
        return a_only, b_only, 1.0
    # exact binomial tail, two-sided; log-space to stay stable for large n
    logp = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    return a_only, b_only, min(1.0, 2 * sum(math.exp(x) for x in logp))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--systems", required=True)
    ap.add_argument("--sets", default="test,test_deg,t3")
    ap.add_argument("--compare", default="", help="A:B pairs, comma separated (A minus B)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    systems, sets = a.systems.split(","), a.sets.split(",")
    lines = ["## Results (95% CI: cluster bootstrap over companies)", "",
             "| system | set | tables | fact accuracy | F1 | zero-error tables |", "|---|---|---|---|---|---|"]
    for st in sets:
        for sy in systems:
            rows = load(a.runs, sy, st)
            if not rows:
                continue
            m = metrics(rows)
            boots = bootstrap(by_company(rows), metrics, a.n_boot)
            cell = {k: f"{100 * m[k]:.1f} [{100 * ci([b[k] for b in boots])[0]:.1f}, "
                       f"{100 * ci([b[k] for b in boots])[1]:.1f}]" for k in ("fact_acc", "zero_err")}
            lines.append(f"| {sy} | {st} | {len(rows)} | {cell['fact_acc']} | {m['f1']:.3f} | {cell['zero_err']} |")
    if a.compare:
        lines += ["", "## Paired comparisons (A minus B, fact accuracy, points)", "",
                  "| A vs B | set | delta | 95% CI | facts only A right | only B right | McNemar p |",
                  "|---|---|---|---|---|---|---|"]
        for pair in a.compare.split(","):
            A, B = pair.split(":")
            for st in sets:
                ra, rb = load(a.runs, A, st), load(a.runs, B, st)
                if not ra or not rb:
                    continue
                ids = {r["id"] for r in ra} & {r["id"] for r in rb}
                ra = [r for r in ra if r["id"] in ids]
                rb = [r for r in rb if r["id"] in ids]
                bmap = {r["id"]: r for r in rb}
                paired = [(r, bmap[r["id"]]) for r in ra]
                groups = defaultdict(list)
                for x in paired:
                    groups[x[0]["cik"]].append(x)

                def delta(sample):
                    return metrics([x[0] for x in sample])["fact_acc"] - metrics([x[1] for x in sample])["fact_acc"]

                d = delta(paired)
                lo, hi = ci(bootstrap(groups, delta, a.n_boot))
                ao, bo, p = mcnemar(ra, rb)
                lines.append(f"| {A} vs {B} | {st} | {100 * d:+.2f} | [{100 * lo:+.2f}, {100 * hi:+.2f}] | "
                             f"{ao} | {bo} | {(f'{p:.2g}' if p > 0 else '< 1e-300')} |")
    text = "\n".join(lines)
    print(text)
    if a.out:
        a.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

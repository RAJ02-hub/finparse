"""Stage 3b: company-level train / val / test split.

Tables from one company share layout, wording and even numbers (this year's
"2024" column is next year's prior-year column), so splitting by table would
leak test answers into training. We split by CIK, stratified by the sector
group from companies.csv so every split sees every kind of company.

    python data/split.py --records data/rendered/rendered.jsonl --out data
writes data/train.jsonl, data/val.jsonl, data/test.jsonl and prints counts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")


def _h(s: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{s}".encode()).hexdigest()


def assign_companies(cik_to_group: dict[str, str], frac_val: float, frac_test: float,
                     seed: int = 0) -> dict[str, str]:
    """Deterministic, stratified: within each group, order CIKs by a seeded
    hash and give the first share to test, the next to val, the rest to train.
    Rounding is carried across groups so the totals hit the targets."""
    by_group: dict[str, list[str]] = defaultdict(list)
    for cik, g in cik_to_group.items():
        by_group[g].append(cik)
    out: dict[str, str] = {}
    carry_t = carry_v = 0.0
    for g in sorted(by_group):
        ciks = sorted(by_group[g], key=lambda c: _h(c, seed))
        want_t = len(ciks) * frac_test + carry_t
        want_v = len(ciks) * frac_val + carry_v
        n_t, n_v = int(round(want_t)), int(round(want_v))
        n_t = min(n_t, len(ciks))
        n_v = min(n_v, len(ciks) - n_t)
        carry_t, carry_v = want_t - n_t, want_v - n_v
        for i, c in enumerate(ciks):
            out[c] = "test" if i < n_t else "val" if i < n_t + n_v else "train"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", type=Path, required=True, help="rendered.jsonl (or tables.jsonl)")
    ap.add_argument("--companies", type=Path, default=Path(__file__).parent / "companies.csv")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent)
    ap.add_argument("--frac-val", type=float, default=0.06)
    ap.add_argument("--frac-test", type=float, default=0.19)
    ap.add_argument("--max-per-company", type=int, default=None,
                    help="cap tables per company in train, so big filers do not dominate")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    recs = [json.loads(l) for l in open(args.records) if l.strip()]
    ticker_group = {r["ticker"]: r["group"] for r in csv.DictReader(open(args.companies))}
    cik_group = {r["cik"]: ticker_group.get(r.get("ticker"), "unknown") for r in recs}
    split_of = assign_companies(cik_group, args.frac_val, args.frac_test, args.seed)

    per_company: Counter = Counter()
    counts: Counter = Counter()
    files = {s: open(args.out / f"{s}.jsonl", "w") for s in SPLITS}
    for r in sorted(recs, key=lambda r: _h(r["id"], args.seed)):   # random cap, not first-N
        s = split_of[r["cik"]]
        if s == "train" and args.max_per_company:
            if per_company[r["cik"]] >= args.max_per_company:
                counts["train_capped"] += 1
                continue
            per_company[r["cik"]] += 1
        r["split"] = s
        files[s].write(json.dumps(r) + "\n")
        counts[s] += 1
        counts[s + "_facts"] += len(r["facts"])
    for f in files.values():
        f.close()

    comp = Counter(split_of.values())
    for s in SPLITS:
        print(f"{s:5s}  companies {comp[s]:4d}  tables {counts[s]:6d}  facts {counts[s + '_facts']:7d}")
    if counts["train_capped"]:
        print(f"train tables dropped by --max-per-company: {counts['train_capped']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Fact-level scorer. This one function is both the evaluation metric and the
GRPO reward, so the number we optimise is exactly the number we report.

A predicted cell matches a gold fact when
  1. the row labels match (normalised similarity >= ROW_SIM_THRESHOLD),
  2. the column year equals the fact year, and
  3. the value is exactly equal after sign and scale:
       USD facts:        pred_shown * 10**pred_units == gold_shown * 10**gold_scale
       other facts       pred_shown == gold_shown
       (per-share, shares, ratios)
Each gold fact matches at most one predicted cell and vice versa.

Every unmatched gold fact gets one error type, checked in this order:
  sign    right row and year, value is the negative of gold
  scale   right row and year, value off by 10**3, 10**6 or 10**9 (USD facts only)
  period  right row and value, wrong year
  row     right year and value, wrong row
  digit   right row and year, some other value
  missing nothing usable at that row and year

Precision scope. Gold only holds numbers that XBRL tagged, but a table can show
untagged numbers too (percent-change columns, untagged subtotals). With the
default ``scope="gold_cells"`` a predicted cell counts toward precision only if
some gold fact has the same year and a matching row. Out-of-scope cells can
never be true positives, so ignoring them opens no reward hack; they are still
reported as ``n_out_of_scope``. ``scope="all"`` counts every predicted cell.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal
from functools import lru_cache

from rapidfuzz import fuzz

from finparse.format import ParsedOutput, parse_output

ROW_SIM_THRESHOLD = 0.85
F1_WEIGHT = 0.9
FORMAT_WEIGHT = 0.1
ERROR_TYPES = ("sign", "scale", "period", "row", "digit", "missing")
_SCALE_RATIOS = {Decimal(10) ** k for k in (-9, -6, -3, 3, 6, 9)}

# --------------------------------------------------------------------------
# Row labels
# --------------------------------------------------------------------------

_FOOTNOTE_RE = re.compile(r"\(\s*(\d{1,2}|[a-z])\s*\)|[*†‡§]")
_NONWORD_RE = re.compile(r"[^0-9a-z ]+")


@lru_cache(maxsize=100_000)
def normalize_row(label: str) -> str:
    s = unicodedata.normalize("NFKC", label).lower()
    s = s.replace("&", " and ")
    s = _FOOTNOTE_RE.sub(" ", s)
    s = _NONWORD_RE.sub(" ", s)
    return " ".join(s.split())


@lru_cache(maxsize=200_000)
def row_similarity(a: str, b: str) -> float:
    """Normalised Indel similarity in [0, 1] (rapidfuzz ``fuzz.ratio`` / 100)."""
    na, nb = normalize_row(a), normalize_row(b)
    if na == nb:
        return 1.0
    return fuzz.ratio(na, nb) / 100.0


# --------------------------------------------------------------------------
# Values
# --------------------------------------------------------------------------

def _is_usd(unit: str | None) -> bool:
    return (unit or "").upper().replace("ISO4217:", "") == "USD"


def _dec(x) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(str(x))


def _gold_value(fact: dict) -> Decimal:
    v = _dec(fact["shown"])
    return v.scaleb(int(fact.get("scale", 0))) if _is_usd(fact.get("unit")) else v


def _pred_value(cell_value: Decimal, pred_scale: int | None, fact: dict) -> Decimal:
    # A missing or unknown UNITS line is read as "ones".
    return cell_value.scaleb(pred_scale or 0) if _is_usd(fact.get("unit")) else cell_value


# --------------------------------------------------------------------------
# Result
# --------------------------------------------------------------------------

@dataclass
class TableScore:
    n_gold: int
    n_pred: int                  # predicted cells inside the precision scope
    n_out_of_scope: int
    tp: int
    precision: float
    recall: float
    f1: float
    format_ok: bool
    reward: float
    errors: Counter = field(default_factory=Counter)     # error type -> count
    hallucinated: int = 0        # in-scope predicted cells that matched nothing
    per_fact: list[dict] = field(default_factory=list)   # one entry per gold fact
    violations: Counter = field(default_factory=Counter)
    n_unparseable: int = 0

    @property
    def zero_error(self) -> bool:
        return self.tp == self.n_gold and self.hallucinated == 0

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in (
            "n_gold", "n_pred", "n_out_of_scope", "tp", "precision", "recall", "f1",
            "format_ok", "reward", "hallucinated", "n_unparseable", "zero_error")}
        d["errors"] = dict(self.errors)
        d["violations"] = dict(self.violations)
        d["per_fact"] = self.per_fact
        return d


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def score_parsed(parsed: ParsedOutput, record: dict, *,
                 threshold: float = ROW_SIM_THRESHOLD, scope: str = "gold_cells") -> TableScore:
    facts = record["facts"]
    cells = parsed.cells
    G, P = len(facts), len(cells)

    sim = [[row_similarity(f["row"], c.row) for c in cells] for f in facts]
    gval = [_gold_value(f) for f in facts]
    pval = [[_pred_value(c.value, parsed.scale, f) for c in cells] for f in facts]

    # Precision scope.
    if scope == "all":
        in_scope = [True] * P
    elif scope == "gold_cells":
        in_scope = [any(sim[g][p] >= threshold and facts[g]["year"] == cells[p].year
                        for g in range(G)) for p in range(P)]
    else:
        raise ValueError(f"unknown scope {scope!r}")

    # One-to-one matching: all valid (gold, pred) edges, greedily by similarity,
    # ties broken by document order. Valid edges share year and exact value, so
    # greedy-by-similarity only has to separate near-duplicate row labels.
    edges = [(sim[g][p], -g, -p, g, p)
             for g in range(G) for p in range(P)
             if sim[g][p] >= threshold and facts[g]["year"] == cells[p].year
             and pval[g][p] == gval[g]]
    edges.sort(reverse=True)
    g_match: dict[int, int] = {}
    p_used: set[int] = set()
    for *_, g, p in edges:
        if g not in g_match and p not in p_used:
            g_match[g] = p
            p_used.add(p)

    errors: Counter = Counter()
    per_fact = []
    for g, f in enumerate(facts):
        if g in g_match:
            per_fact.append({"idx": g, "correct": True, "error": None, "pred_idx": g_match[g]})
            continue
        err = _classify(g, f, cells, sim[g], pval[g], gval[g], threshold)
        errors[err] += 1
        per_fact.append({"idx": g, "correct": False, "error": err, "pred_idx": None})

    tp = len(g_match)
    n_pred = sum(in_scope)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / G if G else 0.0
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    fmt = parsed.format_ok
    return TableScore(
        n_gold=G, n_pred=n_pred, n_out_of_scope=P - n_pred, tp=tp,
        precision=precision, recall=recall, f1=f1, format_ok=fmt,
        reward=F1_WEIGHT * f1 + FORMAT_WEIGHT * float(fmt),
        errors=errors, hallucinated=n_pred - tp, per_fact=per_fact,
        violations=Counter(parsed.violations), n_unparseable=parsed.n_unparseable,
    )


def _classify(g, fact, cells, sim_g, pval_g, gv, threshold) -> str:
    usd = _is_usd(fact.get("unit"))
    row_ok = [s >= threshold for s in sim_g]
    year_ok = [c.year == fact["year"] for c in cells]
    here = [p for p in range(len(cells)) if row_ok[p] and year_ok[p]]
    if gv != 0 and any(pval_g[p] == -gv for p in here):
        return "sign"
    if usd and gv != 0 and any(pval_g[p] != 0 and abs(pval_g[p] / gv) in _SCALE_RATIOS
                               for p in here):
        return "scale"
    if any(row_ok[p] and not year_ok[p] and pval_g[p] == gv for p in range(len(cells))):
        return "period"
    if any(year_ok[p] and not row_ok[p] and pval_g[p] == gv for p in range(len(cells))):
        return "row"
    if here:
        return "digit"
    return "missing"


def score(output_text: str, record: dict, **kw) -> TableScore:
    """Parse a raw model output and score it against a Contract 1 record."""
    return score_parsed(parse_output(output_text), record, **kw)


def reward(output_text: str, record: dict) -> float:
    return score(output_text, record).reward


# --------------------------------------------------------------------------
# GRPO reward function (TRL signature: reward_func(completions, **dataset_columns))
# --------------------------------------------------------------------------

def _completion_text(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):                    # conversational: [{"role", "content"}]
        c = c[-1]["content"] if c else ""
        if isinstance(c, list):                # multimodal content parts
            c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
        return c
    return str(c)


def grpo_reward(completions, record, **kwargs) -> list[float]:
    """``record`` is the dataset column holding the Contract 1 record per row,
    either as a dict or as a JSON string."""
    out = []
    for c, r in zip(completions, record):
        r = json.loads(r) if isinstance(r, str) else r
        out.append(reward(_completion_text(c), r))
    return out


# --------------------------------------------------------------------------
# Aggregation over a test set
# --------------------------------------------------------------------------

def aggregate(scores: list[TableScore]) -> dict:
    n_gold = sum(s.n_gold for s in scores)
    n_pred = sum(s.n_pred for s in scores)
    tp = sum(s.tp for s in scores)
    errs = Counter()
    for s in scores:
        errs.update(s.errors)
    hall = sum(s.hallucinated for s in scores)
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    per_1000 = {e: 1000 * errs[e] / n_gold if n_gold else 0.0 for e in ERROR_TYPES}
    per_1000["hallucinated"] = 1000 * hall / n_gold if n_gold else 0.0
    return {
        "n_tables": len(scores),
        "n_gold": n_gold,
        "fact_accuracy": r,                     # headline: micro recall
        "precision": p,
        "f1": 2 * p * r / (p + r) if tp else 0.0,
        "zero_error_table_rate": sum(s.zero_error for s in scores) / len(scores) if scores else 0.0,
        "format_ok_rate": sum(s.format_ok for s in scores) / len(scores) if scores else 0.0,
        "mean_reward": sum(s.reward for s in scores) / len(scores) if scores else 0.0,
        "errors_per_1000": per_1000,
    }

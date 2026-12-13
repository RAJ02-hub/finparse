from eval.stats import bootstrap, by_company, ci, mcnemar, metrics


def row(i, cik, correct):
    """One scored table with len(correct) facts."""
    tp = sum(correct)
    return {"id": i, "cik": cik,
            "score": {"n_gold": len(correct), "tp": tp, "n_pred": len(correct),
                      "zero_error": tp == len(correct),
                      "per_fact": [{"correct": c} for c in correct]}}


def test_metrics_are_micro_averaged():
    rows = [row("a", "1", [True, True]), row("b", "2", [True, False, False, False])]
    m = metrics(rows)
    assert m["fact_acc"] == 3 / 6
    assert m["zero_err"] == 0.5


def test_bootstrap_is_deterministic_and_ci_brackets_the_estimate():
    rows = [row(f"t{i}", str(i % 10), [True] * (8 + i % 3) + [False] * (i % 2)) for i in range(60)]
    f = lambda r: metrics(r)["fact_acc"]
    a = bootstrap(by_company(rows), f, n=200, seed=1)
    assert a == bootstrap(by_company(rows), f, n=200, seed=1)
    lo, hi = ci(a)
    assert lo <= f(rows) <= hi


def test_bootstrap_resamples_whole_companies():
    rows = [row("a", "1", [True]), row("b", "1", [True]), row("c", "2", [False])]
    seen = set()
    bootstrap(by_company(rows), lambda r: seen.add(frozenset(x["id"] for x in r)) or 0, n=100)
    assert all(not ({"a"} < s and "b" not in s) for s in seen)   # a and b always travel together


def test_mcnemar_counts_only_discordant_facts():
    a = [row("t", "1", [True, True, False, False])]
    b = [row("t", "1", [True, False, True, False])]
    a_only, b_only, p = mcnemar(a, b)
    assert (a_only, b_only) == (1, 1) and p == 1.0


def test_mcnemar_detects_a_clear_difference():
    a = [row("t", "1", [True] * 30)]
    b = [row("t", "1", [False] * 30)]
    a_only, b_only, p = mcnemar(a, b)
    assert (a_only, b_only) == (30, 0) and p < 1e-6


def test_mcnemar_identical_systems():
    a = [row("t", "1", [True, False])]
    assert mcnemar(a, a) == (0, 0, 1.0)

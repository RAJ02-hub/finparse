from decimal import Decimal

import pytest

from finparse.format import parse_number, parse_output, render_target
from finparse.score import aggregate, grpo_reward, row_similarity, score


def fact(row, year, shown, unit="USD", scale=3, **kw):
    return {"row": row, "year": year, "shown": shown, "unit": unit, "scale": scale, **kw}


@pytest.fixture
def record():
    return {
        "id": "t1", "table_scale": 3, "years": [2025, 2024],
        "facts": [
            fact("Net revenue", 2025, 84210.0),
            fact("Net revenue", 2024, 79655.0),
            fact("Restructuring charges", 2025, -1204.0),
            fact("Diluted EPS", 2025, 1.23, unit="USD/shares", scale=0),
            fact("Diluted EPS", 2024, -0.45, unit="USD/shares", scale=0),
        ],
    }


PERFECT = """UNITS: thousands
| Line item | 2025 | 2024 |
|---|---|---|
| Net revenue | 84210 | 79655 |
| Restructuring charges | -1204 | |
| Diluted EPS | 1.23 | -0.45 |"""


# ---------------------------------------------------------------- parser

def test_parse_number_cases():
    assert parse_number("-1204")[:2] == (Decimal("-1204"), True)
    assert parse_number("(1,204)")[0] == Decimal("-1204")
    assert set(parse_number("(1,204)")[2]) == {"parentheses", "commas"}
    assert parse_number("")[:2] == (None, True)
    assert parse_number("—")[:2] == (None, True)
    assert parse_number("1,20,4")[1] is False          # malformed grouping
    assert parse_number("12a")[1] is False
    assert parse_number("−1.5")[0] == Decimal("-1.5")  # unicode minus


def test_parser_tolerates_layout_noise():
    noisy = "```\n  UNITS :  Thousands \n|Line item|FY2025 | 2024|\n| Net revenue |84210|  79655 |\n```"
    p = parse_output(noisy)
    assert p.scale == 3 and p.years == [2025, 2024]
    assert [c.value for c in p.cells] == [Decimal(84210), Decimal(79655)]
    assert p.format_ok


def test_units_variants():
    assert parse_output("UNITS: in millions\n| a | 2025 |\n| b | 1 |").scale == 6
    assert parse_output("UNITS: ones\n| a | 2025 |\n| b | 1 |").scale == 0
    assert parse_output("UNITS: lots\n| a | 2025 |\n| b | 1 |").scale is None


def test_render_target_roundtrip(record):
    target = render_target(record)
    assert target.splitlines()[0] == "UNITS: thousands"
    assert "| Restructuring charges | -1204 |  |" in target
    s = score(target, record)
    assert s.f1 == 1.0 and s.reward == pytest.approx(1.0)


def test_render_target_keeps_duplicate_labels_apart_with_row_idx():
    rec = {"table_scale": 6, "years": [2025], "facts": [
        fact("Total", 2025, 10.0, scale=6, row_idx=3),
        fact("Total", 2025, 25.0, scale=6, row_idx=9)]}
    lines = render_target(rec).splitlines()
    assert lines[2:] == ["| Total | 10 |", "| Total | 25 |"]
    assert score(render_target(rec), rec).tp == 2


# ---------------------------------------------------------------- scorer

def test_perfect(record):
    s = score(PERFECT, record)
    assert (s.tp, s.n_gold, s.n_pred) == (5, 5, 5)
    assert s.f1 == 1.0 and s.zero_error and s.reward == pytest.approx(1.0)


def test_parentheses_are_read_as_negative(record):
    out = PERFECT.replace("-1204", "(1,204)")
    s = score(out, record)
    assert s.tp == 5
    assert s.violations["parentheses"] == 1 and s.violations["commas"] == 1


def test_sign_error(record):
    s = score(PERFECT.replace("-1204", "1204"), record)
    assert s.tp == 4 and s.errors["sign"] == 1 and s.hallucinated == 1


def test_scale_error_wrong_units_line(record):
    # Right digits, wrong UNITS: every USD fact is off by 1,000. EPS is unaffected.
    s = score(PERFECT.replace("thousands", "millions"), record)
    assert s.errors["scale"] == 3 and s.tp == 2


def test_scale_error_digits_multiplied(record):
    s = score(PERFECT.replace("84210", "84210000"), record)
    assert s.errors["scale"] == 1 and s.tp == 4


def test_scale_applied_correctly_is_not_an_error(record):
    out = PERFECT.replace("thousands", "ones").replace("84210", "84210000") \
                 .replace("79655", "79655000").replace("-1204", "-1204000")
    assert score(out, record).tp == 5


def test_per_share_rows_scored_on_shown_value(record):
    # EPS written as 1230 (as if scaled to thousands) is a digit error, not scale.
    s = score(PERFECT.replace("1.23", "1230"), record)
    assert s.errors["digit"] == 1 and s.errors["scale"] == 0


def test_wrong_year_is_period_error(record):
    out = PERFECT.replace("| Line item | 2025 | 2024 |", "| Line item | 2024 | 2023 |")
    s = score(out, record)
    assert s.errors["period"] >= 3


def test_wrong_row_is_row_error(record):
    s = score(PERFECT.replace("Restructuring charges", "Impairment of goodwill"), record)
    assert s.errors["row"] == 1 and s.tp == 4
    assert s.n_out_of_scope == 1          # the misnamed row is out of scope


def test_row_similarity_threshold():
    assert row_similarity("Net revenue", "Net revenues") >= 0.85
    assert row_similarity("Total revenue (1)", "total revenue") == 1.0
    assert row_similarity("Total", "Total revenue") < 0.85


def test_duplicated_cells_cost_precision(record):
    out = PERFECT + "\n| Net revenue | 84210 | 79655 |\n| Net revenue | -84210 | -79655 |"
    s = score(out, record)
    assert s.tp == 5 and s.hallucinated == 4
    assert s.precision == pytest.approx(5 / 9) and s.f1 < 1.0
    assert not s.zero_error


def test_untagged_extra_rows_do_not_cost_precision(record):
    s = score(PERFECT + "\n| % change | 5.7 | |", record)
    assert s.f1 == 1.0 and s.n_out_of_scope == 1
    assert score(PERFECT + "\n| % change | 5.7 | |", record, scope="all").f1 < 1.0


def test_missing_cells(record):
    s = score(PERFECT.replace("| Diluted EPS | 1.23 | -0.45 |", ""), record)
    assert s.errors["missing"] == 2 and s.recall == pytest.approx(3 / 5)


def test_empty_output(record):
    s = score("", record)
    assert s.f1 == 0.0 and s.reward == 0.0 and s.errors["missing"] == 5


def test_missing_units_line_loses_format_term_and_scale(record):
    s = score("\n".join(PERFECT.splitlines()[1:]), record)
    assert not s.format_ok
    assert s.errors["scale"] == 3          # read as ones
    assert s.reward == pytest.approx(0.9 * s.f1)


def test_grpo_reward_accepts_conversational_and_json(record):
    import json
    comps = [[{"role": "assistant", "content": PERFECT}], ""]
    r = grpo_reward(comps, [json.dumps(record), record])
    assert r == [pytest.approx(1.0), 0.0]


def test_aggregate(record):
    a = aggregate([score(PERFECT, record), score("", record)])
    assert a["fact_accuracy"] == 0.5 and a["zero_error_table_rate"] == 0.5
    assert a["errors_per_1000"]["missing"] == 500

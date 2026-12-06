from collections import Counter
from pathlib import Path

from data.extract import align_years, extract_document
from finparse.format import render_target
from finparse.score import score

FIX = Path(__file__).parent / "fixtures" / "mini_10k.htm"
META = {"cik": 1, "ticker": "MINI", "accession": "0000000001-25-000001", "fiscal_year": 2025,
        "path": "mini_10k.htm"}


def _extract():
    return extract_document(FIX, META, min_facts=1)


def test_operations_table_labels():
    recs, stats = _extract()
    assert len(recs) == 1                                   # segment table rejected
    r = recs[0]
    assert r["fiscal_year"] == 2024                         # dei tag beats crawl guess
    assert r["years"] == [2024, 2023]                       # header "Fiscal 2024" beats period end 2025
    assert r["table_scale"] == 6
    assert any("in millions" in h for h in r["heading"])
    got = {(f["row"], f["year"]): f["shown"] for f in r["facts"]}
    assert got == {
        ("Net sales", 2024): 1000.0, ("Net sales", 2023): 900.0,
        ("Restructuring", 2024): -12.0,                     # "(" in the previous cell
        ("Other expense", 2024): -5.0, ("Other expense", 2023): 3.0,   # "(" inside a span
        ("Diluted EPS", 2024): 1.23, ("Diluted EPS", 2023): 0.45,
        ("Total unrealized gains on available-for-sale securities, net", 2024): 7.0,   # wrapped label joined
    }
    eps = next(f for f in r["facts"] if f["row"] == "Diluted EPS")
    assert eps["unit"] == "USD/shares"
    assert stats["drop_dash_zero"] == 1 and stats["drop_not_annual"] == 1
    assert stats["table_no_header_years"] == 1           # segment columns, no year in header
    assert stats["drop_no_row"] == 1                      # row whose only "label" is "$"
    assert all(f["row"] != "$" for f in r["facts"])


def test_extracted_record_scores_perfectly_against_its_own_target():
    r = _extract()[0][0]
    assert score(render_target(r), r).f1 == 1.0


def test_align_years():
    assert align_years([2025, 2024], [2025, 2024]) == {2025: 2025, 2024: 2024}
    assert align_years([2024, 2023], [2025, 2024]) == {2025: 2024, 2024: 2023}
    assert align_years([2024, 2023], [2025, 2022]) is None
    assert align_years([], [2025]) == {2025: 2025}

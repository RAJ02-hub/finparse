import json

from data.crawl import FilingRef, crawl_company, fiscal_year_from_period, select_filings, Writer


def ref(acc, fy, form="10-K", ixbrl=True, filed="2025-02-01", doc="acme-10k.htm", report=None):
    return FilingRef(cik=123, ticker="ACME", company="Acme", form=form, accession=acc,
                     filing_date=filed, report_date=report or f"{fy}-12-31", fiscal_year=fy,
                     primary_document=doc, is_inline_xbrl=ixbrl)


def test_fiscal_year_rules():
    assert fiscal_year_from_period("2025-12-31") == 2025
    assert fiscal_year_from_period("2025-09-27") == 2025   # Apple
    assert fiscal_year_from_period("2025-02-01") == 2024   # retailer 52/53-week year
    assert fiscal_year_from_period("2025-01-26") == 2024
    assert fiscal_year_from_period("2025-03-31") == 2025   # March year end keeps its year


def test_select_one_original_ixbrl_10k_per_year():
    cands = [
        ref("a", 2025, filed="2026-02-10"),
        ref("b", 2025, filed="2026-03-01"),             # later duplicate: dropped
        ref("c", 2024, form="10-K/A"),                   # amendment: dropped
        ref("d", 2024, filed="2025-02-12"),
        ref("e", 2023, ixbrl=False),                     # not inline XBRL: dropped
        ref("f", 2022),                                  # out of range
        ref("g", 2023, doc="report.pdf"),                # not HTML
    ]
    got = select_filings(cands, {2023, 2024, 2025})
    assert [r.accession for r in got] == ["d", "a"]


def test_url_and_path(tmp_path):
    r = ref("0000123-25-000042", 2025)
    assert r.url == "https://www.sec.gov/Archives/edgar/data/123/000012325000042/acme-10k.htm"
    assert r.local_path(tmp_path) == tmp_path / "123" / "0000123-25-000042" / "acme-10k.htm"


def test_crawl_company_downloads_resumes_and_logs_failures(tmp_path):
    w = Writer(tmp_path)
    calls = []

    def fetch(url):
        calls.append(url)
        if "bad" in url:
            raise RuntimeError("boom")
        return b"<html><ix:nonFraction>1</ix:nonFraction></html>"

    refs = [ref("x-1", 2024), ref("bad-2", 2025, doc="bad.htm")]
    n = crawl_company({"ticker": "acme", "group": "tech"}, {2024, 2025}, tmp_path, set(), w,
                      lister=lambda t, y: refs, fetch=fetch)
    assert n == 1 and len(calls) == 2
    row = json.loads(w.manifest.read_text().splitlines()[0])
    assert row["has_ix"] and row["group"] == "tech" and row["path"] == "123/x-1/acme-10k.htm"
    fail = json.loads(w.failures.read_text().splitlines()[0])
    assert fail["stage"] == "download" and fail["accession"] == "bad-2"

    # Second run: the saved filing is skipped, only the failed one is retried.
    calls.clear()
    crawl_company({"ticker": "ACME"}, {2024, 2025}, tmp_path, {"x-1"}, w,
                  lister=lambda t, y: refs, fetch=fetch)
    assert calls == [refs[1].url]


def test_listing_failure_does_not_raise(tmp_path):
    w = Writer(tmp_path)
    def lister(t, y):
        raise ValueError("ticker not found")
    assert crawl_company({"ticker": "ZZZZ"}, {2025}, tmp_path, set(), w, lister=lister) == 0
    assert "ticker not found" in w.failures.read_text()

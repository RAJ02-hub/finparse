"""Stage 1: download 10-K primary documents (inline XBRL HTML) from SEC EDGAR.

For each ticker in data/companies.csv, pick at most one original 10-K (no
amendments) per fiscal year in --years whose primary document is inline XBRL,
and save it to

    data/raw/<cik>/<accession>/<primary_document>

One line per saved filing goes to data/raw/manifest.jsonl, and failures go to
data/raw/failures.jsonl. Re-running skips everything already on disk, so a
crash or a Colab disconnect costs nothing.

SEC fair access: every request carries your User-Agent identity ("Name
email@domain"), and edgartools throttles to 9 requests per second, shared
across threads. Set the identity with --identity or the EDGAR_IDENTITY
environment variable.

    export EDGAR_IDENTITY="Your Name you@example.com"
    python data/crawl.py --max-companies 5          # smoke test
    python data/crawl.py                            # full run
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

log = logging.getLogger("crawl")

ARCHIVES = "https://www.sec.gov/Archives/edgar/data"
DEFAULT_YEARS = (2023, 2024, 2025)


@dataclass
class FilingRef:
    cik: int
    ticker: str
    company: str
    form: str
    accession: str
    filing_date: str        # YYYY-MM-DD
    report_date: str        # period end, YYYY-MM-DD
    fiscal_year: int        # see fiscal_year_from_period
    primary_document: str
    is_inline_xbrl: bool

    @property
    def url(self) -> str:
        return f"{ARCHIVES}/{self.cik}/{self.accession.replace('-', '')}/{self.primary_document}"

    def local_path(self, root: Path) -> Path:
        return root / str(self.cik) / self.accession / self.primary_document


# ---------------------------------------------------------------------------
# Pure selection logic (unit-tested without network)
# ---------------------------------------------------------------------------

def fiscal_year_from_period(report_date: str) -> int:
    """Approximate fiscal-year label from the period end date, used only to
    pick one filing per year.

    Companies with a year ending in late January or early February do not
    agree on naming: Target and Home Depot name it after the start year
    (period end 2025-02-01 is "fiscal 2024"), NVIDIA and Walmart after the
    end year (2025-01-26 is "fiscal 2025"). The rule below uses the start
    year; selection is unaffected because each company still gets its three
    most recent consecutive years. The authoritative label is
    dei:DocumentFiscalYearFocus, read by data/extract.py, and column years
    always come from the table header.
    """
    y, m, d = int(report_date[:4]), int(report_date[5:7]), int(report_date[8:10])
    return y - 1 if (m == 1 or (m == 2 and d <= 7)) else y


def select_filings(candidates: list[FilingRef], years: set[int]) -> list[FilingRef]:
    """Keep one original inline-XBRL 10-K per fiscal year: the earliest filed."""
    best: dict[int, FilingRef] = {}
    for f in candidates:
        if f.form != "10-K" or not f.is_inline_xbrl or not f.primary_document:
            continue
        if not f.primary_document.lower().endswith((".htm", ".html")):
            continue
        if f.fiscal_year not in years:
            continue
        cur = best.get(f.fiscal_year)
        if cur is None or f.filing_date < cur.filing_date:
            best[f.fiscal_year] = f
    return [best[y] for y in sorted(best)]


def read_companies(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return [r for r in csv.DictReader(fh) if r.get("ticker")]


def load_done(manifest: Path) -> set[str]:
    if not manifest.exists():
        return set()
    with open(manifest) as fh:
        return {json.loads(line)["accession"] for line in fh if line.strip()}


# ---------------------------------------------------------------------------
# Network (edgartools)
# ---------------------------------------------------------------------------

def list_10k_filings(ticker: str, years: set[int]) -> list[FilingRef]:
    from edgar import Company

    co = Company(ticker)
    lo, hi = min(years), max(years) + 2   # a FY2025 10-K can be filed in 2026
    filings = co.get_filings(form="10-K", amendments=False,
                             filing_date=f"{lo}-01-01:{hi}-12-31")
    refs = []
    for f in filings:
        report_date = str(getattr(f, "report_date", "") or "")
        if len(report_date) < 10:
            continue
        refs.append(FilingRef(
            cik=int(f.cik), ticker=ticker, company=f.company or co.name, form=f.form,
            accession=f.accession_no, filing_date=str(f.filing_date),
            report_date=report_date[:10],
            fiscal_year=fiscal_year_from_period(report_date[:10]),
            primary_document=getattr(f, "primary_document", "") or "",
            is_inline_xbrl=bool(getattr(f, "is_inline_xbrl", False)),
        ))
    return select_filings(refs, years)


def download(url: str) -> bytes:
    from edgar.httprequests import download_file
    data = download_file(url, as_text=False)
    if not data:
        raise RuntimeError(f"empty response for {url}")
    return data if isinstance(data, bytes) else data.encode("utf-8")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

class Writer:
    """Thread-safe append to the manifest and failure logs."""

    def __init__(self, root: Path):
        self.manifest = root / "manifest.jsonl"
        self.failures = root / "failures.jsonl"
        self._lock = threading.Lock()

    def _append(self, path: Path, row: dict) -> None:
        with self._lock, open(path, "a") as fh:
            fh.write(json.dumps(row) + "\n")

    def ok(self, row: dict) -> None:
        self._append(self.manifest, row)

    def fail(self, ticker: str, stage: str, err: Exception, **extra) -> None:
        log.warning("%s %s failed: %s", ticker, stage, err)
        self._append(self.failures, {"ticker": ticker, "stage": stage,
                                     "error": f"{type(err).__name__}: {err}", **extra})


def crawl_company(row: dict, years: set[int], root: Path, done: set[str], w: Writer,
                  lister=list_10k_filings, fetch=download) -> int:
    ticker = row["ticker"].strip().upper()
    try:
        refs = lister(ticker, years)
    except Exception as e:  # noqa: BLE001 - one bad ticker must not stop the run
        w.fail(ticker, "list", e)
        return 0
    if not refs:
        w.fail(ticker, "list", RuntimeError("no inline-XBRL 10-K in requested years"))
    n = 0
    for ref in refs:
        path = ref.local_path(root)
        if ref.accession in done and path.exists():
            continue
        try:
            if not path.exists():
                data = fetch(ref.url)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(path.suffix + ".part")
                tmp.write_bytes(data)
                tmp.rename(path)          # atomic: no half-written files after a crash
            data = path.read_bytes()
            w.ok({**asdict(ref), "group": row.get("group", ""), "url": ref.url,
                  "path": str(path.relative_to(root)), "bytes": len(data),
                  "sha256": hashlib.sha256(data).hexdigest(),
                  "has_ix": b"ix:nonfraction" in data[:5_000_000].lower()})
            n += 1
        except Exception as e:  # noqa: BLE001
            w.fail(ticker, "download", e, accession=ref.accession, url=ref.url)
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--companies", type=Path, default=Path(__file__).parent / "companies.csv")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "raw")
    ap.add_argument("--years", type=int, nargs="+", default=list(DEFAULT_YEARS))
    ap.add_argument("--max-companies", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4,
                    help="threads; the 9 req/s limit is shared, so more threads only hide latency")
    ap.add_argument("--identity", default=os.environ.get("EDGAR_IDENTITY"))
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.identity or "@" not in args.identity:
        ap.error('SEC requires a User-Agent: --identity "Your Name you@example.com" or EDGAR_IDENTITY')
    from edgar import set_identity
    set_identity(args.identity)

    companies = read_companies(args.companies)[: args.max_companies]
    args.out.mkdir(parents=True, exist_ok=True)
    w = Writer(args.out)
    done = load_done(w.manifest)
    years = set(args.years)
    log.info("%d companies, years %s, %d filings already in manifest",
             len(companies), sorted(years), len(done))

    t0, total = time.time(), 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(crawl_company, r, years, args.out, done, w): r["ticker"] for r in companies}
        for i, fut in enumerate(as_completed(futs), 1):
            total += fut.result()
            if i % 10 == 0 or i == len(futs):
                log.info("%d/%d companies, %d new filings, %.0fs", i, len(futs), total, time.time() - t0)
    log.info("done: %d new filings in %.0fs; manifest %s", total, time.time() - t0, w.manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())

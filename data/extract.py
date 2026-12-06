"""Stage 2: turn each crawled 10-K into Contract 1 records, one per table.

For every <table> in the inline-XBRL document we collect the visible
``ix:nonFraction`` tags and label each number with

    row     text of the first non-empty cell of its <tr> (what a reader sees)
    year    the header year above the fact's column; the context's period end
            only when the header has no year there
    shown   the number as displayed, sign taken from the HTML (parentheses or
            a leading minus), NOT from the XBRL ``sign`` attribute
    scale   the tag's ``scale`` attribute
    unit    USD, USD/shares, shares, pure, ...

A table is kept when its header shows at least one year and, after filtering facts, it has at least --min-facts
facts, at most --max-rows rows, a single USD scale, and (if that scale is not
0) the words thousand/million/billion appear in the table or in the heading
blocks above it, so the scale is learnable from the pixels.

Facts that are dropped, with the reason counted in the stats:
  (dimensional facts are kept: "Products" under Net sales is a member of
  ProductOrServiceAxis. Tables whose columns are members, not years, are
  rejected by the duplicate-cell rule instead.)
  not_annual   duration shorter than ~10 months (quarterly columns)
  dash_zero    ixt:fixed-zero, shown as a dash; the model should leave the
               cell empty, so there is nothing to score
  not_numeric  number words ("three") or text that is not a plain number
  no_row       the row has no label cell ("$" and bare years are not labels)
  off_scale    USD fact whose scale differs from the table scale

    python data/extract.py --raw data/raw --out data/tables.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

from lxml import etree

log = logging.getLogger("extract")

XHTML = "{http://www.w3.org/1999/xhtml}"
IX = "{http://www.xbrl.org/2013/inlineXBRL}"
XBRLI = "{http://www.xbrl.org/2003/instance}"

_SCALE_WORDS = re.compile(r"thousand|million|billion", re.I)
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_NUM = re.compile(r"^\d+(\.\d+)?$")
_WS = re.compile(r"\s+")
N_HEADING_BLOCKS = 3


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

_ZW = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)
_NOT_A_LABEL = re.compile(r"^[\W_]*$|^(19|20)\d{2}$")   # "$", "(", "—", or a bare year


def text_of(el) -> str:
    return _WS.sub(" ", "".join(el.itertext()).translate(_ZW)).strip()


def _local(qname: str) -> str:
    return qname.split(":", 1)[-1]


def parse_units(root) -> dict[str, str]:
    """Unit id (filer-chosen, e.g. "usdPerShare") -> normalised name."""
    out = {}
    for u in root.iter(XBRLI + "unit"):
        div = u.find(XBRLI + "divide")
        if div is not None:
            num = div.find(f"{XBRLI}unitNumerator/{XBRLI}measure")
            den = div.find(f"{XBRLI}unitDenominator/{XBRLI}measure")
            out[u.get("id")] = f"{_local(num.text.strip())}/{_local(den.text.strip())}"
        else:
            m = u.find(XBRLI + "measure")
            out[u.get("id")] = _local(m.text.strip()) if m is not None else u.get("id")
    return out


def parse_contexts(root) -> dict[str, dict]:
    """Context id -> {end: date, days: int|None, dims: bool}."""
    out = {}
    for c in root.iter(XBRLI + "context"):
        p = c.find(XBRLI + "period")
        if p is None:
            continue
        inst = p.find(XBRLI + "instant")
        start, end = p.find(XBRLI + "startDate"), p.find(XBRLI + "endDate")
        try:
            if inst is not None:
                e, days = date.fromisoformat(inst.text.strip()[:10]), None
            else:
                s = date.fromisoformat(start.text.strip()[:10])
                e = date.fromisoformat(end.text.strip()[:10])
                days = (e - s).days
        except (AttributeError, ValueError):
            continue
        dims = c.find(f".//{XBRLI}segment") is not None or c.find(f".//{XBRLI}scenario") is not None
        out[c.get("id")] = {"end": e, "days": days, "dims": dims}
    return out


def fiscal_year_focus(root) -> int | None:
    for e in root.iter(IX + "nonNumeric"):
        if e.get("name") == "dei:DocumentFiscalYearFocus":
            m = _YEAR.search(text_of(e))
            return int(m.group(1)) if m else None
    return None


def row_cells(tr) -> list[tuple[int, int, object]]:
    """(start_col, end_col_exclusive, cell) for each td/th, honouring colspan."""
    out, c = [], 0
    for td in tr:
        if td.tag not in (XHTML + "td", XHTML + "th"):
            continue
        try:
            span = max(1, int(td.get("colspan", "1")))
        except ValueError:
            span = 1
        out.append((c, c + span, td))
        c += span
    return out


def header_year_spans(header_rows) -> list[tuple[int, int, int]]:
    """(start, end, year) for header cells that contain exactly one year.
    Lower header rows override higher ones."""
    spans: list[tuple[int, int, int]] = []
    for tr in header_rows:
        row_spans = []
        for a, b, td in row_cells(tr):
            ys = set(_YEAR.findall(text_of(td)))
            if len(ys) == 1:
                row_spans.append((a, b, int(ys.pop())))
        if row_spans:
            spans = row_spans
    return spans


def _year_at(spans, col) -> int | None:
    for a, b, y in spans:
        if a <= col < b:
            return y
    return None


def _enclosing(el, tag):
    while el is not None and el.tag != tag:
        el = el.getparent()
    return el


def text_before(root, target) -> str:
    """All text inside ``root`` that precedes ``target`` in document order."""
    out: list[str] = []

    def walk(n) -> bool:
        if n is target:
            return True
        if n.text:
            out.append(n.text)
        for ch in n:
            if walk(ch):
                return True
            if ch.tail:
                out.append(ch.tail)
        return False

    walk(root)
    return "".join(out)


def shown_sign(tag_el, td) -> int:
    """-1 if the displayed number is negative: "(" or a minus right before it
    in its cell, or at the end of the previous cell when the number opens its
    cell. Ignores the XBRL ``sign`` attribute (economic sign, not display)."""
    before = text_before(td, tag_el).replace("$", "").replace("\xa0", " ").strip()
    if not before:
        prev = td.getprevious()
        before = text_of(prev).replace("$", "").strip() if prev is not None else ""
    return -1 if before.endswith(("(", "-", "\u2212", "\u2013")) else 1


def heading_blocks(table, n=N_HEADING_BLOCKS) -> list[str]:
    """Text of up to n non-empty blocks above the table (walking up through
    wrapper divs), stopping at another table. The renderer screenshots the
    same blocks so "in millions" is in the image."""
    out, el = [], table
    while el is not None and len(out) < n:
        for sib in el.itersiblings(preceding=True):
            if sib.tag == XHTML + "table" or sib.find(f".//{XHTML}table") is not None:
                return out
            t = text_of(sib)
            if t:
                out.append(t)
                if len(out) >= n:
                    return out
        el = el.getparent()
        if el is not None and el.tag == XHTML + "body":
            break
    return out


def align_years(header_years: list[int], fact_years: list[int]) -> dict[int, int] | None:
    """Map context end years to the years printed in the header.

    Identical sets map to themselves. Otherwise, when both have the same
    number of distinct years and every pair (sorted descending) differs by the
    same offset of at most 1, use the header year (fiscal-year naming).
    Returns None when the table cannot be aligned.
    """
    fy = sorted(set(fact_years), reverse=True)
    hy = sorted(set(header_years), reverse=True)
    if not hy or set(fy) <= set(hy):
        return {y: y for y in fy}
    if len(hy) == len(fy):
        offs = {h - f for h, f in zip(hy, fy)}
        if len(offs) == 1 and abs(next(iter(offs))) <= 1:
            return dict(zip(fy, hy))
    return None


# ---------------------------------------------------------------------------
# Per-table extraction
# ---------------------------------------------------------------------------

def extract_table(table, units, contexts, stats: Counter) -> dict | None:
    rows = [tr for tr in table.iter(XHTML + "tr") if text_of(tr)]
    tagged = [tr for tr in rows if tr.find(f".//{IX}nonFraction") is not None]
    if not tagged:
        return None
    first_tagged = rows.index(tagged[0])
    spans = header_year_spans(rows[:first_tagged])
    header_years = [y for _, _, y in spans]
    if not spans:
        # No year printed above the columns (maturity schedules, single-date
        # notes): the year in the label would not be visible in the image.
        stats["table_no_header_years"] += 1
        return None

    raw = []
    for r_idx, tr in enumerate(rows):
        cells = row_cells(tr)   # keep references: lxml proxies are recreated, so no id()
        label = ""
        for td in tr.iter(XHTML + "td", XHTML + "th"):
            t = text_of(td)
            if not t:
                continue
            if td.find(f".//{IX}nonFraction") is not None:
                break                       # reached the numbers: no label in this row
            if _NOT_A_LABEL.match(t):
                continue                    # "$" or a stray symbol before the number
            label = t
            break
        # A long label wrapped onto two rows: the first row holds only text
        # ("Total unrealized (losses) gains on available-for-sale") and this
        # row continues it in lower case ("securities, net"). Join them so
        # the label matches what a reader sees.
        if label and label[0].islower() and r_idx > 0:
            prev = rows[r_idx - 1]
            prev_text = text_of(prev)
            if prev_text and prev.find(f".//{IX}nonFraction") is None and not prev_text.endswith(":"):
                label = f"{prev_text} {label}"
                stats["label_wrapped_joined"] += 1
        for el in tr.iter(IX + "nonFraction"):
            if el.getparent() is not None and el.getparent().tag == IX + "nonFraction":
                continue                        # nested tag: outer one carries the value
            ctx = contexts.get(el.get("contextRef"))
            if ctx is None:
                stats["drop_no_context"] += 1
                continue
            if ctx["days"] is not None and ctx["days"] < 300:
                stats["drop_not_annual"] += 1
                continue
            fmt = (el.get("format") or "").lower()
            if fmt.endswith("fixed-zero") or fmt.endswith("zerodash"):
                stats["drop_dash_zero"] += 1
                continue
            txt = text_of(el).replace(",", "").replace(" ", "")
            if not _NUM.match(txt):
                stats["drop_not_numeric"] += 1
                continue
            if not label:
                stats["drop_no_row"] += 1
                continue
            td = _enclosing(el, XHTML + "td")
            if td is None:
                td = _enclosing(el, XHTML + "th")
            sign = shown_sign(el, td) if td is not None else 1
            col = next((a for a, _, c in cells if c is td), None)
            hyear = _year_at(spans, col) if col is not None else None
            raw.append({"row": label, "row_idx": r_idx, "end_year": ctx["end"].year,
                        "header_year": hyear, "dims": ctx["dims"],
                        "shown": sign * float(txt),
                        "concept": el.get("name"),
                        "unit": units.get(el.get("unitRef"), el.get("unitRef")),
                        "scale": int(el.get("scale") or 0)})
    if not raw:
        return None

    usd_scales = Counter(f["scale"] for f in raw if f["unit"] == "USD")
    table_scale = usd_scales.most_common(1)[0][0] if usd_scales else 0
    if table_scale not in (0, 3, 6, 9):
        stats["table_bad_scale"] += 1
        return None
    facts = []
    for f in raw:
        if f["unit"] == "USD" and f["scale"] != table_scale:
            stats["drop_off_scale"] += 1
            continue
        facts.append(f)

    # Year: the header year above the fact's column wins (it is what the
    # reader sees, and it handles fiscal-year naming and roll-forward rows
    # whose "beginning balance" carries the prior year-end instant). Without
    # a header year, fall back to the context year aligned to the header.
    mapping = align_years(header_years, [f["end_year"] for f in facts if f["header_year"] is None])
    kept = []
    for f in facts:
        hy, ey = f.pop("header_year"), f.pop("end_year")
        if hy is not None:
            if abs(hy - ey) > 1:
                stats["drop_header_context_disagree"] += 1
                continue
            f["year"] = hy
        elif mapping is not None and ey in mapping:
            f["year"] = mapping[ey]
        else:
            stats["drop_no_year"] += 1
            continue
        kept.append(f)
    facts = kept

    # Two facts in the same row and year mean the columns are not years
    # (segment columns, equity statements). A few are tolerated and dropped;
    # many reject the table.
    seen, uniq, dup = set(), [], 0
    for f in facts:
        k = (f["row_idx"], f["year"])
        if k in seen:
            dup += 1
            continue
        seen.add(k)
        uniq.append(f)
    if facts and dup > 0.1 * len(facts):
        stats["table_not_year_columns"] += 1
        return None
    stats["drop_duplicate_cell"] += dup
    if not uniq:
        return None

    years = sorted({f["year"] for f in uniq}, reverse=True)
    if header_years:   # keep header order (some filers put the oldest year first)
        order = list(dict.fromkeys(y for y in header_years if y in set(years)))
        years = order + [y for y in years if y not in order]
    return {"years": years, "table_scale": table_scale, "n_rows": len(rows),
            "facts": [{k: f[k] for k in ("row", "row_idx", "year", "shown", "concept", "unit", "scale", "dims")}
                      for f in uniq]}


def extract_document(path: Path, meta: dict, min_facts=10, max_rows=40) -> tuple[list[dict], Counter]:
    stats: Counter = Counter()
    root = etree.parse(str(path), etree.XMLParser(huge_tree=True, recover=True)).getroot()
    units, contexts = parse_units(root), parse_contexts(root)
    fy = fiscal_year_focus(root) or meta.get("fiscal_year")
    records = []
    for t_idx, table in enumerate(root.iter(XHTML + "table")):
        rec = extract_table(table, units, contexts, stats)
        if rec is None:
            continue
        if len(rec["facts"]) < min_facts:
            stats["table_few_facts"] += 1
            continue
        if rec["n_rows"] > max_rows:
            stats["table_too_many_rows"] += 1
            continue
        heading = heading_blocks(table)
        if rec["table_scale"] and not (_SCALE_WORDS.search(text_of(table))
                                       or any(_SCALE_WORDS.search(h) for h in heading)):
            stats["table_scale_not_visible"] += 1
            continue
        tid = f"{meta['accession']}_t{t_idx:03d}"
        records.append({
            "id": tid, "cik": str(meta["cik"]), "ticker": meta.get("ticker"),
            "fiscal_year": fy, "split": None,
            "image": f"img/{tid}.png", "image_degraded": f"img_deg/{tid}.png",
            **rec,
            "source": meta.get("path"), "table_idx": t_idx, "heading": heading,
        })
        stats["tables_kept"] += 1
        stats["facts_kept"] += len(rec["facts"])
    return records, stats


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _work(args):
    raw_dir, meta, min_facts, max_rows = args
    try:
        return extract_document(Path(raw_dir) / meta["path"], meta, min_facts, max_rows)
    except Exception as e:  # noqa: BLE001
        log.warning("%s failed: %s", meta.get("path"), e)
        return [], Counter({"doc_failed": 1})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path(__file__).parent / "raw")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "tables.jsonl")
    ap.add_argument("--min-facts", type=int, default=10)
    ap.add_argument("--max-rows", type=int, default=40)
    ap.add_argument("--limit", type=int, default=None, help="only the first N filings")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    metas = [json.loads(l) for l in open(args.raw / "manifest.jsonl") if l.strip()]
    metas = list({m["accession"]: m for m in metas}.values())[: args.limit]
    total: Counter = Counter()
    n = 0
    with open(args.out, "w") as fh, ProcessPoolExecutor(args.workers) as pool:
        jobs = [(str(args.raw), m, args.min_facts, args.max_rows) for m in metas]
        for i, (recs, stats) in enumerate(pool.map(_work, jobs, chunksize=2), 1):
            for r in recs:
                fh.write(json.dumps(r) + "\n")
            n += len(recs)
            total.update(stats)
            if i % 25 == 0 or i == len(jobs):
                log.info("%d/%d filings, %d tables", i, len(jobs), n)
    log.info("wrote %d tables to %s", n, args.out)
    for k, v in sorted(total.items()):
        print(f"{k:28s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

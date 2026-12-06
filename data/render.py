"""Stage 3: screenshot each extracted table, together with the heading blocks
above it, so the image carries the same information as the label
("in millions", the year header, the row labels).

For each filing in tables.jsonl the 10-K is opened once in headless Chromium.
The table is located by its document index (same order as data/extract.py
walks the tree) and verified by checking that its row labels appear in the
table's text. The clip is the union of the table and up to three heading
blocks directly above it (closer than --max-gap pixels). The image is trimmed
of blank margins and downscaled so the long side is at most --max-side.

A record is written to the output only if the screenshot succeeded and, when
table_scale != 0, a scale word (thousand/million/billion) is inside the
captured text. Everything else is counted and skipped.

    python data/render.py --tables data/tables.jsonl --raw data/raw --out data/rendered
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

log = logging.getLogger("render")
_SCALE_WORDS = re.compile(r"thousand|million|billion", re.I)

# Runs in the page. Mirrors heading_blocks() in extract.py, plus a pixel-gap
# limit so a page footer two screens above is not pulled into the crop.
_LOCATE_JS = r"""
([idx, maxBlocks, maxGap, maxBlockH, maxHeadH]) => {
  const tables = document.querySelectorAll('table');
  const table = tables[idx];
  if (!table) return {error: 'no_table', n_tables: tables.length};
  table.scrollIntoView();
  const rect = el => { const r = el.getBoundingClientRect();
    return {x: r.left + window.scrollX, y: r.top + window.scrollY, w: r.width, h: r.height}; };
  const visible = el => { const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const t = rect(table);
  let top = t.y;
  const blocks = [];
  let el = table;
  outer:
  while (el && blocks.length < maxBlocks) {
    let sib = el.previousElementSibling;
    while (sib) {
      if (sib.tagName === 'TABLE' || sib.querySelector('table')) break outer;
      const txt = (sib.innerText || '').trim();
      if (txt && visible(sib)) {
        const r = rect(sib);
        if (top - (r.y + r.h) > maxGap) break outer;
        if (r.h > maxBlockH) break outer;             // a whole page of prose, not a heading
        if (t.y - r.y > maxHeadH) break outer;        // heading area would get too tall
        blocks.push({text: txt, ...r});
        top = Math.min(top, r.y);
        if (blocks.length >= maxBlocks) break outer;
      }
      sib = sib.previousElementSibling;
    }
    el = el.parentElement;
    if (!el || el.tagName === 'BODY') break;
  }
  const xs = [t.x, ...blocks.map(b => b.x)], ys = [t.y, ...blocks.map(b => b.y)];
  const x2 = [t.x + t.w, ...blocks.map(b => b.x + b.w)], y2 = [t.y + t.h, ...blocks.map(b => b.y + b.h)];
  return {table_text: table.innerText, heading: blocks.map(b => b.text),
          clip: {x: Math.min(...xs), y: Math.min(...ys),
                 width: Math.max(...x2) - Math.min(...xs), height: Math.max(...y2) - Math.min(...ys)}};
}
"""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def labels_match(record: dict, table_text: str, min_share: float = 0.8) -> bool:
    """At least min_share of the distinct row labels occur in the table text."""
    text = _norm(table_text)
    labels = {_norm(f["row"]) for f in record["facts"]}
    hits = sum(1 for l in labels if l and l in text)
    return bool(labels) and hits / len(labels) >= min_share


def trim_and_resize(png: bytes, max_side: int, pad: int = 12, bg_thresh: int = 245):
    from PIL import Image, ImageOps

    im = Image.open(io.BytesIO(png)).convert("RGB")
    gray = ImageOps.invert(im.convert("L").point(lambda v: 255 if v >= bg_thresh else v))
    box = gray.getbbox()
    if box:
        l, t, r, b = box
        im = im.crop((max(0, l - pad), max(0, t - pad), min(im.width, r + pad), min(im.height, b + pad)))
    scale = max_side / max(im.size)
    if scale < 1:
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    return im


def render_filing(page, html_path: Path, records: list[dict], out_dir: Path, args, stats: Counter):
    page.goto(html_path.resolve().as_uri(), wait_until="load", timeout=args.timeout_ms)
    out = []
    for rec in records:
        img_path = out_dir / rec["image"]
        if img_path.exists() and not getattr(args, "render_overwrite", args.overwrite):
            stats["skipped_existing"] += 1
            out.append(rec)
            continue
        loc = page.evaluate(_LOCATE_JS, [rec["table_idx"], args.max_blocks, args.max_gap,
                                         args.max_block_px, args.max_heading_px])
        if "error" in loc:
            stats["fail_" + loc["error"]] += 1
            continue
        if not labels_match(rec, loc["table_text"]):
            stats["fail_label_mismatch"] += 1
            continue
        captured = loc["table_text"] + " " + " ".join(loc["heading"])
        if rec["table_scale"] and not _SCALE_WORDS.search(captured):
            stats["fail_scale_not_in_crop"] += 1
            continue
        c = loc["clip"]
        if c["width"] < 50 or c["height"] < 20:
            stats["fail_tiny_clip"] += 1
            continue
        png = page.screenshot(clip=c, full_page=True, animations="disabled")
        im = trim_and_resize(png, args.max_side)
        img_path.parent.mkdir(parents=True, exist_ok=True)
        im.save(img_path, optimize=True)
        out.append({**rec, "heading": loc["heading"], "width": im.width, "height": im.height})
        stats["rendered"] += 1
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=Path(__file__).parent / "tables.jsonl")
    ap.add_argument("--raw", type=Path, default=Path(__file__).parent / "raw")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "rendered",
                    help="images go to <out>/img/, records to <out>/rendered.jsonl")
    ap.add_argument("--limit-filings", type=int, default=None)
    ap.add_argument("--viewport-width", type=int, default=1100)
    ap.add_argument("--device-scale", type=float, default=1.5, help="screenshot DPI multiplier")
    ap.add_argument("--max-side", type=int, default=1280, help="long side cap (~800 visual tokens)")
    ap.add_argument("--max-blocks", type=int, default=3)
    ap.add_argument("--max-gap", type=int, default=120, help="px between heading blocks and table")
    ap.add_argument("--max-block-px", type=int, default=160, help="skip heading blocks taller than this")
    ap.add_argument("--max-heading-px", type=int, default=260, help="cap on heading height above the table")
    ap.add_argument("--reuse-from", type=Path, default=None,
                    help="previous rendered.jsonl: keep its images (with fresh labels from --tables) "
                         "unless their heading was too long; only those get re-rendered")
    ap.add_argument("--redo-heading-chars", type=int, default=1500,
                    help="with --reuse-from: re-render images whose captured heading text exceeds this")
    ap.add_argument("--timeout-ms", type=int, default=120_000)
    ap.add_argument("--chrome", default=None, help="path to a Chrome binary instead of Playwright's")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    by_source: dict[str, list[dict]] = defaultdict(list)
    for line in open(args.tables):
        if line.strip():
            r = json.loads(line)
            by_source[r["source"]].append(r)
    sources = list(by_source)[: args.limit_filings]
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / ("rendered_v2.jsonl" if args.reuse_from else "rendered.jsonl")
    done = set()
    if out_path.exists() and not args.overwrite:
        done = {json.loads(l)["source"] for l in open(out_path) if l.strip()}
    prev = {}
    if args.reuse_from:
        for l in open(args.reuse_from):
            if l.strip():
                r = json.loads(l)
                if sum(len(h) for h in r.get("heading", [])) <= args.redo_heading_chars:
                    prev[r["id"]] = r
        print(f"reusing up to {len(prev)} images from {args.reuse_from}")
        render_overwrite = True    # anything not reused is stale or new: always (re)draw it
    else:
        render_overwrite = args.overwrite

    args.render_overwrite = render_overwrite if args.reuse_from else args.overwrite
    from playwright.sync_api import sync_playwright

    stats: Counter = Counter()
    t0 = time.time()
    with sync_playwright() as p, open(out_path, "a") as fh:
        browser = p.chromium.launch(executable_path=args.chrome) if args.chrome else p.chromium.launch()
        ctx = browser.new_context(viewport={"width": args.viewport_width, "height": 1400},
                                  device_scale_factor=args.device_scale, java_script_enabled=True)
        ctx.route("http*://**", lambda route: route.abort())   # offline: no external images/fonts
        page = ctx.new_page()
        for i, src in enumerate(sources, 1):
            if src in done:
                stats["filings_already_done"] += 1
                continue
            todo, reused = [], []
            for r in by_source[src]:
                old = prev.get(r["id"])
                if old and (args.out / r["image"]).exists():
                    reused.append({**r, "heading": old["heading"], "width": old["width"], "height": old["height"]})
                else:
                    todo.append(r)
            stats["reused"] += len(reused)
            try:
                recs = reused + (render_filing(page, args.raw / src, todo, args.out, args, stats) if todo else [])
            except Exception as e:  # noqa: BLE001
                log.warning("%s failed: %s", src, e)
                stats["filing_failed"] += 1
                page.close()
                page = ctx.new_page()
                continue
            for r in recs:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            if i % 10 == 0 or i == len(sources):
                log.info("%d/%d filings, %d images, %.0fs", i, len(sources), stats["rendered"], time.time() - t0)
        browser.close()
    for k, v in sorted(stats.items()):
        print(f"{k:28s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

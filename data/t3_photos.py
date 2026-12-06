"""T3: the phone-photo test set (real camera noise, XBRL answer keys for free).

Two steps:

  pick    choose 30 test tables (one per company, spread across sectors, not too
          long), write t3/print.pdf (one table per page, page number in the
          corner) and t3/t3_manifest.jsonl (the answer key, in page order).
          Print the PDF, or show it on a second screen, and photograph each page
          with a phone, in page order.

  ingest  take the folder of photos, sort them (EXIF time, else file name),
          match photo k to page k, fix rotation, resize, and write
          t3/img/T3-kk.jpg plus t3.jsonl (Contract 1 records pointing at the
          photos). Also writes t3/check.jpg: each photo next to the page it
          should be, so a wrong order is obvious at a glance.

    python data/t3_photos.py pick   --data D --img-root D/rendered --out D/t3
    python data/t3_photos.py ingest --data D --photos D/t3/photos_raw --out D/t3
"""

from __future__ import annotations

import argparse
import csv  # noqa: F401  (used in pick)
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

PAGE_W, PAGE_H, MARGIN = 1275, 1650, 90          # US Letter at 150 dpi


def n_rows(rec: dict) -> int:
    return len({f["row_idx"] for f in rec["facts"]})


def pick(data: Path, img_root: Path, out: Path, n: int, max_rows: int, seed: int) -> None:
    from PIL import Image, ImageDraw

    recs = [json.loads(l) for l in open(data / "test.jsonl") if l.strip()]
    by_co: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        if 6 <= n_rows(r) <= max_rows:
            by_co[r["cik"]].append(r)
    rng = random.Random(seed)
    # One table per company; walk sectors round-robin so every sector shows up.
    import csv
    grp = {r["ticker"]: r["group"] for r in csv.DictReader(open(Path(__file__).with_name("companies.csv")))}
    by_group: dict[str, list[str]] = defaultdict(list)
    for cik, rs in by_co.items():
        by_group[grp.get(rs[0].get("ticker"), "?")].append(cik)
    for g in by_group.values():
        rng.shuffle(g)
    chosen, groups = [], sorted(by_group)
    while len(chosen) < n and any(by_group.values()):
        for g in groups:
            if by_group[g] and len(chosen) < n:
                chosen.append(rng.choice(by_co[by_group[g].pop()]))
    print(f"picked {len(chosen)} tables from {len({r['cik'] for r in chosen})} companies, "
          f"{len({grp.get(r.get('ticker'), '?') for r in chosen})} sectors")

    out.mkdir(parents=True, exist_ok=True)
    pages = []
    with open(out / "t3_manifest.jsonl", "w") as fh:
        for k, r in enumerate(chosen, 1):
            im = Image.open(img_root / r["image"]).convert("RGB")
            s = min((PAGE_W - 2 * MARGIN) / im.width, (PAGE_H - 2 * MARGIN) / im.height, 1.6)
            im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
            page = Image.new("RGB", (PAGE_W, PAGE_H), "white")
            page.paste(im, (MARGIN, MARGIN))
            ImageDraw.Draw(page).text((PAGE_W - MARGIN - 60, PAGE_H - 50), f"T3-{k:02d}", fill="gray")
            pages.append(page)
            fh.write(json.dumps({**r, "t3_page": k}) + "\n")
    pages[0].save(out / "print.pdf", save_all=True, append_images=pages[1:], resolution=150)
    print("wrote", out / "print.pdf", "and", out / "t3_manifest.jsonl")


def _taken_at(path: Path) -> str:
    from PIL import Image
    try:
        exif = Image.open(path).getexif()
        return str(exif.get_ifd(0x8769).get(36867) or exif.get(306) or "")  # DateTimeOriginal / DateTime
    except Exception:
        return ""


def ingest(data: Path, photos: Path, out: Path, img_root: Path | None, max_side: int) -> None:
    from PIL import Image, ImageOps

    manifest = [json.loads(l) for l in open(out / "t3_manifest.jsonl") if l.strip()]
    files = [p for p in photos.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    if any(p.suffix.lower() in (".heic", ".heif") for p in photos.iterdir()):
        print("note: HEIC photos found and skipped; export them as JPEG (see docs)")
    import re
    if files and all(re.match(r"\d+", p.stem) for p in files):
        files.sort(key=lambda p: int(re.match(r"\d+", p.stem).group()))   # renamed 01.jpg..30.jpg: trust the names
        print("ordering photos by the number in their file name")
    else:
        files.sort(key=lambda p: (_taken_at(p) or "~", p.name))           # else by time taken
        print("ordering photos by time taken (EXIF), then file name")
    if len(files) != len(manifest):
        print(f"WARNING: {len(files)} photos but {len(manifest)} pages; matching the first "
              f"{min(len(files), len(manifest))} in order")
    (out / "img").mkdir(parents=True, exist_ok=True)
    recs, pairs = [], []
    for k, (p, r) in enumerate(zip(files, manifest), 1):
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        s = min(1.0, max_side / max(im.size))
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
        rel = f"t3/img/T3-{k:02d}.jpg"
        im.save(out / "img" / f"T3-{k:02d}.jpg", quality=92)
        recs.append({**r, "set": "T3", "source_photo": p.name, "image": rel, "image_degraded": rel})
        pairs.append((im, r))
    with open(out.parent / "t3.jsonl", "w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    # contact sheet: photo | expected page, 2 pairs per row
    if img_root:
        th = 260
        rows = (len(pairs) + 1) // 2
        sheet = Image.new("RGB", (4 * th, rows * th), "white")
        for i, (ph, r) in enumerate(pairs):
            exp = Image.open(img_root / r["image"]).convert("RGB")
            for j, im in enumerate((ph, exp)):
                t = im.copy(); t.thumbnail((th - 6, th - 6))
                sheet.paste(t, ((i % 2) * 2 * th + j * th + 3, (i // 2) * th + 3))
        sheet.save(out / "check.jpg", quality=85)
        print("wrote", out / "check.jpg", "(left: your photo, right: the page it was matched to)")
    print(f"wrote {len(recs)} records to {out.parent / 't3.jsonl'}; images in {out / 'img'}")
    print("score with --img-root pointing at the folder that CONTAINS t3/ (i.e. the data folder)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pick")
    a.add_argument("--data", type=Path, required=True); a.add_argument("--img-root", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True); a.add_argument("--n", type=int, default=30)
    a.add_argument("--max-rows", type=int, default=20); a.add_argument("--seed", type=int, default=7)
    b = sub.add_parser("ingest")
    b.add_argument("--data", type=Path, required=True); b.add_argument("--photos", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True); b.add_argument("--img-root", type=Path, default=None,
                   help="rendered/ folder, for the check sheet"); b.add_argument("--max-side", type=int, default=1600)
    args = ap.parse_args(argv)
    if args.cmd == "pick":
        pick(args.data, args.img_root, args.out, args.n, args.max_rows, args.seed)
    else:
        ingest(args.data, args.photos, args.out, args.img_root, args.max_side)
    return 0


if __name__ == "__main__":
    sys.exit(main())

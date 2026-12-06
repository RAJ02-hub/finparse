"""Stage 3c: scan and phone-photo degradation.

Two uses, both from the game plan:
  * test and val: every image gets a degraded copy (image_degraded), which
    becomes test set T2, "same tables, messy capture";
  * train: a seeded 50% of tables train on a degraded copy instead of the
    clean one (field train_image), so the model learns to read noisy pixels.
    Run with --train-frac 0 for the "augmentation off" ablation.

Every degradation is a pure function of (image, seed), so a given table always
gets the same corruption and the run is reproducible. PIL only, no extra deps.

    python data/augment.py --split-dir data --img-root data/rendered
"""

from __future__ import annotations

import argparse
import hashlib
import io
import math
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps


def _rng(key: str, seed: int) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:16], 16))


def _perspective_coeffs(src, dst):
    """Solve the 8 PIL perspective coefficients mapping dst corners to src corners."""
    import numpy as np
    a, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    return np.linalg.solve(np.array(a, float), np.array(b, float)).tolist()


def degrade(im: Image.Image, rng: random.Random, strength: float = 1.0) -> Image.Image:
    """Apply a random subset of capture artefacts. ``strength`` in (0, 1] scales them."""
    im = im.convert("RGB")
    # Pad first so warps and rotation never cut off row labels or digits.
    m = max(8, int(0.04 * min(im.size)))
    im = ImageOps.expand(im, border=m, fill=(255, 255, 255))
    w, h = im.size
    # Paper tint and uneven lighting.
    if rng.random() < 0.6:
        tint = tuple(int(255 - rng.uniform(0, 25) * strength) for _ in range(3))
        im = Image.blend(im, Image.new("RGB", im.size, tint), 0.15 * strength)
    if rng.random() < 0.5:
        grad = Image.linear_gradient("L").resize(im.size).rotate(rng.uniform(0, 360), expand=False)
        shade = ImageOps.colorize(grad, black=(255, 255, 255), white=(200, 200, 200))
        im = Image.blend(im, shade, 0.25 * strength)
    # Perspective warp (phone held at an angle).
    if rng.random() < 0.5:
        # Corner jitter in pixels of the SHORT side, so a wide table does not
        # tilt rows by a whole row height across its width.
        # Vertical corner jitter is capped at 2 px, so left-to-right drift stays
        # under 4 px and a row label stays level with its numbers.
        dx = 0.025 * strength * min(w, h)
        dy = min(dx, 2.0)
        jx, jy = (lambda: rng.uniform(-dx, dx)), (lambda: rng.uniform(-dy, dy))
        src = [(0, 0), (w, 0), (w, h), (0, h)]
        dst = [(jx(), jy()), (w + jx(), jy()), (w + jx(), h + jy()), (jx(), h + jy())]
        im = im.transform(im.size, Image.PERSPECTIVE, _perspective_coeffs(src, dst),
                          Image.BICUBIC, fillcolor=(235, 235, 235))
    # Small rotation (scanner skew).
    if rng.random() < 0.6:
        # Cap the angle so the drift across the table width stays under ~4 px
        # (a fifth of a row): about 0.2 degrees on a 1,280 px wide table.
        max_deg = min(2.0, math.degrees(math.atan(4 / max(1, w))))
        im = im.rotate(rng.uniform(-max_deg, max_deg) * strength, Image.BICUBIC, expand=True,
                       fillcolor=(235, 235, 235))
    # Resolution loss.
    if rng.random() < 0.6:
        f = 1 - rng.uniform(0.2, 0.4) * strength
        small = im.resize((max(1, int(im.width * f)), max(1, int(im.height * f))), Image.BILINEAR)
        im = small.resize(im.size, Image.BILINEAR)
    # Blur.
    if rng.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0) * strength))
    # Contrast and brightness.
    if rng.random() < 0.5:
        im = ImageEnhance.Contrast(im).enhance(1 - rng.uniform(0, 0.3) * strength)
        im = ImageEnhance.Brightness(im).enhance(1 + rng.uniform(-0.1, 0.1) * strength)
    # Grayscale (fax / photocopy).
    if rng.random() < 0.4:
        im = ImageOps.grayscale(im).convert("RGB")
    # Sensor noise.
    if rng.random() < 0.5:
        noise = Image.effect_noise(im.size, 12 * strength).convert("RGB")
        im = Image.blend(im, noise, 0.06 * strength)
    # JPEG compression, always last, like a real camera pipeline.
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(rng.uniform(30, 60)))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-dir", type=Path, default=Path(__file__).parent)
    ap.add_argument("--img-root", type=Path, default=Path(__file__).parent / "rendered",
                    help="folder that holds img/ (record['image'] is relative to it)")
    ap.add_argument("--train-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    for split in ("train", "val", "test"):
        path = args.split_dir / f"{split}.jsonl"
        if not path.exists():
            continue
        recs = [json.loads(l) for l in open(path) if l.strip()]
        n_deg = 0
        for r in recs:
            rng = _rng(r["id"], args.seed)
            make = split != "train" or rng.random() < args.train_frac
            r["train_image"] = r["image"]
            if not make:
                continue
            out = args.img_root / r["image_degraded"]
            src = args.img_root / r["image"]
            # Regenerate when missing or older than its clean image (the clean one was re-rendered).
            if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
                out.parent.mkdir(parents=True, exist_ok=True)
                degrade(Image.open(src), rng).save(out)
            if split == "train":
                r["train_image"] = r["image_degraded"]
            n_deg += 1
        with open(path, "w") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
        print(f"{split:5s}  {len(recs):6d} tables, {n_deg:6d} degraded copies")
    return 0


if __name__ == "__main__":
    sys.exit(main())

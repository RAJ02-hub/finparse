# Running the data pipeline on Colab

The SEC blocks many cloud IPs, so the crawl runs from Colab (or a laptop) with your own EDGAR identity. All outputs go to Google Drive so a disconnect loses nothing; every stage resumes.

Drive layout (`D = /content/drive/MyDrive/finparse`):

```text
raw/<cik>/<accession>/<doc>.htm   10-K primary documents       (crawl.py)
raw/manifest.jsonl, failures.jsonl
tables.jsonl                      one Contract 1 record per table (extract.py)
rendered/img/*.png                table screenshots              (render.py)
rendered/img_deg/*.png            degraded copies                (augment.py)
rendered/rendered.jsonl           records that rendered cleanly
train.jsonl, val.jsonl, test.jsonl                               (split.py, augment.py)
```

## Cell 1: setup

```python
from google.colab import drive
drive.mount('/content/drive')
%cd /content
!git clone https://github.com/RAJ02-hub/finparse   # later updates: %cd /content/finparse then !git pull
%cd /content/finparse
!pip install -q -e ".[dev]" edgartools==6.5.0 playwright pillow numpy lxml
!playwright install --with-deps chromium
D = '/content/drive/MyDrive/finparse'
```

## Cell 2: crawl (about 5 minutes for 213 companies)

```python
%env EDGAR_IDENTITY=Your Name you@example.com
!python data/crawl.py --out {D}/raw
```

## Cell 3: extract and render (extract ~2 min, render ~2 h)

```python
!python data/extract.py --raw {D}/raw --out {D}/tables.jsonl --workers 2
!python data/render.py --tables {D}/tables.jsonl --raw {D}/raw --out {D}/rendered
```

## Cell 4: split and augment

```python
!python data/split.py --records {D}/rendered/rendered.jsonl --out {D}
!python data/augment.py --split-dir {D} --img-root {D}/rendered
```

Reference run (Dec 6, 2026): 627 filings from 210 companies; 9,883 tables and 260,348 labeled numbers before the label fixes in commit 97a52d1.

## Cell 5: label and crop fixes from the 12-image spot check (Dec 6)

Joins labels that wrap onto two rows, and re-renders only the images whose
heading crop swallowed a page of prose. Everything else is reused.

```python
!python data/extract.py --raw {D}/raw --out {D}/tables.jsonl --workers 2
!python data/render.py --tables {D}/tables.jsonl --raw {D}/raw --out {D}/rendered --reuse-from {D}/rendered/rendered.jsonl
!python data/split.py --records {D}/rendered/rendered_v2.jsonl --out {D}
!python data/augment.py --split-dir {D} --img-root {D}/rendered
```

## Cell 6: training (GPU runtime, L4 or A100)

```python
!pip install -q unsloth==2026.12.3 trl==1.19.0
!mkdir -p /content/rendered && cp -r {D}/rendered/img {D}/rendered/img_deg /content/rendered/   # local disk is much faster than Drive
# zero-shot base model on 30 validation tables (the feasibility check)
!python train/sft.py --data {D} --img-root /content/rendered --out {D}/runs/base --eval-only --eval-n 30
# 10-step smoke test of SFT
!python train/sft.py --data {D} --img-root /content/rendered --out {D}/runs/smoke --max-steps 10 --eval-n 5
```

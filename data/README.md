# Data

The repository ships **code and a company list, not the dataset**. The dataset is generated from public SEC filings by the scripts in this folder, and it is large (every table image plus its degraded copy), so it lives on Google Drive / a private Hugging Face dataset repo instead of git.

## Where the data comes from

| Item | Source | Licence / permission |
| --- | --- | --- |
| 10-K filings (inline XBRL HTML) | [SEC EDGAR](https://www.sec.gov/edgar) | Public domain. SEC fair-access rules apply: send a real `EDGAR_IDENTITY` and stay under 10 requests/s (the crawler throttles to 9). |
| Answer keys | The `ix:nonFraction` tags inside those same filings | Public |
| Company list | [`companies.csv`](companies.csv): 213 tickers with a sector group | Hand-picked |
| Phone photos (test set T3) | 30 printed test tables, photographed by the team | Own work |

No personal data and no non-public company data is used.

## What the pipeline produces

```text
crawl.py     raw/<cik>/<accession>/<doc>.htm, raw/manifest.jsonl
extract.py   tables.jsonl            one record per table with its XBRL facts (Contract 1, docs/contracts.md)
render.py    rendered/img/*.png      headless-Chromium screenshot of each table plus its heading
split.py     train/val/test.jsonl    split by company (CIK), stratified by sector group, seeded
augment.py   rendered/img_deg/*.png  scan / phone-photo degradation (deterministic per table)
t3_photos.py t3/, t3.jsonl           the real phone-photo test set
```

Reference run (December 2026): 627 filings from 210 companies, 9,883 tables and 260,348 labelled numbers before the label fixes, then split into 156 train, 12 val and 39 test companies. The test set holds 1,707 tables.

## Preprocessing rules that matter

- **Split by company, never by table.** One company's tables share layout and even numbers (this year's prior-year column is last year's current column), so a table-level split would leak answers.
- **Labels are what a reader sees.** The sign is taken from the displayed parentheses, the year from the column header, the row label from the first cell. A table is kept only if its year header and its unit line ("in millions") are visible in the crop.
- **Augmentation is seeded.** `augment.py` derives every degradation from `(table id, seed)`, so a rerun gives byte-identical images. Half of the training tables use a degraded copy; val and test tables all get one (test set T2).
- **Test data is touched once.** Ablation settings are scored on the validation set (`hpc/ablate.sbatch`); only the final systems are scored on test.

## Getting the data

**Rebuild it (about 2 hours, mostly rendering; CPU only):**

```bash
cp .env.example .env            # set EDGAR_IDENTITY, then: export $(grep -v '^#' .env | xargs)
pip install -e ".[data]" && playwright install --with-deps chromium
make data                       # crawl -> extract -> render -> split -> augment
```

The SEC blocks many cloud IPs, so crawl from a laptop or Colab. Step-by-step Colab cells are in [`docs/colab.md`](../docs/colab.md). Because the crawler takes whatever EDGAR serves today, a rebuild can differ slightly from the December 2026 run (amended filings, new filers). Pin results to the dataset snapshot below.

**Download the snapshot we trained and evaluated on:**

```bash
python data/hub.py pull --repo <hf-user>/finparse-data --dst $FINPARSE_HOME/data   # needs HF_TOKEN
```

`<hf-user>/finparse-data` is the private Hugging Face dataset repo the team pushed with `hub.py push`; ask a team member for access, or replace it with your own copy.

## Known limitations of the data

- Mostly large US filers and rendered HTML, so the training distribution is cleaner than real scans.
- XBRL tags are chosen by the filer and the extraction uses heuristics; a few labels are wrong.
- Only tagged numbers are gold. Untagged numbers in an image (percent-change columns, some subtotals) are ignored by the precision term (see `finparse/score.py`).

# Contracts

The data side (Harshaa) and the model side (Raj) meet at these two formats. Change them only together, and update `tests/test_score.py` in the same commit.

## Contract 1: dataset record

One JSON line per table image, in `data/<split>.jsonl`.

```json
{"id": "0000123456-25-000042_t07", "cik": "123456", "ticker": "ACME",
 "fiscal_year": 2025, "split": "test", "image": "img/0000123456-25-000042_t07.png",
 "image_degraded": "img_deg/0000123456-25-000042_t07.png", "table_scale": 3,
 "years": [2025, 2024, 2023], "n_rows": 24,
 "facts": [{"row": "Net revenue", "row_idx": 0, "year": 2025, "shown": 84210.0,
            "concept": "us-gaap:Revenues", "unit": "USD", "scale": 3},
           {"row": "Restructuring charges", "row_idx": 7, "year": 2025, "shown": -1204.0,
            "concept": "us-gaap:RestructuringCharges", "unit": "USD", "scale": 3}]}
```

| Field | Meaning |
| --- | --- |
| `split` | `train`, `val` or `test`. Split by company (`cik`), never by table. |
| `table_scale` | Power of 10 written in the image ("in thousands" = 3). The most common `scale` among USD facts. Must be 0, 3, 6 or 9. |
| `years` | Column years left to right, as the header shows them (header year wins over the XBRL period end when they differ by one). |
| `facts[].row` | Text of the first non-empty cell of the `<tr>`, as a reader sees it. Not the concept name. |
| `facts[].row_idx` | **Added Dec 4.** 0-based index of the visual row in the table. Keeps two rows that are both labelled "Total" apart when rendering SFT targets. Optional for the scorer, needed for `render_target`. |
| `facts[].shown` | The number as displayed, **sign from the HTML** (parentheses or leading minus mean negative), scale not applied. Not the XBRL sign: an expense shown as (1,204) is tagged positive in XBRL but `shown` is -1204. |
| `facts[].unit` | XBRL unit: `USD`, `USD/shares`, `shares`, `pure`. Only `USD` facts are scale-checked. |
| `facts[].scale` | The tag's `scale` attribute. |

Only tags that are visible inside the rendered table go into `facts` (no hidden `ix:header` values).

## Contract 2: model output

```text
UNITS: thousands
| Line item | 2025 | 2024 |
| Net revenue | 84210 | 79655 |
| Restructuring charges | -1204 | |
```

- First line `UNITS: <ones|thousands|millions|billions>`, once.
- A markdown table: first column is the row label as shown, one column per year headed by the 4-digit year.
- Values as shown, sign included (parentheses become a minus), no commas, no currency symbols, scale not applied. Empty cell when the table shows no number.
- Per-share amounts and share counts are written as shown.

The prompt that asks for this is `finparse.format.USER_PROMPT`; the gold string for SFT is `finparse.format.render_target(record)`. Every system (base models, frontier API, ours) gets the same prompt and is scored by the same `finparse.score.score`.

The parser normalises commas, parentheses, `$` and `%` so baselines are not punished for formatting habits, but logs each one in `violations`. The reward's 0.1 format term requires a UNITS line with a known word, a header with at least one year, and at least one data row.

## Scoring rules (frozen Sun Dec 6, 6 PM)

A predicted cell matches a gold fact when the row labels match (normalised rapidfuzz ratio of at least 0.85), the year matches, and the value is exactly equal after sign and scale (USD facts: `shown × 10^scale`; other units: shown value). Matching is one-to-one. Reward = 0.9 × fact F1 + 0.1 × format. Precision counts only predicted cells whose row and year exist in gold, so untagged numbers in the image are not penalised; see the module docstring of `finparse/score.py`.

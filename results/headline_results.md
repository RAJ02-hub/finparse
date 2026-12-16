# Headline results

Copied from the project README (the team's final evaluation). Regenerate the full tables with `make stats`; see `results.md` once you have run `make results`.

**Fact accuracy** is the share of SEC-tagged numbers recovered exactly (row, year, sign, scale and value). Brackets are 95% intervals from a bootstrap over companies. The rendered and degraded test sets hold 1,707 tables from 39 held-out companies; the phone-photo set has 30 tables.

| System | Rendered test | Degraded test | Real phone photos | Tables 100% correct (rendered) |
| --- | --- | --- | --- | --- |
| Qwen3-VL-4B, zero-shot | 72.1 [70.7, 73.4] | 72.5 | 64.1 | 20.0% |
| Qwen3-VL-8B, zero-shot | 91.9 [90.6, 93.1] | 90.3 | 78.5 | 66.9% |
| **FinParse 4B (SFT)** | **98.3 [97.6, 98.9]** | **98.2** | **81.9** | **85.7%** |
| FinParse 4B + GRPO | 98.4 [97.6, 99.1] | 98.2 | 82.1 | 85.8% |

**Serving** (vLLM 0.34, one A100 40GB, $3 per GPU-hour)

| Configuration | Pages / min | Median latency | $ / 1,000 pages |
| --- | --- | --- | --- |
| BF16, 1 request at a time | 27.6 | 1.72 s | 1.81 |
| FP8, 1 request at a time | 38.6 | 1.24 s | 1.29 |
| BF16, 16 concurrent | 315 | 2.29 s | 0.16 |
| FP8, 16 concurrent | 357 | 2.08 s | 0.14 |

**How to read these**

- Fine-tuning gains +26.2 points over the base model (95% CI [+24.9, +27.7]); GRPO's +0.11 has an interval that includes zero, so it is not distinguishable from SFT here.
- Phone-photo intervals are about ±11 points (30 tables); treat differences between systems there as suggestive.
- Each configuration was trained once (single seed).
- Frontier baseline (Gemini 3.5 Flash, 200-table subset + photos): see [frontier.md](frontier.md). LoRA-variant and hyperparameter ablations: see [ablations_val.md](ablations_val.md). Full test tables: [results.md](results.md).
- Not yet measured: OCR pipelines, hand-labelled documents without XBRL.

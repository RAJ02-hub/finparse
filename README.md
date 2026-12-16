# FinParse

**A 4B vision-language model that reads financial tables from images, and gets the numbers right: sign, units, year and row. It's trained on answer keys that SEC filings give away for free.**

On 1,707 tables from 39 companies it never saw in training, FinParse recovers **98.3%** of the reported numbers exactly. Its base model gets **72.1%**, and an untrained model twice its size gets **91.9%**. On the same rendered tables it is 4.6 points more accurate than the Gemini 3.5 Flash API, though Gemini is better on real phone photos. It serves at about **$0.14 per 1,000 pages** on one GPU, about 1/50 of the API's cost.

<p align="center">
  <a href="https://github.com/RAJ02-hub/finparse/actions/workflows/tests.yml"><img src="https://github.com/RAJ02-hub/finparse/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
</p>

<p align="center">
  <img src="docs/assets/example_table.png" width="720" alt="A rendered 10-K income statement table, the kind of image FinParse reads">
</p>

```text
UNITS: millions
| Line item                         | 2025    | 2024    | 2023    |
| Products                          | 307003  | 294866  | 298085  |
| Services                          | 109158  | 96169   | 85200   |
| Total net sales                   | 416161  | 391035  | 383285  |
| Other income/(expense), net       | -321    | 269     | -565    |
| ...                               |         |         |         |
```
<sub>The output format FinParse is trained to produce (excerpt). Parentheses become minus signs, the scale goes on the UNITS line, and every cell is checked against the company's XBRL filing.</sub>

---

## Why this exists

Every AI product that answers questions about financial documents has to turn tables into numbers first. That step fails in specific, costly ways:

| Mistake | Example | Why it matters |
| --- | --- | --- |
| Sign | `(1,204)` read as `1204` | A loss becomes a profit |
| Scale | "in thousands" ignored | The number is 1,000× off |
| Period | Value lands in the wrong year column | The trend is wrong |
| Row | Value lands on the neighbouring row | The wrong line item gets the number |

Standard table metrics (TEDS, edit distance) score structure and text similarity. A table can score 0.9 and still have a missing minus sign. Open models also lack training data, because labelling financial tables by hand is expensive.

## The key idea

Since 2019, US companies file their 10-Ks in **inline XBRL**: every number in the financial tables carries a machine-readable tag with its exact value, period, unit and scale.

```html
<ix:nonFraction name="us-gaap:Revenues" contextRef="FY2025" unitRef="usd" scale="6">416,161</ix:nonFraction>
```

So if you screenshot a table from a filing, you get the image **and an exact label for every number in it**, at no labelling cost. FinParse uses those labels twice:

1. as supervised fine-tuning targets, and
2. as a verifiable reward for reinforcement learning (GRPO), through the same scorer used for evaluation.

XBRL is only the training signal. The goal is to read tables in documents that don't have it, such as scans, photos, decks and private-company accounts.

## Research questions

| # | Question | Answer in this repo | Evidence |
| --- | --- | --- | --- |
| 1 | Can labels taken for free from SEC XBRL tags teach a 4B vision-language model to read financial tables exactly? | Yes: 72.1% to 98.3% fact accuracy on unseen companies | [Results](#results) |
| 2 | Does fine-tuning beat simply using a bigger model? | Yes, by +6.4 points over the zero-shot 8B on rendered tables; tied on real photos | [Results](#results) |
| 3 | Does reinforcement learning with the evaluation scorer as reward add anything after SFT? | Not measurably (+0.11, CI includes 0), because SFT had saturated the reward | [Results](#results) |
| 4 | Does training on synthetic scan noise transfer to real phone photos? | Slightly negative on synthetic noise, helpful on real photos, but only 30 photos | [Results](#results) |
| 5 | What does it cost to serve, and does FP8 hurt accuracy? | About $0.14 per 1,000 pages; FP8 accuracy change is −0.04 (CI [−0.20, +0.13]) | [Serving](#results) |

**Assumptions and scope.** XBRL tags are accurate enough to act as labels. Rendered 10-K tables stand in for real documents. Conclusions cover large US filers; scans from private companies, other languages and documents without a units line are untested.

## How it works

```mermaid
flowchart LR
    A[SEC EDGAR<br/>627 10-Ks, 210 companies] --> B[extract.py<br/>XBRL tags → labels]
    B --> C[render.py<br/>headless Chromium crops]
    C --> D[split.py<br/>split by company]
    D --> E[augment.py<br/>scan / photo noise]
    E --> F[sft.py<br/>QLoRA on Qwen3-VL-4B]
    F --> G[grpo.py<br/>reward = scorer]
    G --> H[merge.py → vLLM<br/>BF16 / FP8]
    H --> I[run_eval.py + stats.py<br/>bootstrap CIs]
    S((score.py<br/>metric = reward)) -.-> G
    S -.-> I
```

- **Labels as a reader sees them.** The sign comes from the displayed parentheses, not from XBRL's economic sign. The year comes from the column header, not from the reporting period. The row label is the text in the first cell. A table is kept only if its year header and its unit line ("in millions") are visible in the crop.
- **No leakage.** The split is by company (156 train, 12 val, 39 test), so no test company's tables are ever seen in training.
- **One scorer for everything.** A predicted cell is correct only if the row label matches (fuzzy similarity ≥ 0.85), the year matches, and the value is exactly right after sign and scale. Every miss is classified as `sign`, `scale`, `period`, `row`, `digit` or `missing`. The GRPO reward is `0.9 × F1 + 0.1 × format`, so the number we optimise is the number we report. F1 rather than recall means the model can't game the reward by printing every number twice.
- **Fits one GPU.** We fine-tune Qwen3-VL-4B with QLoRA: a 4-bit frozen base plus rank-16 LoRA adapters on the language layers, which is 33M trainable parameters (0.74%). Training ran on a single A100 40GB.

## Results

Fact accuracy is the share of SEC-tagged numbers recovered exactly. Brackets are 95% confidence intervals from a bootstrap over companies.

| System | Rendered test | Degraded test | Real phone photos | Tables 100% correct |
| --- | --- | --- | --- | --- |
| Qwen3-VL-4B, zero-shot | 72.1 [70.7, 73.4] | 72.5 | 64.1 | 20.0% |
| Qwen3-VL-8B, zero-shot | 91.9 [90.6, 93.1] | 90.3 | 78.5 | 66.9% |
| Gemini 3.5 Flash (API), zero-shot* | 93.0 [87.9, 97.0] | – | **90.8** | 88.5%* |
| **FinParse 4B (SFT)** | **98.3 [97.6, 98.9]** | **98.2** | **81.9** | **85.7%** |
| FinParse 4B + GRPO | 98.4 [97.6, 99.1] | 98.2 | 82.1 | 85.8% |
| FinParse 4B, 16-bit LoRA (ablation winner) | **98.8 [98.3, 99.2]** | **98.9** | 85.9 | **87.8%** |

The rendered and degraded test sets have 1,707 tables from 39 held-out companies. The phone-photo set has 30 printed test tables, photographed with a phone. \*Gemini was scored on a stratified 200-table subset of the rendered test set (every test company represented) plus all 30 photos; on those same 200 tables FinParse scores 97.6.

**What we found**

- **Fine-tuning works: +26.2 points** over the base model, CI [+24.9, +27.7]. The base model's most common failure, skipping rows, almost disappears (1,046 tables → 30), and sign errors go to zero.
- **Beats a frontier API on filings, loses on photos.** On the same 200 rendered tables FinParse is +4.6 points more accurate than Gemini 3.5 Flash (CI [+1.1, +9.1]); Gemini's main error is wrong units (44 scale errors per 1,000 facts vs 7). On real photos Gemini wins, 90.8 vs 81.9, because it makes no row errors there. Cost: about $7.7 vs $0.14 per 1,000 pages.
- **Training beats size.** The fine-tuned 4B beats the zero-shot 8B by +6.4 points on rendered tables and +7.9 on degraded ones. On real photos the two are tied.
- **RL needs headroom.** GRPO added +0.11 points, and the CI includes zero. SFT had already saturated the reward: in 60% of sampled groups all answers scored the same, so the update had no signal.
- **Test on the real thing.** Synthetic degradation suggested that training on degraded images slightly hurts (−0.56). On real photos it helps (+4.7, borderline with 30 tables).
- **On photos, values slide one row up.** 115 of 118 row errors on photos are shifts onto a neighbouring row that cascade down the column, because training never showed a tilted grid. FinParse still reads the labels and digits correctly.
- **FP8 is free.** Accuracy is unchanged (−0.04, CI [−0.20, +0.13]) and throughput rises 40% at batch size 1.

**LoRA variants and hyperparameters** (validation set, 406 tables; one change at a time from SFT; Δ = paired difference with 95% CI)

| Variant | Trainable params | Train time (A100) | Fact accuracy | Δ vs SFT |
| --- | --- | --- | --- | --- |
| SFT: QLoRA, rank 16, LR 2e-4 | 33.0M | 33 min | 95.0 | – |
| **16-bit LoRA** (no 4-bit base) | 33.0M | 30 min | **96.9** | **+1.86 [+0.03, +4.58]** |
| Rank 8 | 16.5M | 31 min | 95.0 | +0.01 [−1.35, +1.11] |
| Rank 64 | 132.1M | 33 min | 95.2 | +0.20 [−0.95, +1.88] |
| LR 1e-4 | 33.0M | 30 min | 95.3 | +0.25 [−0.85, +1.34] |
| LR 5e-4 | 33.0M | 30 min | 95.8 | +0.74 [−0.81, +2.56] |
| + vision-encoder LoRA | 39.3M | 38 min | 95.6 | +0.55 [−0.47, +1.82] |

Only removing QLoRA's 4-bit base helps. Scored once on the test sets, it beats the QLoRA model on all three: +0.51 rendered (CI [+0.01, +1.04]), +0.71 degraded (CI [+0.15, +1.45]) and +4.0 on phone photos (CI [+0.79, +7.88]). Rank, learning rate and vision adapters make no detectable difference. Run them with `hpc/ablate.sbatch`.

**Serving** (vLLM 0.34, one A100 40GB, $3/GPU-hour)

| Configuration | Pages / min | Median latency | $ / 1,000 pages |
| --- | --- | --- | --- |
| BF16, 1 request at a time | 27.6 | 1.72 s | 1.81 |
| FP8, 1 request at a time | 38.6 | 1.24 s | 1.29 |
| BF16, 16 concurrent | 315 | 2.29 s | 0.16 |
| FP8, 16 concurrent | 357 | 2.08 s | 0.14 |

## Quickstart

The scorer has one dependency; the `[dev]` extra adds what the tests need. Installs in seconds, no GPU:

```bash
git clone https://github.com/RAJ02-hub/finparse && cd finparse
pip install -e ".[dev]"
make test
```

```python
from finparse.score import score

s = score(model_output_text, record)   # record = one line of the dataset (see docs/contracts.md)
s.f1, s.reward, s.errors               # errors: Counter of sign / scale / period / row / digit / missing
```

A runnable example with a sample table is in [docs/tutorial.md](docs/tutorial.md). Copy `.env.example` to `.env` for the settings the pipeline, demo and baselines read (no secrets are committed).

Heavier stacks are optional extras. Install them into separate environments, because vLLM pins its own PyTorch:

```bash
pip install -e ".[data]"    # crawler, XBRL extraction, Playwright renderer
pip install -e ".[train]"   # Unsloth QLoRA SFT + GRPO
pip install -e ".[serve]"   # vLLM evaluation and serving
pip install -e ".[demo]"    # Gradio app + MCP server
```

## Reproducing the pipeline

| Stage | Command | Where it ran |
| --- | --- | --- |
| Crawl 10-Ks | `EDGAR_IDENTITY="Name email" python data/crawl.py` | Colab / laptop (SEC blocks many cloud IPs) |
| Extract labels | `python data/extract.py` | CPU |
| Render crops | `python data/render.py` | CPU, headless Chromium |
| Split + augment | `python data/split.py --records data/rendered/rendered.jsonl && python data/augment.py` | CPU |
| SFT | `sbatch hpc/sft.sbatch` (or `make sft`) | 1× A100 40GB, ~33 min |
| GRPO | `sbatch hpc/grpo.sbatch` (or `make grpo`) | 1× A100 40GB, ~4.6 h |
| Merge + evaluate + stats | `sbatch hpc/eval.sbatch` | 1× A100, vLLM |
| Serving benchmark | `sbatch hpc/bench.sbatch` | 1× A100, vLLM server |
| Phone-photo test set | `python data/t3_photos.py pick ...` then `ingest ...` | a printer and a phone |

Hyper-parameters, model versions, prompts and known reproduction limits are in [docs/reproducibility.md](docs/reproducibility.md); data details in [data/README.md](data/README.md). Step-by-step Colab cells are in [docs/colab.md](docs/colab.md). The HPC environment setup is in [hpc/setup.sh](hpc/setup.sh) and [hpc/setup_serve.sh](hpc/setup_serve.sh).

## Compute and cost

| Stage | Hardware | Time |
| --- | --- | --- |
| Crawl, extract, render | CPU (laptop or Colab) | about 2 h, mostly rendering |
| SFT | 1× A100 40GB | about 33 min |
| GRPO | 1× A100 40GB | about 4.6 h |
| Evaluation of one system on all test sets | 1× A100, vLLM | minutes (batched) |
| Serving | 1× A100 40GB | about $0.14 per 1,000 pages (FP8, 16 concurrent) |

Frontier-model baselines (`eval/frontier.py`) bill your own API account and are not needed to run anything else.

## Demo and MCP tool

- **`demo/app.py`** is a Gradio app that shows FinParse and the base model side by side on held-out tables. Every cell is coloured against the SEC filing: green means correct, red means wrong, grey means not in the filing's table. It runs offline straight after cloning, from `demo/sample_pack/`: 12 held-out test tables with both models' saved outputs, including 2 that FinParse gets wrong (`pip install -e ".[demo]" && python demo/app.py --cache demo/sample_pack`, no GPU needed; rebuild with `demo/make_cache.py`), or live against vLLM servers; if the server is down the page says so instead of crashing. Step-by-step instructions: [docs/tutorial.md](docs/tutorial.md).
- **`demo/mcp_server.py`** exposes FinParse to any MCP client (Claude Desktop, Claude Code, …) with two tools. `parse_table(image)` returns units and rows. `query_table(image, row, year)` returns one value with the scale applied and the cell it came from.

## Repository layout

```text
finparse/   format.py   prompt, gold-target renderer, output parser
            score.py    fact-level scorer: the evaluation metric and the GRPO reward
            vlm.py      chat formatting and HF generation helpers
data/       crawl.py -> extract.py -> render.py -> split.py -> augment.py, plus hub.py (HF transfer), t3_photos.py
            README.md   data sources, rules, how to rebuild or download
train/      sft.py (QLoRA SFT), grpo.py (GRPO), merge.py (LoRA -> BF16 for vLLM)
eval/       run_eval.py (vLLM), stats.py (bootstrap CIs, McNemar), bench.py (latency/throughput/cost),
            frontier.py (API baselines), gallery.py and row_errors.py (error analysis)
demo/       app.py (Gradio), mcp_server.py (MCP), core.py (shared logic), make_cache.py
hpc/        Slurm jobs and environment setup for NYU HPC
results/    result tables, benchmark and run configs that back this README
docs/       tutorial.md, architecture.md, reproducibility.md, contracts.md, colab.md,
            rubric-map.md (course grading map), ta-feedback.md
tests/      57 tests: scorer, parser, extractor, renderer, split, augmentation, statistics, demo smoke tests
.env.example   placeholder settings (never commit .env)
```

## Limitations

- Training and the main test sets are rendered 10-K HTML from large US filers. The real-world evidence is 30 phone photos, so those intervals are wide (about ±11 points).
- The frontier baseline is one API model (Gemini 3.5 Flash) on a 200-table subset. No OCR-pipeline or hand-labelled non-XBRL-document baselines yet.
- Ablations change one factor at a time on a small validation set (12 companies).
- One wrong `UNITS` word zeroes a whole table. That is harsh but correct for finance, and it exposed a data-filter bug: some crops didn't show "(in millions)" because the visibility check matched the word in a footnote.
- XBRL labels are filer-tagged, not perfect, and the extraction uses heuristics. Each training configuration was run with a single seed.

**Next steps:** perspective augmentation and deskewing for photos, a stricter unit-label filter, sum-check validation (totals must add up), and higher input resolution for the remaining digit misreads.

## Acknowledgements

Built as the final project for CSCI-GA 3033-091, *Introduction to LLM-based Generative AI Systems*, NYU Courant, Fall 2026. Compute from NYU HPC. It builds on [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [Unsloth](https://github.com/unslothai/unsloth), [TRL](https://github.com/huggingface/trl), [vLLM](https://github.com/vllm-project/vllm) and [edgartools](https://github.com/dgunning/edgartools). Data comes from public SEC EDGAR filings.

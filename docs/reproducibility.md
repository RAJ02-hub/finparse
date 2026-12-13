# Reproducibility record

Everything needed to rerun the reported experiments, and what cannot be reproduced exactly.

## Models

| Role | Identifier |
| --- | --- |
| Fine-tuning base (4-bit) | `unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit` |
| Zero-shot baseline (evaluated with vLLM) | `Qwen/Qwen3-VL-4B-Instruct` |
| Larger zero-shot reference | `Qwen/Qwen3-VL-8B-Instruct` |
| FinParse (SFT) | LoRA adapter from `train/sft.py`, merged to BF16 with `train/merge.py` |
| FinParse + GRPO | SFT adapter continued with `train/grpo.py`, merged the same way |

Library pins are in `pyproject.toml` (Unsloth 2026.12.3, vLLM 0.34.0, edgartools 6.5.0, rapidfuzz 3.14.7, pytest 9.1.1).

## Prompts

Defined once in `finparse/format.py` (`SYSTEM_PROMPT`, `USER_PROMPT`) and used unchanged by training, evaluation, the demo and the frontier baselines. Output contract: `docs/contracts.md`.

## Training settings

Defaults come from the argument parsers; the job scripts add the overrides shown. Each run writes its exact arguments to `<run>/config.json`.

| | SFT (`train/sft.py`, `hpc/sft.sbatch`) | GRPO (`train/grpo.py`, `hpc/grpo.sbatch`) |
| --- | --- | --- |
| Method | QLoRA, 4-bit NF4 base, LoRA on attention and MLP of the language model, vision tower frozen | Continues the SFT adapter, 4-bit base |
| LoRA | rank 16, alpha 16, dropout 0 | same adapter |
| Learning rate | 2e-4 | 5e-6, cosine schedule with warm-up, AdamW 8-bit |
| Batch | 4 per device × 4 accumulation steps (job script) | 4 prompts per step × 6 samples each, micro-batch 2 |
| Length | 1 epoch, max sequence about 3,072 tokens | 200 steps, up to 1,200 tables, 1,024 new tokens |
| Data | `train.jsonl`, 50% degraded copies | tables with 10–40 rows, degraded images only |
| Loss and reward | answer tokens only | `dr_grpo`, beta 0, reward 0.9 × fact F1 + 0.1 × format |
| Seed | 3407 | 3407 |
| Hardware | 1× A100 40GB, about 33 min | 1× A100 40GB, about 4.6 h |

## Evaluation settings

- Greedy decoding (`temperature=0`), `max_tokens=1024`, `max_model_len=4096`, one image per prompt, vLLM seed 0 (`eval/run_eval.py`).
- Test sets: T1 clean (1,707 tables, 39 companies), T2 degraded copies of the same tables, T3 30 phone photos.
- Metric: fact accuracy (exact value after sign and scale, row similarity ≥ 0.85, matching year), plus F1 and the share of tables with zero errors (`finparse/score.py`).
- Uncertainty: 95% percentile intervals from 1,000 bootstrap resamples **over companies** (seed 0); paired differences use the same resampling; per-fact McNemar exact test (`eval/stats.py`).
- Serving benchmark: `eval/bench.py`, 50 requests at concurrency 1 and 200 at concurrency 16, $3.00 per GPU-hour (`hpc/bench.sbatch`).

## Exact reproduction commands

See [`tutorial.md`](tutorial.md) (Level 4) or the table in the README. Results land in `runs/eval/`; `make results` copies the small files into `results/`.

## What may differ on a rerun

- **Single seed.** Each configuration was trained once, so differences below about one point (for example SFT versus SFT + GRPO) are within noise. The reported intervals reflect the test set's company sampling, not training variance.
- **Non-determinism.** GRPO sampling, vLLM batching and GPU kernels are not bit-exact across hardware or driver versions.
- **Data drift.** `crawl.py` pulls what EDGAR serves today. Use the dataset snapshot (`data/README.md`) for exact numbers.
- **Phone photos.** T3 depends on the team's printer and phone, and `make data` does not rebuild it. Recreate it with `data/t3_photos.py` or ask the team for the 30 photos. Its intervals are wide (about ±11 points).
- **Hardware and cost.** Throughput and dollar figures are for one A100 40GB at $3/hour and scale with the GPU and price.
- **API baselines.** `eval/frontier.py` calls hosted models whose behaviour changes over time; record model name and date when you run it.

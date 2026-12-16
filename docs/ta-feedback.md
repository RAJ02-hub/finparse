# Feedback and how we addressed it

The course asks teams to document the feedback they received and show how it was addressed.

## Feedback at the final presentation (Dec 11, 2026)

| # | Feedback | What we changed | Evidence |
| --- | --- | --- | --- |
| 1 | Compare against a frontier model | Added an API baseline: Gemini 3.5 Flash on a stratified 200-table subset of the rendered test set (all 39 companies) and all 30 phone photos, same prompt and scorer, paired with FinParse. FinParse +4.6 points on rendered tables (CI [+1.1, +9.1]); Gemini better on photos (90.8 vs 81.9). | `eval/frontier.py`, [`results/frontier.md`](../results/frontier.md), report Sec. 7.2 |
| 2 | Try LoRA methods other than QLoRA | 16-bit LoRA (no 4-bit base), rank 8 and 64, and LoRA on the vision encoder, each changing one setting, chosen on validation. 16-bit LoRA is the only variant that helps (+1.86, CI [+0.03, +4.58]). | `train/sft.py` flags `--no-4bit`, `--vision`, `--lora-r`; `hpc/ablate.sbatch`; [`results/ablations_val.md`](../results/ablations_val.md), report Sec. 7.3 |
| 3 | Explain the hyperparameter choices | Wrote down the reason for every setting and swept the learning rate (1e-4, 2e-4, 5e-4) and rank (8, 16, 64): no detectable effect, so the defaults were reasonable. | report Table 1 and Sec. 7.3; [`results/ablations_val.md`](../results/ablations_val.md) |

## Alignment with the final proposal (Oct 30, 2026)

Delivered as proposed: XBRL data engine, QLoRA SFT of Qwen3-VL-4B, GRPO with the XBRL-fact reward,
degraded-scan and real-photo transfer tests, vLLM/FP8 cost study, demo and MCP tool, bootstrap CIs, and
ablations (SFT vs SFT+GRPO, augmentation on/off, model size, quantization). Not done, with reasons, in the
report's Limitations section: TEDS-reward ablation, OCR-pipeline baselines (olmOCR-2, Docling), FinCriticalED,
8B fine-tuning, and the ~200-table hand-labelled non-XBRL set (we used 30 phone photos instead).

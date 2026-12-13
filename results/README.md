# Results

Small, reviewable result files that back the numbers in the main README. Large raw outputs (per-table model answers, checkpoints) stay out of git.

| File | What it is | Produced by |
| --- | --- | --- |
| [`headline_results.md`](headline_results.md) | The README result tables with provenance and caveats | copied from the team's final runs |
| `results.md` | Full table with bootstrap CIs and paired tests | `make stats` |
| `ablations_val.md` | Validation-set ablation table | `hpc/ablate.sbatch` |
| `bench.jsonl` | Serving latency, throughput, cost | `hpc/bench.sbatch` |
| `summaries/<system>/<set>_summary.json` | Per-system, per-set metrics and error counts per 1,000 facts | `eval/run_eval.py` |
| `configs/<run>/config.json` | Exact training arguments of each run | `train/sft.py`, `train/grpo.py` |
| `gallery/` | Error gallery: examples per dominant error type | `eval/gallery.py` |

Refresh after a run on the cluster:

```bash
make results            # copies the small files from runs/eval and runs/*/config.json into results/
```

Per-table outputs (`runs/eval/<system>/<set>.jsonl`) are what `eval/stats.py` reads; keep them on the cluster or in the Hugging Face dataset repo and re-run `make stats` to regenerate every interval.

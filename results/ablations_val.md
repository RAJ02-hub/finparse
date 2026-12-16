# LoRA-variant and hyperparameter ablations (validation set)

Each run changes one setting from SFT (QLoRA, rank 16, alpha = rank, LR 2e-4, language layers only),
with the same data, steps (463), batch (16) and seed. Trained, merged and scored by `hpc/ablate.sbatch`:

    sbatch --export=ALL,RUN=abl-lora16,FLAGS=--no-4bit hpc/ablate.sbatch
    sbatch --export=ALL,RUN=abl-r8,FLAGS=--lora-r=8 hpc/ablate.sbatch
    sbatch --export=ALL,RUN=abl-r64,FLAGS=--lora-r=64 hpc/ablate.sbatch
    sbatch --export=ALL,RUN=abl-lr1e4,FLAGS=--lr=1e-4 hpc/ablate.sbatch
    sbatch --export=ALL,RUN=abl-lr5e4,FLAGS=--lr=5e-4 hpc/ablate.sbatch
    sbatch --export=ALL,RUN=abl-vision,FLAGS=--vision hpc/ablate.sbatch

Selection is on validation only; the winner is scored once on the test sets.

## Results (95% CI: cluster bootstrap over companies)

| system | set | tables | fact accuracy | F1 | zero-error tables | trainable params | train time |
|---|---|---|---|---|---|---|---|
| sft1 | val | 406 | 95.0 [90.1, 98.2] | 0.954 | 79.1 [70.0, 86.4] | 33.0M | ~33 min |
| abl-lora16 | val | 406 | 96.9 [94.7, 98.6] | 0.975 | 82.0 [75.3, 88.0] | 33.0M | 30.3 min |
| abl-r8 | val | 406 | 95.0 [90.2, 98.7] | 0.951 | 80.8 [71.2, 88.4] | 16.5M | 31.3 min |
| abl-r64 | val | 406 | 95.2 [91.8, 98.1] | 0.957 | 80.0 [71.6, 87.2] | 132.1M | 32.6 min |
| abl-lr1e4 | val | 406 | 95.3 [91.0, 98.2] | 0.957 | 79.8 [70.7, 87.2] | 33.0M | 30.1 min |
| abl-lr5e4 | val | 406 | 95.8 [92.5, 98.2] | 0.966 | 82.5 [73.8, 89.3] | 33.0M | 30.3 min |
| abl-vision | val | 406 | 95.6 [91.9, 98.3] | 0.964 | 86.0 [78.0, 92.0] | 39.3M | 38.5 min |

## Paired comparisons with SFT (A minus B, fact accuracy, points)

| A vs B | set | delta | 95% CI | facts only A right | only B right | McNemar p |
|---|---|---|---|---|---|---|
| abl-lora16 vs sft1 | val | +1.86 | [+0.03, +4.58] | 254 | 44 | 4.6e-37 |
| abl-r8 vs sft1 | val | +0.01 | [-1.35, +1.11] | 95 | 94 | 1 |
| abl-r64 vs sft1 | val | +0.20 | [-0.95, +1.88] | 104 | 81 | 0.11 |
| abl-lr1e4 vs sft1 | val | +0.25 | [-0.85, +1.34] | 94 | 66 | 0.032 |
| abl-lr5e4 vs sft1 | val | +0.74 | [-0.81, +2.56] | 187 | 104 | 1.3e-06 |
| abl-vision vs sft1 | val | +0.55 | [-0.47, +1.82] | 175 | 113 | 0.00031 |

## Validation winner on the test sets (scored once)

| system | set | tables | fact accuracy | F1 | zero-error tables |
|---|---|---|---|---|---|
| sft | test | 1707 | 98.3 [97.6, 98.9] | 0.985 | 85.7 [82.8, 88.5] |
| abl-lora16 | test | 1707 | 98.8 [98.3, 99.2] | 0.990 | 87.8 [85.3, 89.9] |
| sft | test_deg | 1707 | 98.2 [97.3, 99.0] | 0.983 | 85.9 [83.4, 88.4] |
| abl-lora16 | test_deg | 1707 | 98.9 [98.5, 99.2] | 0.990 | 86.4 [84.2, 88.7] |
| sft | t3 | 30 | 81.9 [69.6, 92.1] | 0.827 | 53.3 [36.7, 70.0] |
| abl-lora16 | t3 | 30 | 85.9 [74.8, 94.8] | 0.869 | 53.3 [36.7, 70.0] |

| A vs B | set | delta | 95% CI | facts only A right | only B right | McNemar p |
|---|---|---|---|---|---|---|
| abl-lora16 vs sft | test | +0.51 | [+0.01, +1.04] | 354 | 130 | 5.2e-25 |
| abl-lora16 vs sft | test_deg | +0.71 | [+0.15, +1.45] | 367 | 53 | 7.1e-59 |
| abl-lora16 vs sft | t3 | +4.03 | [+0.79, +7.88] | 42 | 7 | 3.6e-07 |

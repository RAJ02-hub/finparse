# Test-set results (all systems)

Produced by `hpc/eval.sbatch` (vLLM, greedy decoding) and `eval/stats.py`. test = 1,707 rendered tables,
test_deg = the same tables with synthetic scan/photo degradation, t3 = 30 printed and phone-photographed tables;
all from 39 companies held out from training.

## Results (95% CI: cluster bootstrap over companies)

| system | set | tables | fact accuracy | F1 | zero-error tables |
|---|---|---|---|---|---|
| base | test | 1707 | 72.1 [70.7, 73.4] | 0.813 | 20.0 [17.1, 22.6] |
| base8b | test | 1707 | 91.9 [90.6, 93.1] | 0.951 | 66.9 [62.8, 71.0] |
| sft | test | 1707 | 98.3 [97.6, 98.9] | 0.985 | 85.7 [82.8, 88.5] |
| sftclean | test | 1707 | 98.7 [98.1, 99.1] | 0.987 | 86.9 [84.5, 89.3] |
| sft_fp8 | test | 1707 | 98.3 [97.6, 98.9] | 0.985 | 84.9 [82.2, 87.6] |
| grpo | test | 1707 | 98.4 [97.6, 99.1] | 0.985 | 85.8 [83.0, 88.7] |
| grpo_fp8 | test | 1707 | 98.3 [97.7, 99.0] | 0.985 | 85.7 [83.1, 88.2] |
| base | test_deg | 1707 | 72.5 [71.2, 73.8] | 0.820 | 24.1 [21.4, 26.8] |
| base8b | test_deg | 1707 | 90.3 [89.0, 91.6] | 0.941 | 68.5 [65.0, 72.1] |
| sft | test_deg | 1707 | 98.2 [97.3, 99.0] | 0.983 | 85.9 [83.4, 88.4] |
| sftclean | test_deg | 1707 | 98.8 [98.3, 99.1] | 0.988 | 85.9 [83.4, 88.4] |
| grpo | test_deg | 1707 | 98.2 [97.2, 99.0] | 0.983 | 86.1 [83.4, 88.6] |
| base | t3 | 30 | 64.1 [55.0, 73.4] | 0.709 | 20.0 [6.7, 33.3] |
| base8b | t3 | 30 | 78.5 [68.0, 87.5] | 0.840 | 46.7 [26.7, 66.7] |
| sft | t3 | 30 | 81.9 [69.6, 92.1] | 0.827 | 53.3 [36.7, 70.0] |
| sftclean | t3 | 30 | 77.2 [64.0, 86.8] | 0.784 | 43.3 [26.7, 60.0] |
| grpo | t3 | 30 | 82.1 [70.3, 92.0] | 0.830 | 50.0 [33.3, 66.7] |

## Paired comparisons (A minus B, fact accuracy, points)

| A vs B | set | delta | 95% CI | facts only A right | only B right | McNemar p |
|---|---|---|---|---|---|---|
| grpo vs sft | test | +0.11 | [-0.08, +0.30] | 92 | 45 | 7.3e-05 |
| grpo vs sft | test_deg | +0.01 | [-0.10, +0.10] | 35 | 32 | 0.81 |
| grpo vs sft | t3 | +0.23 | [-0.36, +1.13] | 3 | 1 | 0.62 |
| sft vs base | test | +26.21 | [+24.90, +27.68] | 12011 | 386 | < 1e-300 |
| sft vs base | test_deg | +25.69 | [+24.19, +27.33] | 11861 | 468 | < 1e-300 |
| sft vs base | t3 | +17.86 | [+2.91, +29.88] | 229 | 74 | 1.4e-19 |
| grpo vs base | test | +26.31 | [+24.92, +27.81] | 12003 | 331 | < 1e-300 |
| grpo vs base | test_deg | +25.69 | [+24.16, +27.38] | 11848 | 452 | < 1e-300 |
| grpo vs base | t3 | +18.09 | [+2.90, +30.24] | 229 | 72 | 3.2e-20 |
| sft vs base8b | test | +6.42 | [+5.17, +7.70] | 3411 | 563 | < 1e-300 |
| sft vs base8b | test_deg | +7.89 | [+6.59, +9.24] | 4103 | 602 | < 1e-300 |
| sft vs base8b | t3 | +3.46 | [-8.71, +13.38] | 113 | 83 | 0.038 |
| sft vs sftclean | test | -0.35 | [-0.73, +0.01] | 178 | 333 | 6.7e-12 |
| sft vs sftclean | test_deg | -0.56 | [-1.26, -0.06] | 108 | 358 | 2.4e-32 |
| sft vs sftclean | t3 | +4.72 | [+0.00, +11.32] | 51 | 10 | 9.6e-08 |
| sft_fp8 vs sft | test | -0.04 | [-0.20, +0.13] | 93 | 110 | 0.26 |
| grpo_fp8 vs grpo | test | -0.07 | [-0.28, +0.15] | 86 | 115 | 0.048 |

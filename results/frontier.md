# Frontier-model baseline (Gemini 3.5 Flash)

Produced by `eval/frontier.py --provider gemini --model gemini-3.5-flash --name gemini --sets test,t3`
and `eval/stats.py --systems base,base8b,sft,gemini --sets test,t3 --compare sft:gemini,base8b:gemini`.
Same image bytes, system prompt, user prompt and scorer as every other system. The rendered test
set is a stratified 200-table subset (round-robin over all 39 test companies, seed 0); photos are all 30.
API cost: $1.76 for 230 pages (about $7.7 per 1,000 pages), billed Dec 15, 2026.

## Results (95% CI: cluster bootstrap over companies)

| system | set | tables | fact accuracy | F1 | zero-error tables |
|---|---|---|---|---|---|
| base | test | 1707 | 72.1 [70.7, 73.4] | 0.813 | 20.0 [17.1, 22.6] |
| base8b | test | 1707 | 91.9 [90.6, 93.1] | 0.951 | 66.9 [62.8, 71.0] |
| sft | test | 1707 | 98.3 [97.6, 98.9] | 0.985 | 85.7 [82.8, 88.5] |
| gemini | test | 200 | 93.0 [87.9, 97.0] | 0.941 | 88.5 [82.4, 94.1] |
| base | t3 | 30 | 64.1 [55.0, 73.4] | 0.709 | 20.0 [6.7, 33.3] |
| base8b | t3 | 30 | 78.5 [68.0, 87.5] | 0.840 | 46.7 [26.7, 66.7] |
| sft | t3 | 30 | 81.9 [69.6, 92.1] | 0.827 | 53.3 [36.7, 70.0] |
| gemini | t3 | 30 | 90.8 [79.1, 100.0] | 0.924 | 90.0 [80.0, 100.0] |

## Paired comparisons on the same tables (A minus B, fact accuracy, points)

| A vs B | set | delta | 95% CI | facts only A right | only B right | McNemar p |
|---|---|---|---|---|---|---|
| sft vs gemini | test | +4.61 | [+1.12, +9.14] | 315 | 50 | 4e-48 |
| sft vs gemini | t3 | -8.87 | [-24.94, +6.25] | 67 | 144 | 1.2e-07 |
| base8b vs gemini | test | -2.46 | [-6.67, +2.86] | 318 | 459 | 4.8e-07 |
| base8b vs gemini | t3 | -12.33 | [-26.74, +3.91] | 74 | 181 | 1.6e-11 |

## Errors per 1,000 gold facts

| system | set | sign | scale | period | row | digit | missing | hallucinated |
|---|---|---|---|---|---|---|---|---|
| base | test | 1.7 | 2.2 | 18.9 | 28.0 | 13.1 | 215.1 | 52.1 |
| base8b | test | 3.1 | 2.2 | 5.2 | 3.7 | 4.0 | 63.0 | 13.3 |
| gemini | test (200) | 0.0 | 43.9 | 0.0 | 8.4 | 0.0 | 17.8 | 45.6 |
| sft | test | 0.0 | 7.0 | 0.9 | 1.4 | 4.5 | 3.1 | 13.3 |
| grpo | test | 0.0 | 7.6 | 0.8 | 1.2 | 4.8 | 1.5 | 14.1 |
| sftclean | test | 0.0 | 4.6 | 1.5 | 1.1 | 4.3 | 1.8 | 11.7 |
| base | t3 | 13.8 | 11.5 | 15.0 | 78.3 | 28.8 | 212.0 | 167.1 |
| base8b | t3 | 0.0 | 0.0 | 8.1 | 66.8 | 13.8 | 126.7 | 82.9 |
| gemini | t3 | 0.0 | 57.6 | 0.0 | 0.0 | 0.0 | 34.6 | 57.6 |
| sft | t3 | 0.0 | 11.5 | 1.2 | 135.9 | 32.3 | 0.0 | 161.3 |

Gemini returned an empty answer for 2 of the 200 rendered tables; they are scored as wrong.

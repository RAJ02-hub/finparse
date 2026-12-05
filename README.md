# FinParse

A 4B vision-language model that reads a photo or scan of a financial table and returns every number with the right sign, scale, year and row, trained on answer keys that SEC XBRL filings give away for free.

CSCI-GA 3033-091 (NYU Courant, Fall 2026) final project. Results, demo GIF and model links land here after Dec 9.

## Quickstart (scorer)

```bash
pip install -e ".[dev]"
make test
```

```python
from finparse.score import score
s = score(model_output_text, record)   # record = one line of the dataset (docs/contracts.md)
s.f1, s.reward, s.errors               # errors: sign / scale / period / row / digit / missing
```

## Layout

```text
data/      crawl, extract XBRL labels, render, augment, split      (Harshaa)
finparse/  format.py: output contract + parser; score.py: metric = GRPO reward
train/     sft.py, grpo.py, configs/                                (Raj)
eval/      run_eval.py, baselines/, bootstrap.py, make_tables.py
serve/     launch_vllm.sh, bench.py                                 (Raj)
app/       Gradio demo, MCP server                                  (Harshaa)
tests/     scorer unit tests
results/   predictions/, tables/, figures/  (every table regenerates from predictions)
```

The contracts between the data side and the model side are in [docs/contracts.md](docs/contracts.md).

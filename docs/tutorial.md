# Step-by-step tutorial

Four levels, from "does it install" to "reproduce the paper". Each level needs more hardware than the one before; stop at the level you need.

| Level | What you do | Needs | Time |
| --- | --- | --- | --- |
| 1 | Install, run the tests, score an answer | any laptop | 2 min |
| 2 | Run the demo app and the MCP tool | a vLLM server with the model, or an example pack | 10 min |
| 3 | Rebuild the dataset | laptop or Colab, internet | about 2 h |
| 4 | Train, evaluate, benchmark | 1× A100 40GB (we used NYU HPC) | about 6 h |

## Level 1: install, test, score (no GPU)

```bash
git clone https://github.com/RAJ02-hub/finparse && cd finparse
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make test                      # 57 tests, a few seconds
```

Score a model answer against a gold record. The two files are the README's example table, kept as test fixtures:

```python
import json
from finparse.score import score

record = json.load(open("tests/fixtures/sample_record.json"))
answer = open("tests/fixtures/sample_output.txt").read()

s = score(answer, record)
print(s.f1, s.reward, dict(s.errors), s.zero_error)        # 1.0 1.0 {} True

s = score(answer.replace("-321", "321"), record)           # drop one minus sign
print(round(s.f1, 3), dict(s.errors), s.zero_error)        # 0.917 {'sign': 1} False

s = score(answer.replace("millions", "thousands"), record) # wrong UNITS word
print(round(s.f1, 3), dict(s.errors))                      # 0.0 {'scale': 12}
```

A wrong `UNITS` word zeroes every dollar value in the table (12 `scale` errors). This is intentional: in finance a 1,000× error is a wrong answer.

## Level 2: demo app and MCP tool

You need a vLLM server running the merged model (Level 4 produces it), plus optionally a second server running the base model for the side-by-side view.

```bash
pip install -e ".[demo]"
cp .env.example .env           # set FINPARSE_URL and FINPARSE_MODEL

# live: upload any table screenshot or photo
python demo/app.py --ours-url $FINPARSE_URL --ours-model $FINPARSE_MODEL \
                   --base-url http://localhost:8001/v1 --base-model Qwen/Qwen3-VL-4B-Instruct

# offline, works right after cloning (no GPU, no server): 12 real held-out test tables
# with the base model's and FinParse's saved outputs, including 2 tables FinParse gets wrong
python demo/app.py --cache demo/sample_pack

# rebuild that pack from your own evaluation runs
python demo/make_cache.py --data $D --img-root $D/rendered --runs runs/eval --ours grpo --out demo_cache
python demo/app.py --cache demo_cache
```

Open <http://localhost:7860>. Green cells match the value the company filed with the SEC, red cells are wrong, grey cells are not in the filing's table.

MCP server for Claude Desktop or Claude Code (`parse_table`, `query_table`): see the config snippet at the top of [`demo/mcp_server.py`](../demo/mcp_server.py).

Troubleshooting:

| Symptom | Likely fix |
| --- | --- |
| `Connection refused` on "Parse" | The vLLM server is not up yet. Check `curl $FINPARSE_URL/models`. |
| Page shows `FileNotFoundError` for an image | Pass `--cache` the folder produced by `make_cache.py`, not its parent. |
| Empty "Test-set examples" tab | Start the app without `--cache`, or build the pack first. |
| Server out of memory | Start vLLM with `--max-model-len 4096 --limit-mm-per-prompt '{"image":1}'`. |

## Level 3: rebuild the dataset

See [`data/README.md`](../data/README.md) for sources, rules and the download option.

```bash
pip install -e ".[data]" && playwright install --with-deps chromium
export EDGAR_IDENTITY="Your Name you@example.com"
make crawl-sample              # 5 companies, a quick check
make data                      # full pipeline
```

## Level 4: train, evaluate, benchmark

```bash
# training environment                         # serving environment (separate: vLLM pins its own torch)
pip install -e ".[train]"                      pip install -e ".[serve,eval]"

make sft                       # QLoRA SFT, ~33 min on an A100 40GB
make grpo                      # optional GRPO, ~4.6 h
make merge                     # LoRA -> BF16 weights for vLLM
make eval                      # score test sets (add base and 8B for the baselines)
make stats                     # results table with bootstrap CIs and paired tests
make results                   # copy the small result files into results/
```

On NYU HPC use the Slurm jobs instead (`hpc/setup.sh` once, then `sbatch hpc/sft.sbatch`, `hpc/grpo.sbatch`, `hpc/eval.sbatch`, `hpc/bench.sbatch`). Run a smoke test first: add `--max-steps 10 --eval-n 10` through `EXTRA=...`.

Expected costs: SFT and GRPO each fit one A100 40GB; the serving benchmark prices the GPU at $3/hour (override with `PRICE=`). No API keys are needed except for the optional frontier baselines (`eval/frontier.py`, which bills your provider account).

Error analysis after evaluation:

```bash
python eval/gallery.py --data $D --img-root $D/rendered --runs runs/eval --systems base,sft --out gallery
python eval/row_errors.py --help
```

## Common problems

| Symptom | Cause and fix |
| --- | --- |
| `ResolutionImpossible` installing `[train]` | Install only the pinned Unsloth; it caps `trl` and `transformers` itself. Do not pin them. |
| Training says CUDA is not available | The driver is older than PyTorch's CUDA build. The job scripts fail fast on this check. |
| `crawl.py` returns 403 | The SEC blocks many cloud IPs or your `EDGAR_IDENTITY` is missing. Run from a laptop or Colab. |
| GRPO reward does not move | Most groups have identical scores (no signal). Use longer, degraded tables (the default pool). |
| Installing `[train]` and `[serve]` together fails | Use two environments. |

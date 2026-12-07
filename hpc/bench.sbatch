#!/bin/bash
# Serving benchmark: start a vLLM OpenAI-compatible server, fire 200 test tables at it,
# measure p50/p95 latency and pages/min at concurrency 1 (one user) and 16 (busy service),
# for BF16 and FP8. Results append to runs/eval/bench.jsonl.
#   cd ~/finparse-work/finparse && sbatch hpc/bench.sbatch            (RUN=grpo1 or sft1, default sft1)
#SBATCH --job-name=finparse-bench
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=01:30:00
#SBATCH --output=logs/bench-%j.out
set -euo pipefail
export PYTHONUNBUFFERED=1
BASE=${FINPARSE_HOME:-$HOME/finparse-work}
DATA=${DATA:-$BASE/data}
RUN=${RUN:-sft1}
M=$BASE/runs/$RUN/merged
# A100 on-demand cloud price used for "cost per 1,000 pages"; override with PRICE=...
PRICE=${PRICE:-3.00}
cd "$BASE/finparse"
source "$BASE/env-serve/bin/activate"
for Q in none fp8; do
  QARG=$([ "$Q" = fp8 ] && echo "--quantization fp8" || true)
  vllm serve "$M" --port 8000 --max-model-len 4096 --limit-mm-per-prompt '{"image":1}' $QARG > "logs/vllm-$SLURM_JOB_ID-$Q.log" 2>&1 &
  PID=$!
  for i in $(seq 1 120); do curl -sf localhost:8000/health >/dev/null && break; sleep 5; done
  for C in 1 16; do
    N=$([ "$C" = 1 ] && echo 50 || echo 200)
    python eval/bench.py --model "$M" --label "$RUN-$Q-c$C" --data "$DATA" --img-root "$DATA/rendered" \
        --n $N --concurrency $C --gpu-dollars-per-hour $PRICE --out "$BASE/runs/eval/bench.jsonl"
  done
  kill $PID; wait $PID 2>/dev/null || true
  sleep 5
done
echo "results in $BASE/runs/eval/bench.jsonl"

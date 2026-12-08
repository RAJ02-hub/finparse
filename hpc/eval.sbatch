#!/bin/bash
# Merge adapters, then evaluate every system on the test sets with vLLM, then stats.
#   cd ~/finparse-work/finparse && sbatch hpc/eval.sbatch
#   options: SYSTEMS="base sft grpo" (which to evaluate), SETS="test test_deg t3", LIMIT=50 (quick check)
#   (separate with SPACES: sbatch --export splits its own list on commas)
#SBATCH --job-name=finparse-eval
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=logs/eval-%j.out
set -euo pipefail
export PYTHONUNBUFFERED=1
BASE=${FINPARSE_HOME:-$HOME/finparse-work}
DATA=${DATA:-$BASE/data}
SYSTEMS=${SYSTEMS:-"base sft grpo"}
SETS=$(echo ${SETS:-test test_deg t3} | tr ' ' ',')
LIM=${LIMIT:+--limit $LIMIT}
OUT=$BASE/runs/eval
cd "$BASE/finparse"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

# 1) merge adapters (training env), skipped if already merged
source "$BASE/env/bin/activate"
declare -A RUN=([sft]=sft1 [grpo]=grpo1 [sftclean]=sft-clean)
for s in sft grpo sftclean; do
  if [[ " $SYSTEMS " == *" $s "* ]] && [ ! -f "$BASE/runs/${RUN[$s]}/merged/config.json" ]; then
    python train/merge.py --adapter "$BASE/runs/${RUN[$s]}/adapter" --out "$BASE/runs/${RUN[$s]}/merged"
  fi
done
deactivate

# 2) evaluate (vLLM env)
source "$BASE/env-serve/bin/activate"
for s in $SYSTEMS; do
  case $s in
    base)   M=Qwen/Qwen3-VL-4B-Instruct ;;
    base8b) M=Qwen/Qwen3-VL-8B-Instruct ;;   # zero-shot size reference
    *)    M=$BASE/runs/${RUN[$s]}/merged ;;
  esac
  python eval/run_eval.py --model "$M" --name "$s" --data "$DATA" --img-root "$DATA/rendered" \
      --out "$OUT" --sets "$SETS" $LIM
done
# FP8 ablation on the best fine-tuned model (weights quantized to FP8 at load time)
BEST=$([[ " $SYSTEMS " == *" grpo "* ]] && echo grpo || echo sft)
if [[ " $SYSTEMS " == *" $BEST "* ]] && [ ! -f "$OUT/${BEST}_fp8/test_summary.json" ]; then
  python eval/run_eval.py --model "$BASE/runs/${RUN[$BEST]}/merged" --name "${BEST}_fp8" --quantization fp8 \
      --data "$DATA" --img-root "$DATA/rendered" --out "$OUT" --sets test $LIM
fi

# 3) statistics over every system evaluated so far (also earlier jobs)
ALL=$(for s in base base8b sft sftclean sft_fp8 grpo grpo_fp8; do if [ -d "$OUT/$s" ]; then printf "%s," $s; fi; done)
python eval/stats.py --runs "$OUT" --systems "${ALL%,}" --sets test,test_deg,t3 \
    --compare "grpo:sft,sft:base,grpo:base,sft:base8b,sft:sftclean,sft_fp8:sft,grpo_fp8:grpo" --out "$OUT/results.md"

#!/bin/bash
# One ablation run: train an SFT variant, merge it, score it on the VALIDATION set with vLLM.
# We pick the best setting on validation only; the test sets are touched once, by the winner,
# so the reported test numbers are not tuned to the test set.
#
#   sbatch --export=ALL,RUN=abl-lora16,FLAGS="--no-4bit" hpc/ablate.sbatch
#   sbatch --export=ALL,RUN=sft1 hpc/ablate.sbatch          # baseline: adapter exists, so only merge + score
#
# FLAGS are passed to train/sft.py: --no-4bit, --vision, --lora-r N, --lora-alpha N, --lr X
#SBATCH --job-name=finparse-abl
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --output=logs/abl-%j.out
set -euo pipefail
export PYTHONUNBUFFERED=1
BASE=${FINPARSE_HOME:-$HOME/finparse-work}
DATA=${DATA:-$BASE/data}
RUN=${RUN:?set RUN, e.g. RUN=abl-r64}
FLAGS=${FLAGS:-}
cd "$BASE/finparse"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

source "$BASE/env/bin/activate"
python -c "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)"
# 1) train (skipped if this run already has an adapter); same data, steps and seed as sft1
if [ ! -f "$BASE/runs/$RUN/adapter/adapter_config.json" ]; then
  python train/sft.py --data "$DATA" --img-root "$DATA/rendered" --out "$BASE/runs/$RUN" \
      --batch 4 --grad-accum 4 --eval-n 0 $FLAGS
fi
# 2) merge LoRA into 16-bit weights for vLLM
if [ ! -f "$BASE/runs/$RUN/merged/config.json" ]; then
  python train/merge.py --adapter "$BASE/runs/$RUN/adapter" --out "$BASE/runs/$RUN/merged"
fi
deactivate

# 3) score on the full validation set
source "$BASE/env-serve/bin/activate"
python eval/run_eval.py --model "$BASE/runs/$RUN/merged" --name "$RUN" --data "$DATA" \
    --img-root "$DATA/rendered" --out "$BASE/runs/eval" --sets val

# 4) validation table over every run scored so far (all compared with the sft1 baseline)
ALL=$(for d in "$BASE"/runs/eval/*/; do n=$(basename "$d"); if [ -f "$d/val_summary.json" ]; then printf "%s," "$n"; fi; done)
CMP=$(for n in ${ALL//,/ }; do if [ "$n" != sft1 ]; then printf "%s:sft1," "$n"; fi; done)
python eval/stats.py --runs "$BASE/runs/eval" --systems "${ALL%,}" --sets val \
    ${CMP:+--compare "${CMP%,}"} --out "$BASE/runs/eval/ablations_val.md"
echo "validation table: $BASE/runs/eval/ablations_val.md"

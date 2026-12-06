#!/bin/bash
# GRPO on top of the SFT adapter, one A100 40GB. Submit from a Jupyter terminal:
#   cd ~/finparse-work/finparse && sbatch hpc/grpo.sbatch
#   smoke test first:  sbatch --time=01:00:00 --export=ALL,RUN=grpo-smoke,EXTRA="--max-steps 10 --eval-n 10" hpc/grpo.sbatch
# Watch:  squeue -u $USER      tail -f logs/grpo-<jobid>.out
#SBATCH --job-name=finparse-grpo
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=logs/grpo-%j.out
set -euo pipefail
export PYTHONUNBUFFERED=1   # write log lines immediately, not in big buffered chunks
BASE=${FINPARSE_HOME:-$HOME/finparse-work}
RUN=${RUN:-grpo1}
SFT=${SFT:-sft1}
DATA=${DATA:-$BASE/data}
source "$BASE/env/bin/activate"
cd "$BASE/finparse"
nvidia-smi
python -c "import torch; ok = torch.cuda.is_available(); print('GPU visible:', ok); raise SystemExit(0 if ok else 1)"
python train/grpo.py --data "$DATA" --img-root "$DATA/rendered" --sft-adapter "$BASE/runs/$SFT/adapter" \
    --out "$BASE/runs/$RUN" ${EXTRA:-}

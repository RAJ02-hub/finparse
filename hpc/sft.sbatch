#!/bin/bash
# Full SFT run on one A100 40GB. Submit from a Jupyter terminal:
#   cd ~/finparse-work/finparse && sbatch hpc/sft.sbatch            (optionally: sbatch --export=ALL,RUN=sft2,EXTRA="--clean-only" hpc/sft.sbatch)
# Watch:  squeue -u $USER      tail -f logs/sft-<jobid>.out
#SBATCH --job-name=finparse-sft
#SBATCH --account=csci_ga_3033_91-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=logs/sft-%j.out
set -euo pipefail
BASE=${FINPARSE_HOME:-$HOME/finparse-work}
RUN=${RUN:-sft1}
DATA=${DATA:-$BASE/data}
source "$BASE/env/bin/activate"
cd "$BASE/finparse"
mkdir -p logs
nvidia-smi
python train/sft.py --data "$DATA" --img-root "$DATA/rendered" --out "$BASE/runs/$RUN" \
    --batch 4 --grad-accum 4 --eval-n 100 ${EXTRA:-}

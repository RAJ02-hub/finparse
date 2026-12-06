#!/bin/bash
# One-time setup on NYU HPC Cloud Bursting (run in a Jupyter terminal on a CPU node).
# Creates a Python virtual environment with the training stack and clones the repo.
#   bash hpc/setup.sh
set -euo pipefail
BASE=${FINPARSE_HOME:-$HOME/finparse-work}
mkdir -p "$BASE" && cd "$BASE"
[ -d finparse ] || git clone https://github.com/RAJ02-hub/finparse
python3 -m venv "$BASE/env"
source "$BASE/env/bin/activate"
pip install -U pip
pip install -e "finparse[dev]" unsloth==2026.12.3 trl==1.19.0 huggingface_hub pillow numpy
python -c "import torch, sys; print('python', sys.version.split()[0], 'torch', torch.__version__)"
echo "done. activate later with: source $BASE/env/bin/activate"

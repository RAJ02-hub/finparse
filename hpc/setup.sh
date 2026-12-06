#!/bin/bash
# One-time setup on NYU HPC Cloud Bursting (run in a Jupyter terminal on a CPU node).
#   bash hpc/setup.sh
# The cluster's system Python is 3.9, too old for Unsloth/transformers. So we use `uv`
# (a fast pip replacement, installed into ~/.local without admin rights), which downloads
# its own Python 3.12 and builds the virtual environment with it.
set -euo pipefail
BASE=${FINPARSE_HOME:-$HOME/finparse-work}
mkdir -p "$BASE" && cd "$BASE"
[ -d finparse ] || git clone https://github.com/RAJ02-hub/finparse
python3 -m pip install --user -q -U uv
export PATH="$HOME/.local/bin:$PATH"
rm -rf "$BASE/env"                       # drop any old Python 3.9 env from a previous attempt
uv venv --python 3.12 "$BASE/env"
source "$BASE/env/bin/activate"
uv pip install -e "finparse[dev]" unsloth==2026.12.3 huggingface_hub pillow numpy
python -c "import torch, sys; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda build', torch.version.cuda)"
echo "done. activate later with: source $BASE/env/bin/activate"

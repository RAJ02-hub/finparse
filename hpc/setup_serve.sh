#!/bin/bash
# One-time: a SECOND environment for vLLM (serving + fast evaluation).
# vLLM pins its own PyTorch version, different from Unsloth's, so the two stacks
# live in separate environments: env/ (training) and env-serve/ (vLLM).
#   bash hpc/setup_serve.sh
set -euo pipefail
BASE=${FINPARSE_HOME:-$HOME/finparse-work}
export PATH="$HOME/.local/bin:$PATH"
cd "$BASE"
rm -rf "$BASE/env-serve"                 # start clean if a previous attempt was interrupted
uv venv --python 3.12 "$BASE/env-serve"
source "$BASE/env-serve/bin/activate"
uv pip install vllm==0.34.0 openai pillow -e finparse
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
echo "done. activate later with: source $BASE/env-serve/bin/activate"

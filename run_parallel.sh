#!/usr/bin/env bash
# CLARO: Parallel run script (multi-worker)
# Usage: ./run_parallel.sh
set -euo pipefail

# Source API keys
if [ -f .env ]; then
    set -a; source .env; set +a
else
    echo "ERROR: .env file not found. Copy from .env.example and fill in keys."
    exit 1
fi

export PYTHONDONTWRITEBYTECODE=1
export BLENDER=${BLENDER:-$HOME/blender/blender}
export DISPLAY=${DISPLAY:-:100}

python demo_parallel.py \
    --n_workers 6 \
    --n_gpus 1 \
    --model_name gcp/google/gemini-3.1-pro-preview \
    --pointing_model vlm \
    --pointing_vlm_model gcp/google/gemini-3.1-pro-preview \
    --n_episodes 50 \
    --n_objects 15 \
    --max_actions 10 \
    --renderer blender \
    --lighting_mode easy \
    --vis 1 \
    --seed 3000000 \
    --max_eps_per_subprocess 15 \
    "$@"

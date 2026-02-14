#!/bin/bash
# Run Game24 Forest-of-Thought solver with default settings.
#
# Usage:
#   bash scripts/run.sh
#
# Customize MODEL_PATH to point to your local model checkpoint.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"

MODEL_PATH="${MODEL_PATH:-meta-llama/Meta-Llama-3-8B-Instruct}"

# Default: 2-tree forest with greedy selection and self-correction
python "$SCRIPT_DIR/solve.py" \
    --model_path "$MODEL_PATH" \
    --prompt_sample standard \
    --tree_num 2 \
    --n_select_sample 5 \
    --correction

# To run with more trees, uncomment:
# python "$SCRIPT_DIR/solve.py" --model_path "$MODEL_PATH" --tree_num 4 --n_select_sample 5 --correction
# python "$SCRIPT_DIR/solve.py" --model_path "$MODEL_PATH" --tree_num 8 --n_select_sample 5 --correction

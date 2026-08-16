#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/reset_button_v21_project

if [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
elif [ -f reset-env/bin/activate ]; then
  source reset-env/bin/activate
fi

mkdir -p reset_button_results_deep_persistence/logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -u deep_persistence_semantic_transfer.py \
  --source-output-dir reset_button_results_v2 \
  --output-dir reset_button_results_deep_persistence \
  --max-horizon 8 \
  2>&1 | tee -a reset_button_results_deep_persistence/logs/run.log

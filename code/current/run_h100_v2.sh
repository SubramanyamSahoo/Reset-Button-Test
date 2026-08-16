#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="${OUTPUT_DIR:-reset_button_results_v2}"
RUNTIME_HOURS="${RUNTIME_HOURS:-5.5}"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export HF_XET_HIGH_PERFORMANCE="1"

python reset_button_h100_v2.py \
  --output-dir "$OUTPUT_DIR" \
  --runtime-hours "$RUNTIME_HOURS"

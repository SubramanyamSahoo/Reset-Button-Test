#!/usr/bin/env bash
set -euo pipefail

# User requested a 5-6 hour run budget; 5.5 h is the midpoint.
RUNTIME_HOURS="${RUNTIME_HOURS:-5.5}"
OUTPUT_DIR="${OUTPUT_DIR:-reset_button_results}"

export TOKENIZERS_PARALLELISM=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_ENABLE_HF_TRANSFER=1

python check_h100.py

python reset_button_h100.py \
  --output-dir "$OUTPUT_DIR" \
  --runtime-hours "$RUNTIME_HOURS"

python summarize_results.py "$OUTPUT_DIR"

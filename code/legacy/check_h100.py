#!/usr/bin/env python3
"""Fast preflight check before running the Reset Button experiment."""
from __future__ import annotations

import sys

try:
    import torch
except Exception as e:
    raise SystemExit(f"FAIL: PyTorch is not importable: {e}")

print(f"Python: {sys.version.split()[0]}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA build: {torch.version.cuda}")
print(f"CUDA available: {torch.cuda.is_available()}")

if not torch.cuda.is_available():
    raise SystemExit("FAIL: CUDA is not available. Start a Lambda instance with an NVIDIA H100 GPU.")

props = torch.cuda.get_device_properties(0)
print(f"GPU: {props.name}")
print(f"VRAM: {props.total_memory / 1024**3:.1f} GiB")
print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")

if not torch.cuda.is_bf16_supported():
    raise SystemExit("FAIL: BF16 is not supported by the detected GPU.")

try:
    import transformers
    from packaging.version import Version
    print(f"Transformers: {transformers.__version__}")
    if Version(transformers.__version__) < Version("4.51.0"):
        raise SystemExit("FAIL: transformers>=4.51.0 is required for Qwen3.")
except ImportError as e:
    raise SystemExit(f"FAIL: missing dependency: {e}")

try:
    import datasets
    print(f"Datasets: {datasets.__version__}")
except ImportError as e:
    raise SystemExit(f"FAIL: missing dependency: {e}")

print("PASS: environment is ready for the main experiment.")

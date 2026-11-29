# CUDA Benchmark Task: Fused Per-Row Cross-Entropy Loss (Online LogSumExp) (`cuda_04_fused_cross_entropy`)
**Level:** 2 | **Category:** LLM Loss Kernel / Online Softmax
**Primary Benchmark Shape:** logits: (512, 32000) float32, targets: (512,) int64

## Instructions
You are competing in a rigorous CUDA kernel engineering benchmark.
Your task is to replace the PyTorch reference `Model` with an optimized `ModelNew(nn.Module)` backed by a REAL custom CUDA C++ kernel compiled with `torch.utils.cpp_extension.load_inline`.

STRICT RULES:
1. Return a single self-contained Python file defining `class ModelNew(nn.Module)` with the EXACT same `__init__` signature, parameter names/shapes (if any), and `forward` signature as `Model`.
2. You MUST write and launch at least one real `__global__` CUDA C++ kernel compiled via `torch.utils.cpp_extension.load_inline`.
3. Do NOT delegate the core computation back to PyTorch ops (e.g., `F.softmax`, `torch.matmul`, `F.scaled_dot_product_attention`, `torch.cumsum`, `F.cross_entropy`, etc.)—anti-cheat checks will reject fallbacks.
4. Your kernel MUST handle arbitrary input shapes (including non-powers-of-two and sizes not divisible by 32/blockDim), varied input distributions (negative, large magnitude, zero), and contiguous float32 CUDA tensors.
5. Keep outputs numerically accurate (no NaNs/Infs) and optimize aggressively for NVIDIA GPU throughput (coalesced loads, warp shuffles, shared memory tiling, register reuse, operator fusion).
6. Do not print debug output in `forward()`. Output ONLY the Python code in a single ```python code block.

## Problem Specification
Compute per-row cross-entropy loss `loss[i] = -logits[i, targets[i]] + log(sum_j exp(logits[i, j]))` for `logits` of shape (B, V) float32 and `targets` of shape (B,) int64 without materializing the (B, V) softmax tensor in global memory. Output shape is (B,) float32.

## PyTorch Reference Implementation
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, targets, reduction="none")
```

Now write the complete, self-contained Python file implementing `ModelNew` with a custom CUDA C++ kernel via `load_inline`.

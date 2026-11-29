# CUDA Benchmark Task: Batched Inclusive Prefix Sum (Parallel Scan) (`cuda_06_segmented_prefix_sum`)
**Level:** 2 | **Category:** Parallel Algorithms (Scan)
**Primary Benchmark Shape:** x: (512, 8192) float32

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
Implement an inclusive prefix sum (cumulative sum) along the last dimension for a 2D float32 CUDA tensor of shape (B, N), supporting large N (up to 16384) and arbitrary non-power-of-two N using parallel CUDA scan primitives (warp/block/multi-block scan).

## PyTorch Reference Implementation
```python
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cumsum(x, dim=-1)
```

Now write the complete, self-contained Python file implementing `ModelNew` with a custom CUDA C++ kernel via `load_inline`.

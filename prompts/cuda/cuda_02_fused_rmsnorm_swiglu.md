# CUDA Benchmark Task: Fused RMSNorm + SwiGLU (`cuda_02_fused_rmsnorm_swiglu`)
**Level:** 2 | **Category:** Memory-Bound Kernel Fusion
**Primary Benchmark Shape:** x: (2048, 4096), gate: (2048, 4096), weight: (4096,) float32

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
Fuse RMSNorm over the last dimension of `x` (with learnable 1D `weight` of shape (D,) and `eps=1e-6`) together with `SiLU(normed) * gate` in a single custom CUDA kernel. Inputs `x` and `gate` have shape (B, D); output has shape (B, D).

## PyTorch Reference Implementation
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = x * rms * weight
        return F.silu(normed) * gate
```

Now write the complete, self-contained Python file implementing `ModelNew` with a custom CUDA C++ kernel via `load_inline`.

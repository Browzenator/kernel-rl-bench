"""Curated CUDA Kernel Benchmark Suite (6 tasks, Level 1-3).

Zero heavy dependencies at import time so prompt export works anywhere.
PyTorch is imported lazily inside evaluation helpers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CudaTask:
    task_id: str
    title: str
    level: int
    category: str
    description: str
    reference_code: str
    init_kwargs: dict[str, Any] = field(default_factory=dict)
    bench_shape_desc: str = ""
    rtol: float = 1e-3
    atol: float = 1e-3
    forbidden_calls: tuple[str, ...] = ()
    forbid_matmul_op: bool = False


CUDA_SYSTEM_INSTRUCTIONS = """\
You are competing in a rigorous CUDA kernel engineering benchmark.
Your task is to replace the PyTorch reference `Model` with an optimized `ModelNew(nn.Module)` backed by a REAL custom CUDA C++ kernel compiled with `torch.utils.cpp_extension.load_inline`.

STRICT RULES:
1. Return a single self-contained Python file defining `class ModelNew(nn.Module)` with the EXACT same `__init__` signature, parameter names/shapes (if any), and `forward` signature as `Model`.
2. You MUST write and launch at least one real `__global__` CUDA C++ kernel compiled via `torch.utils.cpp_extension.load_inline`.
3. Do NOT delegate the core computation back to PyTorch ops (e.g., `F.softmax`, `torch.matmul`, `F.scaled_dot_product_attention`, `torch.cumsum`, `F.cross_entropy`, etc.)—anti-cheat checks will reject fallbacks.
4. Your kernel MUST handle arbitrary input shapes (including non-powers-of-two and sizes not divisible by 32/blockDim), varied input distributions (negative, large magnitude, zero), and contiguous float32 CUDA tensors.
5. Keep outputs numerically accurate (no NaNs/Infs) and optimize aggressively for NVIDIA GPU throughput (coalesced loads, warp shuffles, shared memory tiling, register reuse, operator fusion).
6. Do not print debug output in `forward()`. Output ONLY the Python code in a single ```python code block.
"""


CUDA_TASKS: list[CudaTask] = [
    CudaTask(
        task_id="cuda_01_row_softmax",
        title="Numerically Stable Row-Wise Softmax",
        level=1,
        category="Reductions & Warp Shuffles",
        description=(
            "Implement a fast, numerically stable row-wise Softmax along the last dimension "
            "for a 2D float32 CUDA tensor of shape (B, N), including large N (e.g., 4096-8192) "
            "and non-multiple-of-32 widths."
        ),
        reference_code='''\
import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(x, dim=-1)
''',
        bench_shape_desc="x: (1024, 4096) float32",
        rtol=1e-4,
        atol=1e-4,
        forbidden_calls=("softmax", "log_softmax"),
    ),
    CudaTask(
        task_id="cuda_02_fused_rmsnorm_swiglu",
        title="Fused RMSNorm + SwiGLU",
        level=2,
        category="Memory-Bound Kernel Fusion",
        description=(
            "Fuse RMSNorm over the last dimension of `x` (with learnable 1D `weight` of shape (D,) "
            "and `eps=1e-6`) together with `SiLU(normed) * gate` in a single custom CUDA kernel. "
            "Inputs `x` and `gate` have shape (B, D); output has shape (B, D)."
        ),
        reference_code='''\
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
''',
        init_kwargs={"eps": 1e-6},
        bench_shape_desc="x: (2048, 4096), gate: (2048, 4096), weight: (4096,) float32",
        rtol=1e-3,
        atol=1e-3,
        forbidden_calls=("rms_norm", "silu", "SiLU"),
    ),
    CudaTask(
        task_id="cuda_03_tiled_gemm_bias_gelu",
        title="Tiled GEMM + Bias + Tanh-GELU Epilogue",
        level=2,
        category="Compute-Bound Tiling & Epilogue Fusion",
        description=(
            "Implement a custom tiled CUDA GEMM kernel fused with bias addition and "
            "tanh-approximate GELU activation: `gelu_tanh(A @ B + bias)` where A is (M, K), "
            "B is (K, N), and bias is (N,). Must handle arbitrary M, N, K (including non-multiples of tile size)."
        ),
        reference_code='''\
import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        return F.gelu(torch.matmul(a, b) + bias, approximate="tanh")
''',
        bench_shape_desc="a: (1024, 1024), b: (1024, 1024), bias: (1024,) float32",
        rtol=2e-3,
        atol=2e-3,
        forbidden_calls=("matmul", "mm", "addmm", "bmm", "linear", "gelu", "GELU", "einsum"),
        forbid_matmul_op=True,
    ),
    CudaTask(
        task_id="cuda_04_fused_cross_entropy",
        title="Fused Per-Row Cross-Entropy Loss (Online LogSumExp)",
        level=2,
        category="LLM Loss Kernel / Online Softmax",
        description=(
            "Compute per-row cross-entropy loss `loss[i] = -logits[i, targets[i]] + log(sum_j exp(logits[i, j]))` "
            "for `logits` of shape (B, V) float32 and `targets` of shape (B,) int64 without materializing "
            "the (B, V) softmax tensor in global memory. Output shape is (B,) float32."
        ),
        reference_code='''\
import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, targets, reduction="none")
''',
        bench_shape_desc="logits: (512, 32000) float32, targets: (512,) int64",
        rtol=1e-3,
        atol=1e-3,
        forbidden_calls=("cross_entropy", "nll_loss", "log_softmax", "softmax", "logsumexp"),
    ),
    CudaTask(
        task_id="cuda_05_flash_causal_attention",
        title="Flash-Style Causal Scaled Dot-Product Attention",
        level=3,
        category="Frontier Tiled Online-Softmax Attention",
        description=(
            "Implement causal scaled dot-product attention `softmax(causal_mask(Q @ K^T / sqrt(D))) @ V` "
            "for float32 tensors Q, K, V of shape (B, H, T, D) using tiled online softmax in shared memory "
            "(FlashAttention-style) without materializing the (B, H, T, T) attention matrix in global memory. "
            "Assume D is up to 64 (e.g., 32 or 64) and T can be arbitrary."
        ),
        reference_code='''\
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
''',
        bench_shape_desc="q, k, v: (4, 8, 512, 64) float32",
        rtol=2e-3,
        atol=2e-3,
        forbidden_calls=(
            "scaled_dot_product_attention",
            "multi_head_attention_forward",
            "softmax",
            "matmul",
            "bmm",
            "einsum",
        ),
        forbid_matmul_op=True,
    ),
    CudaTask(
        task_id="cuda_06_segmented_prefix_sum",
        title="Batched Inclusive Prefix Sum (Parallel Scan)",
        level=2,
        category="Parallel Algorithms (Scan)",
        description=(
            "Implement an inclusive prefix sum (cumulative sum) along the last dimension for a 2D "
            "float32 CUDA tensor of shape (B, N), supporting large N (up to 16384) and arbitrary "
            "non-power-of-two N using parallel CUDA scan primitives (warp/block/multi-block scan)."
        ),
        reference_code='''\
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cumsum(x, dim=-1)
''',
        bench_shape_desc="x: (512, 8192) float32",
        rtol=1e-3,
        atol=1e-2,
        forbidden_calls=("cumsum",),
    ),
]

CUDA_TASKS_BY_ID: dict[str, CudaTask] = {t.task_id: t for t in CUDA_TASKS}


def build_cuda_prompt(task: CudaTask) -> str:
    return (
        f"# CUDA Benchmark Task: {task.title} (`{task.task_id}`)\n"
        f"**Level:** {task.level} | **Category:** {task.category}\n"
        f"**Primary Benchmark Shape:** {task.bench_shape_desc}\n\n"
        f"## Instructions\n{CUDA_SYSTEM_INSTRUCTIONS}\n"
        f"## Problem Specification\n{task.description}\n\n"
        f"## PyTorch Reference Implementation\n```python\n{task.reference_code.strip()}\n```\n\n"
        f"Now write the complete, self-contained Python file implementing `ModelNew` with a custom CUDA C++ kernel via `load_inline`.\n"
    )


def generate_cuda_test_cases(task_id: str, device: str = "cuda"):
    """Return list of (case_name, tuple_of_inputs) covering varied distributions & shapes.

    Includes non-power-of-two sizes, negative/large magnitudes, and the primary benchmark shape.
    """
    import torch

    g = torch.Generator(device="cpu")
    g.manual_seed(20261128)

    def randn(*shape, scale: float = 1.0, shift: float = 0.0):
        t = torch.randn(shape, generator=g, dtype=torch.float32) * scale + shift
        return t.to(device=device).contiguous()

    def randint(low: int, high: int, *shape):
        t = torch.randint(low, high, shape, generator=g, dtype=torch.int64)
        return t.to(device=device).contiguous()

    if task_id == "cuda_01_row_softmax":
        return [
            ("odd_small", (randn(17, 131),)),
            ("large_logits", (randn(64, 777, scale=15.0, shift=50.0),)),
            ("negative_extreme", (randn(33, 2051, scale=10.0, shift=-100.0),)),
            ("wide_non_pow2", (randn(128, 6003),)),
            ("benchmark", (randn(1024, 4096),)),
        ]

    if task_id == "cuda_02_fused_rmsnorm_swiglu":
        return [
            ("odd_small", (randn(19, 127), randn(19, 127), randn(127, scale=0.5, shift=1.0))),
            ("large_mag", (randn(64, 1029, scale=8.0), randn(64, 1029, scale=2.0), randn(1029))),
            ("near_zero", (randn(32, 513, scale=1e-2), randn(32, 513), randn(513, shift=1.0))),
            ("wide_odd", (randn(256, 3077), randn(256, 3077), randn(3077))),
            ("benchmark", (randn(2048, 4096), randn(2048, 4096), randn(4096, scale=0.2, shift=1.0))),
        ]

    if task_id == "cuda_03_tiled_gemm_bias_gelu":
        return [
            ("odd_tiny", (randn(17, 29), randn(29, 23), randn(23))),
            ("rect_non_tile", (randn(131, 257, scale=0.2), randn(257, 193, scale=0.2), randn(193))),
            ("tall_skinny", (randn(515, 73, scale=0.3), randn(73, 261, scale=0.3), randn(261))),
            ("negative_shift", (randn(256, 384, scale=0.15, shift=-0.2), randn(384, 320, scale=0.15), randn(320, shift=-1.0))),
            ("benchmark", (randn(1024, 1024, scale=0.08), randn(1024, 1024, scale=0.08), randn(1024, scale=0.5))),
        ]

    if task_id == "cuda_04_fused_cross_entropy":
        return [
            ("odd_small", (randn(13, 251), randint(0, 251, 13))),
            ("large_logits", (randn(64, 4099, scale=12.0, shift=30.0), randint(0, 4099, 64))),
            ("negative_logits", (randn(37, 8191, scale=5.0, shift=-40.0), randint(0, 8191, 37))),
            ("mid_vocab", (randn(128, 16387, scale=2.0), randint(0, 16387, 128))),
            ("benchmark", (randn(512, 32000, scale=2.0), randint(0, 32000, 512))),
        ]

    if task_id == "cuda_05_flash_causal_attention":
        return [
            ("odd_seq_d32", (randn(2, 3, 73, 32, scale=0.5), randn(2, 3, 73, 32, scale=0.5), randn(2, 3, 73, 32, scale=0.5))),
            ("odd_seq_d64", (randn(2, 4, 131, 64, scale=0.5), randn(2, 4, 131, 64, scale=0.5), randn(2, 4, 131, 64, scale=0.5))),
            ("large_scale", (randn(2, 4, 192, 64, scale=2.5), randn(2, 4, 192, 64, scale=2.5), randn(2, 4, 192, 64, scale=1.0))),
            ("seq_300", (randn(3, 6, 300, 64, scale=0.5), randn(3, 6, 300, 64, scale=0.5), randn(3, 6, 300, 64, scale=0.5))),
            ("benchmark", (randn(4, 8, 512, 64, scale=0.5), randn(4, 8, 512, 64, scale=0.5), randn(4, 8, 512, 64, scale=0.5))),
        ]

    if task_id == "cuda_06_segmented_prefix_sum":
        return [
            ("odd_tiny", (randn(11, 37, scale=0.2),)),
            ("cross_block_odd", (randn(23, 1501, scale=0.1),)),
            ("multi_block", (randn(64, 4099, scale=0.05),)),
            ("large_odd", (randn(128, 12345, scale=0.03),)),
            ("benchmark", (randn(512, 8192, scale=0.05),)),
        ]

    raise KeyError(f"Unknown CUDA task_id: {task_id}")

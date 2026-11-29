# Fused RMSNorm + SwiGLU: single custom CUDA kernel, one thread block per row.
# NOTE: written without access to a GPU, so this file has not been compiled or
# benchmarked; check correctness against the reference before relying on timings.
#
# Design (memory-bound op, so the goal is to touch each byte once):
#   * One block per row. Pass 1 loads x as float4 (16-byte coalesced loads) and
#     accumulates the sum of squares; the loaded values stay in registers.
#   * Warp-shuffle reduction + one tiny shared-memory hop gives the row sum.
#   * Pass 2 reuses the register-cached x (no second read of x for D <= 16 * threads),
#     loads gate/weight as float4, applies rsqrt-scale * weight -> SiLU -> * gate,
#     and writes float4.
#   * A scalar kernel handles D % 4 != 0 or unaligned pointers (any shape works).

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>

#define VCACHE 4   // float4 values kept in registers per thread (vector path)
#define SCACHE 8   // floats kept in registers per thread (scalar path)

__device__ __forceinline__ float silu_gate(const float xv, const float scale,
                                           const float wv, const float gv) {
    const float n = (xv * scale) * wv;            // same association as the reference
    return (n / (1.0f + expf(-n))) * gv;          // SiLU(n) * gate
}

__device__ __forceinline__ float sumsq4(const float4 v) {
    return (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
}

// Block-wide sum. blockDim.x must be a multiple of 32 (guaranteed by the launcher).
__device__ __forceinline__ float block_sum(float acc, float* ssum) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    if (lane == 0) ssum[warp] = acc;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < nwarps; ++i) total += ssum[i];   // same order in every thread
    return total;
}

// ---------------------------------------------------------------------------
// Vector path: D % 4 == 0 and all pointers 16-byte aligned.
// ---------------------------------------------------------------------------
__global__ void rmsnorm_swiglu_vec4_kernel(
    const float4* __restrict__ x,
    const float4* __restrict__ gate,
    const float4* __restrict__ weight,
    float4* __restrict__ out,
    const int nvec, const float d_f, const float eps)
{
    __shared__ float ssum[32];
    const int T   = blockDim.x;
    const int tid = threadIdx.x;
    const size_t base = (size_t)blockIdx.x * (size_t)nvec;
    const float4* __restrict__ xr   = x + base;
    const float4* __restrict__ gr   = gate + base;
    float4* __restrict__       orow = out + base;

    // Pass 1: sum of squares, keeping x in registers.
    float4 c[VCACHE];
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < VCACHE; ++k) {
        const int idx = tid + k * T;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (idx < nvec) v = xr[idx];
        c[k] = v;
        acc += sumsq4(v);
    }
    for (int idx = tid + VCACHE * T; idx < nvec; idx += T)
        acc += sumsq4(xr[idx]);

    const float total = block_sum(acc, ssum);
    const float scale = rsqrtf(total / d_f + eps);

    // Pass 2: normalize, SiLU, gate.
    #pragma unroll
    for (int k = 0; k < VCACHE; ++k) {
        const int idx = tid + k * T;
        if (idx < nvec) {
            const float4 v = c[k];
            const float4 g = gr[idx];
            const float4 w = weight[idx];
            float4 o;
            o.x = silu_gate(v.x, scale, w.x, g.x);
            o.y = silu_gate(v.y, scale, w.y, g.y);
            o.z = silu_gate(v.z, scale, w.z, g.z);
            o.w = silu_gate(v.w, scale, w.w, g.w);
            orow[idx] = o;
        }
    }
    for (int idx = tid + VCACHE * T; idx < nvec; idx += T) {
        const float4 v = xr[idx];
        const float4 g = gr[idx];
        const float4 w = weight[idx];
        float4 o;
        o.x = silu_gate(v.x, scale, w.x, g.x);
        o.y = silu_gate(v.y, scale, w.y, g.y);
        o.z = silu_gate(v.z, scale, w.z, g.z);
        o.w = silu_gate(v.w, scale, w.w, g.w);
        orow[idx] = o;
    }
}

// ---------------------------------------------------------------------------
// Scalar path: any D, any alignment.
// ---------------------------------------------------------------------------
__global__ void rmsnorm_swiglu_scalar_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gate,
    const float* __restrict__ weight,
    float* __restrict__ out,
    const int D, const float d_f, const float eps)
{
    __shared__ float ssum[32];
    const int T   = blockDim.x;
    const int tid = threadIdx.x;
    const size_t base = (size_t)blockIdx.x * (size_t)D;
    const float* __restrict__ xr   = x + base;
    const float* __restrict__ gr   = gate + base;
    float* __restrict__       orow = out + base;

    float c[SCACHE];
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < SCACHE; ++k) {
        const int idx = tid + k * T;
        float v = 0.0f;
        if (idx < D) v = xr[idx];
        c[k] = v;
        acc += v * v;
    }
    for (int idx = tid + SCACHE * T; idx < D; idx += T) {
        const float v = xr[idx];
        acc += v * v;
    }

    const float total = block_sum(acc, ssum);
    const float scale = rsqrtf(total / d_f + eps);

    #pragma unroll
    for (int k = 0; k < SCACHE; ++k) {
        const int idx = tid + k * T;
        if (idx < D)
            orow[idx] = silu_gate(c[k], scale, weight[idx], gr[idx]);
    }
    for (int idx = tid + SCACHE * T; idx < D; idx += T)
        orow[idx] = silu_gate(xr[idx], scale, weight[idx], gr[idx]);
}

static inline int pick_threads(int64_t items, int cache, int max_threads) {
    int64_t t = (items + cache - 1) / cache;   // threads needed so everything is register-cached
    t = ((t + 31) / 32) * 32;                  // whole warps only
    if (t < 32) t = 32;
    if (t > max_threads) t = max_threads;
    return (int)t;
}

torch::Tensor fused_rmsnorm_swiglu_forward(torch::Tensor x, torch::Tensor gate,
                                           torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && gate.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && gate.scalar_type() == torch::kFloat32 &&
                weight.scalar_type() == torch::kFloat32, "inputs must be float32");
    TORCH_CHECK(x.is_contiguous() && gate.is_contiguous() && weight.is_contiguous(),
                "inputs must be contiguous");
    TORCH_CHECK(x.dim() >= 1, "x must have at least one dimension");

    const int64_t D     = x.size(-1);
    const int64_t total = x.numel();
    TORCH_CHECK(gate.numel() == total, "gate must match x in size");
    TORCH_CHECK(weight.numel() == D, "weight must have D elements");

    c10::cuda::CUDAGuard device_guard(x.device());
    torch::Tensor out = torch::empty_like(x);
    if (total == 0) return out;

    const int64_t B = total / D;
    TORCH_CHECK(D <= (int64_t)INT_MAX && B <= (int64_t)INT_MAX, "shape too large");

    const float* xp = x.data_ptr<float>();
    const float* gp = gate.data_ptr<float>();
    const float* wp = weight.data_ptr<float>();
    float*       op = out.data_ptr<float>();

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const float d_f   = (float)D;
    const float eps_f = (float)eps;

    const bool aligned =
        (((uintptr_t)xp | (uintptr_t)gp | (uintptr_t)wp | (uintptr_t)op) & (uintptr_t)15) == 0;

    if (aligned && (D % 4 == 0)) {
        const int nvec    = (int)(D / 4);
        const int threads = pick_threads(nvec, VCACHE, 512);
        rmsnorm_swiglu_vec4_kernel<<<(unsigned int)B, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(xp),
            reinterpret_cast<const float4*>(gp),
            reinterpret_cast<const float4*>(wp),
            reinterpret_cast<float4*>(op),
            nvec, d_f, eps_f);
    } else {
        const int threads = pick_threads(D, SCACHE, 512);
        rmsnorm_swiglu_scalar_kernel<<<(unsigned int)B, threads, 0, stream>>>(
            xp, gp, wp, op, (int)D, d_f, eps_f);
    }
    return out;
}
"""

_CPP_SRC = r"""
torch::Tensor fused_rmsnorm_swiglu_forward(torch::Tensor x, torch::Tensor gate,
                                           torch::Tensor weight, double eps);
"""

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        _ext = load_inline(
            name="fused_rmsnorm_swiglu_ext_v1",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["fused_rmsnorm_swiglu_forward"],
            with_cuda=True,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _ext


def _prep(t: torch.Tensor) -> torch.Tensor:
    if t.dtype != torch.float32:
        t = t.float()
    if not t.is_cuda:
        t = t.cuda()
    if not t.is_contiguous():
        t = t.contiguous()
    return t


class ModelNew(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        if torch.cuda.is_available():
            _get_ext()  # compile once, outside of forward()

    def forward(self, x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ext = _get_ext()
        d = x.shape[-1]

        if gate.shape != x.shape:
            gate = gate.expand_as(x)
        weight = weight.reshape(-1)
        if weight.numel() != d:
            weight = weight.expand(d)

        x = _prep(x)
        gate = _prep(gate)
        weight = _prep(weight)

        return ext.fused_rmsnorm_swiglu_forward(x, gate, weight, float(self.eps))

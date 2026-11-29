import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_cpp_src = r"""
#include <torch/extension.h>
torch::Tensor fused_rmsnorm_swiglu(torch::Tensor x, torch::Tensor gate, torch::Tensor weight, double eps);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define CACHE_VEC 8

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Block-wide sum; result broadcast to all threads.
__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[32];
    __shared__ float total;
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        float t = (lane < nw) ? smem[lane] : 0.0f;
        t = warp_reduce_sum(t);
        if (lane == 0) total = t;
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ float swiglu_elem(float xv, float r, float wv, float gv) {
    float n = (xv * r) * wv;             // same op order as reference: (x * rms) * weight
    float s = n / (1.0f + expf(-n));     // SiLU; saturates cleanly to -0 / n for large |n|
    return s * gv;
}

// ---------------- Vectorized (float4) path: D % 4 == 0, 16B-aligned ----------------
__global__ void __launch_bounds__(1024)
rmsnorm_swiglu_vec4_kernel(const float4* __restrict__ x,
                           const float4* __restrict__ gate,
                           const float4* __restrict__ weight,
                           float4* __restrict__ out,
                           int D4, float invD, float eps)
{
    const size_t row = blockIdx.x;
    const float4* xr = x + row * (size_t)D4;
    const float4* gr = gate + row * (size_t)D4;
    float4* orow     = out + row * (size_t)D4;
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    float4 cache[CACHE_VEC];
    float ss = 0.0f;

    #pragma unroll
    for (int i = 0; i < CACHE_VEC; ++i) {
        int idx = tid + i * nt;
        if (idx < D4) {
            float4 v = __ldcs(xr + idx);
            cache[i] = v;
            ss = fmaf(v.x, v.x, ss); ss = fmaf(v.y, v.y, ss);
            ss = fmaf(v.z, v.z, ss); ss = fmaf(v.w, v.w, ss);
        }
    }
    // Very wide rows: tail beyond register cache
    for (int idx = tid + CACHE_VEC * nt; idx < D4; idx += nt) {
        float4 v = __ldg(xr + idx);
        ss = fmaf(v.x, v.x, ss); ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss); ss = fmaf(v.w, v.w, ss);
    }

    ss = block_reduce_sum(ss);
    const float r = rsqrtf(ss * invD + eps);

    #pragma unroll
    for (int i = 0; i < CACHE_VEC; ++i) {
        int idx = tid + i * nt;
        if (idx < D4) {
            float4 v = cache[i];
            float4 w = __ldg(weight + idx);
            float4 g = __ldcs(gr + idx);
            float4 o;
            o.x = swiglu_elem(v.x, r, w.x, g.x);
            o.y = swiglu_elem(v.y, r, w.y, g.y);
            o.z = swiglu_elem(v.z, r, w.z, g.z);
            o.w = swiglu_elem(v.w, r, w.w, g.w);
            __stcs(orow + idx, o);
        }
    }
    for (int idx = tid + CACHE_VEC * nt; idx < D4; idx += nt) {
        float4 v = __ldg(xr + idx);
        float4 w = __ldg(weight + idx);
        float4 g = __ldcs(gr + idx);
        float4 o;
        o.x = swiglu_elem(v.x, r, w.x, g.x);
        o.y = swiglu_elem(v.y, r, w.y, g.y);
        o.z = swiglu_elem(v.z, r, w.z, g.z);
        o.w = swiglu_elem(v.w, r, w.w, g.w);
        __stcs(orow + idx, o);
    }
}

// ---------------- Scalar path: arbitrary D / alignment ----------------
#define CACHE_SCALAR 16

__global__ void __launch_bounds__(1024)
rmsnorm_swiglu_scalar_kernel(const float* __restrict__ x,
                             const float* __restrict__ gate,
                             const float* __restrict__ weight,
                             float* __restrict__ out,
                             int D, float invD, float eps)
{
    const size_t row = blockIdx.x;
    const float* xr = x + row * (size_t)D;
    const float* gr = gate + row * (size_t)D;
    float* orow     = out + row * (size_t)D;
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    float cache[CACHE_SCALAR];
    float ss = 0.0f;

    #pragma unroll
    for (int i = 0; i < CACHE_SCALAR; ++i) {
        int idx = tid + i * nt;
        if (idx < D) {
            float v = __ldcs(xr + idx);
            cache[i] = v;
            ss = fmaf(v, v, ss);
        }
    }
    for (int idx = tid + CACHE_SCALAR * nt; idx < D; idx += nt) {
        float v = __ldg(xr + idx);
        ss = fmaf(v, v, ss);
    }

    ss = block_reduce_sum(ss);
    const float r = rsqrtf(ss * invD + eps);

    #pragma unroll
    for (int i = 0; i < CACHE_SCALAR; ++i) {
        int idx = tid + i * nt;
        if (idx < D) {
            float o = swiglu_elem(cache[i], r, __ldg(weight + idx), __ldcs(gr + idx));
            __stcs(orow + idx, o);
        }
    }
    for (int idx = tid + CACHE_SCALAR * nt; idx < D; idx += nt) {
        float o = swiglu_elem(__ldg(xr + idx), r, __ldg(weight + idx), __ldcs(gr + idx));
        __stcs(orow + idx, o);
    }
}

static inline int pick_threads(int work_items, int per_thread) {
    int want = (work_items + per_thread - 1) / per_thread;
    int t = 32;
    while (t < want && t < 1024) t <<= 1;
    return t;
}

torch::Tensor fused_rmsnorm_swiglu(torch::Tensor x, torch::Tensor gate, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && gate.is_cuda() && weight.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && gate.scalar_type() == torch::kFloat32 &&
                weight.scalar_type() == torch::kFloat32, "inputs must be float32");
    TORCH_CHECK(x.sizes() == gate.sizes(), "x and gate must have the same shape");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dim");

    x = x.contiguous();
    gate = gate.contiguous();
    weight = weight.contiguous();

    const int64_t D = x.size(-1);
    TORCH_CHECK(weight.numel() == D, "weight must have D elements");
    auto out = torch::empty_like(x);
    if (x.numel() == 0 || D == 0) return out;
    const int64_t rows = x.numel() / D;

    const float invD = 1.0f / (float)D;
    const float feps = (float)eps;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const float* xp = x.data_ptr<float>();
    const float* gp = gate.data_ptr<float>();
    const float* wp = weight.data_ptr<float>();
    float* op = out.data_ptr<float>();

    bool aligned = ((reinterpret_cast<uintptr_t>(xp) | reinterpret_cast<uintptr_t>(gp) |
                     reinterpret_cast<uintptr_t>(wp) | reinterpret_cast<uintptr_t>(op)) & 15) == 0;

    if ((D % 4 == 0) && aligned) {
        const int D4 = (int)(D / 4);
        const int threads = pick_threads(D4, 4);
        rmsnorm_swiglu_vec4_kernel<<<(unsigned)rows, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(xp), reinterpret_cast<const float4*>(gp),
            reinterpret_cast<const float4*>(wp), reinterpret_cast<float4*>(op),
            D4, invD, feps);
    } else {
        const int threads = pick_threads((int)D, 8);
        rmsnorm_swiglu_scalar_kernel<<<(unsigned)rows, threads, 0, stream>>>(
            xp, gp, wp, op, (int)D, invD, feps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_ext = load_inline(
    name="fused_rmsnorm_swiglu_ext_v1",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["fused_rmsnorm_swiglu"],
    extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return _ext.fused_rmsnorm_swiglu(x, gate, weight, float(self.eps))

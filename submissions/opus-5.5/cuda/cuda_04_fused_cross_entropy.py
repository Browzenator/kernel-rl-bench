# Fused per-row cross-entropy (online logsumexp), cuda_04_fused_cross_entropy.
# Verification note: the kernels compile cleanly (NVRTC -> ptxas sm_80: 32 regs, 0 spills)
# and the index coverage (alignment head / float4 body / tail / vocab splits) was
# emulated exhaustively. No GPU was available, so runtime and accuracy were not measured here.
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# ---------------------------------------------------------------------------
# Device code (header-free so it compiles standalone as well)
# ---------------------------------------------------------------------------
KERNEL_SRC = r"""
#ifndef CE_NEG_BIG
#define CE_NEG_BIG (-3.402823466e+38f)   /* -FLT_MAX: avoids inf-inf NaNs */
#endif
#define CE_FULL_MASK 0xffffffffu

typedef long long ce_i64;

// Merge two (max, sum-of-exp) online-softmax states.
__device__ __forceinline__ void ms_combine(float& m, float& s, float m2, float s2) {
    const float mn = fmaxf(m, m2);
    s = s * __expf(m - mn) + s2 * __expf(m2 - mn);
    m = mn;
}

__device__ __forceinline__ float max4(const float4 v) {
    return fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
}

__device__ __forceinline__ float sumexp4(const float4 v, const float m) {
    return (__expf(v.x - m) + __expf(v.y - m)) + (__expf(v.z - m) + __expf(v.w - m));
}

__device__ __forceinline__ void upd1(const float x, float& m, float& s) {
    if (x > m) { s *= __expf(m - x); m = x; }
    s += __expf(x - m);
}

__device__ __forceinline__ void upd4(const float4 a, float& m, float& s) {
    const float mx = max4(a);
    if (mx > m) { s *= __expf(m - mx); m = mx; }
    s += sumexp4(a, m);
}

// 16 elements, one rescale.
__device__ __forceinline__ void upd16(const float4 a, const float4 b, const float4 c, const float4 d,
                                      float& m, float& s) {
    const float mx = fmaxf(fmaxf(max4(a), max4(b)), fmaxf(max4(c), max4(d)));
    if (mx > m) { s *= __expf(m - mx); m = mx; }
    const float s0 = sumexp4(a, m) + sumexp4(b, m);
    const float s1 = sumexp4(c, m) + sumexp4(d, m);
    s += s0 + s1;
}

// Per-thread online logsumexp over p[0, len), strided over nth threads.
// Scalar head up to 16B alignment, float4 body (4x unrolled), scalar tail.
__device__ __forceinline__ void thread_partial(const float* __restrict__ p, ce_i64 len,
                                               int tid, int nth, float& m, float& s) {
    ce_i64 head = (ce_i64)(((16ull - ((unsigned long long)p & 15ull)) & 15ull) >> 2);
    if (head > len) head = len;
    if (tid < head) upd1(__ldg(p + tid), m, s);

    const float4* __restrict__ pv = reinterpret_cast<const float4*>(p + head);
    const ce_i64 n4 = (len - head) >> 2;
    ce_i64 i = tid;
    const ce_i64 step = (ce_i64)nth;
    for (; i + 3 * step < n4; i += 4 * step) {
        const float4 a = __ldg(pv + i);
        const float4 b = __ldg(pv + i + step);
        const float4 c = __ldg(pv + i + 2 * step);
        const float4 d = __ldg(pv + i + 3 * step);
        upd16(a, b, c, d, m, s);
    }
    for (; i < n4; i += step) upd4(__ldg(pv + i), m, s);

    const ce_i64 t0 = head + (n4 << 2);
    if (tid < len - t0) upd1(__ldg(p + t0 + tid), m, s);
}

__device__ __forceinline__ void warp_reduce_ms(float& m, float& s) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float m2 = __shfl_xor_sync(CE_FULL_MASK, m, o);
        const float s2 = __shfl_xor_sync(CE_FULL_MASK, s, o);
        ms_combine(m, s, m2, s2);
    }
}

__device__ __forceinline__ float ce_finalize(float m, float s, float xt, bool valid) {
    // (m - x_t) first keeps precision when logits are large.
    return valid ? ((m - xt) + logf(s)) : 0.0f;
}

// One (row, split) per block. splits == 1 -> writes loss directly.
template <int BS>
__global__ void __launch_bounds__(BS)
ce_block_kernel(const float* __restrict__ logits, const ce_i64* __restrict__ targets,
                float* __restrict__ loss, float2* __restrict__ partial,
                ce_i64 V, int splits, ce_i64 seg_len, ce_i64 ignore_index) {
    const ce_i64 row = blockIdx.x;
    const int split = blockIdx.y;
    const int tid = threadIdx.x;
    const float* __restrict__ rp = logits + row * V;

    // Issue the target gather early so its latency overlaps the stream.
    float xt = 0.0f;
    bool valid = false;
    if (splits == 1 && tid == 0) {
        const ce_i64 t = __ldg(targets + row);
        valid = (t != ignore_index) && (t >= 0) && (t < V);
        if (valid) xt = __ldg(rp + t);
    }

    const ce_i64 start = (ce_i64)split * seg_len;
    ce_i64 end = start + seg_len;
    if (end > V) end = V;

    float m = CE_NEG_BIG, s = 0.0f;
    if (start < end) thread_partial(rp + start, end - start, tid, BS, m, s);

    warp_reduce_ms(m, s);

    constexpr int NW = BS / 32;
    __shared__ float sh_m[NW];
    __shared__ float sh_s[NW];
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { sh_m[wid] = m; sh_s[wid] = s; }
    __syncthreads();

    if (wid == 0) {
        m = (lane < NW) ? sh_m[lane] : CE_NEG_BIG;
        s = (lane < NW) ? sh_s[lane] : 0.0f;
        warp_reduce_ms(m, s);
        if (lane == 0) {
            if (splits == 1) loss[row] = ce_finalize(m, s, xt, valid);
            else partial[row * splits + split] = make_float2(m, s);
        }
    }
}

// Combine split partials (one thread per row).
__global__ void ce_combine_kernel(const float* __restrict__ logits, const ce_i64* __restrict__ targets,
                                  const float2* __restrict__ partial, float* __restrict__ loss,
                                  ce_i64 B, ce_i64 V, int splits, ce_i64 ignore_index) {
    const ce_i64 row = (ce_i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= B) return;
    const ce_i64 t = __ldg(targets + row);
    const bool valid = (t != ignore_index) && (t >= 0) && (t < V);
    const float xt = valid ? __ldg(logits + row * V + t) : 0.0f;
    float m = CE_NEG_BIG, s = 0.0f;
    const float2* pp = partial + row * splits;
    for (int k = 0; k < splits; ++k) {
        const float2 v = pp[k];
        ms_combine(m, s, v.x, v.y);
    }
    loss[row] = ce_finalize(m, s, xt, valid);
}

// Small vocab: one warp per row, 8 rows per 256-thread block.
__global__ void __launch_bounds__(256)
ce_warp_kernel(const float* __restrict__ logits, const ce_i64* __restrict__ targets,
               float* __restrict__ loss, ce_i64 B, ce_i64 V, ce_i64 ignore_index) {
    const ce_i64 row = (ce_i64)blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= B) return;  // warp-uniform
    const float* __restrict__ rp = logits + row * V;

    float xt = 0.0f;
    bool valid = false;
    if (lane == 0) {
        const ce_i64 t = __ldg(targets + row);
        valid = (t != ignore_index) && (t >= 0) && (t < V);
        if (valid) xt = __ldg(rp + t);
    }

    float m = CE_NEG_BIG, s = 0.0f;
    thread_partial(rp, V, lane, 32, m, s);
    warp_reduce_ms(m, s);
    if (lane == 0) loss[row] = ce_finalize(m, s, xt, valid);
}
"""

# ---------------------------------------------------------------------------
# Host launcher
# ---------------------------------------------------------------------------
HOST_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
""" + KERNEL_SRC + r"""

torch::Tensor ce_forward(torch::Tensor logits, torch::Tensor targets, int64_t ignore_index) {
    TORCH_CHECK(logits.is_cuda() && targets.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(logits.dim() == 2, "logits must be (B, V)");
    TORCH_CHECK(logits.scalar_type() == at::kFloat, "logits must be float32");
    TORCH_CHECK(targets.scalar_type() == at::kLong, "targets must be int64");
    TORCH_CHECK(logits.is_contiguous() && targets.is_contiguous(), "inputs must be contiguous");

    const at::cuda::CUDAGuard guard(logits.device());
    const int64_t B = logits.size(0);
    const int64_t V = logits.size(1);
    TORCH_CHECK(targets.numel() == B, "targets must have B elements");

    auto loss = torch::empty({B}, logits.options());
    if (B == 0) return loss;
    if (V == 0) { loss.zero_(); return loss; }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const float* lp = logits.data_ptr<float>();
    const ce_i64* tp = reinterpret_cast<const ce_i64*>(targets.data_ptr<int64_t>());
    float* op = loss.data_ptr<float>();

    if (V <= 2048) {
        const int64_t blocks = (B + 7) / 8;
        ce_warp_kernel<<<(unsigned)blocks, 256, 0, stream>>>(lp, tp, op, B, V, ignore_index);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return loss;
    }

    constexpr int BS = 256;
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;

    // Split the vocab across blocks only when there are too few rows to fill the GPU.
    int64_t splits = 1;
    if (B < 2LL * sms) {
        const int64_t want = (4LL * sms + B - 1) / B;
        int64_t cap = V / 4096; if (cap < 1) cap = 1;
        splits = want < cap ? want : cap;
        if (splits > 1024) splits = 1024;
        if (splits < 1) splits = 1;
    }
    int64_t seg_len = (V + splits - 1) / splits;
    seg_len = (seg_len + 3) & ~int64_t(3);          // keep 16B alignment across segments
    splits = (V + seg_len - 1) / seg_len;

    if (splits == 1) {
        dim3 grid((unsigned)B, 1);
        ce_block_kernel<BS><<<grid, BS, 0, stream>>>(lp, tp, op, nullptr, V, 1, V, ignore_index);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        auto part = torch::empty({B * splits * 2}, logits.options());
        float2* pp = reinterpret_cast<float2*>(part.data_ptr<float>());
        dim3 grid((unsigned)B, (unsigned)splits);
        ce_block_kernel<BS><<<grid, BS, 0, stream>>>(lp, tp, op, pp, V, (int)splits, seg_len, ignore_index);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        const int threads = 128;
        const int64_t blocks = (B + threads - 1) / threads;
        ce_combine_kernel<<<(unsigned)blocks, threads, 0, stream>>>(lp, tp, pp, op, B, V, (int)splits, ignore_index);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return loss;
}
"""

CPP_DECL = "torch::Tensor ce_forward(torch::Tensor logits, torch::Tensor targets, int64_t ignore_index);"

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        _ext = load_inline(
            name="fused_ce_online_lse_v1",
            cpp_sources=CPP_DECL,
            cuda_sources=HOST_SRC,
            functions=["ce_forward"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
            verbose=False,
        )
    return _ext


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        squeeze = False
        if logits.dim() == 1:  # unbatched (V,) with scalar target
            logits = logits.unsqueeze(0)
            targets = targets.reshape(1)
            squeeze = True
        if logits.dtype != torch.float32:
            logits = logits.float()
        if not logits.is_contiguous():
            logits = logits.contiguous()
        if targets.dtype != torch.int64:
            targets = targets.long()
        if not targets.is_contiguous():
            targets = targets.contiguous()
        out = _get_ext().ce_forward(logits, targets, -100)
        return out.squeeze(0) if squeeze else out

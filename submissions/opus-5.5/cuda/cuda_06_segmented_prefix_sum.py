import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_cpp_src = r"""
#include <torch/extension.h>
torch::Tensor scan_forward(torch::Tensor x);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>

#define FULL_MASK 0xffffffffu

// ---------------------------------------------------------------------------
// Large-N kernel: one CTA per row, 256 threads x 8 items = 2048-element tiles.
// Tile is staged through (double-buffered) shared memory so global loads and
// stores are fully coalesced (float4 when aligned). Each thread does a serial
// scan over 8 consecutive values in registers, then a warp-shuffle scan, then a
// CTA-level scan of warp totals. A running carry links consecutive tiles.
// ---------------------------------------------------------------------------
constexpr int BT_THREADS = 256;
constexpr int BT_ITEMS   = 8;
constexpr int BT_TILE    = BT_THREADS * BT_ITEMS;
constexpr int BT_WARPS   = BT_THREADS / 32;

template <bool VEC>
__global__ __launch_bounds__(BT_THREADS)
void row_scan_block_kernel(const float* __restrict__ x,
                           float* __restrict__ y,
                           int N)
{
    __shared__ __align__(16) float tile[2][BT_TILE];
    __shared__ float wsum[BT_WARPS];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t row = blockIdx.x;
    const float* __restrict__ xr = x + row * (size_t)N;
    float* __restrict__ yr       = y + row * (size_t)N;

    // XOR swizzle on float4 order -> conflict-free 128-bit smem accesses
    const int sw = (tid >> 2) & 1;

    float carry = 0.f;
    int buf = 0;

    for (int base = 0; base < N; base += BT_TILE, buf ^= 1) {
        const int rem = N - base;
        float* t = tile[buf];

        // ---- coalesced global -> smem ----
        if (VEC) {
            const float4* __restrict__ src = reinterpret_cast<const float4*>(xr + base);
            float4* t4 = reinterpret_cast<float4*>(t);
            const int rem4 = rem >> 2;
            #pragma unroll
            for (int k = 0; k < BT_ITEMS / 4; ++k) {
                const int i = tid + k * BT_THREADS;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (i < rem4) v = __ldg(src + i);
                t4[i] = v;
            }
        } else {
            #pragma unroll
            for (int k = 0; k < BT_ITEMS; ++k) {
                const int i = tid + k * BT_THREADS;
                t[i] = (i < rem) ? __ldg(xr + base + i) : 0.f;
            }
        }
        __syncthreads();

        // ---- blocked read: 8 consecutive values per thread ----
        float4* my4 = reinterpret_cast<float4*>(t + tid * BT_ITEMS);
        float4 qa = my4[sw];
        float4 qb = my4[sw ^ 1];
        float4 q0 = sw ? qb : qa;
        float4 q1 = sw ? qa : qb;

        float v0 = q0.x, v1 = q0.y, v2 = q0.z, v3 = q0.w;
        float v4 = q1.x, v5 = q1.y, v6 = q1.z, v7 = q1.w;

        // thread-serial inclusive scan
        v1 += v0; v2 += v1; v3 += v2; v4 += v3;
        v5 += v4; v6 += v5; v7 += v6;
        const float total = v7;

        // warp inclusive scan of thread totals
        float s = total;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float n = __shfl_up_sync(FULL_MASK, s, off);
            if (lane >= off) s += n;
        }
        float lane_excl = __shfl_up_sync(FULL_MASK, s, 1);
        if (lane == 0) lane_excl = 0.f;
        if (lane == 31) wsum[warp] = s;
        __syncthreads();

        // scan of warp totals by warp 0
        if (warp == 0) {
            float w = (lane < BT_WARPS) ? wsum[lane] : 0.f;
            #pragma unroll
            for (int off = 1; off < BT_WARPS; off <<= 1) {
                float n = __shfl_up_sync(FULL_MASK, w, off);
                if (lane >= off) w += n;
            }
            if (lane < BT_WARPS) wsum[lane] = w;
        }
        __syncthreads();

        const float warp_excl  = (warp > 0) ? wsum[warp - 1] : 0.f;
        const float tile_total = wsum[BT_WARPS - 1];
        const float prefix = carry + (warp_excl + lane_excl);

        v0 += prefix; v1 += prefix; v2 += prefix; v3 += prefix;
        v4 += prefix; v5 += prefix; v6 += prefix; v7 += prefix;

        float4 w0 = make_float4(v0, v1, v2, v3);
        float4 w1 = make_float4(v4, v5, v6, v7);
        my4[sw]     = sw ? w1 : w0;
        my4[sw ^ 1] = sw ? w0 : w1;
        __syncthreads();

        // ---- coalesced smem -> global ----
        if (VEC) {
            float4* __restrict__ dst = reinterpret_cast<float4*>(yr + base);
            const float4* t4 = reinterpret_cast<const float4*>(t);
            const int rem4 = rem >> 2;
            #pragma unroll
            for (int k = 0; k < BT_ITEMS / 4; ++k) {
                const int i = tid + k * BT_THREADS;
                if (i < rem4) dst[i] = t4[i];
            }
        } else {
            #pragma unroll
            for (int k = 0; k < BT_ITEMS; ++k) {
                const int i = tid + k * BT_THREADS;
                if (i < rem) yr[base + i] = t[i];
            }
        }
        carry += tile_total;
        // No trailing barrier needed: next tile uses the other smem buffer,
        // and wsum reads above all precede the barrier at the next tile's load.
    }
}

// ---------------------------------------------------------------------------
// Small-N kernel: one warp per row (8 rows per CTA). Coalesced lane-strided
// loads, shuffle scan per 32-chunk, carry broadcast from lane 31.
// ---------------------------------------------------------------------------
constexpr int WR_THREADS = 256;
constexpr int WR_ROWS    = WR_THREADS / 32;

__global__ __launch_bounds__(WR_THREADS)
void row_scan_warp_kernel(const float* __restrict__ x,
                          float* __restrict__ y,
                          int N, long long rows)
{
    const int lane = threadIdx.x & 31;
    const long long row = (long long)blockIdx.x * WR_ROWS + (threadIdx.x >> 5);
    if (row >= rows) return;   // whole warp exits uniformly

    const float* __restrict__ xr = x + (size_t)row * (size_t)N;
    float* __restrict__ yr       = y + (size_t)row * (size_t)N;

    float carry = 0.f;
    for (int base = 0; base < N; base += 128) {
        float a[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = base + k * 32 + lane;
            a[k] = (idx < N) ? __ldg(xr + idx) : 0.f;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float s = a[k];
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float n = __shfl_up_sync(FULL_MASK, s, off);
                if (lane >= off) s += n;
            }
            s += carry;
            const int idx = base + k * 32 + lane;
            if (idx < N) yr[idx] = s;
            carry = __shfl_sync(FULL_MASK, s, 31);
        }
    }
}

torch::Tensor scan_forward(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(x.dim() >= 1, "input must have at least 1 dim");

    auto xc = x.contiguous();
    auto y = torch::empty_like(xc);
    if (xc.numel() == 0) return y;

    const int64_t N64 = xc.size(-1);
    TORCH_CHECK(N64 < (int64_t)INT_MAX, "last dim too large");
    const int N = (int)N64;
    const long long rows = (long long)(xc.numel() / N64);

    const c10::cuda::CUDAGuard guard(xc.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const float* xp = xc.data_ptr<float>();
    float* yp = y.data_ptr<float>();

    if (N <= 512) {
        const long long blocks = (rows + WR_ROWS - 1) / WR_ROWS;
        row_scan_warp_kernel<<<(unsigned)blocks, WR_THREADS, 0, stream>>>(xp, yp, N, rows);
    } else {
        const bool vec = ((N & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(xp) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(yp) & 15) == 0);
        if (vec)
            row_scan_block_kernel<true><<<(unsigned)rows, BT_THREADS, 0, stream>>>(xp, yp, N);
        else
            row_scan_block_kernel<false><<<(unsigned)rows, BT_THREADS, 0, stream>>>(xp, yp, N);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""

_ext = load_inline(
    name="batched_row_scan_ext_v1",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["scan_forward"],
    extra_cuda_cflags=["-O3", "-lineinfo"],
    extra_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 0:
            return x.clone()
        orig_dtype = x.dtype
        xf = x if x.dtype == torch.float32 else x.float()
        if not xf.is_contiguous():
            xf = xf.contiguous()
        out = _ext.scan_forward(xf)
        if out.dtype != orig_dtype:
            out = out.to(orig_dtype)
        return out

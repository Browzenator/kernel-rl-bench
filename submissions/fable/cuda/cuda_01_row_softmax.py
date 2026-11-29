"""
Row-wise numerically stable softmax backed by custom CUDA kernels (load_inline).

Note: written without access to a GPU toolchain, so this file has not been
compiled or benchmarked by its author.

Design (one fused kernel launch per forward, no temporaries on the device):
  * 32 < N <= 11008 : one block per row. The row is read from global memory
    exactly once (128-bit float4 loads when 16-byte alignment allows) into a
    bank-conflict-free SoA shared-memory tile, while the max is tracked in
    registers. Max and sum are reduced with warp shuffles. exp(x - max) is
    computed in place in the tile and the normalised result is written once.
    => 1 global read + 1 global write per element, 1 expf per element.
  * N <= 32         : one thread per row (no block-per-row overhead for tiny rows).
  * N > 11008       : one block per row, 3 coalesced streaming passes, no tile.
Arbitrary B / N (non power of two, not multiple of 4/32) are handled through
scalar head/tail loops around the vectorised body.
"""
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
#include <cmath>

#define SMEM_MAX_N   11008      // 44032 B tile + 256 B scratch < 48 KB default limit
#define SMALL_MAX_N  32

// --------------------------------------------------------------------------
// Warp / block reductions (warp shuffles + tiny shared scratch across warps)
// --------------------------------------------------------------------------
template <bool IS_MAX>
__device__ __forceinline__ float warp_reduce(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float t = __shfl_down_sync(0xffffffffu, v, o);
        v = IS_MAX ? fmaxf(v, t) : (v + t);
    }
    return v;
}

// blockDim.x must be a multiple of 32 and <= 1024. `scratch` holds 32 floats
// and must not be shared with another reduction (avoids read/write races).
template <bool IS_MAX>
__device__ __forceinline__ float block_reduce(float v, float* scratch)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;

    v = warp_reduce<IS_MAX>(v);
    if (nw == 1) return __shfl_sync(0xffffffffu, v, 0);

    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < nw) ? scratch[lane] : (IS_MAX ? -INFINITY : 0.0f);
        v = warp_reduce<IS_MAX>(v);
        if (lane == 0) scratch[0] = v;
    }
    __syncthreads();
    return scratch[0];
}

// --------------------------------------------------------------------------
// Main kernel: one block per row, row cached in a shared-memory tile.
// --------------------------------------------------------------------------
__global__ void softmax_rows_smem(const float* __restrict__ x,
                                  float* __restrict__ y,
                                  const int N)
{
    extern __shared__ float buf[];      // N floats (SoA tile of the row)
    __shared__ float red[64];           // [0,32): max scratch, [32,64): sum scratch

    const int tid = threadIdx.x;
    const int T   = blockDim.x;

    const size_t off = (size_t)blockIdx.x * (size_t)N;
    const float* xr = x + off;
    float*       yr = y + off;

    // Split the row into: scalar head (until 16B alignment), float4 body, scalar tail.
    // The vector path needs input and output rows to share the same alignment phase.
    const uintptr_t xa = (uintptr_t)xr;
    const uintptr_t ya = (uintptr_t)yr;
    int head = N;
    int nvec = 0;
    if ((((xa ^ ya) & 15) == 0) && ((xa & 3) == 0)) {
        head = (int)(((16 - (xa & 15)) & 15) >> 2);
        head = (head < N) ? head : N;
        nvec = (N - head) >> 2;
    }
    const int nv4 = nvec << 2;
    const int nsc = N - nv4;            // scalar elements (head + tail)

    // SoA tile layout: [c0 | c1 | c2 | c3 | scalars]  -> consecutive threads hit
    // consecutive words in every access => no shared-memory bank conflicts.
    float* const b0 = buf;
    float* const b1 = buf + nvec;
    float* const b2 = buf + 2 * nvec;
    float* const b3 = buf + 3 * nvec;
    float* const bs = buf + nv4;

    const float4* xv = reinterpret_cast<const float4*>(xr + head);
    float4*       yv = reinterpret_cast<float4*>(yr + head);

    // ---- pass 1: single coalesced global read -> tile, running max ----
    float m = -INFINITY;
    for (int j = tid; j < nvec; j += T) {
        const float4 v = xv[j];
        b0[j] = v.x; b1[j] = v.y; b2[j] = v.z; b3[j] = v.w;
        m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    for (int k = tid; k < nsc; k += T) {
        const int i = k + ((k >= head) ? nv4 : 0);
        const float v = xr[i];
        bs[k] = v;
        m = fmaxf(m, v);
    }
    m = block_reduce<true>(m, red);

    // ---- pass 2: exp(x - max) in place in the tile, running sum ----
    float s = 0.0f;
    for (int j = tid; j < nvec; j += T) {
        const float e0 = expf(b0[j] - m);
        const float e1 = expf(b1[j] - m);
        const float e2 = expf(b2[j] - m);
        const float e3 = expf(b3[j] - m);
        b0[j] = e0; b1[j] = e1; b2[j] = e2; b3[j] = e3;
        s += (e0 + e1) + (e2 + e3);
    }
    for (int k = tid; k < nsc; k += T) {
        const float e = expf(bs[k] - m);
        bs[k] = e;
        s += e;
    }
    s = block_reduce<false>(s, red + 32);
    const float inv = 1.0f / s;         // s >= 1 for finite rows (max term is exp(0))

    // ---- pass 3: single coalesced global write ----
    for (int j = tid; j < nvec; j += T) {
        yv[j] = make_float4(b0[j] * inv, b1[j] * inv, b2[j] * inv, b3[j] * inv);
    }
    for (int k = tid; k < nsc; k += T) {
        const int i = k + ((k >= head) ? nv4 : 0);
        yr[i] = bs[k] * inv;
    }
}

// --------------------------------------------------------------------------
// Tiny rows: one thread per row.
// --------------------------------------------------------------------------
__global__ void softmax_rows_small(const float* __restrict__ x,
                                   float* __restrict__ y,
                                   const int N,
                                   const long long B)
{
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= B) return;
    const float* xr = x + r * N;
    float*       yr = y + r * N;

    float m = -INFINITY;
    for (int i = 0; i < N; ++i) m = fmaxf(m, xr[i]);
    float s = 0.0f;
    for (int i = 0; i < N; ++i) {
        const float e = expf(xr[i] - m);
        yr[i] = e;
        s += e;
    }
    const float inv = 1.0f / s;
    for (int i = 0; i < N; ++i) yr[i] *= inv;
}

// --------------------------------------------------------------------------
// Very wide rows (do not fit the tile): one block per row, streaming passes.
// --------------------------------------------------------------------------
__global__ void softmax_rows_large(const float* __restrict__ x,
                                   float* __restrict__ y,
                                   const long long N)
{
    __shared__ float red[64];
    const long long tid = threadIdx.x;
    const long long T   = blockDim.x;
    const size_t off = (size_t)blockIdx.x * (size_t)N;
    const float* xr = x + off;
    float*       yr = y + off;

    float m = -INFINITY;
    for (long long i = tid; i < N; i += T) m = fmaxf(m, xr[i]);
    m = block_reduce<true>(m, red);

    float s = 0.0f;
    for (long long i = tid; i < N; i += T) s += expf(xr[i] - m);
    s = block_reduce<false>(s, red + 32);
    const float inv = 1.0f / s;

    for (long long i = tid; i < N; i += T) yr[i] = expf(xr[i] - m) * inv;
}

// --------------------------------------------------------------------------
// Host entry point
// --------------------------------------------------------------------------
torch::Tensor row_softmax_cuda(const torch::Tensor& x)
{
    TORCH_CHECK(x.is_cuda(), "row_softmax_cuda: input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "row_softmax_cuda: input must be float32");
    TORCH_CHECK(x.is_contiguous(), "row_softmax_cuda: input must be contiguous");

    torch::Tensor y = torch::empty(x.sizes(), x.options());
    const int64_t numel = x.numel();
    if (numel == 0) return y;

    const int64_t N = (x.dim() == 0) ? 1 : x.size(-1);
    const int64_t B = numel / N;
    TORCH_CHECK(B <= (int64_t)INT_MAX, "row_softmax_cuda: too many rows");

    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const float* xp = x.data_ptr<float>();
    float*       yp = y.data_ptr<float>();

    if (N <= SMALL_MAX_N) {
        const int threads = 256;
        const int64_t blocks = (B + threads - 1) / threads;
        softmax_rows_small<<<(unsigned int)blocks, threads, 0, stream>>>(
            xp, yp, (int)N, (long long)B);
    } else if (N <= SMEM_MAX_N) {
        // ~16 elements (4 float4) per thread, whole warps, 32..512 threads.
        int threads = (int)((((N + 15) / 16) + 31) / 32) * 32;
        if (threads < 32)  threads = 32;
        if (threads > 512) threads = 512;
        const size_t smem = (size_t)N * sizeof(float);
        softmax_rows_smem<<<(unsigned int)B, threads, smem, stream>>>(xp, yp, (int)N);
    } else {
        softmax_rows_large<<<(unsigned int)B, 1024, 0, stream>>>(xp, yp, (long long)N);
    }

    const cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "row_softmax_cuda launch failed: ", cudaGetErrorString(err));
    return y;
}
"""

_CPP_SRC = r"""
torch::Tensor row_softmax_cuda(const torch::Tensor& x);
"""

_EXT = None


def _load_ext():
    global _EXT
    if _EXT is None:
        _EXT = load_inline(
            name="cuda_01_row_softmax_ext_v1",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["row_softmax_cuda"],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _EXT


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        _load_ext()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ext = _EXT if _EXT is not None else _load_ext()

        # Fast path: contiguous float32 CUDA tensor -> single fused kernel launch.
        if x.is_cuda and x.dtype == torch.float32 and x.is_contiguous():
            return ext.row_softmax_cuda(x)

        # Generic path: normalise layout / dtype / device, still using the custom kernel.
        orig_device, orig_dtype = x.device, x.dtype
        xc = x.to(device="cuda", dtype=torch.float32).contiguous()
        y = ext.row_softmax_cuda(xc)
        if orig_dtype.is_floating_point and orig_dtype != torch.float32:
            y = y.to(orig_dtype)
        if y.device != orig_device:
            y = y.to(orig_device)
        return y

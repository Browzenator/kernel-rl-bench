import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# -----------------------------------------------------------------------------
# Batched inclusive prefix sum (cumsum over the last dim) -- custom CUDA scan.
#
# One CUDA block per row. A row is cut into 4-float "chunks"; thread t of the
# block owns chunks {t, t+T, t+2T, ...} (M of them, all kept in registers), so
# every warp-level load/store instruction is one fully coalesced 512-byte
# float4 access. Three scan levels, a single read pass and a single write pass:
#   1. in-register serial scan of the 4 floats of each chunk
#   2. warp scan of the chunk totals with __shfl_up_sync (M independent scans
#      interleaved for ILP)
#   3. block scan of the per-warp totals (M*W values) done by warp 0 with
#      shuffles through a tiny shared-memory buffer, plus a running carry
# Rows whose length / address is not float4-aligned are handled by shifting the
# chunk grid to the 16-byte boundary and doing the (at most two) partial chunks
# with bounds-checked scalar accesses. Rows longer than one block pass loop
# with a carry (multi-pass scan), so any N works.
#
# Verification note: the kernel was compiled with nvcc 13.0 (sm_80) and its
# exact source was checked against a sequential reference under a CPU
# thread-level emulator (many N / alignments / multi-pass); it has not been
# timed or executed on a physical GPU in the authoring environment.
# -----------------------------------------------------------------------------

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>

#define PS_FULL 0xffffffffu

template <int M, bool FAST>
__global__ void prefix_scan_kernel(const float* __restrict__ x,
                                   float* __restrict__ y,
                                   const int N)
{
    // [m*W + w] : warp totals -> exclusive block offsets ; [M*32] : carry
    __shared__ float sm[M * 32 + 1];

    const int T    = blockDim.x;          // always a multiple of 32
    const int W    = T >> 5;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const size_t roff = (size_t)blockIdx.x * (size_t)N;
    const float* xr = x + roff;
    float*       yr = y + roff;

    // Shift the chunk grid so that chunk boundaries are 16-byte aligned.
    // FAST: host guarantees every row of x and y starts 16-byte aligned and
    // N % 4 == 0, so a == 0 and every chunk is either full or out of range.
    const int  a      = FAST ? 0 : (int)((reinterpret_cast<uintptr_t>(xr) >> 2) & 3);
    const bool vstore = FAST ? true : (((int)((reinterpret_cast<uintptr_t>(yr) >> 2) & 3)) == a);
    const int  C      = (N + a + 3) >> 2;          // chunks in this row

    float carry = 0.0f;

    for (int base = 0; base < C; base += M * T) {
        float4 v[M];
        float  e[M];

        // ---- coalesced load + in-register scan of each 4-float chunk -------
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const int lo = ((base + m * T + tid) << 2) - a;
            float4 q;
            if (FAST) {
                q = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (lo < N) q = *reinterpret_cast<const float4*>(xr + lo);
            } else if (lo >= 0 && lo + 4 <= N) {
                q = *reinterpret_cast<const float4*>(xr + lo);
            } else {
                q.x = ((unsigned)(lo    ) < (unsigned)N) ? xr[lo    ] : 0.0f;
                q.y = ((unsigned)(lo + 1) < (unsigned)N) ? xr[lo + 1] : 0.0f;
                q.z = ((unsigned)(lo + 2) < (unsigned)N) ? xr[lo + 2] : 0.0f;
                q.w = ((unsigned)(lo + 3) < (unsigned)N) ? xr[lo + 3] : 0.0f;
            }
            q.y += q.x;
            q.z += q.y;
            q.w += q.z;
            v[m] = q;
        }

        // ---- warp-level exclusive scan of chunk totals (shuffles) ----------
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float t = __shfl_up_sync(PS_FULL, v[m].w, 1);
            e[m] = (lane != 0) ? t : 0.0f;
        }
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float t = __shfl_up_sync(PS_FULL, e[m], d);
                if (lane >= d) e[m] += t;
            }
        }
        if (lane == 31) {
            #pragma unroll
            for (int m = 0; m < M; ++m) sm[m * W + warp] = e[m] + v[m].w;
        }
        __syncthreads();

        // ---- block-level scan of the M*W warp totals (warp 0 only) ---------
        if (warp == 0) {
            float c = carry;
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float w  = (lane < W) ? sm[m * W + lane] : 0.0f;
                const float t0 = __shfl_up_sync(PS_FULL, w, 1);
                float ex = (lane != 0) ? t0 : 0.0f;
                #pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const float t = __shfl_up_sync(PS_FULL, ex, d);
                    if (lane >= d) ex += t;
                }
                const float tot = __shfl_sync(PS_FULL, ex + w, 31);
                if (lane < W) sm[m * W + lane] = c + ex;
                c += tot;
            }
            if (lane == 0) sm[M * 32] = c;
        }
        __syncthreads();

        // ---- add offsets, coalesced store --------------------------------
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float off = sm[m * W + warp] + e[m];
            const int lo = ((base + m * T + tid) << 2) - a;
            float4 q = v[m];
            q.x += off;
            q.y += off;
            q.z += off;
            q.w += off;
            if (FAST) {
                if (lo < N) *reinterpret_cast<float4*>(yr + lo) = q;
            } else if (lo >= 0 && lo + 4 <= N) {
                if (vstore) {
                    *reinterpret_cast<float4*>(yr + lo) = q;
                } else {
                    yr[lo    ] = q.x;
                    yr[lo + 1] = q.y;
                    yr[lo + 2] = q.z;
                    yr[lo + 3] = q.w;
                }
            } else {
                if ((unsigned)(lo    ) < (unsigned)N) yr[lo    ] = q.x;
                if ((unsigned)(lo + 1) < (unsigned)N) yr[lo + 1] = q.y;
                if ((unsigned)(lo + 2) < (unsigned)N) yr[lo + 2] = q.z;
                if ((unsigned)(lo + 3) < (unsigned)N) yr[lo + 3] = q.w;
            }
        }

        carry = sm[M * 32];   // read before warp 0 can overwrite it (next sync)
    }
}

torch::Tensor batched_prefix_sum(torch::Tensor x_in)
{
    TORCH_CHECK(x_in.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x_in.scalar_type() == torch::kFloat32, "input must be float32");

    torch::Tensor x = x_in.contiguous();
    torch::Tensor y = torch::empty(x.sizes(), x.options());

    if (x.dim() == 0 || x.numel() == 0) {
        if (x.numel() != 0) y.copy_(x);
        return y;
    }

    const int64_t N64 = x.size(x.dim() - 1);
    const int64_t B64 = x.numel() / N64;
    TORCH_CHECK(N64 < (int64_t)2000000000, "last dimension too large");
    TORCH_CHECK(B64 < (int64_t)2147483647, "too many rows");
    const int N = (int)N64;

    const float* xp = x.data_ptr<float>();
    float*       yp = y.data_ptr<float>();

    // Worst-case number of 4-float chunks per row (grid shift is 0 when every
    // row starts on a 16-byte boundary).
    const bool aligned = ((reinterpret_cast<uintptr_t>(xp) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(yp) & 15) == 0) && ((N64 & 3) == 0);
    const int64_t C = aligned ? (N64 >> 2) : ((N64 + 6) >> 2);

    int M;
    if      (C <= 256)  M = 1;
    else if (C <= 512)  M = 2;
    else if (C <= 1024) M = 4;
    else if (C <= 2048) M = 8;
    else                M = 16;

    int64_t per = (C + M - 1) / M;        // chunks per tile
    int64_t T64 = ((per + 31) / 32) * 32; // threads, multiple of 32
    if (T64 < 32)   T64 = 32;
    if (T64 > 1024) T64 = 1024;           // longer rows: multi-pass with carry
    const int T = (int)T64;

    c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    const dim3 grid((unsigned)B64);
    const dim3 block((unsigned)T);

    if (aligned) {
        switch (M) {
            case 1:  prefix_scan_kernel<1, true> <<<grid, block, 0, stream>>>(xp, yp, N); break;
            case 2:  prefix_scan_kernel<2, true> <<<grid, block, 0, stream>>>(xp, yp, N); break;
            case 4:  prefix_scan_kernel<4, true> <<<grid, block, 0, stream>>>(xp, yp, N); break;
            case 8:  prefix_scan_kernel<8, true> <<<grid, block, 0, stream>>>(xp, yp, N); break;
            default: prefix_scan_kernel<16, true><<<grid, block, 0, stream>>>(xp, yp, N); break;
        }
    } else {
        switch (M) {
            case 1:  prefix_scan_kernel<1, false> <<<grid, block, 0, stream>>>(xp, yp, N); break;
            case 2:  prefix_scan_kernel<2, false> <<<grid, block, 0, stream>>>(xp, yp, N); break;
            case 4:  prefix_scan_kernel<4, false> <<<grid, block, 0, stream>>>(xp, yp, N); break;
            case 8:  prefix_scan_kernel<8, false> <<<grid, block, 0, stream>>>(xp, yp, N); break;
            default: prefix_scan_kernel<16, false><<<grid, block, 0, stream>>>(xp, yp, N); break;
        }
    }
    return y;
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
torch::Tensor batched_prefix_sum(torch::Tensor x_in);
"""

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        _ext = load_inline(
            name="cuda06_batched_prefix_scan_ext_v1",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["batched_prefix_sum"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _ext


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._fn = _get_ext().batched_prefix_sum

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._fn(x)

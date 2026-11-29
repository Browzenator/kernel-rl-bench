import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

at::Tensor tiled_gemm_bias_gelu_cuda(
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& bias);
"""


_CUDA_SOURCE = r"""
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>

namespace {

constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16;
constexpr int THREADS = 128;

// The common path accumulates in FP32. Revisit only entries where an
// intermediate overflowed, so cancellation can still produce a finite result.
__device__ __noinline__ float recover_overflow(
    const float* a, const float* b, float bias,
    int64_t row, int64_t col, int64_t k, int64_t n) {
    double sum = 0.0;
    for (int64_t p = 0; p < k; ++p) {
        sum = fma(static_cast<double>(a[row * k + p]),
                  static_cast<double>(b[p * n + col]), sum);
    }
    const double value = sum + static_cast<double>(bias);
    return static_cast<float>(fmin(fmax(value, -double(FLT_MAX)),
                                   double(FLT_MAX)));
}

__device__ __forceinline__ float epilogue(
    float acc, float bias, const float* a, const float* b,
    int64_t row, int64_t col, int64_t k, int64_t n) {
    float x = acc + bias;
    if (!isfinite(x)) {
        x = recover_overflow(a, b, bias, row, col, k, n);
    }

    // At these bounds the tanh factor has already rounded to +/-1 in FP32.
    if (fabsf(x) >= 10.0f) {
        return x > 0.0f ? x : -0.0f;
    }
    const float cube = (x * x) * x;
    const float arg = 0.7978845608028654f * fmaf(0.044715f, cube, x);
    return (0.5f * x) * (1.0f + tanhf(arg));
}

template <bool FullTiles>
__global__ __launch_bounds__(THREADS) void gemm_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t m, int64_t n, int64_t k,
    int64_t tiles_n, int64_t tile_count) {

    // Padding keeps adjacent A rows in distinct shared-memory banks.
    __shared__ __align__(16) float tile_a[BM][BK + 4];
    __shared__ float4 tile_b[BK][BN / 4];

    const int tid = threadIdx.x;
    const int thread_row = tid / 16;
    const int thread_col = tid % 16;

    for (int64_t tile = blockIdx.x; tile < tile_count; tile += gridDim.x) {
        const int64_t row0 = (tile / tiles_n) * BM;
        const int64_t col0 = (tile % tiles_n) * BN;
        float acc[8][4] = {};

        for (int64_t k0 = 0; k0 < k; k0 += BK) {
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int group = tid + t * THREADS;
                const int ar = group / (BK / 4);
                const int ak = (group % (BK / 4)) * 4;
                const int bk = group / (BN / 4);
                const int bc = (group % (BN / 4)) * 4;

                if (FullTiles) {
                    *reinterpret_cast<float4*>(&tile_a[ar][ak]) =
                        *reinterpret_cast<const float4*>(
                            a + (row0 + ar) * k + k0 + ak);
                    tile_b[bk][bc / 4] =
                        *reinterpret_cast<const float4*>(
                            b + (k0 + bk) * n + col0 + bc);
                } else {
                    float bv[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        tile_a[ar][ak + j] =
                            (row0 + ar < m && k0 + ak + j < k)
                            ? a[(row0 + ar) * k + k0 + ak + j] : 0.0f;
                        bv[j] = (k0 + bk < k && col0 + bc + j < n)
                            ? b[(k0 + bk) * n + col0 + bc + j] : 0.0f;
                    }
                    tile_b[bk][bc / 4] =
                        make_float4(bv[0], bv[1], bv[2], bv[3]);
                }
            }
            __syncthreads();

            #pragma unroll
            for (int p = 0; p < BK; ++p) {
                const float4 bv = tile_b[p][thread_col];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float av = tile_a[thread_row + 8 * i][p];
                    acc[i][0] = fmaf(av, bv.x, acc[i][0]);
                    acc[i][1] = fmaf(av, bv.y, acc[i][1]);
                    acc[i][2] = fmaf(av, bv.z, acc[i][2]);
                    acc[i][3] = fmaf(av, bv.w, acc[i][3]);
                }
            }
            __syncthreads();
        }

        const int64_t col = col0 + 4 * thread_col;
        float biases[4];
        if (FullTiles) {
            const float4 v = *reinterpret_cast<const float4*>(bias + col);
            biases[0] = v.x;
            biases[1] = v.y;
            biases[2] = v.z;
            biases[3] = v.w;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                biases[j] = col + j < n ? bias[col + j] : 0.0f;
            }
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t row = row0 + thread_row + 8 * i;
            if (FullTiles || row < m) {
                float values[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (FullTiles || col + j < n) {
                        values[j] = epilogue(acc[i][j], biases[j], a, b,
                                             row, col + j, k, n);
                        if (!FullTiles) {
                            out[row * n + col + j] = values[j];
                        }
                    }
                }
                if (FullTiles) {
                    *reinterpret_cast<float4*>(out + row * n + col) =
                        make_float4(values[0], values[1], values[2], values[3]);
                }
            }
        }
    }
}

}  // namespace

at::Tensor tiled_gemm_bias_gelu_cuda(
    const at::Tensor& a, const at::Tensor& b, const at::Tensor& bias) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && bias.is_cuda(),
                "a, b, and bias must be CUDA tensors");
    TORCH_CHECK(a.device() == b.device() && a.device() == bias.device(),
                "a, b, and bias must be on the same CUDA device");
    TORCH_CHECK(a.scalar_type() == at::kFloat &&
                b.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat, "expected float32 tensors");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && bias.is_contiguous(),
                "expected contiguous tensors");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && bias.dim() == 1,
                "expected a[M,K], b[K,N], and bias[N]");
    TORCH_CHECK(a.size(1) == b.size(0) && b.size(1) == bias.size(0),
                "incompatible GEMM or bias dimensions");

    const c10::cuda::CUDAGuard guard(a.device());
    const int64_t m = a.size(0), k = a.size(1), n = b.size(1);
    auto out = at::empty({m, n}, a.options());
    if (m == 0 || n == 0) {
        return out;
    }

    const float* ap = a.data_ptr<float>();
    const float* bp = b.data_ptr<float>();
    const float* vp = bias.data_ptr<float>();
    float* op = out.data_ptr<float>();
    const uintptr_t addresses = reinterpret_cast<uintptr_t>(ap) |
                                reinterpret_cast<uintptr_t>(bp) |
                                reinterpret_cast<uintptr_t>(vp) |
                                reinterpret_cast<uintptr_t>(op);
    const bool full_tiles = (m % BM == 0 && n % BN == 0 && k % BK == 0 &&
                             (addresses & 15u) == 0);
    const int64_t tiles_n = 1 + (n - 1) / BN;
    const int64_t tile_count = (1 + (m - 1) / BM) * tiles_n;
    const int blocks = static_cast<int>(std::min<int64_t>(tile_count, 65535));
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(a.get_device());

    if (full_tiles) {
        gemm_kernel<true><<<blocks, THREADS, 0, stream>>>(
            ap, bp, vp, op, m, n, k, tiles_n, tile_count);
    } else {
        gemm_kernel<false><<<blocks, THREADS, 0, stream>>>(
            ap, bp, vp, op, m, n, k, tiles_n, tile_count);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


_ext = load_inline(
    name="cuda_03_tiled_gemm_bias_gelu_ext",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["tiled_gemm_bias_gelu_cuda"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True,
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        return _ext.tiled_gemm_bias_gelu_cuda(a, b, bias)

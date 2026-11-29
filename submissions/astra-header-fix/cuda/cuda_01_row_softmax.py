from functools import lru_cache

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor row_softmax_cuda(torch::Tensor x);
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr unsigned kMask = 0xffffffffu;

template <bool Maximum, typename T>
__device__ __forceinline__ T combine(T a, T b) {
    if constexpr (Maximum) {
        return a > b ? a : b;
    } else {
        return a + b;
    }
}

template <bool Maximum, typename T>
__device__ __forceinline__ T warp_reduce(T value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = combine<Maximum>(
            value, __shfl_down_sync(kMask, value, offset));
    }
    return value;  // Lane zero holds the reduction.
}

template <bool Maximum, typename T>
__device__ __forceinline__ T block_reduce(T value, T* partial) {
    const int lane = threadIdx.x & 31;
    value = warp_reduce<Maximum>(value);
    if (lane == 0) {
        partial[threadIdx.x >> 5] = value;
    }
    __syncthreads();

    // Replicate the eight warp results in each warp to broadcast the
    // block result without a second block-wide barrier.
    value = partial[lane & (kWarps - 1)];
    #pragma unroll
    for (int offset = kWarps / 2; offset > 0; offset >>= 1) {
        value = combine<Maximum>(
            value, __shfl_down_sync(kMask, value, offset));
    }
    return __shfl_sync(kMask, value, 0);
}

template <int Items>
__global__ void small_rows(
    const float* __restrict__ x, float* __restrict__ y,
    int64_t rows, int width) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t first = int64_t(blockIdx.x) * kWarps + warp;
    const int64_t step = int64_t(gridDim.x) * kWarps;

    for (int64_t row = first; row < rows; row += step) {
        const int64_t base = row * width;
        float values[Items];
        float maximum = -CUDART_INF_F;

        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int col = lane + 32 * i;
            values[i] = col < width ? x[base + col] : -CUDART_INF_F;
            maximum = fmaxf(maximum, values[i]);
        }
        maximum = __shfl_sync(kMask, warp_reduce<true>(maximum), 0);

        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            values[i] = __expf(values[i] - maximum);
            sum += values[i];
        }
        const float inv = 1.0f /
            __shfl_sync(kMask, warp_reduce<false>(sum), 0);

        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int col = lane + 32 * i;
            if (col < width) {
                y[base + col] = values[i] * inv;
            }
        }
    }
}

template <int Vec>
struct alignas(Vec * sizeof(float)) Pack {
    float element[Vec];
};

template <int Vec, int Items, bool Full = false>
__global__ void cached_rows(
    const Pack<Vec>* __restrict__ x, Pack<Vec>* __restrict__ y,
    int64_t rows, int packs) {
    __shared__ float max_partial[kWarps];
    __shared__ float sum_partial[kWarps];

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * packs;
        Pack<Vec> values[Items];
        float maximum = -CUDART_INF_F;

        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int col = threadIdx.x + i * kThreads;
            if (Full || col < packs) {
                values[i] = x[base + col];
            } else {
                #pragma unroll
                for (int j = 0; j < Vec; ++j) {
                    values[i].element[j] = -CUDART_INF_F;
                }
            }
            #pragma unroll
            for (int j = 0; j < Vec; ++j) {
                maximum = fmaxf(maximum, values[i].element[j]);
            }
        }
        maximum = block_reduce<true>(maximum, max_partial);

        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            #pragma unroll
            for (int j = 0; j < Vec; ++j) {
                const float e = __expf(values[i].element[j] - maximum);
                values[i].element[j] = e;
                sum += e;
            }
        }
        const float inv = 1.0f / block_reduce<false>(sum, sum_partial);

        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int col = threadIdx.x + i * kThreads;
            if (Full || col < packs) {
                #pragma unroll
                for (int j = 0; j < Vec; ++j) {
                    values[i].element[j] *= inv;
                }
                y[base + col] = values[i];
            }
        }
    }
}

template <int Vec>
void launch_cached(const float* input, float* output, int64_t rows,
                   int width, int blocks, cudaStream_t stream) {
    const auto* x = reinterpret_cast<const Pack<Vec>*>(input);
    auto* y = reinterpret_cast<Pack<Vec>*>(output);
    const int packs = width / Vec;

    if (packs == 4 * kThreads) {
        cached_rows<Vec, 4, true><<<blocks, kThreads, 0, stream>>>(x, y, rows, packs);
    } else if (packs == 8 * kThreads) {
        cached_rows<Vec, 8, true><<<blocks, kThreads, 0, stream>>>(x, y, rows, packs);
    } else if (packs <= kThreads) {
        cached_rows<Vec, 1><<<blocks, kThreads, 0, stream>>>(x, y, rows, packs);
    } else if (packs <= 2 * kThreads) {
        cached_rows<Vec, 2><<<blocks, kThreads, 0, stream>>>(x, y, rows, packs);
    } else if (packs <= 4 * kThreads) {
        cached_rows<Vec, 4><<<blocks, kThreads, 0, stream>>>(x, y, rows, packs);
    } else if (packs <= 8 * kThreads) {
        cached_rows<Vec, 8><<<blocks, kThreads, 0, stream>>>(x, y, rows, packs);
    } else if constexpr (Vec == 1) {
        if (packs <= 16 * kThreads) {
            cached_rows<1, 16><<<blocks, kThreads, 0, stream>>>(x, y, rows, packs);
        } else {
            cached_rows<1, 32><<<blocks, kThreads, 0, stream>>>(x, y, rows, packs);
        }
    }
}

// Width-independent path. Double accumulation preserves small contributions
// even when a single thread processes a very long stretch of the row.
__global__ void wide_rows(
    const float* __restrict__ x, float* __restrict__ y,
    int64_t rows, int64_t width) {
    __shared__ float max_partial[kWarps];
    __shared__ double sum_partial[kWarps];

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * width;
        float maximum = -CUDART_INF_F;
        for (int64_t col = threadIdx.x; col < width; col += kThreads) {
            maximum = fmaxf(maximum, x[base + col]);
        }
        maximum = block_reduce<true>(maximum, max_partial);

        double sum = 0.0;
        for (int64_t col = threadIdx.x; col < width; col += kThreads) {
            sum += static_cast<double>(__expf(x[base + col] - maximum));
        }
        const float inv = static_cast<float>(
            1.0 / block_reduce<false>(sum, sum_partial));

        for (int64_t col = threadIdx.x; col < width; col += kThreads) {
            y[base + col] = __expf(x[base + col] - maximum) * inv;
        }
    }
}

}  // namespace

torch::Tensor row_softmax_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "expected a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "expected float32");
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(),
                "expected a contiguous 2D tensor");

    const c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    const int64_t rows = x.size(0);
    const int64_t width = x.size(1);
    if (rows == 0 || width == 0) {
        return y;
    }

    const float* input = x.data_ptr<float>();
    float* output = y.data_ptr<float>();
    const auto stream = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
    const int blocks = static_cast<int>(std::min<int64_t>(rows, 65535));

    if (width <= 128) {
        const int grid = static_cast<int>(
            std::min<int64_t>((rows - 1) / kWarps + 1, 65535));
        const int n = static_cast<int>(width);
        if (n <= 32) {
            small_rows<1><<<grid, kThreads, 0, stream>>>(input, output, rows, n);
        } else if (n <= 64) {
            small_rows<2><<<grid, kThreads, 0, stream>>>(input, output, rows, n);
        } else {
            small_rows<4><<<grid, kThreads, 0, stream>>>(input, output, rows, n);
        }
    } else if (width <= 8192) {
        const auto addresses = reinterpret_cast<std::uintptr_t>(input) |
                               reinterpret_cast<std::uintptr_t>(output);
        if (width >= 1024 && width % 4 == 0 && (addresses & 15u) == 0) {
            launch_cached<4>(input, output, rows, static_cast<int>(width),
                             blocks, stream);
        } else {
            launch_cached<1>(input, output, rows, static_cast<int>(width),
                             blocks, stream);
        }
    } else {
        wide_rows<<<blocks, kThreads, 0, stream>>>(input, output, rows, width);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""


@lru_cache(maxsize=1)
def _extension():
    return load_inline(
        name="cuda_01_row_softmax_ext",
        cpp_sources=_CPP_SOURCE,
        cuda_sources=_CUDA_SOURCE,
        functions=["row_softmax_cuda"],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=False,
    )


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        _extension()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _extension().row_softmax_cuda(x)

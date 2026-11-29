from functools import lru_cache

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor inclusive_scan_cuda(const torch::Tensor& x);
"""


_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace {

__device__ __forceinline__ double warp_scan(double value, int lane) {
    #pragma unroll
    for (int delta = 1; delta < 32; delta <<= 1) {
        const double left = __shfl_up_sync(0xffffffffu, value, delta);
        if (lane >= delta) {
            value += left;
        }
    }
    return value;
}

template <bool Vectorized>
__device__ __forceinline__ float4 load_four(
    const float* row, int64_t col, int64_t width) {
    if constexpr (Vectorized) {
        // Every row is aligned and its width is a multiple of four.
        if (col < width) {
            return *reinterpret_cast<const float4*>(row + col);
        }
        return make_float4(0.f, 0.f, 0.f, 0.f);
    } else {
        return make_float4(
            col     < width ? row[col]     : 0.f,
            col + 1 < width ? row[col + 1] : 0.f,
            col + 2 < width ? row[col + 2] : 0.f,
            col + 3 < width ? row[col + 3] : 0.f);
    }
}

template <bool Vectorized>
__device__ __forceinline__ void store_four(
    float* row, int64_t col, int64_t width, float4 value) {
    if constexpr (Vectorized) {
        if (col < width) {
            *reinterpret_cast<float4*>(row + col) = value;
        }
    } else {
        if (col     < width) row[col]     = value.x;
        if (col + 1 < width) row[col + 1] = value.y;
        if (col + 2 < width) row[col + 2] = value.z;
        if (col + 3 < width) row[col + 3] = value.w;
    }
}

template <int Threads, int Stripes, bool Vectorized>
__global__ void row_scan_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int64_t rows,
    int64_t width) {
    constexpr int Warps = Threads / 32;
    constexpr int WarpItems = 128 * Stripes;
    constexpr int TileItems = Warps * WarpItems;

    __shared__ double warp_totals[Warps];
    __shared__ double warp_ends[Warps];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const float* src = input + row * width;
        float* dst = output + row * width;
        double tile_carry = 0.0;

        for (int64_t tile = 0; tile < width; tile += TileItems) {
            const int64_t first = tile + warp * WarpItems + 4 * lane;
            float4 values[Stripes];
            double local_offsets[Stripes];
            double stripe_carry = 0.0;

            #pragma unroll
            for (int s = 0; s < Stripes; ++s) {
                const float4 v = load_four<Vectorized>(
                    src, first + 128 * s, width);
                values[s] = v;

                const double sum = ((double(v.x) + v.y) + v.z) + v.w;
                const double end = warp_scan(sum, lane);
                const double prev = __shfl_up_sync(0xffffffffu, end, 1);
                local_offsets[s] = stripe_carry + (lane == 0 ? 0.0 : prev);
                stripe_carry += __shfl_sync(0xffffffffu, end, 31);
            }

            double warp_base = tile_carry;
            if constexpr (Warps > 1) {
                if (lane == 31) {
                    warp_totals[warp] = stripe_carry;
                }
                __syncthreads();

                if (warp == 0) {
                    const double total = lane < Warps ? warp_totals[lane] : 0.0;
                    const double end = warp_scan(total, lane);
                    if (lane < Warps) {
                        warp_ends[lane] = end;
                    }
                }
                __syncthreads();

                if (warp > 0) {
                    warp_base += warp_ends[warp - 1];
                }
                tile_carry += warp_ends[Warps - 1];
            } else {
                tile_carry += stripe_carry;
            }

            #pragma unroll
            for (int s = 0; s < Stripes; ++s) {
                const float4 v = values[s];
                const double base = warp_base + local_offsets[s];
                const double p0 = double(v.x);
                const double p1 = p0 + v.y;
                const double p2 = p1 + v.z;
                const double p3 = p2 + v.w;
                store_four<Vectorized>(
                    dst, first + 128 * s, width,
                    make_float4(float(base + p0), float(base + p1),
                                float(base + p2), float(base + p3)));
            }
        }
    }
}

template <int Threads, int Stripes>
void launch_scan(
    const float* src, float* dst, int64_t rows, int64_t width,
    int blocks, bool vectorized, cudaStream_t stream) {
    if (vectorized) {
        row_scan_kernel<Threads, Stripes, true>
            <<<blocks, Threads, 0, stream>>>(src, dst, rows, width);
    } else {
        row_scan_kernel<Threads, Stripes, false>
            <<<blocks, Threads, 0, stream>>>(src, dst, rows, width);
    }
}

}  // namespace

torch::Tensor inclusive_scan_cuda(const torch::Tensor& x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat, "x must have dtype float32");
    TORCH_CHECK(x.dim() == 2, "x must have shape (B, N)");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    const c10::cuda::CUDAGuard guard(x.device());
    auto out = torch::empty_like(x);
    if (x.numel() == 0) {
        return out;
    }

    const int64_t rows = x.size(0);
    const int64_t width = x.size(1);
    const float* src = x.data_ptr<float>();
    float* dst = out.data_ptr<float>();
    const bool vectorized =
        width % 4 == 0 &&
        reinterpret_cast<std::uintptr_t>(src) % alignof(float4) == 0 &&
        reinterpret_cast<std::uintptr_t>(dst) % alignof(float4) == 0;
    const int blocks = static_cast<int>(std::min<int64_t>(rows, 2147483647));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (width <= 128) {
        launch_scan<32, 1>(src, dst, rows, width, blocks, vectorized, stream);
    } else if (width <= 512) {
        launch_scan<128, 1>(src, dst, rows, width, blocks, vectorized, stream);
    } else if (width <= 2048) {
        launch_scan<256, 2>(src, dst, rows, width, blocks, vectorized, stream);
    } else if (width <= 4096) {
        launch_scan<256, 4>(src, dst, rows, width, blocks, vectorized, stream);
    } else {
        launch_scan<512, 4>(src, dst, rows, width, blocks, vectorized, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


@lru_cache(maxsize=1)
def _extension():
    return load_inline(
        name="cuda06_batched_inclusive_scan_v1",
        cpp_sources=_CPP_SOURCE,
        cuda_sources=_CUDA_SOURCE,
        functions=["inclusive_scan_cuda"],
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
        return _extension().inclusive_scan_cuda(x)

from functools import lru_cache

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>

torch::Tensor cross_entropy_cuda(torch::Tensor logits, torch::Tensor targets);
"""


_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cstdint>

namespace {

constexpr int kWarp = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreads = kWarp * kWarpsPerBlock;
constexpr int kItems = 16;
constexpr int kTile = kWarp * kItems;
constexpr unsigned kMask = 0xffffffffu;

__device__ __forceinline__ float warp_max(float value) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(kMask, value, delta));
    }
    return value;
}

// The sum is consumed only by lane zero.
__device__ __forceinline__ float warp_sum(float value) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        value += __shfl_down_sync(kMask, value, delta);
    }
    return value;
}

__device__ __forceinline__ void write_loss(
    const float* logits, const int64_t* targets, float* loss,
    int64_t row, int64_t vocab, float maximum, float sum
) {
    const int64_t target = targets[row];
    if (target == -100) {
        loss[row] = 0.0f;  // PyTorch's default ignore_index.
        return;
    }
    CUDA_KERNEL_ASSERT(target >= 0 && target < vocab);
    // Subtract before adding log(sum) to preserve small losses at large offsets.
    loss[row] = (maximum - logits[row * vocab + target]) + logf(sum);
}

// Each warp reads one tile once, retaining its logits in registers.
// For a single-tile row the same kernel writes the final loss directly.
template <bool Vectorized, bool Direct>
__global__ void tile_lse(
    const float* __restrict__ logits,
    const int64_t* __restrict__ targets,
    float2* __restrict__ partials,
    float* __restrict__ loss,
    int64_t vocab, int64_t tiles_per_row, int64_t total_tiles
) {
    const int lane = threadIdx.x & 31;
    const int64_t first =
        static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;

    for (int64_t tile = first; tile < total_tiles; tile += stride) {
        const int64_t row = Direct ? tile : tile / tiles_per_row;
        const int64_t start = Direct ? 0 : (tile - row * tiles_per_row) * kTile;
        const int count = static_cast<int>(
            vocab - start < kTile ? vocab - start : kTile);
        const int64_t base = row * vocab + start;
        float values[kItems];

        if (Vectorized) {
            #pragma unroll
            for (int i = 0; i < kItems / 4; ++i) {
                const int col = (i * kWarp + lane) * 4;
                float4 v = make_float4(-CUDART_INF_F, -CUDART_INF_F,
                                       -CUDART_INF_F, -CUDART_INF_F);
                if (col < count) {
                    v = *reinterpret_cast<const float4*>(logits + base + col);
                }
                values[4 * i] = v.x;
                values[4 * i + 1] = v.y;
                values[4 * i + 2] = v.z;
                values[4 * i + 3] = v.w;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < kItems; ++i) {
                const int col = i * kWarp + lane;
                values[i] = col < count ? logits[base + col] : -CUDART_INF_F;
            }
        }

        float maximum = -CUDART_INF_F;
        #pragma unroll
        for (int i = 0; i < kItems; ++i) {
            maximum = fmaxf(maximum, values[i]);
        }
        maximum = warp_max(maximum);
        const float shift = maximum == -CUDART_INF_F ? 0.0f : maximum;

        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < kItems; ++i) {
            sum += __expf(values[i] - shift);
        }
        sum = warp_sum(sum);

        if (lane == 0) {
            if (Direct) {
                write_loss(logits, targets, loss, row, vocab, maximum, sum);
            } else {
                partials[tile] = make_float2(maximum, sum);
            }
        }
    }
}

// A 32,000-class row has 63 tile summaries. Each lane keeps up to two
// summaries in registers, reading the temporary buffer only once in that case.
__global__ void finish_lse(
    const float* __restrict__ logits,
    const int64_t* __restrict__ targets,
    const float2* __restrict__ partials,
    float* __restrict__ loss,
    int64_t rows, int64_t vocab, int64_t tiles_per_row
) {
    const int lane = threadIdx.x & 31;
    const int64_t first =
        static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / kWarp;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;

    for (int64_t row = first; row < rows; row += stride) {
        const float2* parts = partials + row * tiles_per_row;
        const float2 empty = make_float2(-CUDART_INF_F, 0.0f);
        const float2 a = lane < tiles_per_row ? parts[lane] : empty;
        const float2 b = lane + kWarp < tiles_per_row ? parts[lane + kWarp] : empty;

        float maximum = fmaxf(a.x, b.x);
        for (int64_t i = lane + 2 * kWarp; i < tiles_per_row; i += kWarp) {
            maximum = fmaxf(maximum, parts[i].x);
        }
        maximum = warp_max(maximum);
        const float shift = maximum == -CUDART_INF_F ? 0.0f : maximum;

        float sum = a.y * __expf(a.x - shift) + b.y * __expf(b.x - shift);
        for (int64_t i = lane + 2 * kWarp; i < tiles_per_row; i += kWarp) {
            const float2 p = parts[i];
            sum += p.y * __expf(p.x - shift);
        }
        sum = warp_sum(sum);

        if (lane == 0) {
            write_loss(logits, targets, loss, row, vocab, maximum, sum);
        }
    }
}

int blocks_for(int64_t work) {
    return static_cast<int>(std::min<int64_t>(
        1 + (work - 1) / kWarpsPerBlock, 65535));
}

template <bool Direct>
void launch_tiles(
    const float* logits, const int64_t* targets, float2* partials,
    float* loss, int64_t vocab, int64_t tiles, int64_t total,
    cudaStream_t stream
) {
    const int blocks = blocks_for(total);
    const bool aligned = (reinterpret_cast<std::uintptr_t>(logits) & 15u) == 0;
    if (aligned && vocab % 4 == 0) {
        tile_lse<true, Direct><<<blocks, kThreads, 0, stream>>>(
            logits, targets, partials, loss, vocab, tiles, total);
    } else {
        tile_lse<false, Direct><<<blocks, kThreads, 0, stream>>>(
            logits, targets, partials, loss, vocab, tiles, total);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

torch::Tensor cross_entropy_cuda(torch::Tensor logits, torch::Tensor targets) {
    TORCH_CHECK(logits.is_cuda() && targets.device() == logits.device(),
                "logits and targets must be on the same CUDA device");
    TORCH_CHECK(logits.scalar_type() == at::kFloat &&
                targets.scalar_type() == at::kLong,
                "expected float32 logits and int64 targets");
    TORCH_CHECK(logits.dim() == 2 && targets.dim() == 1 &&
                targets.size(0) == logits.size(0), "expected (B,V) and (B,)");
    TORCH_CHECK(logits.is_contiguous() && targets.is_contiguous(),
                "expected contiguous inputs");

    const c10::cuda::CUDAGuard guard(logits.device());
    const int64_t rows = logits.size(0);
    const int64_t vocab = logits.size(1);
    auto loss = torch::empty({rows}, logits.options());
    if (rows == 0) return loss;

    const float* x = logits.data_ptr<float>();
    const int64_t* t = targets.data_ptr<int64_t>();
    float* out = loss.data_ptr<float>();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (vocab <= kTile) {
        launch_tiles<true>(x, t, nullptr, out, vocab, 1, rows, stream);
    } else {
        const int64_t tiles = 1 + (vocab - 1) / kTile;
        auto scratch = torch::empty({rows, tiles, 2}, logits.options());
        auto* partials = reinterpret_cast<float2*>(scratch.data_ptr<float>());
        launch_tiles<false>(x, t, partials, out, vocab, tiles, rows * tiles, stream);
        finish_lse<<<blocks_for(rows), kThreads, 0, stream>>>(
            x, t, partials, out, rows, vocab, tiles);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return loss;
}
"""


@lru_cache(maxsize=1)
def _extension():
    return load_inline(
        name="cuda04_fused_cross_entropy_warp_tiles",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["cross_entropy_cuda"],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=False,
    )


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return _extension().cross_entropy_cuda(logits, targets)

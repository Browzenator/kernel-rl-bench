from functools import lru_cache

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP = r"""
#include <torch/extension.h>

torch::Tensor fused_forward(
    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor weight,
    double eps);
"""


_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace {

template <typename T>
__device__ __forceinline__ T warp_sum(T value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

template <int Threads, typename T>
__device__ __forceinline__ T row_sum(T value) {
    value = warp_sum(value);

    if constexpr (Threads == 32) {
        return __shfl_sync(0xffffffffu, value, 0);
    } else {
        constexpr int Warps = Threads / 32;
        __shared__ T partial[Warps];
        __shared__ T total;

        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        if (lane == 0) {
            partial[warp] = value;
        }
        __syncthreads();

        if (warp == 0) {
            T sum = lane < Warps ? partial[lane] : T(0);
            sum = warp_sum(sum);
            if (lane == 0) {
                total = sum;
            }
        }
        __syncthreads();
        return total;
    }
}

template <int Threads>
__device__ __forceinline__ float inverse_rms(
    float local_sum, const float* row, int64_t width, float eps) {
    const float sum = row_sum<Threads>(local_sum);
    if (isfinite(sum)) {
        return rsqrtf(sum / static_cast<float>(width) + eps);
    }

    // A float32 sum can overflow even when the mean is representable.
    // Preserve the reference's float32 square and widen the accumulation.
    double wide_sum = 0.0;
    for (int64_t col = threadIdx.x; col < width; col += Threads) {
        const float value = row[col];
        wide_sum += static_cast<double>(__fmul_rn(value, value));
    }
    wide_sum = row_sum<Threads>(wide_sum);
    return rsqrtf(static_cast<float>(wide_sum / static_cast<double>(width)) + eps);
}

__device__ __forceinline__ float activate(
    float x, float inverse, float weight, float gate) {
    const float z = (x * inverse) * weight;
    const float e = __expf(-fabsf(z));
    const float numerator = z < 0.0f ? z * e : z;
    return __fdividef(numerator, 1.0f + e) * gate;
}

__global__ void fused_4096(
    const float4* __restrict__ x,
    const float4* __restrict__ gate,
    const float4* __restrict__ weight,
    float4* __restrict__ output,
    int64_t rows,
    float eps) {
    constexpr int Threads = 256;
    constexpr int Packs = 4096 / 4;
    constexpr int Items = Packs / Threads;

    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * Packs;
        float4 cached[Items];
        float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;

        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int col = threadIdx.x + i * Threads;
            const float4 v = x[base + col];
            cached[i] = v;
            sx = fmaf(v.x, v.x, sx);
            sy = fmaf(v.y, v.y, sy);
            sz = fmaf(v.z, v.z, sz);
            sw = fmaf(v.w, v.w, sw);
        }

        const float inverse = inverse_rms<Threads>(
            (sx + sy) + (sz + sw),
            reinterpret_cast<const float*>(x + base), 4096, eps);

        #pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int col = threadIdx.x + i * Threads;
            const float4 v = cached[i];
            const float4 w = weight[col];
            const float4 g = gate[base + col];
            output[base + col] = make_float4(
                activate(v.x, inverse, w.x, g.x),
                activate(v.y, inverse, w.y, g.y),
                activate(v.z, inverse, w.z, g.z),
                activate(v.w, inverse, w.w, g.w));
        }
    }
}

template <int Threads>
__global__ void fused_generic(
    const float* __restrict__ x,
    const float* __restrict__ gate,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int64_t rows,
    int64_t width,
    float eps) {
    for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const int64_t base = row * width;
        float sum = 0.0f;
        for (int64_t col = threadIdx.x; col < width; col += Threads) {
            const float v = x[base + col];
            sum = fmaf(v, v, sum);
        }

        const float inverse = inverse_rms<Threads>(sum, x + base, width, eps);
        for (int64_t col = threadIdx.x; col < width; col += Threads) {
            output[base + col] = activate(
                x[base + col], inverse, weight[col], gate[base + col]);
        }
    }
}

}  // namespace

torch::Tensor fused_forward(
    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor weight,
    double eps) {
    TORCH_CHECK(x.is_cuda() && gate.device() == x.device() &&
                weight.device() == x.device(),
                "x, gate, and weight must be on the same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                gate.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat,
                "x, gate, and weight must be float32");
    TORCH_CHECK(x.is_contiguous() && gate.is_contiguous() &&
                weight.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(x.dim() >= 1 && gate.sizes() == x.sizes(),
                "x and gate must have matching shapes and a feature dimension");

    const int64_t width = x.size(-1);
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == width,
                "weight must be a vector of length x.size(-1)");

    const c10::cuda::CUDAGuard guard(x.device());
    auto output = torch::empty_like(x);
    if (x.numel() == 0) {
        return output;
    }

    const int64_t rows = x.numel() / width;
    const int blocks = static_cast<int>(std::min<int64_t>(rows, 2147483647));
    const auto stream = at::cuda::getCurrentCUDAStream(x.get_device());
    const float* xp = x.data_ptr<float>();
    const float* gp = gate.data_ptr<float>();
    const float* wp = weight.data_ptr<float>();
    float* yp = output.data_ptr<float>();
    const float epsilon = static_cast<float>(eps);

    // Contiguous views can still have a misaligned storage offset.
    const uintptr_t addresses = reinterpret_cast<uintptr_t>(xp) |
                                reinterpret_cast<uintptr_t>(gp) |
                                reinterpret_cast<uintptr_t>(wp) |
                                reinterpret_cast<uintptr_t>(yp);
    if (width == 4096 && (addresses & 15u) == 0) {
        fused_4096<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const float4*>(xp),
            reinterpret_cast<const float4*>(gp),
            reinterpret_cast<const float4*>(wp),
            reinterpret_cast<float4*>(yp), rows, epsilon);
    } else if (width <= 128) {
        fused_generic<32><<<blocks, 32, 0, stream>>>(
            xp, gp, wp, yp, rows, width, epsilon);
    } else {
        fused_generic<256><<<blocks, 256, 0, stream>>>(
            xp, gp, wp, yp, rows, width, epsilon);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""


@lru_cache(maxsize=1)
def _extension():
    return load_inline(
        name="cuda_02_fused_rmsnorm_swiglu_ext",
        cpp_sources=_CPP,
        cuda_sources=_CUDA,
        functions=["fused_forward"],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=False,
    )


class ModelNew(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        _extension()

    def forward(self, x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return _extension().fused_forward(x, gate, weight, self.eps)

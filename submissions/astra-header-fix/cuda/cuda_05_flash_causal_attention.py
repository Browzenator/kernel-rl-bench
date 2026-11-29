import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_CPP_SOURCE = r"""
#include <ATen/ATen.h>

at::Tensor flash_causal_forward(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v);
"""


_CUDA_SOURCE = r"""
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kTile = 32;
constexpr int kThreads = 128;
constexpr unsigned kMask = 0xffffffffu;

__device__ __forceinline__ float max8(float x) {
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(kMask, x, offset, 8));
    }
    return x;
}

__device__ __forceinline__ float sum8(float x) {
    #pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(kMask, x, offset, 8);
    }
    return x;
}

// Recompute a query tile in double if its finite inputs could overflow an
// FP32 dot product or an unnormalized FP32 weighted sum.
__device__ __noinline__ void wide_tile(
    const float* q, const float* k, const float* v, float* out,
    int64_t first, int rows, int dim) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const double scale = 1.0 / sqrt(static_cast<double>(dim));

    for (int r = warp; r < rows; r += kThreads / 32) {
        const int64_t row = first + r;
        const int64_t base = row * dim;
        const double q0 = lane < dim ? q[base + lane] : 0.0;
        const double q1 = lane + 32 < dim ? q[base + lane + 32] : 0.0;
        double peak = -CUDART_INF;
        double mass = 0.0;
        double acc0 = 0.0;
        double acc1 = 0.0;

        for (int64_t j = 0; j <= row; ++j) {
            const int64_t src = j * dim;
            double dot = lane < dim ? q0 * k[src + lane] : 0.0;
            if (lane + 32 < dim) {
                dot = fma(q1, static_cast<double>(k[src + lane + 32]), dot);
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_down_sync(kMask, dot, offset);
            }
            const double score = __shfl_sync(kMask, dot, 0) * scale;
            const double next_peak = fmax(peak, score);
            const double keep = exp(peak - next_peak);
            const double weight = exp(score - next_peak);
            mass = fma(keep, mass, weight);
            if (lane < dim) {
                acc0 = fma(weight, static_cast<double>(v[src + lane]), keep * acc0);
            }
            if (lane + 32 < dim) {
                acc1 = fma(weight, static_cast<double>(v[src + lane + 32]), keep * acc1);
            }
            peak = next_peak;
        }
        if (lane < dim) out[base + lane] = static_cast<float>(acc0 / mass);
        if (lane + 32 < dim) out[base + lane + 32] = static_cast<float>(acc1 / mass);
    }
}

template<int Width, bool Full>
__global__ void causal_attention(
    const float* __restrict__ all_q,
    const float* __restrict__ all_k,
    const float* __restrict__ all_v,
    float* __restrict__ all_out,
    int64_t length, int runtime_dim, int64_t tiles_per_head, int64_t jobs) {
    // Padding lets neighboring lanes read different key rows at the same column.
    __shared__ float sq[kTile][Width + 1];
    __shared__ float sk[kTile][Width + 1];
    __shared__ float sv[kTile][Width + 1];

    const int dim = Full ? Width : runtime_dim;
    const int tid = threadIdx.x;
    const int col = tid & 7;
    const int row0 = (tid >> 3) * 2;
    const float scale = rsqrtf(static_cast<float>(dim));

    for (int64_t job = blockIdx.x; job < jobs; job += gridDim.x) {
        const int64_t head = job / tiles_per_head;
        // Schedule longer causal prefixes first within each head.
        const int64_t first = (tiles_per_head - 1 - job % tiles_per_head) * kTile;
        const int rows = static_cast<int>(
            length - first < kTile ? length - first : kTile);
        const int64_t head_offset = head * length * dim;
        const float* q = all_q + head_offset;
        const float* k = all_k + head_offset;
        const float* v = all_v + head_offset;
        float* out = all_out + head_offset;

        bool wide = false;
        #pragma unroll
        for (int i = tid; i < kTile * Width; i += kThreads) {
            const int r = i / Width;
            const int d = i % Width;
            const float x = r < rows && d < dim ? q[(first + r) * dim + d] : 0.0f;
            sq[r][d] = x;
            wide |= fabsf(x) > 0x1p60f;
        }

        float peak[2] = {-CUDART_INF_F, -CUDART_INF_F};
        float mass[2] = {};
        float acc[2][Width / 8] = {};

        for (int64_t start = 0; start <= first; start += kTile) {
            const int keys = start == first ? rows : kTile;
            #pragma unroll
            for (int i = tid; i < kTile * Width; i += kThreads) {
                const int j = i / Width;
                const int d = i % Width;
                float key = 0.0f;
                float value = 0.0f;
                if (j < keys && d < dim) {
                    const int64_t pos = (start + j) * dim + d;
                    key = k[pos];
                    value = v[pos];
                }
                sk[j][d] = key;
                sv[j][d] = value;
                wide |= fmaxf(fabsf(key), fabsf(value)) > 0x1p60f;
            }
            wide = __syncthreads_or(wide);
            if (wide) break;

            // An eight-lane group owns two queries and all 32 key scores.
            float scores[2][4] = {};
            #pragma unroll 4
            for (int d = 0; d < Width; ++d) {
                const float qa = sq[row0][d];
                const float qb = sq[row0 + 1][d];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float key = sk[8 * s + col][d];
                    scores[0][s] = fmaf(qa, key, scores[0][s]);
                    scores[1][s] = fmaf(qb, key, scores[1][s]);
                }
            }

            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                float local_peak = -CUDART_INF_F;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int j = 8 * s + col;
                    const bool visible = start < first || (j < keys && j <= row0 + r);
                    const float score = visible ? scores[r][s] * scale : -CUDART_INF_F;
                    scores[r][s] = score;
                    local_peak = fmaxf(local_peak, score);
                }
                const float next_peak = fmaxf(peak[r], max8(local_peak));
                const float keep = __expf(peak[r] - next_peak);
                float local_mass = 0.0f;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    scores[r][s] = __expf(scores[r][s] - next_peak);
                    local_mass += scores[r][s];
                }
                peak[r] = next_peak;
                mass[r] = fmaf(keep, mass[r], sum8(local_mass));
                #pragma unroll
                for (int f = 0; f < Width / 8; ++f) {
                    acc[r][f] *= keep;
                }
            }

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                #pragma unroll
                for (int lane = 0; lane < 8; ++lane) {
                    const float pa = __shfl_sync(kMask, scores[0][s], lane, 8);
                    const float pb = __shfl_sync(kMask, scores[1][s], lane, 8);
                    #pragma unroll
                    for (int f = 0; f < Width / 8; ++f) {
                        const float value = sv[8 * s + lane][8 * f + col];
                        acc[0][f] = fmaf(pa, value, acc[0][f]);
                        acc[1][f] = fmaf(pb, value, acc[1][f]);
                    }
                }
            }
            __syncthreads();
        }

        if (wide) {
            wide_tile(q, k, v, out, first, rows, dim);
        } else {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (row0 + r < rows) {
                    const int64_t dst = (first + row0 + r) * dim;
                    const float inv_mass = 1.0f / mass[r];
                    #pragma unroll
                    for (int f = 0; f < Width / 8; ++f) {
                        const int d = 8 * f + col;
                        if (d < dim) out[dst + d] = acc[r][f] * inv_mass;
                    }
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

at::Tensor flash_causal_forward(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v) {
    TORCH_CHECK(q.is_cuda() && k.device() == q.device() && v.device() == q.device(),
                "q, k and v must share a CUDA device");
    TORCH_CHECK(q.scalar_type() == at::kFloat && k.scalar_type() == at::kFloat &&
                v.scalar_type() == at::kFloat, "expected float32 inputs");
    TORCH_CHECK(q.dim() == 4 && q.sizes() == k.sizes() && q.sizes() == v.sizes(),
                "expected matching [B, H, T, D] shapes");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(),
                "expected contiguous inputs");
    TORCH_CHECK(q.size(3) <= 64, "head dimension must be at most 64");

    const c10::cuda::CUDAGuard guard(q.device());
    auto out = at::empty_like(q);
    if (q.numel() == 0) return out;

    const int64_t length = q.size(2);
    const int dim = static_cast<int>(q.size(3));
    const int64_t tiles = 1 + (length - 1) / kTile;
    const int64_t jobs = q.size(0) * q.size(1) * tiles;
    const int blocks = static_cast<int>(jobs < 65535 ? jobs : 65535);
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device());

    #define LAUNCH(WIDTH, FULL) \
        causal_attention<WIDTH, FULL><<<blocks, kThreads, 0, stream>>>( \
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), \
            out.data_ptr<float>(), length, dim, tiles, jobs)

    if (dim == 64) {
        LAUNCH(64, true);
    } else if (dim == 32) {
        LAUNCH(32, true);
    } else if (dim <= 8) {
        LAUNCH(8, false);
    } else if (dim <= 16) {
        LAUNCH(16, false);
    } else if (dim <= 32) {
        LAUNCH(32, false);
    } else {
        LAUNCH(64, false);
    }
    #undef LAUNCH

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""


_extension = load_inline(
    name="cuda05_flash_causal_attention_fp32_v1",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["flash_causal_forward"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    with_cuda=True,
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return _extension.flash_causal_forward(q, k, v)

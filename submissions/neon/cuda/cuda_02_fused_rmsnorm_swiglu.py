import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CPP_SOURCE = r"""
#include <torch/extension.h>

torch::Tensor fused_rmsnorm_swiglu(
    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor weight,
    double eps);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ float silu_f32(float y) {
    return y * __frcp_rn(1.0f + expf(-y));
}

template <int BLOCK_SIZE>
__device__ __forceinline__ float block_compute_rms(float sum_sq, float eps) {
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;

    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float smem[NUM_WARPS];
    if (lane_id == 0) {
        smem[warp_id] = sum_sq;
    }
    __syncthreads();

    float total = (lane_id < NUM_WARPS) ? smem[lane_id] : 0.0f;
    #pragma unroll
    for (int offset = NUM_WARPS / 2; offset > 0; offset >>= 1) {
        total += __shfl_down_sync(0xffffffff, total, offset);
    }
    if (lane_id == 0) {
        total = rsqrtf(total + eps);
    }
    return __shfl_sync(0xffffffff, total, 0);
}

// Warp-per-row vectorized float4 kernel for small D (D <= 512, D % 4 == 0)
template <int WARPS_PER_BLOCK, int VECS_PER_THREAD>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
fused_rmsnorm_swiglu_warp_vec4_kernel(
    const float4* __restrict__ x,
    const float4* __restrict__ gate,
    const float4* __restrict__ weight,
    float4* __restrict__ out,
    int64_t N,
    int D4,
    float inv_D,
    float eps) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int64_t row_offset = row * static_cast<int64_t>(D4);
    const float4* __restrict__ x_row = x + row_offset;
    const float4* __restrict__ g_row = gate + row_offset;
    float4* __restrict__ out_row = out + row_offset;

    float4 x_reg[VECS_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < VECS_PER_THREAD; ++i) {
        const int idx = lane_id + i * 32;
        if (idx < D4) {
            x_reg[i] = x_row[idx];
        }
    }

    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < VECS_PER_THREAD; ++i) {
        const int idx = lane_id + i * 32;
        if (idx < D4) {
            const float4 v = x_reg[i];
            sum_sq = fmaf(v.x, v.x, sum_sq);
            sum_sq = fmaf(v.y, v.y, sum_sq);
            sum_sq = fmaf(v.z, v.z, sum_sq);
            sum_sq = fmaf(v.w, v.w, sum_sq);
        }
    }

    sum_sq *= inv_D;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane_id == 0) {
        sum_sq = rsqrtf(sum_sq + eps);
    }
    const float rms = __shfl_sync(0xffffffff, sum_sq, 0);

    #pragma unroll
    for (int i = 0; i < VECS_PER_THREAD; ++i) {
        const int idx = lane_id + i * 32;
        if (idx < D4) {
            const float4 g = g_row[idx];
            const float4 w = __ldg(&weight[idx]);
            const float4 v = x_reg[i];
            float4 res;
            res.x = silu_f32((v.x * rms) * w.x) * g.x;
            res.y = silu_f32((v.y * rms) * w.y) * g.y;
            res.z = silu_f32((v.z * rms) * w.z) * g.z;
            res.w = silu_f32((v.w * rms) * w.w) * g.w;
            out_row[idx] = res;
        }
    }
}

// Block-per-row register-cached vectorized float4 kernel (512 < D <= 16384, D % 4 == 0)
template <int BLOCK_SIZE, int VECS_PER_THREAD, bool EXACT_FIT>
__global__ void __launch_bounds__(BLOCK_SIZE)
fused_rmsnorm_swiglu_block_vec4_kernel(
    const float4* __restrict__ x,
    const float4* __restrict__ gate,
    const float4* __restrict__ weight,
    float4* __restrict__ out,
    int D4,
    float inv_D,
    float eps) {
    const int tid = threadIdx.x;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t row_offset = row * static_cast<int64_t>(D4);

    const float4* __restrict__ x_row = x + row_offset;
    const float4* __restrict__ g_row = gate + row_offset;
    float4* __restrict__ out_row = out + row_offset;

    // Issue all x vector loads upfront for maximum memory ILP
    float4 x_reg[VECS_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < VECS_PER_THREAD; ++i) {
        const int idx = tid + i * BLOCK_SIZE;
        if (EXACT_FIT || idx < D4) {
            x_reg[i] = x_row[idx];
        }
    }

    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < VECS_PER_THREAD; ++i) {
        const int idx = tid + i * BLOCK_SIZE;
        if (EXACT_FIT || idx < D4) {
            const float4 v = x_reg[i];
            sum_sq = fmaf(v.x, v.x, sum_sq);
            sum_sq = fmaf(v.y, v.y, sum_sq);
            sum_sq = fmaf(v.z, v.z, sum_sq);
            sum_sq = fmaf(v.w, v.w, sum_sq);
        }
    }

    sum_sq *= inv_D;
    const float rms = block_compute_rms<BLOCK_SIZE>(sum_sq, eps);

    if (VECS_PER_THREAD <= 2) {
        // Overlap all gate DRAM loads with weight L1/L2 loads and SiLU compute
        float4 g_reg[VECS_PER_THREAD];
        #pragma unroll
        for (int i = 0; i < VECS_PER_THREAD; ++i) {
            const int idx = tid + i * BLOCK_SIZE;
            if (EXACT_FIT || idx < D4) {
                g_reg[i] = g_row[idx];
            }
        }
        #pragma unroll
        for (int i = 0; i < VECS_PER_THREAD; ++i) {
            const int idx = tid + i * BLOCK_SIZE;
            if (EXACT_FIT || idx < D4) {
                const float4 w = __ldg(&weight[idx]);
                const float4 v = x_reg[i];
                const float4 g = g_reg[i];
                float4 res;
                res.x = silu_f32((v.x * rms) * w.x) * g.x;
                res.y = silu_f32((v.y * rms) * w.y) * g.y;
                res.z = silu_f32((v.z * rms) * w.z) * g.z;
                res.w = silu_f32((v.w * rms) * w.w) * g.w;
                out_row[idx] = res;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < VECS_PER_THREAD; ++i) {
            const int idx = tid + i * BLOCK_SIZE;
            if (EXACT_FIT || idx < D4) {
                const float4 g = g_row[idx];
                const float4 w = __ldg(&weight[idx]);
                const float4 v = x_reg[i];
                float4 res;
                res.x = silu_f32((v.x * rms) * w.x) * g.x;
                res.y = silu_f32((v.y * rms) * w.y) * g.y;
                res.z = silu_f32((v.z * rms) * w.z) * g.z;
                res.w = silu_f32((v.w * rms) * w.w) * g.w;
                out_row[idx] = res;
            }
        }
    }
}

// Streaming vectorized float4 kernel for arbitrarily large aligned D (D > 16384)
template <int BLOCK_SIZE>
__global__ void __launch_bounds__(BLOCK_SIZE)
fused_rmsnorm_swiglu_stream_vec4_kernel(
    const float4* __restrict__ x,
    const float4* __restrict__ gate,
    const float4* __restrict__ weight,
    float4* __restrict__ out,
    int D4,
    float inv_D,
    float eps) {
    const int tid = threadIdx.x;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t row_offset = row * static_cast<int64_t>(D4);

    const float4* __restrict__ x_row = x + row_offset;
    const float4* __restrict__ g_row = gate + row_offset;
    float4* __restrict__ out_row = out + row_offset;

    float sum_sq = 0.0f;
    for (int idx = tid; idx < D4; idx += BLOCK_SIZE) {
        const float4 v = x_row[idx];
        sum_sq = fmaf(v.x, v.x, sum_sq);
        sum_sq = fmaf(v.y, v.y, sum_sq);
        sum_sq = fmaf(v.z, v.z, sum_sq);
        sum_sq = fmaf(v.w, v.w, sum_sq);
    }

    sum_sq *= inv_D;
    const float rms = block_compute_rms<BLOCK_SIZE>(sum_sq, eps);

    for (int idx = tid; idx < D4; idx += BLOCK_SIZE) {
        const float4 v = x_row[idx];
        const float4 g = g_row[idx];
        const float4 w = __ldg(&weight[idx]);
        float4 res;
        res.x = silu_f32((v.x * rms) * w.x) * g.x;
        res.y = silu_f32((v.y * rms) * w.y) * g.y;
        res.z = silu_f32((v.z * rms) * w.z) * g.z;
        res.w = silu_f32((v.w * rms) * w.w) * g.w;
        out_row[idx] = res;
    }
}

// Warp-per-row scalar kernel for small arbitrary D (D <= 128)
template <int WARPS_PER_BLOCK, int ITEMS_PER_THREAD>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
fused_rmsnorm_swiglu_warp_scalar_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gate,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int64_t N,
    int D,
    float inv_D,
    float eps) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int64_t row_offset = row * static_cast<int64_t>(D);
    const float* __restrict__ x_row = x + row_offset;
    const float* __restrict__ g_row = gate + row_offset;
    float* __restrict__ out_row = out + row_offset;

    float x_reg[ITEMS_PER_THREAD];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int idx = lane_id + i * 32;
        if (idx < D) {
            const float v = x_row[idx];
            x_reg[i] = v;
            sum_sq = fmaf(v, v, sum_sq);
        }
    }

    sum_sq *= inv_D;
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane_id == 0) {
        sum_sq = rsqrtf(sum_sq + eps);
    }
    const float rms = __shfl_sync(0xffffffff, sum_sq, 0);

    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int idx = lane_id + i * 32;
        if (idx < D) {
            const float g = g_row[idx];
            const float w = __ldg(&weight[idx]);
            out_row[idx] = silu_f32((x_reg[i] * rms) * w) * g;
        }
    }
}

// Block-per-row register-cached scalar kernel for arbitrary unaligned D (128 < D <= 4096)
template <int BLOCK_SIZE, int ITEMS_PER_THREAD>
__global__ void __launch_bounds__(BLOCK_SIZE)
fused_rmsnorm_swiglu_scalar_reg_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gate,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int D,
    float inv_D,
    float eps) {
    const int tid = threadIdx.x;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t row_offset = row * static_cast<int64_t>(D);

    const float* __restrict__ x_row = x + row_offset;
    const float* __restrict__ g_row = gate + row_offset;
    float* __restrict__ out_row = out + row_offset;

    float x_reg[ITEMS_PER_THREAD];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int idx = tid + i * BLOCK_SIZE;
        if (idx < D) {
            const float v = x_row[idx];
            x_reg[i] = v;
            sum_sq = fmaf(v, v, sum_sq);
        }
    }

    sum_sq *= inv_D;
    const float rms = block_compute_rms<BLOCK_SIZE>(sum_sq, eps);

    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int idx = tid + i * BLOCK_SIZE;
        if (idx < D) {
            const float g = g_row[idx];
            const float w = __ldg(&weight[idx]);
            out_row[idx] = silu_f32((x_reg[i] * rms) * w) * g;
        }
    }
}

// Streaming scalar kernel for arbitrarily large unaligned D (D > 4096)
template <int BLOCK_SIZE>
__global__ void __launch_bounds__(BLOCK_SIZE)
fused_rmsnorm_swiglu_scalar_stream_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gate,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int D,
    float inv_D,
    float eps) {
    const int tid = threadIdx.x;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t row_offset = row * static_cast<int64_t>(D);

    const float* __restrict__ x_row = x + row_offset;
    const float* __restrict__ g_row = gate + row_offset;
    float* __restrict__ out_row = out + row_offset;

    float sum_sq = 0.0f;
    for (int idx = tid; idx < D; idx += BLOCK_SIZE) {
        const float v = x_row[idx];
        sum_sq = fmaf(v, v, sum_sq);
    }

    sum_sq *= inv_D;
    const float rms = block_compute_rms<BLOCK_SIZE>(sum_sq, eps);

    for (int idx = tid; idx < D; idx += BLOCK_SIZE) {
        const float v = x_row[idx];
        const float g = g_row[idx];
        const float w = __ldg(&weight[idx]);
        out_row[idx] = silu_f32((v * rms) * w) * g;
    }
}

}  // namespace

torch::Tensor fused_rmsnorm_swiglu(
    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor weight,
    double eps) {
    TORCH_CHECK(x.is_cuda() && gate.is_cuda() && weight.is_cuda(),
                "Inputs must be CUDA tensors");
    TORCH_CHECK(x.scalar_type() == at::kFloat &&
                gate.scalar_type() == at::kFloat &&
                weight.scalar_type() == at::kFloat,
                "Inputs must be float32 tensors");
    TORCH_CHECK(x.is_contiguous() && gate.is_contiguous() && weight.is_contiguous(),
                "Inputs must be contiguous tensors");
    TORCH_CHECK(x.sizes() == gate.sizes(), "x and gate must have the same shape");
    TORCH_CHECK(x.dim() >= 1, "x must have at least 1 dimension");
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == x.size(-1),
                "weight must be 1D with length equal to last dim of x");

    auto out = torch::empty_like(x);
    if (x.numel() == 0) {
        return out;
    }

    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int D = static_cast<int>(x.size(-1));
    const int64_t N = x.numel() / static_cast<int64_t>(D);
    const float inv_D = 1.0f / static_cast<float>(D);
    const float eps_f = static_cast<float>(eps);

    const float* x_ptr = x.data_ptr<float>();
    const float* gate_ptr = gate.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();

    const bool aligned16 =
        ((D & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(gate_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(weight_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(out_ptr) & 15) == 0);

    if (aligned16) {
        const int D4 = D >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x_ptr);
        const float4* g4 = reinterpret_cast<const float4*>(gate_ptr);
        const float4* w4 = reinterpret_cast<const float4*>(weight_ptr);
        float4* o4 = reinterpret_cast<float4*>(out_ptr);

        if (D4 <= 32) {
            constexpr int WPB = 4;
            const int grid = static_cast<int>((N + WPB - 1) / WPB);
            fused_rmsnorm_swiglu_warp_vec4_kernel<WPB, 1>
                <<<grid, WPB * 32, 0, stream>>>(x4, g4, w4, o4, N, D4, inv_D, eps_f);
        } else if (D4 <= 64) {
            constexpr int WPB = 4;
            const int grid = static_cast<int>((N + WPB - 1) / WPB);
            fused_rmsnorm_swiglu_warp_vec4_kernel<WPB, 2>
                <<<grid, WPB * 32, 0, stream>>>(x4, g4, w4, o4, N, D4, inv_D, eps_f);
        } else if (D4 <= 128) {
            constexpr int WPB = 4;
            const int grid = static_cast<int>((N + WPB - 1) / WPB);
            fused_rmsnorm_swiglu_warp_vec4_kernel<WPB, 4>
                <<<grid, WPB * 32, 0, stream>>>(x4, g4, w4, o4, N, D4, inv_D, eps_f);
        } else if (D4 <= 256) {
            const int grid = static_cast<int>(N);
            if (D4 == 256) {
                fused_rmsnorm_swiglu_block_vec4_kernel<128, 2, true>
                    <<<grid, 128, 0, stream>>>(x4, g4, w4, o4, D4, inv_D, eps_f);
            } else {
                fused_rmsnorm_swiglu_block_vec4_kernel<128, 2, false>
                    <<<grid, 128, 0, stream>>>(x4, g4, w4, o4, D4, inv_D, eps_f);
            }
        } else if (D4 <= 512) {
            const int grid = static_cast<int>(N);
            if (D4 == 512) {
                fused_rmsnorm_swiglu_block_vec4_kernel<256, 2, true>
                    <<<grid, 256, 0, stream>>>(x4, g4, w4, o4, D4, inv_D, eps_f);
            } else {
                fused_rmsnorm_swiglu_block_vec4_kernel<256, 2, false>
                    <<<grid, 256, 0, stream>>>(x4, g4, w4, o4, D4, inv_D, eps_f);
            }
        } else if (D4 <= 1024) {
            const int grid = static_cast<int>(N);
            if (D4 == 1024) {
                fused_rmsnorm_swiglu_block_vec4_kernel<512, 2, true>
                    <<<grid, 512, 0, stream>>>(x4, g4, w4, o4, D4, inv_D, eps_f);
            } else {
                fused_rmsnorm_swiglu_block_vec4_kernel<512, 2, false>
                    <<<grid, 512, 0, stream>>>(x4, g4, w4, o4, D4, inv_D, eps_f);
            }
        } else if (D4 <= 2048) {
            const int grid = static_cast<int>(N);
            if (D4 == 2048) {
                fused_rmsnorm_swiglu_block_vec4_kernel<512, 4, true>
                    <<<grid, 512, 0, stream>>>(x4, g4, w4, o4, D4, inv_D, eps_f);
            } else {
                fused_rmsnorm_swiglu_block_vec4_kernel<512, 4, false>
                    <<<grid, 512, 0, stream>>>(x4, g4, w4, o4, D4, inv_D, eps_f);
            }
        } else if (D4 <= 4096) {
            const int grid = static_cast<int>(N);
            if (D4 == 4096) {
                fused_rmsnorm_swiglu_block_vec4_kernel<1024, 4, true>
                    <<<grid, 1024, 0, stream>>>(x4, g4, w4, o4, D4, inv_D, eps_f);
            } else {
                fused_rmsnorm_swiglu_block_vec4_kernel<1024, 4, false>
                    <<<grid, 1024, 0, stream>>>(x4, g4, w4, o4, D4, inv_D, eps_f);
            }
        } else {
            const int grid = static_cast<int>(N);
            fused_rmsnorm_swiglu_stream_vec4_kernel<512>
                <<<grid, 512, 0, stream>>>(x4, g4, w4, o4, D4, inv_D, eps_f);
        }
    } else {
        if (D <= 128) {
            constexpr int WPB = 4;
            const int grid = static_cast<int>((N + WPB - 1) / WPB);
            fused_rmsnorm_swiglu_warp_scalar_kernel<WPB, 4>
                <<<grid, WPB * 32, 0, stream>>>(
                    x_ptr, gate_ptr, weight_ptr, out_ptr, N, D, inv_D, eps_f);
        } else if (D <= 2048) {
            const int grid = static_cast<int>(N);
            fused_rmsnorm_swiglu_scalar_reg_kernel<256, 8>
                <<<grid, 256, 0, stream>>>(
                    x_ptr, gate_ptr, weight_ptr, out_ptr, D, inv_D, eps_f);
        } else if (D <= 4096) {
            const int grid = static_cast<int>(N);
            fused_rmsnorm_swiglu_scalar_reg_kernel<512, 8>
                <<<grid, 512, 0, stream>>>(
                    x_ptr, gate_ptr, weight_ptr, out_ptr, D, inv_D, eps_f);
        } else {
            const int grid = static_cast<int>(N);
            fused_rmsnorm_swiglu_scalar_stream_kernel<512>
                <<<grid, 512, 0, stream>>>(
                    x_ptr, gate_ptr, weight_ptr, out_ptr, D, inv_D, eps_f);
        }
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_ext = load_inline(
    name="cuda_02_fused_rmsnorm_swiglu_ext",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["fused_rmsnorm_swiglu"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--fmad=true"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if not x.is_contiguous():
            x = x.contiguous()
        if not gate.is_contiguous():
            gate = gate.contiguous()
        if not weight.is_contiguous():
            weight = weight.contiguous()
        return _ext.fused_rmsnorm_swiglu(x, gate, weight, self.eps)

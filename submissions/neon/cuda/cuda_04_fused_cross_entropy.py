import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_cuda_source = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

struct OnlineMD {
    float m;
    float d;
};

__device__ __forceinline__ OnlineMD combine_md(OnlineMD a, OnlineMD b) {
    if (b.d == 0.0f) return a;
    if (a.d == 0.0f) return b;
    if (b.m > a.m) {
        return {b.m, a.d * expf(a.m - b.m) + b.d};
    } else {
        return {a.m, a.d + b.d * expf(b.m - a.m)};
    }
}

__device__ __forceinline__ OnlineMD warp_reduce_md(OnlineMD val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        OnlineMD other;
        other.m = __shfl_down_sync(0xffffffff, val.m, offset);
        other.d = __shfl_down_sync(0xffffffff, val.d, offset);
        val = combine_md(val, other);
    }
    return val;
}

template <int WARPS_PER_BLOCK>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void cross_entropy_warp_kernel(
    const float* __restrict__ logits,
    const int64_t* __restrict__ targets,
    float* __restrict__ out,
    int B,
    int V
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (row >= B) return;

    int64_t target = targets[row];
    if (target == -100) {
        if (lane == 0) out[row] = 0.0f;
        return;
    }

    const float* __restrict__ row_ptr =
        logits + static_cast<int64_t>(row) * static_cast<int64_t>(V);

    float m = -FLT_MAX;
    float d = 0.0f;

    uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
    int align_offset = (4 - static_cast<int>((addr >> 2) & 3)) & 3;
    int prologue = (align_offset < V) ? align_offset : V;

    if (lane < prologue) {
        float x = __ldg(row_ptr + lane);
        if (x > m) {
            d = d * expf(m - x) + 1.0f;
            m = x;
        } else {
            d += __expf(x - m);
        }
    }

    const float* aligned_ptr = row_ptr + prologue;
    int rem = V - prologue;
    int num_vec = rem >> 2;
    const float4* __restrict__ vec_ptr = reinterpret_cast<const float4*>(aligned_ptr);

    for (int i = lane; i < num_vec; i += 32) {
        float4 v = __ldg(vec_ptr + i);
        float local_m = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
        if (local_m > m) {
            d *= expf(m - local_m);
            m = local_m;
        }
        d += (__expf(v.x - m) + __expf(v.y - m)) + (__expf(v.z - m) + __expf(v.w - m));
    }

    int epilogue_start = prologue + (num_vec << 2);
    int epi_idx = epilogue_start + lane;
    if (epi_idx < V) {
        float x = __ldg(row_ptr + epi_idx);
        if (x > m) {
            d = d * expf(m - x) + 1.0f;
            m = x;
        } else {
            d += __expf(x - m);
        }
    }

    OnlineMD val = warp_reduce_md({m, d});
    if (lane == 0) {
        float target_logit = __ldg(row_ptr + target);
        double loss = (static_cast<double>(val.m) - static_cast<double>(target_logit))
                    + log(static_cast<double>(val.d));
        out[row] = static_cast<float>(loss);
    }
}

template <int BLOCK_SIZE, int MIN_BLOCKS>
__global__ __launch_bounds__(BLOCK_SIZE, MIN_BLOCKS)
void cross_entropy_block_kernel(
    const float* __restrict__ logits,
    const int64_t* __restrict__ targets,
    float* __restrict__ out,
    int V
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    int64_t target = targets[row];
    if (target == -100) {
        if (tid == 0) out[row] = 0.0f;
        return;
    }

    const float* __restrict__ row_ptr =
        logits + static_cast<int64_t>(row) * static_cast<int64_t>(V);

    float m = -FLT_MAX;
    float d = 0.0f;

    uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
    int align_offset = (4 - static_cast<int>((addr >> 2) & 3)) & 3;
    int prologue = (align_offset < V) ? align_offset : V;

    if (tid < prologue) {
        float x = __ldg(row_ptr + tid);
        if (x > m) {
            d = d * expf(m - x) + 1.0f;
            m = x;
        } else {
            d += __expf(x - m);
        }
    }

    const float* aligned_ptr = row_ptr + prologue;
    int rem = V - prologue;
    int num_vec = rem >> 2;
    const float4* __restrict__ vec_ptr = reinterpret_cast<const float4*>(aligned_ptr);

    constexpr int UNROLL_STRIDE = 4 * BLOCK_SIZE;
    int main_vecs = num_vec & ~(UNROLL_STRIDE - 1);

    int i = tid;
    for (; i < main_vecs; i += UNROLL_STRIDE) {
        float4 v0 = __ldg(vec_ptr + i);
        float4 v1 = __ldg(vec_ptr + i + BLOCK_SIZE);
        float4 v2 = __ldg(vec_ptr + i + 2 * BLOCK_SIZE);
        float4 v3 = __ldg(vec_ptr + i + 3 * BLOCK_SIZE);

        float m0 = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w));
        float m1 = fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w));
        float m2 = fmaxf(fmaxf(v2.x, v2.y), fmaxf(v2.z, v2.w));
        float m3 = fmaxf(fmaxf(v3.x, v3.y), fmaxf(v3.z, v3.w));
        float local_m = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));

        if (local_m > m) {
            d *= expf(m - local_m);
            m = local_m;
        }

        float s0 = (__expf(v0.x - m) + __expf(v0.y - m)) + (__expf(v0.z - m) + __expf(v0.w - m));
        float s1 = (__expf(v1.x - m) + __expf(v1.y - m)) + (__expf(v1.z - m) + __expf(v1.w - m));
        float s2 = (__expf(v2.x - m) + __expf(v2.y - m)) + (__expf(v2.z - m) + __expf(v2.w - m));
        float s3 = (__expf(v3.x - m) + __expf(v3.y - m)) + (__expf(v3.z - m) + __expf(v3.w - m));
        d += (s0 + s1) + (s2 + s3);
    }

    for (; i < num_vec; i += BLOCK_SIZE) {
        float4 v = __ldg(vec_ptr + i);
        float local_m = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
        if (local_m > m) {
            d *= expf(m - local_m);
            m = local_m;
        }
        d += (__expf(v.x - m) + __expf(v.y - m)) + (__expf(v.z - m) + __expf(v.w - m));
    }

    int epilogue_start = prologue + (num_vec << 2);
    int epi_idx = epilogue_start + tid;
    if (epi_idx < V) {
        float x = __ldg(row_ptr + epi_idx);
        if (x > m) {
            d = d * expf(m - x) + 1.0f;
            m = x;
        } else {
            d += __expf(x - m);
        }
    }

    constexpr int NUM_WARPS = BLOCK_SIZE >> 5;
    __shared__ float smem_m[NUM_WARPS];
    __shared__ float smem_d[NUM_WARPS];

    OnlineMD val = warp_reduce_md({m, d});
    int warp_id = tid >> 5;
    int lane = tid & 31;

    if (lane == 0) {
        smem_m[warp_id] = val.m;
        smem_d[warp_id] = val.d;
    }
    __syncthreads();

    if (warp_id == 0) {
        OnlineMD wval;
        if (lane < NUM_WARPS) {
            wval.m = smem_m[lane];
            wval.d = smem_d[lane];
        } else {
            wval.m = -FLT_MAX;
            wval.d = 0.0f;
        }

        #pragma unroll
        for (int offset = NUM_WARPS >> 1; offset > 0; offset >>= 1) {
            OnlineMD other;
            other.m = __shfl_down_sync(0xffffffff, wval.m, offset);
            other.d = __shfl_down_sync(0xffffffff, wval.d, offset);
            wval = combine_md(wval, other);
        }

        if (lane == 0) {
            float target_logit = __ldg(row_ptr + target);
            double loss = (static_cast<double>(wval.m) - static_cast<double>(target_logit))
                        + log(static_cast<double>(wval.d));
            out[row] = static_cast<float>(loss);
        }
    }
}

torch::Tensor fused_cross_entropy_forward(torch::Tensor logits, torch::Tensor targets) {
    TORCH_CHECK(logits.is_cuda() && targets.is_cuda(), "logits and targets must be CUDA tensors");
    TORCH_CHECK(logits.dim() == 2, "logits must be 2D (B, V)");
    TORCH_CHECK(targets.dim() == 1 && targets.size(0) == logits.size(0), "targets must be 1D (B,)");
    TORCH_CHECK(logits.scalar_type() == torch::kFloat32, "logits must be float32");
    TORCH_CHECK(targets.scalar_type() == torch::kInt64, "targets must be int64");

    c10::cuda::CUDAGuard device_guard(logits.device());

    auto logits_contig = logits.contiguous();
    auto targets_contig = targets.contiguous();

    int B = static_cast<int>(logits_contig.size(0));
    int V = static_cast<int>(logits_contig.size(1));

    auto out = torch::empty({B}, logits_contig.options());
    if (B == 0) {
        return out;
    }

    auto stream = at::cuda::getCurrentCUDAStream();

    const float* logits_ptr = logits_contig.data_ptr<float>();
    const int64_t* targets_ptr = targets_contig.data_ptr<int64_t>();
    float* out_ptr = out.data_ptr<float>();

    if (V <= 512 || (V <= 1024 && B >= 256)) {
        constexpr int WARPS_PER_BLOCK = 4;
        int blocks = (B + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        cross_entropy_warp_kernel<WARPS_PER_BLOCK><<<blocks, WARPS_PER_BLOCK * 32, 0, stream>>>(
            logits_ptr, targets_ptr, out_ptr, B, V
        );
    } else if (B < 128 && V >= 16384) {
        cross_entropy_block_kernel<1024, 1><<<B, 1024, 0, stream>>>(
            logits_ptr, targets_ptr, out_ptr, V
        );
    } else if (B < 256 && V >= 8192) {
        cross_entropy_block_kernel<512, 2><<<B, 512, 0, stream>>>(
            logits_ptr, targets_ptr, out_ptr, V
        );
    } else {
        cross_entropy_block_kernel<256, 4><<<B, 256, 0, stream>>>(
            logits_ptr, targets_ptr, out_ptr, V
        );
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_cpp_source = r"""
torch::Tensor fused_cross_entropy_forward(torch::Tensor logits, torch::Tensor targets);
"""

_fused_ce_ext = load_inline(
    name="fused_cross_entropy_online_lse",
    cpp_sources=_cpp_source,
    cuda_sources=_cuda_source,
    functions=["fused_cross_entropy_forward"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return _fused_ce_ext.fused_cross_entropy_forward(logits, targets)

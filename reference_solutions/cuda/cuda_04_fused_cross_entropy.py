"""Reference custom CUDA kernel for cuda_04_fused_cross_entropy."""

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

__device__ __forceinline__ void warp_online_reduce(float& m, float& l) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m_other = __shfl_down_sync(0xffffffff, m, offset);
        float l_other = __shfl_down_sync(0xffffffff, l, offset);
        float m_new = fmaxf(m, m_other);
        l = l * expf(m - m_new) + l_other * expf(m_other - m_new);
        m = m_new;
    }
}

__global__ void fused_cross_entropy_kernel(
    const float* __restrict__ logits,
    const int64_t* __restrict__ targets,
    float* __restrict__ out,
    int V
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int num_warps = blockDim.x >> 5;

    const float* row_ptr = logits + (size_t)row * V;
    __shared__ float sm_m[32];
    __shared__ float sm_l[32];

    float m = -FLT_MAX;
    float l = 0.0f;
    for (int col = tid; col < V; col += blockDim.x) {
        float v = row_ptr[col];
        float m_new = fmaxf(m, v);
        l = l * expf(m - m_new) + expf(v - m_new);
        m = m_new;
    }

    warp_online_reduce(m, l);
    if (lane == 0) {
        sm_m[warp_id] = m;
        sm_l[warp_id] = l;
    }
    __syncthreads();

    if (warp_id == 0) {
        float wm = (tid < num_warps) ? sm_m[tid] : -FLT_MAX;
        float wl = (tid < num_warps) ? sm_l[tid] : 0.0f;
        warp_online_reduce(wm, wl);
        if (tid == 0) {
            int64_t tgt = targets[row];
            float lse = wm + logf(wl);
            out[row] = lse - row_ptr[tgt];
        }
    }
}

torch::Tensor fused_cross_entropy_cuda(torch::Tensor logits, torch::Tensor targets) {
    logits = logits.contiguous();
    targets = targets.contiguous();
    int B = logits.size(0);
    int V = logits.size(1);
    auto out = torch::empty({B}, logits.options());
    fused_cross_entropy_kernel<<<B, 256>>>(
        logits.data_ptr<float>(), targets.data_ptr<int64_t>(), out.data_ptr<float>(), V
    );
    return out;
}
"""

_CPP_SRC = "torch::Tensor fused_cross_entropy_cuda(torch::Tensor logits, torch::Tensor targets);"

_ext = load_inline(
    name="ref_cuda_04_fused_cross_entropy",
    cpp_sources=_CPP_SRC,
    cuda_sources=_CUDA_SRC,
    functions=["fused_cross_entropy_cuda"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return _ext.fused_cross_entropy_cuda(logits, targets)

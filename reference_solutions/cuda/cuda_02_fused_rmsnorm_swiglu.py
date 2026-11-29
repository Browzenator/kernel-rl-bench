"""Reference custom CUDA kernel for cuda_02_fused_rmsnorm_swiglu."""

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__global__ void fused_rmsnorm_swiglu_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gate,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int D,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int num_warps = blockDim.x >> 5;

    const float* x_row = x + (size_t)row * D;
    const float* g_row = gate + (size_t)row * D;
    float* o_row = out + (size_t)row * D;

    __shared__ float smem[32];

    float sq_sum = 0.0f;
    for (int col = tid; col < D; col += blockDim.x) {
        float v = x_row[col];
        sq_sum += v * v;
    }
    sq_sum = warp_reduce_sum(sq_sum);
    if (lane == 0) smem[warp_id] = sq_sum;
    __syncthreads();

    float total = (tid < num_warps) ? smem[tid] : 0.0f;
    if (warp_id == 0) total = warp_reduce_sum(total);
    if (tid == 0) smem[0] = rsqrtf(total / (float)D + eps);
    __syncthreads();
    float inv_rms = smem[0];

    for (int col = tid; col < D; col += blockDim.x) {
        float normed = x_row[col] * inv_rms * weight[col];
        float silu_val = normed / (1.0f + expf(-normed));
        o_row[col] = silu_val * g_row[col];
    }
}

torch::Tensor fused_rmsnorm_swiglu_cuda(torch::Tensor x, torch::Tensor gate, torch::Tensor weight, float eps) {
    x = x.contiguous();
    gate = gate.contiguous();
    weight = weight.contiguous();
    auto out = torch::empty_like(x);
    int B = x.size(0);
    int D = x.size(1);
    fused_rmsnorm_swiglu_kernel<<<B, 256>>>(
        x.data_ptr<float>(),
        gate.data_ptr<float>(),
        weight.data_ptr<float>(),
        out.data_ptr<float>(),
        D,
        eps
    );
    return out;
}
"""

_CPP_SRC = "torch::Tensor fused_rmsnorm_swiglu_cuda(torch::Tensor x, torch::Tensor gate, torch::Tensor weight, float eps);"

_ext = load_inline(
    name="ref_cuda_02_fused_rmsnorm_swiglu",
    cpp_sources=_CPP_SRC,
    cuda_sources=_CUDA_SRC,
    functions=["fused_rmsnorm_swiglu_cuda"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return _ext.fused_rmsnorm_swiglu_cuda(x, gate, weight, float(self.eps))

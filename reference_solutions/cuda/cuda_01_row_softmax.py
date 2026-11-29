"""Reference custom CUDA kernel for cuda_01_row_softmax."""

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__global__ void row_softmax_kernel(const float* __restrict__ x, float* __restrict__ out, int N) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int num_warps = blockDim.x >> 5;

    const float* x_row = x + (size_t)row * N;
    float* out_row = out + (size_t)row * N;

    __shared__ float smem[32];

    float local_max = -FLT_MAX;
    for (int col = tid; col < N; col += blockDim.x) {
        local_max = fmaxf(local_max, x_row[col]);
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) smem[warp_id] = local_max;
    __syncthreads();

    float row_max = (tid < num_warps) ? smem[tid] : -FLT_MAX;
    if (warp_id == 0) row_max = warp_reduce_max(row_max);
    if (tid == 0) smem[0] = row_max;
    __syncthreads();
    row_max = smem[0];

    float local_sum = 0.0f;
    for (int col = tid; col < N; col += blockDim.x) {
        local_sum += expf(x_row[col] - row_max);
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) smem[warp_id] = local_sum;
    __syncthreads();

    float row_sum = (tid < num_warps) ? smem[tid] : 0.0f;
    if (warp_id == 0) row_sum = warp_reduce_sum(row_sum);
    if (tid == 0) smem[0] = row_sum;
    __syncthreads();
    float inv_sum = 1.0f / smem[0];

    for (int col = tid; col < N; col += blockDim.x) {
        out_row[col] = expf(x_row[col] - row_max) * inv_sum;
    }
}

torch::Tensor row_softmax_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kFloat32, "Expected 2D float32 CUDA tensor");
    x = x.contiguous();
    auto out = torch::empty_like(x);
    int B = x.size(0);
    int N = x.size(1);
    int threads = 256;
    row_softmax_kernel<<<B, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), N);
    return out;
}
"""

_CPP_SRC = "torch::Tensor row_softmax_cuda(torch::Tensor x);"

_ext = load_inline(
    name="ref_cuda_01_row_softmax",
    cpp_sources=_CPP_SRC,
    cuda_sources=_CUDA_SRC,
    functions=["row_softmax_cuda"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _ext.row_softmax_cuda(x)

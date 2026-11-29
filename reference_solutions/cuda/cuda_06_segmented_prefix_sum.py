"""Reference custom CUDA kernel for cuda_06_segmented_prefix_sum."""

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float warp_inclusive_scan(float val) {
    int lane = threadIdx.x & 31;
    for (int offset = 1; offset < 32; offset <<= 1) {
        float n = __shfl_up_sync(0xffffffff, val, offset);
        if (lane >= offset) val += n;
    }
    return val;
}

__global__ void row_inclusive_scan_kernel(const float* __restrict__ x, float* __restrict__ out, int N) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int num_warps = blockDim.x >> 5;

    const float* x_row = x + (size_t)row * N;
    float* o_row = out + (size_t)row * N;

    __shared__ float warp_sums[32];
    __shared__ float chunk_carry;
    if (tid == 0) chunk_carry = 0.0f;
    __syncthreads();

    for (int base = 0; base < N; base += blockDim.x) {
        int col = base + tid;
        float v = (col < N) ? x_row[col] : 0.0f;
        float scanned = warp_inclusive_scan(v);

        if (lane == 31) warp_sums[warp_id] = scanned;
        __syncthreads();

        if (warp_id == 0) {
            float ws = (tid < num_warps) ? warp_sums[tid] : 0.0f;
            ws = warp_inclusive_scan(ws);
            if (tid < num_warps) warp_sums[tid] = ws;
        }
        __syncthreads();

        float block_prefix = (warp_id > 0) ? warp_sums[warp_id - 1] : 0.0f;
        float total_val = chunk_carry + block_prefix + scanned;
        if (col < N) o_row[col] = total_val;
        __syncthreads();

        if (tid == 0) chunk_carry += warp_sums[num_warps - 1];
        __syncthreads();
    }
}

torch::Tensor row_inclusive_scan_cuda(torch::Tensor x) {
    x = x.contiguous();
    auto out = torch::empty_like(x);
    int B = x.size(0);
    int N = x.size(1);
    row_inclusive_scan_kernel<<<B, 256>>>(x.data_ptr<float>(), out.data_ptr<float>(), N);
    return out;
}
"""

_CPP_SRC = "torch::Tensor row_inclusive_scan_cuda(torch::Tensor x);"

_ext = load_inline(
    name="ref_cuda_06_segmented_prefix_sum",
    cpp_sources=_CPP_SRC,
    cuda_sources=_CUDA_SRC,
    functions=["row_inclusive_scan_cuda"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _ext.row_inclusive_scan_cuda(x)

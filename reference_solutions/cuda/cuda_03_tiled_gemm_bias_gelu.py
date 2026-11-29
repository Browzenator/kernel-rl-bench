"""Reference custom CUDA kernel for cuda_03_tiled_gemm_bias_gelu."""

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math.h>

#define TILE 32

__global__ void tiled_gemm_bias_gelu_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K
) {
    __shared__ float As[TILE][TILE + 1];
    __shared__ float Bs[TILE][TILE + 1];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    int num_tiles = (K + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        float x = acc + bias[col];
        const float kSqrt2OverPi = 0.7978845608028654f;
        float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
        C[row * N + col] = 0.5f * x * (1.0f + tanhf(inner));
    }
}

torch::Tensor tiled_gemm_bias_gelu_cuda(torch::Tensor a, torch::Tensor b, torch::Tensor bias) {
    a = a.contiguous();
    b = b.contiguous();
    bias = bias.contiguous();
    int M = a.size(0);
    int K = a.size(1);
    int N = b.size(1);
    auto out = torch::empty({M, N}, a.options());
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    tiled_gemm_bias_gelu_kernel<<<grid, block>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), M, N, K
    );
    return out;
}
"""

_CPP_SRC = "torch::Tensor tiled_gemm_bias_gelu_cuda(torch::Tensor a, torch::Tensor b, torch::Tensor bias);"

_ext = load_inline(
    name="ref_cuda_03_tiled_gemm_bias_gelu",
    cpp_sources=_CPP_SRC,
    cuda_sources=_CUDA_SRC,
    functions=["tiled_gemm_bias_gelu_cuda"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        return _ext.tiled_gemm_bias_gelu_cuda(a, b, bias)

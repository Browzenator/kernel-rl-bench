"""Reference custom CUDA kernel for cuda_05_flash_causal_attention."""

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

#define BLOCK_M 32
#define BLOCK_N 32
#define MAX_D 64

__global__ void flash_causal_attn_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int T, int D, float scale
) {
    int bh = blockIdx.y;
    int q_idx = blockIdx.x * BLOCK_M + threadIdx.x;

    const float* q_base = Q + (size_t)bh * T * D;
    const float* k_base = K + (size_t)bh * T * D;
    const float* v_base = V + (size_t)bh * T * D;
    float* o_base = O + (size_t)bh * T * D;

    __shared__ float Ks[BLOCK_N][MAX_D];
    __shared__ float Vs[BLOCK_N][MAX_D];

    float q_reg[MAX_D];
    float o_reg[MAX_D];
    for (int d = 0; d < D; ++d) {
        q_reg[d] = (q_idx < T) ? q_base[q_idx * D + d] : 0.0f;
        o_reg[d] = 0.0f;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    int max_q_in_block = min(T - 1, (blockIdx.x + 1) * BLOCK_M - 1);
    int num_kv_tiles = (max_q_in_block + BLOCK_N) / BLOCK_N;

    for (int tile = 0; tile < num_kv_tiles; ++tile) {
        int kv_start = tile * BLOCK_N;
        int kv_idx = kv_start + threadIdx.x;
        for (int d = 0; d < D; ++d) {
            if (kv_idx < T) {
                Ks[threadIdx.x][d] = k_base[kv_idx * D + d];
                Vs[threadIdx.x][d] = v_base[kv_idx * D + d];
            } else {
                Ks[threadIdx.x][d] = 0.0f;
                Vs[threadIdx.x][d] = 0.0f;
            }
        }
        __syncthreads();

        if (q_idx < T) {
            int limit = min(BLOCK_N, T - kv_start);
            for (int j = 0; j < limit; ++j) {
                int k_pos = kv_start + j;
                if (k_pos > q_idx) break;
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dot += q_reg[d] * Ks[j][d];
                }
                float s = dot * scale;
                float m_new = fmaxf(m_i, s);
                float alpha = expf(m_i - m_new);
                float p = expf(s - m_new);
                l_i = l_i * alpha + p;
                for (int d = 0; d < D; ++d) {
                    o_reg[d] = o_reg[d] * alpha + p * Vs[j][d];
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_idx < T) {
        float inv_l = 1.0f / l_i;
        for (int d = 0; d < D; ++d) {
            o_base[q_idx * D + d] = o_reg[d] * inv_l;
        }
    }
}

torch::Tensor flash_causal_attn_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor v) {
    q = q.contiguous();
    k = k.contiguous();
    v = v.contiguous();
    int B = q.size(0);
    int H = q.size(1);
    int T = q.size(2);
    int D = q.size(3);
    TORCH_CHECK(D <= MAX_D, "Reference kernel supports D <= 64");
    auto out = torch::empty_like(q);
    dim3 grid((T + BLOCK_M - 1) / BLOCK_M, B * H);
    dim3 block(BLOCK_M);
    float scale = 1.0f / sqrtf((float)D);
    flash_causal_attn_kernel<<<grid, block>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), out.data_ptr<float>(), T, D, scale
    );
    return out;
}
"""

_CPP_SRC = "torch::Tensor flash_causal_attn_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor v);"

_ext = load_inline(
    name="ref_cuda_05_flash_causal_attention",
    cpp_sources=_CPP_SRC,
    cuda_sources=_CUDA_SRC,
    functions=["flash_causal_attn_cuda"],
    extra_cuda_cflags=["-O3"],
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return _ext.flash_causal_attn_cuda(q, k, v)

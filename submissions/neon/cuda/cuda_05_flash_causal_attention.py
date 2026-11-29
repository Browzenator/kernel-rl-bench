import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cfloat>
#include <cstdint>

template <int BR, int BC, int HEAD_DIM>
__global__ __launch_bounds__((BR / 16) * 32, 3)
void flash_causal_attn_f32_aligned_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int Tq,
    int Tk,
    float scale
) {
    constexpr int NUM_WARPS = BR / 16;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int D4 = HEAD_DIM / 4;
    constexpr int D_CHUNKS = HEAD_DIM / 32;
    constexpr int O_COLS = HEAD_DIM / 8;

    const int bh = blockIdx.x;
    const int num_q_blocks = gridDim.y;
    const int q_block = num_q_blocks - 1 - blockIdx.y;
    const int q_block_start = q_block * BR;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int lane_r = lane >> 3;
    const int lane_c = lane & 7;

    const float* Q_bh = Q + (int64_t)bh * Tq * HEAD_DIM;
    const float* K_bh = K + (int64_t)bh * Tk * HEAD_DIM;
    const float* V_bh = V + (int64_t)bh * Tk * HEAD_DIM;
    float* O_bh = O + (int64_t)bh * Tq * HEAD_DIM;

    const float4* Q_bh_f4 = reinterpret_cast<const float4*>(Q_bh);
    const float4* K_bh_f4 = reinterpret_cast<const float4*>(K_bh);
    const float4* V_bh_f4 = reinterpret_cast<const float4*>(V_bh);
    float4* O_bh_f4 = reinterpret_cast<float4*>(O_bh);

    __shared__ __align__(16) float q_smem[BR * HEAD_DIM];
    __shared__ __align__(16) float k_smem[BC * HEAD_DIM];
    __shared__ __align__(16) float v_smem[BC * HEAD_DIM];

    float4* q_smem_f4 = reinterpret_cast<float4*>(q_smem);
    float4* k_smem_f4 = reinterpret_cast<float4*>(k_smem);
    float4* v_smem_f4 = reinterpret_cast<float4*>(v_smem);

    // Cooperative coalesced load of Q tile with pre-scaling and XOR bank-conflict-free swizzle
    constexpr int ROW_STEP = NUM_THREADS / D4;
    const int init_r = tid / D4;
    const int col4 = tid & (D4 - 1);

    #pragma unroll
    for (int r = init_r; r < BR; r += ROW_STEP) {
        const int q_row = q_block_start + r;
        float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (q_row < Tq) {
            val = Q_bh_f4[(int64_t)q_row * D4 + col4];
            val.x *= scale;
            val.y *= scale;
            val.z *= scale;
            val.w *= scale;
        }
        q_smem_f4[r * D4 + (col4 ^ (r & 7))] = val;
    }

    float O_reg[4][O_COLS];
    float m[4];
    float l[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
        #pragma unroll
        for (int d = 0; d < O_COLS; ++d) {
            O_reg[i][d] = 0.0f;
        }
    }

    const int last_q_in_block = min(Tq - 1, q_block_start + BR - 1);
    const int max_k = min(Tk, last_q_in_block + 1);
    const int num_k_tiles = (max_k > 0) ? ((max_k + BC - 1) / BC) : 0;

    const int warp_q_min = q_block_start + warp_id * 16;
    const int warp_q_max = warp_q_min + 15;
    const int r0 = warp_id * 16 + lane_r;
    const int r1 = r0 + 4;
    const int r2 = r0 + 8;
    const int r3 = r0 + 12;

    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int k_start = k_tile * BC;

        if (k_start + BC <= Tk) {
            #pragma unroll
            for (int c = init_r; c < BC; c += ROW_STEP) {
                const int64_t k_row = k_start + c;
                const float4 kval = K_bh_f4[k_row * D4 + col4];
                const float4 vval = V_bh_f4[k_row * D4 + col4];
                k_smem_f4[c * D4 + (col4 ^ (c & 7))] = kval;
                v_smem_f4[c * D4 + col4] = vval;
            }
        } else {
            #pragma unroll
            for (int c = init_r; c < BC; c += ROW_STEP) {
                const int k_row = k_start + c;
                float4 kval = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 vval = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (k_row < Tk) {
                    kval = K_bh_f4[(int64_t)k_row * D4 + col4];
                    vval = V_bh_f4[(int64_t)k_row * D4 + col4];
                }
                k_smem_f4[c * D4 + (col4 ^ (c & 7))] = kval;
                v_smem_f4[c * D4 + col4] = vval;
            }
        }

        __syncthreads();

        if (k_start <= warp_q_max && warp_q_min < Tq) {
            float S[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                S[i][0] = 0.0f;
                S[i][1] = 0.0f;
                S[i][2] = 0.0f;
                S[i][3] = 0.0f;
            }

            // S = Q_tile @ K_tile^T (2D register-tiled, zero bank conflicts)
            #pragma unroll 4
            for (int d4 = 0; d4 < D4; ++d4) {
                const int sw_r0 = d4 ^ lane_r;
                const int sw_r1 = d4 ^ (lane_r | 4);
                const int sw_c = d4 ^ lane_c;

                const float4 q0 = q_smem_f4[r0 * D4 + sw_r0];
                const float4 q1 = q_smem_f4[r1 * D4 + sw_r1];
                const float4 q2 = q_smem_f4[r2 * D4 + sw_r0];
                const float4 q3 = q_smem_f4[r3 * D4 + sw_r1];

                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 kj = k_smem_f4[(lane_c + j * 8) * D4 + sw_c];
                    S[0][j] = fmaf(q0.x, kj.x, S[0][j]);
                    S[1][j] = fmaf(q1.x, kj.x, S[1][j]);
                    S[2][j] = fmaf(q2.x, kj.x, S[2][j]);
                    S[3][j] = fmaf(q3.x, kj.x, S[3][j]);

                    S[0][j] = fmaf(q0.y, kj.y, S[0][j]);
                    S[1][j] = fmaf(q1.y, kj.y, S[1][j]);
                    S[2][j] = fmaf(q2.y, kj.y, S[2][j]);
                    S[3][j] = fmaf(q3.y, kj.y, S[3][j]);

                    S[0][j] = fmaf(q0.z, kj.z, S[0][j]);
                    S[1][j] = fmaf(q1.z, kj.z, S[1][j]);
                    S[2][j] = fmaf(q2.z, kj.z, S[2][j]);
                    S[3][j] = fmaf(q3.z, kj.z, S[3][j]);

                    S[0][j] = fmaf(q0.w, kj.w, S[0][j]);
                    S[1][j] = fmaf(q1.w, kj.w, S[1][j]);
                    S[2][j] = fmaf(q2.w, kj.w, S[2][j]);
                    S[3][j] = fmaf(q3.w, kj.w, S[3][j]);
                }
            }

            // Online Softmax across 8 lanes (lane_c = 0..7)
            float alpha[4];
            const bool full_tile = (k_start + BC - 1 <= warp_q_min) && (k_start + BC <= Tk);

            if (full_tile) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float row_max = fmaxf(fmaxf(S[i][0], S[i][1]), fmaxf(S[i][2], S[i][3]));
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 1));
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 2));
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 4));

                    const float m_new = fmaxf(m[i], row_max);
                    const float a = (m[i] == -INFINITY) ? 0.0f : __expf(m[i] - m_new);
                    alpha[i] = a;

                    const float p0 = __expf(S[i][0] - m_new);
                    const float p1 = __expf(S[i][1] - m_new);
                    const float p2 = __expf(S[i][2] - m_new);
                    const float p3 = __expf(S[i][3] - m_new);
                    S[i][0] = p0;
                    S[i][1] = p1;
                    S[i][2] = p2;
                    S[i][3] = p3;

                    float row_sum = (p0 + p1) + (p2 + p3);
                    row_sum += __shfl_xor_sync(0xffffffff, row_sum, 1);
                    row_sum += __shfl_xor_sync(0xffffffff, row_sum, 2);
                    row_sum += __shfl_xor_sync(0xffffffff, row_sum, 4);

                    l[i] = fmaf(l[i], a, row_sum);
                    m[i] = m_new;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int q_row = warp_q_min + lane_r + i * 4;
                    const int max_valid_k = min(q_row, Tk - 1);

                    float row_max = -INFINITY;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int k_col = k_start + lane_c + j * 8;
                        if (k_col <= max_valid_k) {
                            row_max = fmaxf(row_max, S[i][j]);
                        }
                    }
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 1));
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 2));
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 4));

                    if (row_max > -INFINITY) {
                        const float m_new = fmaxf(m[i], row_max);
                        const float a = (m[i] == -INFINITY) ? 0.0f : __expf(m[i] - m_new);
                        alpha[i] = a;

                        float row_sum = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int k_col = k_start + lane_c + j * 8;
                            const float p = (k_col <= max_valid_k) ? __expf(S[i][j] - m_new) : 0.0f;
                            S[i][j] = p;
                            row_sum += p;
                        }
                        row_sum += __shfl_xor_sync(0xffffffff, row_sum, 1);
                        row_sum += __shfl_xor_sync(0xffffffff, row_sum, 2);
                        row_sum += __shfl_xor_sync(0xffffffff, row_sum, 4);

                        l[i] = fmaf(l[i], a, row_sum);
                        m[i] = m_new;
                    } else {
                        alpha[i] = 1.0f;
                        S[i][0] = 0.0f;
                        S[i][1] = 0.0f;
                        S[i][2] = 0.0f;
                        S[i][3] = 0.0f;
                    }
                }
            }

            // Rescale running O accumulator
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = alpha[i];
                #pragma unroll
                for (int d = 0; d < O_COLS; ++d) {
                    O_reg[i][d] *= a;
                }
            }

            // O += P @ V using register warp shuffles (zero smem writes for P)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll 4
                for (int src_c = 0; src_c < 8; ++src_c) {
                    const int src_lane = (lane_r << 3) | src_c;
                    const int k = (j << 3) | src_c;
                    const float p0 = __shfl_sync(0xffffffff, S[0][j], src_lane);
                    const float p1 = __shfl_sync(0xffffffff, S[1][j], src_lane);
                    const float p2 = __shfl_sync(0xffffffff, S[2][j], src_lane);
                    const float p3 = __shfl_sync(0xffffffff, S[3][j], src_lane);

                    #pragma unroll
                    for (int dc = 0; dc < D_CHUNKS; ++dc) {
                        const float4 v = v_smem_f4[k * D4 + dc * 8 + lane_c];
                        const int off = dc * 4;
                        O_reg[0][off + 0] = fmaf(p0, v.x, O_reg[0][off + 0]);
                        O_reg[1][off + 0] = fmaf(p1, v.x, O_reg[1][off + 0]);
                        O_reg[2][off + 0] = fmaf(p2, v.x, O_reg[2][off + 0]);
                        O_reg[3][off + 0] = fmaf(p3, v.x, O_reg[3][off + 0]);

                        O_reg[0][off + 1] = fmaf(p0, v.y, O_reg[0][off + 1]);
                        O_reg[1][off + 1] = fmaf(p1, v.y, O_reg[1][off + 1]);
                        O_reg[2][off + 1] = fmaf(p2, v.y, O_reg[2][off + 1]);
                        O_reg[3][off + 1] = fmaf(p3, v.y, O_reg[3][off + 1]);

                        O_reg[0][off + 2] = fmaf(p0, v.z, O_reg[0][off + 2]);
                        O_reg[1][off + 2] = fmaf(p1, v.z, O_reg[1][off + 2]);
                        O_reg[2][off + 2] = fmaf(p2, v.z, O_reg[2][off + 2]);
                        O_reg[3][off + 2] = fmaf(p3, v.z, O_reg[3][off + 2]);

                        O_reg[0][off + 3] = fmaf(p0, v.w, O_reg[0][off + 3]);
                        O_reg[1][off + 3] = fmaf(p1, v.w, O_reg[1][off + 3]);
                        O_reg[2][off + 3] = fmaf(p2, v.w, O_reg[2][off + 3]);
                        O_reg[3][off + 3] = fmaf(p3, v.w, O_reg[3][off + 3]);
                    }
                }
            }
        }

        if (k_tile + 1 < num_k_tiles) {
            __syncthreads();
        }
    }

    // Final normalization and coalesced float4 global stores
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q_row = warp_q_min + lane_r + i * 4;
        if (q_row < Tq) {
            const float inv_l = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;
            #pragma unroll
            for (int dc = 0; dc < D_CHUNKS; ++dc) {
                const int off = dc * 4;
                const float4 out = make_float4(
                    O_reg[i][off + 0] * inv_l,
                    O_reg[i][off + 1] * inv_l,
                    O_reg[i][off + 2] * inv_l,
                    O_reg[i][off + 3] * inv_l
                );
                O_bh_f4[(int64_t)q_row * D4 + dc * 8 + lane_c] = out;
            }
        }
    }
}

template <int BR, int BC>
__global__ __launch_bounds__((BR / 16) * 32, 3)
void flash_causal_attn_f32_pad64_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int Tq,
    int Tk,
    int D,
    float scale
) {
    constexpr int NUM_WARPS = BR / 16;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int D4 = 16;

    const int bh = blockIdx.x;
    const int num_q_blocks = gridDim.y;
    const int q_block = num_q_blocks - 1 - blockIdx.y;
    const int q_block_start = q_block * BR;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int lane_r = lane >> 3;
    const int lane_c = lane & 7;

    const float* Q_bh = Q + (int64_t)bh * Tq * D;
    const float* K_bh = K + (int64_t)bh * Tk * D;
    const float* V_bh = V + (int64_t)bh * Tk * D;
    float* O_bh = O + (int64_t)bh * Tq * D;

    __shared__ __align__(16) float q_smem[BR * 64];
    __shared__ __align__(16) float k_smem[BC * 64];
    __shared__ __align__(16) float v_smem[BC * 64];

    float4* q_smem_f4 = reinterpret_cast<float4*>(q_smem);
    float4* k_smem_f4 = reinterpret_cast<float4*>(k_smem);
    float4* v_smem_f4 = reinterpret_cast<float4*>(v_smem);

    constexpr int ROW_STEP = NUM_THREADS / 64;
    const int init_r = tid / 64;
    const int d_col = tid & 63;
    const int col4 = d_col >> 2;
    const int sub = d_col & 3;

    #pragma unroll
    for (int r = init_r; r < BR; r += ROW_STEP) {
        const int q_row = q_block_start + r;
        const float val = (q_row < Tq && d_col < D) ? (Q_bh[(int64_t)q_row * D + d_col] * scale) : 0.0f;
        const int swiz_d = ((col4 ^ (r & 7)) << 2) | sub;
        q_smem[r * 64 + swiz_d] = val;
    }

    float O_reg[4][8];
    float m[4];
    float l[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            O_reg[i][d] = 0.0f;
        }
    }

    const int last_q_in_block = min(Tq - 1, q_block_start + BR - 1);
    const int max_k = min(Tk, last_q_in_block + 1);
    const int num_k_tiles = (max_k > 0) ? ((max_k + BC - 1) / BC) : 0;
    const int d4_max = (D + 3) >> 2;

    const int warp_q_min = q_block_start + warp_id * 16;
    const int warp_q_max = warp_q_min + 15;
    const int r0 = warp_id * 16 + lane_r;
    const int r1 = r0 + 4;
    const int r2 = r0 + 8;
    const int r3 = r0 + 12;

    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
        const int k_start = k_tile * BC;

        #pragma unroll
        for (int c = init_r; c < BC; c += ROW_STEP) {
            const int k_row = k_start + c;
            const bool valid = (k_row < Tk && d_col < D);
            const float kval = valid ? K_bh[(int64_t)k_row * D + d_col] : 0.0f;
            const float vval = valid ? V_bh[(int64_t)k_row * D + d_col] : 0.0f;
            const int swiz_d = ((col4 ^ (c & 7)) << 2) | sub;
            k_smem[c * 64 + swiz_d] = kval;
            v_smem[c * 64 + d_col] = vval;
        }

        __syncthreads();

        if (k_start <= warp_q_max && warp_q_min < Tq) {
            float S[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                S[i][0] = 0.0f;
                S[i][1] = 0.0f;
                S[i][2] = 0.0f;
                S[i][3] = 0.0f;
            }

            for (int d4 = 0; d4 < d4_max; ++d4) {
                const int sw_r0 = d4 ^ lane_r;
                const int sw_r1 = d4 ^ (lane_r | 4);
                const int sw_c = d4 ^ lane_c;

                const float4 q0 = q_smem_f4[r0 * D4 + sw_r0];
                const float4 q1 = q_smem_f4[r1 * D4 + sw_r1];
                const float4 q2 = q_smem_f4[r2 * D4 + sw_r0];
                const float4 q3 = q_smem_f4[r3 * D4 + sw_r1];

                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 kj = k_smem_f4[(lane_c + j * 8) * D4 + sw_c];
                    S[0][j] = fmaf(q0.x, kj.x, S[0][j]);
                    S[1][j] = fmaf(q1.x, kj.x, S[1][j]);
                    S[2][j] = fmaf(q2.x, kj.x, S[2][j]);
                    S[3][j] = fmaf(q3.x, kj.x, S[3][j]);

                    S[0][j] = fmaf(q0.y, kj.y, S[0][j]);
                    S[1][j] = fmaf(q1.y, kj.y, S[1][j]);
                    S[2][j] = fmaf(q2.y, kj.y, S[2][j]);
                    S[3][j] = fmaf(q3.y, kj.y, S[3][j]);

                    S[0][j] = fmaf(q0.z, kj.z, S[0][j]);
                    S[1][j] = fmaf(q1.z, kj.z, S[1][j]);
                    S[2][j] = fmaf(q2.z, kj.z, S[2][j]);
                    S[3][j] = fmaf(q3.z, kj.z, S[3][j]);

                    S[0][j] = fmaf(q0.w, kj.w, S[0][j]);
                    S[1][j] = fmaf(q1.w, kj.w, S[1][j]);
                    S[2][j] = fmaf(q2.w, kj.w, S[2][j]);
                    S[3][j] = fmaf(q3.w, kj.w, S[3][j]);
                }
            }

            float alpha[4];
            const bool full_tile = (k_start + BC - 1 <= warp_q_min) && (k_start + BC <= Tk);

            if (full_tile) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float row_max = fmaxf(fmaxf(S[i][0], S[i][1]), fmaxf(S[i][2], S[i][3]));
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 1));
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 2));
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 4));

                    const float m_new = fmaxf(m[i], row_max);
                    const float a = (m[i] == -INFINITY) ? 0.0f : __expf(m[i] - m_new);
                    alpha[i] = a;

                    const float p0 = __expf(S[i][0] - m_new);
                    const float p1 = __expf(S[i][1] - m_new);
                    const float p2 = __expf(S[i][2] - m_new);
                    const float p3 = __expf(S[i][3] - m_new);
                    S[i][0] = p0;
                    S[i][1] = p1;
                    S[i][2] = p2;
                    S[i][3] = p3;

                    float row_sum = (p0 + p1) + (p2 + p3);
                    row_sum += __shfl_xor_sync(0xffffffff, row_sum, 1);
                    row_sum += __shfl_xor_sync(0xffffffff, row_sum, 2);
                    row_sum += __shfl_xor_sync(0xffffffff, row_sum, 4);

                    l[i] = fmaf(l[i], a, row_sum);
                    m[i] = m_new;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int q_row = warp_q_min + lane_r + i * 4;
                    const int max_valid_k = min(q_row, Tk - 1);

                    float row_max = -INFINITY;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int k_col = k_start + lane_c + j * 8;
                        if (k_col <= max_valid_k) {
                            row_max = fmaxf(row_max, S[i][j]);
                        }
                    }
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 1));
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 2));
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 4));

                    if (row_max > -INFINITY) {
                        const float m_new = fmaxf(m[i], row_max);
                        const float a = (m[i] == -INFINITY) ? 0.0f : __expf(m[i] - m_new);
                        alpha[i] = a;

                        float row_sum = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int k_col = k_start + lane_c + j * 8;
                            const float p = (k_col <= max_valid_k) ? __expf(S[i][j] - m_new) : 0.0f;
                            S[i][j] = p;
                            row_sum += p;
                        }
                        row_sum += __shfl_xor_sync(0xffffffff, row_sum, 1);
                        row_sum += __shfl_xor_sync(0xffffffff, row_sum, 2);
                        row_sum += __shfl_xor_sync(0xffffffff, row_sum, 4);

                        l[i] = fmaf(l[i], a, row_sum);
                        m[i] = m_new;
                    } else {
                        alpha[i] = 1.0f;
                        S[i][0] = 0.0f;
                        S[i][1] = 0.0f;
                        S[i][2] = 0.0f;
                        S[i][3] = 0.0f;
                    }
                }
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = alpha[i];
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    O_reg[i][d] *= a;
                }
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll 4
                for (int src_c = 0; src_c < 8; ++src_c) {
                    const int src_lane = (lane_r << 3) | src_c;
                    const int k = (j << 3) | src_c;
                    const float p0 = __shfl_sync(0xffffffff, S[0][j], src_lane);
                    const float p1 = __shfl_sync(0xffffffff, S[1][j], src_lane);
                    const float p2 = __shfl_sync(0xffffffff, S[2][j], src_lane);
                    const float p3 = __shfl_sync(0xffffffff, S[3][j], src_lane);

                    #pragma unroll
                    for (int dc = 0; dc < 2; ++dc) {
                        const float4 v = v_smem_f4[k * D4 + dc * 8 + lane_c];
                        const int off = dc * 4;
                        O_reg[0][off + 0] = fmaf(p0, v.x, O_reg[0][off + 0]);
                        O_reg[1][off + 0] = fmaf(p1, v.x, O_reg[1][off + 0]);
                        O_reg[2][off + 0] = fmaf(p2, v.x, O_reg[2][off + 0]);
                        O_reg[3][off + 0] = fmaf(p3, v.x, O_reg[3][off + 0]);

                        O_reg[0][off + 1] = fmaf(p0, v.y, O_reg[0][off + 1]);
                        O_reg[1][off + 1] = fmaf(p1, v.y, O_reg[1][off + 1]);
                        O_reg[2][off + 1] = fmaf(p2, v.y, O_reg[2][off + 1]);
                        O_reg[3][off + 1] = fmaf(p3, v.y, O_reg[3][off + 1]);

                        O_reg[0][off + 2] = fmaf(p0, v.z, O_reg[0][off + 2]);
                        O_reg[1][off + 2] = fmaf(p1, v.z, O_reg[1][off + 2]);
                        O_reg[2][off + 2] = fmaf(p2, v.z, O_reg[2][off + 2]);
                        O_reg[3][off + 2] = fmaf(p3, v.z, O_reg[3][off + 2]);

                        O_reg[0][off + 3] = fmaf(p0, v.w, O_reg[0][off + 3]);
                        O_reg[1][off + 3] = fmaf(p1, v.w, O_reg[1][off + 3]);
                        O_reg[2][off + 3] = fmaf(p2, v.w, O_reg[2][off + 3]);
                        O_reg[3][off + 3] = fmaf(p3, v.w, O_reg[3][off + 3]);
                    }
                }
            }
        }

        if (k_tile + 1 < num_k_tiles) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q_row = warp_q_min + lane_r + i * 4;
        if (q_row < Tq) {
            const float inv_l = (l[i] > 0.0f) ? (1.0f / l[i]) : 0.0f;
            float* o_ptr = O_bh + (int64_t)q_row * D;
            #pragma unroll
            for (int dc = 0; dc < 2; ++dc) {
                const int base = dc * 32 + lane_c * 4;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    if (base + s < D) {
                        o_ptr[base + s] = O_reg[i][dc * 4 + s] * inv_l;
                    }
                }
            }
        }
    }
}

__global__ void flash_causal_attn_f32_large_d_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int Tq,
    int Tk,
    int D,
    float scale
) {
    const int bh = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int q_row = blockIdx.y * 4 + warp_id;
    if (q_row >= Tq) return;

    __shared__ float s_smem[4][32];

    const float* q_ptr = Q + ((int64_t)bh * Tq + q_row) * D;
    const float* K_bh = K + (int64_t)bh * Tk * D;
    const float* V_bh = V + (int64_t)bh * Tk * D;
    float* o_ptr = O + ((int64_t)bh * Tq + q_row) * D;

    const int max_k = min(Tk, q_row + 1);
    float m = -INFINITY;
    float l = 0.0f;

    if (D <= 256) {
        float o_reg[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) o_reg[c] = 0.0f;
        const int n_chunks = (D + 31) >> 5;

        for (int k_start = 0; k_start < max_k; k_start += 32) {
            const int tile_len = min(32, max_k - k_start);

            for (int j = 0; j < tile_len; ++j) {
                const float* k_ptr = K_bh + (int64_t)(k_start + j) * D;
                float dot = 0.0f;
                for (int d = lane; d < D; d += 32) {
                    dot = fmaf(q_ptr[d], k_ptr[d], dot);
                }
                dot += __shfl_xor_sync(0xffffffff, dot, 16);
                dot += __shfl_xor_sync(0xffffffff, dot, 8);
                dot += __shfl_xor_sync(0xffffffff, dot, 4);
                dot += __shfl_xor_sync(0xffffffff, dot, 2);
                dot += __shfl_xor_sync(0xffffffff, dot, 1);
                if (lane == 0) {
                    s_smem[warp_id][j] = dot * scale;
                }
            }
            __syncwarp();

            const float s = (lane < tile_len) ? s_smem[warp_id][lane] : -INFINITY;
            float row_max = s;
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 16));
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 8));
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 4));
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 2));
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 1));

            const float m_new = fmaxf(m, row_max);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
            const float p = (lane < tile_len) ? __expf(s - m_new) : 0.0f;
            s_smem[warp_id][lane] = p;

            float row_sum = p;
            row_sum += __shfl_xor_sync(0xffffffff, row_sum, 16);
            row_sum += __shfl_xor_sync(0xffffffff, row_sum, 8);
            row_sum += __shfl_xor_sync(0xffffffff, row_sum, 4);
            row_sum += __shfl_xor_sync(0xffffffff, row_sum, 2);
            row_sum += __shfl_xor_sync(0xffffffff, row_sum, 1);

            l = fmaf(l, alpha, row_sum);
            m = m_new;
            __syncwarp();

            for (int c = 0; c < n_chunks; ++c) {
                o_reg[c] *= alpha;
            }
            for (int j = 0; j < tile_len; ++j) {
                const float pj = s_smem[warp_id][j];
                const float* v_ptr = V_bh + (int64_t)(k_start + j) * D;
                for (int c = 0; c < n_chunks; ++c) {
                    const int d = (c << 5) + lane;
                    if (d < D) {
                        o_reg[c] = fmaf(pj, v_ptr[d], o_reg[c]);
                    }
                }
            }
        }

        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int c = 0; c < n_chunks; ++c) {
            const int d = (c << 5) + lane;
            if (d < D) {
                o_ptr[d] = o_reg[c] * inv_l;
            }
        }
    } else {
        for (int d = lane; d < D; d += 32) {
            o_ptr[d] = 0.0f;
        }
        for (int k_start = 0; k_start < max_k; k_start += 32) {
            const int tile_len = min(32, max_k - k_start);

            for (int j = 0; j < tile_len; ++j) {
                const float* k_ptr = K_bh + (int64_t)(k_start + j) * D;
                float dot = 0.0f;
                for (int d = lane; d < D; d += 32) {
                    dot = fmaf(q_ptr[d], k_ptr[d], dot);
                }
                dot += __shfl_xor_sync(0xffffffff, dot, 16);
                dot += __shfl_xor_sync(0xffffffff, dot, 8);
                dot += __shfl_xor_sync(0xffffffff, dot, 4);
                dot += __shfl_xor_sync(0xffffffff, dot, 2);
                dot += __shfl_xor_sync(0xffffffff, dot, 1);
                if (lane == 0) {
                    s_smem[warp_id][j] = dot * scale;
                }
            }
            __syncwarp();

            const float s = (lane < tile_len) ? s_smem[warp_id][lane] : -INFINITY;
            float row_max = s;
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 16));
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 8));
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 4));
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 2));
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffff, row_max, 1));

            const float m_new = fmaxf(m, row_max);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - m_new);
            const float p = (lane < tile_len) ? __expf(s - m_new) : 0.0f;
            s_smem[warp_id][lane] = p;

            float row_sum = p;
            row_sum += __shfl_xor_sync(0xffffffff, row_sum, 16);
            row_sum += __shfl_xor_sync(0xffffffff, row_sum, 8);
            row_sum += __shfl_xor_sync(0xffffffff, row_sum, 4);
            row_sum += __shfl_xor_sync(0xffffffff, row_sum, 2);
            row_sum += __shfl_xor_sync(0xffffffff, row_sum, 1);

            l = fmaf(l, alpha, row_sum);
            m = m_new;
            __syncwarp();

            for (int d = lane; d < D; d += 32) {
                float acc = o_ptr[d] * alpha;
                for (int j = 0; j < tile_len; ++j) {
                    acc = fmaf(s_smem[warp_id][j], V_bh[(int64_t)(k_start + j) * D + d], acc);
                }
                o_ptr[d] = acc;
            }
        }

        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int d = lane; d < D; d += 32) {
            o_ptr[d] *= inv_l;
        }
    }
}

torch::Tensor flash_causal_attention(torch::Tensor q, torch::Tensor k, torch::Tensor v) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "q, k, v must be CUDA tensors");
    TORCH_CHECK(q.scalar_type() == at::kFloat && k.scalar_type() == at::kFloat && v.scalar_type() == at::kFloat,
                "q, k, v must be float32 tensors");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "q, k, v must be 4D (B, H, T, D)");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(), "q, k, v must be contiguous");

    const int B = q.size(0);
    const int H = q.size(1);
    const int Tq = q.size(2);
    const int D = q.size(3);
    const int Tk = k.size(2);

    TORCH_CHECK(k.size(0) == B && k.size(1) == H && k.size(3) == D, "k shape mismatch");
    TORCH_CHECK(v.size(0) == B && v.size(1) == H && v.size(2) == Tk && v.size(3) == D, "v shape mismatch");

    at::cuda::CUDAGuard device_guard(q.device());
    auto out = torch::empty_like(q);
    if (q.numel() == 0) {
        return out;
    }

    const int BH = B * H;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const float* q_ptr = q.data_ptr<float>();
    const float* k_ptr = k.data_ptr<float>();
    const float* v_ptr = v.data_ptr<float>();
    float* o_ptr = out.data_ptr<float>();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(q_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(k_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(v_ptr) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(o_ptr) & 15) == 0);

    const bool use_br64 = ((int64_t)BH * ((Tq + 63) / 64)) >= 128;

    if (D == 64 && aligned16) {
        if (use_br64) {
            dim3 grid(BH, (Tq + 63) / 64);
            flash_causal_attn_f32_aligned_kernel<64, 32, 64><<<grid, 128, 0, stream>>>(
                q_ptr, k_ptr, v_ptr, o_ptr, Tq, Tk, scale
            );
        } else {
            dim3 grid(BH, (Tq + 31) / 32);
            flash_causal_attn_f32_aligned_kernel<32, 32, 64><<<grid, 64, 0, stream>>>(
                q_ptr, k_ptr, v_ptr, o_ptr, Tq, Tk, scale
            );
        }
    } else if (D == 32 && aligned16) {
        if (use_br64) {
            dim3 grid(BH, (Tq + 63) / 64);
            flash_causal_attn_f32_aligned_kernel<64, 32, 32><<<grid, 128, 0, stream>>>(
                q_ptr, k_ptr, v_ptr, o_ptr, Tq, Tk, scale
            );
        } else {
            dim3 grid(BH, (Tq + 31) / 32);
            flash_causal_attn_f32_aligned_kernel<32, 32, 32><<<grid, 64, 0, stream>>>(
                q_ptr, k_ptr, v_ptr, o_ptr, Tq, Tk, scale
            );
        }
    } else if (D <= 64) {
        if (use_br64) {
            dim3 grid(BH, (Tq + 63) / 64);
            flash_causal_attn_f32_pad64_kernel<64, 32><<<grid, 128, 0, stream>>>(
                q_ptr, k_ptr, v_ptr, o_ptr, Tq, Tk, D, scale
            );
        } else {
            dim3 grid(BH, (Tq + 31) / 32);
            flash_causal_attn_f32_pad64_kernel<32, 32><<<grid, 64, 0, stream>>>(
                q_ptr, k_ptr, v_ptr, o_ptr, Tq, Tk, D, scale
            );
        }
    } else {
        dim3 grid(BH, (Tq + 3) / 4);
        flash_causal_attn_f32_large_d_kernel<<<grid, 128, 0, stream>>>(
            q_ptr, k_ptr, v_ptr, o_ptr, Tq, Tk, D, scale
        );
    }

    return out;
}
"""

_CPP_SRC = r"""
torch::Tensor flash_causal_attention(torch::Tensor q, torch::Tensor k, torch::Tensor v);
"""

_flash_attn_ext = load_inline(
    name="flash_causal_attn_cuda_ext",
    cpp_sources=_CPP_SRC,
    cuda_sources=_CUDA_SRC,
    functions=["flash_causal_attention"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if not q.is_contiguous():
            q = q.contiguous()
        if not k.is_contiguous():
            k = k.contiguous()
        if not v.is_contiguous():
            v = v.contiguous()
        return _flash_attn_ext.flash_causal_attention(q, k, v)

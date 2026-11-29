import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

__device__ __forceinline__ float gelu_tanh(float x) {
    if (x >= 10.0f) return x;
    if (x <= -10.0f) return 0.0f;
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    // = x / (1 + exp(-2 * sqrt(2/pi) * x * (1 + 0.044715 * x^2)))
    float x2 = x * x;
    float u = x * fmaf(0.044715f, x2, 1.0f);
    return x / (1.0f + expf(-1.5957691216057308f * u));
}

__device__ __forceinline__ float4 load_float4_safe(
    const float* __restrict__ ptr,
    int row,
    int col,
    int max_row,
    int max_col,
    int ld,
    bool vec_ok
) {
    if (row >= max_row) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (vec_ok && (col + 3 < max_col)) {
        return *reinterpret_cast<const float4*>(ptr + static_cast<size_t>(row) * ld + col);
    }
    const float* row_ptr = ptr + static_cast<size_t>(row) * ld;
    float4 v;
    v.x = (col + 0 < max_col) ? row_ptr[col + 0] : 0.0f;
    v.y = (col + 1 < max_col) ? row_ptr[col + 1] : 0.0f;
    v.z = (col + 2 < max_col) ? row_ptr[col + 2] : 0.0f;
    v.w = (col + 3 < max_col) ? row_ptr[col + 3] : 0.0f;
    return v;
}

template <
    int BM, int BN, int BK,
    int WM, int WN,
    int TM, int TN,
    int NUM_THREADS,
    int MIN_BLOCKS,
    bool ALIGNED
>
__global__ __launch_bounds__(NUM_THREADS, MIN_BLOCKS)
void tiled_gemm_bias_gelu_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ bias,
    float* __restrict__ C,
    int M, int N, int K,
    int grid_m, int grid_n,
    bool a_vec_ok, bool b_vec_ok, bool c_vec_ok, bool bias_vec_ok
) {
    static_assert(BK == 16, "BK must be 16");
    static_assert(BM % 16 == 0, "BM must be a multiple of 16");
    static_assert(BN % 32 == 0, "BN must be a multiple of 32");
    static_assert(BM % WM == 0 && BN % WN == 0, "Tile must be divisible by warp tile");
    static_assert(WM == 4 * TM && WN == 8 * TN, "Warp tile must match 4x8 lane layout");
    static_assert(NUM_THREADS == (BM / WM) * (BN / WN) * 32, "Thread count mismatch");
    static_assert((BM * BK) % (NUM_THREADS * 4) == 0, "A loads mismatch");
    static_assert((BK * BN) % (NUM_THREADS * 4) == 0, "B loads mismatch");

    constexpr int WARPS_N = BN / WN;
    constexpr int TM_ITERS = TM / 4;
    constexpr int TN_ITERS = TN / 4;
    constexpr int AS_STRIDE = BM + 4;

    constexpr int A_THREADS_PER_ROW = BK / 4; // 4
    constexpr int A_ROW_STRIDE = NUM_THREADS / A_THREADS_PER_ROW;
    constexpr int A_LOADS = (BM * BK) / (NUM_THREADS * 4);

    constexpr int B_THREADS_PER_ROW = BN / 4;
    constexpr int B_ROW_STRIDE = NUM_THREADS / B_THREADS_PER_ROW;
    constexpr int B_LOADS = (BK * BN) / (NUM_THREADS * 4);

    // L2-friendly block swizzling in vertical groups of GROUP_M
    constexpr int GROUP_M = 8;
    const int linear_id = blockIdx.x;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id = linear_id / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    const int in_group = linear_id - group_id * num_pid_in_group;
    const int bm = first_pid_m + (in_group % group_size_m);
    const int bn = in_group / group_size_m;

    const int block_m = bm * BM;
    const int block_n = bn * BN;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;
    const int lane_m = lane_id >> 3; // 0..3
    const int lane_n = lane_id & 7;  // 0..7

    // Double-buffered shared memory with bank-conflict-free layout
    __shared__ alignas(16) float As[2][BK][AS_STRIDE];
    __shared__ alignas(16) float Bs[2][BK][BN];

    // Register accumulators
    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const int num_k_tiles = (K + BK - 1) / BK;

    if (num_k_tiles > 0) {
        // Loading coordinates for A (transposed into As with XOR-8 bank swizzle)
        const int a_col = (tid & 3) * 4;
        const int a_row0 = tid >> 2;
        const int a_swizzle_bit = a_col & 8;

        // Loading coordinates for B
        const int b_col = (tid % B_THREADS_PER_ROW) * 4;
        const int b_row0 = tid / B_THREADS_PER_ROW;

        // Precompute gmem pointers for aligned fast path
        const float* a_gmem_ptr[A_LOADS];
        const float* b_gmem_ptr[B_LOADS];
        if (ALIGNED) {
            #pragma unroll
            for (int p = 0; p < A_LOADS; ++p) {
                a_gmem_ptr[p] = A + static_cast<size_t>(block_m + a_row0 + p * A_ROW_STRIDE) * K + a_col;
            }
            #pragma unroll
            for (int p = 0; p < B_LOADS; ++p) {
                b_gmem_ptr[p] = B + static_cast<size_t>(b_row0 + p * B_ROW_STRIDE) * N + (block_n + b_col);
            }
        }

        // Precompute warp-tile smem offsets for inner loop
        int a_smem_off_lo[TM_ITERS];
        int a_smem_off_hi[TM_ITERS];
        #pragma unroll
        for (int ti = 0; ti < TM_ITERS; ++ti) {
            int m_base = warp_m * WM + lane_m * 4 + ti * 16;
            a_smem_off_lo[ti] = m_base;
            a_smem_off_hi[ti] = m_base ^ 8;
        }
        int b_smem_off[TN_ITERS];
        #pragma unroll
        for (int tj = 0; tj < TN_ITERS; ++tj) {
            b_smem_off[tj] = warp_n * WN + lane_n * 4 + tj * 32;
        }

        // Prologue: load tile 0 into shared memory buffer 0
        {
            #pragma unroll
            for (int p = 0; p < A_LOADS; ++p) {
                int r = a_row0 + p * A_ROW_STRIDE;
                float4 v;
                if (ALIGNED) {
                    v = *reinterpret_cast<const float4*>(a_gmem_ptr[p]);
                    a_gmem_ptr[p] += BK;
                } else {
                    v = load_float4_safe(A, block_m + r, a_col, M, K, K, a_vec_ok);
                }
                int m_sw = r ^ a_swizzle_bit;
                As[0][a_col + 0][m_sw] = v.x;
                As[0][a_col + 1][m_sw] = v.y;
                As[0][a_col + 2][m_sw] = v.z;
                As[0][a_col + 3][m_sw] = v.w;
            }
            #pragma unroll
            for (int p = 0; p < B_LOADS; ++p) {
                int r = b_row0 + p * B_ROW_STRIDE;
                float4 v;
                if (ALIGNED) {
                    v = *reinterpret_cast<const float4*>(b_gmem_ptr[p]);
                    b_gmem_ptr[p] += static_cast<size_t>(BK) * N;
                } else {
                    v = load_float4_safe(B, r, block_n + b_col, K, N, N, b_vec_ok);
                }
                *reinterpret_cast<float4*>(&Bs[0][r][b_col]) = v;
            }
        }
        __syncthreads();

        auto compute_k_tile = [&](int buf) {
            const float* As_base = &As[buf][0][0];
            const float* Bs_base = &Bs[buf][0][0];

            const float* a_ptr_lo[TM_ITERS];
            const float* a_ptr_hi[TM_ITERS];
            #pragma unroll
            for (int ti = 0; ti < TM_ITERS; ++ti) {
                a_ptr_lo[ti] = As_base + a_smem_off_lo[ti];
                a_ptr_hi[ti] = As_base + a_smem_off_hi[ti];
            }
            const float* b_ptr[TN_ITERS];
            #pragma unroll
            for (int tj = 0; tj < TN_ITERS; ++tj) {
                b_ptr[tj] = Bs_base + b_smem_off[tj];
            }

            #pragma unroll
            for (int k = 0; k < BK; ++k) {
                float4 a_frag[TM_ITERS];
                float4 b_frag[TN_ITERS];

                #pragma unroll
                for (int ti = 0; ti < TM_ITERS; ++ti) {
                    const float* ap = (k < 8) ? a_ptr_lo[ti] : a_ptr_hi[ti];
                    a_frag[ti] = *reinterpret_cast<const float4*>(ap + k * AS_STRIDE);
                }
                #pragma unroll
                for (int tj = 0; tj < TN_ITERS; ++tj) {
                    b_frag[tj] = *reinterpret_cast<const float4*>(b_ptr[tj] + k * BN);
                }

                #pragma unroll
                for (int ti = 0; ti < TM_ITERS; ++ti) {
                    const float a0 = a_frag[ti].x;
                    const float a1 = a_frag[ti].y;
                    const float a2 = a_frag[ti].z;
                    const float a3 = a_frag[ti].w;
                    const int r0 = ti * 4;

                    #pragma unroll
                    for (int tj = 0; tj < TN_ITERS; ++tj) {
                        const float b0 = b_frag[tj].x;
                        const float b1 = b_frag[tj].y;
                        const float b2 = b_frag[tj].z;
                        const float b3 = b_frag[tj].w;
                        const int c0 = tj * 4;

                        acc[r0 + 0][c0 + 0] = fmaf(a0, b0, acc[r0 + 0][c0 + 0]);
                        acc[r0 + 0][c0 + 1] = fmaf(a0, b1, acc[r0 + 0][c0 + 1]);
                        acc[r0 + 0][c0 + 2] = fmaf(a0, b2, acc[r0 + 0][c0 + 2]);
                        acc[r0 + 0][c0 + 3] = fmaf(a0, b3, acc[r0 + 0][c0 + 3]);

                        acc[r0 + 1][c0 + 0] = fmaf(a1, b0, acc[r0 + 1][c0 + 0]);
                        acc[r0 + 1][c0 + 1] = fmaf(a1, b1, acc[r0 + 1][c0 + 1]);
                        acc[r0 + 1][c0 + 2] = fmaf(a1, b2, acc[r0 + 1][c0 + 2]);
                        acc[r0 + 1][c0 + 3] = fmaf(a1, b3, acc[r0 + 1][c0 + 3]);

                        acc[r0 + 2][c0 + 0] = fmaf(a2, b0, acc[r0 + 2][c0 + 0]);
                        acc[r0 + 2][c0 + 1] = fmaf(a2, b1, acc[r0 + 2][c0 + 1]);
                        acc[r0 + 2][c0 + 2] = fmaf(a2, b2, acc[r0 + 2][c0 + 2]);
                        acc[r0 + 2][c0 + 3] = fmaf(a2, b3, acc[r0 + 2][c0 + 3]);

                        acc[r0 + 3][c0 + 0] = fmaf(a3, b0, acc[r0 + 3][c0 + 0]);
                        acc[r0 + 3][c0 + 1] = fmaf(a3, b1, acc[r0 + 3][c0 + 1]);
                        acc[r0 + 3][c0 + 2] = fmaf(a3, b2, acc[r0 + 3][c0 + 2]);
                        acc[r0 + 3][c0 + 3] = fmaf(a3, b3, acc[r0 + 3][c0 + 3]);
                    }
                }
            }
        };

        // Main software-pipelined K-loop
        for (int kt = 1; kt < num_k_tiles; ++kt) {
            const int cur = (kt - 1) & 1;
            const int nxt = kt & 1;
            const int k_base = kt * BK;

            // Prefetch next K-tile from global memory into registers
            float4 ldg_a[A_LOADS];
            float4 ldg_b[B_LOADS];

            #pragma unroll
            for (int p = 0; p < A_LOADS; ++p) {
                if (ALIGNED) {
                    ldg_a[p] = *reinterpret_cast<const float4*>(a_gmem_ptr[p]);
                    a_gmem_ptr[p] += BK;
                } else {
                    int r = a_row0 + p * A_ROW_STRIDE;
                    ldg_a[p] = load_float4_safe(A, block_m + r, k_base + a_col, M, K, K, a_vec_ok);
                }
            }
            #pragma unroll
            for (int p = 0; p < B_LOADS; ++p) {
                if (ALIGNED) {
                    ldg_b[p] = *reinterpret_cast<const float4*>(b_gmem_ptr[p]);
                    b_gmem_ptr[p] += static_cast<size_t>(BK) * N;
                } else {
                    int r = b_row0 + p * B_ROW_STRIDE;
                    ldg_b[p] = load_float4_safe(B, k_base + r, block_n + b_col, K, N, N, b_vec_ok);
                }
            }

            // Compute current tile while global loads are in flight
            compute_k_tile(cur);

            // Commit prefetched tile to next shared memory buffer
            #pragma unroll
            for (int p = 0; p < A_LOADS; ++p) {
                int r = a_row0 + p * A_ROW_STRIDE;
                int m_sw = r ^ a_swizzle_bit;
                As[nxt][a_col + 0][m_sw] = ldg_a[p].x;
                As[nxt][a_col + 1][m_sw] = ldg_a[p].y;
                As[nxt][a_col + 2][m_sw] = ldg_a[p].z;
                As[nxt][a_col + 3][m_sw] = ldg_a[p].w;
            }
            #pragma unroll
            for (int p = 0; p < B_LOADS; ++p) {
                int r = b_row0 + p * B_ROW_STRIDE;
                *reinterpret_cast<float4*>(&Bs[nxt][r][b_col]) = ldg_b[p];
            }
            __syncthreads();
        }

        // Compute final K-tile
        compute_k_tile((num_k_tiles - 1) & 1);
    }

    // Fused Epilogue: load bias once per column group, apply Bias + Tanh-GELU, store to C
    float4 bias_vec[TN_ITERS];
    #pragma unroll
    for (int tj = 0; tj < TN_ITERS; ++tj) {
        const int g_col = block_n + warp_n * WN + lane_n * 4 + tj * 32;
        if (ALIGNED) {
            bias_vec[tj] = *reinterpret_cast<const float4*>(bias + g_col);
        } else if (bias_vec_ok && (g_col + 3 < N)) {
            bias_vec[tj] = *reinterpret_cast<const float4*>(bias + g_col);
        } else {
            bias_vec[tj].x = (g_col + 0 < N) ? bias[g_col + 0] : 0.0f;
            bias_vec[tj].y = (g_col + 1 < N) ? bias[g_col + 1] : 0.0f;
            bias_vec[tj].z = (g_col + 2 < N) ? bias[g_col + 2] : 0.0f;
            bias_vec[tj].w = (g_col + 3 < N) ? bias[g_col + 3] : 0.0f;
        }
    }

    #pragma unroll
    for (int ti = 0; ti < TM_ITERS; ++ti) {
        const int g_row_base = block_m + warp_m * WM + lane_m * 4 + ti * 16;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int g_row = g_row_base + r;
            if (!ALIGNED && g_row >= M) continue;
            float* c_row_ptr = C + static_cast<size_t>(g_row) * N;

            #pragma unroll
            for (int tj = 0; tj < TN_ITERS; ++tj) {
                const int g_col = block_n + warp_n * WN + lane_n * 4 + tj * 32;
                const int ar = ti * 4 + r;
                const int ac = tj * 4;

                float4 out;
                out.x = gelu_tanh(acc[ar][ac + 0] + bias_vec[tj].x);
                out.y = gelu_tanh(acc[ar][ac + 1] + bias_vec[tj].y);
                out.z = gelu_tanh(acc[ar][ac + 2] + bias_vec[tj].z);
                out.w = gelu_tanh(acc[ar][ac + 3] + bias_vec[tj].w);

                if (ALIGNED) {
                    *reinterpret_cast<float4*>(c_row_ptr + g_col) = out;
                } else if (c_vec_ok && (g_col + 3 < N)) {
                    *reinterpret_cast<float4*>(c_row_ptr + g_col) = out;
                } else {
                    if (g_col + 0 < N) c_row_ptr[g_col + 0] = out.x;
                    if (g_col + 1 < N) c_row_ptr[g_col + 1] = out.y;
                    if (g_col + 2 < N) c_row_ptr[g_col + 2] = out.z;
                    if (g_col + 3 < N) c_row_ptr[g_col + 3] = out.w;
                }
            }
        }
    }
}

template <
    int BM, int BN, int BK,
    int WM, int WN,
    int TM, int TN,
    int NUM_THREADS,
    int MIN_BLOCKS
>
void launch_gemm_config(
    const float* A, const float* B, const float* bias, float* C,
    int M, int N, int K,
    cudaStream_t stream
) {
    const int grid_m = (M + BM - 1) / BM;
    const int grid_n = (N + BN - 1) / BN;
    const dim3 grid(grid_m * grid_n);
    const dim3 block(NUM_THREADS);

    const bool a_ptr_aligned = (reinterpret_cast<uintptr_t>(A) & 15) == 0;
    const bool b_ptr_aligned = (reinterpret_cast<uintptr_t>(B) & 15) == 0;
    const bool c_ptr_aligned = (reinterpret_cast<uintptr_t>(C) & 15) == 0;
    const bool bias_ptr_aligned = (reinterpret_cast<uintptr_t>(bias) & 15) == 0;

    const bool a_vec_ok = ((K & 3) == 0) && a_ptr_aligned;
    const bool b_vec_ok = ((N & 3) == 0) && b_ptr_aligned;
    const bool c_vec_ok = ((N & 3) == 0) && c_ptr_aligned;
    const bool bias_vec_ok = bias_ptr_aligned;

    const bool fully_aligned =
        (M % BM == 0) && (N % BN == 0) && (K % BK == 0) &&
        a_ptr_aligned && b_ptr_aligned && c_ptr_aligned && bias_ptr_aligned;

    if (fully_aligned) {
        tiled_gemm_bias_gelu_kernel<
            BM, BN, BK, WM, WN, TM, TN, NUM_THREADS, MIN_BLOCKS, true
        ><<<grid, block, 0, stream>>>(
            A, B, bias, C, M, N, K, grid_m, grid_n,
            true, true, true, true
        );
    } else {
        tiled_gemm_bias_gelu_kernel<
            BM, BN, BK, WM, WN, TM, TN, NUM_THREADS, MIN_BLOCKS, false
        ><<<grid, block, 0, stream>>>(
            A, B, bias, C, M, N, K, grid_m, grid_n,
            a_vec_ok, b_vec_ok, c_vec_ok, bias_vec_ok
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

torch::Tensor gemm_bias_gelu(torch::Tensor a, torch::Tensor b, torch::Tensor bias) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && bias.is_cuda(), "All inputs must be CUDA tensors");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 &&
                b.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32, "All inputs must be float32");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && bias.dim() == 1, "Expected A(M,K), B(K,N), bias(N)");
    TORCH_CHECK(a.size(1) == b.size(0), "Inner dimensions of A and B must match");
    TORCH_CHECK(b.size(1) == bias.size(0), "Bias size must match N");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && bias.is_contiguous(), "Inputs must be contiguous");

    const c10::cuda::CUDAGuard device_guard(a.device());

    const int M = static_cast<int>(a.size(0));
    const int K = static_cast<int>(a.size(1));
    const int N = static_cast<int>(b.size(1));

    auto out = torch::empty({M, N}, a.options());
    if (M == 0 || N == 0) {
        return out;
    }

    const float* A_ptr = a.data_ptr<float>();
    const float* B_ptr = b.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();
    float* C_ptr = out.data_ptr<float>();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int64_t tiles_128 = static_cast<int64_t>((M + 127) / 128) * ((N + 127) / 128);
    const int64_t tiles_64 = static_cast<int64_t>((M + 63) / 64) * ((N + 63) / 64);

    if (M >= 128 && N >= 128 && tiles_128 >= 192) {
        // Large matrices: 128x128 tile, 256 threads (8 warps), 8x8 per thread
        launch_gemm_config<128, 128, 16, 32, 64, 8, 8, 256, 2>(
            A_ptr, B_ptr, bias_ptr, C_ptr, M, N, K, stream
        );
    } else if (M >= 64 && N >= 64 && tiles_64 >= 128) {
        // Medium matrices (including 1024x1024): 64x64 tile, 128 threads (4 warps), 8x4 per thread
        launch_gemm_config<64, 64, 16, 32, 32, 8, 4, 128, 4>(
            A_ptr, B_ptr, bias_ptr, C_ptr, M, N, K, stream
        );
    } else {
        // Small / skinny matrices: 32x32 tile, 64 threads (2 warps), 4x4 per thread
        launch_gemm_config<32, 32, 16, 16, 32, 4, 4, 64, 4>(
            A_ptr, B_ptr, bias_ptr, C_ptr, M, N, K, stream
        );
    }

    return out;
}
"""

_CPP_SOURCE = """
torch::Tensor gemm_bias_gelu(torch::Tensor a, torch::Tensor b, torch::Tensor bias);
"""

_ext = load_inline(
    name="cuda_03_tiled_gemm_bias_gelu_ext",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["gemm_bias_gelu"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        if not a.is_contiguous():
            a = a.contiguous()
        if not b.is_contiguous():
            b = b.contiguous()
        if not bias.is_contiguous():
            bias = bias.contiguous()

        if a.ndim == 2 and b.ndim == 2:
            return _ext.gemm_bias_gelu(a, b, bias)

        orig_shape = a.shape[:-1]
        a_2d = a.reshape(-1, a.shape[-1])
        out_2d = _ext.gemm_bias_gelu(a_2d, b, bias)
        return out_2d.reshape(*orig_shape, b.shape[-1])

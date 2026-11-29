# Tiled GEMM + bias + tanh-GELU, fused in one custom CUDA kernel (load_inline).
# Note: kernel logic was checked on a CPU thread emulator and compiled to PTX for sm_80,
# but not timed on a physical GPU; the tile-selection thresholds in the host code are heuristic.
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

__device__ __forceinline__ float gelu_tanh_f(float x) {
    const float kBeta = 0.7978845608028654f;   // sqrt(2/pi)
    const float kKappa = 0.044715f;
    float inner = kBeta * (x + kKappa * (x * x * x));
    return 0.5f * x * (1.0f + tanhf(inner));
}

// Load 4 consecutive floats p[0..3]; elements at logical index >= lim are zero.
__device__ __forceinline__ float4 ldg4(const float* __restrict__ p, int c, int lim, int vec) {
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (vec) {
        if (c < lim) v = *reinterpret_cast<const float4*>(p);
    } else {
        if (c < lim) v.x = p[0];
        if (c + 1 < lim) v.y = p[1];
        if (c + 2 < lim) v.z = p[2];
        if (c + 3 < lim) v.w = p[3];
    }
    return v;
}

// C tile BM x BN per block, K step BK, each thread owns TM x TN outputs in registers.
template <int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_bias_gelu_kernel(const float* __restrict__ A,
                                      const float* __restrict__ B,
                                      const float* __restrict__ bias,
                                      float* __restrict__ C,
                                      int M, int N, int K,
                                      int vecA, int vecB, int vecC) {
    constexpr int NTY = BM / TM;
    constexpr int NTX = BN / TN;
    constexpr int NT = NTX * NTY;          // threads per block
    constexpr int NR = TM / 4;             // float4 row chunks per thread
    constexpr int NC = TN / 4;             // float4 column chunks per thread
    constexpr int KQ = BK / 4;
    constexpr int BNQ = BN / 4;
    constexpr int PA = (BM * KQ) / NT;     // float4 global loads of A per thread
    constexpr int PB = (BK * BNQ) / NT;    // float4 global loads of B per thread
    static_assert(TM % 4 == 0 && TN % 4 == 0 && BK % 4 == 0, "tile");
    static_assert((BM * KQ) % NT == 0 && (BK * BNQ) % NT == 0, "loads");
    static_assert(BM % 32 == 0 && BN % 32 == 0, "tile");

    // Double-buffered tiles. As is stored transposed: As[buf][k][row].
    __shared__ float4 As[2][BK][BM / 4];
    __shared__ float4 Bs[2][BK][BNQ];

    const int tid = threadIdx.x;
    const int tx = tid % NTX;
    const int ty = tid / NTX;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    float4 ra[PA];
    float4 rb[PB];

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    }

    // ---- first tile -> registers -> shared buffer 0
    #pragma unroll
    for (int q = 0; q < PA; ++q) {
        const int p = tid + q * NT;
        const int r = row0 + (p % BM);
        const int kc = (p / BM) * 4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < M) v = ldg4(A + (size_t)r * (size_t)K + kc, kc, K, vecA);
        ra[q] = v;
    }
    #pragma unroll
    for (int q = 0; q < PB; ++q) {
        const int p = tid + q * NT;
        const int kr = p / BNQ;
        const int c = col0 + (p % BNQ) * 4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (kr < K) v = ldg4(B + (size_t)kr * (size_t)N + c, c, N, vecB);
        rb[q] = v;
    }
    {
        float* as = reinterpret_cast<float*>(&As[0][0][0]);
        #pragma unroll
        for (int q = 0; q < PA; ++q) {
            const int p = tid + q * NT;
            const int rl = p % BM;
            const int kc = (p / BM) * 4;
            as[(kc + 0) * BM + rl] = ra[q].x;
            as[(kc + 1) * BM + rl] = ra[q].y;
            as[(kc + 2) * BM + rl] = ra[q].z;
            as[(kc + 3) * BM + rl] = ra[q].w;
        }
        #pragma unroll
        for (int q = 0; q < PB; ++q) {
            const int p = tid + q * NT;
            Bs[0][p / BNQ][p % BNQ] = rb[q];
        }
    }
    __syncthreads();

    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kn = k0 + BK;
        const bool has_next = kn < K;

        // ---- prefetch next tile into registers (overlaps with the FMA work below)
        if (has_next) {
            #pragma unroll
            for (int q = 0; q < PA; ++q) {
                const int p = tid + q * NT;
                const int r = row0 + (p % BM);
                const int kc = kn + (p / BM) * 4;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < M) v = ldg4(A + (size_t)r * (size_t)K + kc, kc, K, vecA);
                ra[q] = v;
            }
            #pragma unroll
            for (int q = 0; q < PB; ++q) {
                const int p = tid + q * NT;
                const int kr = kn + p / BNQ;
                const int c = col0 + (p % BNQ) * 4;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (kr < K) v = ldg4(B + (size_t)kr * (size_t)N + c, c, N, vecB);
                rb[q] = v;
            }
        }

        // ---- register-tiled outer products from the current shared tile
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[TM];
            float b[TN];
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                const float4 t = As[cur][k][ty * NR + r];
                a[4 * r + 0] = t.x; a[4 * r + 1] = t.y; a[4 * r + 2] = t.z; a[4 * r + 3] = t.w;
            }
            #pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float4 t = Bs[cur][k][c * NTX + tx];
                b[4 * c + 0] = t.x; b[4 * c + 1] = t.y; b[4 * c + 2] = t.z; b[4 * c + 3] = t.w;
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
            }
        }

        // ---- commit prefetched tile to the other buffer
        if (has_next) {
            const int nxt = cur ^ 1;
            float* as = reinterpret_cast<float*>(&As[nxt][0][0]);
            #pragma unroll
            for (int q = 0; q < PA; ++q) {
                const int p = tid + q * NT;
                const int rl = p % BM;
                const int kc = (p / BM) * 4;
                as[(kc + 0) * BM + rl] = ra[q].x;
                as[(kc + 1) * BM + rl] = ra[q].y;
                as[(kc + 2) * BM + rl] = ra[q].z;
                as[(kc + 3) * BM + rl] = ra[q].w;
            }
            #pragma unroll
            for (int q = 0; q < PB; ++q) {
                const int p = tid + q * NT;
                Bs[nxt][p / BNQ][p % BNQ] = rb[q];
            }
            __syncthreads();
            cur = nxt;
        }
    }

    // ---- fused epilogue: + bias, tanh-GELU, store
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int col = col0 + (c * NTX + tx) * 4;
        if (col >= N) continue;
        const float4 bz = ldg4(bias + col, col, N, 0);
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int row = row0 + ty * TM + i;
            if (row < M) {
                float4 o;
                o.x = gelu_tanh_f(acc[i][4 * c + 0] + bz.x);
                o.y = gelu_tanh_f(acc[i][4 * c + 1] + bz.y);
                o.z = gelu_tanh_f(acc[i][4 * c + 2] + bz.z);
                o.w = gelu_tanh_f(acc[i][4 * c + 3] + bz.w);
                float* dst = C + (size_t)row * (size_t)N + col;
                if (vecC) {
                    *reinterpret_cast<float4*>(dst) = o;
                } else {
                    dst[0] = o.x;
                    if (col + 1 < N) dst[1] = o.y;
                    if (col + 2 < N) dst[2] = o.z;
                    if (col + 3 < N) dst[3] = o.w;
                }
            }
        }
    }
}

template <int BM, int BN, int BK, int TM, int TN>
static void launch_cfg(const float* A, const float* B, const float* bias, float* C,
                       int M, int N, int K, int vecA, int vecB, int vecC, cudaStream_t stream) {
    dim3 grid((unsigned)((N + BN - 1) / BN), (unsigned)((M + BM - 1) / BM), 1);
    dim3 block((unsigned)((BM / TM) * (BN / TN)), 1, 1);
    gemm_bias_gelu_kernel<BM, BN, BK, TM, TN><<<grid, block, 0, stream>>>(
        A, B, bias, C, M, N, K, vecA, vecB, vecC);
}

static int sm_count_for(int dev) {
    static int cache[64] = {0};
    const int slot = (dev >= 0 && dev < 64) ? dev : 0;
    int v = cache[slot];
    if (v <= 0) {
        int n = 0;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
            cudaGetLastError();
            n = 80;
        }
        cache[slot] = n;
        v = n;
    }
    return v;
}

torch::Tensor gemm_bias_gelu(torch::Tensor a, torch::Tensor b, torch::Tensor bias) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && bias.dim() == 1, "expected a:(M,K) b:(K,N) bias:(N,)");
    TORCH_CHECK(a.scalar_type() == torch::kFloat32 && b.scalar_type() == torch::kFloat32 &&
                bias.scalar_type() == torch::kFloat32, "inputs must be float32");
    TORCH_CHECK(a.size(1) == b.size(0), "inner dimensions of a and b do not match");
    TORCH_CHECK(bias.size(0) == b.size(1), "bias length must equal b.size(1)");
    TORCH_CHECK(a.size(0) < 2147483647LL && a.size(1) < 2147483647LL && b.size(1) < 2147483647LL,
                "dimension too large");

    a = a.contiguous();
    b = b.contiguous();
    bias = bias.contiguous();

    const int M = (int)a.size(0);
    const int K = (int)a.size(1);
    const int N = (int)b.size(1);

    c10::cuda::CUDAGuard guard(a.device());
    torch::Tensor out = torch::empty({(int64_t)M, (int64_t)N}, a.options());
    if (M == 0 || N == 0) return out;

    const float* A = a.data_ptr<float>();
    const float* B = b.data_ptr<float>();
    const float* bz = bias.data_ptr<float>();
    float* C = out.data_ptr<float>();

    const int vecA = ((K & 3) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15) == 0);
    const int vecB = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(B) & 15) == 0);
    const int vecC = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(C) & 15) == 0);

    const int dev = (int)a.get_device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();

    // Pick the register tile so every SM has enough warps to hide shared/global load latency,
    // and the block tile so there are enough blocks to balance across SMs.
    const double sms = (double)sm_count_for(dev);
    const double warps88 = ((double)M * (double)N) / (64.0 * 32.0) / sms;   // warps per SM at 8x8 outputs/thread
    const double blocks128 = (double)((M + 127) / 128) * (double)((N + 127) / 128);
    const double kMinWarps = 8.0;

    if (warps88 >= kMinWarps) {
        if (blocks128 >= 4.0 * sms)
            launch_cfg<128, 128, 8, 8, 8>(A, B, bz, C, M, N, K, vecA, vecB, vecC, stream);
        else
            launch_cfg<64, 64, 8, 8, 8>(A, B, bz, C, M, N, K, vecA, vecB, vecC, stream);
    } else if (2.0 * warps88 >= kMinWarps) {
        launch_cfg<64, 64, 8, 8, 4>(A, B, bz, C, M, N, K, vecA, vecB, vecC, stream);
    } else {
        launch_cfg<64, 64, 16, 4, 4>(A, B, bz, C, M, N, K, vecA, vecB, vecC, stream);
    }
    const cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "gemm_bias_gelu kernel launch failed: ", cudaGetErrorString(err));
    return out;
}
"""

_CPP_SRC = r"""
torch::Tensor gemm_bias_gelu(torch::Tensor a, torch::Tensor b, torch::Tensor bias);
"""

_EXT = None


def _get_ext():
    global _EXT
    if _EXT is None:
        _EXT = load_inline(
            name="cuda_03_tiled_gemm_bias_gelu_ext",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["gemm_bias_gelu"],
            with_cuda=True,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _EXT


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        if torch.cuda.is_available():
            _get_ext()

    def forward(self, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        ext = _get_ext()
        if a.dtype != torch.float32:
            a = a.float()
        if b.dtype != torch.float32:
            b = b.float()
        if bias.dtype != torch.float32:
            bias = bias.float()
        n = b.shape[-1]
        if bias.dim() != 1 or bias.shape[0] != n:
            bias = bias.expand(n)
        return ext.gemm_bias_gelu(a.contiguous(), b.contiguous(), bias.contiguous())

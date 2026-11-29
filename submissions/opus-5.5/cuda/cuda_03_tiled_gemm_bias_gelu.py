import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_cpp_src = r"""
#include <torch/extension.h>
torch::Tensor gemm_bias_gelu_forward(torch::Tensor a, torch::Tensor b, torch::Tensor bias);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ float gelu_tanh_f(float x) {
    const float kAlpha = 0.7978845608028654f;   // sqrt(2/pi)
    const float kBeta  = 0.044715f;
    float inner = kAlpha * fmaf(kBeta * x * x, x, x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

// C[M,N] = gelu_tanh(A[M,K] @ B[K,N] + bias[N])
// Block tile BM x BN, K-step BK, each thread computes TM x TN outputs laid out
// as (TM/4) x (TN/4) groups of 4x4 interleaved across the tile (bank-conflict friendly,
// float4 shared-memory reads). Double-buffered shared memory + register prefetch.
template <int BM, int BN, int BK, int TM, int TN, bool VEC>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
gemm_bias_gelu_kernel(const float* __restrict__ A,
                      const float* __restrict__ B,
                      const float* __restrict__ bias,
                      float* __restrict__ C,
                      int M, int N, int K)
{
    constexpr int TX = BN / TN;
    constexpr int TY = BM / TM;
    constexpr int T  = TX * TY;
    constexpr int A_F4_PER_ROW = BK / 4;
    constexpr int B_F4_PER_ROW = BN / 4;
    constexpr int LA = (BM * BK) / (4 * T);
    constexpr int LB = (BK * BN) / (4 * T);
    constexpr int AP = BM + 4;                 // padded, keeps 16B alignment
    static_assert(LA >= 1 && LB >= 1, "bad tile config");
    static_assert((BM * BK) % (4 * T) == 0 && (BK * BN) % (4 * T) == 0, "bad tile config");
    static_assert(TM % 4 == 0 && TN % 4 == 0, "TM/TN must be multiples of 4");

    __shared__ __align__(16) float As[2][BK][AP];
    __shared__ __align__(16) float Bs[2][BK][BN];

    const int tid = threadIdx.x;
    const int tx = tid % TX;
    const int ty = tid / TX;
    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    float4 ra[LA];
    float4 rb[LB];

    auto loadA = [&](int k0) {
        #pragma unroll
        for (int i = 0; i < LA; ++i) {
            int f  = tid + i * T;
            int r  = f / A_F4_PER_ROW;
            int c  = (f % A_F4_PER_ROW) * 4;
            int gr = bm + r;
            int gc = k0 + c;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gr < M) {
                const float* p = A + (size_t)gr * K + gc;
                if (VEC) {
                    if (gc < K) v = __ldg(reinterpret_cast<const float4*>(p));
                } else {
                    if (gc + 0 < K) v.x = __ldg(p + 0);
                    if (gc + 1 < K) v.y = __ldg(p + 1);
                    if (gc + 2 < K) v.z = __ldg(p + 2);
                    if (gc + 3 < K) v.w = __ldg(p + 3);
                }
            }
            ra[i] = v;
        }
    };

    auto loadB = [&](int k0) {
        #pragma unroll
        for (int i = 0; i < LB; ++i) {
            int f  = tid + i * T;
            int r  = f / B_F4_PER_ROW;
            int c  = (f % B_F4_PER_ROW) * 4;
            int gr = k0 + r;
            int gc = bn + c;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gr < K) {
                const float* p = B + (size_t)gr * N + gc;
                if (VEC) {
                    if (gc < N) v = __ldg(reinterpret_cast<const float4*>(p));
                } else {
                    if (gc + 0 < N) v.x = __ldg(p + 0);
                    if (gc + 1 < N) v.y = __ldg(p + 1);
                    if (gc + 2 < N) v.z = __ldg(p + 2);
                    if (gc + 3 < N) v.w = __ldg(p + 3);
                }
            }
            rb[i] = v;
        }
    };

    auto storeA = [&](int buf) {
        #pragma unroll
        for (int i = 0; i < LA; ++i) {
            int f = tid + i * T;
            int r = f / A_F4_PER_ROW;
            int c = (f % A_F4_PER_ROW) * 4;
            As[buf][c + 0][r] = ra[i].x;
            As[buf][c + 1][r] = ra[i].y;
            As[buf][c + 2][r] = ra[i].z;
            As[buf][c + 3][r] = ra[i].w;
        }
    };

    auto storeB = [&](int buf) {
        #pragma unroll
        for (int i = 0; i < LB; ++i) {
            int f = tid + i * T;
            int r = f / B_F4_PER_ROW;
            int c = (f % B_F4_PER_ROW) * 4;
            *reinterpret_cast<float4*>(&Bs[buf][r][c]) = rb[i];
        }
    };

    const int numK = (K + BK - 1) / BK;

    loadA(0); loadB(0);
    storeA(0); storeB(0);
    __syncthreads();

    for (int kt = 0; kt < numK; ++kt) {
        const int cur = kt & 1;
        const bool has_next = (kt + 1) < numK;
        if (has_next) { loadA((kt + 1) * BK); loadB((kt + 1) * BK); }

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[TM], b[TN];
            #pragma unroll
            for (int g = 0; g < TM / 4; ++g) {
                float4 v = *reinterpret_cast<const float4*>(&As[cur][k][g * TY * 4 + ty * 4]);
                a[g * 4 + 0] = v.x; a[g * 4 + 1] = v.y; a[g * 4 + 2] = v.z; a[g * 4 + 3] = v.w;
            }
            #pragma unroll
            for (int g = 0; g < TN / 4; ++g) {
                float4 v = *reinterpret_cast<const float4*>(&Bs[cur][k][g * TX * 4 + tx * 4]);
                b[g * 4 + 0] = v.x; b[g * 4 + 1] = v.y; b[g * 4 + 2] = v.z; b[g * 4 + 3] = v.w;
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }

        if (has_next) { storeA(cur ^ 1); storeB(cur ^ 1); }
        __syncthreads();
    }

    // Fused epilogue: + bias, tanh-GELU, store.
    #pragma unroll
    for (int gc = 0; gc < TN / 4; ++gc) {
        const int col = bn + gc * TX * 4 + tx * 4;
        float bv[4];
        if (VEC) {
            if (col < N) {
                float4 t = __ldg(reinterpret_cast<const float4*>(bias + col));
                bv[0] = t.x; bv[1] = t.y; bv[2] = t.z; bv[3] = t.w;
            } else { bv[0] = bv[1] = bv[2] = bv[3] = 0.f; }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) bv[j] = (col + j < N) ? __ldg(bias + col + j) : 0.f;
        }

        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int row = bm + (i / 4) * TY * 4 + ty * 4 + (i % 4);
            if (row >= M) continue;
            float o[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) o[j] = gelu_tanh_f(acc[i][gc * 4 + j] + bv[j]);
            float* p = C + (size_t)row * N + col;
            if (VEC) {
                if (col < N) *reinterpret_cast<float4*>(p) = make_float4(o[0], o[1], o[2], o[3]);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) if (col + j < N) p[j] = o[j];
            }
        }
    }
}

template <int BM, int BN, int BK, int TM, int TN>
static void launch_cfg(const float* A, const float* B, const float* bias, float* C,
                       int M, int N, int K, bool vec, cudaStream_t stream)
{
    constexpr int threads = (BM / TM) * (BN / TN);
    dim3 grid((M + BM - 1) / BM, (N + BN - 1) / BN);
    if (vec)
        gemm_bias_gelu_kernel<BM, BN, BK, TM, TN, true><<<grid, threads, 0, stream>>>(A, B, bias, C, M, N, K);
    else
        gemm_bias_gelu_kernel<BM, BN, BK, TM, TN, false><<<grid, threads, 0, stream>>>(A, B, bias, C, M, N, K);
}

torch::Tensor gemm_bias_gelu_forward(torch::Tensor a, torch::Tensor b, torch::Tensor bias)
{
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && bias.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat &&
                bias.scalar_type() == at::kFloat, "inputs must be float32");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && bias.dim() == 1, "expected a:(M,K), b:(K,N), bias:(N)");
    TORCH_CHECK(a.size(1) == b.size(0), "inner dimensions must match");
    TORCH_CHECK(bias.size(0) == b.size(1), "bias size must equal N");

    const c10::cuda::CUDAGuard guard(a.device());
    a = a.contiguous(); b = b.contiguous(); bias = bias.contiguous();

    const int64_t M64 = a.size(0), K64 = a.size(1), N64 = b.size(1);
    TORCH_CHECK(M64 < INT32_MAX && N64 < INT32_MAX && K64 < INT32_MAX, "dims too large");
    const int M = (int)M64, K = (int)K64, N = (int)N64;

    auto out = torch::empty({M64, N64}, a.options());
    if (M == 0 || N == 0) return out;

    const float* Ap = a.data_ptr<float>();
    const float* Bp = b.data_ptr<float>();
    const float* bp = bias.data_ptr<float>();
    float* Cp = out.data_ptr<float>();

    auto aligned16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; };
    const bool vec = (K % 4 == 0) && (N % 4 == 0) &&
                     aligned16(Ap) && aligned16(Bp) && aligned16(bp) && aligned16(Cp);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;

    const long long blocks_big = (long long)((M + 127) / 128) * ((N + 127) / 128);
    TORCH_CHECK((N + 63) / 64 <= 65535, "N too large for grid");

    if (blocks_big >= 2LL * sms) {
        // Large problems: 128x128 tiles, 8x8 per thread, 256 threads.
        launch_cfg<128, 128, 8, 8, 8>(Ap, Bp, bp, Cp, M, N, K, vec, stream);
    } else {
        // Medium/small problems (incl. 1024^3): 64x64 tiles for better SM occupancy.
        launch_cfg<64, 64, 16, 8, 4>(Ap, Bp, bp, Cp, M, N, K, vec, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_ext = load_inline(
    name="tiled_gemm_bias_gelu_ext_v1",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["gemm_bias_gelu_forward"],
    extra_cuda_cflags=["-O3", "-lineinfo"],
    extra_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        if a.dtype != torch.float32:
            a = a.float()
        if b.dtype != torch.float32:
            b = b.float()
        if bias.dtype != torch.float32:
            bias = bias.float()
        if a.dim() > 2:
            lead = a.shape[:-1]
            out = _ext.gemm_bias_gelu_forward(a.reshape(-1, a.shape[-1]), b, bias)
            return out.reshape(*lead, b.shape[-1])
        return _ext.gemm_bias_gelu_forward(a, b, bias)

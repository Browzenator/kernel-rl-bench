import math
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_cpp_src = r"""
#include <torch/extension.h>
torch::Tensor flash_causal_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

#define BM 64   // query rows per block == threads per block (one query row per thread)

// One thread owns one query row: q (pre-scaled by 1/sqrt(D)*log2(e)) and the output
// accumulator live in registers. K/V tiles of BN keys are staged in shared memory with
// coalesced (float4) loads; every thread in a warp reads the same K/V row -> smem broadcast.
// Online softmax (base-2) is applied per SUB-key chunk to amortize accumulator rescaling.
template <int DP, int BN, int SUB>
__global__ void __launch_bounds__(BM)
flash_causal_kernel(const float* __restrict__ Q,
                    const float* __restrict__ K,
                    const float* __restrict__ V,
                    float* __restrict__ O,
                    int Tq, int Tk, int D, float qscale, int vec)
{
    __shared__ __align__(16) float Ks[BN][DP];
    __shared__ __align__(16) float Vs[BN][DP];

    const int tid   = threadIdx.x;
    const int bh    = blockIdx.x;
    // Heaviest (latest) query tiles get scheduled first for better causal load balance.
    const int mtile = gridDim.y - 1 - blockIdx.y;
    const int q0    = mtile * BM;
    const int qi    = q0 + tid;
    const bool valid = qi < Tq;

    const float* qb = Q + (size_t)bh * (size_t)Tq * (size_t)D;
    const float* kb = K + (size_t)bh * (size_t)Tk * (size_t)D;
    const float* vb = V + (size_t)bh * (size_t)Tk * (size_t)D;
    float*       ob = O + (size_t)bh * (size_t)Tq * (size_t)D;

    float qr[DP];
    float acc[DP];
    #pragma unroll
    for (int d = 0; d < DP; ++d) { qr[d] = 0.f; acc[d] = 0.f; }

    if (valid) {
        const float* qrow = qb + (size_t)qi * D;
        if (vec) {
            #pragma unroll
            for (int d = 0; d < DP; d += 4) {
                if (d < D) {
                    float4 t = __ldg(reinterpret_cast<const float4*>(qrow + d));
                    qr[d + 0] = t.x * qscale; qr[d + 1] = t.y * qscale;
                    qr[d + 2] = t.z * qscale; qr[d + 3] = t.w * qscale;
                }
            }
        } else {
            #pragma unroll
            for (int d = 0; d < DP; ++d) {
                if (d < D) qr[d] = __ldg(qrow + d) * qscale;
            }
        }
    }

    float m = -INFINITY;
    float l = 0.f;
    const int qlim = min(qi + 1, Tk);                 // exclusive key bound for this row (causal)
    const int qmax = min(Tq, q0 + BM);                // last query row in block + 1
    const int kend = min(Tk, qmax);                   // keys needed by this block

    for (int k0 = 0; k0 < kend; k0 += BN) {
        __syncthreads();
        if (vec) {
            constexpr int DP4 = DP / 4;
            for (int e = tid; e < BN * DP4; e += BM) {
                const int r = e / DP4;
                const int c = (e - r * DP4) * 4;
                const int kr = k0 + r;
                float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 vv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (kr < Tk && c < D) {
                    kv = __ldg(reinterpret_cast<const float4*>(kb + (size_t)kr * D + c));
                    vv = __ldg(reinterpret_cast<const float4*>(vb + (size_t)kr * D + c));
                }
                *reinterpret_cast<float4*>(&Ks[r][c]) = kv;
                *reinterpret_cast<float4*>(&Vs[r][c]) = vv;
            }
        } else {
            for (int e = tid; e < BN * DP; e += BM) {
                const int r = e / DP;
                const int c = e - r * DP;
                const int kr = k0 + r;
                float kv = 0.f, vv = 0.f;
                if (kr < Tk && c < D) {
                    kv = __ldg(kb + (size_t)kr * D + c);
                    vv = __ldg(vb + (size_t)kr * D + c);
                }
                Ks[r][c] = kv;
                Vs[r][c] = vv;
            }
        }
        __syncthreads();

        const int nk = valid ? min(BN, qlim - k0) : 0;   // valid keys in this tile for this row

        for (int js = 0; js < nk; js += SUB) {
            float s[SUB];
            float mnew = m;
            #pragma unroll
            for (int jj = 0; jj < SUB; ++jj) {
                const float4* kr4 = reinterpret_cast<const float4*>(&Ks[js + jj][0]);
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                #pragma unroll
                for (int d4 = 0; d4 < DP / 4; ++d4) {
                    const float4 kk = kr4[d4];
                    d0 = fmaf(qr[4 * d4 + 0], kk.x, d0);
                    d1 = fmaf(qr[4 * d4 + 1], kk.y, d1);
                    d2 = fmaf(qr[4 * d4 + 2], kk.z, d2);
                    d3 = fmaf(qr[4 * d4 + 3], kk.w, d3);
                }
                float dot = (d0 + d1) + (d2 + d3);
                dot = (js + jj < nk) ? dot : -INFINITY;
                s[jj] = dot;
                mnew = fmaxf(mnew, dot);
            }
            // mnew is finite (s[0] is always a valid key here), so no inf - inf.
            const float alpha = exp2f(m - mnew);
            l *= alpha;
            #pragma unroll
            for (int d = 0; d < DP; ++d) acc[d] *= alpha;

            #pragma unroll
            for (int jj = 0; jj < SUB; ++jj) {
                const float p = exp2f(s[jj] - mnew);
                l += p;
                const float4* vr4 = reinterpret_cast<const float4*>(&Vs[js + jj][0]);
                #pragma unroll
                for (int d4 = 0; d4 < DP / 4; ++d4) {
                    const float4 vv = vr4[d4];
                    acc[4 * d4 + 0] = fmaf(p, vv.x, acc[4 * d4 + 0]);
                    acc[4 * d4 + 1] = fmaf(p, vv.y, acc[4 * d4 + 1]);
                    acc[4 * d4 + 2] = fmaf(p, vv.z, acc[4 * d4 + 2]);
                    acc[4 * d4 + 3] = fmaf(p, vv.w, acc[4 * d4 + 3]);
                }
            }
            m = mnew;
        }
    }

    if (valid) {
        const float inv = 1.f / l;
        float* orow = ob + (size_t)qi * D;
        if (vec) {
            #pragma unroll
            for (int d = 0; d < DP; d += 4) {
                if (d < D) {
                    float4 t = make_float4(acc[d] * inv, acc[d + 1] * inv,
                                           acc[d + 2] * inv, acc[d + 3] * inv);
                    *reinterpret_cast<float4*>(orow + d) = t;
                }
            }
        } else {
            #pragma unroll
            for (int d = 0; d < DP; ++d) {
                if (d < D) orow[d] = acc[d] * inv;
            }
        }
    }
}

template <int DP, int BN, int SUB>
static void launch_kernel(const float* q, const float* k, const float* v, float* o,
                          int BH, int Tq, int Tk, int D, float qscale, int vec,
                          cudaStream_t stream)
{
    const int mtiles = (Tq + BM - 1) / BM;
    dim3 grid(BH, mtiles);
    dim3 block(BM);
    flash_causal_kernel<DP, BN, SUB><<<grid, block, 0, stream>>>(q, k, v, o, Tq, Tk, D, qscale, vec);
}

torch::Tensor flash_causal_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v)
{
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(q.scalar_type() == torch::kFloat32 && k.scalar_type() == torch::kFloat32 &&
                v.scalar_type() == torch::kFloat32, "inputs must be float32");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "inputs must be 4D (B,H,T,D)");
    q = q.contiguous(); k = k.contiguous(); v = v.contiguous();

    const int64_t B = q.size(0), H = q.size(1), Tq = q.size(2), D = q.size(3);
    const int64_t Tk = k.size(2);
    TORCH_CHECK(k.size(0) == B && k.size(1) == H && k.size(3) == D, "k shape mismatch");
    TORCH_CHECK(v.size(0) == B && v.size(1) == H && v.size(2) == Tk && v.size(3) == D, "v shape mismatch");
    TORCH_CHECK(D >= 1 && D <= 128, "head dim must be in [1, 128]");

    at::cuda::CUDAGuard device_guard(q.device());
    auto o = torch::empty_like(q);
    const int64_t BH = B * H;
    if (BH == 0 || Tq == 0) return o;
    TORCH_CHECK(Tk > 0, "key length must be > 0");
    TORCH_CHECK((Tq + BM - 1) / BM <= 65535, "sequence too long");
    TORCH_CHECK(BH <= 2147483647LL, "batch*heads too large");

    const float* qp = q.data_ptr<float>();
    const float* kp = k.data_ptr<float>();
    const float* vp = v.data_ptr<float>();
    float* op = o.data_ptr<float>();

    const bool aligned = ((reinterpret_cast<uintptr_t>(qp) | reinterpret_cast<uintptr_t>(kp) |
                           reinterpret_cast<uintptr_t>(vp) | reinterpret_cast<uintptr_t>(op)) & 15) == 0;
    const int vec = (aligned && (D % 4 == 0)) ? 1 : 0;
    const float qscale = (float)(1.0 / std::sqrt((double)D)) * 1.4426950408889634f;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int iBH = (int)BH, iTq = (int)Tq, iTk = (int)Tk, iD = (int)D;
    if (D <= 16)       launch_kernel<16, 64, 16>(qp, kp, vp, op, iBH, iTq, iTk, iD, qscale, vec, stream);
    else if (D <= 32)  launch_kernel<32, 64, 16>(qp, kp, vp, op, iBH, iTq, iTk, iD, qscale, vec, stream);
    else if (D <= 64)  launch_kernel<64, 64, 16>(qp, kp, vp, op, iBH, iTq, iTk, iD, qscale, vec, stream);
    else               launch_kernel<128, 32, 16>(qp, kp, vp, op, iBH, iTq, iTk, iD, qscale, vec, stream);

    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "flash_causal_kernel launch failed: ", cudaGetErrorString(err));
    return o;
}
"""

_ext = load_inline(
    name="flash_causal_attn_fp32_ext_v1",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["flash_causal_forward"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        orig_dtype = q.dtype
        if orig_dtype != torch.float32:
            q, k, v = q.float(), k.float(), v.float()
        out = _ext.flash_causal_forward(q.contiguous(), k.contiguous(), v.contiguous())
        if orig_dtype != torch.float32:
            out = out.to(orig_dtype)
        return out

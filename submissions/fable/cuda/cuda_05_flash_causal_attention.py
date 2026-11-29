"""
Flash-style causal scaled-dot-product attention with a custom CUDA kernel.

Design (main path, head dim <= 64):
  * block = 4 warps x 32 lanes; lane = one query row, warp = one key "segment".
  * each round stages 4 consecutive 16-key K/V tiles in shared memory (float4,
    coalesced loads); warp s runs the online-softmax update of its 32 queries
    against tile s, so every query's causal key range is consumed 4-wide.
  * q, the running output and the tile scores stay in registers (kernel is
    templated on the padded head dim 16/32/64 so everything fully unrolls);
    QK^T, masking, softmax and PV are fused - no (T, T) matrix ever exists.
  * the 4 partial (max, sum, acc) states per query are merged via shared memory.
  * heaviest query tiles are scheduled first to balance the causal triangle.
The kernel logic was checked against a float64 reference with a CPU
thread/barrier emulation (incl. ASan/TSan); it was not run on a GPU here.
"""
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>
#include <cmath>

#define FA_TQ 32            /* queries per block (one warp per key-segment)   */
#define FA_TK 16            /* keys per shared-memory tile                     */
#define FA_NSEG 4           /* key tiles processed concurrently per query      */
#define FA_NT (FA_TQ * FA_NSEG)

/*
 * Block layout: FA_NSEG warps x FA_TQ lanes. Lane = one query row, warp = one
 * "segment". Every round the block stages FA_NSEG consecutive K/V tiles in
 * shared memory; warp s runs the online-softmax update of its 32 queries
 * against tile s, so the causal key range of a query is consumed by 4 warps
 * in parallel. q (DP floats), the running output (DP floats) and the tile
 * scores live in registers. The 4 partial (m, l, acc) states of a query are
 * merged through shared memory at the end.
 */
template <int DP>
__global__ void __launch_bounds__(FA_NT)
flash_causal_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                    const float* __restrict__ V, float* __restrict__ O,
                    const int T, const int D, const int BH, const int nQT,
                    const float scale, const int vec)
{
    constexpr int DP4 = DP / 4;
    constexpr int TILE4 = FA_TK * DP4;       /* float4 per tile             */
    constexpr int ROUND4 = FA_NSEG * TILE4;  /* float4 per round (K or V)   */
    constexpr int MS = DP + 3;               /* odd stride: no bank clash   */
    __shared__ float4 sh[2 * ROUND4];

    const int tid = threadIdx.x;
    const int seg = tid / FA_TQ;
    const int ql = tid % FA_TQ;
    const int bid = blockIdx.x;
    const int qt = nQT - 1 - bid / BH;       /* heaviest query tiles first  */
    const int bh = bid % BH;
    const int qi = qt * FA_TQ + ql;
    const bool qvalid = qi < T;
    const int D4 = D >> 2;
    const size_t hoff = (size_t)bh * (size_t)T * (size_t)D;
    const float* Kb = K + hoff;
    const float* Vb = V + hoff;

    /* ---- query row -> registers (pre-scaled, zero padded to DP) ---- */
    float q[DP];
    #pragma unroll
    for (int d4 = 0; d4 < DP4; ++d4) {
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
        if (qvalid) {
            const float* qp = Q + hoff + (size_t)qi * (size_t)D;
            if (vec) {
                if (d4 < D4) t = reinterpret_cast<const float4*>(qp)[d4];
            } else {
                const int d = 4 * d4;
                if (d < D) t.x = qp[d];
                if (d + 1 < D) t.y = qp[d + 1];
                if (d + 2 < D) t.z = qp[d + 2];
                if (d + 3 < D) t.w = qp[d + 3];
            }
        }
        q[4 * d4] = t.x * scale;
        q[4 * d4 + 1] = t.y * scale;
        q[4 * d4 + 2] = t.z * scale;
        q[4 * d4 + 3] = t.w * scale;
    }

    float acc[DP];
    #pragma unroll
    for (int d = 0; d < DP; ++d) acc[d] = 0.f;
    float m = -FLT_MAX;
    float l = 0.f;

    const int q_last = min(qt * FA_TQ + FA_TQ - 1, T - 1);
    const int n_tiles = q_last / FA_TK + 1;
    const int n_rounds = (n_tiles + FA_NSEG - 1) / FA_NSEG;

    const float4* kt = sh + seg * TILE4;
    const float4* vt = sh + ROUND4 + seg * TILE4;

    for (int r = 0; r < n_rounds; ++r) {
        /* ---- cooperative, coalesced tile load (K and V) ---- */
        const int kbase = r * (FA_NSEG * FA_TK);
        #pragma unroll
        for (int it = 0; it < ROUND4 / FA_NT; ++it) {
            const int e = tid + it * FA_NT;
            const int kg = kbase + e / DP4;
            const int d4 = e % DP4;
            float4 kk = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 vv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (kg <= q_last) {
                const size_t ro = (size_t)kg * (size_t)D;
                if (vec) {
                    if (d4 < D4) {
                        kk = reinterpret_cast<const float4*>(Kb + ro)[d4];
                        vv = reinterpret_cast<const float4*>(Vb + ro)[d4];
                    }
                } else {
                    const int d = 4 * d4;
                    if (d < D)     { kk.x = Kb[ro + d];     vv.x = Vb[ro + d]; }
                    if (d + 1 < D) { kk.y = Kb[ro + d + 1]; vv.y = Vb[ro + d + 1]; }
                    if (d + 2 < D) { kk.z = Kb[ro + d + 2]; vv.z = Vb[ro + d + 2]; }
                    if (d + 3 < D) { kk.w = Kb[ro + d + 3]; vv.w = Vb[ro + d + 3]; }
                }
            }
            sh[e] = kk;
            sh[ROUND4 + e] = vv;
        }
        __syncthreads();

        const int j0 = (r * FA_NSEG + seg) * FA_TK;
        if (qvalid && j0 <= qi) {
            /* ---- scores: 16 independent FMA chains, broadcast float4 loads ---- */
            float s[FA_TK];
            #pragma unroll
            for (int j = 0; j < FA_TK; ++j) s[j] = 0.f;
            #pragma unroll
            for (int d4 = 0; d4 < DP4; ++d4) {
                const float q0 = q[4 * d4], q1 = q[4 * d4 + 1];
                const float q2 = q[4 * d4 + 2], q3 = q[4 * d4 + 3];
                #pragma unroll
                for (int j = 0; j < FA_TK; ++j) {
                    const float4 kk = kt[j * DP4 + d4];
                    s[j] = fmaf(q0, kk.x, s[j]);
                    s[j] = fmaf(q1, kk.y, s[j]);
                    s[j] = fmaf(q2, kk.z, s[j]);
                    s[j] = fmaf(q3, kk.w, s[j]);
                }
            }
            /* ---- causal mask + online softmax ---- */
            float mt = s[0];                 /* key j0 is always visible */
            #pragma unroll
            for (int j = 1; j < FA_TK; ++j) {
                if (j0 + j <= qi) mt = fmaxf(mt, s[j]);
            }
            if (mt > m) {
                const float alpha = __expf(m - mt);
                l *= alpha;
                #pragma unroll
                for (int d = 0; d < DP; ++d) acc[d] *= alpha;
                m = mt;
            }
            #pragma unroll
            for (int j = 0; j < FA_TK; ++j) {
                const float p = (j0 + j <= qi) ? __expf(s[j] - m) : 0.f;
                l += p;
                #pragma unroll
                for (int d4 = 0; d4 < DP4; ++d4) {
                    const float4 vv = vt[j * DP4 + d4];
                    acc[4 * d4]     = fmaf(p, vv.x, acc[4 * d4]);
                    acc[4 * d4 + 1] = fmaf(p, vv.y, acc[4 * d4 + 1]);
                    acc[4 * d4 + 2] = fmaf(p, vv.z, acc[4 * d4 + 2]);
                    acc[4 * d4 + 3] = fmaf(p, vv.w, acc[4 * d4 + 3]);
                }
            }
        }
        __syncthreads();
    }

    /* ---- merge the FA_NSEG partial states of each query ---- */
    float* mb = reinterpret_cast<float*>(sh);
    if (seg > 0) {
        float* w = mb + ((seg - 1) * FA_TQ + ql) * MS;
        w[0] = m;
        w[1] = l;
        #pragma unroll
        for (int d = 0; d < DP; ++d) w[2 + d] = acc[d];
    }
    __syncthreads();
    if (seg == 0 && qvalid) {
        float ms[FA_NSEG - 1];
        float mx = m;
        #pragma unroll
        for (int sgi = 0; sgi < FA_NSEG - 1; ++sgi) {
            ms[sgi] = mb[(sgi * FA_TQ + ql) * MS];
            mx = fmaxf(mx, ms[sgi]);
        }
        const float a0 = __expf(m - mx);
        l *= a0;
        #pragma unroll
        for (int d = 0; d < DP; ++d) acc[d] *= a0;
        #pragma unroll
        for (int sgi = 0; sgi < FA_NSEG - 1; ++sgi) {
            const float* w = mb + (sgi * FA_TQ + ql) * MS;
            const float a = __expf(ms[sgi] - mx);   /* empty segment -> 0 */
            l = fmaf(a, w[1], l);
            #pragma unroll
            for (int d = 0; d < DP; ++d) acc[d] = fmaf(a, w[2 + d], acc[d]);
        }
        const float inv = 1.0f / l;
        float* op = O + hoff + (size_t)qi * (size_t)D;
        #pragma unroll
        for (int d4 = 0; d4 < DP4; ++d4) {
            const float4 o = make_float4(acc[4 * d4] * inv, acc[4 * d4 + 1] * inv,
                                         acc[4 * d4 + 2] * inv, acc[4 * d4 + 3] * inv);
            if (vec) {
                if (d4 < D4) reinterpret_cast<float4*>(op)[d4] = o;
            } else {
                const int d = 4 * d4;
                if (d < D) op[d] = o.x;
                if (d + 1 < D) op[d + 1] = o.y;
                if (d + 2 < D) op[d + 2] = o.z;
                if (d + 3 < D) op[d + 3] = o.w;
            }
        }
    }
}

/* Fallback for head dims > 64: one thread per query row, online softmax with
 * the running output kept in the (thread-exclusive) output row. */
__global__ void flash_causal_generic_kernel(
    const float* __restrict__ Q, const float* __restrict__ K,
    const float* __restrict__ V, float* __restrict__ O,
    const long long rows, const int T, const int D, const float scale)
{
    const long long row = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int i = (int)(row % T);
    const size_t hoff = (size_t)(row / T) * (size_t)T * (size_t)D;
    const float* qp = Q + (size_t)row * (size_t)D;
    float* op = O + (size_t)row * (size_t)D;
    for (int d = 0; d < D; ++d) op[d] = 0.f;
    float m = -FLT_MAX, l = 0.f;
    for (int j = 0; j <= i; ++j) {
        const float* kp = K + hoff + (size_t)j * (size_t)D;
        const float* vp = V + hoff + (size_t)j * (size_t)D;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        int d = 0;
        for (; d + 3 < D; d += 4) {
            s0 = fmaf(qp[d], kp[d], s0);
            s1 = fmaf(qp[d + 1], kp[d + 1], s1);
            s2 = fmaf(qp[d + 2], kp[d + 2], s2);
            s3 = fmaf(qp[d + 3], kp[d + 3], s3);
        }
        for (; d < D; ++d) s0 = fmaf(qp[d], kp[d], s0);
        const float s = ((s0 + s1) + (s2 + s3)) * scale;
        if (s > m) {
            const float alpha = __expf(m - s);
            l *= alpha;
            for (int dd = 0; dd < D; ++dd) op[dd] *= alpha;
            m = s;
        }
        const float p = __expf(s - m);
        l += p;
        for (int dd = 0; dd < D; ++dd) op[dd] = fmaf(p, vp[dd], op[dd]);
    }
    const float inv = 1.0f / l;
    for (int dd = 0; dd < D; ++dd) op[dd] *= inv;
}

template <int DP>
static void fa_launch(const float* q, const float* k, const float* v, float* o,
                      int T, int D, int BH, float scale, int vec)
{
    const int nQT = (T + FA_TQ - 1) / FA_TQ;
    const long long nblocks = (long long)nQT * (long long)BH;
    TORCH_CHECK(nblocks <= 2147483647LL, "input too large");
    flash_causal_kernel<DP><<<(unsigned int)nblocks, FA_NT>>>(q, k, v, o, T, D, BH, nQT, scale, vec);
}

torch::Tensor flash_causal_attention_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v)
{
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(q.scalar_type() == torch::kFloat32 && k.scalar_type() == torch::kFloat32 &&
                v.scalar_type() == torch::kFloat32, "inputs must be float32");
    TORCH_CHECK(q.dim() >= 2, "expected (..., T, D) inputs");
    TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(), "q, k, v must have identical shapes");
    q = q.contiguous();
    k = k.contiguous();
    v = v.contiguous();

    torch::Tensor out = torch::empty(q.sizes(), q.options());
    if (q.numel() == 0) return out;

    const int64_t T64 = q.size(-2), D64 = q.size(-1);
    const int64_t BH64 = q.numel() / (T64 * D64);
    TORCH_CHECK(T64 <= 2147483647LL - 64 && D64 <= 2147483647LL && BH64 <= 2147483647LL, "input too large");
    const int T = (int)T64, D = (int)D64, BH = (int)BH64;
    const float scale = (float)(1.0 / std::sqrt((double)D));

    const float* qp = q.data_ptr<float>();
    const float* kp = k.data_ptr<float>();
    const float* vp = v.data_ptr<float>();
    float* op = out.data_ptr<float>();

    if (D <= 64) {
        const uintptr_t bits = (uintptr_t)qp | (uintptr_t)kp | (uintptr_t)vp | (uintptr_t)op;
        const int vec = ((D & 3) == 0 && (bits & 15) == 0) ? 1 : 0;
        if (D <= 16)      fa_launch<16>(qp, kp, vp, op, T, D, BH, scale, vec);
        else if (D <= 32) fa_launch<32>(qp, kp, vp, op, T, D, BH, scale, vec);
        else              fa_launch<64>(qp, kp, vp, op, T, D, BH, scale, vec);
    } else {
        const long long rows = (long long)BH * (long long)T;
        const long long nblocks = (rows + 127) / 128;
        TORCH_CHECK(nblocks <= 2147483647LL, "input too large");
        flash_causal_generic_kernel<<<(unsigned int)nblocks, 128>>>(qp, kp, vp, op, rows, T, D, scale);
    }
    const cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "CUDA kernel launch failed: ", cudaGetErrorString(err));
    return out;
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
torch::Tensor flash_causal_attention_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v);
"""

_ext = load_inline(
    name="flash_causal_attention_ext_v1",
    cpp_sources=_CPP_SRC,
    cuda_sources=_CUDA_SRC,
    functions=["flash_causal_attention_forward"],
    with_cuda=True,
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        out_dtype = q.dtype
        if q.dtype != torch.float32:
            q = q.float()
        if k.dtype != torch.float32:
            k = k.float()
        if v.dtype != torch.float32:
            v = v.float()
        if q.shape != k.shape or q.shape != v.shape:
            if q.shape[-2:] != k.shape[-2:] or q.shape[-2:] != v.shape[-2:]:
                raise ValueError("q, k, v must share (T, D)")
            batch = torch.broadcast_shapes(q.shape[:-2], k.shape[:-2], v.shape[:-2])
            full = tuple(batch) + tuple(q.shape[-2:])
            q, k, v = q.expand(full), k.expand(full), v.expand(full)
        dev = q.device
        if dev.index is not None and dev.index != torch.cuda.current_device():
            with torch.cuda.device(dev):
                out = _ext.flash_causal_attention_forward(q, k, v)
        else:
            out = _ext.flash_causal_attention_forward(q, k, v)
        if out_dtype != torch.float32:
            out = out.to(out_dtype)
        return out

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# ---------------------------------------------------------------------------
# Fused per-row cross-entropy (online log-sum-exp), single pass over logits.
#
#   * one CUDA block per row, threads stride over 16-byte (float4) chunks
#     -> fully coalesced 128-bit loads, no (B, V) intermediate anywhere
#   * each thread keeps an online (running max, rescaled sum) pair:
#         mn = max(m, max(chunk));  s = s * exp(m - mn) + sum(exp(x - mn))
#     (9 exps per 8 logits, branch-free, never overflows)
#   * (max, sum) pairs are merged with warp shuffles, then once across warps
#     through a tiny shared-memory buffer
#   * loss = (max - logit[target]) + log(sum)
# ---------------------------------------------------------------------------

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cfloat>

__device__ __forceinline__ void ce_accum1(float &m, float &s, const float x)
{
    const float mn = fmaxf(m, x);
    s = s * expf(m - mn) + expf(x - mn);
    m = mn;
}

__device__ __forceinline__ void ce_warp_merge(float &m, float &s)
{
    // warp-wide max (every lane ends up with the result)
    float M = m;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
    // rescale local partial sum to the common max, then warp-wide sum
    s *= expf(m - M);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, off);
    m = M;
}

__global__ void fused_ce_kernel(const float*   __restrict__ logits,
                                const int64_t* __restrict__ targets,
                                float*         __restrict__ out,
                                const int64_t V)
{
    const int64_t row = (int64_t)blockIdx.x;
    const float* __restrict__ p = logits + row * V;
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;          // always a multiple of 32

    // Split the row into [head scalars | 16B-aligned float4 body | tail scalars]
    const unsigned long long addr = (unsigned long long)p;
    int64_t head = (int64_t)(((16ull - (addr & 15ull)) & 15ull) >> 2);
    if (head > V) head = V;
    const int64_t n4   = (V - head) >> 2;
    const int64_t tail = (V - head) & 3;
    const float4* __restrict__ p4 = reinterpret_cast<const float4*>(p + head);

    float m = -FLT_MAX;   // running max (finite sentinel keeps -inf logits NaN-free)
    float s = 0.0f;       // running sum of exp(x - m)

    const int64_t step = (int64_t)nt;
    int64_t i = (int64_t)tid;

    // main loop: two coalesced float4 loads per iteration
    for (; i + step < n4; i += 2 * step) {
        const float4 a = p4[i];
        const float4 b = p4[i + step];
        const float mx = fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)),
                               fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w)));
        const float mn = fmaxf(m, mx);
        const float e0 = expf(a.x - mn) + expf(a.y - mn);
        const float e1 = expf(a.z - mn) + expf(a.w - mn);
        const float e2 = expf(b.x - mn) + expf(b.y - mn);
        const float e3 = expf(b.z - mn) + expf(b.w - mn);
        s = s * expf(m - mn) + ((e0 + e1) + (e2 + e3));
        m = mn;
    }
    if (i < n4) {
        const float4 a = p4[i];
        const float mx = fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w));
        const float mn = fmaxf(m, mx);
        const float e0 = expf(a.x - mn) + expf(a.y - mn);
        const float e1 = expf(a.z - mn) + expf(a.w - mn);
        s = s * expf(m - mn) + (e0 + e1);
        m = mn;
    }

    // unaligned head / leftover tail (at most 3 scalars each)
    if ((int64_t)tid < head) ce_accum1(m, s, p[tid]);
    if ((int64_t)tid < tail) ce_accum1(m, s, p[head + (n4 << 2) + tid]);

    // ---- intra-warp reduction -------------------------------------------
    ce_warp_merge(m, s);

    // ---- inter-warp reduction -------------------------------------------
    const int nw = nt >> 5;
    if (nw > 1) {
        __shared__ float sh_m[32];
        __shared__ float sh_s[32];
        const int lane = tid & 31;
        const int wid  = tid >> 5;
        if (lane == 0) { sh_m[wid] = m; sh_s[wid] = s; }
        __syncthreads();
        if (wid == 0) {
            m = (lane < nw) ? sh_m[lane] : -FLT_MAX;
            s = (lane < nw) ? sh_s[lane] : 0.0f;
            ce_warp_merge(m, s);
        }
    }

    if (tid == 0) {
        const int64_t t = targets[row];
        float loss = 0.0f;                       // ignore_index / invalid -> 0
        if (t >= 0 && t < V) {
            const float xt = p[t];
            loss = (m - xt) + logf(s);
        }
        out[row] = loss;
    }
}

torch::Tensor fused_cross_entropy(torch::Tensor logits, torch::Tensor targets)
{
    TORCH_CHECK(logits.is_cuda() && targets.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(logits.dim() == 2, "logits must be 2-D (B, V)");
    TORCH_CHECK(targets.dim() == 1, "targets must be 1-D (B,)");
    TORCH_CHECK(logits.scalar_type() == torch::kFloat32, "logits must be float32");
    TORCH_CHECK(targets.scalar_type() == torch::kInt64, "targets must be int64");
    TORCH_CHECK(logits.is_contiguous() && targets.is_contiguous(), "inputs must be contiguous");

    const int64_t B = logits.size(0);
    const int64_t V = logits.size(1);
    TORCH_CHECK(targets.size(0) == B, "batch size mismatch between logits and targets");

    auto out = torch::empty({B}, logits.options());
    if (B == 0) return out;

    // Block size: aim for >= ~16 float4 chunks per thread, 32..256 threads
    // (up to 1024 threads for very wide rows).
    const int64_t n4 = V >> 2;
    int64_t warps = (n4 + 511) / 512;
    const int64_t max_warps = (V > 262144) ? 32 : 8;
    if (warps < 1) warps = 1;
    if (warps > max_warps) warps = max_warps;
    const unsigned int threads = (unsigned int)(warps * 32);

    fused_ce_kernel<<<(unsigned int)B, threads>>>(
        logits.data_ptr<float>(),
        targets.data_ptr<int64_t>(),
        out.data_ptr<float>(),
        V);

    return out;
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
torch::Tensor fused_cross_entropy(torch::Tensor logits, torch::Tensor targets);
"""

_ext = None


def _get_ext():
    global _ext
    if _ext is None:
        _ext = load_inline(
            name="fused_cross_entropy_online_lse_ext_v1",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["fused_cross_entropy"],
            with_cuda=True,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _ext


# Build eagerly when possible so compilation never lands inside forward().
if torch.cuda.is_available():
    try:
        _get_ext()
    except Exception:
        _ext = None


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ext = _get_ext()

        x = logits
        t = targets
        if x.dtype != torch.float32:
            x = x.float()
        if t.dtype != torch.int64:
            t = t.long()
        if t.device != x.device:
            t = t.to(x.device)

        if x.dim() == 2:
            return ext.fused_cross_entropy(x.contiguous(), t.contiguous())

        if x.dim() == 1:
            # unbatched: logits (V,), scalar target
            out = ext.fused_cross_entropy(
                x.unsqueeze(0).contiguous(), t.reshape(1).contiguous()
            )
            return out.reshape(())

        # (N, C, d1, ..., dk) logits with (N, d1, ..., dk) targets
        C = x.size(1)
        out_shape = t.shape
        x2 = x.movedim(1, -1).reshape(-1, C).contiguous()
        t2 = t.reshape(-1).contiguous()
        return ext.fused_cross_entropy(x2, t2).reshape(out_shape)

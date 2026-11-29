import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

#define LOG2E_F 1.4426950408889634f

// ---------------------------------------------------------------- helpers
template <int PACK>
__device__ __forceinline__ void load_pack(const float* __restrict__ p, float* r) {
    if constexpr (PACK == 4) {
        float4 v = __ldg(reinterpret_cast<const float4*>(p));
        r[0] = v.x; r[1] = v.y; r[2] = v.z; r[3] = v.w;
    } else {
        r[0] = __ldg(p);
    }
}

template <int PACK>
__device__ __forceinline__ void store_pack(float* __restrict__ p, const float* r, float s) {
    if constexpr (PACK == 4) {
        float4 v = make_float4(r[0] * s, r[1] * s, r[2] * s, r[3] * s);
        *reinterpret_cast<float4*>(p) = v;
    } else {
        p[0] = r[0] * s;
    }
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// smem must hold >= 33 floats. Safe to call back-to-back with the same smem.
template <int BLOCK, bool IS_MAX>
__device__ __forceinline__ float block_reduce(float v, float* smem) {
    constexpr int NW = BLOCK / 32;
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = IS_MAX ? warp_max(v) : warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < NW) ? smem[lane] : (IS_MAX ? -INFINITY : 0.f);
        t = IS_MAX ? warp_max(t) : warp_sum(t);
        if (lane == 0) smem[32] = t;
    }
    __syncthreads();
    return smem[32];
}

// online (max, sum) merge
__device__ __forceinline__ void ms_merge(float& m, float& s, float om, float os) {
    float nm = fmaxf(m, om);
    if (nm == -INFINITY) { s = s + os; m = nm; return; }
    s = s * exp2f((m - nm) * LOG2E_F) + os * exp2f((om - nm) * LOG2E_F);
    m = nm;
}

// ---------------------------------------------------- warp-per-row kernel
// Each warp owns one row; row is cached in registers (coverage = 32*PACK*ITERS).
template <int RPB, int PACK, int ITERS>
__global__ void __launch_bounds__(RPB * 32)
softmax_warp_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t B, int N) {
    const int lane = threadIdx.x & 31;
    const int64_t row = (int64_t)blockIdx.x * RPB + (threadIdx.x >> 5);
    if (row >= B) return;
    const float* xr = x + row * (int64_t)N;
    float* yr = y + row * (int64_t)N;

    float r[ITERS * PACK];
    float m = -INFINITY;
    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        const int base = (lane + i * 32) * PACK;
        if (base < N) {
            load_pack<PACK>(xr + base, &r[i * PACK]);
        } else {
            #pragma unroll
            for (int k = 0; k < PACK; ++k) r[i * PACK + k] = -INFINITY;
        }
        #pragma unroll
        for (int k = 0; k < PACK; ++k) m = fmaxf(m, r[i * PACK + k]);
    }
    m = warp_max(m);
    const float ms = (m == -INFINITY) ? 0.f : m;

    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < ITERS * PACK; ++j) {
        r[j] = exp2f((r[j] - ms) * LOG2E_F);
        s += r[j];
    }
    s = warp_sum(s);
    const float inv = 1.f / s;

    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        const int base = (lane + i * 32) * PACK;
        if (base < N) store_pack<PACK>(yr + base, &r[i * PACK], inv);
    }
}

// --------------------------------------------- block-per-row, reg-cached
template <int BLOCK, int PACK, int ITERS>
__global__ void __launch_bounds__(BLOCK)
softmax_block_reg_kernel(const float* __restrict__ x, float* __restrict__ y, int N) {
    __shared__ float smem[33];
    const int64_t row = blockIdx.x;
    const float* xr = x + row * (int64_t)N;
    float* yr = y + row * (int64_t)N;

    float r[ITERS * PACK];
    float m = -INFINITY;
    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        const int base = (threadIdx.x + i * BLOCK) * PACK;
        if (base < N) {
            load_pack<PACK>(xr + base, &r[i * PACK]);
        } else {
            #pragma unroll
            for (int k = 0; k < PACK; ++k) r[i * PACK + k] = -INFINITY;
        }
        #pragma unroll
        for (int k = 0; k < PACK; ++k) m = fmaxf(m, r[i * PACK + k]);
    }
    m = block_reduce<BLOCK, true>(m, smem);
    const float ms = (m == -INFINITY) ? 0.f : m;

    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < ITERS * PACK; ++j) {
        r[j] = exp2f((r[j] - ms) * LOG2E_F);
        s += r[j];
    }
    s = block_reduce<BLOCK, false>(s, smem);
    const float inv = 1.f / s;

    #pragma unroll
    for (int i = 0; i < ITERS; ++i) {
        const int base = (threadIdx.x + i * BLOCK) * PACK;
        if (base < N) store_pack<PACK>(yr + base, &r[i * PACK], inv);
    }
}

// ------------------------------------ block-per-row, online (huge rows)
template <int BLOCK, int PACK>
__global__ void __launch_bounds__(BLOCK)
softmax_block_online_kernel(const float* __restrict__ x, float* __restrict__ y, int N) {
    __shared__ float sm_m[32];
    __shared__ float sm_s[32];
    __shared__ float res[2];
    const int64_t row = blockIdx.x;
    const float* xr = x + row * (int64_t)N;
    float* yr = y + row * (int64_t)N;
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;

    float m = -INFINITY, s = 0.f;
    for (int base = threadIdx.x * PACK; base < N; base += BLOCK * PACK) {
        float v[PACK];
        load_pack<PACK>(xr + base, v);
        float lm = v[0];
        #pragma unroll
        for (int k = 1; k < PACK; ++k) lm = fmaxf(lm, v[k]);
        if (lm > m) {
            s = (m == -INFINITY) ? 0.f : s * exp2f((m - lm) * LOG2E_F);
            m = lm;
        }
        if (m != -INFINITY) {
            #pragma unroll
            for (int k = 0; k < PACK; ++k) s += exp2f((v[k] - m) * LOG2E_F);
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, m, o);
        float os = __shfl_xor_sync(0xffffffffu, s, o);
        ms_merge(m, s, om, os);
    }
    if (lane == 0) { sm_m[wid] = m; sm_s[wid] = s; }
    __syncthreads();
    if (wid == 0) {
        constexpr int NW = BLOCK / 32;
        float mm = (lane < NW) ? sm_m[lane] : -INFINITY;
        float ss = (lane < NW) ? sm_s[lane] : 0.f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, mm, o);
            float os = __shfl_xor_sync(0xffffffffu, ss, o);
            ms_merge(mm, ss, om, os);
        }
        if (lane == 0) { res[0] = mm; res[1] = ss; }
    }
    __syncthreads();
    const float M = (res[0] == -INFINITY) ? 0.f : res[0];
    const float inv = 1.f / res[1];

    for (int base = threadIdx.x * PACK; base < N; base += BLOCK * PACK) {
        float v[PACK];
        load_pack<PACK>(xr + base, v);
        #pragma unroll
        for (int k = 0; k < PACK; ++k) v[k] = exp2f((v[k] - M) * LOG2E_F);
        store_pack<PACK>(yr + base, v, inv);
    }
}

// ------------------------------------------------------------- dispatch
#define LAUNCH_WARP(PACK, IT) \
    softmax_warp_kernel<RPB, PACK, IT><<<grid, 32 * RPB, 0, stream>>>(xp, yp, B, Ni)
#define LAUNCH_BLOCK(BLK, PACK, IT) \
    softmax_block_reg_kernel<BLK, PACK, IT><<<(unsigned)B, BLK, 0, stream>>>(xp, yp, Ni)

static inline int next_pow2(int v) { int p = 1; while (p < v) p <<= 1; return p; }

torch::Tensor softmax_forward(torch::Tensor x_in) {
    TORCH_CHECK(x_in.is_cuda(), "input must be a CUDA tensor");
    auto x = x_in;
    if (x.scalar_type() != torch::kFloat) x = x.to(torch::kFloat);
    x = x.contiguous();
    auto y = torch::empty_like(x);
    if (x.numel() == 0 || x.dim() == 0) {
        if (x.dim() == 0) y.fill_(1.0f);
        return y;
    }
    const int64_t N64 = x.size(-1);
    const int64_t B = x.numel() / N64;
    TORCH_CHECK(N64 < (int64_t)INT32_MAX, "row too long");
    const int Ni = (int)N64;

    const float* xp = x.data_ptr<float>();
    float* yp = y.data_ptr<float>();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const bool vec = (Ni % 4 == 0) &&
                     ((reinterpret_cast<uintptr_t>(xp) & 15) == 0) &&
                     ((reinterpret_cast<uintptr_t>(yp) & 15) == 0);

    if (Ni <= 1024) {
        constexpr int RPB = 4;
        const unsigned grid = (unsigned)((B + RPB - 1) / RPB);
        if (vec) {
            int it = next_pow2((Ni + 127) / 128);
            switch (it) {
                case 1: LAUNCH_WARP(4, 1); break;
                case 2: LAUNCH_WARP(4, 2); break;
                case 4: LAUNCH_WARP(4, 4); break;
                default: LAUNCH_WARP(4, 8); break;
            }
        } else {
            int it = next_pow2((Ni + 31) / 32);
            switch (it) {
                case 1:  LAUNCH_WARP(1, 1); break;
                case 2:  LAUNCH_WARP(1, 2); break;
                case 4:  LAUNCH_WARP(1, 4); break;
                case 8:  LAUNCH_WARP(1, 8); break;
                case 16: LAUNCH_WARP(1, 16); break;
                default: LAUNCH_WARP(1, 32); break;
            }
        }
    } else if (vec && Ni <= 16384) {
        if (Ni <= 8192) {
            int it = (Ni + 1023) / 1024;   // 2..8
            switch (it) {
                case 2: LAUNCH_BLOCK(256, 4, 2); break;
                case 3: LAUNCH_BLOCK(256, 4, 3); break;
                case 4: LAUNCH_BLOCK(256, 4, 4); break;
                case 5: LAUNCH_BLOCK(256, 4, 5); break;
                case 6: LAUNCH_BLOCK(256, 4, 6); break;
                case 7: LAUNCH_BLOCK(256, 4, 7); break;
                default: LAUNCH_BLOCK(256, 4, 8); break;
            }
        } else {
            int it = (Ni + 2047) / 2048;   // 5..8
            switch (it) {
                case 5: LAUNCH_BLOCK(512, 4, 5); break;
                case 6: LAUNCH_BLOCK(512, 4, 6); break;
                case 7: LAUNCH_BLOCK(512, 4, 7); break;
                default: LAUNCH_BLOCK(512, 4, 8); break;
            }
        }
    } else if (!vec && Ni <= 8192) {
        int it = next_pow2((Ni + 511) / 512);  // 4, 8, 16
        switch (it) {
            case 4: LAUNCH_BLOCK(512, 1, 4); break;
            case 8: LAUNCH_BLOCK(512, 1, 8); break;
            default: LAUNCH_BLOCK(512, 1, 16); break;
        }
    } else {
        if (vec)
            softmax_block_online_kernel<1024, 4><<<(unsigned)B, 1024, 0, stream>>>(xp, yp, Ni);
        else
            softmax_block_online_kernel<1024, 1><<<(unsigned)B, 1024, 0, stream>>>(xp, yp, Ni);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (x_in.scalar_type() != torch::kFloat) return y.to(x_in.scalar_type());
    return y;
}
"""

_cpp_src = r"""
#include <torch/extension.h>
torch::Tensor softmax_forward(torch::Tensor x_in);
"""

_ext = load_inline(
    name="row_softmax_regcache_v1",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["softmax_forward"],
    extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++17"],
    extra_cflags=["-O3", "-std=c++17"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _ext.softmax_forward(x)

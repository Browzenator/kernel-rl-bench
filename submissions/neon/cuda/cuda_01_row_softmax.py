import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CPP_SOURCE = """
torch::Tensor row_softmax_cuda(torch::Tensor x);
"""

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <cstdint>

namespace {

struct MaxSum {
    float m;
    float s;
};

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

template <int NUM_WARPS>
__device__ __forceinline__ float cross_warp_reduce_max(const float* smem, int lane_id) {
    float val = (lane_id < NUM_WARPS) ? smem[lane_id] : -INFINITY;
    #pragma unroll
    for (int offset = NUM_WARPS >> 1; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    if (NUM_WARPS < 32) {
        val = __shfl_sync(0xffffffff, val, 0);
    }
    return val;
}

template <int NUM_WARPS>
__device__ __forceinline__ float cross_warp_reduce_sum(const float* smem, int lane_id) {
    float val = (lane_id < NUM_WARPS) ? smem[lane_id] : 0.0f;
    #pragma unroll
    for (int offset = NUM_WARPS >> 1; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    if (NUM_WARPS < 32) {
        val = __shfl_sync(0xffffffff, val, 0);
    }
    return val;
}

__device__ __forceinline__ MaxSum combine_max_sum(MaxSum a, MaxSum b) {
    if (a.m == -INFINITY && b.m == -INFINITY) {
        return {-INFINITY, a.s + b.s};
    }
    if (a.m >= b.m) {
        return {a.m, a.s + b.s * __expf(b.m - a.m)};
    } else {
        return {b.m, b.s + a.s * __expf(a.m - b.m)};
    }
}

__device__ __forceinline__ MaxSum warp_reduce_max_sum(MaxSum val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        MaxSum other;
        other.m = __shfl_xor_sync(0xffffffff, val.m, offset);
        other.s = __shfl_xor_sync(0xffffffff, val.s, offset);
        val = combine_max_sum(val, other);
    }
    return val;
}

template <int NUM_WARPS>
__device__ __forceinline__ MaxSum cross_warp_reduce_max_sum(
    const float* smem_m,
    const float* smem_s,
    int lane_id
) {
    MaxSum val;
    if (lane_id < NUM_WARPS) {
        val.m = smem_m[lane_id];
        val.s = smem_s[lane_id];
    } else {
        val.m = -INFINITY;
        val.s = 0.0f;
    }
    #pragma unroll
    for (int offset = NUM_WARPS >> 1; offset > 0; offset >>= 1) {
        MaxSum other;
        other.m = __shfl_xor_sync(0xffffffff, val.m, offset);
        other.s = __shfl_xor_sync(0xffffffff, val.s, offset);
        val = combine_max_sum(val, other);
    }
    if (NUM_WARPS < 32) {
        val.m = __shfl_sync(0xffffffff, val.m, 0);
        val.s = __shfl_sync(0xffffffff, val.s, 0);
    }
    return val;
}

// 1 warp per row, vectorized float4, register-cached (N <= 512, aligned)
template <int VEC_PER_THREAD>
__global__ __launch_bounds__(128) void softmax_warp_vec4_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t B,
    int N
) {
    constexpr int WARPS_PER_BLOCK = 4;
    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;
    int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (row >= B) return;

    int num_vec = N >> 2;
    const float4* __restrict__ row_in = reinterpret_cast<const float4*>(x + row * static_cast<int64_t>(N));
    float4* __restrict__ row_out = reinterpret_cast<float4*>(y + row * static_cast<int64_t>(N));

    float4 regs[VEC_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < VEC_PER_THREAD; ++i) {
        int idx = lane_id + i * 32;
        if (idx < num_vec) {
            regs[i] = row_in[idx];
        }
    }

    float max_val = -INFINITY;
    #pragma unroll
    for (int i = 0; i < VEC_PER_THREAD; ++i) {
        int idx = lane_id + i * 32;
        if (idx < num_vec) {
            float4 v = regs[i];
            max_val = fmaxf(max_val, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    }
    float row_max = warp_reduce_max(max_val);

    float sum_val = 0.0f;
    #pragma unroll
    for (int i = 0; i < VEC_PER_THREAD; ++i) {
        int idx = lane_id + i * 32;
        if (idx < num_vec) {
            float4 v = regs[i];
            v.x = __expf(v.x - row_max);
            v.y = __expf(v.y - row_max);
            v.z = __expf(v.z - row_max);
            v.w = __expf(v.w - row_max);
            regs[i] = v;
            sum_val += (v.x + v.y) + (v.z + v.w);
        }
    }
    float row_sum = warp_reduce_sum(sum_val);
    float inv_sum = 1.0f / row_sum;

    #pragma unroll
    for (int i = 0; i < VEC_PER_THREAD; ++i) {
        int idx = lane_id + i * 32;
        if (idx < num_vec) {
            float4 v = regs[i];
            v.x *= inv_sum;
            v.y *= inv_sum;
            v.z *= inv_sum;
            v.w *= inv_sum;
            row_out[idx] = v;
        }
    }
}

// 1 warp per row, scalar, register-cached (N <= 512, arbitrary width)
template <int ELEMS_PER_THREAD>
__global__ __launch_bounds__(128) void softmax_warp_scalar_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t B,
    int N
) {
    constexpr int WARPS_PER_BLOCK = 4;
    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;
    int64_t row = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp_id;
    if (row >= B) return;

    const float* __restrict__ row_in = x + row * static_cast<int64_t>(N);
    float* __restrict__ row_out = y + row * static_cast<int64_t>(N);

    float regs[ELEMS_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        int idx = lane_id + i * 32;
        if (idx < N) {
            regs[i] = row_in[idx];
        }
    }

    float max_val = -INFINITY;
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        int idx = lane_id + i * 32;
        if (idx < N) {
            max_val = fmaxf(max_val, regs[i]);
        }
    }
    float row_max = warp_reduce_max(max_val);

    float sum_val = 0.0f;
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        int idx = lane_id + i * 32;
        if (idx < N) {
            float e = __expf(regs[i] - row_max);
            regs[i] = e;
            sum_val += e;
        }
    }
    float row_sum = warp_reduce_sum(sum_val);
    float inv_sum = 1.0f / row_sum;

    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        int idx = lane_id + i * 32;
        if (idx < N) {
            row_out[idx] = regs[i] * inv_sum;
        }
    }
}

// 1 block per row, vectorized float4, single-load register-cached (512 < N <= 16384, aligned)
template <int BLOCK_SIZE, int VEC_PER_THREAD, bool FULL_TILE>
__global__ __launch_bounds__(BLOCK_SIZE) void softmax_block_vec4_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int N
) {
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    __shared__ float smem_max[NUM_WARPS];
    __shared__ float smem_sum[NUM_WARPS];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int64_t row = blockIdx.x;

    int num_vec = N >> 2;
    const float4* __restrict__ row_in = reinterpret_cast<const float4*>(x + row * static_cast<int64_t>(N));
    float4* __restrict__ row_out = reinterpret_cast<float4*>(y + row * static_cast<int64_t>(N));

    float4 regs[VEC_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < VEC_PER_THREAD; ++i) {
        int idx = tid + i * BLOCK_SIZE;
        if (FULL_TILE || idx < num_vec) {
            regs[i] = row_in[idx];
        }
    }

    float max_val = -INFINITY;
    #pragma unroll
    for (int i = 0; i < VEC_PER_THREAD; ++i) {
        int idx = tid + i * BLOCK_SIZE;
        if (FULL_TILE || idx < num_vec) {
            float4 v = regs[i];
            float m01 = fmaxf(v.x, v.y);
            float m23 = fmaxf(v.z, v.w);
            max_val = fmaxf(max_val, fmaxf(m01, m23));
        }
    }

    max_val = warp_reduce_max(max_val);
    if (lane_id == 0) {
        smem_max[warp_id] = max_val;
    }
    __syncthreads();

    float row_max = cross_warp_reduce_max<NUM_WARPS>(smem_max, lane_id);

    float sum_val = 0.0f;
    #pragma unroll
    for (int i = 0; i < VEC_PER_THREAD; ++i) {
        int idx = tid + i * BLOCK_SIZE;
        if (FULL_TILE || idx < num_vec) {
            float4 v = regs[i];
            v.x = __expf(v.x - row_max);
            v.y = __expf(v.y - row_max);
            v.z = __expf(v.z - row_max);
            v.w = __expf(v.w - row_max);
            regs[i] = v;
            sum_val += (v.x + v.y) + (v.z + v.w);
        }
    }

    sum_val = warp_reduce_sum(sum_val);
    if (lane_id == 0) {
        smem_sum[warp_id] = sum_val;
    }
    __syncthreads();

    float row_sum = cross_warp_reduce_sum<NUM_WARPS>(smem_sum, lane_id);
    float inv_sum = 1.0f / row_sum;

    #pragma unroll
    for (int i = 0; i < VEC_PER_THREAD; ++i) {
        int idx = tid + i * BLOCK_SIZE;
        if (FULL_TILE || idx < num_vec) {
            float4 v = regs[i];
            v.x *= inv_sum;
            v.y *= inv_sum;
            v.z *= inv_sum;
            v.w *= inv_sum;
            row_out[idx] = v;
        }
    }
}

// 1 block per row, scalar, single-load register-cached (512 < N <= 16384, arbitrary width)
template <int BLOCK_SIZE, int ELEMS_PER_THREAD>
__global__ __launch_bounds__(BLOCK_SIZE) void softmax_block_scalar_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int N
) {
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    __shared__ float smem_max[NUM_WARPS];
    __shared__ float smem_sum[NUM_WARPS];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int64_t row = blockIdx.x;

    const float* __restrict__ row_in = x + row * static_cast<int64_t>(N);
    float* __restrict__ row_out = y + row * static_cast<int64_t>(N);

    float regs[ELEMS_PER_THREAD];
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        int idx = tid + i * BLOCK_SIZE;
        if (idx < N) {
            regs[i] = row_in[idx];
        }
    }

    float max_val = -INFINITY;
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        int idx = tid + i * BLOCK_SIZE;
        if (idx < N) {
            max_val = fmaxf(max_val, regs[i]);
        }
    }

    max_val = warp_reduce_max(max_val);
    if (lane_id == 0) {
        smem_max[warp_id] = max_val;
    }
    __syncthreads();

    float row_max = cross_warp_reduce_max<NUM_WARPS>(smem_max, lane_id);

    float sum_val = 0.0f;
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        int idx = tid + i * BLOCK_SIZE;
        if (idx < N) {
            float e = __expf(regs[i] - row_max);
            regs[i] = e;
            sum_val += e;
        }
    }

    sum_val = warp_reduce_sum(sum_val);
    if (lane_id == 0) {
        smem_sum[warp_id] = sum_val;
    }
    __syncthreads();

    float row_sum = cross_warp_reduce_sum<NUM_WARPS>(smem_sum, lane_id);
    float inv_sum = 1.0f / row_sum;

    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; ++i) {
        int idx = tid + i * BLOCK_SIZE;
        if (idx < N) {
            row_out[idx] = regs[i] * inv_sum;
        }
    }
}

// 1 block per row, 2-pass online softmax, vectorized float4 (N > 16384, aligned)
template <int BLOCK_SIZE>
__global__ __launch_bounds__(BLOCK_SIZE) void softmax_online_vec4_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t N
) {
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    __shared__ float smem_m[NUM_WARPS];
    __shared__ float smem_s[NUM_WARPS];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int64_t row = blockIdx.x;

    int64_t num_vec = N >> 2;
    const float4* __restrict__ row_in = reinterpret_cast<const float4*>(x + row * N);
    float4* __restrict__ row_out = reinterpret_cast<float4*>(y + row * N);

    float local_m = -INFINITY;
    float local_s = 0.0f;

    for (int64_t idx = tid; idx < num_vec; idx += BLOCK_SIZE) {
        float4 v = row_in[idx];
        float m4 = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
        if (m4 > local_m) {
            local_s *= __expf(local_m - m4);
            local_m = m4;
        }
        if (local_m > -INFINITY) {
            local_s += (__expf(v.x - local_m) + __expf(v.y - local_m))
                     + (__expf(v.z - local_m) + __expf(v.w - local_m));
        } else if ((v.x != v.x) || (v.y != v.y) || (v.z != v.z) || (v.w != v.w)) {
            local_s = NAN;
        }
    }

    MaxSum ms = warp_reduce_max_sum({local_m, local_s});
    if (lane_id == 0) {
        smem_m[warp_id] = ms.m;
        smem_s[warp_id] = ms.s;
    }
    __syncthreads();

    MaxSum row_ms = cross_warp_reduce_max_sum<NUM_WARPS>(smem_m, smem_s, lane_id);
    float row_max = row_ms.m;
    float inv_sum = 1.0f / row_ms.s;

    for (int64_t idx = tid; idx < num_vec; idx += BLOCK_SIZE) {
        float4 v = row_in[idx];
        v.x = __expf(v.x - row_max) * inv_sum;
        v.y = __expf(v.y - row_max) * inv_sum;
        v.z = __expf(v.z - row_max) * inv_sum;
        v.w = __expf(v.w - row_max) * inv_sum;
        row_out[idx] = v;
    }
}

// 1 block per row, 2-pass online softmax, scalar (N > 16384, arbitrary width)
template <int BLOCK_SIZE>
__global__ __launch_bounds__(BLOCK_SIZE) void softmax_online_scalar_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    int64_t N
) {
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    __shared__ float smem_m[NUM_WARPS];
    __shared__ float smem_s[NUM_WARPS];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int64_t row = blockIdx.x;

    const float* __restrict__ row_in = x + row * N;
    float* __restrict__ row_out = y + row * N;

    float local_m = -INFINITY;
    float local_s = 0.0f;

    for (int64_t idx = tid; idx < N; idx += BLOCK_SIZE) {
        float v = row_in[idx];
        if (v > local_m) {
            local_s = local_s * __expf(local_m - v) + 1.0f;
            local_m = v;
        } else if (v != -INFINITY) {
            local_s += __expf(v - local_m);
        }
    }

    MaxSum ms = warp_reduce_max_sum({local_m, local_s});
    if (lane_id == 0) {
        smem_m[warp_id] = ms.m;
        smem_s[warp_id] = ms.s;
    }
    __syncthreads();

    MaxSum row_ms = cross_warp_reduce_max_sum<NUM_WARPS>(smem_m, smem_s, lane_id);
    float row_max = row_ms.m;
    float inv_sum = 1.0f / row_ms.s;

    for (int64_t idx = tid; idx < N; idx += BLOCK_SIZE) {
        row_out[idx] = __expf(row_in[idx] - row_max) * inv_sum;
    }
}

} // namespace

torch::Tensor row_softmax_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on a CUDA device");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "Input tensor must be float32");

    if (x.numel() == 0) {
        return torch::empty_like(x);
    }

    torch::Tensor x_contig = x.is_contiguous() ? x : x.contiguous();
    torch::Tensor y = torch::empty_like(x_contig);

    int64_t N = (x_contig.dim() == 0) ? 1 : x_contig.size(-1);
    int64_t B = x_contig.numel() / N;

    const c10::cuda::CUDAGuard device_guard(x_contig.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    const float* x_ptr = x_contig.data_ptr<float>();
    float* y_ptr = y.data_ptr<float>();

    bool aligned4 = ((N & 3) == 0) &&
                    ((reinterpret_cast<uintptr_t>(x_ptr) & 15) == 0) &&
                    ((reinterpret_cast<uintptr_t>(y_ptr) & 15) == 0);

    if (N <= 512) {
        constexpr int WARPS_PER_BLOCK = 4;
        int64_t grid_size = (B + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        dim3 grid(static_cast<unsigned int>(grid_size));
        dim3 block(WARPS_PER_BLOCK * 32);
        int n_int = static_cast<int>(N);

        if (aligned4) {
            if (N <= 128) {
                softmax_warp_vec4_kernel<1><<<grid, block, 0, stream>>>(x_ptr, y_ptr, B, n_int);
            } else if (N <= 256) {
                softmax_warp_vec4_kernel<2><<<grid, block, 0, stream>>>(x_ptr, y_ptr, B, n_int);
            } else {
                softmax_warp_vec4_kernel<4><<<grid, block, 0, stream>>>(x_ptr, y_ptr, B, n_int);
            }
        } else {
            if (N <= 32) {
                softmax_warp_scalar_kernel<1><<<grid, block, 0, stream>>>(x_ptr, y_ptr, B, n_int);
            } else if (N <= 128) {
                softmax_warp_scalar_kernel<4><<<grid, block, 0, stream>>>(x_ptr, y_ptr, B, n_int);
            } else if (N <= 256) {
                softmax_warp_scalar_kernel<8><<<grid, block, 0, stream>>>(x_ptr, y_ptr, B, n_int);
            } else {
                softmax_warp_scalar_kernel<16><<<grid, block, 0, stream>>>(x_ptr, y_ptr, B, n_int);
            }
        }
    } else if (N <= 16384) {
        dim3 grid(static_cast<unsigned int>(B));
        int n_int = static_cast<int>(N);

        if (aligned4) {
            if (N <= 1024) {
                if (N == 1024) {
                    softmax_block_vec4_kernel<128, 2, true><<<grid, 128, 0, stream>>>(x_ptr, y_ptr, n_int);
                } else {
                    softmax_block_vec4_kernel<128, 2, false><<<grid, 128, 0, stream>>>(x_ptr, y_ptr, n_int);
                }
            } else if (N <= 2048) {
                if (N == 2048) {
                    softmax_block_vec4_kernel<256, 2, true><<<grid, 256, 0, stream>>>(x_ptr, y_ptr, n_int);
                } else {
                    softmax_block_vec4_kernel<256, 2, false><<<grid, 256, 0, stream>>>(x_ptr, y_ptr, n_int);
                }
            } else if (N <= 4096) {
                if (N == 4096) {
                    softmax_block_vec4_kernel<256, 4, true><<<grid, 256, 0, stream>>>(x_ptr, y_ptr, n_int);
                } else {
                    softmax_block_vec4_kernel<256, 4, false><<<grid, 256, 0, stream>>>(x_ptr, y_ptr, n_int);
                }
            } else if (N <= 8192) {
                if (N == 8192) {
                    softmax_block_vec4_kernel<512, 4, true><<<grid, 512, 0, stream>>>(x_ptr, y_ptr, n_int);
                } else {
                    softmax_block_vec4_kernel<512, 4, false><<<grid, 512, 0, stream>>>(x_ptr, y_ptr, n_int);
                }
            } else {
                if (N == 16384) {
                    softmax_block_vec4_kernel<1024, 4, true><<<grid, 1024, 0, stream>>>(x_ptr, y_ptr, n_int);
                } else {
                    softmax_block_vec4_kernel<1024, 4, false><<<grid, 1024, 0, stream>>>(x_ptr, y_ptr, n_int);
                }
            }
        } else {
            if (N <= 1024) {
                softmax_block_scalar_kernel<128, 8><<<grid, 128, 0, stream>>>(x_ptr, y_ptr, n_int);
            } else if (N <= 2048) {
                softmax_block_scalar_kernel<256, 8><<<grid, 256, 0, stream>>>(x_ptr, y_ptr, n_int);
            } else if (N <= 4096) {
                softmax_block_scalar_kernel<256, 16><<<grid, 256, 0, stream>>>(x_ptr, y_ptr, n_int);
            } else if (N <= 8192) {
                softmax_block_scalar_kernel<512, 16><<<grid, 512, 0, stream>>>(x_ptr, y_ptr, n_int);
            } else {
                softmax_block_scalar_kernel<1024, 16><<<grid, 1024, 0, stream>>>(x_ptr, y_ptr, n_int);
            }
        }
    } else {
        dim3 grid(static_cast<unsigned int>(B));
        if (aligned4) {
            if (N >= 65536 || B < 128) {
                softmax_online_vec4_kernel<1024><<<grid, 1024, 0, stream>>>(x_ptr, y_ptr, N);
            } else {
                softmax_online_vec4_kernel<512><<<grid, 512, 0, stream>>>(x_ptr, y_ptr, N);
            }
        } else {
            if (N >= 65536 || B < 128) {
                softmax_online_scalar_kernel<1024><<<grid, 1024, 0, stream>>>(x_ptr, y_ptr, N);
            } else {
                softmax_online_scalar_kernel<512><<<grid, 512, 0, stream>>>(x_ptr, y_ptr, N);
            }
        }
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""

_row_softmax_ext = load_inline(
    name="cuda_01_row_softmax_ext",
    cpp_sources=_CPP_SOURCE,
    cuda_sources=_CUDA_SOURCE,
    functions=["row_softmax_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _row_softmax_ext.row_softmax_cuda(x)

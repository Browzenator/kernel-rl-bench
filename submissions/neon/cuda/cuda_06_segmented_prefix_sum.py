import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CPP_SRC = r"""
#include <torch/extension.h>

torch::Tensor batched_inclusive_scan_cuda(torch::Tensor x);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

template <int BLOCK_THREADS>
__device__ __forceinline__ void block_scan_tile_f4(
    float4 v,
    float& running_prefix,
    float smem[2][BLOCK_THREADS / 32 + 1],
    int buf,
    int lane,
    int warp_id,
    float4& out
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;

    // 1. Thread-local inclusive scan (4 contiguous elements in registers)
    float s0 = v.x;
    float s1 = s0 + v.y;
    float s2 = s1 + v.z;
    float s3 = s2 + v.w;

    // 2. Warp-level inclusive scan of thread totals
    float w_inc = s3;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        float n = __shfl_up_sync(0xffffffffu, w_inc, offset);
        if (lane >= offset) {
            w_inc += n;
        }
    }

    // Exclusive prefix within warp (avoid subtraction for numerical stability)
    float w_excl = __shfl_up_sync(0xffffffffu, w_inc, 1);
    if (lane == 0) {
        w_excl = 0.0f;
    }

    if (lane == 31) {
        smem[buf][warp_id] = w_inc;
    }
    __syncthreads();

    // 3. Warp 0 scans the NUM_WARPS warp totals
    if (warp_id == 0) {
        float val = (lane < NUM_WARPS) ? smem[buf][lane] : 0.0f;
        float b_inc = val;
        #pragma unroll
        for (int offset = 1; offset < NUM_WARPS; offset <<= 1) {
            float n = __shfl_up_sync(0xffffffffu, b_inc, offset);
            if (lane >= offset) {
                b_inc += n;
            }
        }
        float b_excl = __shfl_up_sync(0xffffffffu, b_inc, 1);
        if (lane == 0) {
            b_excl = 0.0f;
        }
        if (lane < NUM_WARPS) {
            smem[buf][lane] = b_excl;
        }
        if (lane == NUM_WARPS - 1) {
            smem[buf][NUM_WARPS] = b_inc;
        }
    }
    __syncthreads();

    // 4. Combine running prefix, warp block prefix, and intra-warp thread prefix
    float warp_block_excl = smem[buf][warp_id];
    float tile_total = smem[buf][NUM_WARPS];
    float prefix = (running_prefix + warp_block_excl) + w_excl;

    out.x = prefix + s0;
    out.y = prefix + s1;
    out.z = prefix + s2;
    out.w = prefix + s3;

    running_prefix += tile_total;
}

template <int BLOCK_THREADS>
__device__ __forceinline__ float scan_segment_device(
    const float* __restrict__ in_ptr,
    float* __restrict__ out_ptr,
    int64_t len,
    float smem[2][BLOCK_THREADS / 32 + 1]
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    constexpr int TILE_SIZE = BLOCK_THREADS * 4;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    const uintptr_t in_addr = reinterpret_cast<uintptr_t>(in_ptr);
    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out_ptr);
    const bool same_align = ((in_addr & 15u) == (out_addr & 15u));

    float running_prefix = 0.0f;
    int buf = 0;

    if (same_align && len >= 16) {
        const int misalign_floats = static_cast<int>((in_addr >> 2) & 3u);
        const int prologue = (misalign_floats == 0) ? 0 : (4 - misalign_floats);

        if (prologue > 0) {
            float acc = 0.0f;
            for (int i = 0; i < prologue; ++i) {
                acc += in_ptr[i];
                if (tid == 0) {
                    out_ptr[i] = acc;
                }
            }
            running_prefix = acc;
            in_ptr += prologue;
            out_ptr += prologue;
            len -= prologue;
        }

        const int64_t num_full_tiles = len / TILE_SIZE;
        const int64_t tail_elems = len - num_full_tiles * TILE_SIZE;

        const float4* __restrict__ in_f4 = reinterpret_cast<const float4*>(in_ptr);
        float4* __restrict__ out_f4 = reinterpret_cast<float4*>(out_ptr);

        if (num_full_tiles > 0) {
            float4 v = in_f4[tid];
            for (int64_t t = 0; t < num_full_tiles; ++t) {
                float4 next_v;
                if (t + 1 < num_full_tiles) {
                    next_v = in_f4[(t + 1) * BLOCK_THREADS + tid];
                }
                float4 out_v;
                block_scan_tile_f4<BLOCK_THREADS>(
                    v, running_prefix, smem, buf, lane, warp_id, out_v
                );
                out_f4[t * BLOCK_THREADS + tid] = out_v;
                if (t + 1 < num_full_tiles) {
                    v = next_v;
                }
                buf ^= 1;
            }
        }

        if (tail_elems > 0) {
            const int64_t base_f4 = num_full_tiles * BLOCK_THREADS;
            const int64_t base_elem = num_full_tiles * TILE_SIZE;
            const int tail_f4 = static_cast<int>(tail_elems >> 2);
            const int tail_rem = static_cast<int>(tail_elems & 3);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (tid < tail_f4) {
                v = in_f4[base_f4 + tid];
            } else if (tid == tail_f4 && tail_rem > 0) {
                const int64_t rem_base = base_elem + static_cast<int64_t>(tail_f4) * 4;
                v.x = in_ptr[rem_base];
                if (tail_rem > 1) v.y = in_ptr[rem_base + 1];
                if (tail_rem > 2) v.z = in_ptr[rem_base + 2];
            }

            float4 out_v;
            block_scan_tile_f4<BLOCK_THREADS>(
                v, running_prefix, smem, buf, lane, warp_id, out_v
            );

            if (tid < tail_f4) {
                out_f4[base_f4 + tid] = out_v;
            } else if (tid == tail_f4 && tail_rem > 0) {
                const int64_t rem_base = base_elem + static_cast<int64_t>(tail_f4) * 4;
                out_ptr[rem_base] = out_v.x;
                if (tail_rem > 1) out_ptr[rem_base + 1] = out_v.y;
                if (tail_rem > 2) out_ptr[rem_base + 2] = out_v.z;
            }
        }
        return running_prefix;
    }

    // Coalesced scalar fallback for mismatched alignment or very short segments
    for (int64_t base = 0; base < len; base += BLOCK_THREADS) {
        const int64_t idx = base + tid;
        const float val = (idx < len) ? in_ptr[idx] : 0.0f;

        float w_inc = val;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            float n = __shfl_up_sync(0xffffffffu, w_inc, offset);
            if (lane >= offset) {
                w_inc += n;
            }
        }

        if (lane == 31) {
            smem[buf][warp_id] = w_inc;
        }
        __syncthreads();

        if (warp_id == 0) {
            float w = (lane < NUM_WARPS) ? smem[buf][lane] : 0.0f;
            float b_inc = w;
            #pragma unroll
            for (int offset = 1; offset < NUM_WARPS; offset <<= 1) {
                float n = __shfl_up_sync(0xffffffffu, b_inc, offset);
                if (lane >= offset) {
                    b_inc += n;
                }
            }
            float b_excl = __shfl_up_sync(0xffffffffu, b_inc, 1);
            if (lane == 0) {
                b_excl = 0.0f;
            }
            if (lane < NUM_WARPS) {
                smem[buf][lane] = b_excl;
            }
            if (lane == NUM_WARPS - 1) {
                smem[buf][NUM_WARPS] = b_inc;
            }
        }
        __syncthreads();

        const float warp_block_excl = smem[buf][warp_id];
        const float tile_total = smem[buf][NUM_WARPS];
        if (idx < len) {
            out_ptr[idx] = (running_prefix + warp_block_excl) + w_inc;
        }
        running_prefix += tile_total;
        buf ^= 1;
    }
    return running_prefix;
}

// One warp per row for small N (N <= 128): zero shared memory, zero __syncthreads()
__global__ void __launch_bounds__(256, 4)
warp_scan_row_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int64_t B,
    int64_t N
) {
    const int64_t row =
        (static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row >= B) return;

    const int lane = threadIdx.x & 31;
    const float* __restrict__ row_in = in + row * N;
    float* __restrict__ row_out = out + row * N;

    if (N <= 32) {
        float val = (lane < N) ? row_in[lane] : 0.0f;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            float n = __shfl_up_sync(0xffffffffu, val, offset);
            if (lane >= offset) {
                val += n;
            }
        }
        if (lane < N) {
            row_out[lane] = val;
        }
        return;
    }

    const uintptr_t in_addr = reinterpret_cast<uintptr_t>(row_in);
    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(row_out);
    if (((in_addr | out_addr) & 15u) == 0 && (N & 3) == 0) {
        const int n_f4 = static_cast<int>(N >> 2);
        const float4* __restrict__ in_f4 = reinterpret_cast<const float4*>(row_in);
        float4* __restrict__ out_f4 = reinterpret_cast<float4*>(row_out);

        float4 v = (lane < n_f4) ? in_f4[lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float s0 = v.x;
        float s1 = s0 + v.y;
        float s2 = s1 + v.z;
        float s3 = s2 + v.w;

        float w_inc = s3;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            float n = __shfl_up_sync(0xffffffffu, w_inc, offset);
            if (lane >= offset) {
                w_inc += n;
            }
        }
        float w_excl = __shfl_up_sync(0xffffffffu, w_inc, 1);
        if (lane == 0) {
            w_excl = 0.0f;
        }
        if (lane < n_f4) {
            float4 out_v;
            out_v.x = w_excl + s0;
            out_v.y = w_excl + s1;
            out_v.z = w_excl + s2;
            out_v.w = w_excl + s3;
            out_f4[lane] = out_v;
        }
        return;
    }

    float running = 0.0f;
    for (int64_t offset = 0; offset < N; offset += 32) {
        const int64_t idx = offset + lane;
        float val = (idx < N) ? row_in[idx] : 0.0f;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float n = __shfl_up_sync(0xffffffffu, val, d);
            if (lane >= d) {
                val += n;
            }
        }
        if (idx < N) {
            row_out[idx] = running + val;
        }
        const float warp_tot = __shfl_sync(0xffffffffu, val, 31);
        running += warp_tot;
    }
}

// Single-block-per-row streaming vectorized scan
template <int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS, 4)
block_scan_row_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int64_t B,
    int64_t N
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= B) return;

    __shared__ float smem[2][BLOCK_THREADS / 32 + 1];

    const float* __restrict__ row_in = in + row * N;
    float* __restrict__ row_out = out + row * N;
    scan_segment_device<BLOCK_THREADS>(row_in, row_out, N, smem);
}

// Multi-block-per-row Pass 1: scan chunks and record chunk sums
template <int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS, 4)
chunk_scan_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    float* __restrict__ chunk_sums,
    int64_t B,
    int64_t N,
    int64_t chunk_size,
    int64_t num_chunks
) {
    const int64_t chunk_id = static_cast<int64_t>(blockIdx.x);
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    if (row >= B || chunk_id >= num_chunks) return;

    __shared__ float smem[2][BLOCK_THREADS / 32 + 1];

    const int64_t start = chunk_id * chunk_size;
    int64_t len = N - start;
    if (len > chunk_size) len = chunk_size;

    const float* __restrict__ in_ptr = in + row * N + start;
    float* __restrict__ out_ptr = out + row * N + start;

    const float total = scan_segment_device<BLOCK_THREADS>(in_ptr, out_ptr, len, smem);
    if (threadIdx.x == 0) {
        chunk_sums[row * num_chunks + chunk_id] = total;
    }
}

// Multi-block-per-row Pass 3: add scanned chunk prefixes to chunks 1..num_chunks-1
__global__ void __launch_bounds__(256, 4)
add_chunk_prefix_kernel(
    float* __restrict__ out,
    const float* __restrict__ chunk_prefixes,
    int64_t B,
    int64_t N,
    int64_t chunk_size,
    int64_t num_chunks
) {
    const int64_t chunk_id = static_cast<int64_t>(blockIdx.x) + 1;
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    if (row >= B || chunk_id >= num_chunks) return;

    const float prefix = chunk_prefixes[row * num_chunks + (chunk_id - 1)];
    const int64_t start = chunk_id * chunk_size;
    int64_t len = N - start;
    if (len > chunk_size) len = chunk_size;

    float* __restrict__ ptr = out + row * N + start;
    const int tid = threadIdx.x;

    if (len >= 16) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        const int misalign = static_cast<int>((addr >> 2) & 3u);
        const int prologue = (misalign == 0) ? 0 : (4 - misalign);

        if (tid < prologue) {
            ptr[tid] += prefix;
        }
        ptr += prologue;
        len -= prologue;

        const int64_t n_f4 = len >> 2;
        float4* __restrict__ ptr_f4 = reinterpret_cast<float4*>(ptr);
        for (int64_t i = tid; i < n_f4; i += blockDim.x) {
            float4 v = ptr_f4[i];
            v.x += prefix;
            v.y += prefix;
            v.z += prefix;
            v.w += prefix;
            ptr_f4[i] = v;
        }

        const int64_t rem_start = n_f4 << 2;
        if (tid < (len - rem_start)) {
            ptr[rem_start + tid] += prefix;
        }
    } else {
        if (tid < len) {
            ptr[tid] += prefix;
        }
    }
}

void launch_batched_inclusive_scan(
    const float* in_ptr,
    float* out_ptr,
    int64_t B,
    int64_t N,
    const torch::TensorOptions& opts,
    cudaStream_t stream
) {
    if (B <= 0 || N <= 0) {
        return;
    }

    if (N <= 128) {
        constexpr int THREADS = 256;
        constexpr int WARPS_PER_BLOCK = THREADS / 32;
        const int64_t blocks = (B + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        warp_scan_row_kernel<<<static_cast<unsigned int>(blocks), THREADS, 0, stream>>>(
            in_ptr, out_ptr, B, N
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    if (N <= 512) {
        constexpr int THREADS = 128;
        block_scan_row_kernel<THREADS><<<static_cast<unsigned int>(B), THREADS, 0, stream>>>(
            in_ptr, out_ptr, B, N
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    // Use 3-pass hierarchical multi-block scan when N is very large and B alone
    // would under-utilize the GPU's SMs.
    const bool use_multiblock =
        (B < 32 && N >= 65536) ||
        (B < 64 && N >= 131072) ||
        (B <= 65535 && N >= 262144);

    if (!use_multiblock) {
        constexpr int THREADS = 256;
        block_scan_row_kernel<THREADS><<<static_cast<unsigned int>(B), THREADS, 0, stream>>>(
            in_ptr, out_ptr, B, N
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    constexpr int THREADS = 256;
    constexpr int64_t CHUNK_SIZE = 4096;
    const int64_t num_chunks = (N + CHUNK_SIZE - 1) / CHUNK_SIZE;

    auto chunk_sums = torch::empty({B, num_chunks}, opts);
    auto chunk_prefixes = torch::empty({B, num_chunks}, opts);

    const dim3 grid1(static_cast<unsigned int>(num_chunks), static_cast<unsigned int>(B));
    chunk_scan_kernel<THREADS><<<grid1, THREADS, 0, stream>>>(
        in_ptr, out_ptr, chunk_sums.data_ptr<float>(), B, N, CHUNK_SIZE, num_chunks
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    launch_batched_inclusive_scan(
        chunk_sums.data_ptr<float>(),
        chunk_prefixes.data_ptr<float>(),
        B,
        num_chunks,
        opts,
        stream
    );

    if (num_chunks > 1) {
        const dim3 grid3(static_cast<unsigned int>(num_chunks - 1), static_cast<unsigned int>(B));
        add_chunk_prefix_kernel<<<grid3, THREADS, 0, stream>>>(
            out_ptr, chunk_prefixes.data_ptr<float>(), B, N, CHUNK_SIZE, num_chunks
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

}  // namespace

torch::Tensor batched_inclusive_scan_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be a float32 tensor");

    const at::cuda::OptionalCUDAGuard device_guard(device_of(x));

    if (!x.is_contiguous()) {
        x = x.contiguous();
    }

    auto out = torch::empty_like(x);
    if (x.numel() == 0) {
        return out;
    }

    const int64_t N = x.size(-1);
    const int64_t B = x.numel() / N;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    launch_batched_inclusive_scan(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        B,
        N,
        x.options(),
        stream
    );
    return out;
}
"""

_SCAN_EXT = load_inline(
    name="batched_inclusive_scan_ext_v1",
    cpp_sources=_CPP_SRC,
    cuda_sources=_CUDA_SRC,
    functions=["batched_inclusive_scan_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _SCAN_EXT.batched_inclusive_scan_cuda(x)

# LLM CUDA & RL Benchmark Leaderboard
_Generated: 2026-11-29T03:31:31.705941+00:00_

## Overall Summary

| Model | GPU | CUDA Compiled | CUDA Correct | CUDA Median Speedup | fast_1.0 | fast_1.25 | RL Tier-1 Math | RL Tier-3 Solved | RL Overall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **opus-5.5** | NVIDIA A100-SXM4-40GB | 6/6 | 6/6 | 1.91x | 67% | 67% | 5/5 | 5/5 | 5/5 |
| **fable** | NVIDIA A100-SXM4-40GB | 6/6 | 6/6 | 1.85x | 83% | 50% | 5/5 | 5/5 | 5/5 |
| **neon** | NVIDIA A100-SXM4-40GB | 6/6 | 6/6 | 1.84x | 67% | 67% | 5/5 | 4/5 | 4/5 |
| **reference** | NVIDIA L4 | 6/6 | 6/6 | 1.00x | 50% | 33% | 4/5 | 3/5 | 3/5 |
| **astra** | NVIDIA A100-SXM4-40GB | 4/6 | 3/6 | 3.93x | 33% | 33% | 5/5 | 5/5 | 5/5 |
| **astra-header-fix** | NVIDIA A100-SXM4-40GB | 6/6 | 6/6 | 1.81x | 67% | 67% | - | - | - |

## CUDA Per-Task Breakdown (Correctness & Speedup vs. PyTorch Eager)

| Task | Level | astra-header-fix | astra | fable | neon | opus-5.5 | reference |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cuda_01_row_softmax` | L1 | PASS (1.25x) | COMPILE_ERR | PASS (1.18x) | PASS (1.25x) | PASS (1.25x) | PASS (0.93x) |
| `cuda_02_fused_rmsnorm_swiglu` | L2 | PASS (3.96x) | PASS (3.93x) | PASS (3.65x) | PASS (4.02x) | PASS (3.98x) | PASS (2.96x) |
| `cuda_03_tiled_gemm_bias_gelu` | L2 | PASS (0.28x) | PASS (0.26x) | PASS (0.27x) | PASS (0.33x) | PASS (0.28x) | PASS (0.08x) |
| `cuda_04_fused_cross_entropy` | L2 | PASS (2.38x) | WRONG | PASS (2.52x) | PASS (2.43x) | PASS (2.56x) | PASS (1.56x) |
| `cuda_05_flash_causal_attention` | L3 | PASS (0.64x) | COMPILE_ERR | PASS (1.13x) | PASS (0.86x) | PASS (0.49x) | PASS (0.06x) |
| `cuda_06_segmented_prefix_sum` | L2 | PASS (4.82x) | PASS (4.82x) | PASS (4.71x) | PASS (4.65x) | PASS (4.68x) | PASS (1.07x) |

## RL Per-Task Breakdown (Tier-1 Math / Tier-3 Mean Return)

| Task | Threshold | astra | fable | neon | opus-5.5 | reference |
|---|---:|---:|---:|---:|---:|---:|
| `rl_01_ppo_gae_cartpole` | `>= 350.0` | PASS (500.0) | PASS (486.2) | PASS (500.0) | PASS (500.0) | PASS (500.0) |
| `rl_02_sac_continuous` | `>= -350.0` | PASS (-202.3) | PASS (-120.5) | PASS (-187.5) | PASS (-119.7) | FAIL (M:fail, R:fail) |
| `rl_03_double_dqn` | `>= 300.0` | PASS (302.9) | PASS (500.0) | FAIL (M:ok, R:282.2) | PASS (498.3) | FAIL (M:ok, R:190.2) |
| `rl_04_td3_continuous` | `>= -350.0` | PASS (-199.1) | PASS (-123.0) | PASS (-122.2) | PASS (-123.1) | PASS (-271.4) |
| `rl_05_grpo_llm_rl` | `>= 0.8` | PASS (1.0) | PASS (1.0) | PASS (1.0) | PASS (1.0) | PASS (1.0) |

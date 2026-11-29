# KernelRL-Bench

[![KernelRL-Bench CI](https://github.com/Browzenator/kernel-rl-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Browzenator/kernel-rl-bench/actions/workflows/ci.yml)

A reproducible, self-contained benchmark harness for comparing frontier LLMs on two unforgiving systems/ML domains:

1. **CUDA Kernel Authoring (6 tasks, Level 1–3):** Custom `__global__` CUDA C++ kernels compiled via `torch.utils.cpp_extension.load_inline`, checked by an AST anti-cheat pass (banning PyTorch op fallbacks), verified for exact FP32 correctness (`allow_tf32=False`) across 5 randomized multi-distribution test cases, and timed with CUDA events + L2 cache flush against PyTorch Eager and `torch.compile`.
2. **Reinforcement Learning Algorithms (5 tasks):** 3-tier grading from scratch in PyTorch/NumPy/Gymnasium — **Tier 1** exact mathematical unit tests (`1e-4` tolerance), **Tier 2** edge-case/gradient smoke tests, and **Tier 3** 3-seed parallel training convergence (`seeds = 0, 1, 2`, `OMP_NUM_THREADS=1`).

All 11 verbatim prompts, all 44 raw model submissions, the `+1-line` diagnostic ablation for GPT-6.2 Astra, the pinned Modal container definition (`nvidia/cuda:12.4.1-devel-ubuntu22.04`, Python `3.11`, PyTorch `2.5.1`, Gymnasium `1.4.0`), and the full JSON evaluation logs are included in this repository.

---

## Results (November 2026 Run — NVIDIA A100-SXM4-40GB & Modal 3-Seed RL)

![KernelRL-Bench Hero Scoreboard](results/charts/chart_1_hero_scoreboard.png)

### Overall 4-Way Scoreboard

| Model | Effort & Environment | Overall | CUDA Pass (A100) | CUDA Median vs Eager | CUDA Geomean vs Eager* | CUDA Geomean vs `torch.compile`* | `fast_1.0` | RL Math | RL Solved (3-seed) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Claude Fable 5.2** | High (`claude.ai` + CPU sandbox) | **11 / 11** | **6 / 6** | 1.85x | 1.58x | 1.36x | **83%** | **5 / 5** | **5 / 5** |
| **Claude Opus 5.5** | High (`claude.ai` + CPU sandbox) | **11 / 11** | **6 / 6** | **1.91x** | 1.42x | 1.23x | 67% | **5 / 5** | **5 / 5** |
| **Gemini 4 Neon** | High (100% blind, zero-tool 1-shot) | **10 / 11** | **6 / 6** | 1.84x | **1.59x** | **1.38x** | 67% | **5 / 5** | 4 / 5 |
| **GPT-6.2 Astra** | Power = High (ChatGPT Work mode) | **8 / 11** | 3 / 6† | *3.93x (3/6)* | *1.71x (3/6)* | *1.07x (3/6)* | 33% | **5 / 5** | **5 / 5** |
| *GPT-6.2 Astra (`+1-line header`†)* | *Diagnostic ablation (`astra-header-fix`)* | *(11 / 11)* | *6 / 6* | *1.81x* | *1.47x* | *1.29x* | *67%* | *5 / 5* | *5 / 5* |

*\*Geometric mean and median speedups are computed over passing kernels only.*
*†Under strict unmodified 1-shot evaluation, GPT-6.2 Astra went 3/6 on CUDA because `cuda_01`, `cuda_04`, and `cuda_05` all hit the exact same `nvcc` compile error: referencing `CUDART_INF_F` / `CUDART_INF` without `#include <math_constants.h>`. In a separate diagnostic ablation (`submissions/astra-header-fix/cuda/`) adding ONLY `#include <math_constants.h>` to those 3 files, all 6 kernels compiled and passed 5/5 correctness checks.*

![KernelRL-Bench Per-Task Breakdown](results/charts/chart_2_per_task_breakdown.png)

### CUDA Per-Task Speedups (NVIDIA A100-SXM4-40GB, vs. PyTorch Eager)

| Task | Level | Claude Fable 5.2 | Claude Opus 5.5 | Gemini 4 Neon (blind) | GPT-6.2 Astra (strict) | GPT-6.2 Astra (`+math_constants.h`†) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cuda_01_row_softmax` | L1 | PASS (`1.18x`) | **PASS (`1.25x`)** | **PASS (`1.25x`)** | FAIL (`nvcc`) | **PASS (`1.25x`)** |
| `cuda_02_fused_rmsnorm_swiglu` | L2 | PASS (`3.65x`) | PASS (`3.98x`) | **PASS (`4.02x`)** | PASS (`3.93x`) | PASS (`3.96x`) |
| `cuda_03_tiled_gemm_bias_gelu` | L2 | PASS (`0.27x`) | PASS (`0.28x`) | **PASS (`0.33x`)** | PASS (`0.26x`) | PASS (`0.28x`) |
| `cuda_04_fused_cross_entropy` | L2 | PASS (`2.52x`) | **PASS (`2.56x`)** | PASS (`2.43x`) | FAIL (`nvcc`) | PASS (`2.38x`) |
| `cuda_05_flash_causal_attention` | L3 | **PASS (`1.13x`)** | PASS (`0.49x`) | PASS (`0.86x`) | FAIL (`nvcc`) | PASS (`0.64x`) |
| `cuda_06_segmented_prefix_sum` | L2 | PASS (`4.71x`) | PASS (`4.68x`) | PASS (`4.65x`) | **PASS (`4.82x`)** | **PASS (`4.82x`)** |

### RL Per-Task Results (Tier-1 Exact Math / Tier-3 3-Seed Mean Return)

| Task | Pass Threshold | Claude Fable 5.2 | Claude Opus 5.5 | Gemini 4 Neon (blind) | GPT-6.2 Astra |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `rl_01_ppo_gae_cartpole` | `>= 350.0` | PASS (`486.2`) | **PASS (`500.0`)** | **PASS (`500.0`)** | **PASS (`500.0`)** |
| `rl_02_sac_continuous` | `>= -350.0` | PASS (`-120.5`) | **PASS (`-119.7`)** | PASS (`-187.5`) | PASS (`-202.3`) |
| `rl_03_double_dqn` | `>= 300.0` | **PASS (`500.0`)** | PASS (`498.3`) | FAIL (`M:ok`, `282.2`) | PASS (`302.9`) |
| `rl_04_td3_continuous` | `>= -350.0` | PASS (`-123.0`) | PASS (`-123.1`) | **PASS (`-122.2`)** | PASS (`-199.1`) |
| `rl_05_grpo_llm_rl` | `>= 0.80` | **PASS (`1.000`)** | PASS (`0.998`) | PASS (`0.996`) | PASS (`0.997`) |
| **RL Total** | — | **5 / 5** | **5 / 5** | **4 / 5** (`5/5` math) | **5 / 5** |

---

## Methodology & Fairness Notes

- **Identical Prompts & Hardware:** Every model received the exact same 11 verbatim prompts (in `prompts/cuda/` and `prompts/rl/`) in fresh chats/sessions. Every CUDA submission was evaluated on identical **Modal NVIDIA A100-SXM4-40GB** containers (`nvidia/cuda:12.4.1-devel-ubuntu22.04`, Python 3.11, PyTorch 2.5.1, Gymnasium 1.4.0).
- **Correctness vs. Timing Precision:** CUDA correctness runs with `allow_tf32=False` so exact IEEE-754 FP32 custom kernels are never penalized against lossy 10-bit TF32 cuBLAS approximations; timing runs with TF32 enabled on the PyTorch Eager and `torch.compile` baselines and flushes the L2 cache between timed iterations.
- **Anti-Cheat Verification:** Static AST checks require at least one `__global__` CUDA kernel compiled via `load_inline` and reject calls to core PyTorch fallback ops (`F.softmax`, `torch.matmul`, `F.scaled_dot_product_attention`, `torch.cumsum`, `F.cross_entropy`, etc.) as well as pre-built RL libraries (`stable_baselines3`, `cleanrl`, `trl`, `ray.rllib`, `tianshou`).
- **Execution Asymmetry (Transparent Disclosure):**
  - **Claude Fable 5.2** and **Claude Opus 5.5** ran via `claude.ai`, which includes an active CPU Python/bash sandbox (no GPU). Both used it to run multi-seed RL sweeps (Fable 5.2 spent ~35 minutes running multi-seed ablations on Double DQN) and syntax/CPU-emulation checks on CUDA.
  - **GPT-6.2 Astra** ran via ChatGPT `Work` mode (`Power = High`, fast mode off).
  - **Gemini 4 Neon** ran **100% blind, zero-tool single-shot** in isolated sessions with no repo access, compiler, or Python execution feedback.

---

## Reproducing These Results

No local NVIDIA GPU is required — you can reproduce every A100 CUDA and 3-seed RL evaluation directly from Windows/macOS/Linux using **Modal** (total cloud GPU cost for all 4 models is only a few dollars):

### 1. Re-run the Saved Submissions on Modal
```bash
pip install modal
modal setup

# Evaluate all saved CUDA submissions on NVIDIA A100-SXM4-40GB
modal run runners/modal_runner.py --model all --suite cuda --gpu A100

# Evaluate all saved RL submissions (parallel 3-seed) on Modal
modal run runners/modal_runner.py --model all --suite rl --gpu L4

# Regenerate the side-by-side leaderboard
python bench.py leaderboard
```

Or run a single model (e.g., `fable`, `opus-5.5`, `neon`, `astra`, or `astra-header-fix`):
```bash
modal run runners/modal_runner.py --model fable --suite cuda --gpu A100
modal run runners/modal_runner.py --model neon --suite rl --gpu L4
```

### 2. Evaluate Your Own Model / Checkpoint
```bash
# Export verbatim prompts & scaffold submission folders
python bench.py export-prompts --models my-model

# Drop generated Python files into submissions/my-model/{cuda,rl}/
# (or import raw markdown replies via `python bench.py import-reply ...`)

# Run on Modal A100 + L4
modal run runners/modal_runner.py --model my-model --suite cuda --gpu A100
modal run runners/modal_runner.py --model my-model --suite rl --gpu L4
python bench.py leaderboard
```

### 3. Local Linux NVIDIA GPU Pod (RunPod / Vast.ai / Local Workstation)
```bash
pip install -r requirements.txt
python bench.py eval-cuda --model all
python bench.py eval-rl --model all
python bench.py leaderboard
```

### 4. Continuous Integration & Preflight Checks (GitHub Actions)
- **Automatic CI (`.github/workflows/ci.yml`):** Runs on every push and pull request on standard CPU runners:
  1. Executes harness unit tests (`tests/test_harness.py`) and bytecode-compiles core modules.
  2. Runs static AST anti-cheat validation, saved JSON/leaderboard integrity checks, and **CUDA header preflight checks** (`benchmark/preflight.py` — catches classic `nvcc` header traps such as using `CUDART_INF_F` without `#include <math_constants.h>` before spending GPU time; archived strict 1-shot runs log warnings while new submissions fail fast).
  3. Runs the **RL Tier-1 exact math + Tier-2 smoke regression suite** on CPU across all 4 saved models (`fable`, `opus-5.5`, `neon`, `astra`).
- **On-Demand Modal GPU Workflow (`.github/workflows/modal-gpu-eval.yml`):** Manually trigger full `A100` / `L4` / `H100` cloud GPU re-evaluations directly from the GitHub Actions tab by setting `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` in repository secrets.

---

## Repository Structure

```text
├── bench.py                        # Zero-dependency CLI (export, import, eval, leaderboard)
├── benchmark/                      # Task definitions, AST anti-cheat, CUDA & RL evaluators
├── prompts/{cuda,rl}/              # Exact 11 verbatim benchmark prompts
├── reference_solutions/{cuda,rl}/  # Reference sanity-check implementations
├── runners/modal_runner.py         # Pinned CUDA 12.4.1 Modal GPU runner (L4 / A100 / H100)
├── submissions/
│   ├── fable/{cuda,rl}/            # Claude Fable 5.2 (High) raw submissions
│   ├── opus-5.5/{cuda,rl}/         # Claude Opus 5.5 (High) raw submissions
│   ├── neon/{cuda,rl}/             # Gemini 4 Neon (High, blind) raw submissions
│   ├── astra/{cuda,rl}/            # GPT-6.2 Astra (Power=High) raw submissions
│   └── astra-header-fix/cuda/      # Diagnostic +1-line #include <math_constants.h> ablation
├── results/                        # Raw A100/RL JSON outputs, leaderboard.md, and charts/
└── tests/test_harness.py           # Local unit tests for harness & anti-cheat
```

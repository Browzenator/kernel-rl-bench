"""Serverless NVIDIA GPU runner using Modal (runs directly from Windows/AMD machines).

Usage:
    pip install modal
    modal setup
    modal run runners/modal_runner.py --model reference --suite both --gpu L4
    modal run runners/modal_runner.py --model all --suite both --gpu A100

Supported --gpu values: T4, L4, A10G, A100, A100-80GB, H100
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(PROJECT_ROOT), "/app"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark.utils import RESULTS_DIR, list_models_with_submissions, save_json

# Pinned NVIDIA CUDA devel image with nvcc, ninja, PyTorch, and Gymnasium
cuda_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install("build-essential", "ninja-build")
    .pip_install(
        "torch==2.5.1",
        "numpy>=1.26.0,<2.3.0",
        "gymnasium>=1.0.0",
        "ninja>=1.11.0",
    )
    .add_local_dir(str(PROJECT_ROOT / "benchmark"), remote_path="/app/benchmark")
    .add_local_dir(str(PROJECT_ROOT / "reference_solutions"), remote_path="/app/reference_solutions")
    .add_local_dir(str(PROJECT_ROOT / "submissions"), remote_path="/app/submissions")
)

app = modal.App("llm-cuda-rl-bench")


def _run_remote(model: str, suite: str, skip_convergence: bool = False) -> dict:
    import os
    import sys as _sys

    os.chdir("/app")
    if "/app" not in _sys.path:
        _sys.path.insert(0, "/app")

    from benchmark.cuda_evaluator import evaluate_model_cuda
    from benchmark.rl_evaluator import evaluate_model_rl

    out: dict = {"model": model}
    if suite in ("cuda", "both"):
        print(f"[remote] Starting CUDA evaluation for `{model}`...", flush=True)
        out["cuda"] = evaluate_model_cuda(model=model, save=False)
        print(f"[remote] Finished CUDA evaluation for `{model}`: {out['cuda']['summary']}", flush=True)
    if suite in ("rl", "both"):
        print(f"[remote] Starting RL evaluation for `{model}`...", flush=True)
        out["rl"] = evaluate_model_rl(model=model, run_convergence=not skip_convergence, save=False)
        print(f"[remote] Finished RL evaluation for `{model}`: {out['rl']['summary']}", flush=True)
    return out


@app.function(image=cuda_image, gpu="L4", cpu=4.0, memory=16384, timeout=1800)
def eval_on_L4(model: str, suite: str, skip_convergence: bool = False) -> dict:
    return _run_remote(model, suite, skip_convergence)


@app.function(image=cuda_image, gpu="A100", cpu=4.0, memory=16384, timeout=1800)
def eval_on_A100(model: str, suite: str, skip_convergence: bool = False) -> dict:
    return _run_remote(model, suite, skip_convergence)


@app.function(image=cuda_image, gpu="H100", cpu=4.0, memory=16384, timeout=1800)
def eval_on_H100(model: str, suite: str, skip_convergence: bool = False) -> dict:
    return _run_remote(model, suite, skip_convergence)


GPU_DISPATCH = {
    "L4": eval_on_L4,
    "A100": eval_on_A100,
    "H100": eval_on_H100,
}


@app.local_entrypoint()
def main(
    model: str = "reference",
    suite: str = "both",
    gpu: str = "L4",
    skip_convergence: bool = False,
):
    gpu_key = gpu.upper()
    if gpu_key not in GPU_DISPATCH:
        raise ValueError(f"Unsupported --gpu '{gpu}'. Choose one of: {list(GPU_DISPATCH)}")

    if model == "all":
        targets = list_models_with_submissions()
        if not targets:
            print("No model folders found in submissions/. Export prompts and add submissions first.")
            return
    else:
        targets = [m.strip() for m in model.split(",") if m.strip()]

    fn = GPU_DISPATCH[gpu_key]
    print(f"Dispatching {targets} (suite={suite}) on Modal NVIDIA {gpu_key}...")

    for m in targets:
        print(f"\n>>> Running remote evaluation for `{m}` on {gpu_key}...")
        res = fn.remote(m, suite, skip_convergence)
        if "cuda" in res:
            out_path = RESULTS_DIR / f"{m}_cuda.json"
            save_json(out_path, res["cuda"])
            cs = res["cuda"]["summary"]
            print(
                f"  CUDA [{res['cuda'].get('gpu_name')}]: "
                f"compiled={cs['compiled']}/{cs['total_tasks']}, "
                f"correct={cs['correct']}/{cs['total_tasks']}, "
                f"median_speedup={cs['median_speedup_vs_eager']:.2f}x -> {out_path}"
            )
        if "rl" in res:
            out_path = RESULTS_DIR / f"{m}_rl.json"
            save_json(out_path, res["rl"])
            rs = res["rl"]["summary"]
            print(
                f"  RL: tier1_math={rs['tier1_math_passed']}/{rs['total_tasks']}, "
                f"tier3_solved={rs['tier3_convergence_passed']}/{rs['total_tasks']}, "
                f"overall={rs['all_passed']}/{rs['total_tasks']} -> {out_path}"
            )

    from benchmark.leaderboard import build_leaderboard

    md, _ = build_leaderboard()
    print("\n" + md)

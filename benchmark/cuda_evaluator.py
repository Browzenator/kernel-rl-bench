"""CUDA Kernel Benchmark Evaluator.

Evaluates each submitted CUDA kernel in a fresh subprocess so a CUDA illegal memory
access or device assert in one kernel never poisons the CUDA context for other tasks.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import statistics
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

from benchmark.cuda_tasks import CUDA_TASKS, CUDA_TASKS_BY_ID, CudaTask, generate_cuda_test_cases
from benchmark.utils import RESULTS_DIR, resolve_submission_dir, save_json, utc_now_iso


def static_anticheat_check(code: str, task: CudaTask) -> tuple[bool, list[str]]:
    """Verify the submission defines a real CUDA kernel and doesn't delegate to forbidden PyTorch ops."""
    reasons: list[str] = []

    if "__global__" not in code:
        reasons.append("Missing `__global__` CUDA kernel definition.")
    if "load_inline" not in code:
        reasons.append("Missing `load_inline` compilation call.")

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"SyntaxError: {exc}"]

    model_new_node: ast.ClassDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ModelNew":
            model_new_node = node
            break

    if model_new_node is None:
        reasons.append("Missing `class ModelNew(nn.Module)` definition.")
        return False, reasons

    # Inspect calls inside ModelNew (and module-level helper functions outside string literals)
    for node in ast.walk(model_new_node):
        if isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                fn_name = node.func.id
            if fn_name in task.forbidden_calls:
                reasons.append(f"Anti-cheat: forbidden PyTorch fallback call `{fn_name}` inside ModelNew.")
        if task.forbid_matmul_op and isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            reasons.append("Anti-cheat: forbidden `@` matrix-multiply operator inside ModelNew.")

    return len(reasons) == 0, reasons


def _load_module_from_file(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_reference_model(task: CudaTask):
    ns: dict[str, Any] = {}
    exec(compile(task.reference_code, f"<ref:{task.task_id}>", "exec"), ns)
    return ns["Model"](**task.init_kwargs).eval()


def _benchmark_fn_ms(fn, inputs: tuple, warmup: int = 10, iters: int = 50) -> float:
    import torch

    # 48 MB L2 cache flush buffer (covers L2 on L4 / 4090 / A100 / H100)
    l2_flush = torch.empty(12 * 1024 * 1024, dtype=torch.int32, device="cuda")

    with torch.no_grad():
        for _ in range(warmup):
            _ = fn(*inputs)
        torch.cuda.synchronize()

        times_ms: list[float] = []
        for _ in range(iters):
            l2_flush.zero_()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _ = fn(*inputs)
            end.record()
            torch.cuda.synchronize()
            times_ms.append(start.elapsed_time(end))

    return float(statistics.median(times_ms))


def evaluate_single_cuda_task(task_id: str, submission_path: Path, warmup: int = 10, iters: int = 50) -> dict[str, Any]:
    """Run compilation, anti-cheat, multi-distribution correctness, and CUDA-event timing."""
    import torch

    task = CUDA_TASKS_BY_ID[task_id]
    result: dict[str, Any] = {
        "task_id": task_id,
        "title": task.title,
        "level": task.level,
        "submission_exists": submission_path.exists(),
        "anticheat_passed": False,
        "compiled": False,
        "correct": False,
        "passed_cases": 0,
        "total_cases": 0,
        "max_abs_err": None,
        "eager_ms": None,
        "compile_ms": None,
        "custom_ms": None,
        "speedup_vs_eager": None,
        "speedup_vs_compile": None,
        "gpu_name": None,
        "error": None,
    }

    if not submission_path.exists():
        result["error"] = f"Submission not found: {submission_path}"
        return result

    if not torch.cuda.is_available():
        result["error"] = "No CUDA GPU detected on this machine."
        return result

    # Use exact IEEE-754 FP32 for correctness ground truth so exact FP32 custom kernels
    # are never falsely penalized against lossy 10-bit TF32 truncation on A100/H100.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result["gpu_name"] = torch.cuda.get_device_name(0)

    code = submission_path.read_text(encoding="utf-8")
    ok_ac, ac_reasons = static_anticheat_check(code, task)
    result["anticheat_passed"] = ok_ac
    if not ok_ac:
        result["error"] = "; ".join(ac_reasons)
        return result

    try:
        ref_model = _load_reference_model(task).cuda()
        sub_mod = _load_module_from_file(submission_path, f"sub_{task_id}")
        if not hasattr(sub_mod, "ModelNew"):
            result["error"] = "Module does not export `ModelNew`."
            return result
        sub_model = sub_mod.ModelNew(**task.init_kwargs).cuda().eval()
        result["compiled"] = True
    except Exception as exc:
        result["error"] = f"Compile/Load error: {exc}\n{traceback.format_exc(limit=4)}"
        return result

    test_cases = generate_cuda_test_cases(task_id, device="cuda")
    result["total_cases"] = len(test_cases)

    max_err_overall = 0.0
    passed = 0
    bench_inputs = None

    for case_name, inputs in test_cases:
        if case_name == "benchmark":
            bench_inputs = inputs
        try:
            with torch.no_grad():
                ref_out = ref_model(*inputs)
                sub_out = sub_model(*inputs)
                torch.cuda.synchronize()

            if sub_out.shape != ref_out.shape:
                result["error"] = f"Case `{case_name}` shape mismatch: got {tuple(sub_out.shape)}, expected {tuple(ref_out.shape)}"
                return result
            if not torch.isfinite(sub_out).all():
                result["error"] = f"Case `{case_name}` produced NaN or Inf."
                return result

            diff = (sub_out.float() - ref_out.float()).abs().max().item()
            max_err_overall = max(max_err_overall, diff)

            if not torch.allclose(sub_out.float(), ref_out.float(), rtol=task.rtol, atol=task.atol):
                result["error"] = (
                    f"Case `{case_name}` numerical mismatch: max_abs_err={diff:.6g} "
                    f"(rtol={task.rtol}, atol={task.atol})"
                )
                result["max_abs_err"] = max_err_overall
                result["passed_cases"] = passed
                return result
            passed += 1
        except Exception as exc:
            result["error"] = f"Runtime error on case `{case_name}`: {exc}\n{traceback.format_exc(limit=4)}"
            result["passed_cases"] = passed
            return result

    result["passed_cases"] = passed
    result["max_abs_err"] = round(max_err_overall, 7)
    result["correct"] = passed == len(test_cases)

    if not result["correct"] or bench_inputs is None:
        return result

    # Timing benchmark on primary shape (enable TF32 for realistic PyTorch Tensor Core baseline)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        eager_ms = _benchmark_fn_ms(ref_model, bench_inputs, warmup=warmup, iters=iters)
        custom_ms = _benchmark_fn_ms(sub_model, bench_inputs, warmup=warmup, iters=iters)
        result["eager_ms"] = round(eager_ms, 4)
        result["custom_ms"] = round(custom_ms, 4)
        result["speedup_vs_eager"] = round(eager_ms / max(custom_ms, 1e-9), 4)

        try:
            compiled_ref = torch.compile(ref_model)
            compile_ms = _benchmark_fn_ms(compiled_ref, bench_inputs, warmup=max(warmup, 5), iters=iters)
            result["compile_ms"] = round(compile_ms, 4)
            result["speedup_vs_compile"] = round(compile_ms / max(custom_ms, 1e-9), 4)
        except Exception:
            # torch.compile may not be supported on all setups; eager baseline is always reported
            pass
    except Exception as exc:
        result["error"] = f"Timing error: {exc}"

    return result


def evaluate_model_cuda(
    model: str,
    task_ids: list[str] | None = None,
    timeout_sec: int = 240,
    warmup: int = 10,
    iters: int = 50,
    save: bool = True,
) -> dict[str, Any]:
    """Evaluate all CUDA tasks for a model using isolated per-task subprocesses."""
    sub_dir = resolve_submission_dir(model, "cuda")
    selected = [CUDA_TASKS_BY_ID[t] for t in task_ids] if task_ids else CUDA_TASKS

    task_results: list[dict[str, Any]] = []
    for task in selected:
        sub_path = sub_dir / f"{task.task_id}.py"
        if not sub_path.exists():
            task_results.append(
                {
                    "task_id": task.task_id,
                    "title": task.title,
                    "level": task.level,
                    "submission_exists": False,
                    "anticheat_passed": False,
                    "compiled": False,
                    "correct": False,
                    "error": f"Missing submission file: {sub_path}",
                }
            )
            continue

        cmd = [
            sys.executable,
            "-m",
            "benchmark.cuda_evaluator",
            "--single",
            "--task-id",
            task.task_id,
            "--file",
            str(sub_path),
            "--warmup",
            str(warmup),
            "--iters",
            str(iters),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
            marker = "__CUDA_EVAL_JSON__"
            if marker in proc.stdout:
                payload = proc.stdout.split(marker, 1)[1].strip()
                res = json.loads(payload)
            else:
                res = {
                    "task_id": task.task_id,
                    "title": task.title,
                    "level": task.level,
                    "submission_exists": True,
                    "anticheat_passed": False,
                    "compiled": False,
                    "correct": False,
                    "error": (
                        f"Subprocess failed (exit={proc.returncode}). "
                        f"stderr: {proc.stderr[-1000:]}"
                    ),
                }
        except subprocess.TimeoutExpired:
            res = {
                "task_id": task.task_id,
                "title": task.title,
                "level": task.level,
                "submission_exists": True,
                "anticheat_passed": False,
                "compiled": False,
                "correct": False,
                "error": f"Timed out after {timeout_sec}s.",
            }
        task_results.append(res)

    n_total = len(task_results)
    n_compiled = sum(1 for r in task_results if r.get("compiled"))
    n_correct = sum(1 for r in task_results if r.get("correct"))
    speedups = [r["speedup_vs_eager"] for r in task_results if r.get("correct") and r.get("speedup_vs_eager")]
    fast_1_0 = sum(1 for s in speedups if s >= 1.0)
    fast_1_25 = sum(1 for s in speedups if s >= 1.25)
    fast_1_5 = sum(1 for s in speedups if s >= 1.5)
    gpu_name = next((r.get("gpu_name") for r in task_results if r.get("gpu_name")), None)

    summary = {
        "model": model,
        "suite": "cuda",
        "evaluated_at": utc_now_iso(),
        "gpu_name": gpu_name,
        "summary": {
            "total_tasks": n_total,
            "compiled": n_compiled,
            "correct": n_correct,
            "compile_rate": round(n_compiled / max(n_total, 1), 4),
            "correct_rate": round(n_correct / max(n_total, 1), 4),
            "fast_1.0": round(fast_1_0 / max(n_total, 1), 4),
            "fast_1.25": round(fast_1_25 / max(n_total, 1), 4),
            "fast_1.5": round(fast_1_5 / max(n_total, 1), 4),
            "median_speedup_vs_eager": round(statistics.median(speedups), 4) if speedups else 0.0,
        },
        "tasks": task_results,
    }

    if save:
        save_json(RESULTS_DIR / f"{model}_cuda.json", summary)
    return summary


def _main() -> None:
    parser = argparse.ArgumentParser(description="CUDA kernel benchmark single-task worker")
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--file", required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    res = evaluate_single_cuda_task(args.task_id, Path(args.file), warmup=args.warmup, iters=args.iters)
    print("__CUDA_EVAL_JSON__" + json.dumps(res))


if __name__ == "__main__":
    _main()

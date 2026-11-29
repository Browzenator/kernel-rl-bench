"""Static preflight & regression checks for KernelRL-Bench CI.

Catches common issues before spending cloud GPU dollars:
1. Python syntax & AST anti-cheat validation across all CUDA submissions.
2. Common CUDA C++ header traps (e.g. `CUDART_INF_F` / `CUDART_INF` used
   without `#include <math_constants.h>`, which fails nvcc at compile time).
3. Saved result JSON integrity & leaderboard rendering verification.
4. Optional CPU-only RL Tier-1 exact math + Tier-2 smoke regression suite
   (`--rl-tier1`, requires CPU PyTorch + Gymnasium).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.cuda_evaluator import static_anticheat_check
from benchmark.cuda_tasks import CUDA_TASKS_BY_ID
from benchmark.leaderboard import build_leaderboard
from benchmark.rl_evaluator import _check_banned_imports
from benchmark.rl_tasks import RL_TASKS_BY_ID
from benchmark.utils import RESULTS_DIR, SUBMISSIONS_DIR

# CUDA symbols that require explicit headers not transitively pulled by torch/extension.h
_CUDA_HEADER_RULES: list[tuple[str, re.Pattern[str], tuple[str, ...]]] = [
    (
        "Uses CUDART_* math constant without `#include <math_constants.h>`",
        re.compile(r"\bCUDART_(?:INF_F|INF|NAN_F|NAN|PI_F|PI|SQRT_HALF_F|ZERO_F|ONE_F)\b"),
        ("math_constants.h",),
    ),
]


def cuda_header_preflight_check(code: str) -> list[str]:
    """Return a list of CUDA C++ header warnings likely to fail `nvcc` compilation."""
    warnings: list[str] = []
    for message, pattern, required_headers in _CUDA_HEADER_RULES:
        if pattern.search(code):
            if not any(
                re.search(rf"#\s*include\s*[<\"].*{re.escape(hdr)}[>\"]", code)
                for hdr in required_headers
            ):
                warnings.append(message)
    return warnings


def run_static_preflight(allow_archived: set[str], strict_headers: bool = False) -> int:
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Check reference CUDA & RL solutions
    ref_cuda_dir = ROOT / "reference_solutions" / "cuda"
    for task_id, task in CUDA_TASKS_BY_ID.items():
        path = ref_cuda_dir / f"{task_id}.py"
        if not path.exists():
            errors.append(f"Missing reference CUDA file: {path}")
            continue
        code = path.read_text(encoding="utf-8")
        ok, reasons = static_anticheat_check(code, task)
        if not ok:
            errors.append(f"reference/{task_id} failed anti-cheat: {reasons}")
        for w in cuda_header_preflight_check(code):
            errors.append(f"reference/{task_id} header error: {w}")

    # 2. Check all model submissions
    if SUBMISSIONS_DIR.exists():
        for model_dir in sorted(p for p in SUBMISSIONS_DIR.iterdir() if p.is_dir()):
            model = model_dir.name
            is_archived = model in allow_archived

            cuda_dir = model_dir / "cuda"
            if cuda_dir.exists():
                for py_file in sorted(cuda_dir.glob("*.py")):
                    task_id = py_file.stem
                    code = py_file.read_text(encoding="utf-8")
                    try:
                        ast.parse(code)
                    except SyntaxError as exc:
                        errors.append(f"{model}/cuda/{task_id}: SyntaxError: {exc}")
                        continue
                    if task_id in CUDA_TASKS_BY_ID:
                        ok, reasons = static_anticheat_check(code, CUDA_TASKS_BY_ID[task_id])
                        if not ok:
                            errors.append(f"{model}/cuda/{task_id} failed anti-cheat: {reasons}")
                    for w in cuda_header_preflight_check(code):
                        msg = f"{model}/cuda/{task_id}: {w}"
                        if strict_headers or not is_archived:
                            errors.append(msg)
                        else:
                            warnings.append(f"[archived raw 1-shot] {msg}")

            rl_dir = model_dir / "rl"
            if rl_dir.exists():
                for py_file in sorted(rl_dir.glob("*.py")):
                    task_id = py_file.stem
                    code = py_file.read_text(encoding="utf-8")
                    try:
                        ast.parse(code)
                    except SyntaxError as exc:
                        errors.append(f"{model}/rl/{task_id}: SyntaxError: {exc}")
                        continue
                    banned = _check_banned_imports(code)
                    if banned:
                        errors.append(f"{model}/rl/{task_id}: banned RL imports {banned}")

    # 3. Verify saved result JSONs & leaderboard builder
    if RESULTS_DIR.exists():
        for res_file in sorted(RESULTS_DIR.glob("*_cuda.json")) + sorted(RESULTS_DIR.glob("*_rl.json")):
            try:
                data = json.loads(res_file.read_text(encoding="utf-8"))
                assert "model" in data and "suite" in data and "tasks" in data
            except Exception as exc:
                errors.append(f"Corrupt result JSON {res_file.name}: {exc}")
        md, board = build_leaderboard(RESULTS_DIR)
        if not md or not board.get("models"):
            errors.append("Leaderboard generation returned empty output.")

    for w in warnings:
        print(f"WARN:  {w}")
    for e in errors:
        print(f"ERROR: {e}")

    if errors:
        print(f"\nPreflight FAILED ({len(errors)} error(s), {len(warnings)} warning(s)).")
        return 1

    print(f"Preflight PASSED (0 errors, {len(warnings)} warning(s)).")
    return 0


def run_rl_tier1_regression(models: list[str]) -> int:
    """Run fast CPU-only Tier-1 exact math + Tier-2 smoke tests across saved RL models."""
    from benchmark.rl_evaluator import evaluate_model_rl

    failed: list[str] = []
    for model in models:
        rl_dir = SUBMISSIONS_DIR / model / "rl"
        if not rl_dir.exists():
            print(f"SKIP: {model} (no submissions/{model}/rl/)")
            continue
        res = evaluate_model_rl(model, run_convergence=False, save=False)
        s = res["summary"]
        print(
            f"[RL Tier-1/2] {model}: "
            f"math={s['tier1_math_passed']}/{s['total_tasks']} "
            f"smoke={s['tier2_smoke_passed']}/{s['total_tasks']}"
        )
        for t in res["tasks"]:
            if not t.get("tier1_math_passed") or not t.get("tier2_smoke_passed"):
                failed.append(
                    f"{model}/{t['task_id']}: math={t.get('tier1_math_passed')} "
                    f"smoke={t.get('tier2_smoke_passed')} err={t.get('math_error') or t.get('smoke_error')}"
                )

    if failed:
        print("\nRL Tier-1/2 regression FAILED:")
        for item in failed:
            print(f"  - {item}")
        return 1

    print("\nALL RL TIER-1 EXACT MATH & TIER-2 SMOKE CHECKS PASSED!")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="KernelRL-Bench static preflight and CI checks.")
    parser.add_argument(
        "--allow-archived",
        nargs="*",
        default=["astra"],
        help="Archived raw 1-shot model folders where header warnings are non-fatal.",
    )
    parser.add_argument(
        "--strict-headers",
        action="store_true",
        help="Treat CUDA header warnings as fatal even on archived models.",
    )
    parser.add_argument(
        "--rl-tier1",
        action="store_true",
        help="Run CPU-only RL Tier-1 exact math + Tier-2 smoke checks across saved models.",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=["fable", "opus-5.5", "neon", "astra"],
        help="Models to verify when --rl-tier1 is enabled.",
    )
    args = parser.parse_args()

    rc = run_static_preflight(set(args.allow_archived), strict_headers=args.strict_headers)
    if rc != 0:
        sys.exit(rc)

    if args.rl_tier1:
        rc = run_rl_tier1_regression(args.models)
        sys.exit(rc)


if __name__ == "__main__":
    main()

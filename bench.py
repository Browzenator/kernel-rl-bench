#!/usr/bin/env python3
"""Zero-dependency CLI for the LLM CUDA & RL Benchmark Suite."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from benchmark.api_collector import collect_from_config
from benchmark.cuda_tasks import CUDA_TASKS, CUDA_TASKS_BY_ID, build_cuda_prompt
from benchmark.leaderboard import build_leaderboard
from benchmark.rl_tasks import RL_TASKS, RL_TASKS_BY_ID, build_rl_prompt
from benchmark.utils import (
    PROMPTS_DIR,
    RUNS_DIR,
    SUBMISSIONS_DIR,
    append_jsonl,
    ensure_dir,
    extract_python_code,
    list_models_with_submissions,
    read_clipboard_text,
    sanitize_model_name,
    utc_now_iso,
)

DEFAULT_MODELS = ["neon", "opus-5.5", "fable", "astra"]


def cmd_export_prompts(args: argparse.Namespace) -> None:
    cuda_prompt_dir = ensure_dir(PROMPTS_DIR / "cuda")
    rl_prompt_dir = ensure_dir(PROMPTS_DIR / "rl")

    for t in CUDA_TASKS:
        (cuda_prompt_dir / f"{t.task_id}.md").write_text(build_cuda_prompt(t), encoding="utf-8")
    for t in RL_TASKS:
        (rl_prompt_dir / f"{t.task_id}.md").write_text(build_rl_prompt(t), encoding="utf-8")

    for m in args.models:
        alias = sanitize_model_name(m)
        ensure_dir(SUBMISSIONS_DIR / alias / "cuda")
        ensure_dir(SUBMISSIONS_DIR / alias / "rl")

    print(f"Exported {len(CUDA_TASKS)} CUDA prompts to {cuda_prompt_dir}")
    print(f"Exported {len(RL_TASKS)} RL prompts to {rl_prompt_dir}")
    print(f"Initialized submission folders in {SUBMISSIONS_DIR} for: {', '.join(args.models)}")


def cmd_import_reply(args: argparse.Namespace) -> None:
    model = sanitize_model_name(args.model)
    task_id = args.task
    if task_id in CUDA_TASKS_BY_ID:
        suite = "cuda"
    elif task_id in RL_TASKS_BY_ID:
        suite = "rl"
    else:
        valid = list(CUDA_TASKS_BY_ID) + list(RL_TASKS_BY_ID)
        raise SystemExit(f"Unknown task `{task_id}`. Valid tasks:\n  " + "\n  ".join(valid))

    if args.clipboard:
        raw_text = read_clipboard_text()
        source = "clipboard"
    elif args.file:
        raw_text = Path(args.file).read_text(encoding="utf-8")
        source = str(args.file)
    else:
        print("Paste the model's full reply below, then press Ctrl+Z + Enter (Windows) or Ctrl+D (Linux/macOS):")
        raw_text = sys.stdin.read()
        source = "stdin"

    code = extract_python_code(raw_text)
    if not code.strip():
        raise SystemExit("Extracted code was empty. Check the input.")

    out_path = SUBMISSIONS_DIR / model / suite / f"{task_id}.py"
    ensure_dir(out_path.parent)
    out_path.write_text(code + "\n", encoding="utf-8")

    # Log timestamp + note so manual web-UI captures still have an audit trail
    append_jsonl(
        RUNS_DIR / "manual_imports.jsonl",
        {
            "timestamp": utc_now_iso(),
            "model": model,
            "suite": suite,
            "task_id": task_id,
            "source": source,
            "note": args.note or "",
            "saved_to": str(out_path),
            "code_chars": len(code),
            "raw_text": raw_text,
        },
    )
    print(f"Saved extracted Python code ({len(code)} chars) -> {out_path}")


def cmd_collect_api(args: argparse.Namespace) -> None:
    suites = ("cuda", "rl") if args.suite == "both" else (args.suite,)
    archive = collect_from_config(Path(args.config), suites=suites, overwrite=args.overwrite)
    print(f"\nArchived raw completions & snapshot metadata -> {archive}")


def cmd_eval_cuda(args: argparse.Namespace) -> None:
    from benchmark.cuda_evaluator import evaluate_model_cuda

    models = list_models_with_submissions() if args.model == "all" else [m.strip() for m in args.model.split(",")]
    task_ids = [t.strip() for t in args.tasks.split(",")] if args.tasks else None
    for m in models:
        print(f"\n=== Evaluating CUDA: {m} ===")
        res = evaluate_model_cuda(m, task_ids=task_ids, warmup=args.warmup, iters=args.iters)
        cs = res["summary"]
        print(
            f"Summary ({res.get('gpu_name') or 'no-gpu'}): "
            f"compiled={cs['compiled']}/{cs['total_tasks']}, "
            f"correct={cs['correct']}/{cs['total_tasks']}, "
            f"median_speedup={cs['median_speedup_vs_eager']:.2f}x, "
            f"fast_1.0={cs['fast_1.0']*100:.0f}%"
        )
        for tr in res["tasks"]:
            status = "PASS" if tr.get("correct") else f"FAIL ({tr.get('error', 'unknown')[:90]})"
            spd = f" [{tr['speedup_vs_eager']:.2f}x]" if tr.get("speedup_vs_eager") else ""
            print(f"  - {tr['task_id']}: {status}{spd}")


def cmd_eval_rl(args: argparse.Namespace) -> None:
    from benchmark.rl_evaluator import evaluate_model_rl

    models = list_models_with_submissions() if args.model == "all" else [m.strip() for m in args.model.split(",")]
    task_ids = [t.strip() for t in args.tasks.split(",")] if args.tasks else None
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    for m in models:
        print(f"\n=== Evaluating RL: {m} ===")
        res = evaluate_model_rl(m, task_ids=task_ids, run_convergence=not args.skip_convergence, seeds=seeds)
        rs = res["summary"]
        print(
            f"Summary: tier1_math={rs['tier1_math_passed']}/{rs['total_tasks']}, "
            f"tier2_smoke={rs['tier2_smoke_passed']}/{rs['total_tasks']}, "
            f"tier3_solved={rs['tier3_convergence_passed']}/{rs['total_tasks']}, "
            f"overall={rs['all_passed']}/{rs['total_tasks']}"
        )
        for tr in res["tasks"]:
            if tr.get("all_passed"):
                print(f"  - {tr['task_id']}: PASS (mean_return={tr.get('mean_return')})")
            else:
                detail = tr.get("error") or tr.get("tier1_errors") or tr.get("tier2_errors") or tr.get("convergence_error") or f"mean_return={tr.get('mean_return')} < {tr.get('threshold')}"
                print(f"  - {tr['task_id']}: FAIL ({str(detail)[:110]})")


def cmd_status(_args: argparse.Namespace) -> None:
    models = list_models_with_submissions()
    if not models:
        print("No models in submissions/ yet. Run `python bench.py export-prompts` first.")
        return
    print(f"{'Model':<16} {'CUDA':<10} {'RL':<10}")
    print("-" * 38)
    for m in models:
        c_cnt = sum(1 for t in CUDA_TASKS if (SUBMISSIONS_DIR / m / "cuda" / f"{t.task_id}.py").exists())
        r_cnt = sum(1 for t in RL_TASKS if (SUBMISSIONS_DIR / m / "rl" / f"{t.task_id}.py").exists())
        print(f"{m:<16} {c_cnt}/{len(CUDA_TASKS):<8} {r_cnt}/{len(RL_TASKS):<8}")


def cmd_leaderboard(_args: argparse.Namespace) -> None:
    md, _ = build_leaderboard()
    print(md)


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM CUDA & RL Benchmark Suite CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export-prompts", help="Export copy-pasteable prompts & initialize submission folders")
    p_exp.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Model aliases to initialize")
    p_exp.set_defaults(func=cmd_export_prompts)

    p_imp = sub.add_parser("import-reply", help="Import a raw web-chat model reply (extracts Python code block)")
    p_imp.add_argument("--model", required=True, help="Model alias (e.g., neon, opus-5.5, fable, astra)")
    p_imp.add_argument("--task", required=True, help="Task ID (e.g., cuda_01_row_softmax or rl_01_ppo_gae_cartpole)")
    p_imp.add_argument("--file", help="Path to text/markdown file containing model reply")
    p_imp.add_argument("--clipboard", action="store_true", help="Read reply directly from clipboard")
    p_imp.add_argument("--note", help="Optional snapshot/UI note (e.g. 'Claude web Opus 5.5 extended thinking')")
    p_imp.set_defaults(func=cmd_import_reply)

    p_api = sub.add_parser("collect-api", help="Collect completions via API and archive metadata")
    p_api.add_argument("--config", required=True, help="Path to models JSON config")
    p_api.add_argument("--suite", choices=("cuda", "rl", "both"), default="both")
    p_api.add_argument("--overwrite", action="store_true")
    p_api.set_defaults(func=cmd_collect_api)

    p_cuda = sub.add_parser("eval-cuda", help="Run CUDA kernel benchmark locally on an NVIDIA GPU")
    p_cuda.add_argument("--model", default="all", help="Model alias, comma-separated list, 'reference', or 'all'")
    p_cuda.add_argument("--tasks", help="Optional comma-separated subset of CUDA task IDs")
    p_cuda.add_argument("--warmup", type=int, default=10)
    p_cuda.add_argument("--iters", type=int, default=50)
    p_cuda.set_defaults(func=cmd_eval_cuda)

    p_rl = sub.add_parser("eval-rl", help="Run 3-tier RL algorithm benchmark")
    p_rl.add_argument("--model", default="all", help="Model alias, comma-separated list, 'reference', or 'all'")
    p_rl.add_argument("--tasks", help="Optional comma-separated subset of RL task IDs")
    p_rl.add_argument("--seeds", default="0,1,2")
    p_rl.add_argument("--skip-convergence", action="store_true", help="Only run Tier-1 math & Tier-2 smoke tests")
    p_rl.set_defaults(func=cmd_eval_rl)

    p_st = sub.add_parser("status", help="Show which submissions exist per model")
    p_st.set_defaults(func=cmd_status)

    p_lb = sub.add_parser("leaderboard", help="Generate side-by-side Markdown & JSON leaderboard")
    p_lb.set_defaults(func=cmd_leaderboard)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

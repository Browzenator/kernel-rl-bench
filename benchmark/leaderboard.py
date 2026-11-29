"""Aggregate CUDA and RL result JSONs into a clean side-by-side leaderboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from benchmark.cuda_tasks import CUDA_TASKS
from benchmark.rl_tasks import RL_TASKS
from benchmark.utils import RESULTS_DIR, ensure_dir, load_json, save_json, utc_now_iso


def build_leaderboard(results_dir: Path = RESULTS_DIR) -> tuple[str, dict[str, Any]]:
    """Scan results/*_{cuda,rl}.json and produce a Markdown report + structured JSON."""
    ensure_dir(results_dir)
    cuda_files = sorted(results_dir.glob("*_cuda.json"))
    rl_files = sorted(results_dir.glob("*_rl.json"))

    models: dict[str, dict[str, Any]] = {}
    for f in cuda_files:
        data = load_json(f)
        models.setdefault(data["model"], {})["cuda"] = data
    for f in rl_files:
        data = load_json(f)
        models.setdefault(data["model"], {})["rl"] = data

    lines: list[str] = [
        "# LLM CUDA & RL Benchmark Leaderboard",
        f"_Generated: {utc_now_iso()}_",
        "",
    ]

    if not models:
        lines.append("No result files found in `results/` yet. Run `eval-cuda`, `eval-rl`, or `modal run runners/modal_runner.py` first.")
        md = "\n".join(lines) + "\n"
        return md, {"generated_at": utc_now_iso(), "models": {}}

    # Summary Table
    lines.extend(
        [
            "## Overall Summary",
            "",
            "| Model | GPU | CUDA Compiled | CUDA Correct | CUDA Median Speedup | fast_1.0 | fast_1.25 | RL Tier-1 Math | RL Tier-3 Solved | RL Overall |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    def _sort_key(item: tuple[str, dict[str, Any]]):
        _, d = item
        c = d.get("cuda", {}).get("summary", {})
        r = d.get("rl", {}).get("summary", {})
        return (
            -(c.get("correct_rate", 0.0) + r.get("overall_pass_rate", 0.0)),
            -c.get("median_speedup_vs_eager", 0.0),
        )

    for model_name, d in sorted(models.items(), key=_sort_key):
        cuda_d = d.get("cuda")
        rl_d = d.get("rl")
        gpu = cuda_d.get("gpu_name") if cuda_d else "-"

        if cuda_d:
            cs = cuda_d["summary"]
            c_comp = f"{cs['compiled']}/{cs['total_tasks']}"
            c_corr = f"{cs['correct']}/{cs['total_tasks']}"
            c_spd = f"{cs['median_speedup_vs_eager']:.2f}x"
            c_f10 = f"{cs['fast_1.0']*100:.0f}%"
            c_f125 = f"{cs['fast_1.25']*100:.0f}%"
        else:
            c_comp = c_corr = c_spd = c_f10 = c_f125 = "-"

        if rl_d:
            rs = rl_d["summary"]
            r_math = f"{rs['tier1_math_passed']}/{rs['total_tasks']}"
            r_sol = (
                f"{rs['tier3_convergence_passed']}/{rs['total_tasks']}"
                if rs.get("tier3_convergence_passed") is not None
                else "skipped"
            )
            r_all = f"{rs['all_passed']}/{rs['total_tasks']}"
        else:
            r_math = r_sol = r_all = "-"

        lines.append(
            f"| **{model_name}** | {gpu or '-'} | {c_comp} | {c_corr} | {c_spd} | {c_f10} | {c_f125} | {r_math} | {r_sol} | {r_all} |"
        )

    # Per-task CUDA Matrix
    cuda_models = [m for m, d in models.items() if "cuda" in d]
    if cuda_models:
        lines.extend(["", "## CUDA Per-Task Breakdown (Correctness & Speedup vs. PyTorch Eager)", ""])
        header = "| Task | Level | " + " | ".join(cuda_models) + " |"
        sep = "|---|---:|" + "|".join("---:" for _ in cuda_models) + "|"
        lines.extend([header, sep])
        for task in CUDA_TASKS:
            cells = []
            for m in cuda_models:
                tmap = {t["task_id"]: t for t in models[m]["cuda"]["tasks"]}
                tr = tmap.get(task.task_id)
                if not tr or not tr.get("submission_exists"):
                    cells.append("missing")
                elif tr.get("correct"):
                    spd = tr.get("speedup_vs_eager")
                    cells.append(f"PASS ({spd:.2f}x)" if spd else "PASS")
                elif tr.get("compiled"):
                    cells.append("WRONG")
                elif tr.get("anticheat_passed"):
                    cells.append("COMPILE_ERR")
                else:
                    cells.append("REJECTED")
            lines.append(f"| `{task.task_id}` | L{task.level} | " + " | ".join(cells) + " |")

    # Per-task RL Matrix
    rl_models = [m for m, d in models.items() if "rl" in d]
    if rl_models:
        lines.extend(["", "## RL Per-Task Breakdown (Tier-1 Math / Tier-3 Mean Return)", ""])
        header = "| Task | Threshold | " + " | ".join(rl_models) + " |"
        sep = "|---|---:|" + "|".join("---:" for _ in rl_models) + "|"
        lines.extend([header, sep])
        for task in RL_TASKS:
            cells = []
            for m in rl_models:
                tmap = {t["task_id"]: t for t in models[m]["rl"]["tasks"]}
                tr = tmap.get(task.task_id)
                if not tr or not tr.get("submission_exists"):
                    cells.append("missing")
                elif tr.get("all_passed"):
                    ret = tr.get("mean_return")
                    cells.append(f"PASS ({ret:.1f})" if ret is not None else "PASS")
                else:
                    m_ok = "M:ok" if tr.get("tier1_math_passed") else "M:fail"
                    ret = tr.get("mean_return")
                    r_txt = f"R:{ret:.1f}" if ret is not None else "R:fail"
                    cells.append(f"FAIL ({m_ok}, {r_txt})")
            lines.append(f"| `{task.task_id}` | `>= {task.convergence_threshold}` | " + " | ".join(cells) + " |")

    md = "\n".join(lines) + "\n"
    payload = {"generated_at": utc_now_iso(), "models": models}

    (results_dir / "leaderboard.md").write_text(md, encoding="utf-8")
    save_json(results_dir / "leaderboard.json", payload)
    return md, payload

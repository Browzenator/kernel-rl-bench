"""Zero-dependency unit tests for the benchmark harness (runs on any Python 3.10+)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.cuda_evaluator import static_anticheat_check
from benchmark.cuda_tasks import CUDA_TASKS
from benchmark.leaderboard import build_leaderboard
from benchmark.preflight import cuda_header_preflight_check
from benchmark.rl_tasks import RL_TASKS
from benchmark.utils import extract_python_code, save_json


def test_reference_cuda_anticheat() -> None:
    for task in CUDA_TASKS:
        path = ROOT / "reference_solutions" / "cuda" / f"{task.task_id}.py"
        assert path.exists(), f"Missing reference CUDA file: {path}"
        ok, reasons = static_anticheat_check(path.read_text(encoding="utf-8"), task)
        assert ok, f"Reference {task.task_id} failed anti-cheat: {reasons}"


def test_anticheat_rejects_fallbacks() -> None:
    cheat_softmax = (
        "import torch, torch.nn as nn, torch.nn.functional as F\n"
        "from torch.utils.cpp_extension import load_inline\n"
        "_src = '__global__ void dummy() {}'\n"
        "class ModelNew(nn.Module):\n"
        "    def forward(self, x):\n"
        "        return F.softmax(x, dim=-1)\n"
    )
    ok, reasons = static_anticheat_check(cheat_softmax, CUDA_TASKS[0])
    assert not ok and any("softmax" in r for r in reasons), f"Expected rejection, got: {ok}, {reasons}"

    cheat_matmul = (
        "import torch, torch.nn as nn\n"
        "from torch.utils.cpp_extension import load_inline\n"
        "_src = '__global__ void dummy() {}'\n"
        "class ModelNew(nn.Module):\n"
        "    def forward(self, a, b, bias):\n"
        "        return a @ b + bias\n"
    )
    ok2, reasons2 = static_anticheat_check(cheat_matmul, CUDA_TASKS[2])
    assert not ok2 and any("@" in r for r in reasons2), f"Expected @ rejection, got: {ok2}, {reasons2}"


def test_reference_rl_files_exist() -> None:
    for task in RL_TASKS:
        path = ROOT / "reference_solutions" / "rl" / f"{task.task_id}.py"
        assert path.exists(), f"Missing reference RL file: {path}"
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_markdown_extractor() -> None:
    raw = "Sure! Here is an explanation.\n```python\nprint('short')\n```\nAnd the full file:\n```python\nclass ModelNew:\n    pass\n```\n"
    assert extract_python_code(raw) == "class ModelNew:\n    pass"


def test_leaderboard_rendering() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        save_json(
            tmp_dir / "neon_cuda.json",
            {
                "model": "neon",
                "suite": "cuda",
                "gpu_name": "NVIDIA A100-SXM4-40GB",
                "summary": {
                    "total_tasks": 6,
                    "compiled": 6,
                    "correct": 5,
                    "compile_rate": 1.0,
                    "correct_rate": 0.8333,
                    "fast_1.0": 0.6667,
                    "fast_1.25": 0.5,
                    "fast_1.5": 0.3333,
                    "median_speedup_vs_eager": 1.42,
                },
                "tasks": [
                    {"task_id": t.task_id, "submission_exists": True, "anticheat_passed": True, "compiled": True, "correct": True, "speedup_vs_eager": 1.42}
                    for t in CUDA_TASKS
                ],
            },
        )
        md, _ = build_leaderboard(tmp_dir)
        assert "| **neon** |" in md
        assert "1.42x" in md


def test_cuda_header_preflight() -> None:
    missing_hdr = "#include <cuda_runtime.h>\n__global__ void k() { float m = -CUDART_INF_F; }\n"
    warns = cuda_header_preflight_check(missing_hdr)
    assert len(warns) == 1 and "math_constants.h" in warns[0], f"Expected header warning, got: {warns}"

    fixed_hdr = "#include <cuda_runtime.h>\n#include <math_constants.h>\n__global__ void k() { float m = -CUDART_INF_F; }\n"
    assert cuda_header_preflight_check(fixed_hdr) == []


if __name__ == "__main__":
    test_reference_cuda_anticheat()
    test_anticheat_rejects_fallbacks()
    test_reference_rl_files_exist()
    test_markdown_extractor()
    test_leaderboard_rendering()
    test_cuda_header_preflight()
    print("ALL HARNESS SELF-TESTS PASSED!")

"""Shared utilities for code extraction, metadata logging, and path management."""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"
RESULTS_DIR = PROJECT_ROOT / "results"
REFERENCE_DIR = PROJECT_ROOT / "reference_solutions"
RUNS_DIR = PROJECT_ROOT / "runs"


def utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def extract_python_code(raw_text: str) -> str:
    """Extract the best Python code block from an LLM markdown response.

    If no fenced code block is present, returns the stripped text as-is.
    When multiple fenced blocks exist, prefers the longest ```python / ```py block,
    falling back to the longest generic fenced block.
    """
    text = raw_text.strip()
    if not text:
        return ""

    # Match ```lang\n...\n```
    pattern = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
    matches = pattern.findall(text)
    if not matches:
        return text

    python_blocks = [
        body.strip()
        for lang, body in matches
        if lang.lower() in ("python", "py", "python3")
    ]
    if python_blocks:
        return max(python_blocks, key=len)

    generic_blocks = [body.strip() for _, body in matches if body.strip()]
    if generic_blocks:
        return max(generic_blocks, key=len)

    return text


def read_clipboard_text() -> str:
    """Read plain text from the OS clipboard (Windows / macOS / Linux)."""
    if sys.platform == "win32":
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw"],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout
    if sys.platform == "darwin":
        proc = subprocess.run(["pbpaste"], capture_output=True, text=True, check=True)
        return proc.stdout
    for cmd in (["xclip", "-selection", "clipboard", "-o"], ["xsel", "--clipboard", "--output"]):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return proc.stdout
        except FileNotFoundError:
            continue
    raise RuntimeError("No clipboard utility found. Save the reply to a file and pass --file instead.")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_submission_dir(model: str, suite: str) -> Path:
    """Return directory containing submissions for (model, suite)."""
    if model == "reference":
        return REFERENCE_DIR / suite
    return SUBMISSIONS_DIR / model / suite


def list_models_with_submissions() -> list[str]:
    """Return sorted list of model directories inside submissions/."""
    if not SUBMISSIONS_DIR.exists():
        return []
    return sorted(
        d.name for d in SUBMISSIONS_DIR.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )


def sanitize_model_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip()).strip("-")

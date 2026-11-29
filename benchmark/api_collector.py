"""Zero-dependency API collector for freezing model generations + snapshot metadata.

Supports:
  - anthropic (ANTHROPIC_API_KEY)
  - openai (OPENAI_API_KEY)
  - gemini (GEMINI_API_KEY)
  - openrouter (OPENROUTER_API_KEY)
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from benchmark.cuda_tasks import CUDA_TASKS, build_cuda_prompt
from benchmark.rl_tasks import RL_TASKS, build_rl_prompt
from benchmark.utils import (
    RUNS_DIR,
    SUBMISSIONS_DIR,
    append_jsonl,
    ensure_dir,
    extract_python_code,
    sanitize_model_name,
    utc_now_iso,
)


def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int = 300) -> tuple[dict[str, Any], dict[str, str]]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            data = json.loads(resp.read().decode("utf-8"))
            return data, resp_headers
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_body[:800]}") from exc


def query_model(model_cfg: dict[str, Any], prompt: str) -> dict[str, Any]:
    """Query a single model provider and return text + exact snapshot metadata."""
    provider = model_cfg["provider"].lower()
    model_id = model_cfg["model_id"]
    temperature = model_cfg.get("temperature", 0.0)
    max_tokens = model_cfg.get("max_tokens", 8192)
    extra = model_cfg.get("extra_body", {})

    t0 = time.perf_counter()

    if provider == "anthropic":
        api_key = os.environ.get(model_cfg.get("api_key_env", "ANTHROPIC_API_KEY"), "")
        if not api_key:
            raise RuntimeError("Missing ANTHROPIC_API_KEY environment variable.")
        url = model_cfg.get("base_url", "https://api.anthropic.com/v1/messages")
        headers = {
            "content-type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        payload = {
            "model": model_id,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
            **extra,
        }
        data, resp_headers = _post_json(url, headers, payload)
        text_parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        return {
            "raw_text": "\n".join(text_parts),
            "resolved_model": data.get("model", model_id),
            "request_id": resp_headers.get("request-id") or data.get("id"),
            "usage": data.get("usage", {}),
            "latency_sec": round(time.perf_counter() - t0, 3),
        }

    if provider in ("openai", "openrouter"):
        default_env = "OPENAI_API_KEY" if provider == "openai" else "OPENROUTER_API_KEY"
        default_url = (
            "https://api.openai.com/v1/chat/completions"
            if provider == "openai"
            else "https://openrouter.ai/api/v1/chat/completions"
        )
        api_key = os.environ.get(model_cfg.get("api_key_env", default_env), "")
        if not api_key:
            raise RuntimeError(f"Missing {default_env} environment variable.")
        url = model_cfg.get("base_url", default_url)
        headers = {
            "content-type": "application/json",
            "authorization": f"Bearer {api_key}",
        }
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            **extra,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            key = "max_completion_tokens" if provider == "openai" else "max_tokens"
            payload[key] = max_tokens
        data, resp_headers = _post_json(url, headers, payload)
        choice = data["choices"][0]["message"]
        return {
            "raw_text": choice.get("content", "") or "",
            "resolved_model": data.get("model", model_id),
            "system_fingerprint": data.get("system_fingerprint"),
            "request_id": resp_headers.get("x-request-id") or data.get("id"),
            "usage": data.get("usage", {}),
            "latency_sec": round(time.perf_counter() - t0, 3),
        }

    if provider == "gemini":
        api_key = os.environ.get(model_cfg.get("api_key_env", "GEMINI_API_KEY"), "")
        if not api_key:
            raise RuntimeError("Missing GEMINI_API_KEY environment variable.")
        base = model_cfg.get("base_url", "https://generativelanguage.googleapis.com/v1beta")
        url = f"{base}/models/{model_id}:generateContent?key={api_key}"
        headers = {"content-type": "application/json"}
        gen_cfg: dict[str, Any] = {"maxOutputTokens": max_tokens}
        if temperature is not None:
            gen_cfg["temperature"] = temperature
        gen_cfg.update(extra.get("generationConfig", {}))
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        data, _ = _post_json(url, headers, payload)
        parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text_parts = [p.get("text", "") for p in parts if "text" in p and not p.get("thought")]
        return {
            "raw_text": "\n".join(text_parts),
            "resolved_model": data.get("modelVersion", model_id),
            "request_id": data.get("responseId"),
            "usage": data.get("usageMetadata", {}),
            "latency_sec": round(time.perf_counter() - t0, 3),
        }

    raise ValueError(f"Unsupported provider: {provider}")


def collect_from_config(
    config_path: Path,
    suites: tuple[str, ...] = ("cuda", "rl"),
    overwrite: bool = False,
) -> Path:
    """Query every enabled model in config_path and save extracted submissions + raw JSONL archive."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    models: list[dict[str, Any]] = cfg.get("models", [])
    run_id = utc_now_iso().replace(":", "-").split(".")[0] + "Z"
    archive_path = RUNS_DIR / run_id / "completions.jsonl"

    tasks: list[tuple[str, str, str]] = []
    if "cuda" in suites:
        for t in CUDA_TASKS:
            tasks.append(("cuda", t.task_id, build_cuda_prompt(t)))
    if "rl" in suites:
        for t in RL_TASKS:
            tasks.append(("rl", t.task_id, build_rl_prompt(t)))

    for m in models:
        if not m.get("enabled", True):
            continue
        alias = sanitize_model_name(m["name"])
        print(f"\n=== Collecting: {alias} ({m['provider']}:{m['model_id']}) ===")
        for suite, task_id, prompt in tasks:
            out_py = SUBMISSIONS_DIR / alias / suite / f"{task_id}.py"
            if out_py.exists() and not overwrite:
                print(f"  [skip] {suite}/{task_id} already exists (use --overwrite to re-run)")
                continue

            print(f"  [run ] {suite}/{task_id} ...", end="", flush=True)
            try:
                resp = query_model(m, prompt)
                code = extract_python_code(resp["raw_text"])
                ensure_dir(out_py.parent)
                out_py.write_text(code + "\n", encoding="utf-8")
                record = {
                    "timestamp": utc_now_iso(),
                    "model_alias": alias,
                    "provider": m["provider"],
                    "requested_model": m["model_id"],
                    "resolved_model": resp.get("resolved_model"),
                    "system_fingerprint": resp.get("system_fingerprint"),
                    "request_id": resp.get("request_id"),
                    "suite": suite,
                    "task_id": task_id,
                    "latency_sec": resp.get("latency_sec"),
                    "usage": resp.get("usage"),
                    "raw_text": resp["raw_text"],
                    "extracted_code_chars": len(code),
                    "error": None,
                }
                append_jsonl(archive_path, record)
                print(f" ok ({resp['latency_sec']}s, resolved={resp.get('resolved_model')})")
            except Exception as exc:
                append_jsonl(
                    archive_path,
                    {
                        "timestamp": utc_now_iso(),
                        "model_alias": alias,
                        "provider": m["provider"],
                        "requested_model": m["model_id"],
                        "suite": suite,
                        "task_id": task_id,
                        "error": str(exc),
                    },
                )
                print(f" FAILED: {exc}")

    return archive_path

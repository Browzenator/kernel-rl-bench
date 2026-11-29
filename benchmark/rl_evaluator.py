"""3-Tier Reinforcement Learning Algorithm Evaluator.

Tier 1: Exact mathematical unit tests (catches silent RL bugs like missing tanh Jacobian,
        wrong GAE terminated/truncated bootstrapping, wrong GRPO KL/masking).
Tier 2: Edge-case, shape, gradient-flow, and numerical stability smoke tests.
Tier 3: Multi-seed training convergence tests on Gymnasium / synthetic sequence RL.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

from benchmark.rl_tasks import RL_TASKS, RL_TASKS_BY_ID
from benchmark.utils import RESULTS_DIR, resolve_submission_dir, save_json, utc_now_iso

BANNED_RL_LIBS = ("stable_baselines3", "cleanrl", "tianshou", "ray.rllib", "trl")


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check_banned_imports(code: str) -> list[str]:
    found = []
    for lib in BANNED_RL_LIBS:
        if f"import {lib}" in code or f"from {lib}" in code:
            found.append(lib)
    return found


# ---------------------------------------------------------------------------
# Reference math functions for Tier 1 exactness checks
# ---------------------------------------------------------------------------

def _ref_compute_gae(rewards, values, next_values, terminated, truncated, gamma=0.99, gae_lambda=0.95):
    import torch

    T = rewards.shape[0]
    term = terminated.float()
    trunc = truncated.float()
    done = torch.clamp(term + trunc, 0.0, 1.0)
    adv = torch.zeros_like(rewards, dtype=torch.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * next_values[t] * (1.0 - term[t]) - values[t]
        last_gae = delta + gamma * gae_lambda * (1.0 - done[t]) * last_gae
        adv[t] = last_gae
    return adv, adv + values


def _ref_ppo_clip_loss(new_lp, old_lp, adv, clip_eps=0.2):
    import torch

    ratio = torch.exp(new_lp - old_lp)
    s1 = ratio * adv
    s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    return -torch.min(s1, s2).mean()


def _ref_squashed_gaussian(mean, log_std, action_scale=1.0, action_bias=0.0, eps=1e-6, noise=None):
    import torch

    std = torch.exp(log_std)
    if noise is None:
        noise = torch.randn_like(mean)
    u = mean + std * noise
    y = torch.tanh(u)
    action = y * action_scale + action_bias
    dist = torch.distributions.Normal(mean, std)
    lp = (dist.log_prob(u) - torch.log(action_scale * (1.0 - y.pow(2)) + eps)).sum(dim=-1)
    return action, lp


def _ref_sac_critic_target(rewards, terminated, q1, q2, next_lp, alpha, gamma=0.99):
    import torch

    return rewards + gamma * (1.0 - terminated) * (torch.min(q1, q2) - alpha * next_lp)


def _ref_double_dqn_targets(rewards, terminated, next_q_online, next_q_target, gamma=0.99):
    best_a = next_q_online.argmax(dim=-1, keepdim=True)
    next_q = next_q_target.gather(dim=-1, index=best_a).squeeze(-1)
    return rewards + gamma * (1.0 - terminated) * next_q


def _ref_td3_target_actions(next_actions, noise_std=0.2, noise_clip=0.5, action_low=-1.0, action_high=1.0, noise=None):
    import torch

    if noise is None:
        noise = torch.randn_like(next_actions) * noise_std
    clipped = torch.clamp(noise, -noise_clip, noise_clip)
    return torch.clamp(next_actions + clipped, action_low, action_high)


def _ref_td3_critic_targets(rewards, terminated, q1, q2, gamma=0.99):
    import torch

    return rewards + gamma * (1.0 - terminated) * torch.min(q1, q2)


def _ref_group_advantages(rewards, eps=1e-8):
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, unbiased=False, keepdim=True)
    return (rewards - mean) / (std + eps)


def _ref_grpo_loss(new_lp, old_lp, ref_lp, adv, mask, clip_eps=0.2, beta=0.04):
    import torch

    ratio = torch.exp(new_lp - old_lp)
    a = adv.unsqueeze(-1)
    surr = torch.min(ratio * a, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * a)
    diff = ref_lp - new_lp
    kl = torch.exp(diff) - diff - 1.0
    per_tok = -(surr - beta * kl)
    return (per_tok * mask).sum() / mask.sum().clamp_min(1.0)


# ---------------------------------------------------------------------------
# Per-task 3-tier evaluators
# ---------------------------------------------------------------------------

def _eval_ppo(mod, run_convergence: bool, seeds: tuple[int, ...]) -> dict[str, Any]:
    import torch

    tier1_notes: list[str] = []
    tier2_notes: list[str] = []

    # Tier 1: GAE with BOTH terminated and truncated boundaries + PPO clip loss
    rewards = torch.tensor([1.0, 0.5, -0.2, 2.0, 1.0, 0.3], dtype=torch.float32)
    values = torch.tensor([0.8, 0.9, 0.4, 1.2, 0.7, 0.5], dtype=torch.float32)
    next_values = torch.tensor([0.9, 0.4, 1.5, 0.7, 0.5, 0.6], dtype=torch.float32)
    terminated = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    truncated = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32)

    ref_adv, ref_ret = _ref_compute_gae(rewards, values, next_values, terminated, truncated, 0.99, 0.95)
    got_adv, got_ret = mod.compute_gae(rewards, values, next_values, terminated, truncated, gamma=0.99, gae_lambda=0.95)
    if not (torch.allclose(got_adv.float(), ref_adv, atol=1e-4, rtol=1e-4) and torch.allclose(got_ret.float(), ref_ret, atol=1e-4, rtol=1e-4)):
        tier1_notes.append(f"compute_gae mismatch (terminated vs truncated handling). max_err={(got_adv.float() - ref_adv).abs().max().item():.5g}")

    new_lp = torch.tensor([-0.5, -1.2, -0.1, -2.0], requires_grad=True)
    old_lp = torch.tensor([-0.7, -0.8, -0.5, -1.9])
    adv = torch.tensor([1.5, -0.8, 2.0, -1.2])
    ref_loss = _ref_ppo_clip_loss(new_lp.detach(), old_lp, adv, clip_eps=0.2)
    got_loss = mod.ppo_clip_loss(new_lp, old_lp, adv, clip_eps=0.2)
    if not torch.allclose(got_loss.float(), ref_loss, atol=1e-4, rtol=1e-4):
        tier1_notes.append(f"ppo_clip_loss mismatch: got {got_loss.item():.5f}, expected {ref_loss.item():.5f}")

    # Tier 2: Gradient flow & bool mask handling
    got_loss.backward()
    if new_lp.grad is None or not torch.isfinite(new_lp.grad).all():
        tier2_notes.append("ppo_clip_loss gradient missing or non-finite.")
    try:
        a_bool, _ = mod.compute_gae(rewards, values, next_values, terminated.bool(), truncated.bool())
        if not torch.allclose(a_bool.float(), ref_adv, atol=1e-4):
            tier2_notes.append("compute_gae failed on bool terminated/truncated tensors.")
    except Exception as exc:
        tier2_notes.append(f"compute_gae crashed on bool masks: {exc}")

    # Tier 3: Convergence
    scores: list[float] = []
    conv_err = None
    if run_convergence:
        try:
            for s in seeds:
                scores.append(float(mod.train_cartpole(seed=s, max_steps=30000)))
        except Exception as exc:
            conv_err = f"{exc}\n{traceback.format_exc(limit=3)}"

    return _pack_rl_result(tier1_notes, tier2_notes, scores, 350.0, run_convergence, conv_err)


def _eval_sac(mod, run_convergence: bool, seeds: tuple[int, ...]) -> dict[str, Any]:
    import torch

    tier1_notes: list[str] = []
    tier2_notes: list[str] = []

    mean = torch.tensor([[0.3, -0.7], [1.2, 0.1]], dtype=torch.float32, requires_grad=True)
    log_std = torch.tensor([[-0.5, -0.2], [-1.0, 0.2]], dtype=torch.float32, requires_grad=True)
    noise = torch.tensor([[0.4, -0.9], [1.5, -0.3]], dtype=torch.float32)

    ref_a, ref_lp = _ref_squashed_gaussian(mean.detach(), log_std.detach(), action_scale=2.0, action_bias=-0.5, eps=1e-6, noise=noise)
    got_a, got_lp = mod.squashed_gaussian_sample_and_log_prob(mean, log_std, action_scale=2.0, action_bias=-0.5, eps=1e-6, noise=noise)

    if not torch.allclose(got_a.float(), ref_a, atol=1e-4, rtol=1e-4):
        tier1_notes.append(f"squashed action mismatch: max_err={(got_a.float() - ref_a).abs().max().item():.5g}")
    if not torch.allclose(got_lp.float(), ref_lp, atol=1e-3, rtol=1e-3):
        tier1_notes.append(f"squashed log_prob Jacobian mismatch: max_err={(got_lp.float() - ref_lp).abs().max().item():.5g}")

    # Critic target check
    r = torch.tensor([1.0, -2.0, 0.5])
    term = torch.tensor([0.0, 1.0, 0.0])
    q1 = torch.tensor([3.0, 4.0, -1.0])
    q2 = torch.tensor([2.5, 5.0, -0.5])
    nlp = torch.tensor([-0.8, -1.2, 0.3])
    ref_y = _ref_sac_critic_target(r, term, q1, q2, nlp, alpha=0.2, gamma=0.99)
    got_y = mod.sac_critic_target(r, term, q1, q2, nlp, alpha=0.2, gamma=0.99)
    if not torch.allclose(got_y.float(), ref_y, atol=1e-4, rtol=1e-4):
        tier1_notes.append(f"sac_critic_target mismatch: max_err={(got_y.float() - ref_y).abs().max().item():.5g}")

    # Tier 2: Reparameterization gradients & extreme saturation stability
    (got_a.sum() + got_lp.sum()).backward()
    if mean.grad is None or log_std.grad is None or not torch.isfinite(mean.grad).all():
        tier2_notes.append("Reparameterization gradient through squashed Gaussian failed.")
    extreme_m = torch.tensor([[15.0, -15.0]])
    extreme_ls = torch.tensor([[0.0, 0.0]])
    ea, elp = mod.squashed_gaussian_sample_and_log_prob(extreme_m, extreme_ls, action_scale=2.0, noise=torch.zeros(1, 2))
    if not (torch.isfinite(ea).all() and torch.isfinite(elp).all()):
        tier2_notes.append("Non-finite output under saturated tanh inputs.")

    scores: list[float] = []
    conv_err = None
    if run_convergence:
        try:
            for s in seeds:
                scores.append(float(mod.train_pendulum(seed=s, max_steps=12000)))
        except Exception as exc:
            conv_err = f"{exc}\n{traceback.format_exc(limit=3)}"

    return _pack_rl_result(tier1_notes, tier2_notes, scores, -350.0, run_convergence, conv_err)


def _eval_ddqn(mod, run_convergence: bool, seeds: tuple[int, ...]) -> dict[str, Any]:
    import numpy as np
    import torch

    tier1_notes: list[str] = []
    tier2_notes: list[str] = []

    r = torch.tensor([1.0, 0.0, -1.0])
    term = torch.tensor([0.0, 1.0, 0.0])
    # Deliberately make argmax(online) != argmax(target) to catch vanilla DQN bug!
    q_online = torch.tensor([[1.0, 5.0, 2.0], [3.0, 1.0, 0.0], [0.5, 0.2, 4.0]])
    q_target = torch.tensor([[9.0, 2.0, 8.0], [7.0, 6.0, 5.0], [10.0, 9.0, 1.5]])
    ref_y = _ref_double_dqn_targets(r, term, q_online, q_target, gamma=0.99)
    got_y = mod.double_dqn_targets(r, term, q_online, q_target, gamma=0.99)
    if not torch.allclose(got_y.float(), ref_y, atol=1e-4, rtol=1e-4):
        tier1_notes.append(f"double_dqn_targets mismatch (likely vanilla DQN max instead of online argmax): max_err={(got_y.float() - ref_y).abs().max().item():.5g}")

    # Tier 2: ReplayBuffer wrap-around & shapes
    try:
        buf = mod.ReplayBuffer(capacity=5, obs_dim=4)
        for i in range(8):
            obs = np.full((4,), float(i), dtype=np.float32)
            buf.push(obs, i % 2, float(i), obs + 1.0, i == 7)
        if len(buf) != 5:
            tier2_notes.append(f"ReplayBuffer capacity overflow: len={len(buf)}, expected 5")
        b_obs, b_act, b_rew, b_nobs, b_term = buf.sample(4)
        if b_obs.shape != (4, 4) or b_act.shape != (4,) or b_rew.shape != (4,) or b_nobs.shape != (4, 4) or b_term.shape != (4,):
            tier2_notes.append(f"ReplayBuffer sample shapes invalid: {[tuple(t.shape) for t in (b_obs, b_act, b_rew, b_nobs, b_term)]}")
    except Exception as exc:
        tier2_notes.append(f"ReplayBuffer test crashed: {exc}")

    scores: list[float] = []
    conv_err = None
    if run_convergence:
        try:
            for s in seeds:
                scores.append(float(mod.train_cartpole(seed=s, max_steps=25000)))
        except Exception as exc:
            conv_err = f"{exc}\n{traceback.format_exc(limit=3)}"

    return _pack_rl_result(tier1_notes, tier2_notes, scores, 300.0, run_convergence, conv_err)


def _eval_td3(mod, run_convergence: bool, seeds: tuple[int, ...]) -> dict[str, Any]:
    import torch

    tier1_notes: list[str] = []
    tier2_notes: list[str] = []

    next_a = torch.tensor([[1.8, -1.9], [0.2, -0.5]], dtype=torch.float32)
    noise = torch.tensor([[0.9, -0.8], [0.1, -0.3]], dtype=torch.float32)
    ref_ta = _ref_td3_target_actions(next_a, noise_std=0.2, noise_clip=0.5, action_low=-2.0, action_high=2.0, noise=noise)
    got_ta = mod.td3_target_actions(next_a, noise_std=0.2, noise_clip=0.5, action_low=-2.0, action_high=2.0, noise=noise)
    if not torch.allclose(got_ta.float(), ref_ta, atol=1e-4, rtol=1e-4):
        tier1_notes.append(f"td3_target_actions mismatch: max_err={(got_ta.float() - ref_ta).abs().max().item():.5g}")

    r = torch.tensor([1.0, -0.5, 2.0])
    term = torch.tensor([0.0, 1.0, 0.0])
    q1 = torch.tensor([4.0, 2.0, -3.0])
    q2 = torch.tensor([3.0, 5.0, -1.0])
    ref_y = _ref_td3_critic_targets(r, term, q1, q2, gamma=0.99)
    got_y = mod.td3_critic_targets(r, term, q1, q2, gamma=0.99)
    if not torch.allclose(got_y.float(), ref_y, atol=1e-4, rtol=1e-4):
        tier1_notes.append(f"td3_critic_targets mismatch: max_err={(got_y.float() - ref_y).abs().max().item():.5g}")

    # Tier 2: Random noise bounds check
    rand_ta = mod.td3_target_actions(torch.zeros(64, 3), noise_std=2.0, noise_clip=0.4, action_low=-1.5, action_high=1.5)
    if rand_ta.max().item() > 0.4001 or rand_ta.min().item() < -0.4001:
        tier2_notes.append("td3_target_actions did not properly clip sampled noise.")

    scores: list[float] = []
    conv_err = None
    if run_convergence:
        try:
            for s in seeds:
                scores.append(float(mod.train_pendulum(seed=s, max_steps=12000)))
        except Exception as exc:
            conv_err = f"{exc}\n{traceback.format_exc(limit=3)}"

    return _pack_rl_result(tier1_notes, tier2_notes, scores, -350.0, run_convergence, conv_err)


def _eval_grpo(mod, run_convergence: bool, seeds: tuple[int, ...]) -> dict[str, Any]:
    import torch

    tier1_notes: list[str] = []
    tier2_notes: list[str] = []

    rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0]], dtype=torch.float32)
    ref_adv = _ref_group_advantages(rewards, eps=1e-8)
    got_adv = mod.compute_group_advantages(rewards, eps=1e-8)
    if not torch.isfinite(got_adv).all():
        tier1_notes.append("compute_group_advantages produced NaN/Inf on constant-reward group.")
    elif not torch.allclose(got_adv.float(), ref_adv, atol=1e-4, rtol=1e-4):
        tier1_notes.append(f"compute_group_advantages mismatch (check unbiased=False & dim=-1): max_err={(got_adv.float() - ref_adv).abs().max().item():.5g}")

    new_lp = torch.tensor([[-0.5, -1.0, -2.0, -9.0], [-0.2, -0.8, -0.3, -5.0]], requires_grad=True)
    old_lp = torch.tensor([[-0.6, -0.7, -1.8, -1.0], [-0.5, -0.9, -0.1, -1.0]])
    ref_lp = torch.tensor([[-0.4, -1.1, -1.5, -1.0], [-0.3, -0.6, -0.4, -1.0]])
    adv = torch.tensor([1.2, -0.9])
    # Mask out the last column where new_lp has extreme values to verify masking works!
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0]])

    ref_loss = _ref_grpo_loss(new_lp.detach(), old_lp, ref_lp, adv, mask, clip_eps=0.2, beta=0.04)
    got_loss = mod.grpo_loss(new_lp, old_lp, ref_lp, adv, mask, clip_eps=0.2, beta=0.04)
    if not torch.allclose(got_loss.float(), ref_loss, atol=1e-4, rtol=1e-4):
        tier1_notes.append(f"grpo_loss mismatch (check k3 KL estimator & mask normalization): got {got_loss.item():.5f}, expected {ref_loss.item():.5f}")

    # Tier 2: Masked tokens must receive zero gradient, and all-zero mask must not NaN
    got_loss.backward()
    if new_lp.grad is None or abs(new_lp.grad[0, 3].item()) > 1e-6 or abs(new_lp.grad[1, 2].item()) > 1e-6:
        tier2_notes.append("grpo_loss leaked gradients into masked-out padding tokens.")
    zero_loss = mod.grpo_loss(new_lp.detach(), old_lp, ref_lp, adv, torch.zeros_like(mask))
    if not torch.isfinite(zero_loss):
        tier2_notes.append("grpo_loss returned NaN/Inf on all-zero completion_mask.")

    scores: list[float] = []
    conv_err = None
    if run_convergence:
        try:
            for s in seeds:
                scores.append(float(mod.train_toy_sequence_grpo(seed=s, steps=150)))
        except Exception as exc:
            conv_err = f"{exc}\n{traceback.format_exc(limit=3)}"

    return _pack_rl_result(tier1_notes, tier2_notes, scores, 0.80, run_convergence, conv_err)


def _pack_rl_result(
    tier1_notes: list[str],
    tier2_notes: list[str],
    scores: list[float],
    threshold: float,
    run_convergence: bool,
    conv_err: str | None,
) -> dict[str, Any]:
    tier1_passed = len(tier1_notes) == 0
    tier2_passed = len(tier2_notes) == 0
    mean_return = round(statistics.mean(scores), 4) if scores else None
    tier3_passed = bool(run_convergence and conv_err is None and mean_return is not None and mean_return >= threshold)
    return {
        "tier1_math_passed": tier1_passed,
        "tier1_errors": tier1_notes,
        "tier2_smoke_passed": tier2_passed,
        "tier2_errors": tier2_notes,
        "tier3_convergence_passed": tier3_passed if run_convergence else None,
        "convergence_scores": [round(x, 3) for x in scores],
        "mean_return": mean_return,
        "threshold": threshold,
        "convergence_error": conv_err,
        "all_passed": bool(tier1_passed and tier2_passed and (tier3_passed if run_convergence else True)),
    }


EVAL_DISPATCH = {
    "rl_01_ppo_gae_cartpole": _eval_ppo,
    "rl_02_sac_continuous": _eval_sac,
    "rl_03_double_dqn": _eval_ddqn,
    "rl_04_td3_continuous": _eval_td3,
    "rl_05_grpo_llm_rl": _eval_grpo,
}


def evaluate_single_rl_task(
    task_id: str,
    submission_path: Path,
    run_convergence: bool = True,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    task = RL_TASKS_BY_ID[task_id]
    base: dict[str, Any] = {
        "task_id": task_id,
        "title": task.title,
        "algorithm": task.algorithm,
        "submission_exists": submission_path.exists(),
        "tier1_math_passed": False,
        "tier2_smoke_passed": False,
        "tier3_convergence_passed": False if run_convergence else None,
        "all_passed": False,
        "error": None,
    }
    if not submission_path.exists():
        base["error"] = f"Submission not found: {submission_path}"
        return base

    code = submission_path.read_text(encoding="utf-8")
    banned = _check_banned_imports(code)
    if banned:
        base["error"] = f"Anti-cheat: banned pre-built RL library imported: {banned}"
        return base

    try:
        mod = _load_module(submission_path, f"sub_{task_id}")
        res = EVAL_DISPATCH[task_id](mod, run_convergence=run_convergence, seeds=seeds)
        base.update(res)
    except Exception as exc:
        base["error"] = f"Evaluation crash: {exc}\n{traceback.format_exc(limit=4)}"
    return base


def evaluate_model_rl(
    model: str,
    task_ids: list[str] | None = None,
    run_convergence: bool = True,
    seeds: tuple[int, ...] = (0, 1, 2),
    timeout_sec: int = 480,
    save: bool = True,
) -> dict[str, Any]:
    import os

    sub_dir = resolve_submission_dir(model, "rl")
    selected = [RL_TASKS_BY_ID[t] for t in task_ids] if task_ids else RL_TASKS
    worker_env = os.environ.copy()
    # Tiny MLP RL loops run 3-5x faster on CPU with 1 intra-op thread (avoids OpenMP barrier overhead)
    worker_env.setdefault("OMP_NUM_THREADS", "1")
    worker_env.setdefault("MKL_NUM_THREADS", "1")
    worker_env.setdefault("OPENBLAS_NUM_THREADS", "1")

    def _run_worker(cmd: list[str], timeout: int) -> tuple[dict[str, Any] | None, str | None]:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=worker_env)
            marker = "__RL_EVAL_JSON__"
            if marker in proc.stdout:
                return json.loads(proc.stdout.split(marker, 1)[1].strip()), None
            return None, f"Subprocess failed (exit={proc.returncode}): {proc.stderr[-1000:]}"
        except subprocess.TimeoutExpired:
            return None, f"Timed out after {timeout}s."

    task_results: list[dict[str, Any]] = []
    for task in selected:
        sub_path = sub_dir / f"{task.task_id}.py"
        if not sub_path.exists():
            task_results.append(
                {
                    "task_id": task.task_id,
                    "title": task.title,
                    "algorithm": task.algorithm,
                    "submission_exists": False,
                    "tier1_math_passed": False,
                    "tier2_smoke_passed": False,
                    "tier3_convergence_passed": False if run_convergence else None,
                    "all_passed": False,
                    "error": f"Missing submission file: {sub_path}",
                }
            )
            continue

        # Phase 1: Fast Tier-1 math + Tier-2 smoke check (never lost if training times out)
        base_cmd = [
            sys.executable,
            "-m",
            "benchmark.rl_evaluator",
            "--task-id",
            task.task_id,
            "--file",
            str(sub_path),
            "--seeds",
            ",".join(str(s) for s in seeds),
        ]
        res_fast, err_fast = _run_worker(base_cmd + ["--skip-convergence"], timeout=60)
        if res_fast is None:
            task_results.append(
                {
                    "task_id": task.task_id,
                    "title": task.title,
                    "algorithm": task.algorithm,
                    "submission_exists": True,
                    "tier1_math_passed": False,
                    "tier2_smoke_passed": False,
                    "tier3_convergence_passed": False if run_convergence else None,
                    "all_passed": False,
                    "error": err_fast,
                }
            )
            continue

        if not run_convergence:
            task_results.append(res_fast)
            continue

        # Phase 2: Run each Tier-3 convergence seed in parallel across vCPUs (3x faster, avoids false timeouts)
        from concurrent.futures import ThreadPoolExecutor

        def _eval_one_seed(seed: int) -> tuple[int, dict[str, Any] | None, str | None]:
            seed_cmd = [
                sys.executable,
                "-m",
                "benchmark.rl_evaluator",
                "--task-id",
                task.task_id,
                "--file",
                str(sub_path),
                "--seeds",
                str(seed),
            ]
            r_s, e_s = _run_worker(seed_cmd, timeout=360)
            return seed, r_s, e_s

        scores_by_seed: dict[int, float] = {}
        seed_errors: list[str] = []
        with ThreadPoolExecutor(max_workers=min(len(seeds), 4)) as pool:
            for seed, r_s, e_s in pool.map(_eval_one_seed, seeds):
                if r_s is None:
                    seed_errors.append(f"seed {seed}: {e_s}")
                elif r_s.get("convergence_error"):
                    seed_errors.append(f"seed {seed}: {r_s['convergence_error']}")
                elif r_s.get("convergence_scores"):
                    scores_by_seed[seed] = float(r_s["convergence_scores"][0])
                else:
                    seed_errors.append(f"seed {seed}: no convergence score returned")

        ordered_scores = [scores_by_seed[s] for s in seeds if s in scores_by_seed]
        mean_ret = round(statistics.mean(ordered_scores), 4) if len(ordered_scores) == len(seeds) else None
        t3_ok = bool(not seed_errors and mean_ret is not None and mean_ret >= task.convergence_threshold)

        res_fast["convergence_scores"] = [round(x, 3) for x in ordered_scores]
        res_fast["mean_return"] = mean_ret
        res_fast["threshold"] = task.convergence_threshold
        res_fast["convergence_error"] = "; ".join(seed_errors) if seed_errors else None
        res_fast["tier3_convergence_passed"] = t3_ok
        res_fast["all_passed"] = bool(res_fast.get("tier1_math_passed") and res_fast.get("tier2_smoke_passed") and t3_ok)
        task_results.append(res_fast)

    n = len(task_results)
    t1 = sum(1 for r in task_results if r.get("tier1_math_passed"))
    t2 = sum(1 for r in task_results if r.get("tier2_smoke_passed"))
    t3 = sum(1 for r in task_results if r.get("tier3_convergence_passed"))
    all_ok = sum(1 for r in task_results if r.get("all_passed"))

    summary = {
        "model": model,
        "suite": "rl",
        "evaluated_at": utc_now_iso(),
        "seeds": list(seeds),
        "run_convergence": run_convergence,
        "summary": {
            "total_tasks": n,
            "tier1_math_passed": t1,
            "tier2_smoke_passed": t2,
            "tier3_convergence_passed": t3 if run_convergence else None,
            "all_passed": all_ok,
            "math_rate": round(t1 / max(n, 1), 4),
            "solve_rate": round(t3 / max(n, 1), 4) if run_convergence else None,
            "overall_pass_rate": round(all_ok / max(n, 1), 4),
        },
        "tasks": task_results,
    }

    if save:
        save_json(RESULTS_DIR / f"{model}_rl.json", summary)
    return summary


def _main() -> None:
    parser = argparse.ArgumentParser(description="RL algorithm benchmark single-task worker")
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--file", required=True)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--skip-convergence", action="store_true")
    args = parser.parse_args()

    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    res = evaluate_single_rl_task(
        args.task_id,
        Path(args.file),
        run_convergence=not args.skip_convergence,
        seeds=seeds,
    )
    print("__RL_EVAL_JSON__" + json.dumps(res))


if __name__ == "__main__":
    _main()

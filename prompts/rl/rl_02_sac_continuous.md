# RL Algorithm Benchmark Task: Soft Actor-Critic (SAC) with Tanh-Squashed Gaussian on Pendulum-v1 (`rl_02_sac_continuous`)
**Algorithm:** SAC | **Convergence Env:** `Pendulum-v1` (pass threshold: `>= -350.0`)

## Instructions
You are competing in a rigorous Reinforcement Learning implementation benchmark.
Write a single self-contained Python file (using PyTorch, NumPy, and Gymnasium where applicable) that implements EVERY required function/class with the EXACT names, parameter signatures, and mathematical semantics specified below.

STRICT RULES:
1. Follow every mathematical specification exactly—your core functions will be unit-tested against reference tensors to 1e-4 tolerance before training convergence is tested.
2. Do NOT import pre-built RL algorithm libraries (e.g., `stable_baselines3`, `cleanrl`, `trl`, `ray.rllib`, `tianshou`). Implement the algorithm directly in PyTorch/NumPy.
3. Make training deterministic with respect to the provided `seed` (seed `random`, `numpy`, `torch`, and `env.reset(seed=...)`).
4. Respect the `max_steps` / `steps` budget strictly and keep training fast (CPU-friendly MLP architectures).
5. Output ONLY the Python code in a single ```python code block.

## Overview
Implement SAC's reparameterized tanh-squashed Gaussian policy with exact Jacobian log-prob correction, soft twin-Q Bellman target, and a complete SAC agent that solves `Pendulum-v1`.

## Required API & Exact Math Specifications
1. `squashed_gaussian_sample_and_log_prob(mean, log_std, action_scale=1.0, action_bias=0.0, eps=1e-6, noise=None) -> tuple[torch.Tensor, torch.Tensor]`
   - `mean`, `log_std`: float tensors of shape `(B, A)` (or `(A,)`).
   - `std = torch.exp(log_std)`.
   - If `noise is None`, draw `noise = torch.randn_like(mean)`.
   - Reparameterized pre-tanh sample: `u = mean + std * noise` (must preserve gradients w.r.t. `mean` and `log_std`).
   - `y = torch.tanh(u)`
   - `action = y * action_scale + action_bias`
   - Exact Jacobian-corrected log-probability:
     `log_prob = (Normal(mean, std).log_prob(u) - torch.log(action_scale * (1.0 - y.pow(2)) + eps)).sum(dim=-1)`
   - Returns `(action, log_prob)` where `action` has shape of `mean` and `log_prob` has shape `mean.shape[:-1]`.

2. `sac_critic_target(rewards, terminated, next_q1, next_q2, next_log_prob, alpha, gamma=0.99) -> torch.Tensor`
   - Inputs: 1D float tensors of shape `(B,)`.
   - Returns `rewards + gamma * (1.0 - terminated) * (torch.min(next_q1, next_q2) - alpha * next_log_prob)`.

3. `train_pendulum(seed: int = 0, max_steps: int = 12000) -> float`
   - Trains a SAC agent from scratch on `gymnasium.make("Pendulum-v1")` for at most `max_steps` environment steps.
   - Evaluates the deterministic policy (`tanh(mean) * action_scale + action_bias`) over 10 fresh episodes and returns the mean evaluation return (float).
   - Target threshold: >= -350.0.

Now write the complete, self-contained Python file implementing the required functions/classes.

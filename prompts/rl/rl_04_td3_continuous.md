# RL Algorithm Benchmark Task: Twin Delayed DDPG (TD3) on Pendulum-v1 (`rl_04_td3_continuous`)
**Algorithm:** TD3 | **Convergence Env:** `Pendulum-v1` (pass threshold: `>= -350.0`)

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
Implement TD3 target policy smoothing, clipped double-Q targets, and a TD3 agent (with delayed policy & target updates) that solves `Pendulum-v1`.

## Required API & Exact Math Specifications
1. `td3_target_actions(next_actions, noise_std=0.2, noise_clip=0.5, action_low=-1.0, action_high=1.0, noise=None) -> torch.Tensor`
   - If `noise is None`, sample `noise = torch.randn_like(next_actions) * noise_std`.
     If `noise` is provided, use `noise` directly (do NOT multiply by `noise_std` again).
   - Clamp noise to `[-noise_clip, noise_clip]`.
   - Return `torch.clamp(next_actions + clipped_noise, action_low, action_high)`.

2. `td3_critic_targets(rewards, terminated, next_q1, next_q2, gamma=0.99) -> torch.Tensor`
   - Inputs: 1D float tensors of shape `(B,)`.
   - Returns `rewards + gamma * (1.0 - terminated) * torch.min(next_q1, next_q2)`.

3. `train_pendulum(seed: int = 0, max_steps: int = 12000) -> float`
   - Trains TD3 from scratch on `gymnasium.make("Pendulum-v1")` for at most `max_steps` environment steps.
   - Evaluates the deterministic actor over 10 fresh episodes and returns mean evaluation return (float).
   - Target threshold: >= -350.0.

Now write the complete, self-contained Python file implementing the required functions/classes.

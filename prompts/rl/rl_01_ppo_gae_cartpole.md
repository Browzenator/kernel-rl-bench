# RL Algorithm Benchmark Task: PPO with GAE (Terminated vs. Truncated) on CartPole-v1 (`rl_01_ppo_gae_cartpole`)
**Algorithm:** PPO | **Convergence Env:** `CartPole-v1` (pass threshold: `>= 350.0`)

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
Implement Generalized Advantage Estimation (GAE) with exact Gymnasium `terminated` vs. `truncated` handling, the PPO clipped surrogate loss, and a complete PPO training function that solves `CartPole-v1`.

## Required API & Exact Math Specifications
1. `compute_gae(rewards, values, next_values, terminated, truncated, gamma=0.99, gae_lambda=0.95) -> tuple[torch.Tensor, torch.Tensor]`
   - Inputs: 1D float tensors of shape `(T,)` (`terminated` and `truncated` may be float or bool; treat >0.5 / True as 1.0).
   - Exact math:
     - `delta[t] = rewards[t] + gamma * next_values[t] * (1.0 - terminated[t]) - values[t]`
       (Note: when truncated=1 and terminated=0, `next_values[t]` MUST still be bootstrapped!)
     - `done[t] = clamp(terminated[t] + truncated[t], 0.0, 1.0)`
     - Backward recurrence `t = T-1 .. 0` with `last_gae = 0.0`:
       `advantages[t] = last_gae = delta[t] + gamma * gae_lambda * (1.0 - done[t]) * last_gae`
       (Note: neither terminated nor truncated allows future advantages to bleed across episode boundaries!)
     - `returns = advantages + values`
   - Returns `(advantages, returns)` of shape `(T,)`.

2. `ppo_clip_loss(new_log_probs, old_log_probs, advantages, clip_eps=0.2) -> torch.Tensor`
   - `ratio = torch.exp(new_log_probs - old_log_probs)`
   - `surr1 = ratio * advantages`
   - `surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages`
   - Returns scalar `-torch.min(surr1, surr2).mean()`.

3. `train_cartpole(seed: int = 0, max_steps: int = 30000) -> float`
   - Trains a PPO agent from scratch on `gymnasium.make("CartPole-v1")` for at most `max_steps` environment steps.
   - Evaluates the trained greedy policy over 10 fresh episodes and returns the mean evaluation return (float).
   - Target threshold: >= 350.0 (out of 500.0).

Now write the complete, self-contained Python file implementing the required functions/classes.

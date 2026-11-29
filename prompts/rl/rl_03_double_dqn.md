# RL Algorithm Benchmark Task: Double DQN + Experience Replay on CartPole-v1 (`rl_03_double_dqn`)
**Algorithm:** Double DQN | **Convergence Env:** `CartPole-v1` (pass threshold: `>= 300.0`)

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
Implement Double DQN target computation (decoupled action selection vs. evaluation), a ring ReplayBuffer, and a Double DQN training loop that solves `CartPole-v1`.

## Required API & Exact Math Specifications
1. `double_dqn_targets(rewards, terminated, next_q_online, next_q_target, gamma=0.99) -> torch.Tensor`
   - `rewards`, `terminated`: shape `(B,)`.
   - `next_q_online`, `next_q_target`: shape `(B, num_actions)`.
   - Select `best_actions = next_q_online.argmax(dim=-1, keepdim=True)`.
   - Evaluate `next_q = next_q_target.gather(dim=-1, index=best_actions).squeeze(-1)`.
   - Returns `rewards + gamma * (1.0 - terminated) * next_q` of shape `(B,)`.

2. `class ReplayBuffer`
   - `__init__(self, capacity: int, obs_dim: int)`
   - `push(self, obs, action: int, reward: float, next_obs, terminated: bool | float) -> None`
   - `__len__(self) -> int`
   - `sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]`
     returning `(obs, actions, rewards, next_obs, terminated)` with shapes:
     `obs: (B, obs_dim) float32`, `actions: (B,) int64`, `rewards: (B,) float32`,
     `next_obs: (B, obs_dim) float32`, `terminated: (B,) float32`.

3. `train_cartpole(seed: int = 0, max_steps: int = 25000) -> float`
   - Trains Double DQN on `gymnasium.make("CartPole-v1")` for at most `max_steps` steps.
   - Evaluates greedy policy over 10 fresh episodes and returns mean evaluation return (float).
   - Target threshold: >= 300.0.

Now write the complete, self-contained Python file implementing the required functions/classes.

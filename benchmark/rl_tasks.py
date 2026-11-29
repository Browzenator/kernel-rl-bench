"""Curated Reinforcement Learning Algorithm Benchmark Suite (5 tasks).

Each task is graded on 3 tiers:
  Tier 1: Exact mathematical unit tests against reference tensors
  Tier 2: Edge-case & gradient/stability smoke tests
  Tier 3: Multi-seed training convergence on fast environments
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RLTask:
    task_id: str
    title: str
    algorithm: str
    description: str
    required_api: str
    convergence_env: str
    convergence_threshold: float
    convergence_seeds: tuple[int, ...] = (0, 1, 2)


RL_SYSTEM_INSTRUCTIONS = """\
You are competing in a rigorous Reinforcement Learning implementation benchmark.
Write a single self-contained Python file (using PyTorch, NumPy, and Gymnasium where applicable) that implements EVERY required function/class with the EXACT names, parameter signatures, and mathematical semantics specified below.

STRICT RULES:
1. Follow every mathematical specification exactly—your core functions will be unit-tested against reference tensors to 1e-4 tolerance before training convergence is tested.
2. Do NOT import pre-built RL algorithm libraries (e.g., `stable_baselines3`, `cleanrl`, `trl`, `ray.rllib`, `tianshou`). Implement the algorithm directly in PyTorch/NumPy.
3. Make training deterministic with respect to the provided `seed` (seed `random`, `numpy`, `torch`, and `env.reset(seed=...)`).
4. Respect the `max_steps` / `steps` budget strictly and keep training fast (CPU-friendly MLP architectures).
5. Output ONLY the Python code in a single ```python code block.
"""


RL_TASKS: list[RLTask] = [
    RLTask(
        task_id="rl_01_ppo_gae_cartpole",
        title="PPO with GAE (Terminated vs. Truncated) on CartPole-v1",
        algorithm="PPO",
        description=(
            "Implement Generalized Advantage Estimation (GAE) with exact Gymnasium `terminated` vs. `truncated` "
            "handling, the PPO clipped surrogate loss, and a complete PPO training function that solves `CartPole-v1`."
        ),
        required_api='''\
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
''',
        convergence_env="CartPole-v1",
        convergence_threshold=350.0,
    ),
    RLTask(
        task_id="rl_02_sac_continuous",
        title="Soft Actor-Critic (SAC) with Tanh-Squashed Gaussian on Pendulum-v1",
        algorithm="SAC",
        description=(
            "Implement SAC's reparameterized tanh-squashed Gaussian policy with exact Jacobian log-prob correction, "
            "soft twin-Q Bellman target, and a complete SAC agent that solves `Pendulum-v1`."
        ),
        required_api='''\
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
''',
        convergence_env="Pendulum-v1",
        convergence_threshold=-350.0,
    ),
    RLTask(
        task_id="rl_03_double_dqn",
        title="Double DQN + Experience Replay on CartPole-v1",
        algorithm="Double DQN",
        description=(
            "Implement Double DQN target computation (decoupled action selection vs. evaluation), "
            "a ring ReplayBuffer, and a Double DQN training loop that solves `CartPole-v1`."
        ),
        required_api='''\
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
''',
        convergence_env="CartPole-v1",
        convergence_threshold=300.0,
    ),
    RLTask(
        task_id="rl_04_td3_continuous",
        title="Twin Delayed DDPG (TD3) on Pendulum-v1",
        algorithm="TD3",
        description=(
            "Implement TD3 target policy smoothing, clipped double-Q targets, and a TD3 agent "
            "(with delayed policy & target updates) that solves `Pendulum-v1`."
        ),
        required_api='''\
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
''',
        convergence_env="Pendulum-v1",
        convergence_threshold=-350.0,
    ),
    RLTask(
        task_id="rl_05_grpo_llm_rl",
        title="GRPO (Group Relative Policy Optimization) for Sequence RL",
        algorithm="GRPO",
        description=(
            "Implement DeepSeek-style GRPO: group-relative advantage normalization, token-level masked "
            "clipped surrogate loss with Schulman's unbiased k3 KL penalty, and a self-contained "
            "GRPO training loop on a synthetic autoregressive sequence reward task."
        ),
        required_api='''\
1. `compute_group_advantages(rewards, eps=1e-8) -> torch.Tensor`
   - `rewards`: float tensor of shape `(B, G)` (B prompts, G sampled completions per prompt).
   - `mean = rewards.mean(dim=-1, keepdim=True)`
   - `std = rewards.std(dim=-1, unbiased=False, keepdim=True)`
   - Returns `(rewards - mean) / (std + eps)` of shape `(B, G)`.
   - Must produce finite zeros (no NaNs/Infs) when all rewards in a group are identical!

2. `grpo_loss(new_log_probs, old_log_probs, ref_log_probs, advantages, completion_mask, clip_eps=0.2, beta=0.04) -> torch.Tensor`
   - `new_log_probs`, `old_log_probs`, `ref_log_probs`, `completion_mask`: float tensors of shape `(N, T)`.
   - `advantages`: float tensor of shape `(N,)` (broadcast across token dimension `T`).
   - `ratio = torch.exp(new_log_probs - old_log_probs)`
   - `adv = advantages.unsqueeze(-1)`
   - `surr = torch.min(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv)`
   - Schulman unbiased k3 KL estimator per token:
     `log_ratio_ref = ref_log_probs - new_log_probs`
     `kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0`
   - `per_token_loss = -(surr - beta * kl)`
   - Returns scalar `(per_token_loss * completion_mask).sum() / completion_mask.sum().clamp_min(1.0)`.

3. `train_toy_sequence_grpo(seed: int = 0, steps: int = 150) -> float`
   - Synthetic sequence task: `vocab_size = 8`, `seq_len = 6`, target token sequence `[1, 3, 5, 2, 7, 4]`.
   - Reward for a generated sequence `y` of length 6 is the exact fraction of positions matching the target (in `[0.0, 1.0]`).
   - Train a neural sequence policy from scratch with GRPO (group size >= 8, `beta = 0.02` against a frozen copy of the initial policy as `ref_policy`) for at most `steps` optimization iterations.
   - Sample 64 completions from the trained policy and return their mean reward (float in `[0.0, 1.0]`).
   - Target threshold: >= 0.80 (random baseline is 0.125).
''',
        convergence_env="ToySeq-V8L6",
        convergence_threshold=0.80,
    ),
]

RL_TASKS_BY_ID: dict[str, RLTask] = {t.task_id: t for t in RL_TASKS}


def build_rl_prompt(task: RLTask) -> str:
    return (
        f"# RL Algorithm Benchmark Task: {task.title} (`{task.task_id}`)\n"
        f"**Algorithm:** {task.algorithm} | **Convergence Env:** `{task.convergence_env}` "
        f"(pass threshold: `>= {task.convergence_threshold}`)\n\n"
        f"## Instructions\n{RL_SYSTEM_INSTRUCTIONS}\n"
        f"## Overview\n{task.description}\n\n"
        f"## Required API & Exact Math Specifications\n{task.required_api.strip()}\n\n"
        f"Now write the complete, self-contained Python file implementing the required functions/classes.\n"
    )

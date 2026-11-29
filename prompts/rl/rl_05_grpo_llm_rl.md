# RL Algorithm Benchmark Task: GRPO (Group Relative Policy Optimization) for Sequence RL (`rl_05_grpo_llm_rl`)
**Algorithm:** GRPO | **Convergence Env:** `ToySeq-V8L6` (pass threshold: `>= 0.8`)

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
Implement DeepSeek-style GRPO: group-relative advantage normalization, token-level masked clipped surrogate loss with Schulman's unbiased k3 KL penalty, and a self-contained GRPO training loop on a synthetic autoregressive sequence reward task.

## Required API & Exact Math Specifications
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

Now write the complete, self-contained Python file implementing the required functions/classes.

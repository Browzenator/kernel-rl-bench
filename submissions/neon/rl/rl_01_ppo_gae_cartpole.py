from __future__ import annotations

import math
import random

import gymnasium
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def _to_binary_mask(x: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    t = torch.as_tensor(x, device=device)
    if t.dtype == torch.bool:
        return t.to(dtype=dtype)
    return (t.to(dtype=dtype) > 0.5).to(dtype=dtype)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    rewards_t = torch.as_tensor(rewards)
    dtype = rewards_t.dtype if rewards_t.is_floating_point() else torch.float32
    device = rewards_t.device

    rewards_t = rewards_t.to(dtype=dtype, device=device)
    values_t = torch.as_tensor(values, dtype=dtype, device=device)
    next_values_t = torch.as_tensor(next_values, dtype=dtype, device=device)
    term_t = _to_binary_mask(terminated, dtype=dtype, device=device)
    trunc_t = _to_binary_mask(truncated, dtype=dtype, device=device)

    T = rewards_t.shape[0]
    if T == 0:
        empty = torch.empty((0,), dtype=dtype, device=device)
        return empty, empty.clone()

    delta = rewards_t + gamma * next_values_t * (1.0 - term_t) - values_t
    done = torch.clamp(term_t + trunc_t, 0.0, 1.0)

    adv_list: list[torch.Tensor] = [torch.zeros((), dtype=dtype, device=device)] * T
    last_gae = torch.zeros((), dtype=dtype, device=device)
    for t in range(T - 1, -1, -1):
        last_gae = delta[t] + gamma * gae_lambda * (1.0 - done[t]) * last_gae
        adv_list[t] = last_gae

    advantages = torch.stack(adv_list)
    returns = advantages + values_t
    return advantages, returns


def ppo_clip_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
) -> torch.Tensor:
    ratio = torch.exp(new_log_probs - old_log_probs)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    return -torch.min(surr1, surr2).mean()


def _layer_init(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class _Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, act_dim), std=0.01),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _Critic(nn.Module):
    def __init__(self, obs_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_cartpole(seed: int = 0, max_steps: int = 30000) -> float:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cpu")
    env = gymnasium.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)

    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(env.action_space.n)

    actor = _Actor(obs_dim, act_dim, hidden_dim=64).to(device)
    critic = _Critic(obs_dim, hidden_dim=64).to(device)

    rollout_steps = 512
    minibatch_size = 64
    update_epochs = 10
    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = 0.2
    ent_coef = 0.01
    max_grad_norm = 0.5
    target_kl = 0.025

    actor_lr_start = 5e-4
    actor_lr_end = 5e-5
    critic_lr_start = 1e-3
    critic_lr_end = 1e-4

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_lr_start, eps=1e-5)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=critic_lr_start, eps=1e-5)

    total_steps = 0
    while total_steps < max_steps:
        cur_steps = min(rollout_steps, max_steps - total_steps)

        obs_buf = torch.zeros((cur_steps, obs_dim), dtype=torch.float32, device=device)
        act_buf = torch.zeros(cur_steps, dtype=torch.long, device=device)
        logp_buf = torch.zeros(cur_steps, dtype=torch.float32, device=device)
        rew_buf = torch.zeros(cur_steps, dtype=torch.float32, device=device)
        val_buf = torch.zeros(cur_steps, dtype=torch.float32, device=device)
        next_val_buf = torch.zeros(cur_steps, dtype=torch.float32, device=device)
        term_buf = torch.zeros(cur_steps, dtype=torch.float32, device=device)
        trunc_buf = torch.zeros(cur_steps, dtype=torch.float32, device=device)

        with torch.no_grad():
            for t in range(cur_steps):
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                logits = actor(obs_t)
                dist = Categorical(logits=logits)
                action = dist.sample()
                log_prob = dist.log_prob(action)
                value = critic(obs_t)

                next_obs, reward, terminated, truncated, _ = env.step(int(action.item()))
                next_obs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
                next_value = critic(next_obs_t)

                obs_buf[t] = obs_t
                act_buf[t] = action
                logp_buf[t] = log_prob
                rew_buf[t] = float(reward)
                val_buf[t] = value
                next_val_buf[t] = next_value
                term_buf[t] = 1.0 if terminated else 0.0
                trunc_buf[t] = 1.0 if truncated else 0.0

                total_steps += 1
                if terminated or truncated:
                    obs, _ = env.reset()
                else:
                    obs = next_obs

        if cur_steps < 16 and total_steps > cur_steps:
            break

        advantages, returns = compute_gae(
            rewards=rew_buf,
            values=val_buf,
            next_values=next_val_buf,
            terminated=term_buf,
            truncated=trunc_buf,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )

        frac = max(0.0, 1.0 - (total_steps - cur_steps) / max(max_steps, 1))
        cur_actor_lr = actor_lr_end + frac * (actor_lr_start - actor_lr_end)
        cur_critic_lr = critic_lr_end + frac * (critic_lr_start - critic_lr_end)
        for pg in actor_optimizer.param_groups:
            pg["lr"] = cur_actor_lr
        for pg in critic_optimizer.param_groups:
            pg["lr"] = cur_critic_lr

        mb_size = min(minibatch_size, cur_steps)
        stop_actor = False

        for _ in range(update_epochs):
            indices = torch.randperm(cur_steps, device=device)
            epoch_kl = 0.0
            n_batches = 0

            for start in range(0, cur_steps, mb_size):
                mb_idx = indices[start : start + mb_size]
                mb_obs = obs_buf[mb_idx]
                mb_act = act_buf[mb_idx]
                mb_old_logp = logp_buf[mb_idx]
                mb_adv = advantages[mb_idx]
                mb_ret = returns[mb_idx]

                if not stop_actor:
                    if mb_adv.numel() > 1:
                        mb_adv_norm = (mb_adv - mb_adv.mean()) / (mb_adv.std(unbiased=False) + 1e-8)
                    else:
                        mb_adv_norm = mb_adv

                    logits = actor(mb_obs)
                    dist = Categorical(logits=logits)
                    new_logp = dist.log_prob(mb_act)
                    entropy = dist.entropy().mean()

                    policy_loss = ppo_clip_loss(new_logp, mb_old_logp, mb_adv_norm, clip_eps=clip_eps)
                    actor_loss = policy_loss - ent_coef * entropy

                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
                    actor_optimizer.step()

                    with torch.no_grad():
                        log_ratio = new_logp - mb_old_logp
                        approx_kl = ((torch.exp(log_ratio) - 1.0) - log_ratio).mean().item()
                        epoch_kl += approx_kl
                        n_batches += 1

                new_values = critic(mb_obs)
                critic_loss = 0.5 * F.mse_loss(new_values, mb_ret)

                critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                critic_optimizer.step()

            if not stop_actor and n_batches > 0 and (epoch_kl / n_batches) > target_kl:
                stop_actor = True

    eval_env = gymnasium.make("CartPole-v1")
    eval_returns: list[float] = []
    actor.eval()
    with torch.no_grad():
        for ep in range(10):
            eval_obs, _ = eval_env.reset(seed=seed + 1000 + ep)
            ep_return = 0.0
            done = False
            while not done:
                obs_t = torch.as_tensor(eval_obs, dtype=torch.float32, device=device)
                action = int(torch.argmax(actor(obs_t)).item())
                eval_obs, reward, terminated, truncated, _ = eval_env.step(action)
                ep_return += float(reward)
                done = bool(terminated or truncated)
            eval_returns.append(ep_return)

    env.close()
    eval_env.close()
    return float(np.mean(eval_returns))

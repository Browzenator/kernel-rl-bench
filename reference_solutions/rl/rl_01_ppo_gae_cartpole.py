"""Reference solution for rl_01_ppo_gae_cartpole."""

import random
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    T = rewards.shape[0]
    term = terminated.float()
    trunc = truncated.float()
    done = torch.clamp(term + trunc, 0.0, 1.0)
    advantages = torch.zeros(T, dtype=torch.float32, device=rewards.device)
    last_gae = torch.tensor(0.0, dtype=torch.float32, device=rewards.device)
    for t in reversed(range(T)):
        delta = rewards[t] + gamma * next_values[t] * (1.0 - term[t]) - values[t]
        last_gae = delta + gamma * gae_lambda * (1.0 - done[t]) * last_gae
        advantages[t] = last_gae
    returns = advantages + values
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


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        logits = self.actor(obs)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), self.critic(obs).squeeze(-1)


def train_cartpole(seed: int = 0, max_steps: int = 30000) -> float:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    net = ActorCritic(env.observation_space.shape[0], env.action_space.n)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)

    rollout_len = 1024
    steps_done = 0

    while steps_done < max_steps:
        n = min(rollout_len, max_steps - steps_done)
        obs_buf = torch.zeros((n, 4), dtype=torch.float32)
        act_buf = torch.zeros(n, dtype=torch.long)
        logp_buf = torch.zeros(n, dtype=torch.float32)
        rew_buf = torch.zeros(n, dtype=torch.float32)
        val_buf = torch.zeros(n, dtype=torch.float32)
        nval_buf = torch.zeros(n, dtype=torch.float32)
        term_buf = torch.zeros(n, dtype=torch.float32)
        trunc_buf = torch.zeros(n, dtype=torch.float32)

        for t in range(n):
            obs_t = torch.as_tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                act, logp, _, val = net.get_action_and_value(obs_t)
            next_obs, reward, terminated, truncated, _ = env.step(int(act.item()))
            with torch.no_grad():
                nval = net.critic(torch.as_tensor(next_obs, dtype=torch.float32)).squeeze(-1)

            obs_buf[t] = obs_t
            act_buf[t] = act
            logp_buf[t] = logp
            rew_buf[t] = float(reward)
            val_buf[t] = val
            nval_buf[t] = nval
            term_buf[t] = 1.0 if terminated else 0.0
            trunc_buf[t] = 1.0 if truncated else 0.0

            steps_done += 1
            if terminated or truncated:
                obs, _ = env.reset()
            else:
                obs = next_obs

        adv, returns = compute_gae(rew_buf, val_buf, nval_buf, term_buf, trunc_buf)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        idx = torch.arange(n)
        for _ in range(6):
            perm = idx[torch.randperm(n)]
            for start in range(0, n, 128):
                mb = perm[start : start + 128]
                _, new_lp, ent, new_val = net.get_action_and_value(obs_buf[mb], act_buf[mb])
                p_loss = ppo_clip_loss(new_lp, logp_buf[mb], adv[mb], clip_eps=0.2)
                v_loss = 0.5 * F.mse_loss(new_val, returns[mb])
                loss = p_loss + 0.5 * v_loss - 0.01 * ent.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()

    # Evaluate deterministically over 10 episodes
    eval_returns = []
    for ep in range(10):
        o, _ = env.reset(seed=seed + 1000 + ep)
        ep_ret = 0.0
        done = False
        while not done:
            with torch.no_grad():
                a = int(net.actor(torch.as_tensor(o, dtype=torch.float32)).argmax().item())
            o, r, term, trunc, _ = env.step(a)
            ep_ret += float(r)
            done = term or trunc
        eval_returns.append(ep_ret)
    env.close()
    return float(np.mean(eval_returns))

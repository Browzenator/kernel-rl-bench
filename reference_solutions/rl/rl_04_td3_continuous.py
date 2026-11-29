"""Reference solution for rl_04_td3_continuous."""

import random
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def td3_target_actions(
    next_actions: torch.Tensor,
    noise_std: float = 0.2,
    noise_clip: float = 0.5,
    action_low: float = -1.0,
    action_high: float = 1.0,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    if noise is None:
        noise = torch.randn_like(next_actions) * noise_std
    clipped = torch.clamp(noise, -noise_clip, noise_clip)
    return torch.clamp(next_actions + clipped, action_low, action_high)


def td3_critic_targets(
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    next_q1: torch.Tensor,
    next_q2: torch.Tensor,
    gamma: float = 0.99,
) -> torch.Tensor:
    return rewards + gamma * (1.0 - terminated.float()) * torch.min(next_q1, next_q2)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, max_act: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, act_dim), nn.Tanh()
        )
        self.max_act = max_act

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs) * self.max_act


class Critic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1)).squeeze(-1)


def train_pendulum(seed: int = 0, max_steps: int = 12000) -> float:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("Pendulum-v1")
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    max_act = float(env.action_space.high[0])

    actor, actor_t = Actor(obs_dim, act_dim, max_act), Actor(obs_dim, act_dim, max_act)
    actor_t.load_state_dict(actor.state_dict())
    q1, q2 = Critic(obs_dim, act_dim), Critic(obs_dim, act_dim)
    q1_t, q2_t = Critic(obs_dim, act_dim), Critic(obs_dim, act_dim)
    q1_t.load_state_dict(q1.state_dict())
    q2_t.load_state_dict(q2.state_dict())

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=1e-3)

    buf_o = np.zeros((max_steps, obs_dim), dtype=np.float32)
    buf_a = np.zeros((max_steps, act_dim), dtype=np.float32)
    buf_r = np.zeros(max_steps, dtype=np.float32)
    buf_no = np.zeros((max_steps, obs_dim), dtype=np.float32)
    buf_d = np.zeros(max_steps, dtype=np.float32)
    size = 0
    ptr = 0

    obs, _ = env.reset(seed=seed)
    for step in range(max_steps):
        if step < 1000:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                a = actor(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
            action = np.clip(a + np.random.normal(0, 0.1 * max_act, size=act_dim), -max_act, max_act).astype(np.float32)

        next_obs, reward, terminated, truncated, _ = env.step(action)
        buf_o[ptr] = obs
        buf_a[ptr] = action
        buf_r[ptr] = float(reward)
        buf_no[ptr] = next_obs
        buf_d[ptr] = 1.0 if terminated else 0.0
        ptr = (ptr + 1) % max_steps
        size = min(size + 1, max_steps)
        obs = env.reset()[0] if (terminated or truncated) else next_obs

        if step >= 1000:
            idx = np.random.randint(0, size, size=128)
            bo = torch.as_tensor(buf_o[idx])
            ba = torch.as_tensor(buf_a[idx])
            br = torch.as_tensor(buf_r[idx])
            bno = torch.as_tensor(buf_no[idx])
            bd = torch.as_tensor(buf_d[idx])

            with torch.no_grad():
                na = td3_target_actions(actor_t(bno), noise_std=0.2 * max_act, noise_clip=0.5 * max_act, action_low=-max_act, action_high=max_act)
                target = td3_critic_targets(br, bd, q1_t(bno, na), q2_t(bno, na), gamma=0.99)

            q_loss = F.mse_loss(q1(bo, ba), target) + F.mse_loss(q2(bo, ba), target)
            opt_q.zero_grad()
            q_loss.backward()
            opt_q.step()

            if step % 2 == 0:
                a_loss = -q1(bo, actor(bo)).mean()
                opt_a.zero_grad()
                a_loss.backward()
                opt_a.step()

                with torch.no_grad():
                    for p, pt in zip(actor.parameters(), actor_t.parameters()):
                        pt.mul_(0.995).add_(p, alpha=0.005)
                    for p, pt in zip(q1.parameters(), q1_t.parameters()):
                        pt.mul_(0.995).add_(p, alpha=0.005)
                    for p, pt in zip(q2.parameters(), q2_t.parameters()):
                        pt.mul_(0.995).add_(p, alpha=0.005)

    eval_returns = []
    for ep in range(10):
        o, _ = env.reset(seed=seed + 1000 + ep)
        ep_ret = 0.0
        done = False
        while not done:
            with torch.no_grad():
                a = actor(torch.as_tensor(o, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()
            o, r, term, trunc, _ = env.step(a)
            ep_ret += float(r)
            done = term or trunc
        eval_returns.append(ep_ret)
    env.close()
    return float(np.mean(eval_returns))

"""Reference solution for rl_02_sac_continuous."""

import random
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def squashed_gaussian_sample_and_log_prob(
    mean: torch.Tensor,
    log_std: torch.Tensor,
    action_scale: float = 1.0,
    action_bias: float = 0.0,
    eps: float = 1e-6,
    noise: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    std = torch.exp(log_std)
    if noise is None:
        noise = torch.randn_like(mean)
    u = mean + std * noise
    y = torch.tanh(u)
    action = y * action_scale + action_bias
    dist = torch.distributions.Normal(mean, std)
    log_prob = (dist.log_prob(u) - torch.log(action_scale * (1.0 - y.pow(2)) + eps)).sum(dim=-1)
    return action, log_prob


def sac_critic_target(
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    next_q1: torch.Tensor,
    next_q2: torch.Tensor,
    next_log_prob: torch.Tensor,
    alpha: float,
    gamma: float = 0.99,
) -> torch.Tensor:
    return rewards + gamma * (1.0 - terminated) * (torch.min(next_q1, next_q2) - alpha * next_log_prob)


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, action_scale: float, action_bias: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.mean = nn.Linear(128, act_dim)
        self.log_std = nn.Linear(128, act_dim)
        self.action_scale = action_scale
        self.action_bias = action_bias

    def forward(self, obs: torch.Tensor):
        h = self.net(obs)
        return self.mean(h), torch.clamp(self.log_std(h), -5.0, 2.0)

    def sample(self, obs: torch.Tensor):
        m, ls = self.forward(obs)
        return squashed_gaussian_sample_and_log_prob(m, ls, self.action_scale, self.action_bias)


class QNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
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
    action_scale = float((env.action_space.high[0] - env.action_space.low[0]) / 2.0)
    action_bias = float((env.action_space.high[0] + env.action_space.low[0]) / 2.0)

    actor = Actor(obs_dim, act_dim, action_scale, action_bias)
    q1, q2 = QNet(obs_dim, act_dim), QNet(obs_dim, act_dim)
    q1_t, q2_t = QNet(obs_dim, act_dim), QNet(obs_dim, act_dim)
    q1_t.load_state_dict(q1.state_dict())
    q2_t.load_state_dict(q2.state_dict())

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=1e-3)

    target_entropy = -float(act_dim)
    log_alpha = torch.tensor(0.0, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=3e-4)

    cap = max_steps
    buf_o = np.zeros((cap, obs_dim), dtype=np.float32)
    buf_a = np.zeros((cap, act_dim), dtype=np.float32)
    buf_r = np.zeros(cap, dtype=np.float32)
    buf_no = np.zeros((cap, obs_dim), dtype=np.float32)
    buf_d = np.zeros(cap, dtype=np.float32)
    size = 0
    ptr = 0

    obs, _ = env.reset(seed=seed)
    for step in range(max_steps):
        if step < 1000:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                a_t, _ = actor.sample(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
                action = a_t.squeeze(0).numpy()

        next_obs, reward, terminated, truncated, _ = env.step(action)
        buf_o[ptr] = obs
        buf_a[ptr] = action
        buf_r[ptr] = float(reward)
        buf_no[ptr] = next_obs
        buf_d[ptr] = 1.0 if terminated else 0.0
        ptr = (ptr + 1) % cap
        size = min(size + 1, cap)
        obs = env.reset()[0] if (terminated or truncated) else next_obs

        if step >= 1000:
            idx = np.random.randint(0, size, size=128)
            bo = torch.as_tensor(buf_o[idx])
            ba = torch.as_tensor(buf_a[idx])
            br = torch.as_tensor(buf_r[idx])
            bno = torch.as_tensor(buf_no[idx])
            bd = torch.as_tensor(buf_d[idx])
            alpha = log_alpha.exp().item()

            with torch.no_grad():
                na, nlp = actor.sample(bno)
                target = sac_critic_target(br, bd, q1_t(bno, na), q2_t(bno, na), nlp, alpha, gamma=0.99)

            q_loss = F.mse_loss(q1(bo, ba), target) + F.mse_loss(q2(bo, ba), target)
            opt_q.zero_grad()
            q_loss.backward()
            opt_q.step()

            pa, plp = actor.sample(bo)
            q_pi = torch.min(q1(bo, pa), q2(bo, pa))
            a_loss = (alpha * plp - q_pi).mean()
            opt_a.zero_grad()
            a_loss.backward()
            opt_a.step()

            alpha_loss = -(log_alpha.exp() * (plp.detach() + target_entropy)).mean()
            opt_alpha.zero_grad()
            alpha_loss.backward()
            opt_alpha.step()

            with torch.no_grad():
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
                m, _ = actor.forward(torch.as_tensor(o, dtype=torch.float32).unsqueeze(0))
                a = (torch.tanh(m) * action_scale + action_bias).squeeze(0).numpy()
            o, r, term, trunc, _ = env.step(a)
            ep_ret += float(r)
            done = term or trunc
        eval_returns.append(ep_ret)
    env.close()
    return float(np.mean(eval_returns))

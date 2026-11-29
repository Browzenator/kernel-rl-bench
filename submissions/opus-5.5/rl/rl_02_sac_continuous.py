import random

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


# ---------------------------------------------------------------------------
# 1. Tanh-squashed Gaussian sampling with exact Jacobian correction
# ---------------------------------------------------------------------------
def squashed_gaussian_sample_and_log_prob(mean, log_std, action_scale=1.0, action_bias=0.0,
                                          eps=1e-6, noise=None):
    std = torch.exp(log_std)
    if noise is None:
        noise = torch.randn_like(mean)
    u = mean + std * noise
    y = torch.tanh(u)
    action = y * action_scale + action_bias
    log_prob = (Normal(mean, std).log_prob(u)
                - torch.log(action_scale * (1.0 - y.pow(2)) + eps)).sum(dim=-1)
    return action, log_prob


# ---------------------------------------------------------------------------
# 2. Soft twin-Q Bellman target
# ---------------------------------------------------------------------------
def sac_critic_target(rewards, terminated, next_q1, next_q2, next_log_prob, alpha, gamma=0.99):
    return rewards + gamma * (1.0 - terminated) * (torch.min(next_q1, next_q2) - alpha * next_log_prob)


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------
LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, action_scale, action_bias, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU())
        self.mean = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)
        self.register_buffer("action_scale", torch.as_tensor(action_scale, dtype=torch.float32))
        self.register_buffer("action_bias", torch.as_tensor(action_bias, dtype=torch.float32))

    def forward(self, obs):
        h = self.net(obs)
        mean = self.mean(h)
        log_std = torch.tanh(self.log_std(h))
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1.0)
        return mean, log_std

    def sample(self, obs):
        mean, log_std = self(obs)
        return squashed_gaussian_sample_and_log_prob(mean, log_std, self.action_scale, self.action_bias)

    def deterministic(self, obs):
        mean, _ = self(obs)
        return torch.tanh(mean) * self.action_scale + self.action_bias


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()

        def mlp():
            return nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

        self.q1 = mlp()
        self.q2 = mlp()

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, capacity):
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.term = np.zeros(capacity, dtype=np.float32)
        self.capacity, self.ptr, self.size = capacity, 0, 0

    def add(self, o, a, r, o2, d):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i], self.term[i] = o, a, r, o2, d
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        idx = rng.integers(0, self.size, size=batch_size)
        return (torch.as_tensor(self.obs[idx]), torch.as_tensor(self.act[idx]),
                torch.as_tensor(self.rew[idx]), torch.as_tensor(self.next_obs[idx]),
                torch.as_tensor(self.term[idx]))


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# 3. Full SAC training on Pendulum-v1
# ---------------------------------------------------------------------------
def train_pendulum(seed: int = 0, max_steps: int = 12000) -> float:
    _set_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)

    env = gym.make("Pendulum-v1")
    env.action_space.seed(seed)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    high, low = env.action_space.high, env.action_space.low
    action_scale = (high - low) / 2.0
    action_bias = (high + low) / 2.0

    gamma, tau = 0.99, 0.005
    batch_size = 256
    learning_starts = min(1000, max(1, max_steps // 10))
    hidden = 256

    actor = Actor(obs_dim, act_dim, action_scale, action_bias, hidden)
    critic = Critic(obs_dim, act_dim, hidden)
    critic_targ = Critic(obs_dim, act_dim, hidden)
    critic_targ.load_state_dict(critic.state_dict())
    for p in critic_targ.parameters():
        p.requires_grad_(False)

    actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3)
    log_alpha = torch.zeros(1, requires_grad=True)
    alpha_opt = torch.optim.Adam([log_alpha], lr=1e-3)
    target_entropy = -float(act_dim)

    buf = ReplayBuffer(obs_dim, act_dim, max(max_steps, 1))

    obs, _ = env.reset(seed=seed)
    for step in range(max_steps):
        if step < learning_starts:
            act = env.action_space.sample()
        else:
            with torch.no_grad():
                a, _ = actor.sample(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            act = a.squeeze(0).numpy()
        next_obs, rew, terminated, truncated, _ = env.step(act)
        buf.add(obs, act, rew, next_obs, float(terminated))
        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset()

        if step + 1 >= learning_starts and buf.size >= batch_size:
            o, a, r, o2, d = buf.sample(batch_size, rng)
            alpha = log_alpha.exp().detach()

            with torch.no_grad():
                a2, logp2 = actor.sample(o2)
                tq1, tq2 = critic_targ(o2, a2)
                y = sac_critic_target(r, d, tq1, tq2, logp2, alpha, gamma)
            q1, q2 = critic(o, a)
            critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            critic_opt.zero_grad()
            critic_loss.backward()
            critic_opt.step()

            pi, logp = actor.sample(o)
            for p in critic.parameters():
                p.requires_grad_(False)
            pq1, pq2 = critic(o, pi)
            for p in critic.parameters():
                p.requires_grad_(True)
            actor_loss = (alpha * logp - torch.min(pq1, pq2)).mean()
            actor_opt.zero_grad()
            actor_loss.backward()
            actor_opt.step()

            alpha_loss = -(log_alpha * (logp.detach() + target_entropy)).mean()
            alpha_opt.zero_grad()
            alpha_loss.backward()
            alpha_opt.step()

            with torch.no_grad():
                for p, tp in zip(critic.parameters(), critic_targ.parameters()):
                    tp.mul_(1.0 - tau).add_(tau * p)
    env.close()

    # Deterministic evaluation over 10 fresh episodes
    eval_env = gym.make("Pendulum-v1")
    returns = []
    for ep in range(10):
        o, _ = eval_env.reset(seed=seed + 10_000 + ep)
        done, ep_ret = False, 0.0
        while not done:
            with torch.no_grad():
                a = actor.deterministic(torch.as_tensor(o, dtype=torch.float32).unsqueeze(0))
            o, r, term, trunc, _ = eval_env.step(a.squeeze(0).numpy())
            ep_ret += float(r)
            done = term or trunc
        returns.append(ep_ret)
    eval_env.close()
    return float(np.mean(returns))


if __name__ == "__main__":
    print(train_pendulum(seed=0, max_steps=12000))

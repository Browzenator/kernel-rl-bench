"""Soft Actor-Critic (SAC) with a tanh-squashed Gaussian policy on Pendulum-v1.

Single-file, self-contained implementation (PyTorch + NumPy + Gymnasium).
"""

import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
from torch.distributions import Normal

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


# --------------------------------------------------------------------------- #
# Core math (unit-tested API)
# --------------------------------------------------------------------------- #
def squashed_gaussian_sample_and_log_prob(
    mean,
    log_std,
    action_scale=1.0,
    action_bias=0.0,
    eps=1e-6,
    noise=None,
):
    """Reparameterized tanh-squashed Gaussian sample with exact Jacobian correction.

    Returns (action, log_prob): action has the shape of `mean`,
    log_prob has shape `mean.shape[:-1]`.
    """
    std = torch.exp(log_std)
    if noise is None:
        noise = torch.randn_like(mean)
    u = mean + std * noise  # rsample: keeps gradients w.r.t. mean and log_std
    y = torch.tanh(u)
    action = y * action_scale + action_bias
    log_prob = (
        Normal(mean, std).log_prob(u)
        - torch.log(action_scale * (1.0 - y.pow(2)) + eps)
    ).sum(dim=-1)
    return action, log_prob


def sac_critic_target(
    rewards,
    terminated,
    next_q1,
    next_q2,
    next_log_prob,
    alpha,
    gamma=0.99,
):
    """Soft twin-Q Bellman target."""
    return rewards + gamma * (1.0 - terminated) * (
        torch.min(next_q1, next_q2) - alpha * next_log_prob
    )


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #
class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.mean_head = nn.Linear(hidden, act_dim)
        self.log_std_head = nn.Linear(hidden, act_dim)

    def forward(self, obs):
        h = F.relu(self.fc1(obs))
        h = F.relu(self.fc2(h))
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std


class QNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim + act_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, obs, act):
        h = F.relu(self.fc1(torch.cat([obs, act], dim=-1)))
        h = F.relu(self.fc2(h))
        return self.out(h).squeeze(-1)


# --------------------------------------------------------------------------- #
# Replay buffer
# --------------------------------------------------------------------------- #
class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, capacity, rng):
        capacity = max(int(capacity), 1)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity,), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.term = np.zeros((capacity,), dtype=np.float32)
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.rng = rng

    def add(self, obs, act, rew, next_obs, terminated):
        i = self.ptr
        self.obs[i] = obs
        self.act[i] = act
        self.rew[i] = rew
        self.next_obs[i] = next_obs
        self.term[i] = float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.act[idx]),
            torch.from_numpy(self.rew[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.term[idx]),
        )


# --------------------------------------------------------------------------- #
# SAC agent
# --------------------------------------------------------------------------- #
class SACAgent:
    def __init__(
        self,
        obs_dim,
        act_dim,
        action_scale,
        action_bias,
        hidden=256,
        lr=1e-3,
        gamma=0.99,
        tau=0.005,
        init_alpha=0.2,
        target_entropy=None,
    ):
        self.gamma = gamma
        self.tau = tau
        self.action_scale = torch.as_tensor(action_scale, dtype=torch.float32)
        self.action_bias = torch.as_tensor(action_bias, dtype=torch.float32)

        self.actor = Actor(obs_dim, act_dim, hidden)
        self.q1 = QNetwork(obs_dim, act_dim, hidden)
        self.q2 = QNetwork(obs_dim, act_dim, hidden)
        self.q1_target = QNetwork(obs_dim, act_dim, hidden)
        self.q2_target = QNetwork(obs_dim, act_dim, hidden)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        for p in list(self.q1_target.parameters()) + list(self.q2_target.parameters()):
            p.requires_grad_(False)

        self.critic_params = list(self.q1.parameters()) + list(self.q2.parameters())
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic_params, lr=lr)

        # Automatic entropy-temperature tuning.
        self.target_entropy = (
            -float(act_dim) if target_entropy is None else float(target_entropy)
        )
        self.log_alpha = torch.tensor(
            math.log(init_alpha), dtype=torch.float32, requires_grad=True
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

    @property
    def alpha(self):
        return self.log_alpha.detach().exp()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        mean, log_std = self.actor(obs_t)
        if deterministic:
            action = torch.tanh(mean) * self.action_scale + self.action_bias
        else:
            action, _ = squashed_gaussian_sample_and_log_prob(
                mean, log_std, self.action_scale, self.action_bias
            )
        return action.squeeze(0).numpy().astype(np.float32)

    def update(self, batch):
        obs, act, rew, next_obs, term = batch
        alpha = self.alpha

        # ---- Critic update ------------------------------------------------ #
        with torch.no_grad():
            next_mean, next_log_std = self.actor(next_obs)
            next_act, next_logp = squashed_gaussian_sample_and_log_prob(
                next_mean, next_log_std, self.action_scale, self.action_bias
            )
            target = sac_critic_target(
                rew,
                term,
                self.q1_target(next_obs, next_act),
                self.q2_target(next_obs, next_act),
                next_logp,
                alpha,
                self.gamma,
            )
        q1_loss = F.mse_loss(self.q1(obs, act), target)
        q2_loss = F.mse_loss(self.q2(obs, act), target)
        critic_loss = q1_loss + q2_loss
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        # ---- Actor update ------------------------------------------------- #
        for p in self.critic_params:
            p.requires_grad_(False)
        mean, log_std = self.actor(obs)
        new_act, logp = squashed_gaussian_sample_and_log_prob(
            mean, log_std, self.action_scale, self.action_bias
        )
        q_new = torch.min(self.q1(obs, new_act), self.q2(obs, new_act))
        actor_loss = (alpha * logp - q_new).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        for p in self.critic_params:
            p.requires_grad_(True)

        # ---- Temperature update ------------------------------------------- #
        alpha_loss = -(
            self.log_alpha * (logp.detach() + self.target_entropy).mean()
        )
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        # ---- Polyak averaging of target critics --------------------------- #
        with torch.no_grad():
            for net, tgt in ((self.q1, self.q1_target), (self.q2, self.q2_target)):
                for p, tp in zip(net.parameters(), tgt.parameters()):
                    tp.mul_(1.0 - self.tau).add_(p, alpha=self.tau)


# --------------------------------------------------------------------------- #
# Training entry point
# --------------------------------------------------------------------------- #
def train_pendulum(seed: int = 0, max_steps: int = 12000) -> float:
    """Train SAC on Pendulum-v1 for at most `max_steps` env steps.

    Returns the mean return of the deterministic policy over 10 fresh episodes.
    """
    seed = int(seed)
    max_steps = max(int(max_steps), 0)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    env = gym.make("Pendulum-v1")
    env.action_space.seed(seed)

    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(env.action_space.shape))
    high = np.asarray(env.action_space.high, dtype=np.float32)
    low = np.asarray(env.action_space.low, dtype=np.float32)
    action_scale = (high - low) / 2.0
    action_bias = (high + low) / 2.0

    agent = SACAgent(
        obs_dim,
        act_dim,
        action_scale,
        action_bias,
        hidden=128,
        lr=1e-3,
        gamma=0.99,
        tau=0.005,
    )
    buffer = ReplayBuffer(obs_dim, act_dim, max_steps, rng)

    batch_size = 256
    start_steps = min(1000, max(max_steps // 10, 1))

    obs, _ = env.reset(seed=seed)
    for step in range(max_steps):
        if step < start_steps:
            action = env.action_space.sample()
        else:
            action = agent.act(obs, deterministic=False)
        action = np.clip(action, low, high).astype(np.float32)

        next_obs, reward, terminated, truncated, _ = env.step(action)
        # Bootstrapping is cut only on true termination, never on time-limit truncation.
        buffer.add(obs, action, float(reward), next_obs, terminated)
        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset()

        if step >= start_steps and buffer.size >= batch_size:
            agent.update(buffer.sample(batch_size))
    env.close()

    # ---- Deterministic evaluation over 10 fresh episodes ------------------ #
    eval_env = gym.make("Pendulum-v1")
    returns = []
    for ep in range(10):
        o, _ = eval_env.reset(seed=seed + 10_000 + ep)
        done = False
        ep_ret = 0.0
        while not done:
            a = agent.act(o, deterministic=True)
            a = np.clip(a, low, high).astype(np.float32)
            o, r, term, trunc, _ = eval_env.step(a)
            ep_ret += float(r)
            done = bool(term or trunc)
        returns.append(ep_ret)
    eval_env.close()

    return float(np.mean(returns))


if __name__ == "__main__":
    print(f"mean eval return: {train_pendulum(seed=0, max_steps=12000):.2f}")

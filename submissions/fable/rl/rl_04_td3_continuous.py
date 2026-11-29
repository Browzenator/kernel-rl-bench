"""Twin Delayed DDPG (TD3) on Pendulum-v1 -- single-file, CPU-friendly implementation."""

import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym


# --------------------------------------------------------------------------- #
# Core TD3 math (unit-tested functions)
# --------------------------------------------------------------------------- #
def td3_target_actions(next_actions, noise_std=0.2, noise_clip=0.5,
                       action_low=-1.0, action_high=1.0, noise=None):
    """Target policy smoothing: a' = clip(mu'(s') + clip(eps, -c, c), low, high)."""
    if noise is None:
        noise = torch.randn_like(next_actions) * noise_std
    clipped_noise = torch.clamp(noise, -noise_clip, noise_clip)
    return torch.clamp(next_actions + clipped_noise, action_low, action_high)


def td3_critic_targets(rewards, terminated, next_q1, next_q2, gamma=0.99):
    """Clipped double-Q target: y = r + gamma * (1 - done) * min(Q1', Q2')."""
    return rewards + gamma * (1.0 - terminated) * torch.min(next_q1, next_q2)


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #
class Actor(nn.Module):
    """Deterministic policy; outputs normalized actions in [-1, 1]."""

    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, obs):
        return torch.tanh(self.net(obs))


class Critic(nn.Module):
    """Twin Q-networks; each returns shape (B,)."""

    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.q1_net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.q2_net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1_net(x).squeeze(-1), self.q2_net(x).squeeze(-1)

    def q1(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1_net(x).squeeze(-1)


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
# TD3 agent
# --------------------------------------------------------------------------- #
class TD3Agent:
    """TD3 with target policy smoothing, clipped double-Q, delayed actor/target updates.

    Actions are handled in a normalized [-1, 1] space; scale by the env's
    action bound when stepping the environment.
    """

    def __init__(self, obs_dim, act_dim, hidden=256, actor_lr=1e-3, critic_lr=1e-3,
                 gamma=0.99, tau=0.005, policy_noise=0.2, noise_clip=0.5,
                 policy_delay=2):
        self.actor = Actor(obs_dim, act_dim, hidden)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic = Critic(obs_dim, act_dim, hidden)
        self.critic_target = copy.deepcopy(self.critic)
        for p in self.actor_target.parameters():
            p.requires_grad_(False)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.gamma = gamma
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_delay = policy_delay
        self.total_updates = 0

    @torch.no_grad()
    def act(self, obs):
        """Deterministic normalized action for a single observation."""
        obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
        return self.actor(obs_t).squeeze(0).numpy()

    def _soft_update(self, online, target):
        with torch.no_grad():
            for p, tp in zip(online.parameters(), target.parameters()):
                tp.mul_(1.0 - self.tau).add_(p, alpha=self.tau)

    def update(self, obs, act, rew, next_obs, term):
        self.total_updates += 1

        # ---- critic update (every step) ----
        with torch.no_grad():
            next_act = td3_target_actions(
                self.actor_target(next_obs),
                noise_std=self.policy_noise,
                noise_clip=self.noise_clip,
                action_low=-1.0,
                action_high=1.0,
            )
            next_q1, next_q2 = self.critic_target(next_obs, next_act)
            target = td3_critic_targets(rew, term, next_q1, next_q2, self.gamma)

        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        # ---- delayed actor + target updates ----
        if self.total_updates % self.policy_delay == 0:
            for p in self.critic.parameters():
                p.requires_grad_(False)
            actor_loss = -self.critic.q1(obs, self.actor(obs)).mean()
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_opt.step()
            for p in self.critic.parameters():
                p.requires_grad_(True)

            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic, self.critic_target)


# --------------------------------------------------------------------------- #
# Training entry point
# --------------------------------------------------------------------------- #
def train_pendulum(seed: int = 0, max_steps: int = 12000) -> float:
    """Train TD3 on Pendulum-v1 for at most `max_steps` env steps; return mean eval return."""
    seed = int(seed)
    max_steps = int(max_steps)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)

    env = gym.make("Pendulum-v1")
    env.action_space.seed(seed)
    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    max_action = float(env.action_space.high[0])

    agent = TD3Agent(obs_dim, act_dim)
    buffer = ReplayBuffer(obs_dim, act_dim, max_steps, rng)

    batch_size = 256
    start_steps = min(1000, max(max_steps // 10, 1))
    explore_noise = 0.1  # std in normalized action space

    obs, _ = env.reset(seed=seed)
    for step in range(max_steps):
        if step < start_steps:
            action = rng.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
        else:
            action = agent.act(obs)
            action = action + rng.normal(0.0, explore_noise, size=act_dim)
            action = np.clip(action, -1.0, 1.0).astype(np.float32)

        next_obs, reward, terminated, truncated, _ = env.step(action * max_action)
        # Bootstrap through time-limit truncation: only true termination cuts the target.
        buffer.add(obs, action, reward, next_obs, terminated)
        obs = next_obs

        if terminated or truncated:
            obs, _ = env.reset()

        if step >= start_steps and buffer.size >= batch_size:
            agent.update(*buffer.sample(batch_size))
    env.close()

    # ---- deterministic evaluation over 10 fresh episodes ----
    eval_env = gym.make("Pendulum-v1")
    returns = []
    for ep in range(10):
        o, _ = eval_env.reset(seed=seed + 10_000 + ep)
        done = False
        ep_ret = 0.0
        while not done:
            a = agent.act(o) * max_action
            o, r, term, trunc, _ = eval_env.step(a)
            ep_ret += float(r)
            done = term or trunc
        returns.append(ep_ret)
    eval_env.close()

    return float(np.mean(returns))


if __name__ == "__main__":
    print(f"Mean evaluation return: {train_pendulum(seed=0, max_steps=12000):.2f}")

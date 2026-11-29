import random

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def td3_target_actions(
    next_actions,
    noise_std=0.2,
    noise_clip=0.5,
    action_low=-1.0,
    action_high=1.0,
    noise=None,
) -> torch.Tensor:
    if noise is None:
        noise = torch.randn_like(next_actions) * noise_std
    clipped_noise = torch.clamp(noise, -noise_clip, noise_clip)
    return torch.clamp(next_actions + clipped_noise, action_low, action_high)


def td3_critic_targets(
    rewards, terminated, next_q1, next_q2, gamma=0.99
) -> torch.Tensor:
    return rewards + gamma * (1.0 - terminated) * torch.min(next_q1, next_q2)


class _Actor(nn.Module):
    def __init__(self, obs_dim, action_dim, action_limit):
        super().__init__()
        self.action_limit = action_limit
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Tanh(),
        )

    def forward(self, obs):
        return self.action_limit * self.net(obs)


class _Critic(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, obs, actions):
        return self.net(torch.cat((obs, actions), dim=-1)).squeeze(-1)


class _ReplayBuffer:
    def __init__(self, capacity, obs_dim, action_dim):
        self.obs = np.empty((capacity, obs_dim), dtype=np.float32)
        self.actions = np.empty((capacity, action_dim), dtype=np.float32)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.next_obs = np.empty_like(self.obs)
        self.terminated = np.empty(capacity, dtype=np.float32)
        self.capacity = capacity
        self.position = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.position
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.terminated[i] = terminated
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        indices = rng.integers(self.size, size=batch_size)
        return tuple(
            torch.from_numpy(field[indices])
            for field in (
                self.obs, self.actions, self.rewards, self.next_obs, self.terminated
            )
        )


@torch.no_grad()
def _act(actor, obs):
    return actor(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()


@torch.no_grad()
def _update_target(target, online, tau):
    for target_param, online_param in zip(target.parameters(), online.parameters()):
        target_param.lerp_(online_param, tau)


def train_pendulum(seed: int = 0, max_steps: int = 12000) -> float:
    from copy import deepcopy

    if max_steps < 0:
        raise ValueError("max_steps must be nonnegative")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    env = gym.make("Pendulum-v1")
    eval_env = gym.make("Pendulum-v1")
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        env.action_space.seed(seed)
        obs, _ = env.reset(seed=seed)
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        action_limit = float(env.action_space.high[0])

        actor = _Actor(obs_dim, action_dim, action_limit)
        critics = nn.ModuleList([_Critic(obs_dim, action_dim) for _ in range(2)])
        target_actor = deepcopy(actor).requires_grad_(False)
        target_critics = deepcopy(critics).requires_grad_(False)
        actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
        critic_opt = torch.optim.Adam(critics.parameters(), lr=1e-3)

        replay = _ReplayBuffer(max(1, min(max_steps, 100_000)), obs_dim, action_dim)
        warmup = 1000
        batch_size = 128
        updates = 0

        for step in range(max_steps):
            if step < warmup:
                action = env.action_space.sample()
            else:
                noise = rng.normal(0.0, 0.1 * action_limit, size=action_dim)
                action = np.clip(
                    _act(actor, obs) + noise, -action_limit, action_limit
                ).astype(np.float32)

            next_obs, reward, terminated, truncated, _ = env.step(action)
            replay.add(obs, action, reward, next_obs, terminated)
            if terminated or truncated:
                obs, _ = env.reset()
            else:
                obs = next_obs

            if replay.size < warmup:
                continue

            states, actions, rewards, next_states, terminals = replay.sample(
                batch_size, rng
            )
            with torch.no_grad():
                next_actions = td3_target_actions(
                    target_actor(next_states),
                    noise_std=0.2 * action_limit,
                    noise_clip=0.5 * action_limit,
                    action_low=-action_limit,
                    action_high=action_limit,
                )
                targets = td3_critic_targets(
                    rewards,
                    terminals,
                    target_critics[0](next_states, next_actions),
                    target_critics[1](next_states, next_actions),
                )

            critic_loss = F.mse_loss(critics[0](states, actions), targets)
            critic_loss = critic_loss + F.mse_loss(critics[1](states, actions), targets)
            critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            critic_opt.step()

            updates += 1
            if updates % 2 == 0:
                critics[0].requires_grad_(False)
                actor_loss = -critics[0](states, actor(states)).mean()
                actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                actor_opt.step()
                critics[0].requires_grad_(True)

                _update_target(target_actor, actor, tau=0.005)
                _update_target(target_critics, critics, tau=0.005)

        actor.eval()
        returns = []
        for episode in range(10):
            obs, _ = eval_env.reset(seed=seed + 100_000 + episode)
            episode_return = 0.0
            while True:
                obs, reward, terminated, truncated, _ = eval_env.step(_act(actor, obs))
                episode_return += float(reward)
                if terminated or truncated:
                    break
            returns.append(episode_return)
        return float(np.mean(returns))
    finally:
        env.close()
        eval_env.close()
        torch.set_num_threads(previous_threads)

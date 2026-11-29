import math
import random

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F


def squashed_gaussian_sample_and_log_prob(
    mean, log_std, action_scale=1.0, action_bias=0.0, eps=1e-6, noise=None
) -> tuple[torch.Tensor, torch.Tensor]:
    std = torch.exp(log_std)
    if noise is None:
        noise = torch.randn_like(mean)

    u = mean + std * noise
    y = torch.tanh(u)
    action = y * action_scale + action_bias
    log_prob = (
        Normal(mean, std).log_prob(u)
        - torch.log(action_scale * (1.0 - y.pow(2)) + eps)
    ).sum(dim=-1)
    return action, log_prob


def sac_critic_target(
    rewards, terminated, next_q1, next_q2, next_log_prob, alpha, gamma=0.99
) -> torch.Tensor:
    soft_value = torch.minimum(next_q1, next_q2) - alpha * next_log_prob
    return rewards + gamma * (1.0 - terminated.to(rewards.dtype)) * soft_value


class _Actor(nn.Module):
    def __init__(self, obs_dim, action_low, action_high):
        super().__init__()
        action_dim = len(action_low)
        self.features = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.mean = nn.Linear(128, action_dim)
        self.log_std = nn.Linear(128, action_dim)
        self.register_buffer(
            "action_scale", torch.as_tensor((action_high - action_low) / 2)
        )
        self.register_buffer(
            "action_bias", torch.as_tensor((action_high + action_low) / 2)
        )

    def sample(self, obs):
        features = self.features(obs)
        return squashed_gaussian_sample_and_log_prob(
            self.mean(features),
            self.log_std(features).clamp(-5.0, 2.0),
            self.action_scale,
            self.action_bias,
        )

    def deterministic(self, obs):
        mean = self.mean(self.features(obs))
        return torch.tanh(mean) * self.action_scale + self.action_bias


class _TwinCritic(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()

        def make_q():
            return nn.Sequential(
                nn.Linear(obs_dim + action_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, 1),
            )

        self.q1 = make_q()
        self.q2 = make_q()

    def forward(self, obs, action):
        inputs = torch.cat((obs, action), dim=-1)
        return self.q1(inputs).squeeze(-1), self.q2(inputs).squeeze(-1)


class _ReplayBuffer:
    def __init__(self, capacity, obs_dim, action_dim, rng):
        self.obs = np.empty((capacity, obs_dim), dtype=np.float32)
        self.action = np.empty((capacity, action_dim), dtype=np.float32)
        self.reward = np.empty(capacity, dtype=np.float32)
        self.next_obs = np.empty_like(self.obs)
        self.terminated = np.empty(capacity, dtype=np.float32)
        self.rng = rng
        self.size = 0
        self.position = 0

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.position
        self.obs[i] = obs
        self.action[i] = action
        self.reward[i] = reward
        self.next_obs[i] = next_obs
        self.terminated[i] = terminated
        self.position = (i + 1) % len(self.reward)
        self.size = min(self.size + 1, len(self.reward))

    def sample(self, batch_size):
        indices = self.rng.integers(self.size, size=batch_size)
        return tuple(
            torch.from_numpy(field[indices])
            for field in (
                self.obs, self.action, self.reward, self.next_obs, self.terminated
            )
        )


def train_pendulum(seed: int = 0, max_steps: int = 12000) -> float:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    env = gym.make("Pendulum-v1")
    eval_env = gym.make("Pendulum-v1")

    try:
        env.action_space.seed(seed)
        obs, _ = env.reset(seed=seed)
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        actor = _Actor(obs_dim, env.action_space.low, env.action_space.high)
        critic = _TwinCritic(obs_dim, action_dim)
        target = _TwinCritic(obs_dim, action_dim)
        target.load_state_dict(critic.state_dict())
        target.requires_grad_(False)

        actor_optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
        critic_optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)
        log_alpha = torch.tensor(math.log(0.2), requires_grad=True)
        alpha_optimizer = torch.optim.Adam([log_alpha], lr=3e-4)
        target_entropy = -float(action_dim)

        replay = _ReplayBuffer(
            max(1, min(max_steps, 100_000)), obs_dim, action_dim, rng
        )
        warmup = 512
        batch_size = 128

        for step in range(max_steps):
            if step < warmup:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = actor.sample(torch.from_numpy(obs))[0].numpy()

            next_obs, reward, terminated, truncated, _ = env.step(action)
            # A time limit ends collection but still permits bootstrapping.
            replay.add(obs, action, reward, next_obs, terminated)
            if terminated or truncated:
                obs, _ = env.reset()
            else:
                obs = next_obs

            if replay.size < warmup:
                continue

            states, actions, rewards, next_states, terminals = replay.sample(batch_size)
            with torch.no_grad():
                alpha = log_alpha.exp()
                next_actions, next_log_prob = actor.sample(next_states)
                next_q1, next_q2 = target(next_states, next_actions)
                targets = sac_critic_target(
                    rewards, terminals, next_q1, next_q2, next_log_prob, alpha
                )

            q1, q2 = critic(states, actions)
            critic_loss = F.mse_loss(q1, targets) + F.mse_loss(q2, targets)
            critic_optimizer.zero_grad(set_to_none=True)
            critic_loss.backward()
            critic_optimizer.step()

            critic.requires_grad_(False)
            sampled_actions, log_prob = actor.sample(states)
            policy_q1, policy_q2 = critic(states, sampled_actions)
            actor_loss = (alpha * log_prob - torch.minimum(policy_q1, policy_q2)).mean()
            actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            actor_optimizer.step()
            critic.requires_grad_(True)

            alpha_loss = -(log_alpha * (log_prob.detach() + target_entropy)).mean()
            alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            alpha_optimizer.step()

            with torch.no_grad():
                for target_param, param in zip(target.parameters(), critic.parameters()):
                    target_param.lerp_(param, 0.005)

        returns = []
        actor.eval()
        with torch.inference_mode():
            for episode in range(10):
                obs, _ = eval_env.reset(seed=seed + 100_000 + episode)
                episode_return = 0.0
                while True:
                    action = actor.deterministic(torch.from_numpy(obs)).numpy()
                    obs, reward, terminated, truncated, _ = eval_env.step(action)
                    episode_return += float(reward)
                    if terminated or truncated:
                        break
                returns.append(episode_return)
        return float(np.mean(returns))
    finally:
        env.close()
        eval_env.close()
        torch.set_num_threads(previous_threads)

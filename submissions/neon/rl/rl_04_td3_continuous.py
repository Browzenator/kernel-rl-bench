import random
from typing import Optional, Tuple, Union

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def td3_target_actions(
    next_actions: torch.Tensor,
    noise_std: float = 0.2,
    noise_clip: float = 0.5,
    action_low: Union[float, torch.Tensor] = -1.0,
    action_high: Union[float, torch.Tensor] = 1.0,
    noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply TD3 target policy smoothing to target actor actions."""
    if noise is None:
        noise = torch.randn_like(next_actions) * noise_std
    clipped_noise = torch.clamp(noise, -noise_clip, noise_clip)
    target_actions = next_actions + clipped_noise
    if isinstance(action_low, (int, float)) and isinstance(action_high, (int, float)):
        return torch.clamp(target_actions, min=action_low, max=action_high)
    low_t = torch.as_tensor(action_low, dtype=target_actions.dtype, device=target_actions.device)
    high_t = torch.as_tensor(action_high, dtype=target_actions.dtype, device=target_actions.device)
    return torch.clamp(target_actions, min=low_t, max=high_t)


def td3_critic_targets(
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    next_q1: torch.Tensor,
    next_q2: torch.Tensor,
    gamma: float = 0.99,
) -> torch.Tensor:
    """Compute TD3 clipped double-Q Bellman targets."""
    terminated_f = terminated.to(dtype=rewards.dtype)
    min_next_q = torch.min(next_q1, next_q2)
    return rewards + gamma * (1.0 - terminated_f) * min_next_q


class Actor(nn.Module):
    """Deterministic MLP actor mapping observations to bounded continuous actions."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),
        )
        action_scale = (action_high - action_low) / 2.0
        action_bias = (action_high + action_low) / 2.0
        self.register_buffer("action_scale", torch.as_tensor(action_scale, dtype=torch.float32))
        self.register_buffer("action_bias", torch.as_tensor(action_bias, dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs) * self.action_scale + self.action_bias


class TwinCritic(nn.Module):
    """Twin Q-networks for clipped double-Q learning in TD3."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.net2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([obs, actions], dim=-1)
        return self.net1(sa).squeeze(-1), self.net2(sa).squeeze(-1)

    def q1(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        sa = torch.cat([obs, actions], dim=-1)
        return self.net1(sa).squeeze(-1)


class ReplayBuffer:
    """Fixed-size FIFO replay buffer backed by preallocated NumPy arrays."""

    def __init__(self, obs_dim: int, act_dim: int, capacity: int) -> None:
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
    ) -> None:
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.terminated[self.ptr] = float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idxs = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idxs]).to(device),
            torch.from_numpy(self.actions[idxs]).to(device),
            torch.from_numpy(self.rewards[idxs]).to(device),
            torch.from_numpy(self.next_obs[idxs]).to(device),
            torch.from_numpy(self.terminated[idxs]).to(device),
        )


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _evaluate_policy(actor: Actor, seed: int, device: torch.device, episodes: int = 10) -> float:
    eval_env = gym.make("Pendulum-v1")
    actor.eval()
    returns = []
    try:
        for ep in range(episodes):
            obs, _ = eval_env.reset(seed=seed + 10000 + ep)
            done = False
            ep_return = 0.0
            while not done:
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    action = actor(obs_t).cpu().numpy()[0]
                obs, reward, terminated, truncated, _ = eval_env.step(action)
                ep_return += float(reward)
                done = terminated or truncated
            returns.append(ep_return)
    finally:
        eval_env.close()
    actor.train()
    return float(np.mean(returns))


def train_pendulum(seed: int = 0, max_steps: int = 12000) -> float:
    """Train TD3 from scratch on Pendulum-v1 and return mean evaluation return over 10 episodes."""
    _seed_everything(seed)
    device = torch.device("cpu")

    env = gym.make("Pendulum-v1")
    env.action_space.seed(seed)

    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    action_low_arr = env.action_space.low.astype(np.float32)
    action_high_arr = env.action_space.high.astype(np.float32)
    action_low = float(action_low_arr[0])
    action_high = float(action_high_arr[0])
    max_action = float(np.max(np.abs(action_high_arr)))

    # TD3 hyperparameters tuned for fast, reliable convergence on Pendulum-v1
    hidden_dim = 128
    gamma = 0.99
    tau = 0.005
    policy_delay = 2
    batch_size = 128
    actor_lr = 1e-3
    critic_lr = 1e-3
    expl_noise = 0.1 * max_action
    policy_noise = 0.2 * max_action
    noise_clip = 0.5 * max_action
    start_steps = min(1000, max_steps // 10)

    actor = Actor(obs_dim, act_dim, action_low_arr, action_high_arr, hidden_dim=hidden_dim).to(device)
    actor_target = Actor(obs_dim, act_dim, action_low_arr, action_high_arr, hidden_dim=hidden_dim).to(device)
    actor_target.load_state_dict(actor.state_dict())

    critic = TwinCritic(obs_dim, act_dim, hidden_dim=hidden_dim).to(device)
    critic_target = TwinCritic(obs_dim, act_dim, hidden_dim=hidden_dim).to(device)
    critic_target.load_state_dict(critic.state_dict())

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=actor_lr)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=critic_lr)

    replay_buffer = ReplayBuffer(obs_dim, act_dim, capacity=max(max_steps, 10000))

    obs, _ = env.reset(seed=seed)
    total_updates = 0

    try:
        for step in range(max_steps):
            if step < start_steps:
                action = env.action_space.sample().astype(np.float32)
            else:
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    action = actor(obs_t).cpu().numpy()[0]
                noise = np.random.normal(0.0, expl_noise, size=act_dim).astype(np.float32)
                action = np.clip(action + noise, action_low_arr, action_high_arr).astype(np.float32)

            next_obs, reward, terminated, truncated, _ = env.step(action)
            replay_buffer.add(obs, action, float(reward), next_obs, terminated)

            if terminated or truncated:
                obs, _ = env.reset()
            else:
                obs = next_obs

            if step >= start_steps and replay_buffer.size >= batch_size:
                total_updates += 1
                b_obs, b_actions, b_rewards, b_next_obs, b_terminated = replay_buffer.sample(
                    batch_size, device
                )

                with torch.no_grad():
                    next_actions = actor_target(b_next_obs)
                    smoothed_next_actions = td3_target_actions(
                        next_actions,
                        noise_std=policy_noise,
                        noise_clip=noise_clip,
                        action_low=action_low,
                        action_high=action_high,
                    )
                    next_q1, next_q2 = critic_target(b_next_obs, smoothed_next_actions)
                    target_q = td3_critic_targets(
                        b_rewards, b_terminated, next_q1, next_q2, gamma=gamma
                    )

                current_q1, current_q2 = critic(b_obs, b_actions)
                critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

                critic_optimizer.zero_grad()
                critic_loss.backward()
                critic_optimizer.step()

                if total_updates % policy_delay == 0:
                    for p in critic.parameters():
                        p.requires_grad_(False)

                    actor_loss = -critic.q1(b_obs, actor(b_obs)).mean()
                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    actor_optimizer.step()

                    for p in critic.parameters():
                        p.requires_grad_(True)

                    with torch.no_grad():
                        for param, target_param in zip(actor.parameters(), actor_target.parameters()):
                            target_param.data.mul_(1.0 - tau).add_(param.data, alpha=tau)
                        for param, target_param in zip(critic.parameters(), critic_target.parameters()):
                            target_param.data.mul_(1.0 - tau).add_(param.data, alpha=tau)
    finally:
        env.close()

    return _evaluate_policy(actor, seed=seed, device=device, episodes=10)

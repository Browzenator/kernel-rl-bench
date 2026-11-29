import copy
import random
from typing import Optional, Tuple, Union

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


def squashed_gaussian_sample_and_log_prob(
    mean: torch.Tensor,
    log_std: torch.Tensor,
    action_scale: Union[float, torch.Tensor] = 1.0,
    action_bias: Union[float, torch.Tensor] = 0.0,
    eps: float = 1e-6,
    noise: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reparameterized tanh-squashed Gaussian sampling with exact Jacobian log-prob correction."""
    if not isinstance(action_scale, (int, float, torch.Tensor)):
        action_scale = torch.as_tensor(action_scale, dtype=mean.dtype, device=mean.device)
    if not isinstance(action_bias, (int, float, torch.Tensor)):
        action_bias = torch.as_tensor(action_bias, dtype=mean.dtype, device=mean.device)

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
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    next_q1: torch.Tensor,
    next_q2: torch.Tensor,
    next_log_prob: torch.Tensor,
    alpha: Union[float, torch.Tensor],
    gamma: float = 0.99,
) -> torch.Tensor:
    """Compute the soft twin-Q Bellman backup target."""
    terminated_f = terminated.to(dtype=rewards.dtype)
    next_v = torch.min(next_q1, next_q2) - alpha * next_log_prob
    return rewards + gamma * (1.0 - terminated_f) * next_v


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 50000):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        terminated: float,
    ) -> None:
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.terminated[self.ptr] = terminated
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idxs = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idxs], dtype=torch.float32, device=device),
            torch.as_tensor(self.actions[idxs], dtype=torch.float32, device=device),
            torch.as_tensor(self.rewards[idxs], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_obs[idxs], dtype=torch.float32, device=device),
            torch.as_tensor(self.terminated[idxs], dtype=torch.float32, device=device),
        )


class GaussianActor(nn.Module):
    LOG_STD_MIN = -20.0
    LOG_STD_MAX = 2.0

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, act_dim)
        self.log_std_head = nn.Linear(hidden_dim, act_dim)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mean, log_std


class TwinQNetwork(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, obs: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, action], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


def train_pendulum(seed: int = 0, max_steps: int = 12000) -> float:
    """Train a SAC agent from scratch on Pendulum-v1 and return mean deterministic eval return."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cpu")

    env = gym.make("Pendulum-v1")
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)

    obs_dim = int(env.observation_space.shape[0])
    act_dim = int(env.action_space.shape[0])
    action_low = env.action_space.low.astype(np.float32)
    action_high = env.action_space.high.astype(np.float32)
    action_scale_np = (action_high - action_low) / 2.0
    action_bias_np = (action_high + action_low) / 2.0
    action_scale_t = torch.as_tensor(action_scale_np, dtype=torch.float32, device=device)
    action_bias_t = torch.as_tensor(action_bias_np, dtype=torch.float32, device=device)

    hidden_dim = 128
    gamma = 0.99
    tau = 0.005
    batch_size = 128
    lr = 1e-3
    learning_starts = min(500, max_steps // 4)

    actor = GaussianActor(obs_dim, act_dim, hidden_dim=hidden_dim).to(device)
    critic = TwinQNetwork(obs_dim, act_dim, hidden_dim=hidden_dim).to(device)
    critic_target = copy.deepcopy(critic).to(device)
    for p in critic_target.parameters():
        p.requires_grad_(False)

    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=lr)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=lr)

    target_entropy = -float(act_dim)
    log_alpha = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    alpha_optimizer = torch.optim.Adam([log_alpha], lr=lr)
    alpha = float(log_alpha.exp().item())

    replay_buffer = ReplayBuffer(obs_dim, act_dim, capacity=max(max_steps, 20000))

    for step in range(max_steps):
        if step < learning_starts:
            action = np.random.uniform(action_low, action_high).astype(np.float32)
        else:
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                mean, log_std = actor(obs_t)
                action_t, _ = squashed_gaussian_sample_and_log_prob(
                    mean,
                    log_std,
                    action_scale=action_scale_t,
                    action_bias=action_bias_t,
                )
                action = action_t.squeeze(0).cpu().numpy().astype(np.float32)
                action = np.clip(action, action_low, action_high)

        next_obs, reward, terminated, truncated, _ = env.step(action)
        replay_buffer.add(
            np.asarray(obs, dtype=np.float32),
            action,
            float(reward),
            np.asarray(next_obs, dtype=np.float32),
            float(terminated),
        )

        if terminated or truncated:
            obs, _ = env.reset()
        else:
            obs = next_obs

        if step >= learning_starts and replay_buffer.size >= batch_size:
            b_obs, b_actions, b_rewards, b_next_obs, b_terminated = replay_buffer.sample(
                batch_size, device
            )

            # Critic update
            with torch.no_grad():
                next_mean, next_log_std = actor(b_next_obs)
                next_actions, next_log_prob = squashed_gaussian_sample_and_log_prob(
                    next_mean,
                    next_log_std,
                    action_scale=action_scale_t,
                    action_bias=action_bias_t,
                )
                next_q1, next_q2 = critic_target(b_next_obs, next_actions)
                target_q = sac_critic_target(
                    b_rewards,
                    b_terminated,
                    next_q1,
                    next_q2,
                    next_log_prob,
                    alpha,
                    gamma=gamma,
                )

            q1, q2 = critic(b_obs, b_actions)
            critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

            # Actor update
            for p in critic.parameters():
                p.requires_grad_(False)

            mean, log_std = actor(b_obs)
            pi_actions, log_prob = squashed_gaussian_sample_and_log_prob(
                mean,
                log_std,
                action_scale=action_scale_t,
                action_bias=action_bias_t,
            )
            q1_pi, q2_pi = critic(b_obs, pi_actions)
            min_q_pi = torch.min(q1_pi, q2_pi)
            actor_loss = (alpha * log_prob - min_q_pi).mean()

            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            for p in critic.parameters():
                p.requires_grad_(True)

            # Temperature update
            alpha_loss = (-log_alpha * (log_prob.detach() + target_entropy)).mean()
            alpha_optimizer.zero_grad()
            alpha_loss.backward()
            alpha_optimizer.step()
            alpha = float(log_alpha.exp().item())

            # Target critic Polyak update
            with torch.no_grad():
                for param, target_param in zip(
                    critic.parameters(), critic_target.parameters()
                ):
                    target_param.data.lerp_(param.data, tau)

    env.close()

    # Deterministic policy evaluation over 10 fresh episodes
    eval_env = gym.make("Pendulum-v1")
    eval_returns = []
    actor.eval()
    with torch.no_grad():
        for ep in range(10):
            eval_obs, _ = eval_env.reset(seed=seed + 1000 + ep)
            ep_return = 0.0
            done = False
            while not done:
                obs_t = torch.as_tensor(
                    eval_obs, dtype=torch.float32, device=device
                ).unsqueeze(0)
                mean, _ = actor(obs_t)
                action = (
                    (torch.tanh(mean) * action_scale_t + action_bias_t)
                    .squeeze(0)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                action = np.clip(action, action_low, action_high)
                eval_obs, reward, terminated, truncated, _ = eval_env.step(action)
                ep_return += float(reward)
                done = bool(terminated or truncated)
            eval_returns.append(ep_return)

    eval_env.close()
    return float(np.mean(eval_returns))


if __name__ == "__main__":
    mean_return = train_pendulum(seed=0, max_steps=12000)
    print(f"Mean evaluation return over 10 episodes: {mean_return:.2f}")

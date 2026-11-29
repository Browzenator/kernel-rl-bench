from __future__ import annotations

import random

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def double_dqn_targets(
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    next_q_online: torch.Tensor,
    next_q_target: torch.Tensor,
    gamma: float = 0.99,
) -> torch.Tensor:
    """Compute Double DQN TD targets with decoupled action selection and evaluation."""
    best_actions = next_q_online.argmax(dim=-1, keepdim=True)
    next_q = next_q_target.gather(dim=-1, index=best_actions).squeeze(-1)
    done = terminated.to(dtype=next_q.dtype)
    return rewards + gamma * (1.0 - done) * next_q


class ReplayBuffer:
    """Fixed-capacity ring replay buffer storing transitions in contiguous NumPy arrays."""

    def __init__(self, capacity: int, obs_dim: int) -> None:
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.terminated = np.zeros((self.capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(
        self,
        obs,
        action: int,
        reward: float,
        next_obs,
        terminated: bool | float,
    ) -> None:
        if isinstance(obs, torch.Tensor):
            obs = obs.detach().cpu().numpy()
        if isinstance(next_obs, torch.Tensor):
            next_obs = next_obs.detach().cpu().numpy()

        self.obs[self.ptr] = np.asarray(obs, dtype=np.float32)
        self.actions[self.ptr] = int(action)
        self.rewards[self.ptr] = float(reward)
        self.next_obs[self.ptr] = np.asarray(next_obs, dtype=np.float32)
        self.terminated[self.ptr] = float(terminated)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self) -> int:
        return self.size

    def sample(
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.size == 0:
            raise ValueError("Cannot sample from an empty ReplayBuffer.")
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[indices]),
            torch.from_numpy(self.actions[indices]),
            torch.from_numpy(self.rewards[indices]),
            torch.from_numpy(self.next_obs[indices]),
            torch.from_numpy(self.terminated[indices]),
        )


class QNetwork(nn.Module):
    """Simple MLP Q-network for low-dimensional discrete-action control tasks."""

    def __init__(self, obs_dim: int, num_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_cartpole(seed: int = 0, max_steps: int = 25000) -> float:
    """Train Double DQN on CartPole-v1 and return mean greedy return over 10 episodes."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    env = gym.make("CartPole-v1")
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)

    obs_dim = int(env.observation_space.shape[0])
    num_actions = int(env.action_space.n)

    gamma = 0.99
    batch_size = 128
    buffer_capacity = max(50_000, max_steps)
    learning_starts = min(500, max(1, max_steps // 10))
    train_freq = 2
    tau = 0.015
    lr_start = 1e-3
    lr_end = 1e-4
    eps_start = 1.0
    eps_end = 0.05
    eps_decay_steps = max(1, int(0.35 * max_steps))
    grad_clip = 10.0

    q_net = QNetwork(obs_dim, num_actions, hidden_dim=128)
    target_net = QNetwork(obs_dim, num_actions, hidden_dim=128)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr_start)
    buffer = ReplayBuffer(capacity=buffer_capacity, obs_dim=obs_dim)

    for step in range(max_steps):
        frac = min(1.0, step / eps_decay_steps)
        eps = eps_start + frac * (eps_end - eps_start)

        if random.random() < eps:
            action = random.randrange(num_actions)
        else:
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                action = int(q_net(obs_t).argmax(dim=-1).item())

        next_obs, reward, terminated, truncated, _ = env.step(action)
        buffer.push(obs, action, float(reward), next_obs, terminated)

        if terminated or truncated:
            obs, _ = env.reset()
        else:
            obs = next_obs

        if (
            step >= learning_starts
            and step % train_freq == 0
            and len(buffer) >= batch_size
        ):
            lr_frac = min(1.0, step / max(1, max_steps - 1))
            lr = lr_start + lr_frac * (lr_end - lr_start)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            obs_b, act_b, rew_b, next_obs_b, term_b = buffer.sample(batch_size)

            q_values = q_net(obs_b).gather(dim=-1, index=act_b.unsqueeze(-1)).squeeze(-1)
            with torch.no_grad():
                next_q_online = q_net(next_obs_b)
                next_q_target = target_net(next_obs_b)
                targets = double_dqn_targets(
                    rew_b, term_b, next_q_online, next_q_target, gamma=gamma
                )

            loss = F.smooth_l1_loss(q_values, targets)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_net.parameters(), max_norm=grad_clip)
            optimizer.step()

            with torch.no_grad():
                for target_param, param in zip(
                    target_net.parameters(), q_net.parameters()
                ):
                    target_param.data.lerp_(param.data, tau)

    env.close()

    eval_env = gym.make("CartPole-v1")
    q_net.eval()
    eval_returns: list[float] = []
    for ep in range(10):
        eval_obs, _ = eval_env.reset(seed=seed + 1000 + ep)
        ep_return = 0.0
        done = False
        while not done:
            with torch.no_grad():
                obs_t = torch.as_tensor(eval_obs, dtype=torch.float32).unsqueeze(0)
                action = int(q_net(obs_t).argmax(dim=-1).item())
            eval_obs, reward, terminated, truncated, _ = eval_env.step(action)
            ep_return += float(reward)
            done = terminated or truncated
        eval_returns.append(ep_return)
    eval_env.close()

    return float(np.mean(eval_returns))


if __name__ == "__main__":
    mean_return = train_cartpole(seed=0, max_steps=25000)
    print(f"CartPole-v1 Mean Greedy Return: {mean_return:.2f}")

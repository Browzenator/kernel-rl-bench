import random
from collections import deque
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def double_dqn_targets(
    rewards, terminated, next_q_online, next_q_target, gamma=0.99
) -> torch.Tensor:
    best_actions = next_q_online.argmax(dim=-1, keepdim=True)
    next_q = next_q_target.gather(dim=-1, index=best_actions).squeeze(-1)
    if terminated.dtype == torch.bool:
        terminated = terminated.to(next_q.dtype)
    return rewards + gamma * (1.0 - terminated) * next_q


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int):
        if capacity <= 0 or obs_dim <= 0:
            raise ValueError("capacity and obs_dim must be positive")

        self.capacity = capacity
        self.obs = np.empty((capacity, obs_dim), dtype=np.float32)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.next_obs = np.empty((capacity, obs_dim), dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.float32)
        self._write_index = 0
        self._size = 0

    def push(
        self, obs, action: int, reward: float, next_obs, terminated: bool | float
    ) -> None:
        i = self._write_index
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.terminated[i] = terminated
        self._write_index = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def __len__(self) -> int:
        return self._size

    def sample(
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if batch_size <= 0 or self._size == 0:
            raise ValueError("sampling requires a positive batch size and a nonempty buffer")

        indices = np.random.randint(self._size, size=batch_size)
        return (
            torch.from_numpy(self.obs[indices]),
            torch.from_numpy(self.actions[indices]),
            torch.from_numpy(self.rewards[indices]),
            torch.from_numpy(self.next_obs[indices]),
            torch.from_numpy(self.terminated[indices]),
        )


def _greedy_action(network: nn.Module, obs: np.ndarray) -> int:
    with torch.no_grad():
        return int(network(torch.as_tensor(obs, dtype=torch.float32)).argmax().item())


def train_cartpole(seed: int = 0, max_steps: int = 25000) -> float:
    import gymnasium as gym

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("CartPole-v1")
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        obs, _ = env.reset(seed=seed)
        obs_dim = env.observation_space.shape[0]
        num_actions = int(env.action_space.n)

        online = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions),
        )
        target = deepcopy(online).requires_grad_(False)
        optimizer = torch.optim.Adam(online.parameters(), lr=5e-4)
        replay = ReplayBuffer(30000, obs_dim)

        recent_returns = deque(maxlen=5)
        episode_return = 0.0
        best_mean = -float("inf")
        best_weights = None

        for step in range(1, max_steps + 1):
            epsilon = 1.0 - 0.98 * min((step - 1) / 6000.0, 1.0)
            if random.random() < epsilon:
                action = random.randrange(num_actions)
            else:
                action = _greedy_action(online, obs)

            next_obs, reward, terminated, truncated, _ = env.step(action)
            # A time-limit truncation ends the rollout but still allows bootstrapping.
            replay.push(obs, action, reward, next_obs, terminated)
            episode_return += float(reward)
            obs = next_obs

            if len(replay) >= 512:
                states, actions, rewards, next_states, terminals = replay.sample(64)
                with torch.no_grad():
                    targets = double_dqn_targets(
                        rewards, terminals, online(next_states), target(next_states)
                    )

                q_values = online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
                loss = F.smooth_l1_loss(q_values, targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(online.parameters(), 10.0)
                optimizer.step()

                if step % 250 == 0:
                    target.load_state_dict(online.state_dict())

            if terminated or truncated:
                recent_returns.append(episode_return)
                if step >= 6000 and len(recent_returns) == recent_returns.maxlen:
                    mean_return = sum(recent_returns) / len(recent_returns)
                    if mean_return > best_mean:
                        best_mean = mean_return
                        best_weights = deepcopy(online.state_dict())
                    if mean_return >= 490.0:
                        break
                obs, _ = env.reset()
                episode_return = 0.0

        if best_weights is not None:
            online.load_state_dict(best_weights)
        online.eval()

        eval_env = gym.make("CartPole-v1")
        try:
            returns = []
            for episode in range(10):
                obs, _ = eval_env.reset(seed=seed + 100000 + episode)
                total = 0.0
                while True:
                    action = _greedy_action(online, obs)
                    obs, reward, terminated, truncated, _ = eval_env.step(action)
                    total += float(reward)
                    if terminated or truncated:
                        break
                returns.append(total)
            return float(np.mean(returns))
        finally:
            eval_env.close()
    finally:
        env.close()
        torch.set_num_threads(previous_threads)

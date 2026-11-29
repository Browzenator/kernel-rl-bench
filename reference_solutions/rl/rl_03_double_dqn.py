"""Reference solution for rl_03_double_dqn."""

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
    best_actions = next_q_online.argmax(dim=-1, keepdim=True)
    next_q = next_q_target.gather(dim=-1, index=best_actions).squeeze(-1)
    return rewards + gamma * (1.0 - terminated.float()) * next_q


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(self, obs, action: int, reward: float, next_obs, terminated: bool | float) -> None:
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = int(action)
        self.rewards[self.ptr] = float(reward)
        self.next_obs[self.ptr] = next_obs
        self.terminated[self.ptr] = 1.0 if terminated else 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self) -> int:
        return self.size

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], dtype=torch.float32),
            torch.as_tensor(self.actions[idx], dtype=torch.int64),
            torch.as_tensor(self.rewards[idx], dtype=torch.float32),
            torch.as_tensor(self.next_obs[idx], dtype=torch.float32),
            torch.as_tensor(self.terminated[idx], dtype=torch.float32),
        )


def train_cartpole(seed: int = 0, max_steps: int = 25000) -> float:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make("CartPole-v1")
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    def make_net():
        return nn.Sequential(nn.Linear(obs_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, act_dim))

    q_online = make_net()
    q_target = make_net()
    q_target.load_state_dict(q_online.state_dict())
    opt = torch.optim.Adam(q_online.parameters(), lr=1e-3)
    buf = ReplayBuffer(20000, obs_dim)

    obs, _ = env.reset(seed=seed)
    for step in range(max_steps):
        eps = max(0.05, 1.0 - 0.95 * (step / 12000.0))
        if random.random() < eps:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action = int(q_online(torch.as_tensor(obs, dtype=torch.float32)).argmax().item())

        next_obs, reward, terminated, truncated, _ = env.step(action)
        buf.push(obs, action, float(reward), next_obs, terminated)
        obs = env.reset()[0] if (terminated or truncated) else next_obs

        if len(buf) >= 512 and step % 2 == 0:
            bo, ba, br, bno, bd = buf.sample(128)
            q_sa = q_online(bo).gather(1, ba.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                targets = double_dqn_targets(br, bd, q_online(bno), q_target(bno), gamma=0.99)
            loss = F.smooth_l1_loss(q_sa, targets)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_online.parameters(), 10.0)
            opt.step()

        if step % 200 == 0:
            q_target.load_state_dict(q_online.state_dict())

    eval_returns = []
    for ep in range(10):
        o, _ = env.reset(seed=seed + 1000 + ep)
        ep_ret = 0.0
        done = False
        while not done:
            with torch.no_grad():
                a = int(q_online(torch.as_tensor(o, dtype=torch.float32)).argmax().item())
            o, r, term, trunc, _ = env.step(a)
            ep_ret += float(r)
            done = term or trunc
        eval_returns.append(ep_ret)
    env.close()
    return float(np.mean(eval_returns))

"""Double DQN + Experience Replay on CartPole-v1 (single file: PyTorch / NumPy / Gymnasium)."""

from __future__ import annotations

import copy
import random
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 1. Double DQN targets
# --------------------------------------------------------------------------- #
def double_dqn_targets(rewards, terminated, next_q_online, next_q_target, gamma=0.99) -> torch.Tensor:
    """y = r + gamma * (1 - terminated) * Q_target(s', argmax_a Q_online(s', a)), shape (B,)."""
    rewards = torch.as_tensor(rewards)
    terminated = torch.as_tensor(terminated)
    next_q_online = torch.as_tensor(next_q_online)
    next_q_target = torch.as_tensor(next_q_target)
    if not terminated.is_floating_point():  # bool / int done flags
        terminated = terminated.to(next_q_target.dtype if next_q_target.is_floating_point() else torch.float32)

    # Action selection with the online network ...
    best_actions = next_q_online.argmax(dim=-1, keepdim=True)
    # ... action evaluation with the target network.
    next_q = next_q_target.gather(dim=-1, index=best_actions).squeeze(-1)
    return rewards + gamma * (1.0 - terminated) * next_q


# --------------------------------------------------------------------------- #
# 2. Ring replay buffer
# --------------------------------------------------------------------------- #
class ReplayBuffer:
    """Fixed-capacity ring buffer: once full, the oldest transition is overwritten."""

    def __init__(self, capacity: int, obs_dim: int):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.terminated = np.zeros((self.capacity,), dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(self, obs, action: int, reward: float, next_obs, terminated: bool | float) -> None:
        i = self.pos
        self.obs[i] = np.asarray(obs, dtype=np.float32).reshape(self.obs_dim)
        self.next_obs[i] = np.asarray(next_obs, dtype=np.float32).reshape(self.obs_dim)
        self.actions[i] = int(action)
        self.rewards[i] = float(reward)
        self.terminated[i] = float(terminated)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self) -> int:
        return self.size

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.size == 0:
            raise ValueError("Cannot sample from an empty ReplayBuffer.")
        idx = np.random.randint(0, self.size, size=int(batch_size))
        return (
            torch.from_numpy(self.obs[idx]),         # (B, obs_dim) float32
            torch.from_numpy(self.actions[idx]),     # (B,)         int64
            torch.from_numpy(self.rewards[idx]),     # (B,)         float32
            torch.from_numpy(self.next_obs[idx]),    # (B, obs_dim) float32
            torch.from_numpy(self.terminated[idx]),  # (B,)         float32
        )


# --------------------------------------------------------------------------- #
# Q-network and greedy evaluation
# --------------------------------------------------------------------------- #
class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _evaluate(q_net: nn.Module, seed: int, episodes: int = 10) -> float:
    """Mean undiscounted return of the greedy policy over `episodes` fresh episodes."""
    env = gym.make("CartPole-v1")
    returns = []
    with torch.no_grad():
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + 10_000 + ep)
            done, total = False, 0.0
            while not done:
                q = q_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
                obs, reward, term, trunc, _ = env.step(int(q.argmax(dim=-1).item()))
                total += float(reward)
                done = term or trunc
            returns.append(total)
    env.close()
    return float(np.mean(returns))


# --------------------------------------------------------------------------- #
# 3. Training loop
# --------------------------------------------------------------------------- #
def train_cartpole(seed: int = 0, max_steps: int = 25000) -> float:
    seed = int(seed)
    max_steps = int(max_steps)

    # ---- determinism ----
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    # ---- hyper-parameters ----
    gamma = 0.99
    n_step = 3                  # multi-step return fed to the Double DQN target
    reward_scale = 0.1          # keeps Q-values O(10) so the Huber loss stays well-conditioned
    lr = 1e-3                   # linearly annealed to 0 over the step budget
    batch_size = 128
    buffer_capacity = 50_000
    learning_starts = min(1_000, max(batch_size, max_steps // 10))
    eps_start, eps_end = 1.0, 0.05
    eps_decay_steps = max(1, min(5_000, max_steps // 4))
    tau = 0.01                  # Polyak target update
    grad_clip = 10.0
    snap_window = 5             # training episodes averaged for checkpoint selection

    env = gym.make("CartPole-v1")
    env.action_space.seed(seed)
    obs_dim = int(env.observation_space.shape[0])
    num_actions = int(env.action_space.n)

    q_net = QNetwork(obs_dim, num_actions)
    target_net = copy.deepcopy(q_net)
    for p in target_net.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr)
    buffer = ReplayBuffer(buffer_capacity, obs_dim)

    gammas = [gamma ** i for i in range(n_step)]
    gamma_n = gamma ** n_step
    pending = deque()           # last (obs, action, reward) tuples awaiting their n-step return

    best_state = None           # snapshot of the (smoothed) target network
    best_score = -float("inf")
    recent = deque(maxlen=snap_window)

    obs, _ = env.reset(seed=seed)
    ep_return = 0.0

    for step in range(max_steps):
        # ---- epsilon-greedy behaviour policy ----
        eps = eps_start + (eps_end - eps_start) * min(1.0, step / eps_decay_steps)
        if random.random() < eps:
            action = random.randrange(num_actions)
        else:
            with torch.no_grad():
                q = q_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            action = int(q.argmax(dim=-1).item())

        next_obs, reward, term, trunc, _ = env.step(action)
        reward = float(reward)
        ep_return += reward

        # ---- n-step transitions into the replay buffer ----
        pending.append((obs, action, reward))
        if len(pending) == n_step:
            ret = sum(g * t[2] for g, t in zip(gammas, pending))
            buffer.push(pending[0][0], pending[0][1], ret, next_obs, float(term))
            pending.popleft()
        if term:
            # Flush the tail: the episode really ended, so no bootstrap is needed.
            while pending:
                ret = sum(g * t[2] for g, t in zip(gammas, pending))
                buffer.push(pending[0][0], pending[0][1], ret, next_obs, 1.0)
                pending.popleft()
        elif trunc:
            # Time-limit truncation is not termination; drop the incomplete tail.
            pending.clear()

        obs = next_obs
        if term or trunc:
            recent.append(ep_return)
            if len(recent) == snap_window and step >= learning_starts:
                score = float(np.mean(recent))
                if score >= best_score:
                    best_score = score
                    best_state = copy.deepcopy(target_net.state_dict())
            ep_return = 0.0
            obs, _ = env.reset()

        # ---- Double DQN update ----
        if step >= learning_starts and len(buffer) >= batch_size:
            for group in optimizer.param_groups:
                group["lr"] = lr * (1.0 - step / max_steps)

            b_obs, b_act, b_rew, b_next, b_term = buffer.sample(batch_size)
            with torch.no_grad():
                targets = double_dqn_targets(
                    b_rew * reward_scale, b_term, q_net(b_next), target_net(b_next), gamma_n
                )
            q_sa = q_net(b_obs).gather(1, b_act.unsqueeze(1)).squeeze(1)
            loss = F.smooth_l1_loss(q_sa, targets)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(q_net.parameters(), grad_clip)
            optimizer.step()

            with torch.no_grad():
                for tp, p in zip(target_net.parameters(), q_net.parameters()):
                    tp.lerp_(p, tau)

    env.close()

    # Evaluate the best checkpoint seen during training (falls back to the final weights).
    policy = QNetwork(obs_dim, num_actions)
    policy.load_state_dict(best_state if best_state is not None else q_net.state_dict())
    policy.eval()
    return _evaluate(policy, seed, episodes=10)


if __name__ == "__main__":
    print(f"mean greedy evaluation return: {train_cartpole(seed=0, max_steps=25000):.1f}")

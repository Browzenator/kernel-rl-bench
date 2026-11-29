"""Double DQN + Experience Replay on CartPole-v1 (rl_03_double_dqn)."""
import copy
import random

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Double DQN targets
# ---------------------------------------------------------------------------
def double_dqn_targets(rewards, terminated, next_q_online, next_q_target, gamma=0.99) -> torch.Tensor:
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    terminated = torch.as_tensor(terminated, dtype=torch.float32)
    next_q_online = torch.as_tensor(next_q_online, dtype=torch.float32)
    next_q_target = torch.as_tensor(next_q_target, dtype=torch.float32)
    best_actions = next_q_online.argmax(dim=-1, keepdim=True)
    next_q = next_q_target.gather(dim=-1, index=best_actions).squeeze(-1)
    return rewards + gamma * (1.0 - terminated) * next_q


# ---------------------------------------------------------------------------
# 2. Ring replay buffer
# ---------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.terminated = np.zeros((self.capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(self, obs, action: int, reward: float, next_obs, terminated) -> None:
        i = self.ptr
        self.obs[i] = np.asarray(obs, dtype=np.float32).reshape(self.obs_dim)
        self.next_obs[i] = np.asarray(next_obs, dtype=np.float32).reshape(self.obs_dim)
        self.actions[i] = int(action)
        self.rewards[i] = float(reward)
        self.terminated[i] = float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self) -> int:
        return self.size

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]).float(),
            torch.from_numpy(self.actions[idx]).long(),
            torch.from_numpy(self.rewards[idx]).float(),
            torch.from_numpy(self.next_obs[idx]).float(),
            torch.from_numpy(self.terminated[idx]).float(),
        )


# ---------------------------------------------------------------------------
# 3. Training
# ---------------------------------------------------------------------------
class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, x):
        return self.net(x)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def _evaluate(net: nn.Module, n_episodes: int, seed: int) -> float:
    env = gym.make("CartPole-v1")
    returns = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total = False, 0.0
        while not done:
            q = net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            obs, r, term, trunc, _ = env.step(int(q.argmax(dim=-1).item()))
            total += float(r)
            done = term or trunc
        returns.append(total)
    env.close()
    return float(np.mean(returns))


_HP = dict(
    gamma=0.99, lr=5e-4, batch_size=128, buffer_capacity=50_000, learning_starts=1_000,
    train_freq=1, tau=0.01, target_update_every=0, eps_end=0.02, eps_decay_frac=0.2,
    eval_every=500, hidden=128,
)


def train_cartpole(seed: int = 0, max_steps: int = 25000) -> float:
    _set_seed(seed)
    torch.set_num_threads(1)

    env = gym.make("CartPole-v1")
    env.action_space.seed(seed)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    hp = dict(_HP)
    gamma = hp["gamma"]
    lr = hp["lr"]
    batch_size = hp["batch_size"]
    buffer_capacity = hp["buffer_capacity"]
    learning_starts = hp["learning_starts"]
    train_freq = hp["train_freq"]
    tau = hp["tau"]
    target_update_every = hp["target_update_every"]   # >0 -> hard updates instead of soft
    eps_start, eps_end = 1.0, hp["eps_end"]
    eps_decay_steps = int(hp["eps_decay_frac"] * max_steps)
    eval_every = hp["eval_every"]
    grad_clip = 10.0

    online = QNetwork(obs_dim, n_actions, hp["hidden"])
    target = copy.deepcopy(online)
    target.eval()
    optimizer = torch.optim.Adam(online.parameters(), lr=lr)
    buffer = ReplayBuffer(buffer_capacity, obs_dim)

    best_state = copy.deepcopy(online.state_dict())
    best_score = -float("inf")

    obs, _ = env.reset(seed=seed)
    for step in range(max_steps):
        frac = min(1.0, step / max(1, eps_decay_steps))
        eps = eps_start + frac * (eps_end - eps_start)
        if random.random() < eps:
            action = int(env.action_space.sample())
        else:
            with torch.no_grad():
                q = online(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
                action = int(q.argmax(dim=-1).item())

        next_obs, reward, term, trunc, _ = env.step(action)
        # Only true termination cuts the bootstrap; time-limit truncation does not.
        buffer.push(obs, action, reward, next_obs, float(term))
        obs = next_obs
        if term or trunc:
            obs, _ = env.reset()

        if step >= learning_starts and step % train_freq == 0:
            b_obs, b_act, b_rew, b_next, b_term = buffer.sample(batch_size)
            with torch.no_grad():
                targets = double_dqn_targets(b_rew, b_term, online(b_next), target(b_next), gamma)
            q_pred = online(b_obs).gather(1, b_act.unsqueeze(1)).squeeze(1)
            loss = F.smooth_l1_loss(q_pred, targets)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(online.parameters(), grad_clip)
            optimizer.step()

            if target_update_every > 0:
                if step % target_update_every == 0:
                    target.load_state_dict(online.state_dict())
            else:
                with torch.no_grad():
                    for p_t, p_o in zip(target.parameters(), online.parameters()):
                        p_t.mul_(1.0 - tau).add_(tau * p_o)

        # Periodic greedy check (separate env, not counted toward training steps);
        # keep the best snapshot to guard against late-training collapse.
        if (step + 1) % eval_every == 0 and step >= learning_starts:
            score = _evaluate(online, 10, seed=10_000 + seed)
            if score >= best_score:
                best_score = score
                best_state = copy.deepcopy(online.state_dict())

    env.close()

    final_score = _evaluate(online, 10, seed=10_000 + seed)
    if final_score >= best_score:
        best_state = copy.deepcopy(online.state_dict())
    online.load_state_dict(best_state)

    # Final evaluation over 10 fresh episodes (unseen seeds).
    return _evaluate(online, 10, seed=100_000 + seed)


if __name__ == "__main__":
    print(f"Mean eval return: {train_cartpole(seed=0):.1f}")

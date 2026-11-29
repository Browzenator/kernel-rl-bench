import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym


def td3_target_actions(next_actions, noise_std=0.2, noise_clip=0.5,
                       action_low=-1.0, action_high=1.0, noise=None) -> torch.Tensor:
    if noise is None:
        noise = torch.randn_like(next_actions) * noise_std
    clipped_noise = torch.clamp(noise, -noise_clip, noise_clip)
    return torch.clamp(next_actions + clipped_noise, action_low, action_high)


def td3_critic_targets(rewards, terminated, next_q1, next_q2, gamma=0.99) -> torch.Tensor:
    return rewards + gamma * (1.0 - terminated) * torch.min(next_q1, next_q2)


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim), nn.Tanh(),
        )

    def forward(self, obs):
        return self.net(obs)  # normalized action in [-1, 1]


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()

        def q():
            return nn.Sequential(
                nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, 1),
            )
        self.q1 = q()
        self.q2 = q()

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, capacity):
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.term = np.zeros(capacity, dtype=np.float32)
        self.capacity, self.ptr, self.size = capacity, 0, 0

    def add(self, o, a, r, o2, d):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i], self.term[i] = o, a, r, o2, d
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        idx = rng.integers(0, self.size, size=batch_size)
        return (torch.as_tensor(self.obs[idx]), torch.as_tensor(self.act[idx]),
                torch.as_tensor(self.rew[idx]), torch.as_tensor(self.next_obs[idx]),
                torch.as_tensor(self.term[idx]))


class TD3Agent:
    def __init__(self, obs_dim, act_dim, act_scale, gamma=0.99, tau=0.005,
                 actor_lr=1e-3, critic_lr=1e-3, policy_noise=0.2, noise_clip=0.5,
                 policy_delay=2, hidden=256):
        self.actor = Actor(obs_dim, act_dim, hidden)
        self.actor_target = Actor(obs_dim, act_dim, hidden)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic = Critic(obs_dim, act_dim, hidden)
        self.critic_target = Critic(obs_dim, act_dim, hidden)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in list(self.actor_target.parameters()) + list(self.critic_target.parameters()):
            p.requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
        self.act_scale = act_scale
        self.gamma, self.tau = gamma, tau
        self.policy_noise, self.noise_clip, self.policy_delay = policy_noise, noise_clip, policy_delay
        self.total_updates = 0

    @torch.no_grad()
    def act(self, obs):
        o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return self.actor(o).squeeze(0).numpy()  # normalized action

    def _soft_update(self, net, target):
        with torch.no_grad():
            for p, tp in zip(net.parameters(), target.parameters()):
                tp.mul_(1.0 - self.tau).add_(self.tau * p)

    def update(self, batch):
        obs, act, rew, next_obs, term = batch
        with torch.no_grad():
            next_a = td3_target_actions(self.actor_target(next_obs), self.policy_noise,
                                        self.noise_clip, -1.0, 1.0)
            nq1, nq2 = self.critic_target(next_obs, next_a)
            target = td3_critic_targets(rew, term, nq1, nq2, self.gamma)
        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        self.total_updates += 1
        if self.total_updates % self.policy_delay == 0:
            q1_pi, _ = self.critic(obs, self.actor(obs))
            actor_loss = -q1_pi.mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic, self.critic_target)


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(agent, seed, episodes=10):
    env = gym.make("Pendulum-v1")
    returns = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + 10000 + ep)
        done, total = False, 0.0
        while not done:
            a = agent.act(obs) * agent.act_scale
            obs, r, terminated, truncated, _ = env.step(a)
            total += float(r)
            done = terminated or truncated
        returns.append(total)
    env.close()
    return float(np.mean(returns))


def train_pendulum(seed: int = 0, max_steps: int = 12000) -> float:
    _set_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)

    env = gym.make("Pendulum-v1")
    env.action_space.seed(seed)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    act_scale = float(env.action_space.high[0])

    agent = TD3Agent(obs_dim, act_dim, act_scale)
    buffer = ReplayBuffer(obs_dim, act_dim, max(max_steps, 1))

    start_steps = min(1000, max_steps // 10)
    batch_size = 256
    expl_noise = 0.1

    obs, _ = env.reset(seed=seed)
    for t in range(max_steps):
        if t < start_steps:
            a = rng.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
        else:
            a = agent.act(obs) + rng.normal(0.0, expl_noise, size=act_dim)
            a = np.clip(a, -1.0, 1.0).astype(np.float32)
        next_obs, r, terminated, truncated, _ = env.step(a * act_scale)
        buffer.add(obs, a, r, next_obs, float(terminated))
        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset()

        if t >= start_steps and buffer.size >= batch_size:
            agent.update(buffer.sample(batch_size, rng))
    env.close()

    return evaluate(agent, seed, episodes=10)


if __name__ == "__main__":
    print(train_pendulum(0))

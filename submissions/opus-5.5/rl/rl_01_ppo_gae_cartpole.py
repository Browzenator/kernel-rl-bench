import random

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_gae(rewards, values, next_values, terminated, truncated, gamma=0.99, gae_lambda=0.95):
    rewards = torch.as_tensor(rewards, dtype=torch.float32).reshape(-1)
    values = torch.as_tensor(values, dtype=torch.float32).reshape(-1)
    next_values = torch.as_tensor(next_values, dtype=torch.float32).reshape(-1)
    term = (torch.as_tensor(terminated).reshape(-1).float() > 0.5).float()
    trunc = (torch.as_tensor(truncated).reshape(-1).float() > 0.5).float()

    deltas = rewards + gamma * next_values * (1.0 - term) - values
    dones = torch.clamp(term + trunc, 0.0, 1.0)

    T = rewards.shape[0]
    advantages = torch.zeros(T, dtype=torch.float32)
    last_gae = torch.tensor(0.0, dtype=torch.float32)
    for t in reversed(range(T)):
        last_gae = deltas[t] + gamma * gae_lambda * (1.0 - dones[t]) * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def ppo_clip_loss(new_log_probs, old_log_probs, advantages, clip_eps=0.2):
    ratio = torch.exp(new_log_probs - old_log_probs)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    return -torch.min(surr1, surr2).mean()


def _layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.actor = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            _layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            _layer_init(nn.Linear(hidden, n_actions), std=0.01),
        )
        self.critic = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            _layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            _layer_init(nn.Linear(hidden, 1), std=1.0),
        )

    def value(self, x):
        return self.critic(x).squeeze(-1)

    def dist(self, x):
        return torch.distributions.Categorical(logits=self.actor(x))


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_cartpole(seed: int = 0, max_steps: int = 30000) -> float:
    _set_seed(seed)
    torch.set_num_threads(1)

    env = gym.make("CartPole-v1")
    env.action_space.seed(seed)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    model = ActorCritic(obs_dim, n_actions)
    lr = 2.5e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    n_steps = 512
    n_epochs = 10
    minibatch_size = 128
    gamma, gae_lambda = 0.99, 0.95
    clip_eps = 0.2
    vf_coef, ent_coef = 0.5, 0.0
    max_grad_norm = 0.5
    num_updates = max(1, max_steps // n_steps)

    obs, _ = env.reset(seed=seed)
    total_steps = 0
    update = 0

    while total_steps < max_steps:
        rollout_len = min(n_steps, max_steps - total_steps)
        if rollout_len < 32:
            break
        frac = 1.0 - update / num_updates
        for g in optimizer.param_groups:
            g["lr"] = max(frac, 0.05) * lr

        b_obs = np.zeros((rollout_len, obs_dim), dtype=np.float32)
        b_next_obs = np.zeros((rollout_len, obs_dim), dtype=np.float32)
        b_act = np.zeros(rollout_len, dtype=np.int64)
        b_logp = np.zeros(rollout_len, dtype=np.float32)
        b_rew = np.zeros(rollout_len, dtype=np.float32)
        b_term = np.zeros(rollout_len, dtype=np.float32)
        b_trunc = np.zeros(rollout_len, dtype=np.float32)

        for t in range(rollout_len):
            obs_t = torch.as_tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                d = model.dist(obs_t)
                a = d.sample()
                logp = d.log_prob(a)
            next_obs, r, terminated, truncated, _ = env.step(int(a.item()))
            b_obs[t] = obs
            b_next_obs[t] = next_obs  # true next obs (pre-reset) for bootstrapping
            b_act[t] = int(a.item())
            b_logp[t] = float(logp.item())
            b_rew[t] = float(r)
            b_term[t] = float(terminated)
            b_trunc[t] = float(truncated)
            total_steps += 1
            if terminated or truncated:
                obs, _ = env.reset()
            else:
                obs = next_obs

        # Treat the rollout cut-off as a truncation so GAE doesn't bleed past the buffer.
        b_trunc[-1] = max(b_trunc[-1], 1.0 - b_term[-1])

        obs_tensor = torch.as_tensor(b_obs)
        with torch.no_grad():
            values = model.value(obs_tensor)
            next_values = model.value(torch.as_tensor(b_next_obs))
        advantages, returns = compute_gae(
            torch.as_tensor(b_rew), values, next_values,
            torch.as_tensor(b_term), torch.as_tensor(b_trunc), gamma, gae_lambda,
        )

        act_tensor = torch.as_tensor(b_act)
        logp_tensor = torch.as_tensor(b_logp)

        idx = np.arange(rollout_len)
        for _ in range(n_epochs):
            np.random.shuffle(idx)
            for start in range(0, rollout_len, minibatch_size):
                mb = idx[start:start + minibatch_size]
                if len(mb) < 2:
                    continue
                mb_t = torch.as_tensor(mb)
                d = model.dist(obs_tensor[mb_t])
                new_logp = d.log_prob(act_tensor[mb_t])
                entropy = d.entropy().mean()
                mb_adv = advantages[mb_t]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss = ppo_clip_loss(new_logp, logp_tensor[mb_t], mb_adv, clip_eps)
                v_loss = F.mse_loss(model.value(obs_tensor[mb_t]), returns[mb_t])
                loss = pg_loss + vf_coef * v_loss - ent_coef * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
        update += 1

    env.close()

    # Greedy evaluation over 10 fresh episodes
    eval_env = gym.make("CartPole-v1")
    eval_returns = []
    for ep in range(10):
        o, _ = eval_env.reset(seed=seed + 10000 + ep)
        done = False
        ep_ret = 0.0
        while not done:
            with torch.no_grad():
                logits = model.actor(torch.as_tensor(o, dtype=torch.float32))
            a = int(torch.argmax(logits).item())
            o, r, terminated, truncated, _ = eval_env.step(a)
            ep_ret += float(r)
            done = terminated or truncated
        eval_returns.append(ep_ret)
    eval_env.close()
    return float(np.mean(eval_returns))


if __name__ == "__main__":
    print(train_cartpole(seed=0, max_steps=30000))

"""PPO with GAE (exact terminated vs. truncated handling) on CartPole-v1.

Single self-contained file: PyTorch + NumPy + Gymnasium only.
"""
import random

import numpy as np
import torch
import torch.nn as nn

import gymnasium as gym


# --------------------------------------------------------------------------- #
# 1. Generalized Advantage Estimation
# --------------------------------------------------------------------------- #
def _as_float_1d(x, dtype, device):
    """Convert x (tensor / ndarray / list, float or bool) to a 1D float tensor."""
    if not torch.is_tensor(x):
        x = torch.as_tensor(np.asarray(x))
    return x.detach().to(device=device, dtype=dtype).reshape(-1)


def _as_flag_1d(x, dtype, device):
    """Convert a float/bool flag array to a 1D {0.0, 1.0} float tensor."""
    if not torch.is_tensor(x):
        x = torch.as_tensor(np.asarray(x))
    x = x.detach().to(device=device).reshape(-1)
    if x.dtype == torch.bool:
        return x.to(dtype)
    return (x.to(dtype) > 0.5).to(dtype)


def compute_gae(rewards, values, next_values, terminated, truncated,
                gamma=0.99, gae_lambda=0.95):
    """GAE(lambda) with Gymnasium terminated / truncated semantics.

    delta[t]      = r[t] + gamma * next_values[t] * (1 - terminated[t]) - values[t]
    done[t]       = clamp(terminated[t] + truncated[t], 0, 1)
    advantages[t] = delta[t] + gamma * lambda * (1 - done[t]) * advantages[t + 1]
    returns       = advantages + values

    Truncation still bootstraps from next_values[t]; neither termination nor
    truncation lets the advantage trace cross the episode boundary.
    """
    if torch.is_tensor(values):
        device = values.device
        dtype = values.dtype if values.dtype.is_floating_point else torch.float32
    else:
        device, dtype = torch.device("cpu"), torch.float32

    rewards = _as_float_1d(rewards, dtype, device)
    values = _as_float_1d(values, dtype, device)
    next_values = _as_float_1d(next_values, dtype, device)
    terminated = _as_flag_1d(terminated, dtype, device)
    truncated = _as_flag_1d(truncated, dtype, device)

    T = rewards.shape[0]
    deltas = rewards + gamma * next_values * (1.0 - terminated) - values
    done = torch.clamp(terminated + truncated, 0.0, 1.0)
    not_done = 1.0 - done

    advantages = torch.zeros(T, dtype=dtype, device=device)
    last_gae = torch.zeros((), dtype=dtype, device=device)
    for t in range(T - 1, -1, -1):
        last_gae = deltas[t] + gamma * gae_lambda * not_done[t] * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


# --------------------------------------------------------------------------- #
# 2. PPO clipped surrogate loss
# --------------------------------------------------------------------------- #
def ppo_clip_loss(new_log_probs, old_log_probs, advantages, clip_eps=0.2):
    ratio = torch.exp(new_log_probs - old_log_probs)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    return -torch.min(surr1, surr2).mean()


# --------------------------------------------------------------------------- #
# Actor-critic network
# --------------------------------------------------------------------------- #
def _init_layer(layer, gain):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        g = float(np.sqrt(2.0))
        self.actor = nn.Sequential(
            _init_layer(nn.Linear(obs_dim, hidden), g), nn.Tanh(),
            _init_layer(nn.Linear(hidden, hidden), g), nn.Tanh(),
            _init_layer(nn.Linear(hidden, n_actions), 0.01),
        )
        self.critic = nn.Sequential(
            _init_layer(nn.Linear(obs_dim, hidden), g), nn.Tanh(),
            _init_layer(nn.Linear(hidden, hidden), g), nn.Tanh(),
            _init_layer(nn.Linear(hidden, 1), 1.0),
        )

    def logits(self, obs):
        return self.actor(obs)

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    def evaluate(self, obs, actions):
        log_p = torch.log_softmax(self.actor(obs), dim=-1)
        log_prob = log_p.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        entropy = -(log_p.exp() * log_p).sum(-1)
        return log_prob, entropy, self.value(obs)


# --------------------------------------------------------------------------- #
# 3. Training
# --------------------------------------------------------------------------- #
def _evaluate_greedy(model, seed, episodes=10):
    env = gym.make("CartPole-v1")
    total = 0.0
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + 10_000 + ep)
        done = False
        while not done:
            with torch.no_grad():
                logits = model.logits(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            action = int(torch.argmax(logits, dim=-1).item())
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = terminated or truncated
    env.close()
    return total / episodes


def train_cartpole(seed: int = 0, max_steps: int = 30000) -> float:
    # ---- determinism ------------------------------------------------------ #
    seed = int(seed)
    max_steps = int(max_steps)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        torch.set_num_threads(1)
    except Exception:
        pass

    # ---- hyper-parameters ------------------------------------------------- #
    gamma, gae_lambda = 0.99, 0.95
    clip_eps = 0.2
    n_steps = 512          # rollout length
    n_epochs = 10
    batch_size = 64
    lr_start = 1e-3
    vf_coef, ent_coef = 0.5, 0.0
    max_grad_norm = 0.5
    solved_avg = 475.0     # stop early once the stochastic policy is this good

    env = gym.make("CartPole-v1")
    obs_dim = int(env.observation_space.shape[0])
    n_actions = int(env.action_space.n)
    model = ActorCritic(obs_dim, n_actions)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_start, eps=1e-5)
    sample_gen = torch.Generator().manual_seed(seed)

    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)

    steps_done = 0
    ep_return = 0.0
    recent_returns = []
    solved = False

    while steps_done < max_steps and not solved:
        T = min(n_steps, max_steps - steps_done)
        obs_buf = np.zeros((T, obs_dim), dtype=np.float32)
        next_obs_buf = np.zeros((T, obs_dim), dtype=np.float32)
        act_buf = np.zeros(T, dtype=np.int64)
        logp_buf = np.zeros(T, dtype=np.float32)
        rew_buf = np.zeros(T, dtype=np.float32)
        term_buf = np.zeros(T, dtype=np.float32)
        trunc_buf = np.zeros(T, dtype=np.float32)

        # ---- collect rollout ---------------------------------------------- #
        for t in range(T):
            with torch.no_grad():
                logits = model.logits(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
                log_p = torch.log_softmax(logits, dim=-1).squeeze(0)
                action = int(torch.multinomial(log_p.exp(), 1, generator=sample_gen).item())
            next_obs, reward, terminated, truncated, _ = env.step(action)

            obs_buf[t] = obs
            next_obs_buf[t] = next_obs      # true successor state (pre-reset)
            act_buf[t] = action
            logp_buf[t] = float(log_p[action].item())
            rew_buf[t] = float(reward)
            term_buf[t] = float(terminated)
            trunc_buf[t] = float(truncated)

            ep_return += float(reward)
            steps_done += 1
            if terminated or truncated:
                recent_returns.append(ep_return)
                ep_return = 0.0
                obs, _ = env.reset()
            else:
                obs = next_obs

        # A rollout boundary cuts the trajectory without ending the episode:
        # compute_gae bootstraps from next_values[T-1] and its recurrence starts
        # at last_gae = 0, which is exactly the right treatment.
        obs_t = torch.as_tensor(obs_buf)
        act_t = torch.as_tensor(act_buf)
        old_logp_t = torch.as_tensor(logp_buf)
        with torch.no_grad():
            values = model.value(obs_t)
            next_values = model.value(torch.as_tensor(next_obs_buf))
        advantages, returns = compute_gae(
            torch.as_tensor(rew_buf), values, next_values,
            torch.as_tensor(term_buf), torch.as_tensor(trunc_buf),
            gamma=gamma, gae_lambda=gae_lambda,
        )

        # ---- PPO update ---------------------------------------------------- #
        frac = 1.0 - (steps_done - T) / float(max(max_steps, 1))
        for group in optimizer.param_groups:
            group["lr"] = lr_start * max(frac, 0.0)

        for _ in range(n_epochs):
            perm = torch.randperm(T, generator=sample_gen)
            for start in range(0, T, batch_size):
                idx = perm[start:start + batch_size]
                if idx.numel() < 2:
                    continue
                adv = advantages[idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                new_logp, entropy, new_values = model.evaluate(obs_t[idx], act_t[idx])
                policy_loss = ppo_clip_loss(new_logp, old_logp_t[idx], adv, clip_eps)
                value_loss = 0.5 * (new_values - returns[idx]).pow(2).mean()
                loss = policy_loss + vf_coef * value_loss - ent_coef * entropy.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        if len(recent_returns) >= 5 and float(np.mean(recent_returns[-5:])) >= solved_avg:
            solved = True

    env.close()
    return float(_evaluate_greedy(model, seed, episodes=10))


if __name__ == "__main__":
    print(train_cartpole(seed=0, max_steps=30000))

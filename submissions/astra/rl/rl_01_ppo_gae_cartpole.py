import math
import random

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def compute_gae(
    rewards, values, next_values, terminated, truncated, gamma=0.99, gae_lambda=0.95
) -> tuple[torch.Tensor, torch.Tensor]:
    terminal = terminated > 0.5
    done = terminal | (truncated > 0.5)

    deltas = rewards + gamma * next_values * (~terminal).to(next_values.dtype) - values
    continuation = (gamma * gae_lambda) * (~done).to(deltas.dtype)

    advantages = torch.empty_like(deltas)
    last_gae = deltas.new_zeros(deltas.shape[1:])
    for t in range(deltas.shape[0] - 1, -1, -1):
        last_gae = deltas[t] + continuation[t] * last_gae
        advantages[t] = last_gae

    return advantages, advantages + values


def ppo_clip_loss(new_log_probs, old_log_probs, advantages, clip_eps=0.2) -> torch.Tensor:
    ratio = torch.exp(new_log_probs - old_log_probs)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    return -torch.minimum(surr1, surr2).mean()


def _make_mlp(input_size, output_size, output_gain):
    model = nn.Sequential(
        nn.Linear(input_size, 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, output_size),
    )
    for layer in (model[0], model[2], model[4]):
        gain = output_gain if layer is model[4] else math.sqrt(2.0)
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.zeros_(layer.bias)
    return model


def train_cartpole(seed: int = 0, max_steps: int = 30000) -> float:
    if max_steps < 0:
        raise ValueError("max_steps must be nonnegative")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    envs = []
    try:
        num_envs = min(8, max(1, max_steps))
        for _ in range(num_envs):
            envs.append(gym.make("CartPole-v1"))

        observations = np.stack(
            [env.reset(seed=seed + i)[0] for i, env in enumerate(envs)]
        ).astype(np.float32)
        obs_size = observations.shape[1]
        actor = _make_mlp(obs_size, envs[0].action_space.n, 0.01)
        critic = _make_mlp(obs_size, 1, 1.0)
        actor_opt = torch.optim.Adam(actor.parameters(), lr=8e-4, eps=1e-5)
        critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-3, eps=1e-5)

        steps = 0
        while steps < max_steps:
            remaining = max_steps - steps
            active = min(num_envs, remaining)
            horizon = min(64, remaining // active)
            shape = (horizon, active)

            states = np.empty((*shape, obs_size), dtype=np.float32)
            next_states = np.empty_like(states)
            rewards = np.empty(shape, dtype=np.float32)
            terminated = np.empty(shape, dtype=np.bool_)
            truncated = np.empty(shape, dtype=np.bool_)
            actions = torch.empty(shape, dtype=torch.long)
            old_log_probs = torch.empty(shape, dtype=torch.float32)

            with torch.no_grad():
                for t in range(horizon):
                    states[t] = observations[:active]
                    logits = actor(torch.from_numpy(states[t]))
                    log_probs = F.log_softmax(logits, dim=-1)
                    sampled = torch.multinomial(log_probs.exp(), 1)
                    actions[t] = sampled.squeeze(-1)
                    old_log_probs[t] = log_probs.gather(1, sampled).squeeze(-1)

                    for i, action in enumerate(actions[t].tolist()):
                        obs, reward, term, trunc, _ = envs[i].step(action)
                        # Preserve the final observation for truncation bootstrapping.
                        next_states[t, i] = obs
                        rewards[t, i] = reward
                        terminated[t, i] = term
                        truncated[t, i] = trunc
                        if term or trunc:
                            obs, _ = envs[i].reset()
                        observations[i] = obs

                flat_states = torch.from_numpy(states).reshape(-1, obs_size)
                flat_next = torch.from_numpy(next_states).reshape(-1, obs_size)
                values = critic(flat_states).reshape(shape)
                next_values = critic(flat_next).reshape(shape)

                # Time is the first axis. Each column has its own GAE recurrence.
                advantages, returns = compute_gae(
                    torch.from_numpy(rewards),
                    values,
                    next_values,
                    torch.from_numpy(terminated),
                    torch.from_numpy(truncated),
                )
                advantages = advantages.reshape(-1)
                advantages = (advantages - advantages.mean()) / (
                    advantages.std(unbiased=False) + 1e-8
                )
                returns = returns.reshape(-1)

            flat_actions = actions.reshape(-1)
            flat_old_log_probs = old_log_probs.reshape(-1)
            batch_size = flat_actions.numel()
            actor_opt.param_groups[0]["lr"] = 8e-4 * (1.0 - 0.8 * steps / max_steps)
            steps += batch_size

            update_actor = True
            for _ in range(8):
                for idx in torch.randperm(batch_size).split(64):
                    batch_states = flat_states[idx]

                    if update_actor:
                        log_probs = F.log_softmax(actor(batch_states), dim=-1)
                        new_log_probs = log_probs.gather(
                            1, flat_actions[idx].unsqueeze(1)
                        ).squeeze(1)
                        old = flat_old_log_probs[idx]
                        with torch.no_grad():
                            log_ratio = new_log_probs - old
                            approx_kl = (torch.expm1(log_ratio) - log_ratio).mean()
                        if approx_kl.item() > 0.025:
                            update_actor = False
                        else:
                            entropy = -(log_probs.exp() * log_probs).sum(-1).mean()
                            loss = ppo_clip_loss(new_log_probs, old, advantages[idx])
                            actor_opt.zero_grad(set_to_none=True)
                            (loss - 0.005 * entropy).backward()
                            nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                            actor_opt.step()

                    predicted = critic(batch_states).squeeze(-1)
                    value_loss = 0.5 * F.mse_loss(predicted, returns[idx])
                    critic_opt.zero_grad(set_to_none=True)
                    value_loss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    critic_opt.step()

        eval_env = gym.make("CartPole-v1")
        try:
            actor.eval()
            scores = []
            with torch.inference_mode():
                for episode in range(10):
                    obs, _ = eval_env.reset(seed=seed + 10000 + episode)
                    score = 0.0
                    while True:
                        state = torch.as_tensor(obs, dtype=torch.float32)
                        action = actor(state).argmax().item()
                        obs, reward, term, trunc, _ = eval_env.step(action)
                        score += float(reward)
                        if term or trunc:
                            break
                    scores.append(score)
            return float(np.mean(scores))
        finally:
            eval_env.close()
    finally:
        for env in envs:
            env.close()
        torch.set_num_threads(previous_threads)

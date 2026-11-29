import copy
import random

import numpy as np
import torch
from torch import nn


def compute_group_advantages(rewards, eps=1e-8) -> torch.Tensor:
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, unbiased=False, keepdim=True)

    # A reduction can round the mean of identical floats away from their value.
    constant = (rewards == rewards[..., :1]).all(dim=-1, keepdim=True)
    centered = torch.where(constant, 0.0, rewards - mean)
    denominator = torch.where(constant, 1.0, std + eps)
    return centered / denominator


def grpo_loss(
    new_log_probs,
    old_log_probs,
    ref_log_probs,
    advantages,
    completion_mask,
    clip_eps=0.2,
    beta=0.04,
) -> torch.Tensor:
    ratio = torch.exp(new_log_probs - old_log_probs)
    adv = advantages.unsqueeze(-1)
    clipped_ratio = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    surr = torch.minimum(ratio * adv, clipped_ratio * adv)

    log_ratio_ref = ref_log_probs - new_log_probs
    kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
    per_token_loss = -(surr - beta * kl)
    return (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp_min(1.0)


class _SequencePolicy(nn.Module):
    """Autoregressive policy conditioned on position and the preceding token."""

    def __init__(self, vocab_size, seq_len, hidden_size=32):
        super().__init__()
        self.start_token = vocab_size
        self.position = nn.Embedding(seq_len, hidden_size)
        self.previous = nn.Embedding(vocab_size + 1, hidden_size)
        self.output = nn.Linear(hidden_size, vocab_size)
        nn.init.normal_(self.output.weight, std=0.01)
        nn.init.zeros_(self.output.bias)

    def forward(self):
        # Table axes are position, previous token (including BOS), and next token.
        hidden = self.position.weight[:, None, :] + self.previous.weight[None, :, :]
        return self.output(hidden.tanh()).log_softmax(dim=-1)


@torch.no_grad()
def _sample(log_probs, count, start_token):
    seq_len = log_probs.shape[0]
    probabilities = log_probs.exp()
    previous = torch.full(
        (count,), start_token, dtype=torch.long, device=log_probs.device
    )
    tokens = []
    contexts = []
    for position in range(seq_len):
        contexts.append(previous)
        previous = torch.multinomial(probabilities[position, previous], 1).squeeze(-1)
        tokens.append(previous)
    return torch.stack(contexts, dim=1), torch.stack(tokens, dim=1)


def train_toy_sequence_grpo(seed: int = 0, steps: int = 150) -> float:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    vocab_size = 8
    seq_len = 6
    group_size = 16
    num_groups = 8
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        policy = _SequencePolicy(vocab_size, seq_len).cpu()
        ref_policy = copy.deepcopy(policy).eval().requires_grad_(False)
        optimizer = torch.optim.Adam(policy.parameters(), lr=0.025)
        positions = torch.arange(seq_len, device="cpu")
        target = torch.tensor([1, 3, 5, 2, 7, 4], device="cpu")
        with torch.no_grad():
            ref_table = ref_policy()

        for _ in range(steps):
            log_probs = policy()
            with torch.no_grad():
                old_table = log_probs.detach()
                contexts, tokens = _sample(
                    old_table, num_groups * group_size, policy.start_token
                )
                rewards = (tokens == target).float().mean(dim=-1)
                advantages = compute_group_advantages(
                    rewards.reshape(num_groups, group_size)
                ).flatten()
                old_selected = old_table[positions, contexts, tokens]
                ref_selected = ref_table[positions, contexts, tokens]

            new_selected = log_probs[positions, contexts, tokens]
            loss = grpo_loss(
                new_selected,
                old_selected,
                ref_selected,
                advantages,
                torch.ones_like(new_selected),
                beta=0.02,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            _, samples = _sample(policy(), 64, policy.start_token)
            return (samples == target).float().mean(dim=-1).mean().item()
    finally:
        torch.set_num_threads(previous_threads)

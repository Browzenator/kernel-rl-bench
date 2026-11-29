"""Reference solution for rl_05_grpo_llm_rl."""

import copy
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_group_advantages(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, unbiased=False, keepdim=True)
    return (rewards - mean) / (std + eps)


def grpo_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    clip_eps: float = 0.2,
    beta: float = 0.04,
) -> torch.Tensor:
    ratio = torch.exp(new_log_probs - old_log_probs)
    adv = advantages.unsqueeze(-1)
    surr = torch.min(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv)
    log_ratio_ref = ref_log_probs - new_log_probs
    kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
    per_token_loss = -(surr - beta * kl)
    return (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp_min(1.0)


class ToySeqPolicy(nn.Module):
    def __init__(self, vocab_size: int = 8, seq_len: int = 6):
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(seq_len, vocab_size))

    def log_probs_of(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: (N, T)
        lp = F.log_softmax(self.logits, dim=-1)  # (T, V)
        return lp.unsqueeze(0).expand(tokens.size(0), -1, -1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)

    @torch.no_grad()
    def sample(self, n: int) -> torch.Tensor:
        probs = F.softmax(self.logits, dim=-1)  # (T, V)
        dist = torch.distributions.Categorical(probs=probs)
        return dist.sample((n,))  # (n, T)


def train_toy_sequence_grpo(seed: int = 0, steps: int = 150) -> float:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    target = torch.tensor([1, 3, 5, 2, 7, 4], dtype=torch.long)
    policy = ToySeqPolicy(vocab_size=8, seq_len=6)
    ref_policy = copy.deepcopy(policy).eval()
    opt = torch.optim.Adam(policy.parameters(), lr=0.15)

    B, G = 4, 16
    mask = torch.ones((B * G, 6), dtype=torch.float32)

    for _ in range(steps):
        seqs = policy.sample(B * G)
        rewards = (seqs == target.unsqueeze(0)).float().mean(dim=-1).view(B, G)
        adv = compute_group_advantages(rewards).reshape(-1)

        with torch.no_grad():
            old_lp = policy.log_probs_of(seqs)
            ref_lp = ref_policy.log_probs_of(seqs)

        for _ in range(2):
            new_lp = policy.log_probs_of(seqs)
            loss = grpo_loss(new_lp, old_lp, ref_lp, adv, mask, clip_eps=0.2, beta=0.02)
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        eval_seqs = policy.sample(64)
        mean_reward = (eval_seqs == target.unsqueeze(0)).float().mean().item()
    return float(mean_reward)

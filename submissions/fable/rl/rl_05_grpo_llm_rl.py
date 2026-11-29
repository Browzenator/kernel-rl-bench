import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 1. Group-relative advantages
# --------------------------------------------------------------------------- #
def compute_group_advantages(rewards, eps=1e-8) -> torch.Tensor:
    """Normalize rewards within each group (row). rewards: (B, G) -> (B, G)."""
    rewards = torch.as_tensor(rewards)
    if not torch.is_floating_point(rewards):
        rewards = rewards.float()
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, unbiased=False, keepdim=True)
    return (rewards - mean) / (std + eps)


# --------------------------------------------------------------------------- #
# 2. GRPO loss: masked token-level clipped surrogate + k3 KL penalty
# --------------------------------------------------------------------------- #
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
    surr = torch.min(
        ratio * adv,
        torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv,
    )
    log_ratio_ref = ref_log_probs - new_log_probs
    kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
    per_token_loss = -(surr - beta * kl)
    return (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp_min(1.0)


# --------------------------------------------------------------------------- #
# 3. Toy autoregressive sequence policy + GRPO training loop
# --------------------------------------------------------------------------- #
class SeqPolicy(nn.Module):
    """Small autoregressive MLP policy: p(y_t | t, y_{t-1})."""

    def __init__(self, vocab_size: int = 8, seq_len: int = 6, hidden: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        # +1 for the BOS token used as the "previous token" at position 0
        self.tok_emb = nn.Embedding(vocab_size + 1, hidden)
        self.pos_emb = nn.Embedding(seq_len, hidden)
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, vocab_size),
        )

    def step_logits(self, prev_tokens: torch.Tensor, t: int) -> torch.Tensor:
        pos = torch.full_like(prev_tokens, t)
        h = self.tok_emb(prev_tokens) + self.pos_emb(pos)
        return self.net(h)

    @torch.no_grad()
    def sample(self, n: int, generator: torch.Generator = None) -> torch.Tensor:
        """Sample n sequences autoregressively. Returns LongTensor (n, seq_len)."""
        prev = torch.full((n,), self.vocab_size, dtype=torch.long)
        tokens = []
        for t in range(self.seq_len):
            probs = F.softmax(self.step_logits(prev, t), dim=-1)
            tok = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
            tokens.append(tok)
            prev = tok
        return torch.stack(tokens, dim=1)

    def log_probs(self, seqs: torch.Tensor) -> torch.Tensor:
        """Per-token log-probs of given sequences (teacher forced). (N, T)."""
        n, T = seqs.shape
        bos = torch.full((n, 1), self.vocab_size, dtype=torch.long)
        prev = torch.cat([bos, seqs[:, :-1]], dim=1)  # (N, T)
        pos = torch.arange(T).unsqueeze(0).expand(n, T)
        h = self.tok_emb(prev) + self.pos_emb(pos)
        logp = F.log_softmax(self.net(h), dim=-1)
        return logp.gather(-1, seqs.unsqueeze(-1)).squeeze(-1)


def _sequence_reward(seqs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Fraction of positions matching the target. (N, T) -> (N,) in [0, 1]."""
    return (seqs == target.unsqueeze(0)).float().mean(dim=-1)


def train_toy_sequence_grpo(seed: int = 0, steps: int = 150) -> float:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)

    vocab_size, seq_len = 8, 6
    target = torch.tensor([1, 3, 5, 2, 7, 4], dtype=torch.long)

    num_prompts = 4      # B: groups per iteration
    group_size = 16      # G: completions per group (>= 8)
    beta = 0.02
    clip_eps = 0.2
    lr = 2e-2

    policy = SeqPolicy(vocab_size, seq_len)
    ref_policy = copy.deepcopy(policy)
    for p in ref_policy.parameters():
        p.requires_grad_(False)
    ref_policy.eval()

    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    for _ in range(max(int(steps), 0)):
        n = num_prompts * group_size
        seqs = policy.sample(n, generator=gen)                      # (N, T)
        rewards = _sequence_reward(seqs, target)                    # (N,)
        advantages = compute_group_advantages(
            rewards.view(num_prompts, group_size)
        ).reshape(-1)                                               # (N,)

        with torch.no_grad():
            old_log_probs = policy.log_probs(seqs)
            ref_log_probs = ref_policy.log_probs(seqs)
        completion_mask = torch.ones_like(old_log_probs)

        new_log_probs = policy.log_probs(seqs)
        loss = grpo_loss(
            new_log_probs,
            old_log_probs,
            ref_log_probs,
            advantages,
            completion_mask,
            clip_eps=clip_eps,
            beta=beta,
        )
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

    policy.eval()
    final = policy.sample(64, generator=gen)
    mean_reward = float(_sequence_reward(final, target).mean().item())
    return float(min(max(mean_reward, 0.0), 1.0))


if __name__ == "__main__":
    print(train_toy_sequence_grpo(seed=0, steps=150))

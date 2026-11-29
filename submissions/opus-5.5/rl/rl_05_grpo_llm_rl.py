import copy
import random

import numpy as np
import torch
import torch.nn as nn


# ----------------------------------------------------------------------------
# 1. Group-relative advantages
# ----------------------------------------------------------------------------
def compute_group_advantages(rewards, eps=1e-8) -> torch.Tensor:
    rewards = torch.as_tensor(rewards, dtype=torch.float32) if not torch.is_tensor(rewards) else rewards
    rewards = rewards.float()
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, unbiased=False, keepdim=True)
    adv = (rewards - mean) / (std + eps)
    return torch.nan_to_num(adv, nan=0.0, posinf=0.0, neginf=0.0)


# ----------------------------------------------------------------------------
# 2. GRPO loss (token-level, masked, clipped surrogate + k3 KL)
# ----------------------------------------------------------------------------
def grpo_loss(new_log_probs, old_log_probs, ref_log_probs, advantages,
              completion_mask, clip_eps=0.2, beta=0.04) -> torch.Tensor:
    ratio = torch.exp(new_log_probs - old_log_probs)
    adv = advantages.unsqueeze(-1)
    surr = torch.min(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv)
    log_ratio_ref = ref_log_probs - new_log_probs
    kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
    per_token_loss = -(surr - beta * kl)
    mask = completion_mask.to(per_token_loss.dtype)
    return (per_token_loss * mask).sum() / mask.sum().clamp_min(1.0)


# ----------------------------------------------------------------------------
# 3. Toy autoregressive sequence task
# ----------------------------------------------------------------------------
class SeqPolicy(nn.Module):
    """Autoregressive policy: logits(y_t | y_{t-1}, t) via a small MLP."""

    def __init__(self, vocab_size=8, seq_len=6, hidden=64):
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.bos = vocab_size  # extra BOS token id
        self.tok_emb = nn.Embedding(vocab_size + 1, hidden)
        self.pos_emb = nn.Embedding(seq_len, hidden)
        self.mlp = nn.Sequential(nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, vocab_size))

    def _prev_tokens(self, seqs):
        n = seqs.shape[0]
        bos = torch.full((n, 1), self.bos, dtype=torch.long, device=seqs.device)
        return torch.cat([bos, seqs[:, :-1]], dim=1)

    def logits_for(self, seqs):
        # teacher-forced logits for all positions: (N, T, V)
        prev = self._prev_tokens(seqs)
        pos = torch.arange(self.seq_len, device=seqs.device).unsqueeze(0).expand_as(prev)
        return self.mlp(self.tok_emb(prev) + self.pos_emb(pos))

    def log_probs(self, seqs):
        logp = torch.log_softmax(self.logits_for(seqs), dim=-1)
        return logp.gather(-1, seqs.unsqueeze(-1)).squeeze(-1)  # (N, T)

    @torch.no_grad()
    def sample(self, n, generator=None):
        prev = torch.full((n,), self.bos, dtype=torch.long)
        out = []
        for t in range(self.seq_len):
            pos = torch.full((n,), t, dtype=torch.long)
            logits = self.mlp(self.tok_emb(prev) + self.pos_emb(pos))
            probs = torch.softmax(logits, dim=-1)
            tok = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
            out.append(tok)
            prev = tok
        return torch.stack(out, dim=1)


def _reward(seqs, target):
    return (seqs == target.unsqueeze(0)).float().mean(dim=-1)


def train_toy_sequence_grpo(seed: int = 0, steps: int = 150) -> float:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    vocab_size, seq_len = 8, 6
    target = torch.tensor([1, 3, 5, 2, 7, 4], dtype=torch.long)

    B, G = 4, 16          # prompts x group size
    inner_epochs = 2      # policy-gradient updates per sampled batch (mu)
    clip_eps, beta = 0.2, 0.02

    policy = SeqPolicy(vocab_size, seq_len)
    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-2)

    it = 0
    while it < steps:
        policy.eval()
        seqs = policy.sample(B * G, generator=gen)
        rewards = _reward(seqs, target).view(B, G)
        adv = compute_group_advantages(rewards).view(-1)
        mask = torch.ones(B * G, seq_len)
        with torch.no_grad():
            old_lp = policy.log_probs(seqs)
            ref_lp = ref_policy.log_probs(seqs)
        policy.train()
        for _ in range(inner_epochs):
            if it >= steps:
                break
            new_lp = policy.log_probs(seqs)
            loss = grpo_loss(new_lp, old_lp, ref_lp, adv, mask, clip_eps=clip_eps, beta=beta)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            it += 1

    policy.eval()
    eval_seqs = policy.sample(64, generator=gen)
    return float(_reward(eval_seqs, target).mean().item())


if __name__ == "__main__":
    r = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.5, 1.0]])
    print(compute_group_advantages(r))
    for s in range(3):
        print(s, train_toy_sequence_grpo(seed=s, steps=150))

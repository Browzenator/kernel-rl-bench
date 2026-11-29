import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_group_advantages(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute group-relative normalized advantages for shape (B, G) rewards."""
    if not isinstance(rewards, torch.Tensor):
        rewards = torch.as_tensor(rewards, dtype=torch.float32)
    elif not rewards.is_floating_point():
        rewards = rewards.to(torch.float32)

    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, unbiased=False, keepdim=True)
    advantages = (rewards - mean) / (std + eps)
    all_equal = (rewards == rewards[..., :1]).all(dim=-1, keepdim=True)
    return torch.where(all_equal, torch.zeros_like(advantages), advantages)


def grpo_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    completion_mask: torch.Tensor,
    clip_eps: float = 0.2,
    beta: float = 0.04,
) -> torch.Tensor:
    """Compute token-level masked GRPO clipped surrogate loss with Schulman k3 KL penalty."""
    ratio = torch.exp(new_log_probs - old_log_probs)
    adv = advantages.unsqueeze(-1) if advantages.ndim == 1 else advantages
    surr = torch.min(
        ratio * adv,
        torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv,
    )
    log_ratio_ref = ref_log_probs - new_log_probs
    kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
    per_token_loss = -(surr - beta * kl)
    mask = completion_mask.to(dtype=per_token_loss.dtype)
    return (per_token_loss * mask).sum() / mask.sum().clamp_min(1.0)


class ToySequencePolicy(nn.Module):
    """Autoregressive GRU neural policy for fixed-length discrete token sequences."""

    def __init__(
        self,
        vocab_size: int = 8,
        seq_len: int = 6,
        embed_dim: int = 32,
        hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.bos_token = vocab_size
        self.tok_emb = nn.Embedding(vocab_size + 1, embed_dim)
        self.pos_emb = nn.Embedding(seq_len, embed_dim)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, vocab_size)

        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.2)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.5)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.1)
        nn.init.zeros_(self.head.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Compute per-token logits of shape (N, T, V) given tokens of shape (N, T)."""
        batch_size, seq_len = tokens.shape
        device = tokens.device
        bos = torch.full(
            (batch_size, 1), self.bos_token, dtype=torch.long, device=device
        )
        inp_tokens = torch.cat([bos, tokens[:, :-1]], dim=1)
        positions = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
        x = self.tok_emb(inp_tokens) + self.pos_emb(positions)
        h, _ = self.gru(x)
        return self.head(h)

    def sequence_log_probs(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return per-token log probabilities of shape (N, T) for given token sequences."""
        logits = self.forward(tokens)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)

    @torch.no_grad()
    def sample(self, batch_size: int) -> torch.Tensor:
        """Autoregressively sample a batch of sequences of shape (batch_size, seq_len)."""
        device = self.head.weight.device
        cur_tok = torch.full(
            (batch_size, 1), self.bos_token, dtype=torch.long, device=device
        )
        hidden = None
        sampled = []
        for t in range(self.seq_len):
            pos = torch.full((batch_size, 1), t, dtype=torch.long, device=device)
            x = self.tok_emb(cur_tok) + self.pos_emb(pos)
            out, hidden = self.gru(x, hidden)
            logits = self.head(out[:, 0, :])
            dist = torch.distributions.Categorical(logits=logits)
            next_tok = dist.sample()
            sampled.append(next_tok)
            cur_tok = next_tok.unsqueeze(1)
        return torch.stack(sampled, dim=1)


def train_toy_sequence_grpo(seed: int = 0, steps: int = 150) -> float:
    """Train a neural sequence policy with GRPO on ToySeq-V8L6 and return mean eval reward."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cpu")
    vocab_size = 8
    seq_len = 6
    target = torch.tensor([1, 3, 5, 2, 7, 4], dtype=torch.long, device=device)

    group_size = 64
    grpo_epochs = 2
    clip_eps = 0.2
    beta = 0.02
    lr = 8e-3

    policy = ToySequencePolicy(
        vocab_size=vocab_size,
        seq_len=seq_len,
        embed_dim=32,
        hidden_dim=32,
    ).to(device)

    ref_policy = copy.deepcopy(policy).to(device)
    ref_policy.eval()
    for param in ref_policy.parameters():
        param.requires_grad_(False)

    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    opt_steps = 0
    policy.train()
    while opt_steps < steps:
        with torch.no_grad():
            sequences = policy.sample(group_size)
            old_log_probs = policy.sequence_log_probs(sequences)
            ref_log_probs = ref_policy.sequence_log_probs(sequences)
            rewards = (sequences == target.unsqueeze(0)).to(torch.float32).mean(dim=-1)
            advantages = compute_group_advantages(rewards.unsqueeze(0)).squeeze(0)
            completion_mask = torch.ones_like(old_log_probs)

        n_epochs = min(grpo_epochs, steps - opt_steps)
        for _ in range(n_epochs):
            new_log_probs = policy.sequence_log_probs(sequences)
            loss = grpo_loss(
                new_log_probs=new_log_probs,
                old_log_probs=old_log_probs,
                ref_log_probs=ref_log_probs,
                advantages=advantages,
                completion_mask=completion_mask,
                clip_eps=clip_eps,
                beta=beta,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
            optimizer.step()
            opt_steps += 1

    policy.eval()
    with torch.no_grad():
        eval_sequences = policy.sample(64)
        eval_rewards = (eval_sequences == target.unsqueeze(0)).to(torch.float32).mean(dim=-1)
        return float(eval_rewards.mean().item())

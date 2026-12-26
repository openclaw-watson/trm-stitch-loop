"""Baseline Tiny Recursive Model (TRM) in pure PyTorch (CPU-friendly).

Inspired by:
- "Less is More: Recursive Reasoning with Tiny Networks" (arXiv:2510.04871)
- lucidrains/tiny-recursive-model

STITCH LOOP OPTIMIZATION SURFACE:
- Swap/upgrade MLPMixer1D (e.g., 2D Axial/Row-Col/Box Mixer, micro-Attention, SwiGLU)
- Simplify dual (y, z) recursion to STRM single-state EMA updates with jittered rates (arXiv:2611.23677)
- Tune n_latent_steps, n_sup_steps, hidden dim, residual gating, RMSNorm, Q-halting
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class MixerBlock(nn.Module):
    """Single 1D MLP-Mixer block (token-mixing + channel-mixing)."""

    def __init__(self, seq_len: int, dim: int, token_expansion: float = 2.0, channel_expansion: float = 2.0) -> None:
        super().__init__()
        token_hidden = max(16, int(seq_len * token_expansion))
        channel_hidden = max(32, int(dim * channel_expansion))

        self.norm1 = RMSNorm(dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(seq_len, token_hidden),
            nn.GELU(),
            nn.Linear(token_hidden, seq_len),
        )

        self.norm2 = RMSNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_hidden),
            nn.GELU(),
            nn.Linear(channel_hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Token mixing: [B, L, D] -> [B, D, L] -> MLP -> [B, L, D]
        h = self.norm1(x).transpose(1, 2)
        x = x + self.token_mlp(h).transpose(1, 2)
        # Channel mixing
        x = x + self.channel_mlp(self.norm2(x))
        return x


class MLPMixer1D(nn.Module):
    def __init__(self, seq_len: int, dim: int, depth: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([MixerBlock(seq_len=seq_len, dim=dim) for _ in range(depth)])
        self.final_norm = RMSNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x)


class TinyRecursiveModel(nn.Module):
    """Baseline 2-layer Tiny Recursive Model with nested (y, z) latent refinement."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        dim: int = 128,
        depth: int = 2,
        n_latent_steps: int = 4,
        n_sup_steps: int = 4,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.dim = dim
        self.n_latent_steps = n_latent_steps
        self.n_sup_steps = n_sup_steps

        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, dim) * 0.02)

        self.y_init = nn.Parameter(torch.randn(1, seq_len, dim) * 0.02)
        self.z_init = nn.Parameter(torch.randn(1, seq_len, dim) * 0.02)

        self.net = MLPMixer1D(seq_len=seq_len, dim=dim, depth=depth)
        self.out_head = nn.Linear(dim, vocab_size)
        self.halt_head = nn.Linear(dim, 1)

    def init_states(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        y = self.y_init.expand(batch_size, -1, -1).to(device)
        z = self.z_init.expand(batch_size, -1, -1).to(device)
        return y, z

    def latent_recursion(
        self,
        x_emb: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        n_latent_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        steps = self.n_latent_steps if n_latent_steps is None else n_latent_steps
        for _ in range(steps):
            z = self.net(x_emb + y + z)
        y = self.net(y + z)
        return y, z

    def forward_step(
        self,
        x_emb: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one deep-supervision step and return (y, z, logits, halt_logit)."""
        # Detach recurrent states between supervision steps (TRM trick for fast CPU training)
        y, z = self.latent_recursion(x_emb, y, z)
        logits = self.out_head(y)
        halt_logit = self.halt_head(y.mean(dim=1)).squeeze(-1)
        return y.detach(), z.detach(), logits, halt_logit

    def compute_loss(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        n_sup_steps: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Deep supervision loss across outer refinement steps."""
        x_emb = self.token_emb(x) + self.pos_emb
        y, z = self.init_states(x.size(0), x.device)
        steps = self.n_sup_steps if n_sup_steps is None else n_sup_steps

        total_loss = torch.zeros((), device=x.device)
        last_logits = None
        for _ in range(steps):
            y, z, logits, halt_logit = self.forward_step(x_emb, y, z)
            ce_loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1))

            with torch.no_grad():
                exact_ok = (logits.argmax(dim=-1) == targets).all(dim=1).float()
            halt_loss = F.binary_cross_entropy_with_logits(halt_logit, exact_ok)

            total_loss = total_loss + ce_loss + 0.1 * halt_loss
            last_logits = logits

        assert last_logits is not None
        with torch.no_grad():
            exact_acc = (last_logits.argmax(dim=-1) == targets).all(dim=1).float().mean().item()
        return total_loss / steps, {"train_exact_batch": exact_acc}

    @torch.no_grad()
    def predict_logits(
        self,
        x: torch.Tensor,
        max_steps: int = 8,
        halt_threshold: float = 0.85,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Iterative test-time refinement returning per-token logits and exit steps."""
        x_emb = self.token_emb(x) + self.pos_emb
        B, L = x.shape
        y, z = self.init_states(B, x.device)

        exit_steps = torch.full((B,), max_steps, dtype=torch.long, device=x.device)
        if halt_threshold > 1.0:
            logits = torch.empty((B, L, self.vocab_size), dtype=x_emb.dtype, device=x.device)
            for _ in range(max_steps):
                y, z, logits, _ = self.forward_step(x_emb, y, z)
            return logits, exit_steps

        final_logits = torch.empty((B, L, self.vocab_size), dtype=x_emb.dtype, device=x.device)
        halted = torch.zeros(B, dtype=torch.bool, device=x.device)

        last_logits: torch.Tensor | None = None
        for step in range(1, max_steps + 1):
            y, z, logits, halt_logit = self.forward_step(x_emb, y, z)
            last_logits = logits
            halt_prob = torch.sigmoid(halt_logit)

            newly_halted = (~halted) & (halt_prob >= halt_threshold)
            if newly_halted.any():
                final_logits[newly_halted] = logits[newly_halted]
                exit_steps[newly_halted] = step
                halted = halted | newly_halted

            if halted.all():
                break

        assert last_logits is not None
        if (~halted).any():
            final_logits[~halted] = last_logits[~halted]

        return final_logits, exit_steps

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        max_steps: int = 8,
        halt_threshold: float = 0.85,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Iterative test-time refinement with early halting."""
        final_logits, exit_steps = self.predict_logits(
            x,
            max_steps=max_steps,
            halt_threshold=halt_threshold,
        )
        return final_logits.argmax(dim=-1), exit_steps

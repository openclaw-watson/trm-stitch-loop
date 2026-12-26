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

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _resolve_grid_shape(
    seq_len: int,
    grid_h: int | None,
    grid_w: int | None,
) -> tuple[int, int] | None:
    """Resolve 2D grid dimensions or return None to fall back to 1D mixing."""
    if grid_h is None and grid_w is None:
        side = math.isqrt(seq_len)
        if side > 0 and side * side == seq_len:
            return side, side
        return None
    if grid_h is None or grid_w is None:
        raise ValueError("grid_h and grid_w must either both be provided or both be None")
    if grid_h <= 0 or grid_w <= 0 or grid_h * grid_w != seq_len:
        raise ValueError(
            f"Invalid grid dimensions ({grid_h}, {grid_w}) for seq_len={seq_len}"
        )
    return grid_h, grid_w


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class MixerBlock(nn.Module):
    """Single MLP-Mixer block (2D axial token-mixing or 1D fallback + channel-mixing)."""

    def __init__(
        self,
        seq_len: int,
        dim: int,
        token_expansion: float = 2.0,
        channel_expansion: float = 2.0,
        grid_h: int | None = None,
        grid_w: int | None = None,
    ) -> None:
        super().__init__()
        grid_shape = _resolve_grid_shape(seq_len, grid_h, grid_w)
        self.grid_h: int | None = grid_shape[0] if grid_shape is not None else None
        self.grid_w: int | None = grid_shape[1] if grid_shape is not None else None

        channel_hidden = max(32, int(dim * channel_expansion))

        self.norm1 = RMSNorm(dim)
        if grid_shape is not None:
            h_len, w_len = grid_shape
            row_hidden = max(16, int(w_len * token_expansion))
            col_hidden = max(16, int(h_len * token_expansion))
            self.row_mlp = nn.Sequential(
                nn.Linear(w_len, row_hidden),
                nn.GELU(),
                nn.Linear(row_hidden, w_len),
            )
            self.col_mlp = nn.Sequential(
                nn.Linear(h_len, col_hidden),
                nn.GELU(),
                nn.Linear(col_hidden, h_len),
            )
            self.token_mlp: nn.Sequential | None = None
        else:
            token_hidden = max(16, int(seq_len * token_expansion))
            self.row_mlp = None
            self.col_mlp = None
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
        if self.grid_h is not None and self.grid_w is not None:
            B, L, D = x.shape
            h = self.norm1(x).view(B, self.grid_h, self.grid_w, D)
            # Row mixing across width W: [B, H, W, D] -> [B, H, D, W] -> row_mlp -> [B, H, W, D]
            row_out = self.row_mlp(h.transpose(2, 3)).transpose(2, 3)
            # Column mixing across height H: [B, H, W, D] -> [B, D, W, H] -> col_mlp -> [B, H, W, D]
            col_out = self.col_mlp(h.transpose(1, 3)).transpose(1, 3)
            x = (x.reshape(B, self.grid_h, self.grid_w, D) + row_out + col_out).view(B, L, D)
        else:
            assert self.token_mlp is not None
            # 1D token mixing fallback: [B, L, D] -> [B, D, L] -> MLP -> [B, L, D]
            h = self.norm1(x).transpose(1, 2)
            x = x + self.token_mlp(h).transpose(1, 2)
        # Channel mixing
        x = x + self.channel_mlp(self.norm2(x))
        return x


class MLPMixer1D(nn.Module):
    def __init__(
        self,
        seq_len: int,
        dim: int,
        depth: int = 2,
        grid_h: int | None = None,
        grid_w: int | None = None,
    ) -> None:
        super().__init__()
        grid_shape = _resolve_grid_shape(seq_len, grid_h, grid_w)
        resolved_h = grid_shape[0] if grid_shape is not None else None
        resolved_w = grid_shape[1] if grid_shape is not None else None
        self.blocks = nn.ModuleList(
            [
                MixerBlock(seq_len=seq_len, dim=dim, grid_h=resolved_h, grid_w=resolved_w)
                for _ in range(depth)
            ]
        )
        self.final_norm = RMSNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x)


class TinyRecursiveModel(nn.Module):
    """Tiny Recursive Model with STRM single-state EMA updates (arXiv:2611.23677)."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        dim: int = 128,
        depth: int = 2,
        n_latent_steps: int = 1,
        n_sup_steps: int = 4,
        ema_alpha_min: float = 0.3,
        ema_alpha_max: float = 0.7,
        ema_alpha_eval: float = 0.5,
        grid_h: int | None = None,
        grid_w: int | None = None,
    ) -> None:
        super().__init__()
        if not (0.0 < ema_alpha_min <= ema_alpha_max <= 1.0):
            raise ValueError(
                f"Expected 0 < ema_alpha_min <= ema_alpha_max <= 1, got [{ema_alpha_min}, {ema_alpha_max}]"
            )
        if not (0.0 < ema_alpha_eval <= 1.0):
            raise ValueError(f"Expected 0 < ema_alpha_eval <= 1, got {ema_alpha_eval}")
        grid_shape = _resolve_grid_shape(seq_len, grid_h, grid_w)
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.dim = dim
        # Retained for constructor backward compatibility; STRM runs 1 pass per step.
        self.n_latent_steps = n_latent_steps
        self.n_sup_steps = n_sup_steps
        self.grid_h: int | None = grid_shape[0] if grid_shape is not None else None
        self.grid_w: int | None = grid_shape[1] if grid_shape is not None else None
        self.ema_alpha_min = ema_alpha_min
        self.ema_alpha_max = ema_alpha_max
        self.ema_alpha_eval = ema_alpha_eval

        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, dim) * 0.02)

        self.h_init = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        self.net = MLPMixer1D(
            seq_len=seq_len,
            dim=dim,
            depth=depth,
            grid_h=self.grid_h,
            grid_w=self.grid_w,
        )
        self.out_head = nn.Linear(dim, vocab_size)
        self.halt_head = nn.Linear(dim, 1)

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.h_init.expand(batch_size, self.seq_len, self.dim).to(device)

    def _sample_alpha(self, x_emb: torch.Tensor) -> torch.Tensor | float:
        if not self.training:
            return self.ema_alpha_eval
        if self.ema_alpha_min == self.ema_alpha_max:
            return self.ema_alpha_min
        return torch.empty(
            (x_emb.size(0), 1, 1),
            device=x_emb.device,
            dtype=x_emb.dtype,
        ).uniform_(self.ema_alpha_min, self.ema_alpha_max)

    def strm_step(self, x_emb: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Run one STRM single-state EMA update."""
        alpha = self._sample_alpha(x_emb)
        h_cand = self.net(x_emb + h)
        return (1.0 - alpha) * h + alpha * h_cand

    def forward_step(
        self,
        x_emb: torch.Tensor,
        h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one deep-supervision step and return (detached_h, logits, halt_logit)."""
        # Detach recurrent state between supervision steps to keep CPU backward graphs short
        h = self.strm_step(x_emb, h)
        logits = self.out_head(h)
        halt_logit = self.halt_head(h.mean(dim=1)).squeeze(-1)
        return h.detach(), logits, halt_logit

    def compute_loss(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        n_sup_steps: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Deep supervision loss across outer refinement steps."""
        x_emb = self.token_emb(x) + self.pos_emb
        h = self.init_state(x.size(0), x.device)
        steps = self.n_sup_steps if n_sup_steps is None else n_sup_steps

        total_loss = torch.zeros((), device=x.device)
        last_logits = None
        for _ in range(steps):
            h, logits, halt_logit = self.forward_step(x_emb, h)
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
    def predict(
        self,
        x: torch.Tensor,
        max_steps: int = 16,
        halt_threshold: float = 0.85,
        min_steps: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Iterative test-time refinement with early halting."""
        x_emb = self.token_emb(x) + self.pos_emb
        B = x.size(0)
        h = self.init_state(B, x.device)

        final_preds = torch.zeros_like(x)
        halted = torch.zeros(B, dtype=torch.bool, device=x.device)
        exit_steps = torch.full((B,), max_steps, dtype=torch.long, device=x.device)

        for step in range(1, max_steps + 1):
            h, logits, halt_logit = self.forward_step(x_emb, h)
            preds = logits.argmax(dim=-1)
            halt_prob = torch.sigmoid(halt_logit)

            if step >= min_steps:
                newly_halted = (~halted) & (halt_prob >= halt_threshold)
                if newly_halted.any():
                    final_preds[newly_halted] = preds[newly_halted]
                    exit_steps[newly_halted] = step
                    halted = halted | newly_halted

                if halted.all():
                    break

        if (~halted).any():
            final_preds[~halted] = preds[~halted]

        return final_preds, exit_steps

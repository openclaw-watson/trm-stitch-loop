"""Resolution-invariant 2D Tiny Recursive Model (STRM baseline) for Benchmark v2.

100% domain-agnostic and grid-size invariant: a model trained on H_train x W_train
can run zero-shot on arbitrary H_eval x W_eval grids (e.g., 9x9 -> 15x15).

STITCH LOOP RESEARCH SURFACE (ALL CHANGES MUST BE DOMAIN-AGNOSTIC):
- Multi-timescale per-channel STRM EMA + slow-channel readout (arXiv:2611.23677)
- Resolution-invariant global mixing (2D RoPE / relative-pos axial attention,
  row/col global pooling/gating, multi-scale dilated convolutions)
- Contractive / gated / denoising recursion for stable OOD depth extrapolation
- Intrinsic uncertainty/energy halting and adaptive test-time depth scaling
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)


class SpatialConvBlock(nn.Module):
    """Resolution-invariant 2D spatial block: 3x3 depthwise conv + global row/col mean + channel MLP."""

    def __init__(self, dim: int, channel_expansion: float = 2.0) -> None:
        super().__init__()
        channel_hidden = max(32, int(dim * channel_expansion))

        self.norm_spatial = RMSNorm(dim)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        nn.init.normal_(self.dwconv.weight, std=0.05)
        if self.dwconv.bias is not None:
            nn.init.zeros_(self.dwconv.bias)

        # Lightweight resolution-invariant row/col summary projections
        self.row_proj = nn.Linear(dim, dim, bias=False)
        self.col_proj = nn.Linear(dim, dim, bias=False)
        nn.init.normal_(self.row_proj.weight, std=0.02)
        nn.init.normal_(self.col_proj.weight, std=0.02)

        self.norm_channel = RMSNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_hidden),
            nn.GELU(),
            nn.Linear(channel_hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, W, D]
        h = self.norm_spatial(x)
        h_dw = self.dwconv(h.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        h_row = self.row_proj(h.mean(dim=2, keepdim=True))
        h_col = self.col_proj(h.mean(dim=1, keepdim=True))
        x = x + h_dw + h_row + h_col
        x = x + self.channel_mlp(self.norm_channel(x))
        return x


class ResolutionInvariantNet(nn.Module):
    def __init__(self, dim: int, depth: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([SpatialConvBlock(dim=dim) for _ in range(depth)])
        self.final_norm = RMSNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x)


class TinyRecursiveModel(nn.Module):
    """Resolution-invariant Tiny Recursive Model with multi-timescale STRM and slow-channel readout."""

    def __init__(
        self,
        vocab_size: int,
        dim: int = 128,
        depth: int = 2,
        n_sup_steps: int = 6,
        ema_alpha_min: float = 0.05,
        ema_alpha_max: float = 0.85,
        alpha_jitter_std: float = 0.35,
        slow_dim: int | None = None,
    ) -> None:
        super().__init__()
        if not (0.0 < ema_alpha_min <= ema_alpha_max < 1.0):
            raise ValueError(
                f"Expected 0 < ema_alpha_min <= ema_alpha_max < 1, got [{ema_alpha_min}, {ema_alpha_max}]"
            )
        if alpha_jitter_std < 0.0:
            raise ValueError(f"Expected alpha_jitter_std >= 0, got {alpha_jitter_std}")

        resolved_slow_dim = max(1, dim // 2) if slow_dim is None else slow_dim
        if not (0 < resolved_slow_dim <= dim):
            raise ValueError(f"Expected 0 < slow_dim <= dim ({dim}), got {resolved_slow_dim}")

        self.vocab_size = vocab_size
        self.dim = dim
        self.depth = depth
        self.n_sup_steps = n_sup_steps
        self.ema_alpha_min = ema_alpha_min
        self.ema_alpha_max = ema_alpha_max
        self.alpha_jitter_std = alpha_jitter_std
        self.slow_dim = resolved_slow_dim

        # Log-spaced per-channel EMA rates from fast working-memory (index 0) to slow readout (index dim - 1)
        alpha_init = torch.exp(
            torch.linspace(math.log(ema_alpha_max), math.log(ema_alpha_min), steps=dim)
        )
        self.log_alpha_c = nn.Parameter(torch.logit(alpha_init))

        self.token_emb = nn.Embedding(vocab_size, dim)
        self.h_init = nn.Parameter(torch.randn(1, 1, 1, dim) * 0.02)

        self.net = ResolutionInvariantNet(dim=dim, depth=depth)
        self.out_head = nn.Linear(self.slow_dim, vocab_size)
        self.halt_head = nn.Linear(dim, 1)

    def init_state(self, batch_size: int, grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
        return self.h_init.expand(batch_size, grid_h, grid_w, -1).to(device)

    def get_alpha(self) -> torch.Tensor:
        """Return per-channel EMA decay rates alpha_c = sigmoid(log_alpha_c) of shape [D]."""
        return torch.sigmoid(self.log_alpha_c)

    def _slow_channels(self, h: torch.Tensor) -> torch.Tensor:
        """Extract the slowest slow_dim readout channels from state h[..., D]."""
        return h[..., -self.slow_dim :]

    def _sample_alpha(self, x_emb: torch.Tensor) -> torch.Tensor:
        log_alpha = self.log_alpha_c.to(device=x_emb.device, dtype=x_emb.dtype).view(1, 1, 1, self.dim)
        if self.training and self.alpha_jitter_std > 0.0:
            # Per-sample logit-space jitter preserves fast-to-slow channel ordering while varying step rate
            jitter = torch.empty(
                (x_emb.size(0), 1, 1, 1),
                device=x_emb.device,
                dtype=x_emb.dtype,
            ).uniform_(-self.alpha_jitter_std, self.alpha_jitter_std)
            log_alpha = log_alpha + jitter
        return torch.sigmoid(log_alpha)

    def strm_step(self, x_emb: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        alpha = self._sample_alpha(x_emb)
        h_cand = self.net(x_emb + h)
        return (1.0 - alpha) * h + alpha * h_cand

    def forward_step(
        self,
        x_emb: torch.Tensor,
        h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one supervision step on [B, H, W, D] tensors."""
        h = self.strm_step(x_emb, h)
        logits = self.out_head(self._slow_channels(h))  # [B, H, W, V]
        halt_logit = self.halt_head(h.mean(dim=(1, 2))).squeeze(-1)  # [B]
        return h.detach(), logits, halt_logit

    def compute_loss(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        grid_h: int,
        grid_w: int,
        n_sup_steps: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Deep supervision loss across outer STRM steps."""
        B = x.size(0)
        x_2d = x.view(B, grid_h, grid_w)
        x_emb = self.token_emb(x_2d)
        h = self.init_state(B, grid_h, grid_w, x.device)
        steps = self.n_sup_steps if n_sup_steps is None else n_sup_steps

        total_loss = torch.zeros((), device=x.device)
        last_logits = None
        for _ in range(steps):
            h, logits, halt_logit = self.forward_step(x_emb, h)
            flat_logits = logits.reshape(B, grid_h * grid_w, self.vocab_size)
            ce_loss = F.cross_entropy(
                flat_logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
            )
            with torch.no_grad():
                exact_ok = (flat_logits.argmax(dim=-1) == targets).all(dim=1).float()
            halt_loss = F.binary_cross_entropy_with_logits(halt_logit, exact_ok)
            total_loss = total_loss + ce_loss + 0.1 * halt_loss
            last_logits = flat_logits

        assert last_logits is not None
        with torch.no_grad():
            exact_acc = (last_logits.argmax(dim=-1) == targets).all(dim=1).float().mean().item()
        return total_loss / steps, {"train_exact_batch": exact_acc}

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        grid_h: int,
        grid_w: int,
        max_steps: int = 12,
        min_steps: int = 3,
        patience: int = 2,
        halt_threshold: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolution-invariant iterative refinement with intrinsic prediction-stability halting."""
        if patience < 1:
            raise ValueError(f"Expected patience >= 1, got {patience}")

        B = x.size(0)
        x_2d = x.view(B, grid_h, grid_w)
        active_x_emb = self.token_emb(x_2d)
        active_h = self.init_state(B, grid_h, grid_w, x.device)
        active_idx = torch.arange(B, device=x.device)

        final_preds = torch.zeros_like(x)
        exit_steps = torch.full((B,), max_steps, dtype=torch.long, device=x.device)
        stable_steps = torch.zeros(B, dtype=torch.long, device=x.device)
        prev_preds: torch.Tensor | None = None

        for step in range(1, max_steps + 1):
            active_h, logits, halt_logit = self.forward_step(active_x_emb, active_h)
            preds = logits.reshape(active_idx.numel(), grid_h * grid_w, self.vocab_size).argmax(dim=-1)

            if prev_preds is not None:
                same = (preds == prev_preds).all(dim=1)
                stable_steps[active_idx] = torch.where(
                    same,
                    stable_steps[active_idx] + 1,
                    torch.zeros_like(stable_steps[active_idx]),
                )

            if step >= min_steps:
                should_halt = stable_steps[active_idx] >= patience
                if halt_threshold is not None:
                    should_halt = should_halt | (torch.sigmoid(halt_logit) >= halt_threshold)
                if should_halt.any():
                    halted_global = active_idx[should_halt]
                    final_preds[halted_global] = preds[should_halt]
                    exit_steps[halted_global] = step
                    keep = ~should_halt
                    if not keep.any():
                        active_idx = active_idx[keep]
                        prev_preds = None
                        break
                    active_idx = active_idx[keep]
                    active_x_emb = active_x_emb[keep]
                    active_h = active_h[keep]
                    prev_preds = preds[keep]
                    continue

            prev_preds = preds

        if active_idx.numel() > 0 and prev_preds is not None:
            final_preds[active_idx] = prev_preds

        return final_preds, exit_steps

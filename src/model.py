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
    """Resolution-invariant Tiny Recursive Model with STRM single-state EMA updates."""

    def __init__(
        self,
        vocab_size: int,
        dim: int = 128,
        depth: int = 2,
        n_sup_steps: int = 6,
        ema_alpha_min: float = 0.3,
        ema_alpha_max: float = 0.7,
        ema_alpha_eval: float = 0.5,
        changed_weight_beta: float = 0.65,
        changed_weight_max: float = 4.0,
        changed_weight_final: float = 1.25,
        changed_weight_anneal_start: float = 0.7,
    ) -> None:
        super().__init__()
        if not (0.0 < ema_alpha_min <= ema_alpha_max <= 1.0):
            raise ValueError(f"Expected 0 < ema_alpha_min <= ema_alpha_max <= 1, got [{ema_alpha_min}, {ema_alpha_max}]")
        if not (0.0 < ema_alpha_eval <= 1.0):
            raise ValueError(f"Expected 0 < ema_alpha_eval <= 1, got {ema_alpha_eval}")
        if changed_weight_beta < 0.0:
            raise ValueError(f"Expected changed_weight_beta >= 0, got {changed_weight_beta}")
        if changed_weight_max < 1.0:
            raise ValueError(f"Expected changed_weight_max >= 1.0, got {changed_weight_max}")
        if not (1.0 <= changed_weight_final <= changed_weight_max):
            raise ValueError(
                f"Expected 1.0 <= changed_weight_final <= changed_weight_max, "
                f"got {changed_weight_final} vs {changed_weight_max}"
            )
        if not (0.0 <= changed_weight_anneal_start <= 1.0):
            raise ValueError(f"Expected 0.0 <= changed_weight_anneal_start <= 1.0, got {changed_weight_anneal_start}")

        self.vocab_size = vocab_size
        self.dim = dim
        self.depth = depth
        self.n_sup_steps = n_sup_steps
        self.ema_alpha_min = ema_alpha_min
        self.ema_alpha_max = ema_alpha_max
        self.ema_alpha_eval = ema_alpha_eval
        self.changed_weight_beta = changed_weight_beta
        self.changed_weight_max = changed_weight_max
        self.changed_weight_final = changed_weight_final
        self.changed_weight_anneal_start = changed_weight_anneal_start

        self.token_emb = nn.Embedding(vocab_size, dim)
        self.h_init = nn.Parameter(torch.randn(1, 1, 1, dim) * 0.02)

        self.net = ResolutionInvariantNet(dim=dim, depth=depth)
        self.out_head = nn.Linear(dim, vocab_size)
        self.halt_head = nn.Linear(dim, 1)

    def init_state(self, batch_size: int, grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
        return self.h_init.expand(batch_size, grid_h, grid_w, -1).to(device)

    def _sample_alpha(self, x_emb: torch.Tensor) -> torch.Tensor | float:
        if not self.training:
            return self.ema_alpha_eval
        if self.ema_alpha_min == self.ema_alpha_max:
            return self.ema_alpha_min
        return torch.empty(
            (x_emb.size(0), 1, 1, 1),
            device=x_emb.device,
            dtype=x_emb.dtype,
        ).uniform_(self.ema_alpha_min, self.ema_alpha_max)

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
        logits = self.out_head(h)  # [B, H, W, V]
        halt_logit = self.halt_head(h.mean(dim=(1, 2))).squeeze(-1)  # [B]
        return h.detach(), logits, halt_logit

    def _compute_changed_weight(self, changed_mask: torch.Tensor, progress: float = 0.0) -> float:
        """Compute smooth, bounded inverse-sparsity weight for changed cells with late annealing."""
        if changed_mask.numel() == 0:
            return 1.0
        changed_frac = float(changed_mask.float().mean().item())
        p = max(1e-3, min(1.0 - 1e-6, changed_frac))
        raw_ratio = (1.0 - p) / p
        w_target = min(self.changed_weight_max, max(1.0, raw_ratio**self.changed_weight_beta))

        prog = min(1.0, max(0.0, float(progress)))
        if prog <= self.changed_weight_anneal_start or self.changed_weight_anneal_start >= 1.0:
            return w_target
        w_end = min(w_target, self.changed_weight_final)
        t = (prog - self.changed_weight_anneal_start) / (1.0 - self.changed_weight_anneal_start)
        decay = 0.5 * (1.0 + math.cos(math.pi * t))
        return w_end + (w_target - w_end) * decay

    def compute_loss(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        grid_h: int,
        grid_w: int,
        n_sup_steps: int | None = None,
        progress: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Deep supervision loss across outer STRM steps with sparsity-adaptive cell weighting."""
        B = x.size(0)
        x_2d = x.view(B, grid_h, grid_w)
        x_emb = self.token_emb(x_2d)
        h = self.init_state(B, grid_h, grid_w, x.device)
        steps = self.n_sup_steps if n_sup_steps is None else n_sup_steps

        flat_targets = targets.reshape(-1)
        with torch.no_grad():
            changed_mask = flat_targets != x.reshape(-1)
            changed_w = self._compute_changed_weight(changed_mask, progress=progress)
            cell_weights = 1.0 + (changed_w - 1.0) * changed_mask.to(x_emb.dtype)
            weight_denom = cell_weights.sum().clamp_min(1e-6)

        total_loss = torch.zeros((), device=x.device)
        last_logits = None
        for _ in range(steps):
            h, logits, halt_logit = self.forward_step(x_emb, h)
            flat_logits = logits.reshape(B, grid_h * grid_w, self.vocab_size)
            per_cell_ce = F.cross_entropy(
                flat_logits.reshape(-1, self.vocab_size),
                flat_targets,
                reduction="none",
            )
            ce_loss = (per_cell_ce * cell_weights).sum() / weight_denom
            with torch.no_grad():
                exact_ok = (flat_logits.argmax(dim=-1) == targets).all(dim=1).float()
            halt_loss = F.binary_cross_entropy_with_logits(halt_logit, exact_ok)
            total_loss = total_loss + ce_loss + 0.1 * halt_loss
            last_logits = flat_logits

        assert last_logits is not None
        with torch.no_grad():
            exact_acc = (last_logits.argmax(dim=-1) == targets).all(dim=1).float().mean().item()
        return total_loss / steps, {
            "train_exact_batch": exact_acc,
            "changed_cell_weight": changed_w,
        }

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        grid_h: int,
        grid_w: int,
        max_steps: int = 12,
        halt_threshold: float = 0.99,
        min_steps: int = 6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Resolution-invariant iterative refinement with early halting."""
        B = x.size(0)
        x_2d = x.view(B, grid_h, grid_w)
        x_emb = self.token_emb(x_2d)
        h = self.init_state(B, grid_h, grid_w, x.device)

        final_preds = torch.zeros_like(x)
        halted = torch.zeros(B, dtype=torch.bool, device=x.device)
        exit_steps = torch.full((B,), max_steps, dtype=torch.long, device=x.device)

        preds = final_preds
        for step in range(1, max_steps + 1):
            h, logits, halt_logit = self.forward_step(x_emb, h)
            preds = logits.reshape(B, grid_h * grid_w, self.vocab_size).argmax(dim=-1)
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

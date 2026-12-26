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
from typing import Any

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


class AxialConvMixerBlock(nn.Module):
    """2D spatial mixer block: grouped row/column/box mixing via bmm, 3x3 depthwise conv, and channel MLP."""

    _FUSED_FULL_MAX_TOKENS = 49
    _FUSED_FULL_MAX_BYTES = int(2.6 * 1024 * 1024)

    def __init__(
        self,
        grid_h: int,
        grid_w: int,
        dim: int,
        box_shape: tuple[int, int] | None = None,
        groups: int = 8,
        channel_expansion: float = 2.0,
    ) -> None:
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.box_shape = box_shape
        self.groups = math.gcd(dim, groups)

        channel_hidden = max(32, int(dim * channel_expansion))

        self.norm_spatial = RMSNorm(dim)
        # Per-group linear spatial mixing matrices executed via batched SGEMM (torch.bmm)
        self.row_weight = nn.Parameter(torch.randn(self.groups, grid_w, grid_w) * 0.05)
        self.col_weight = nn.Parameter(torch.randn(self.groups, grid_h, grid_h) * 0.05)

        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        nn.init.normal_(self.dwconv.weight, std=0.05)
        if self.dwconv.bias is not None:
            nn.init.zeros_(self.dwconv.bias)

        if box_shape is not None:
            box_size = box_shape[0] * box_shape[1]
            self.box_weight: nn.Parameter | None = nn.Parameter(
                torch.randn(self.groups, box_size, box_size) * 0.05
            )
        else:
            self.box_weight = None

        self.norm_channel = RMSNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_hidden),
            nn.GELU(),
            nn.Linear(channel_hidden, dim),
        )

        # Plain Python attributes (not registered buffers) so state_dict() stays unchanged.
        self._fused_spatial_weight: torch.Tensor | None = None
        self._fused_spatial_bias: torch.Tensor | None = None
        self._fused_spatial_mode: str | None = None
        self._fused_cache_key: tuple[object, ...] | None = None

    def _clear_fused_cache(self) -> None:
        self._fused_spatial_weight = None
        self._fused_spatial_bias = None
        self._fused_spatial_mode = None
        self._fused_cache_key = None

    def train(self, mode: bool = True) -> AxialConvMixerBlock:
        if mode:
            self._clear_fused_cache()
        return super().train(mode)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._clear_fused_cache()
        super()._load_from_state_dict(*args, **kwargs)

    def _spatial_cache_key(self, x: torch.Tensor) -> tuple[object, ...]:
        params: tuple[torch.Tensor | None, ...] = (
            self.row_weight,
            self.col_weight,
            self.box_weight,
            self.dwconv.weight,
            self.dwconv.bias,
        )
        versions = tuple(None if p is None else (id(p), p._version) for p in params)
        return (x.device, x.dtype, x.shape[1], x.shape[2], x.shape[3], versions)

    def _build_fused_spatial_operator(self, x: torch.Tensor) -> None:
        _, H, W, D = x.shape
        G = self.groups
        C = D // G
        L = H * W
        device = x.device
        dtype = x.dtype

        with torch.inference_mode(False), torch.no_grad():
            w_grouped = torch.zeros((G, L, L), device=device, dtype=dtype)
            w_4d = w_grouped.view(G, H, W, H, W)

            row_w = self.row_weight.to(device=device, dtype=dtype)
            idx_h = torch.arange(H, device=device)
            w_4d[:, idx_h, :, idx_h, :] += row_w.unsqueeze(0)

            col_w = self.col_weight.to(device=device, dtype=dtype)
            idx_w = torch.arange(W, device=device)
            w_4d[:, :, idx_w, :, idx_w] += col_w.unsqueeze(0)

            if self.box_weight is not None and self.box_shape is not None:
                box_h, box_w = self.box_shape
                n_br = H // box_h
                n_bc = W // box_w
                box_w_4d = self.box_weight.to(device=device, dtype=dtype).view(
                    G, box_h, box_w, box_h, box_w
                )
                for br in range(n_br):
                    r0 = br * box_h
                    for bc in range(n_bc):
                        c0 = bc * box_w
                        w_4d[
                            :,
                            r0 : r0 + box_h,
                            c0 : c0 + box_w,
                            r0 : r0 + box_h,
                            c0 : c0 + box_w,
                        ] += box_w_4d

            use_full = (
                L <= self._FUSED_FULL_MAX_TOKENS
                or D * L * L * 4 <= self._FUSED_FULL_MAX_BYTES
            )
            if use_full:
                w_full = w_grouped.repeat_interleave(C, dim=0)
                w_full_4d = w_full.view(D, H, W, H, W)
                dw_w = self.dwconv.weight.to(device=device, dtype=dtype)[:, 0]  # [D, 3, 3]
                for kr in range(3):
                    dr = kr - 1
                    r_out_start = max(0, -dr)
                    r_out_end = min(H, H - dr)
                    if r_out_start >= r_out_end:
                        continue
                    r_out = torch.arange(r_out_start, r_out_end, device=device)
                    r_in = r_out + dr
                    for kc in range(3):
                        dc = kc - 1
                        c_out_start = max(0, -dc)
                        c_out_end = min(W, W - dc)
                        if c_out_start >= c_out_end:
                            continue
                        c_out = torch.arange(c_out_start, c_out_end, device=device)
                        c_in = c_out + dc
                        w_full_4d[
                            :,
                            r_in[:, None],
                            c_in[None, :],
                            r_out[:, None],
                            c_out[None, :],
                        ] += dw_w[:, kr, kc].view(D, 1, 1)

                self._fused_spatial_weight = w_full.contiguous()
                self._fused_spatial_bias = (
                    self.dwconv.bias.to(device=device, dtype=dtype).view(D, 1, 1).contiguous()
                    if self.dwconv.bias is not None
                    else None
                )
                self._fused_spatial_mode = "full"
            else:
                self._fused_spatial_weight = w_grouped.contiguous()
                self._fused_spatial_bias = None
                self._fused_spatial_mode = "grouped"

            self._fused_cache_key = self._spatial_cache_key(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, W, D]
        B, H, W, D = x.shape

        if not self.training and not torch.is_grad_enabled():
            cache_key = self._spatial_cache_key(x)
            if self._fused_cache_key != cache_key or self._fused_spatial_weight is None:
                self._build_fused_spatial_operator(x)

            norm_x = self.norm_spatial(x)
            L = H * W
            if self._fused_spatial_mode == "full":
                h_flat = norm_x.reshape(B, L, D).permute(2, 0, 1).contiguous()  # [D, B, L]
                spatial = torch.bmm(h_flat, self._fused_spatial_weight)  # [D, B, L]
                if self._fused_spatial_bias is not None:
                    spatial.add_(self._fused_spatial_bias)
                x = x + spatial.permute(1, 2, 0).reshape(B, H, W, D)
            else:
                G = self.groups
                C = D // G
                h = norm_x.permute(0, 3, 1, 2).contiguous()  # [B, D, H, W]
                hg = h.view(B, G, C, L).transpose(0, 1).reshape(G, B * C, L)
                spatial_g = (
                    torch.bmm(hg, self._fused_spatial_weight)
                    .view(G, B, C, H, W)
                    .transpose(0, 1)
                    .reshape(B, D, H, W)
                )
                spatial = spatial_g + self.dwconv(h)
                x = x + spatial.permute(0, 2, 3, 1)

            x = x + self.channel_mlp(self.norm_channel(x))
            return x

        G = self.groups
        C = D // G

        # Convert once to [B, D, H, W] for depthwise conv and [G, B, C, H, W] for grouped axial bmm
        h = self.norm_spatial(x).permute(0, 3, 1, 2).contiguous()
        hg = h.view(B, G, C, H, W).transpose(0, 1).contiguous()  # [G, B, C, H, W]

        # Row mixing across W via G batched SGEMMs
        h_row = torch.bmm(hg.view(G, B * C * H, W), self.row_weight).view(G, B, C, H, W)

        # Column mixing across H via G batched SGEMMs
        h_col = (
            torch.bmm(hg.transpose(-2, -1).reshape(G, B * C * W, H), self.col_weight)
            .view(G, B, C, W, H)
            .transpose(-2, -1)
        )

        spatial_g = h_row + h_col

        # Optional 2D box mixing (e.g., 2x3 boxes for 6x6 Sudoku) via G batched SGEMMs
        if self.box_weight is not None and self.box_shape is not None:
            box_h, box_w = self.box_shape
            box_size = box_h * box_w
            n_br = H // box_h
            n_bc = W // box_w
            h_box = (
                hg.view(G, B, C, n_br, box_h, n_bc, box_w)
                .permute(0, 1, 2, 3, 5, 4, 6)
                .reshape(G, B * C * n_br * n_bc, box_size)
            )
            h_box = (
                torch.bmm(h_box, self.box_weight)
                .view(G, B, C, n_br, n_bc, box_h, box_w)
                .permute(0, 1, 2, 3, 5, 4, 6)
                .reshape(G, B, C, H, W)
            )
            spatial_g = spatial_g + h_box

        # Combine grouped axial/box mixing with 3x3 depthwise 2D convolution
        spatial = spatial_g.transpose(0, 1).reshape(B, D, H, W) + self.dwconv(h)
        x = x + spatial.permute(0, 2, 3, 1)

        # Channel mixing
        x = x + self.channel_mlp(self.norm_channel(x))
        return x


class AxialConvMixer2D(nn.Module):
    def __init__(
        self,
        grid_h: int,
        grid_w: int,
        dim: int,
        depth: int = 2,
        box_shape: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.blocks = nn.ModuleList(
            [
                AxialConvMixerBlock(grid_h=grid_h, grid_w=grid_w, dim=dim, box_shape=box_shape)
                for _ in range(depth)
            ]
        )
        self.final_norm = RMSNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = x.reshape(B, self.grid_h, self.grid_w, D)
        for block in self.blocks:
            h = block(h)
        return self.final_norm(h).reshape(B, L, D)


class TinyRecursiveModel(nn.Module):
    """2-layer Tiny Recursive Model with 2D axial/conv spatial mixing and STRM single-state EMA updates (arXiv:2611.23677)."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        dim: int = 128,
        depth: int = 2,
        n_latent_steps: int = 1,
        n_sup_steps: int = 4,
        grid_h: int | None = None,
        grid_w: int | None = None,
        box_shape: tuple[int, int] | None = None,
        ema_alpha_min: float = 0.3,
        ema_alpha_max: float = 0.7,
        ema_alpha_eval: float = 0.5,
    ) -> None:
        super().__init__()
        if grid_h is None or grid_w is None:
            side = math.isqrt(seq_len)
            grid_h = side
            grid_w = side
        if grid_h * grid_w != seq_len:
            raise ValueError(f"grid_h ({grid_h}) * grid_w ({grid_w}) must equal seq_len ({seq_len})")

        if box_shape is not None:
            box_h, box_w = box_shape
            if box_h <= 0 or box_w <= 0 or grid_h % box_h != 0 or grid_w % box_w != 0:
                raise ValueError(f"box_shape {box_shape} must evenly divide grid ({grid_h}, {grid_w})")

        if not (0.0 < ema_alpha_min <= ema_alpha_max <= 1.0):
            raise ValueError(
                f"Expected 0 < ema_alpha_min <= ema_alpha_max <= 1, got [{ema_alpha_min}, {ema_alpha_max}]"
            )
        if not (0.0 < ema_alpha_eval <= 1.0):
            raise ValueError(f"Expected 0 < ema_alpha_eval <= 1, got {ema_alpha_eval}")

        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.box_shape = box_shape
        self.dim = dim
        # Retained for constructor backward compatibility; STRM runs 1 pass per step.
        self.n_latent_steps = n_latent_steps
        self.n_sup_steps = n_sup_steps
        self.ema_alpha_min = ema_alpha_min
        self.ema_alpha_max = ema_alpha_max
        self.ema_alpha_eval = ema_alpha_eval

        self.token_emb = nn.Embedding(vocab_size, dim)
        self.row_emb = nn.Parameter(torch.randn(1, grid_h, 1, dim) * 0.02)
        self.col_emb = nn.Parameter(torch.randn(1, 1, grid_w, dim) * 0.02)
        if box_shape is not None:
            box_h, box_w = box_shape
            self.box_emb: nn.Parameter | None = nn.Parameter(
                torch.randn(1, grid_h // box_h, grid_w // box_w, dim) * 0.02
            )
        else:
            self.box_emb = None

        self.h_init = nn.Parameter(torch.randn(1, seq_len, dim) * 0.02)

        self.net = AxialConvMixer2D(
            grid_h=grid_h,
            grid_w=grid_w,
            dim=dim,
            depth=depth,
            box_shape=box_shape,
        )
        self.out_head = nn.Linear(dim, vocab_size)
        self.halt_head = nn.Linear(dim, 1)

    def _pos_emb(self) -> torch.Tensor:
        pos = self.row_emb + self.col_emb
        if self.box_emb is not None and self.box_shape is not None:
            box_h, box_w = self.box_shape
            pos = pos + self.box_emb.repeat_interleave(box_h, dim=1).repeat_interleave(box_w, dim=2)
        return pos.reshape(1, self.seq_len, self.dim)

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.h_init.expand(batch_size, -1, -1).to(device)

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
        x_emb = self.token_emb(x) + self._pos_emb()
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

    @torch.inference_mode()
    def predict(
        self,
        x: torch.Tensor,
        max_steps: int = 16,
        halt_threshold: float = 0.85,
        min_steps: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Iterative test-time refinement with early halting."""
        x_emb = self.token_emb(x) + self._pos_emb()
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

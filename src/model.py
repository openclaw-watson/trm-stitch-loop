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


def _apply_rope_1d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 1D rotary position embeddings along the sequence axis.

    Args:
        x: Tensor of shape [..., L, head_dim] where head_dim is even.
        cos: Cosine frequencies of shape [L, head_dim // 2].
        sin: Sine frequencies of shape [L, head_dim // 2].
    """
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class AxialRoPESelfAttention2D(nn.Module):
    """Lightweight resolution-invariant 2D RoPE relative axial self-attention.

    Computes 1D rotary frequencies dynamically from the active grid height H and
    width W at forward time, with no fixed grid-size buffers or position tables.
    """

    def __init__(
        self,
        dim: int,
        attn_dim: int = 64,
        num_heads: int = 4,
        rope_base: float = 100.0,
    ) -> None:
        super().__init__()
        if attn_dim % num_heads != 0:
            raise ValueError(f"attn_dim ({attn_dim}) must be divisible by num_heads ({num_heads})")
        head_dim = attn_dim // num_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for 1D RoPE")

        self.attn_dim = attn_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        # Fused row + column QKV projection in the narrow bottleneck width
        self.qkv = nn.Linear(dim, 6 * attn_dim, bias=False)
        self.out_proj = nn.Linear(2 * attn_dim, dim, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _attend_1d(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        q = _apply_rope_1d(q, cos, sin)
        k = _apply_rope_1d(k, cos, sin)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        probs = F.softmax(scores, dim=-1)
        return torch.matmul(probs, v)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, H, W, D]
        B, H, W, _ = h.shape
        l_max = max(H, W)
        pos = torch.arange(l_max, device=h.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(pos, self.inv_freq)
        cos = freqs.cos().to(h.dtype)
        sin = freqs.sin().to(h.dtype)

        qkv = self.qkv(h).view(B, H, W, 6, self.num_heads, self.head_dim)
        qr, kr, vr, qc, kc, vc = qkv.unbind(dim=3)

        # Row-axis self-attention (sequence length W)
        qr = qr.permute(0, 1, 3, 2, 4)  # [B, H, num_heads, W, head_dim]
        kr = kr.permute(0, 1, 3, 2, 4)
        vr = vr.permute(0, 1, 3, 2, 4)
        out_r = self._attend_1d(qr, kr, vr, cos[:W], sin[:W])
        out_r = out_r.permute(0, 1, 3, 2, 4).reshape(B, H, W, self.attn_dim)

        # Column-axis self-attention (sequence length H)
        qc = qc.permute(0, 2, 3, 1, 4)  # [B, W, num_heads, H, head_dim]
        kc = kc.permute(0, 2, 3, 1, 4)
        vc = vc.permute(0, 2, 3, 1, 4)
        out_c = self._attend_1d(qc, kc, vc, cos[:H], sin[:H])
        out_c = out_c.permute(0, 3, 1, 2, 4).reshape(B, H, W, self.attn_dim)

        return self.out_proj(torch.cat((out_r, out_c), dim=-1))


class SpatialConvBlock(nn.Module):
    """Resolution-invariant 2D spatial block: 3x3 depthwise conv + optional 2D RoPE axial attention + channel MLP."""

    def __init__(
        self,
        dim: int,
        channel_expansion: float = 2.0,
        use_axial_attn: bool = True,
        attn_dim: int = 64,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        channel_hidden = max(32, int(dim * channel_expansion))

        self.norm_spatial = RMSNorm(dim)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        nn.init.normal_(self.dwconv.weight, std=0.05)
        if self.dwconv.bias is not None:
            nn.init.zeros_(self.dwconv.bias)

        self.axial_attn: AxialRoPESelfAttention2D | None
        if use_axial_attn:
            eff_attn_dim = min(dim, attn_dim)
            self.axial_attn = AxialRoPESelfAttention2D(
                dim=dim,
                attn_dim=eff_attn_dim,
                num_heads=num_heads,
            )
        else:
            self.axial_attn = None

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
        if self.axial_attn is not None:
            x = x + h_dw + self.axial_attn(h)
        else:
            x = x + h_dw
        x = x + self.channel_mlp(self.norm_channel(x))
        return x


class ResolutionInvariantNet(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int = 2,
        attn_dim: int = 64,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        # Place lightweight 2D RoPE axial attention in the final block to bound
        # CPU compute on 15x15 grids while alternating local conv and global axial
        # mixing across recursive iterations.
        self.blocks = nn.ModuleList(
            [
                SpatialConvBlock(
                    dim=dim,
                    use_axial_attn=(i == depth - 1),
                    attn_dim=attn_dim,
                    num_heads=num_heads,
                )
                for i in range(depth)
            ]
        )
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
    ) -> None:
        super().__init__()
        if not (0.0 < ema_alpha_min <= ema_alpha_max <= 1.0):
            raise ValueError(f"Expected 0 < ema_alpha_min <= ema_alpha_max <= 1, got [{ema_alpha_min}, {ema_alpha_max}]")
        if not (0.0 < ema_alpha_eval <= 1.0):
            raise ValueError(f"Expected 0 < ema_alpha_eval <= 1, got {ema_alpha_eval}")

        self.vocab_size = vocab_size
        self.dim = dim
        self.depth = depth
        self.n_sup_steps = n_sup_steps
        self.ema_alpha_min = ema_alpha_min
        self.ema_alpha_max = ema_alpha_max
        self.ema_alpha_eval = ema_alpha_eval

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

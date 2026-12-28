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


def _build_1d_rope(
    max_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamically compute 1D rotary (cos, sin) tables for positions 0..max_len-1."""
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    angles = torch.outer(pos, freqs)  # [max_len, head_dim // 2]
    return torch.cos(angles).to(dtype=dtype), torch.sin(angles).to(dtype=dtype)


def _apply_1d_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply 1D rotary embeddings to x of shape [N, heads, L, head_dim]."""
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class BottleneckAxialRoPEAttention(nn.Module):
    """Resolution-invariant bottleneck 2D axial self-attention with dynamic 1D RoPE and shared QKV."""

    def __init__(
        self,
        dim: int,
        attn_dim: int = 32,
        num_heads: int = 4,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if attn_dim % num_heads != 0:
            raise ValueError(f"attn_dim ({attn_dim}) must be divisible by num_heads ({num_heads})")
        head_dim = attn_dim // num_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for 1D RoPE")

        self.dim = dim
        self.attn_dim = attn_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.rope_base = rope_base

        # Share a single QKV projection across row and column attention passes
        self.qkv = nn.Linear(dim, 3 * attn_dim, bias=False)
        self.out_proj = nn.Linear(2 * attn_dim, dim, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, H, W, D]
        B, H, W, _ = h.shape
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=-1)  # each [B, H, W, attn_dim]

        cos, sin = _build_1d_rope(
            max(H, W),
            self.head_dim,
            device=h.device,
            dtype=h.dtype,
            base=self.rope_base,
        )

        # Row attention: attend across W for each of the B * H rows
        q_row = q.reshape(B * H, W, self.num_heads, self.head_dim).transpose(1, 2)
        k_row = k.reshape(B * H, W, self.num_heads, self.head_dim).transpose(1, 2)
        v_row = v.reshape(B * H, W, self.num_heads, self.head_dim).transpose(1, 2)
        cos_w = cos[:W].view(1, 1, W, self.head_dim // 2)
        sin_w = sin[:W].view(1, 1, W, self.head_dim // 2)
        q_row = _apply_1d_rope(q_row, cos_w, sin_w)
        k_row = _apply_1d_rope(k_row, cos_w, sin_w)
        out_row = F.scaled_dot_product_attention(q_row, k_row, v_row)
        out_row = out_row.transpose(1, 2).reshape(B, H, W, self.attn_dim)

        # Column attention: attend across H for each of the B * W columns
        q_col = q.permute(0, 2, 1, 3).reshape(B * W, H, self.num_heads, self.head_dim).transpose(1, 2)
        k_col = k.permute(0, 2, 1, 3).reshape(B * W, H, self.num_heads, self.head_dim).transpose(1, 2)
        v_col = v.permute(0, 2, 1, 3).reshape(B * W, H, self.num_heads, self.head_dim).transpose(1, 2)
        cos_h = cos[:H].view(1, 1, H, self.head_dim // 2)
        sin_h = sin[:H].view(1, 1, H, self.head_dim // 2)
        q_col = _apply_1d_rope(q_col, cos_h, sin_h)
        k_col = _apply_1d_rope(k_col, cos_h, sin_h)
        out_col = F.scaled_dot_product_attention(q_col, k_col, v_col)
        out_col = out_col.transpose(1, 2).reshape(B, W, H, self.attn_dim).permute(0, 2, 1, 3)

        return self.out_proj(torch.cat((out_row, out_col), dim=-1))


class SpatialConvBlock(nn.Module):
    """Resolution-invariant 2D spatial block: 3x3 depthwise conv + axial mixing + channel MLP."""

    def __init__(
        self,
        dim: int,
        channel_expansion: float = 2.0,
        use_axial_attn: bool = False,
        attn_dim: int = 32,
        attn_heads: int = 4,
    ) -> None:
        super().__init__()
        channel_hidden = max(32, int(dim * channel_expansion))
        self.use_axial_attn = use_axial_attn

        self.norm_spatial = RMSNorm(dim)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        nn.init.normal_(self.dwconv.weight, std=0.05)
        if self.dwconv.bias is not None:
            nn.init.zeros_(self.dwconv.bias)

        if use_axial_attn:
            self.axial_attn: BottleneckAxialRoPEAttention | None = BottleneckAxialRoPEAttention(
                dim=dim,
                attn_dim=attn_dim,
                num_heads=attn_heads,
            )
            self.row_proj: nn.Linear | None = None
            self.col_proj: nn.Linear | None = None
        else:
            # Lightweight resolution-invariant row/col summary projections
            self.axial_attn = None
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
        if self.axial_attn is not None:
            h_global = self.axial_attn(h)
        else:
            assert self.row_proj is not None and self.col_proj is not None
            h_global = self.row_proj(h.mean(dim=2, keepdim=True)) + self.col_proj(h.mean(dim=1, keepdim=True))
        x = x + h_dw + h_global
        x = x + self.channel_mlp(self.norm_channel(x))
        return x


class ResolutionInvariantNet(nn.Module):
    def __init__(self, dim: int, depth: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [SpatialConvBlock(dim=dim, use_axial_attn=(idx == depth - 1)) for idx in range(depth)]
        )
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

    def _strm_step_with_cand(
        self,
        x_emb: torch.Tensor,
        h: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one STRM single-state EMA update and return (h_next, h_cand)."""
        alpha = self._sample_alpha(x_emb)
        h_cand = self.net(x_emb + h)
        h_next = (1.0 - alpha) * h + alpha * h_cand
        return h_next, h_cand

    def strm_step(self, x_emb: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Run one STRM single-state EMA update."""
        h_next, _ = self._strm_step_with_cand(x_emb, h)
        return h_next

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

    def compute_loss_and_state(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        grid_h: int,
        grid_w: int,
        n_sup_steps: int | None = None,
        init_h: torch.Tensor | None = None,
        is_replay: torch.Tensor | None = None,
        fp_weight: float = 0.0,
        fp_unsolved_scale: float = 0.0,
        halt_weight: float = 0.25,
        tail_start_step: int = 4,
    ) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
        """Deep supervision loss with fixed-point contraction and calibrated halt supervision.

        Returns (loss, metrics_dict, final_detached_h).
        """
        B = x.size(0)
        x_2d = x.view(B, grid_h, grid_w)
        x_emb = self.token_emb(x_2d)
        h = self.init_state(B, grid_h, grid_w, x.device) if init_h is None else init_h.detach()
        steps = self.n_sup_steps if n_sup_steps is None else n_sup_steps

        if is_replay is None:
            replay_mask = torch.zeros(B, dtype=torch.bool, device=x.device)
        else:
            replay_mask = is_replay.to(device=x.device, dtype=torch.bool)

        total_loss = torch.zeros((), device=x.device)
        total_fp = torch.zeros((), device=x.device)
        total_halt = torch.zeros((), device=x.device)
        last_logits = None

        for step_idx in range(1, steps + 1):
            h_prev = h.detach()
            h_next, h_cand = self._strm_step_with_cand(x_emb, h_prev)
            logits = self.out_head(self._slow_channels(h_next))  # [B, H, W, V]
            flat_logits = logits.reshape(B, grid_h * grid_w, self.vocab_size)
            # Detach h_next for halt_head so spatially uniform halt gradients
            # do not interfere with 2D spatial reasoning representations in self.net.
            halt_logit = self.halt_head(h_next.detach().mean(dim=(1, 2))).squeeze(-1)

            ce_loss = F.cross_entropy(
                flat_logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
            )

            with torch.no_grad():
                preds = flat_logits.argmax(dim=-1)
                cell_ok = (preds == targets).float()
                exact_ok = (preds == targets).all(dim=1).float()

            # Calibrated halt supervision across both normal and replayed tail steps.
            # Weight tail and replayed steps slightly higher while keeping proper BCE calibration.
            halt_bce = F.binary_cross_entropy_with_logits(halt_logit, exact_ok, reduction="none")
            is_tail = replay_mask | (step_idx >= tail_start_step)
            halt_step_w = torch.where(is_tail, 1.5, 1.0)
            halt_loss = (halt_bce * halt_step_w).sum() / halt_step_w.sum().clamp_min(1.0)

            step_loss = ce_loss + halt_weight * halt_loss
            total_halt = total_halt + halt_loss.detach()

            # Fixed-point contraction regularization: penalize candidate update drift ||h_cand - h||^2
            # on already-correct cells during tail/replayed steps (and on fully solved grids),
            # anchoring solved regions into attracting fixed points while leaving incorrect cells
            # free to continue propagating information.
            if fp_weight > 0.0:
                cell_drift = (h_cand - h_prev).pow(2).mean(dim=-1).reshape(B, grid_h * grid_w)
                tail_mask = is_tail.float().unsqueeze(1)  # (B, 1)
                fp_cell_w = torch.maximum(exact_ok.unsqueeze(1), cell_ok * tail_mask)
                if fp_unsolved_scale > 0.0:
                    fp_cell_w = torch.maximum(fp_cell_w, fp_unsolved_scale * replay_mask.float().unsqueeze(1))
                fp_loss = (fp_cell_w * cell_drift).mean()
                step_loss = step_loss + fp_weight * fp_loss
                total_fp = total_fp + fp_loss.detach()

            total_loss = total_loss + step_loss
            h = h_next.detach()
            last_logits = flat_logits

        assert last_logits is not None
        with torch.no_grad():
            exact_acc = (last_logits.argmax(dim=-1) == targets).all(dim=1).float().mean().item()
        meta = {
            "train_exact_batch": exact_acc,
            "train_fp_loss": float((total_fp / steps).item()),
            "train_halt_loss": float((total_halt / steps).item()),
        }
        return total_loss / steps, meta, h

    def compute_loss(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        grid_h: int,
        grid_w: int,
        n_sup_steps: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Deep supervision loss across outer STRM steps."""
        loss, meta, _ = self.compute_loss_and_state(
            x,
            targets,
            grid_h=grid_h,
            grid_w=grid_w,
            n_sup_steps=n_sup_steps,
        )
        return loss, meta

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        grid_h: int,
        grid_w: int,
        max_steps: int = 12,
        min_steps: int = 3,
        patience: int | None = None,
        halt_threshold: float | None = None,
        stability_patience: int = 2,
        conf_threshold: float | None = None,
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Resolution-invariant iterative refinement with stability halting and active-item compaction."""
        effective_patience = stability_patience if patience is None else patience
        if patience is not None and patience < 1:
            raise ValueError(f"Expected patience >= 1, got {patience}")

        B = x.size(0)
        device = x.device
        final_preds = torch.zeros_like(x)
        exit_steps = torch.full((B,), max_steps, dtype=torch.long, device=device)

        if B == 0:
            if return_stats:
                return final_preds, exit_steps, {
                    "early_halt_count": 0.0,
                    "halt_head_trigger_count": 0.0,
                    "conf_trigger_count": 0.0,
                }
            return final_preds, exit_steps

        x_2d = x.view(B, grid_h, grid_w)
        x_emb = self.token_emb(x_2d)
        h = self.init_state(B, grid_h, grid_w, device)
        active_idx = torch.arange(B, device=device)
        prev_preds: torch.Tensor | None = None
        stable_count = torch.zeros(B, dtype=torch.long, device=device)

        early_halt_count = 0
        halt_head_trigger_count = 0
        conf_trigger_count = 0
        preds = final_preds

        for step in range(1, max_steps + 1):
            h, logits, halt_logit = self.forward_step(x_emb, h)
            flat_logits = logits.reshape(active_idx.size(0), grid_h * grid_w, self.vocab_size)
            preds = flat_logits.argmax(dim=-1)

            if prev_preds is not None:
                same = (preds == prev_preds).all(dim=1)
                stable_count = torch.where(same, stable_count + 1, torch.zeros_like(stable_count))
            prev_preds = preds

            if step >= min_steps and step < max_steps:
                if effective_patience > 0:
                    is_stable = stable_count >= effective_patience
                else:
                    is_stable = torch.ones(active_idx.size(0), dtype=torch.bool, device=device)

                if is_stable.any():
                    use_gate = (halt_threshold is not None) or (conf_threshold is not None)
                    if use_gate:
                        if halt_threshold is not None:
                            halt_gate = torch.sigmoid(halt_logit) >= halt_threshold
                        else:
                            halt_gate = torch.zeros(active_idx.size(0), dtype=torch.bool, device=device)

                        if conf_threshold is not None:
                            probs = F.softmax(flat_logits, dim=-1)
                            min_cell_conf = probs.max(dim=-1).values.min(dim=-1).values
                            conf_gate = min_cell_conf >= conf_threshold
                        else:
                            conf_gate = torch.zeros(active_idx.size(0), dtype=torch.bool, device=device)

                        newly_halted = is_stable & (halt_gate | conf_gate)
                    else:
                        halt_gate = torch.zeros(active_idx.size(0), dtype=torch.bool, device=device)
                        conf_gate = torch.zeros(active_idx.size(0), dtype=torch.bool, device=device)
                        newly_halted = is_stable

                    if newly_halted.any():
                        halted_global = active_idx[newly_halted]
                        final_preds[halted_global] = preds[newly_halted]
                        exit_steps[halted_global] = step

                        early_halt_count += int(newly_halted.sum().item())
                        halt_head_trigger_count += int((newly_halted & halt_gate).sum().item())
                        conf_trigger_count += int((newly_halted & conf_gate).sum().item())

                        keep = ~newly_halted
                        if not keep.any():
                            active_idx = active_idx[keep]
                            break
                        active_idx = active_idx[keep]
                        x_emb = x_emb[keep]
                        h = h[keep]
                        prev_preds = prev_preds[keep]
                        stable_count = stable_count[keep]

        if active_idx.numel() > 0:
            final_preds[active_idx] = preds

        if return_stats:
            stats = {
                "early_halt_count": float(early_halt_count),
                "halt_head_trigger_count": float(halt_head_trigger_count),
                "conf_trigger_count": float(conf_trigger_count),
            }
            return final_preds, exit_steps, stats
        return final_preds, exit_steps

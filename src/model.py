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

from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_HAS_MKLDNN_LINEAR_POINTWISE: bool = (
    hasattr(torch.ops, "mkldnn")
    and hasattr(torch.ops.mkldnn, "_linear_pointwise")
    and hasattr(torch.ops.mkldnn._linear_pointwise, "binary")
)
_MKLDNN_MLP_MIN_TOKENS: int = 3072


class _EvalBlockCache(NamedTuple):
    dwconv_w: torch.Tensor | None
    dwconv_wide_w: torch.Tensor | None
    dwconv_wide_b: torch.Tensor | None
    dw_row_w: torch.Tensor | None
    dw_col_w: torch.Tensor | None
    row_proj_w: torch.Tensor
    col_proj_w: torch.Tensor
    global_attn_score_w: torch.Tensor | None
    global_attn_proj_w: torch.Tensor | None
    mlp_w1: torch.Tensor
    mlp_b1: torch.Tensor | None
    mlp_w2: torch.Tensor
    mlp_b2: torch.Tensor | None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)


@dataclass(frozen=True)
class _FoldedBlockWeights:
    row_weight: torch.Tensor
    col_weight: torch.Tensor
    global_attn_weight: torch.Tensor | None
    wide_weight: torch.Tensor | None
    wide_bias: torch.Tensor | None


class SpatialConvBlock(nn.Module):
    """Resolution-invariant 2D spatial block: local/axial depthwise conv + row/col global proj + channel MLP."""

    def __init__(
        self,
        dim: int,
        channel_expansion: float = 2.0,
        axial_kernel: int = 0,
        local_kernel: int = 5,
        use_global_attn: bool = True,
    ) -> None:
        super().__init__()
        if axial_kernel < 0 or (axial_kernel > 0 and axial_kernel % 2 == 0):
            raise ValueError(f"axial_kernel must be 0 or an odd positive integer, got {axial_kernel}")
        if local_kernel < 1 or local_kernel % 2 == 0:
            raise ValueError(f"local_kernel must be an odd positive integer, got {local_kernel}")
        channel_hidden = max(32, int(dim * channel_expansion))
        self.axial_kernel = axial_kernel
        self.local_kernel = local_kernel
        self.use_global_attn = use_global_attn

        self.norm_spatial = RMSNorm(dim)
        if axial_kernel > 1:
            pad = axial_kernel // 2
            self.dwconv: nn.Conv2d | None = None
            self.dwconv_wide: nn.Conv2d | None = None
            self.wide_gate: nn.Parameter | None = None
            self.dw_row: nn.Conv2d | None = nn.Conv2d(
                dim, dim, kernel_size=(1, axial_kernel), padding=(0, pad), groups=dim, bias=True
            )
            self.dw_col: nn.Conv2d | None = nn.Conv2d(
                dim, dim, kernel_size=(axial_kernel, 1), padding=(pad, 0), groups=dim, bias=False
            )
            nn.init.normal_(self.dw_row.weight, std=0.035)
            assert self.dw_row.bias is not None
            nn.init.zeros_(self.dw_row.bias)
            nn.init.normal_(self.dw_col.weight, std=0.035)
        else:
            if local_kernel > 3:
                self.dwconv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
                nn.init.normal_(self.dwconv.weight, std=0.05)
                if self.dwconv.bias is not None:
                    nn.init.zeros_(self.dwconv.bias)
                self.dwconv_wide = nn.Conv2d(
                    dim,
                    dim,
                    kernel_size=local_kernel,
                    padding=local_kernel // 2,
                    groups=dim,
                    bias=False,
                )
                nn.init.normal_(self.dwconv_wide.weight, std=0.02)
                if self.dwconv_wide.bias is not None:
                    nn.init.zeros_(self.dwconv_wide.bias)
                self.wide_gate = nn.Parameter(torch.zeros(1, 1, 1, dim))
            else:
                self.dwconv = nn.Conv2d(
                    dim, dim, kernel_size=local_kernel, padding=local_kernel // 2, groups=dim
                )
                nn.init.normal_(self.dwconv.weight, std=0.05 * (3.0 / local_kernel))
                if self.dwconv.bias is not None:
                    nn.init.zeros_(self.dwconv.bias)
                self.dwconv_wide = None
                self.wide_gate = None
            self.dw_row = None
            self.dw_col = None

        # Lightweight resolution-invariant row/col summary projections with zero-init 4D tanh gates
        self.row_proj = nn.Linear(dim, dim, bias=False)
        self.col_proj = nn.Linear(dim, dim, bias=False)
        self.row_gate = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.col_gate = nn.Parameter(torch.zeros(1, 1, 1, dim))
        nn.init.normal_(self.row_proj.weight, std=0.02)
        nn.init.normal_(self.col_proj.weight, std=0.02)

        # Gated scale-normalized global attention-pooling residual branch.
        # 4D gate shape (1, 1, 1, dim) broadcasts directly and receives weight decay so
        # unused gates stay near zero during OOD extrapolation while opening on global-cue tasks.
        if use_global_attn:
            self.global_attn_score: nn.Linear | None = nn.Linear(dim, 1, bias=False)
            self.global_attn_proj: nn.Linear | None = nn.Linear(dim, dim, bias=False)
            self.global_attn_gate: nn.Parameter | None = nn.Parameter(torch.zeros(1, 1, 1, dim))
            nn.init.normal_(self.global_attn_score.weight, std=0.02)
            nn.init.normal_(self.global_attn_proj.weight, std=0.02)
        else:
            self.global_attn_score = None
            self.global_attn_proj = None
            self.global_attn_gate = None

        self.norm_channel = RMSNorm(dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(dim, channel_hidden),
            nn.GELU(),
            nn.Linear(channel_hidden, dim),
        )

    def _build_eval_cache(self) -> _EvalBlockCache:
        """Fold norm_spatial/norm_channel weights and branch gates for eval-only inference."""
        w_s = self.norm_spatial.weight
        w_s_conv = w_s.view(-1, 1, 1, 1)
        w_s_in = w_s.view(1, -1)

        dwconv_wide_w: torch.Tensor | None = None
        dwconv_wide_b: torch.Tensor | None = None
        if self.dw_row is not None and self.dw_col is not None:
            dwconv_w = None
            dw_row_w = self.dw_row.weight * w_s_conv
            dw_col_w = self.dw_col.weight * w_s_conv
        else:
            assert self.dwconv is not None
            dwconv_w = self.dwconv.weight * w_s_conv
            if self.dwconv_wide is not None and self.wide_gate is not None:
                wide_scale = torch.tanh(self.wide_gate)
                dwconv_wide_w = self.dwconv_wide.weight * (wide_scale.view(-1, 1, 1, 1) * w_s_conv)
                if self.dwconv_wide.bias is not None:
                    dwconv_wide_b = self.dwconv_wide.bias * wide_scale.view(-1)
            dw_row_w = None
            dw_col_w = None

        row_proj_w = self.row_proj.weight * torch.tanh(self.row_gate).view(-1, 1) * w_s_in
        col_proj_w = self.col_proj.weight * torch.tanh(self.col_gate).view(-1, 1) * w_s_in

        if (
            self.global_attn_score is not None
            and self.global_attn_proj is not None
            and self.global_attn_gate is not None
        ):
            global_attn_score_w: torch.Tensor | None = self.global_attn_score.weight * w_s_in
            global_attn_proj_w: torch.Tensor | None = (
                self.global_attn_proj.weight * torch.tanh(self.global_attn_gate).view(-1, 1) * w_s_in
            )
        else:
            global_attn_score_w = None
            global_attn_proj_w = None

        mlp_lin1 = self.channel_mlp[0]
        mlp_lin2 = self.channel_mlp[2]
        assert isinstance(mlp_lin1, nn.Linear) and isinstance(mlp_lin2, nn.Linear)
        mlp_w1 = mlp_lin1.weight * self.norm_channel.weight.view(1, -1)
        mlp_b1 = mlp_lin1.bias
        mlp_w2 = mlp_lin2.weight
        mlp_b2 = mlp_lin2.bias

        return _EvalBlockCache(
            dwconv_w=dwconv_w,
            dwconv_wide_w=dwconv_wide_w,
            dwconv_wide_b=dwconv_wide_b,
            dw_row_w=dw_row_w,
            dw_col_w=dw_col_w,
            row_proj_w=row_proj_w,
            col_proj_w=col_proj_w,
            global_attn_score_w=global_attn_score_w,
            global_attn_proj_w=global_attn_proj_w,
            mlp_w1=mlp_w1,
            mlp_b1=mlp_b1,
            mlp_w2=mlp_w2,
            mlp_b2=mlp_b2,
        )

    def _fold_eval_weights(self) -> _FoldedBlockWeights:
        row_weight = self.row_proj.weight * torch.tanh(self.row_gate).view(-1, 1)
        col_weight = self.col_proj.weight * torch.tanh(self.col_gate).view(-1, 1)
        global_attn_weight: torch.Tensor | None = None
        if (
            self.global_attn_score is not None
            and self.global_attn_proj is not None
            and self.global_attn_gate is not None
        ):
            global_attn_weight = self.global_attn_proj.weight * torch.tanh(self.global_attn_gate).view(-1, 1)
        wide_weight: torch.Tensor | None = None
        wide_bias: torch.Tensor | None = None
        if self.dwconv_wide is not None and self.wide_gate is not None:
            wide_scale = torch.tanh(self.wide_gate)
            wide_weight = self.dwconv_wide.weight * wide_scale.view(-1, 1, 1, 1)
            if self.dwconv_wide.bias is not None:
                wide_bias = self.dwconv_wide.bias * wide_scale.view(-1)
        return _FoldedBlockWeights(
            row_weight=row_weight,
            col_weight=col_weight,
            global_attn_weight=global_attn_weight,
            wide_weight=wide_weight,
            wide_bias=wide_bias,
        )

    def _forward_impl(
        self,
        x: torch.Tensor,
        folded_weights: _FoldedBlockWeights | None = None,
        inplace_input: bool = False,
        eval_cache: _EvalBlockCache | None = None,
    ) -> torch.Tensor:
        # x: [B, H, W, D]
        B, H, W, D = x.shape
        if not self.training and eval_cache is not None:
            if not inplace_input:
                x = x.clone()
            h = F.rms_norm(x, (D,), None, self.norm_spatial.eps)
            h_row = F.linear(h.mean(dim=2, keepdim=True), eval_cache.row_proj_w)
            if (
                eval_cache.global_attn_score_w is not None
                and eval_cache.global_attn_proj_w is not None
            ):
                h_flat = h.reshape(B, H * W, D)
                attn_logits = (
                    F.linear(h_flat, eval_cache.global_attn_score_w)
                    .squeeze(-1)
                    .mul_(math.log(max(2, H * W)))
                )
                attn_weights = F.softmax(attn_logits, dim=-1)
                del attn_logits
                h_summary = torch.bmm(attn_weights.unsqueeze(1), h_flat)
                del attn_weights, h_flat
                h_attn = F.linear(h_summary, eval_cache.global_attn_proj_w).unsqueeze(1)
                del h_summary
                h_row.add_(h_attn)
                del h_attn
            h_col = F.linear(h.mean(dim=1, keepdim=True), eval_cache.col_proj_w)

            h_nchw = h.permute(0, 3, 1, 2)
            del h
            if (
                self.dw_row is not None
                and self.dw_col is not None
                and eval_cache.dw_row_w is not None
                and eval_cache.dw_col_w is not None
            ):
                h_conv = F.conv2d(
                    h_nchw,
                    eval_cache.dw_row_w,
                    self.dw_row.bias,
                    stride=self.dw_row.stride,
                    padding=self.dw_row.padding,
                    dilation=self.dw_row.dilation,
                    groups=self.dw_row.groups,
                )
                x.add_(h_conv.permute(0, 2, 3, 1))
                del h_conv
                h_conv = F.conv2d(
                    h_nchw,
                    eval_cache.dw_col_w,
                    self.dw_col.bias,
                    stride=self.dw_col.stride,
                    padding=self.dw_col.padding,
                    dilation=self.dw_col.dilation,
                    groups=self.dw_col.groups,
                )
                del h_nchw
                x.add_(h_conv.permute(0, 2, 3, 1))
                del h_conv
            else:
                assert self.dwconv is not None and eval_cache.dwconv_w is not None
                h_conv = F.conv2d(
                    h_nchw,
                    eval_cache.dwconv_w,
                    self.dwconv.bias,
                    stride=self.dwconv.stride,
                    padding=self.dwconv.padding,
                    dilation=self.dwconv.dilation,
                    groups=self.dwconv.groups,
                )
                if self.dwconv_wide is not None and eval_cache.dwconv_wide_w is not None:
                    x.add_(h_conv.permute(0, 2, 3, 1))
                    del h_conv
                    h_conv = F.conv2d(
                        h_nchw,
                        eval_cache.dwconv_wide_w,
                        eval_cache.dwconv_wide_b,
                        stride=self.dwconv_wide.stride,
                        padding=self.dwconv_wide.padding,
                        dilation=self.dwconv_wide.dilation,
                        groups=self.dwconv_wide.groups,
                    )
                del h_nchw
                x.add_(h_conv.permute(0, 2, 3, 1))
                del h_conv

            x.add_(h_row)
            del h_row
            x.add_(h_col)
            del h_col

            h_norm = F.rms_norm(x, (D,), None, self.norm_channel.eps)
            if (
                _HAS_MKLDNN_LINEAR_POINTWISE
                and x.device.type == "cpu"
                and x.dtype == torch.float32
                and x.is_contiguous()
                and B * H * W >= _MKLDNN_MLP_MIN_TOKENS
            ):
                h_mid = torch.ops.mkldnn._linear_pointwise(
                    h_norm,
                    eval_cache.mlp_w1,
                    eval_cache.mlp_b1,
                    "gelu",
                    [],
                    "none",
                )
                del h_norm
                x_out = torch.ops.mkldnn._linear_pointwise.binary(
                    h_mid,
                    x,
                    eval_cache.mlp_w2,
                    eval_cache.mlp_b2,
                    "add",
                )
                del h_mid
                return x_out

            h_lin = F.linear(h_norm, eval_cache.mlp_w1, eval_cache.mlp_b1)
            del h_norm
            h_mid = F.gelu(h_lin)
            del h_lin
            h_mlp = F.linear(h_mid, eval_cache.mlp_w2, eval_cache.mlp_b2)
            del h_mid
            x.add_(h_mlp)
            del h_mlp
            return x

        h = self.norm_spatial(x)
        h_nchw = h.permute(0, 3, 1, 2)
        if self.dw_row is not None and self.dw_col is not None:
            if not self.training:
                h_spatial = self.dw_row(h_nchw).add_(self.dw_col(h_nchw)).permute(0, 2, 3, 1)
            else:
                h_spatial = (self.dw_row(h_nchw) + self.dw_col(h_nchw)).permute(0, 2, 3, 1)
        else:
            assert self.dwconv is not None
            h_spatial_nchw = self.dwconv(h_nchw)
            if self.dwconv_wide is not None and self.wide_gate is not None:
                if not self.training and folded_weights is not None and folded_weights.wide_weight is not None:
                    h_wide = F.conv2d(
                        h_nchw,
                        folded_weights.wide_weight,
                        folded_weights.wide_bias,
                        stride=self.dwconv_wide.stride,
                        padding=self.dwconv_wide.padding,
                        dilation=self.dwconv_wide.dilation,
                        groups=self.dwconv_wide.groups,
                    )
                    h_spatial_nchw = h_spatial_nchw.add_(h_wide)
                else:
                    h_wide = self.dwconv_wide(h_nchw) * torch.tanh(self.wide_gate).view(1, -1, 1, 1)
                    if not self.training:
                        h_spatial_nchw = h_spatial_nchw.add_(h_wide)
                    else:
                        h_spatial_nchw = h_spatial_nchw + h_wide
            h_spatial = h_spatial_nchw.permute(0, 2, 3, 1)
        if not self.training and folded_weights is not None:
            h_row = F.linear(h.mean(dim=2, keepdim=True), folded_weights.row_weight)
        else:
            h_row = self.row_proj(h.mean(dim=2, keepdim=True)) * torch.tanh(self.row_gate)
        if (
            self.global_attn_score is not None
            and self.global_attn_proj is not None
            and self.global_attn_gate is not None
        ):
            h_flat = h.reshape(B, H * W, D)
            attn_logits = self.global_attn_score(h_flat).squeeze(-1) * math.log(max(2, H * W))
            attn_weights = F.softmax(attn_logits, dim=-1)
            h_summary = torch.bmm(attn_weights.unsqueeze(1), h_flat)
            if not self.training and folded_weights is not None and folded_weights.global_attn_weight is not None:
                h_attn = F.linear(h_summary, folded_weights.global_attn_weight).unsqueeze(1)
            else:
                h_attn = self.global_attn_proj(h_summary).unsqueeze(1) * torch.tanh(self.global_attn_gate)
            if not self.training:
                h_row.add_(h_attn)
            else:
                h_row = h_row + h_attn
        if not self.training and folded_weights is not None:
            h_col = F.linear(h.mean(dim=1, keepdim=True), folded_weights.col_weight)
        else:
            h_col = self.col_proj(h.mean(dim=1, keepdim=True)) * torch.tanh(self.col_gate)
        h_global = h_row + h_col
        if not self.training and inplace_input:
            x.add_(h_spatial).add_(h_global)
            x.add_(self.channel_mlp(self.norm_channel(x)))
        else:
            x = x + h_spatial + h_global
            x = x + self.channel_mlp(self.norm_channel(x))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward_impl(x)


class ResolutionInvariantNet(nn.Module):
    def __init__(self, dim: int, depth: int = 2, local_kernel: int = 5) -> None:
        super().__init__()
        self.local_kernel = local_kernel
        self.blocks = nn.ModuleList(
            [
                SpatialConvBlock(
                    dim=dim,
                    axial_kernel=(7 if idx == depth - 1 else 0),
                    local_kernel=local_kernel,
                    use_global_attn=(idx == 0),
                )
                for idx in range(depth)
            ]
        )
        self.final_norm = RMSNorm(dim)

    def _forward_eval(
        self,
        x: torch.Tensor,
        folded_weights: list[_FoldedBlockWeights] | None = None,
        inplace_input: bool = False,
        eval_block_cache: list[_EvalBlockCache] | None = None,
    ) -> torch.Tensor:
        if eval_block_cache is not None:
            for block, block_cache in zip(self.blocks, eval_block_cache):
                x = block._forward_impl(x, inplace_input=inplace_input, eval_cache=block_cache)
            out = self.final_norm(x)
            del x
            return out
        if folded_weights is None:
            for block in self.blocks:
                x = block._forward_impl(x, inplace_input=inplace_input)
        else:
            for block, folded_w in zip(self.blocks, folded_weights):
                x = block._forward_impl(x, folded_weights=folded_w, inplace_input=inplace_input)
        return self.final_norm(x)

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
        bptt_window: int = 6,
        local_kernel: int = 5,
    ) -> None:
        super().__init__()
        if not (0.0 < ema_alpha_min <= ema_alpha_max < 1.0):
            raise ValueError(
                f"Expected 0 < ema_alpha_min <= ema_alpha_max < 1, got [{ema_alpha_min}, {ema_alpha_max}]"
            )
        if alpha_jitter_std < 0.0:
            raise ValueError(f"Expected alpha_jitter_std >= 0, got {alpha_jitter_std}")
        if bptt_window < 1:
            raise ValueError(f"Expected bptt_window >= 1, got {bptt_window}")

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
        self.bptt_window = bptt_window
        self.local_kernel = local_kernel

        # Log-spaced per-channel EMA rates from fast working-memory (index 0) to slow readout (index dim - 1)
        alpha_init = torch.exp(
            torch.linspace(math.log(ema_alpha_max), math.log(ema_alpha_min), steps=dim)
        )
        self.log_alpha_c = nn.Parameter(torch.logit(alpha_init))

        self.token_emb = nn.Embedding(vocab_size, dim)
        self.x_norm = RMSNorm(dim)
        self.in_proj_x = nn.Linear(dim, dim, bias=False)
        self.in_proj_h = nn.Linear(dim, dim, bias=False)
        self.h_init = nn.Parameter(torch.randn(1, 1, 1, dim) * 0.02)

        self.net = ResolutionInvariantNet(dim=dim, depth=depth, local_kernel=local_kernel)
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

    def _project_input(self, x_emb: torch.Tensor) -> torch.Tensor:
        """Project normalized static token embeddings into the shared step input space."""
        return self.in_proj_x(self.x_norm(x_emb))

    def _strm_step_with_cand(
        self,
        x_emb: torch.Tensor,
        h: torch.Tensor,
        x_proj: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one STRM single-state EMA update and return (h_next, h_cand)."""
        alpha = self._sample_alpha(x_emb)
        x_in = self._project_input(x_emb) if x_proj is None else x_proj
        h_cand = self.net(x_in + self.in_proj_h(h))
        if not self.training:
            h_next = torch.lerp(h, h_cand, alpha)
        else:
            h_next = (1.0 - alpha) * h + alpha * h_cand
        return h_next, h_cand

    def strm_step(
        self,
        x_emb: torch.Tensor,
        h: torch.Tensor,
        x_proj: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one STRM single-state EMA update."""
        if x_proj is None:
            h_next, _ = self._strm_step_with_cand(x_emb, h)
        else:
            h_next, _ = self._strm_step_with_cand(x_emb, h, x_proj=x_proj)
        return h_next

    def forward_step(
        self,
        x_emb: torch.Tensor,
        h: torch.Tensor,
        x_proj: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one supervision step on [B, H, W, D] tensors."""
        if x_proj is None:
            h = self.strm_step(x_emb, h)
        else:
            h = self.strm_step(x_emb, h, x_proj=x_proj)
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
        changed_weight_scale: float = 0.0,
        changed_weight_max: float = 5.0,
        label_smoothing: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
        """Deep supervision loss with gated fixed-point contraction, inverse-sparsity weighting, and halt supervision.

        Returns (loss, metrics_dict, final_detached_h).
        """
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError(f"Expected label_smoothing in [0.0, 1.0), got {label_smoothing}")
        label_smoothing = float(label_smoothing)
        B = x.size(0)
        x_2d = x.view(B, grid_h, grid_w)
        x_emb = self.token_emb(x_2d)
        use_precomputed_step = type(self)._strm_step_with_cand is TinyRecursiveModel._strm_step_with_cand
        x_proj = self._project_input(x_emb) if use_precomputed_step else None
        h = self.init_state(B, grid_h, grid_w, x.device) if init_h is None else init_h.detach()
        steps = self.n_sup_steps if n_sup_steps is None else n_sup_steps

        if is_replay is None:
            replay_mask = torch.zeros(B, dtype=torch.bool, device=x.device)
        else:
            replay_mask = is_replay.to(device=x.device, dtype=torch.bool)

        # Data-driven changed-cell mask (targets != x) for inverse-sparsity CE weighting
        # and gating fixed-point contraction away from unchanged cells on unsolved grids.
        changed_mask = (targets != x).float()  # (B, L)
        ce_cell_w: torch.Tensor | None = None
        eff_changed_w = 1.0
        if changed_weight_scale > 0.0 and changed_weight_max > 1.0:
            clamped_scale = min(1.0, max(0.0, float(changed_weight_scale)))
            changed_count = changed_mask.sum()
            if changed_count > 0:
                unchanged_count = float(changed_mask.numel()) - changed_count
                raw_w = (unchanged_count / changed_count).clamp(1.0, float(changed_weight_max))
                eff_w = 1.0 + clamped_scale * (raw_w - 1.0)
                ce_cell_w = 1.0 + (eff_w - 1.0) * changed_mask
                ce_cell_w = ce_cell_w / ce_cell_w.mean().clamp_min(1e-6)
                eff_changed_w = float(eff_w.item())

        total_loss = torch.zeros((), device=x.device)
        total_fp = torch.zeros((), device=x.device)
        total_halt = torch.zeros((), device=x.device)
        last_logits = None

        for step_idx in range(1, steps + 1):
            if step_idx > 1 and (step_idx - 1) % self.bptt_window == 0:
                h_prev = h.detach()
            else:
                h_prev = h
            if use_precomputed_step:
                h_next, h_cand = self._strm_step_with_cand(x_emb, h_prev, x_proj=x_proj)
            else:
                h_next, h_cand = self._strm_step_with_cand(x_emb, h_prev)
            logits = self.out_head(self._slow_channels(h_next))  # [B, H, W, V]
            flat_logits = logits.reshape(B, grid_h * grid_w, self.vocab_size)
            # Detach h_next for halt_head so spatially uniform halt gradients
            # do not interfere with 2D spatial reasoning representations in self.net.
            halt_logit = self.halt_head(h_next.detach().mean(dim=(1, 2))).squeeze(-1)

            if ce_cell_w is not None:
                ce_per_cell = F.cross_entropy(
                    flat_logits.reshape(-1, self.vocab_size),
                    targets.reshape(-1),
                    reduction="none",
                    label_smoothing=label_smoothing,
                ).reshape(B, grid_h * grid_w)
                ce_loss = (ce_per_cell * ce_cell_w).mean()
            else:
                ce_loss = F.cross_entropy(
                    flat_logits.reshape(-1, self.vocab_size),
                    targets.reshape(-1),
                    label_smoothing=label_smoothing,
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
            # only on fully solved grids or on already-correct changed cells during tail/replayed steps.
            # Unchanged cells on unsolved grids are never contracted so spatial signals can propagate.
            if fp_weight > 0.0:
                cell_drift = (h_cand - h_prev.detach()).pow(2).mean(dim=-1).reshape(B, grid_h * grid_w)
                tail_mask = is_tail.float().unsqueeze(1)  # (B, 1)
                fp_cell_w = torch.maximum(exact_ok.unsqueeze(1), cell_ok * changed_mask * tail_mask)
                if fp_unsolved_scale > 0.0:
                    fp_cell_w = torch.maximum(fp_cell_w, fp_unsolved_scale * replay_mask.float().unsqueeze(1))
                fp_loss = (fp_cell_w * cell_drift).mean()
                step_loss = step_loss + fp_weight * fp_loss
                total_fp = total_fp + fp_loss.detach()

            total_loss = total_loss + step_loss
            h = h_next
            last_logits = flat_logits

        assert last_logits is not None
        with torch.no_grad():
            exact_acc = (last_logits.argmax(dim=-1) == targets).all(dim=1).float().mean().item()
        meta = {
            "train_exact_batch": exact_acc,
            "train_fp_loss": float((total_fp / steps).item()),
            "train_halt_loss": float((total_halt / steps).item()),
            "changed_cell_weight": eff_changed_w,
        }
        return total_loss / steps, meta, h.detach()

    def compute_loss(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        grid_h: int,
        grid_w: int,
        n_sup_steps: int | None = None,
        label_smoothing: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Deep supervision loss across outer STRM steps."""
        loss, meta, _ = self.compute_loss_and_state(
            x,
            targets,
            grid_h=grid_h,
            grid_w=grid_w,
            n_sup_steps=n_sup_steps,
            label_smoothing=label_smoothing,
        )
        return loss, meta

    @torch.inference_mode()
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
        fallback_patience: int | None = 6,
        track_peak_conf: bool = False,
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Resolution-invariant iterative refinement with stability halting, peak-confidence drift guard, and active-item compaction."""
        effective_patience = stability_patience if patience is None else patience
        if patience is not None and patience < 1:
            raise ValueError(f"Expected patience >= 1, got {patience}")
        if fallback_patience is not None and fallback_patience < 1:
            raise ValueError(f"Expected fallback_patience >= 1, got {fallback_patience}")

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
                    "peak_restore_count": 0.0,
                }
            return final_preds, exit_steps

        x_2d = x.view(B, grid_h, grid_w)
        use_precomputed_step = (
            type(self).forward_step is TinyRecursiveModel.forward_step
            and type(self).strm_step is TinyRecursiveModel.strm_step
            and type(self)._strm_step_with_cand is TinyRecursiveModel._strm_step_with_cand
        )
        use_eval_fast_path = (
            (not self.training)
            and use_precomputed_step
            and type(self.net) is ResolutionInvariantNet
            and all(type(block) is SpatialConvBlock for block in self.net.blocks)
            and type(self).init_state is TinyRecursiveModel.init_state
        )
        use_x_table = (
            use_eval_fast_path
            and type(self)._project_input is TinyRecursiveModel._project_input
        )

        x_emb: torch.Tensor | None
        if use_x_table:
            x_table = self._project_input(self.token_emb.weight)
            x_proj: torch.Tensor | None = F.embedding(x_2d, x_table)
            del x_table
            x_emb = None
        else:
            x_emb = self.token_emb(x_2d)
            x_proj = self._project_input(x_emb) if use_precomputed_step else None

        eval_alpha: torch.Tensor | None = None
        h_init_proj: torch.Tensor | None = None
        eval_block_cache: list[_EvalBlockCache] | None = None
        if use_eval_fast_path:
            assert x_proj is not None
            eval_alpha = self._sample_alpha(x_proj)
            h_init_proj = self.in_proj_h(self.h_init.to(device=device, dtype=x_proj.dtype))
            eval_block_cache = [block._build_eval_cache() for block in self.net.blocks]
        h = self.init_state(B, grid_h, grid_w, device)
        active_idx = torch.arange(B, device=device)
        prev_preds: torch.Tensor | None = None
        stable_count = torch.zeros(B, dtype=torch.long, device=device)

        best_score = torch.full((B,), -1.0, device=device) if track_peak_conf else None
        best_preds = torch.zeros_like(x) if track_peak_conf else None
        best_step = torch.zeros(B, dtype=torch.long, device=device) if track_peak_conf else None

        early_halt_count = 0
        halt_head_trigger_count = 0
        conf_trigger_count = 0
        peak_restore_count = 0
        preds = final_preds
        compute_halt = halt_threshold is not None

        for step in range(1, max_steps + 1):
            if use_eval_fast_path:
                assert (
                    x_proj is not None
                    and eval_alpha is not None
                    and h_init_proj is not None
                    and eval_block_cache is not None
                )
                if step == 1:
                    x_cur = x_proj + h_init_proj
                else:
                    x_cur = self.in_proj_h(h).add_(x_proj)
                h_cand = self.net._forward_eval(
                    x_cur,
                    inplace_input=True,
                    eval_block_cache=eval_block_cache,
                )
                del x_cur
                if step == 1:
                    h = torch.lerp(h, h_cand, eval_alpha)
                else:
                    h.lerp_(h_cand, eval_alpha)
                del h_cand
                logits = self.out_head(self._slow_channels(h))
                halt_logit = self.halt_head(h.mean(dim=(1, 2))).squeeze(-1) if compute_halt else None
            elif use_precomputed_step:
                assert x_emb is not None
                h, logits, halt_logit = self.forward_step(x_emb, h, x_proj=x_proj)
            else:
                assert x_emb is not None
                h, logits, halt_logit = self.forward_step(x_emb, h)
            flat_logits = logits.reshape(active_idx.size(0), grid_h * grid_w, self.vocab_size)
            preds = flat_logits.argmax(dim=-1)

            if prev_preds is not None:
                same = (preds == prev_preds).all(dim=1)
                stable_count = torch.where(same, stable_count + 1, torch.zeros_like(stable_count))
            prev_preds = preds

            active_max_p: torch.Tensor | None = None
            if track_peak_conf and step >= min_steps:
                assert best_score is not None and best_preds is not None and best_step is not None
                active_max_p = F.softmax(flat_logits, dim=-1).max(dim=-1).values
                mean_conf = active_max_p.mean(dim=-1)
                improved = mean_conf >= best_score[active_idx]
                if improved.any():
                    imp_global = active_idx[improved]
                    best_score[imp_global] = mean_conf[improved]
                    best_preds[imp_global] = preds[improved]
                    best_step[imp_global] = step

            if step >= min_steps and step < max_steps:
                n_active = active_idx.size(0)
                if effective_patience > 0:
                    is_stable = stable_count >= effective_patience
                else:
                    is_stable = torch.ones(n_active, dtype=torch.bool, device=device)

                if fallback_patience is not None:
                    fallback_gate = stable_count >= fallback_patience
                else:
                    fallback_gate = torch.zeros(n_active, dtype=torch.bool, device=device)

                if is_stable.any() or fallback_gate.any():
                    use_gate = (halt_threshold is not None) or (conf_threshold is not None)
                    halt_gate = torch.zeros(n_active, dtype=torch.bool, device=device)
                    conf_gate = torch.zeros(n_active, dtype=torch.bool, device=device)
                    if use_gate:
                        if is_stable.any():
                            if halt_threshold is not None:
                                assert halt_logit is not None
                                halt_gate[is_stable] = torch.sigmoid(halt_logit[is_stable]) >= halt_threshold

                            if conf_threshold is not None:
                                if active_max_p is not None:
                                    min_cell_conf = active_max_p[is_stable].min(dim=-1).values
                                else:
                                    stable_logits = flat_logits[is_stable]
                                    probs = F.softmax(stable_logits, dim=-1)
                                    min_cell_conf = probs.max(dim=-1).values.min(dim=-1).values
                                conf_gate[is_stable] = min_cell_conf >= conf_threshold

                        confident_halt = is_stable & (halt_gate | conf_gate)
                        newly_halted = confident_halt | fallback_gate
                    else:
                        confident_halt = is_stable
                        newly_halted = is_stable | fallback_gate

                    if newly_halted.any():
                        halted_global = active_idx[newly_halted]
                        halted_preds = preds[newly_halted]
                        if track_peak_conf:
                            assert best_preds is not None and best_step is not None
                            fallback_only = fallback_gate[newly_halted] & (~confident_halt[newly_halted])
                            use_peak = fallback_only & (best_step[halted_global] > 0)
                            if use_peak.any():
                                halted_preds = halted_preds.clone()
                                halted_preds[use_peak] = best_preds[halted_global[use_peak]]
                                restored = use_peak & (best_step[halted_global] < step)
                                peak_restore_count += int(restored.sum().item())

                        final_preds[halted_global] = halted_preds
                        exit_steps[halted_global] = step

                        early_halt_count += int(newly_halted.sum().item())
                        halt_head_trigger_count += int((newly_halted & halt_gate).sum().item())
                        conf_trigger_count += int((newly_halted & conf_gate).sum().item())

                        keep = ~newly_halted
                        if not keep.any():
                            active_idx = active_idx[keep]
                            break
                        active_idx = active_idx[keep]
                        if x_emb is not None:
                            x_emb = x_emb[keep]
                        if x_proj is not None:
                            x_proj = x_proj[keep]
                        h = h[keep]
                        prev_preds = prev_preds[keep]
                        stable_count = stable_count[keep]

        if active_idx.numel() > 0:
            if track_peak_conf:
                assert best_preds is not None and best_step is not None
                has_best = best_step[active_idx] > 0
                if has_best.any():
                    use_best = active_idx[has_best]
                    final_preds[use_best] = best_preds[use_best]
                    peak_restore_count += int((best_step[use_best] < max_steps).sum().item())
                if (~has_best).any():
                    final_preds[active_idx[~has_best]] = preds[~has_best]
            else:
                final_preds[active_idx] = preds

        if return_stats:
            stats = {
                "early_halt_count": float(early_halt_count),
                "halt_head_trigger_count": float(halt_head_trigger_count),
                "conf_trigger_count": float(conf_trigger_count),
                "peak_restore_count": float(peak_restore_count),
            }
            return final_preds, exit_steps, stats
        return final_preds, exit_steps

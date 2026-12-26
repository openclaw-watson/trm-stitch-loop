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


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.size(-1),), self.weight, self.eps)


class AxialConvMixerBlock(nn.Module):
    """2D spatial mixer block: grouped row/column/box mixing via bmm, 3x3 depthwise conv, and channel MLP."""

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, W, D]
        B, H, W, D = x.shape
        G = self.groups
        C = D // G

        h_norm = self.norm_spatial(x)

        if H * W >= 64:
            # Zero-transpose axial mixing path for larger grids (e.g., 9x9 maze):
            # Layout [G, H, B, C, W] lets both row mixing (right matmul on W) and
            # column mixing (left matmul on H) run as G contiguous GEMMs without transposes.
            h_dw = self.dwconv(h_norm.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            h_g = h_norm.view(B, H, W, G, C).permute(3, 1, 0, 4, 2).contiguous()
            h_row = torch.matmul(h_g.view(G, H * B * C, W), self.row_weight).view(G, H, B, C, W)
            h_col = (self.col_weight.transpose(-1, -2) @ h_g.view(G, H, B * C * W)).view(G, H, B, C, W)
            spatial_g = h_row + h_col

            if self.box_weight is not None and self.box_shape is not None:
                box_h, box_w = self.box_shape
                box_size = box_h * box_w
                n_br = H // box_h
                n_bc = W // box_w
                h_box = (
                    h_g.view(G, n_br, box_h, B, C, n_bc, box_w)
                    .permute(0, 3, 4, 1, 5, 2, 6)
                    .reshape(G, B * C * n_br * n_bc, box_size)
                )
                h_box = (
                    torch.matmul(h_box, self.box_weight)
                    .view(G, B, C, n_br, n_bc, box_h, box_w)
                    .permute(0, 3, 5, 1, 2, 4, 6)
                    .reshape(G, H, B, C, W)
                )
                spatial_g = spatial_g + h_box

            x = x + spatial_g.permute(2, 1, 4, 0, 3).reshape(B, H, W, D) + h_dw
        else:
            # Batched SGEMM path retained for smaller grids (e.g., 6x6 sudoku6/arc_mini)
            h = h_norm.permute(0, 3, 1, 2).contiguous()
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
        """Run one deep-supervision step and return (detached_h, logits, halt_logit)."""
        # Detach recurrent state between supervision steps to keep CPU backward graphs short
        h = self.strm_step(x_emb, h)
        logits = self.out_head(h)
        halt_logit = self.halt_head(h.mean(dim=1)).squeeze(-1)
        return h.detach(), logits, halt_logit

    def compute_loss_and_state(
        self,
        x: torch.Tensor,
        targets: torch.Tensor,
        n_sup_steps: int | None = None,
        init_h: torch.Tensor | None = None,
        is_replay: torch.Tensor | None = None,
        fp_weight: float = 0.0,
        fp_unsolved_scale: float = 0.2,
        halt_weight: float = 0.25,
        tail_start_step: int = 4,
        maze_loss_mode: bool = False,
        maze_corridor_weight: float = 1.75,
        maze_fp_penalty: float = 0.25,
    ) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
        """Deep supervision loss with fixed-point contraction and calibrated halt supervision.

        Returns (loss, metrics_dict, final_detached_h).
        """
        x_emb = self.token_emb(x) + self._pos_emb()
        B = x.size(0)
        h = self.init_state(B, x.device) if init_h is None else init_h.detach()
        steps = self.n_sup_steps if n_sup_steps is None else n_sup_steps

        if is_replay is None:
            replay_mask = torch.zeros(B, dtype=torch.bool, device=x.device)
        else:
            replay_mask = is_replay.to(device=x.device, dtype=torch.bool)

        if maze_loss_mode:
            corridor_mask = (targets == 1) | (targets == 4)
            cell_weights = torch.where(corridor_mask, maze_corridor_weight, 1.0)
            weight_sum = cell_weights.sum().clamp_min(1.0)
            open_mask = (targets == 1).float()
            open_count = open_mask.sum().clamp_min(1.0)
        else:
            cell_weights = None
            weight_sum = None
            open_mask = None
            open_count = None

        total_loss = torch.zeros((), device=x.device)
        total_fp = torch.zeros((), device=x.device)
        total_halt = torch.zeros((), device=x.device)
        last_logits = None

        for step_idx in range(1, steps + 1):
            h_prev = h.detach()
            h_next, h_cand = self._strm_step_with_cand(x_emb, h_prev)
            logits = self.out_head(h_next)
            # Detach h_next for halt_head so spatially uniform halt gradients
            # do not interfere with 2D spatial reasoning representations in self.net.
            halt_logit = self.halt_head(h_next.detach().mean(dim=1)).squeeze(-1)

            if maze_loss_mode:
                assert cell_weights is not None and weight_sum is not None
                per_cell_ce = F.cross_entropy(
                    logits.reshape(-1, self.vocab_size),
                    targets.reshape(-1),
                    reduction="none",
                    label_smoothing=0.0,
                ).view_as(targets)
                ce_loss = (per_cell_ce * cell_weights).sum() / weight_sum
                if maze_fp_penalty > 0.0 and self.vocab_size > 4:
                    assert open_mask is not None and open_count is not None
                    path_prob = F.softmax(logits, dim=-1)[..., 4]
                    fp_loss_maze = (path_prob * open_mask).sum() / open_count
                    ce_loss = ce_loss + maze_fp_penalty * fp_loss_maze
            else:
                ce_loss = F.cross_entropy(
                    logits.reshape(-1, self.vocab_size),
                    targets.reshape(-1),
                    label_smoothing=0.0,
                )

            with torch.no_grad():
                preds = logits.argmax(dim=-1)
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
                cell_drift = (h_cand - h_prev).pow(2).mean(dim=-1)  # (B, L)
                tail_mask = is_tail.float().unsqueeze(1)  # (B, 1)
                fp_cell_w = torch.maximum(exact_ok.unsqueeze(1), cell_ok * tail_mask)
                if fp_unsolved_scale > 0.0:
                    fp_cell_w = torch.maximum(fp_cell_w, fp_unsolved_scale * replay_mask.float().unsqueeze(1))
                fp_loss = (fp_cell_w * cell_drift).mean()
                step_loss = step_loss + fp_weight * fp_loss
                total_fp = total_fp + fp_loss.detach()

            total_loss = total_loss + step_loss
            h = h_next.detach()
            last_logits = logits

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
        n_sup_steps: int | None = None,
        maze_loss_mode: bool = False,
        maze_corridor_weight: float = 1.75,
        maze_fp_penalty: float = 0.25,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Deep supervision loss across outer refinement steps."""
        loss, meta, _ = self.compute_loss_and_state(
            x,
            targets,
            n_sup_steps=n_sup_steps,
            maze_loss_mode=maze_loss_mode,
            maze_corridor_weight=maze_corridor_weight,
            maze_fp_penalty=maze_fp_penalty,
        )
        return loss, meta

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        max_steps: int = 16,
        halt_threshold: float = 0.85,
        min_steps: int = 1,
        stability_patience: int = 1,
        conf_threshold: float = 0.95,
        return_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Iterative test-time refinement with stability-gated halting and active-item compaction."""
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

        x_emb = self.token_emb(x) + self._pos_emb()
        h = self.init_state(B, device)
        active_idx = torch.arange(B, device=device)
        prev_preds: torch.Tensor | None = None
        stable_count = torch.zeros(B, dtype=torch.long, device=device)

        early_halt_count = 0
        halt_head_trigger_count = 0
        conf_trigger_count = 0
        preds = final_preds

        for step in range(1, max_steps + 1):
            h, logits, halt_logit = self.forward_step(x_emb, h)
            preds = logits.argmax(dim=-1)

            if prev_preds is not None:
                same = (preds == prev_preds).all(dim=1)
                stable_count = torch.where(same, stable_count + 1, torch.zeros_like(stable_count))
            prev_preds = preds

            if step >= min_steps and step < max_steps:
                if stability_patience > 0:
                    is_stable = stable_count >= stability_patience
                else:
                    is_stable = torch.ones(active_idx.size(0), dtype=torch.bool, device=device)

                if is_stable.any():
                    halt_prob = torch.sigmoid(halt_logit)
                    halt_gate = halt_prob >= halt_threshold

                    # Compute min-cell confidence only when at least one active item is stable
                    probs = F.softmax(logits, dim=-1)
                    min_cell_conf = probs.max(dim=-1).values.min(dim=-1).values
                    conf_gate = min_cell_conf >= conf_threshold

                    newly_halted = is_stable & (halt_gate | conf_gate)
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

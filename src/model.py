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
        halt_loss_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.dim = dim
        self.n_latent_steps = n_latent_steps
        self.n_sup_steps = n_sup_steps
        self.halt_loss_weight = halt_loss_weight

        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, dim) * 0.02)

        self.y_init = nn.Parameter(torch.randn(1, seq_len, dim) * 0.02)
        self.z_init = nn.Parameter(torch.randn(1, seq_len, dim) * 0.02)

        self.net = MLPMixer1D(seq_len=seq_len, dim=dim, depth=depth)
        self.out_head = nn.Linear(dim, vocab_size)
        self.halt_head = nn.Linear(dim, 1)
        self.halt_conf_head = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, 1),
        )
        self.halt_scale = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def _confidence_features(
        logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract detached per-grid confidence summaries for calibrated halting."""
        with torch.no_grad():
            probs = F.softmax(logits, dim=-1)
            cell_conf = probs.max(dim=-1).values
            min_conf = cell_conf.min(dim=-1).values
            mean_conf = cell_conf.mean(dim=-1)
            log_joint = cell_conf.clamp_min(1e-6).log().sum(dim=-1)
            joint_conf = log_joint.exp().clamp(1e-4, 1.0 - 1e-4)
            base_logit = torch.logit(joint_conf)
            log_joint_scaled = log_joint.clamp_min(-10.0) / 10.0
            conf_feats = torch.stack(
                [min_conf, mean_conf, joint_conf, log_joint_scaled],
                dim=-1,
            )
        return conf_feats, base_logit, min_conf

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
        conf_feats, base_logit, _ = self._confidence_features(logits)
        halt_residual = self.halt_head(y.mean(dim=1)).squeeze(-1) + self.halt_conf_head(conf_feats).squeeze(-1)
        halt_logit = self.halt_scale * base_logit + halt_residual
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
        last_halt_logit = None
        for _ in range(steps):
            y, z, logits, halt_logit = self.forward_step(x_emb, y, z)
            ce_loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1))

            with torch.no_grad():
                exact_ok = (logits.argmax(dim=-1) == targets).all(dim=1).float()
            halt_loss = F.binary_cross_entropy_with_logits(halt_logit, exact_ok)

            total_loss = total_loss + ce_loss + self.halt_loss_weight * halt_loss
            last_logits = logits
            last_halt_logit = halt_logit

        assert last_logits is not None and last_halt_logit is not None
        with torch.no_grad():
            exact_acc = (last_logits.argmax(dim=-1) == targets).all(dim=1).float().mean().item()
            halt_prob_max = torch.sigmoid(last_halt_logit).max().item()
        return total_loss / steps, {
            "train_exact_batch": exact_acc,
            "train_halt_prob_max": halt_prob_max,
        }

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        max_steps: int | None = None,
        halt_threshold: float = 0.75,
        stability_conf_threshold: float | None = 0.85,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Iterative test-time refinement with calibrated halting, confidence-gated stability, and active-batch compaction."""
        steps_budget = self.n_sup_steps if max_steps is None else max_steps
        B = x.size(0)
        device = x.device

        final_preds = torch.zeros_like(x)
        exit_steps = torch.full((B,), steps_budget, dtype=torch.long, device=device)
        if B == 0 or steps_budget <= 0:
            return final_preds, exit_steps

        active_idx = torch.arange(B, device=device)
        x_emb = self.token_emb(x) + self.pos_emb
        y, z = self.init_states(B, device)
        prev_preds: torch.Tensor | None = None

        for step in range(1, steps_budget + 1):
            y, z, logits, halt_logit = self.forward_step(x_emb, y, z)
            preds = logits.argmax(dim=-1)
            halt_prob = torch.sigmoid(halt_logit)

            should_halt = halt_prob >= halt_threshold

            if prev_preds is not None and stability_conf_threshold is not None:
                stable = (preds == prev_preds).all(dim=1)
                if stable.any():
                    probs = F.softmax(logits[stable], dim=-1)
                    min_conf = probs.max(dim=-1).values.min(dim=-1).values
                    confident_stable = torch.zeros_like(should_halt)
                    confident_stable[stable] = min_conf >= stability_conf_threshold
                    should_halt = should_halt | confident_stable

            if step == steps_budget:
                final_preds[active_idx] = preds
                exit_steps[active_idx] = step
                break

            if should_halt.any():
                halted_orig_idx = active_idx[should_halt]
                final_preds[halted_orig_idx] = preds[should_halt]
                exit_steps[halted_orig_idx] = step

                keep = ~should_halt
                if not keep.any():
                    break

                active_idx = active_idx[keep]
                x_emb = x_emb[keep]
                y = y[keep]
                z = z[keep]
                prev_preds = preds[keep]
            else:
                prev_preds = preds

        return final_preds, exit_steps

"""Resolution-invariant CPU inference wrapper for Benchmark v2 (EDITABLE BY STITCH LOOP).

Supports zero-shot evaluation on arbitrary (grid_h, grid_w), including larger OOD grids.
"""

from __future__ import annotations

from typing import Any

import torch
from src.model import TinyRecursiveModel


@torch.no_grad()
def predict_batch(
    model: TinyRecursiveModel,
    x: torch.Tensor,
    grid_h: int,
    grid_w: int,
    batch_size: int = 64,
    latent_delta_threshold: float | None = 0.003,
) -> tuple[torch.Tensor, dict[str, Any]]:
    preds_all: list[torch.Tensor] = []
    exit_all: list[torch.Tensor] = []

    # Scale max_steps with grid perimeter for deeper OOD propagation headroom
    max_steps = max(12, min(40, int(1.5 * (grid_h + grid_w))))
    min_steps = 3
    patience = 2

    early_halt_total = 0.0
    halt_head_total = 0.0
    conf_total = 0.0
    latent_gate_trigger_total = 0.0
    latent_gate_block_total = 0.0
    exit_latent_delta_sum = 0.0

    for i in range(0, x.size(0), batch_size):
        bx = x[i : i + batch_size]
        preds, exits, stats = model.predict(
            bx,
            grid_h=grid_h,
            grid_w=grid_w,
            max_steps=max_steps,
            min_steps=min_steps,
            patience=patience,
            latent_delta_threshold=latent_delta_threshold,
            return_stats=True,
        )
        preds_all.append(preds)
        exit_all.append(exits)
        early_halt_total += stats["early_halt_count"]
        halt_head_total += stats["halt_head_trigger_count"]
        conf_total += stats["conf_trigger_count"]
        latent_gate_trigger_total += stats["latent_gate_trigger_count"]
        latent_gate_block_total += stats["latent_gate_block_count"]
        exit_latent_delta_sum += stats["sum_exit_latent_delta"]

    n_total = max(1, x.size(0))
    preds_cat = torch.cat(preds_all, dim=0) if preds_all else torch.empty_like(x)
    exits_cat = torch.cat(exit_all, dim=0) if exit_all else torch.empty((0,), dtype=torch.long, device=x.device)
    meta = {
        "mean_exit_steps": round(exits_cat.float().mean().item(), 2) if exits_cat.numel() > 0 else 0.0,
        "patience": patience,
        "stability_patience": patience,
        "min_steps": min_steps,
        "max_steps": max_steps,
        "latent_delta_threshold": latent_delta_threshold,
        "early_halt_rate": round(early_halt_total / n_total, 4),
        "halt_head_trigger_rate": round(halt_head_total / n_total, 4),
        "conf_trigger_rate": round(conf_total / n_total, 4),
        "latent_gate_trigger_count": int(latent_gate_trigger_total),
        "latent_gate_trigger_rate": round(latent_gate_trigger_total / n_total, 4),
        "latent_gate_block_count": int(latent_gate_block_total),
        "mean_exit_latent_delta": round(exit_latent_delta_sum / n_total, 6) if x.size(0) > 0 else 0.0,
    }
    return preds_cat, meta

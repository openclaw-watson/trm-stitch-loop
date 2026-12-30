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
) -> tuple[torch.Tensor, dict[str, Any]]:
    preds_all: list[torch.Tensor] = []
    exit_all: list[torch.Tensor] = []

    # Allow 36 steps on compact grids (<= 100 cells) for slow-channel convergence,
    # while capping larger grids (> 100 cells) at 24 steps to guard against OOD late-step drift.
    max_steps = 36 if grid_h * grid_w <= 100 else 24
    min_steps = 3
    patience = 2
    conf_threshold = 0.70
    fallback_patience = 6
    track_peak_conf = True
    peak_patience = 7

    early_halt_total = 0.0
    halt_head_total = 0.0
    conf_total = 0.0
    peak_restore_total = 0.0
    peak_halt_total = 0.0

    for i in range(0, x.size(0), batch_size):
        bx = x[i : i + batch_size]
        preds, exits, stats = model.predict(
            bx,
            grid_h=grid_h,
            grid_w=grid_w,
            max_steps=max_steps,
            min_steps=min_steps,
            patience=patience,
            conf_threshold=conf_threshold,
            fallback_patience=fallback_patience,
            track_peak_conf=track_peak_conf,
            peak_patience=peak_patience,
            return_stats=True,
        )
        preds_all.append(preds)
        exit_all.append(exits)
        early_halt_total += stats["early_halt_count"]
        halt_head_total += stats["halt_head_trigger_count"]
        conf_total += stats["conf_trigger_count"]
        peak_restore_total += stats["peak_restore_count"]
        peak_halt_total += stats["peak_halt_count"]

    n_total = max(1, x.size(0))
    preds_cat = torch.cat(preds_all, dim=0) if preds_all else torch.empty_like(x)
    exits_cat = torch.cat(exit_all, dim=0) if exit_all else torch.empty((0,), dtype=torch.long, device=x.device)
    meta = {
        "mean_exit_steps": round(exits_cat.float().mean().item(), 2) if exits_cat.numel() > 0 else 0.0,
        "patience": patience,
        "stability_patience": patience,
        "fallback_patience": fallback_patience,
        "conf_threshold": conf_threshold,
        "track_peak_conf": track_peak_conf,
        "peak_patience": peak_patience,
        "min_steps": min_steps,
        "max_steps": max_steps,
        "early_halt_rate": round(early_halt_total / n_total, 4),
        "halt_head_trigger_rate": round(halt_head_total / n_total, 4),
        "conf_trigger_rate": round(conf_total / n_total, 4),
        "peak_restore_rate": round(peak_restore_total / n_total, 4),
        "peak_halt_rate": round(peak_halt_total / n_total, 4),
    }
    return preds_cat, meta

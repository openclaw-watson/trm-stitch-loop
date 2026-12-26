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

    # Scale max_steps mildly with grid perimeter for OOD size extrapolation
    max_steps = max(12, min(24, grid_h + grid_w))
    min_steps = 6
    halt_threshold = 0.99

    for i in range(0, x.size(0), batch_size):
        bx = x[i : i + batch_size]
        preds, exits = model.predict(
            bx,
            grid_h=grid_h,
            grid_w=grid_w,
            max_steps=max_steps,
            halt_threshold=halt_threshold,
            min_steps=min_steps,
        )
        preds_all.append(preds)
        exit_all.append(exits)

    preds_cat = torch.cat(preds_all, dim=0)
    exits_cat = torch.cat(exit_all, dim=0)
    meta = {
        "mean_exit_steps": round(exits_cat.float().mean().item(), 2),
        "max_steps": max_steps,
        "min_steps": min_steps,
        "halt_threshold": halt_threshold,
    }
    return preds_cat, meta

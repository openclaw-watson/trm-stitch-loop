"""CPU inference wrapper (EDITABLE BY STITCH LOOP).

Stitch Loop can optimize test-time compute here:
- Tune max_steps & halt_threshold
- Add test-time symmetry/augmentation majority voting (huge boost on grids!)
- Batch sizing for optimal CPU cache locality
"""

from __future__ import annotations

from typing import Any

import torch
from eval.tasks import TaskSpec
from src.model import TinyRecursiveModel


# Task-aware test-time refinement budgets and stability-gated halting thresholds.
TASK_INFER_CONFIG: dict[str, dict[str, int | float]] = {
    "arc_mini": {
        "min_steps": 4,
        "max_steps": 5,
        "halt_threshold": 0.75,
        "conf_threshold": 0.85,
        "stability_patience": 1,
    },
    "sudoku6": {
        "min_steps": 5,
        "max_steps": 12,
        "halt_threshold": 0.90,
        "conf_threshold": 0.99,
        "stability_patience": 2,
    },
    "maze": {
        "min_steps": 6,
        "max_steps": 12,
        "halt_threshold": 0.70,
        "conf_threshold": 0.70,
        "stability_patience": 2,
    },
}

DEFAULT_INFER_CONFIG: dict[str, int | float] = {
    "min_steps": 4,
    "max_steps": 8,
    "halt_threshold": 0.85,
    "conf_threshold": 0.95,
    "stability_patience": 1,
}


@torch.no_grad()
def predict_batch(
    model: TinyRecursiveModel,
    x: torch.Tensor,
    spec: TaskSpec,
    batch_size: int = 64,
) -> tuple[torch.Tensor, dict[str, Any]]:
    preds_all: list[torch.Tensor] = []
    exit_all: list[torch.Tensor] = []

    cfg = TASK_INFER_CONFIG.get(spec.name, DEFAULT_INFER_CONFIG)
    max_steps = int(cfg["max_steps"])
    min_steps = int(cfg["min_steps"])
    halt_threshold = float(cfg["halt_threshold"])
    conf_threshold = float(cfg["conf_threshold"])
    stability_patience = int(cfg["stability_patience"])

    early_halt_total = 0.0
    halt_head_total = 0.0
    conf_total = 0.0

    for i in range(0, x.size(0), batch_size):
        bx = x[i : i + batch_size]
        preds, exits, stats = model.predict(
            bx,
            max_steps=max_steps,
            halt_threshold=halt_threshold,
            min_steps=min_steps,
            stability_patience=stability_patience,
            conf_threshold=conf_threshold,
            return_stats=True,
        )
        preds_all.append(preds)
        exit_all.append(exits)
        early_halt_total += stats["early_halt_count"]
        halt_head_total += stats["halt_head_trigger_count"]
        conf_total += stats["conf_trigger_count"]

    n_total = max(1, x.size(0))
    preds_cat = torch.cat(preds_all, dim=0) if preds_all else torch.empty_like(x)
    exits_cat = torch.cat(exit_all, dim=0) if exit_all else torch.empty((0,), dtype=torch.long, device=x.device)
    meta = {
        "task_budget": spec.name if spec.name in TASK_INFER_CONFIG else "default",
        "mean_exit_steps": round(exits_cat.float().mean().item(), 2) if exits_cat.numel() > 0 else 0.0,
        "max_steps": max_steps,
        "min_steps": min_steps,
        "halt_threshold": halt_threshold,
        "conf_threshold": conf_threshold,
        "stability_patience": stability_patience,
        "early_halt_rate": round(early_halt_total / n_total, 4),
        "halt_head_trigger_rate": round(halt_head_total / n_total, 4),
        "conf_trigger_rate": round(conf_total / n_total, 4),
    }
    return preds_cat, meta

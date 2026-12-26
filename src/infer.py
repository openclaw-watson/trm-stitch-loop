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
from src.train import TASK_MAX_STEPS


@torch.no_grad()
def predict_batch(
    model: TinyRecursiveModel,
    x: torch.Tensor,
    spec: TaskSpec,
    batch_size: int = 64,
) -> tuple[torch.Tensor, dict[str, Any]]:
    max_steps = int(getattr(model, "infer_max_steps", TASK_MAX_STEPS.get(spec.name, model.n_sup_steps)))
    min_steps = 1
    halt_threshold = 0.75
    stability_conf_threshold = 0.85
    preds_all: list[torch.Tensor] = []
    exit_all: list[torch.Tensor] = []

    for i in range(0, x.size(0), batch_size):
        bx = x[i : i + batch_size]
        preds, exits = model.predict(
            bx,
            max_steps=max_steps,
            halt_threshold=halt_threshold,
            stability_conf_threshold=stability_conf_threshold,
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

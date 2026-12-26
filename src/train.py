"""Time-budgeted CPU training loop for TRM/STRM (EDITABLE BY STITCH LOOP).

CPU Best Practices baked in:
- Uses pure fp32 (avoids PyTorch CPU bfloat16 autocast backward slowdowns).
- Avoids unstable CPU torch.compile Inductor overhead inside short runs.
- Respects the strict wall-clock `train_budget_sec` ceiling.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
from eval.tasks import TaskSpec
from src.data_gen import AUGMENTATION_MODES, augment_batch, build_training_tensors
from src.model import TinyRecursiveModel

# Aligned per-task refinement horizons shared between training supervision and inference.
TASK_MAX_STEPS: dict[str, int] = {
    "sudoku6": 8,
    "maze": 6,
    "arc_mini": 6,
}


def train_model_for_task(
    spec: TaskSpec,
    train_budget_sec: float,
    seed: int = 42,
) -> tuple[TinyRecursiveModel, dict[str, Any]]:
    torch.manual_seed(seed)
    device = torch.device("cpu")

    t_start = time.perf_counter()
    # Reserve a tiny buffer so we never trip the evaluator wall-clock guardrail
    deadline = t_start + max(5.0, train_budget_sec - 2.0)

    train_x, train_y = build_training_tensors(spec=spec, seed=seed)
    data_gen_sec = time.perf_counter() - t_start

    aug_gen = torch.Generator(device="cpu")
    aug_gen.manual_seed(seed * 10007 + 97)

    base_sup_steps = 6
    task_max_steps = TASK_MAX_STEPS.get(spec.name, base_sup_steps)

    model = TinyRecursiveModel(
        vocab_size=spec.vocab_size,
        seq_len=spec.seq_len,
        dim=128,
        depth=2,
        n_sup_steps=base_sup_steps,
        halt_loss_weight=0.5,
        ema_alpha_min=0.3,
        ema_alpha_max=0.7,
        ema_alpha_eval=0.5,
    ).to(device)
    model.infer_max_steps = task_max_steps

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-3,
        weight_decay=0.05,
        betas=(0.9, 0.95),
    )

    batch_size = 64
    n_samples = train_x.size(0)
    steps = 0
    epochs = 0
    aug_total_sec = 0.0
    last_loss = float("nan")
    last_exact = 0.0

    model.train()
    while time.perf_counter() < deadline:
        perm = torch.randperm(n_samples)
        epochs += 1
        for i in range(0, n_samples, batch_size):
            if time.perf_counter() >= deadline:
                break
            idx = perm[i : i + batch_size]
            bx = train_x[idx].to(device)
            by = train_y[idx].to(device)

            t_aug0 = time.perf_counter()
            bx, by = augment_batch(bx, by, spec=spec, generator=aug_gen)
            aug_total_sec += time.perf_counter() - t_aug0

            # Simple cosine decay based on elapsed time ratio
            progress = min(1.0, (time.perf_counter() - t_start) / max(1.0, train_budget_sec))
            lr = 3e-4 + 0.5 * (3e-3 - 3e-4) * (1.0 + math.cos(math.pi * progress))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # For tasks needing deeper iterative refinement (e.g. sudoku6), supervise across
            # the full inference step horizon during the final 15% of the training budget.
            sup_steps = task_max_steps if (task_max_steps > base_sup_steps and progress >= 0.85) else base_sup_steps

            optimizer.zero_grad(set_to_none=True)
            loss, batch_meta = model.compute_loss(bx, by, n_sup_steps=sup_steps)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            steps += 1
            last_loss = float(loss.item())
            last_exact = float(batch_meta["train_exact_batch"])

    meta = {
        "steps": steps,
        "epochs": epochs,
        "data_gen_sec": round(data_gen_sec, 2),
        "aug_total_sec": round(aug_total_sec, 4),
        "aug_ms_per_batch": round((aug_total_sec * 1000.0) / max(1, steps), 4),
        "augmentation": AUGMENTATION_MODES.get(spec.name, "none"),
        "final_train_loss": round(last_loss, 4),
        "final_train_exact_batch": round(last_exact, 4),
        "num_train_samples": n_samples,
    }
    return model, meta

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

    model = TinyRecursiveModel(
        vocab_size=spec.vocab_size,
        seq_len=spec.seq_len,
        dim=128,
        depth=2,
        n_latent_steps=4,
        n_sup_steps=4,
    ).to(device)

    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    peak_lr = 3e-3
    min_lr = 3e-4
    warmup_frac = 0.1

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=peak_lr,
        betas=(0.9, 0.95),
    )

    batch_size = 64
    n_samples = train_x.size(0)
    steps = 0
    epochs = 0
    aug_total_sec = 0.0
    last_loss = float("nan")
    last_exact = 0.0
    ema_decay = 0.0
    ema_params = [p.detach().clone().to(dtype=torch.float32) for p in model.parameters()]

    t_train_start = time.perf_counter()
    train_span = max(1.0, deadline - t_train_start)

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

            # Linear warmup over first 10% of training loop time, then cosine decay
            progress = min(1.0, max(0.0, (time.perf_counter() - t_train_start) / train_span))
            if progress < warmup_frac:
                lr = min_lr + (peak_lr - min_lr) * (progress / warmup_frac)
            else:
                cosine_progress = (progress - warmup_frac) / (1.0 - warmup_frac)
                lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * cosine_progress))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            loss, batch_meta = model.compute_loss(bx, by, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            steps += 1
            ema_decay = min(0.985, (1 + steps) / (10 + steps))
            with torch.no_grad():
                for ema_p, p in zip(ema_params, model.parameters()):
                    ema_p.mul_(ema_decay).add_(p.detach().to(dtype=torch.float32), alpha=1.0 - ema_decay)

            last_loss = float(loss.item())
            last_exact = float(batch_meta["train_exact_batch"])

    if steps > 0:
        with torch.no_grad():
            for p, ema_p in zip(model.parameters(), ema_params):
                p.copy_(ema_p.to(dtype=p.dtype, device=p.device))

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
        "ema_decay": round(ema_decay, 4),
    }
    return model, meta

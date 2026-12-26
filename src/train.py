"""Time-budgeted, domain-agnostic CPU trainer for Benchmark v2 (EDITABLE BY STITCH LOOP).

Receives ONLY opaque training tensors (train_x, train_y) plus (grid_h, grid_w, vocab_size).
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
from src.data_gen import prepare_batch
from src.model import TinyRecursiveModel


def train_model(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    grid_h: int,
    grid_w: int,
    vocab_size: int,
    train_budget_sec: float,
    seed: int = 42,
) -> tuple[TinyRecursiveModel, dict[str, Any]]:
    torch.manual_seed(seed)
    device = torch.device("cpu")

    t_start = time.perf_counter()
    deadline = t_start + max(5.0, train_budget_sec - 2.0)

    batch_gen = torch.Generator(device="cpu")
    batch_gen.manual_seed(seed * 10007 + 97)

    model = TinyRecursiveModel(
        vocab_size=vocab_size,
        dim=96,
        depth=2,
        n_sup_steps=6,
        ema_alpha_min=0.3,
        ema_alpha_max=0.7,
        ema_alpha_eval=0.5,
        channel_expansion=1.5,
    ).to(device)

    peak_lr = 4e-3
    min_lr = 3e-4
    warmup_frac = 0.05

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=peak_lr,
        weight_decay=0.05,
        betas=(0.9, 0.95),
    )

    batch_size = 32
    n_samples = train_x.size(0)
    steps = 0
    epochs = 0
    last_loss = float("nan")
    last_exact = 0.0

    model_params = list(model.parameters())
    ema_params = [p.detach().clone() for p in model_params]
    ema_decay = 0.0

    model.train()
    while time.perf_counter() < deadline:
        perm = torch.randperm(n_samples, generator=batch_gen)
        epochs += 1
        for i in range(0, n_samples, batch_size):
            if time.perf_counter() >= deadline:
                break
            idx = perm[i : i + batch_size]
            bx = train_x[idx].to(device)
            by = train_y[idx].to(device)
            bx, by = prepare_batch(bx, by, grid_h=grid_h, grid_w=grid_w, vocab_size=vocab_size, generator=batch_gen)

            progress = min(1.0, (time.perf_counter() - t_start) / max(1.0, train_budget_sec))
            if progress < warmup_frac:
                lr = min_lr + (peak_lr - min_lr) * (progress / warmup_frac)
            else:
                decay_progress = min(1.0, (progress - warmup_frac) / (1.0 - warmup_frac))
                lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * decay_progress))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            loss, batch_meta = model.compute_loss(bx, by, grid_h=grid_h, grid_w=grid_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_params, 1.0)
            optimizer.step()

            steps += 1
            ema_decay = min(0.995, (1.0 + steps) / (10.0 + steps))
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, model_params, 1.0 - ema_decay)

            last_loss = float(loss.item())
            last_exact = float(batch_meta["train_exact_batch"])

    if steps > 0:
        with torch.no_grad():
            for p, ema_p in zip(model_params, ema_params):
                p.copy_(ema_p)

    meta = {
        "steps": steps,
        "epochs": epochs,
        "ema_decay_final": round(ema_decay, 5),
        "final_train_loss": round(last_loss, 4),
        "final_train_exact_batch": round(last_exact, 4),
        "num_train_samples": n_samples,
    }
    return model, meta

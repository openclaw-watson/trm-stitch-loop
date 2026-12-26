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
        dim=128,
        depth=2,
        n_sup_steps=6,
        ema_alpha_min=0.05,
        ema_alpha_max=0.85,
        alpha_jitter_std=0.35,
    ).to(device)

    decay_params = [p for n, p in model.named_parameters() if n != "log_alpha_c"]
    no_decay_params = [p for n, p in model.named_parameters() if n == "log_alpha_c"]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.05},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=3e-3,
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
            lr = 3e-4 + 0.5 * (3e-3 - 3e-4) * (1.0 + math.cos(math.pi * progress))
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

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


def _compute_batch_size(grid_h: int, grid_w: int, target_tokens: int = 3600) -> int:
    return max(16, min(16, target_tokens // max(1, grid_h * grid_w)))


def _build_optimizer(
    model: TinyRecursiveModel,
    lr: float = 3e-3,
    weight_decay: float = 0.05,
) -> torch.optim.AdamW:
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def _compute_lr(
    progress: float,
    lr_max: float = 3e-3,
    lr_min: float = 3e-4,
    warmup_frac: float = 0.05,
) -> float:
    p = min(1.0, max(0.0, progress))
    if warmup_frac > 0.0 and p < warmup_frac:
        return lr_min + (lr_max - lr_min) * (p / warmup_frac)
    decay_progress = (p - warmup_frac) / max(1e-12, 1.0 - warmup_frac)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * decay_progress))


def train_model(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    grid_h: int,
    grid_w: int,
    vocab_size: int,
    train_budget_sec: float,
    seed: int = 42,
    max_train_samples: int | None = None,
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
        ema_alpha_min=0.05,
        ema_alpha_max=0.85,
        alpha_jitter_std=0.35,
        bptt_window=3,
    ).to(device)

    optimizer = _build_optimizer(model, lr=3e-3, weight_decay=0.05)

    batch_size = _compute_batch_size(grid_h=grid_h, grid_w=grid_w, target_tokens=3600)
    n_samples = train_x.size(0)
    steps = 0
    epochs = 0
    samples_seen = 0
    last_loss = float("nan")
    last_exact = 0.0
    last_fp_loss = 0.0
    last_halt_loss = 0.0
    seq_len = grid_h * grid_w

    # Multi-hop ring buffer of detached end-of-horizon latent states.
    # Chaining up to max_hops=3 covers recurrent horizons across steps 1..24 while
    # dropping items at max_hops, warmup keeps early training fresh, and gating on
    # observed solving progress (exact_ema > 0) avoids wasting batches before solving begins.
    replay_capacity = 96
    replay_max_per_batch = 6
    replay_warmup_progress = 0.25
    replay_max_hops = 3
    latent_noise_std = 0.05
    fp_weight = 0.20
    fp_unsolved_scale = 0.0
    halt_weight = 0.5
    changed_weight_max = 1.0
    changed_weight_scale = 0.0

    replay_x = torch.empty((replay_capacity, seq_len), dtype=torch.long, device=device)
    replay_y = torch.empty((replay_capacity, seq_len), dtype=torch.long, device=device)
    replay_h = torch.empty((replay_capacity, grid_h, grid_w, model.dim), dtype=torch.float32, device=device)
    replay_hops = torch.zeros(replay_capacity, dtype=torch.long, device=device)
    replay_size = 0
    replay_ptr = 0
    replay_batches = 0
    replay_hop_counts: dict[str, int] = {str(hop): 0 for hop in range(1, replay_max_hops + 1)}
    exact_ema = 0.0
    last_changed_weight_scale = 1.0

    model_params = list(model.parameters())
    ema_params = [p.detach().clone() for p in model_params]
    ema_decay = 0.0

    model.train()
    while time.perf_counter() < deadline:
        if max_train_samples is not None and samples_seen >= max_train_samples:
            break
        perm = torch.randperm(n_samples, generator=batch_gen)
        epochs += 1
        for i in range(0, n_samples, batch_size):
            if time.perf_counter() >= deadline:
                break
            if max_train_samples is not None and samples_seen >= max_train_samples:
                break
            idx = perm[i : i + batch_size]
            if max_train_samples is not None:
                rem = max_train_samples - samples_seen
                if idx.size(0) > rem:
                    idx = idx[:rem]
            bx = train_x[idx].to(device)
            by = train_y[idx].to(device)
            bx, by = prepare_batch(bx, by, grid_h=grid_h, grid_w=grid_w, vocab_size=vocab_size, generator=batch_gen)

            if max_train_samples is not None:
                progress = min(1.0, samples_seen / max(1, max_train_samples))
            else:
                progress = min(1.0, (time.perf_counter() - t_start) / max(1.0, train_budget_sec))
            lr = _compute_lr(progress, lr_max=3e-3, lr_min=3e-4, warmup_frac=0.05)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # Keep CE unweighted (changed_weight_scale=0.0) on top of PR #28 axial convs so
            # fast-propagating grids preserve calibrated logits for exact match and OOD generalization.

            cur_bsz = bx.size(0)
            init_h: torch.Tensor | None = None
            is_replay: torch.Tensor | None = None
            rep_hops: torch.Tensor | None = None
            n_rep = 0

            if exact_ema > 0.0:
                effective_replay_max = min(
                    replay_max_per_batch,
                    max(1, int(math.ceil(replay_max_per_batch * min(1.0, exact_ema / 0.25)))),
                )
            else:
                effective_replay_max = 0

            if (
                effective_replay_max > 0
                and progress >= replay_warmup_progress
                and replay_size >= effective_replay_max
                and cur_bsz >= 8
            ):
                n_rep = min(effective_replay_max, cur_bsz // 2)
                rep_idx = torch.randint(0, replay_size, (n_rep,), generator=batch_gen, device=device)
                bx = bx.clone()
                by = by.clone()
                bx[:n_rep] = replay_x[rep_idx]
                by[:n_rep] = replay_y[rep_idx]

                init_h = model.init_state(cur_bsz, grid_h, grid_w, device).clone()
                init_h[:n_rep] = replay_h[rep_idx]
                is_replay = torch.zeros(cur_bsz, dtype=torch.bool, device=device)
                is_replay[:n_rep] = True
                rep_hops = replay_hops[rep_idx].clone()
                for hop_val in rep_hops.tolist():
                    hop_key = str(int(hop_val))
                    if hop_key in replay_hop_counts:
                        replay_hop_counts[hop_key] += 1
                replay_batches += 1

            optimizer.zero_grad(set_to_none=True)
            loss, batch_meta, final_h = model.compute_loss_and_state(
                bx,
                by,
                grid_h=grid_h,
                grid_w=grid_w,
                init_h=init_h,
                is_replay=is_replay,
                fp_weight=fp_weight,
                fp_unsolved_scale=fp_unsolved_scale,
                halt_weight=halt_weight,
                tail_start_step=3,
                changed_weight_scale=changed_weight_scale,
                changed_weight_max=changed_weight_max,
                latent_noise_std=latent_noise_std,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model_params, 1.0)
            optimizer.step()

            # Push eligible replayed states (hops < replay_max_hops) with hops + 1 alongside
            # fresh end-of-horizon states (hops = 1) so replay chains across steps 1..24.
            push_x_parts: list[torch.Tensor] = []
            push_y_parts: list[torch.Tensor] = []
            push_h_parts: list[torch.Tensor] = []
            push_hops_parts: list[torch.Tensor] = []

            if n_rep > 0 and rep_hops is not None:
                chain_mask = rep_hops < replay_max_hops
                if chain_mask.any():
                    push_x_parts.append(bx[:n_rep][chain_mask])
                    push_y_parts.append(by[:n_rep][chain_mask])
                    push_h_parts.append(final_h[:n_rep][chain_mask].detach())
                    push_hops_parts.append(rep_hops[chain_mask] + 1)

            fresh_x = bx[n_rep:]
            fresh_y = by[n_rep:]
            fresh_h = final_h[n_rep:].detach()
            n_fresh = fresh_x.size(0)
            if n_fresh > 0:
                push_x_parts.append(fresh_x)
                push_y_parts.append(fresh_y)
                push_h_parts.append(fresh_h)
                push_hops_parts.append(torch.ones(n_fresh, dtype=torch.long, device=device))

            if push_x_parts:
                if len(push_x_parts) == 1:
                    push_x = push_x_parts[0]
                    push_y = push_y_parts[0]
                    push_h = push_h_parts[0]
                    push_hops = push_hops_parts[0]
                else:
                    push_x = torch.cat(push_x_parts, dim=0)
                    push_y = torch.cat(push_y_parts, dim=0)
                    push_h = torch.cat(push_h_parts, dim=0)
                    push_hops = torch.cat(push_hops_parts, dim=0)
                n_push = push_x.size(0)
                take = min(n_push, replay_capacity)
                end_ptr = replay_ptr + take
                if end_ptr <= replay_capacity:
                    replay_x[replay_ptr:end_ptr] = push_x[:take]
                    replay_y[replay_ptr:end_ptr] = push_y[:take]
                    replay_h[replay_ptr:end_ptr] = push_h[:take]
                    replay_hops[replay_ptr:end_ptr] = push_hops[:take]
                else:
                    first = replay_capacity - replay_ptr
                    second = take - first
                    replay_x[replay_ptr:] = push_x[:first]
                    replay_y[replay_ptr:] = push_y[:first]
                    replay_h[replay_ptr:] = push_h[:first]
                    replay_hops[replay_ptr:] = push_hops[:first]
                    replay_x[:second] = push_x[first:take]
                    replay_y[:second] = push_y[first:take]
                    replay_h[:second] = push_h[first:take]
                    replay_hops[:second] = push_hops[first:take]
                replay_ptr = (replay_ptr + take) % replay_capacity
                replay_size = min(replay_capacity, replay_size + take)

            steps += 1
            samples_seen += cur_bsz
            ema_decay = min(0.995, (1.0 + steps) / (10.0 + steps))
            with torch.no_grad():
                torch._foreach_lerp_(ema_params, model_params, 1.0 - ema_decay)

            last_loss = float(loss.item())
            last_exact = float(batch_meta["train_exact_batch"])
            exact_ema = 0.9 * exact_ema + 0.1 * last_exact
            last_changed_weight_scale = changed_weight_scale
            last_fp_loss = float(batch_meta["train_fp_loss"])
            last_halt_loss = float(batch_meta["train_halt_loss"])

    if steps > 0:
        with torch.no_grad():
            for p, ema_p in zip(model_params, ema_params):
                p.copy_(ema_p)

    meta = {
        "steps": steps,
        "epochs": epochs,
        "samples_seen": samples_seen,
        "max_train_samples": max_train_samples,
        "dim": model.dim,
        "bptt_window": model.bptt_window,
        "batch_size": batch_size,
        "ema_decay_final": round(ema_decay, 5),
        "final_train_loss": round(last_loss, 4),
        "final_train_exact_batch": round(last_exact, 4),
        "exact_ema_final": round(exact_ema, 4),
        "final_changed_weight_scale": round(last_changed_weight_scale, 4),
        "final_fp_loss": round(last_fp_loss, 5),
        "final_halt_loss": round(last_halt_loss, 4),
        "replay_batches": replay_batches,
        "replay_max_hops": replay_max_hops,
        "replay_hop_counts": replay_hop_counts,
        "latent_noise_std": latent_noise_std,
        "fp_weight": fp_weight,
        "halt_weight": halt_weight,
        "num_train_samples": n_samples,
    }
    return model, meta

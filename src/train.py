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
        n_sup_steps=6,
        grid_h=spec.grid_h,
        grid_w=spec.grid_w,
        box_shape=(2, 3) if spec.name == "sudoku6" else None,
        ema_alpha_min=0.3,
        ema_alpha_max=0.7,
        ema_alpha_eval=0.5,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-3,
        weight_decay=0.05,
        betas=(0.9, 0.95),
    )

    batch_size = 32
    n_samples = train_x.size(0)
    steps = 0
    epochs = 0
    aug_total_sec = 0.0
    last_loss = float("nan")
    last_exact = 0.0
    last_fp_loss = 0.0
    last_halt_loss = 0.0

    # Lightweight fresh ring buffer of detached end-of-horizon latent states.
    # Small capacity keeps replayed states on-policy (1-2 optimizer steps old)
    # and warmup ensures early training sees 100% fresh puzzles before stabilizing
    # post-horizon steps 7..12 without unrolling long backward graphs.
    replay_capacity = 64
    replay_max_per_batch = 4
    replay_warmup_progress = 0.45
    fp_weight = 0.20
    fp_unsolved_scale = 0.0
    halt_weight = 0.5

    replay_x = torch.empty((replay_capacity, spec.seq_len), dtype=torch.long, device=device)
    replay_y = torch.empty((replay_capacity, spec.seq_len), dtype=torch.long, device=device)
    replay_h = torch.empty((replay_capacity, spec.seq_len, model.dim), dtype=torch.float32, device=device)
    replay_size = 0
    replay_ptr = 0
    replay_batches = 0

    ema_decay = 0.85
    ema_start_progress = 0.88
    ema_params: list[torch.Tensor] | None = None
    ema_updates = 0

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

            cur_bsz = bx.size(0)
            init_h: torch.Tensor | None = None
            is_replay: torch.Tensor | None = None
            n_rep = 0

            if progress >= replay_warmup_progress and replay_size >= replay_max_per_batch and cur_bsz >= 8:
                n_rep = min(replay_max_per_batch, cur_bsz // 4)
                rep_idx = torch.randint(0, replay_size, (n_rep,), generator=aug_gen, device=device)
                bx = bx.clone()
                by = by.clone()
                bx[:n_rep] = replay_x[rep_idx]
                by[:n_rep] = replay_y[rep_idx]

                init_h = model.init_state(cur_bsz, device).clone()
                init_h[:n_rep] = replay_h[rep_idx]
                is_replay = torch.zeros(cur_bsz, dtype=torch.bool, device=device)
                is_replay[:n_rep] = True
                replay_batches += 1

            optimizer.zero_grad(set_to_none=True)
            loss, batch_meta, final_h = model.compute_loss_and_state(
                bx,
                by,
                init_h=init_h,
                is_replay=is_replay,
                fp_weight=fp_weight,
                fp_unsolved_scale=fp_unsolved_scale,
                halt_weight=halt_weight,
                tail_start_step=3,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if progress >= ema_start_progress:
                with torch.no_grad():
                    if ema_params is None:
                        ema_params = [p.detach().clone() for p in model.parameters()]
                    else:
                        one_minus = 1.0 - ema_decay
                        for ep, p in zip(ema_params, model.parameters()):
                            ep.mul_(ema_decay).add_(p.detach(), alpha=one_minus)
                    ema_updates += 1

            # Push fresh (non-replayed) end-of-horizon states into the ring buffer
            # so replayed items train steps 7..12 without accumulating stale multi-hop drift.
            fresh_x = bx[n_rep:]
            fresh_y = by[n_rep:]
            fresh_h = final_h[n_rep:].detach()
            n_fresh = fresh_x.size(0)
            if n_fresh > 0:
                take = min(n_fresh, replay_capacity)
                end_ptr = replay_ptr + take
                if end_ptr <= replay_capacity:
                    replay_x[replay_ptr:end_ptr] = fresh_x[:take]
                    replay_y[replay_ptr:end_ptr] = fresh_y[:take]
                    replay_h[replay_ptr:end_ptr] = fresh_h[:take]
                else:
                    first = replay_capacity - replay_ptr
                    second = take - first
                    replay_x[replay_ptr:] = fresh_x[:first]
                    replay_y[replay_ptr:] = fresh_y[:first]
                    replay_h[replay_ptr:] = fresh_h[:first]
                    replay_x[:second] = fresh_x[first:take]
                    replay_y[:second] = fresh_y[first:take]
                    replay_h[:second] = fresh_h[first:take]
                replay_ptr = (replay_ptr + take) % replay_capacity
                replay_size = min(replay_capacity, replay_size + take)

            steps += 1
            last_loss = float(loss.item())
            last_exact = float(batch_meta["train_exact_batch"])
            last_fp_loss = float(batch_meta["train_fp_loss"])
            last_halt_loss = float(batch_meta["train_halt_loss"])

    if ema_params is not None:
        with torch.no_grad():
            for p, ep in zip(model.parameters(), ema_params):
                p.copy_(ep)

    meta = {
        "steps": steps,
        "epochs": epochs,
        "data_gen_sec": round(data_gen_sec, 2),
        "aug_total_sec": round(aug_total_sec, 4),
        "aug_ms_per_batch": round((aug_total_sec * 1000.0) / max(1, steps), 4),
        "augmentation": AUGMENTATION_MODES.get(spec.name, "none"),
        "final_train_loss": round(last_loss, 4),
        "final_train_exact_batch": round(last_exact, 4),
        "final_fp_loss": round(last_fp_loss, 5),
        "final_halt_loss": round(last_halt_loss, 4),
        "replay_batches": replay_batches,
        "ema_updates": ema_updates,
        "fp_weight": fp_weight,
        "halt_weight": halt_weight,
        "num_train_samples": n_samples,
    }
    return model, meta

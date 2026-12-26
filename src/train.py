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


def _compute_replay_probs(
    ema_loss: torch.Tensor,
    visit_counts: torch.Tensor,
    unsolved_mask: torch.Tensor,
    hard_mix: float,
    temperature: float = 1.0,
    unsolved_boost: float = 0.25,
) -> tuple[torch.Tensor, float]:
    """Compute blended uniform + temperature-weighted hard-example sampling probabilities."""
    n_samples = ema_loss.numel()
    uniform_prob = 1.0 / n_samples
    hard_mix = max(0.0, min(0.5, float(hard_mix)))

    visited_mask = visit_counts > 0
    if hard_mix <= 0.0 or not visited_mask.any():
        probs = torch.full((n_samples,), uniform_prob, dtype=torch.float32)
        entropy = math.log(n_samples)
        return probs, entropy

    median_loss = ema_loss[visited_mask].median()
    effective_loss = torch.where(visited_mask, ema_loss, median_loss)
    scores = effective_loss + (unsolved_boost * median_loss) * unsolved_mask.to(torch.float32)

    mean_score = scores.mean()
    std_score = scores.std(unbiased=False)
    if torch.isfinite(std_score) and std_score > 1e-6:
        norm_scores = ((scores - mean_score) / std_score).clamp(-3.0, 5.0)
        hard_probs = torch.softmax(norm_scores / max(1e-3, temperature), dim=0)
    else:
        hard_probs = torch.full((n_samples,), uniform_prob, dtype=torch.float32)

    probs = (1.0 - hard_mix) * uniform_prob + hard_mix * hard_probs
    entropy = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
    return probs, entropy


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

    sample_gen = torch.Generator(device="cpu")
    sample_gen.manual_seed(seed * 20011 + 131)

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
    cur_batch_size = min(batch_size, n_samples)

    # Online hard-example replay state (CPU tensors of size n_samples)
    ema_loss = torch.zeros(n_samples, dtype=torch.float32)
    visit_counts = torch.zeros(n_samples, dtype=torch.long)
    unsolved_mask = torch.ones(n_samples, dtype=torch.bool)

    ema_decay = 0.7
    warmup_frac = 0.25
    ramp_frac = 0.25  # Smoothly ramps hard_mix from 0.0 at 25% to 0.5 at 50%
    max_hard_mix = 0.5
    replay_temperature = 1.0
    unsolved_boost = 0.25
    prob_refresh_interval = 4

    steps = 0
    total_examples_seen = 0
    replay_active_steps = 0
    weight_entropy_sum = 0.0
    sampler_total_sec = 0.0
    aug_total_sec = 0.0
    last_loss = float("nan")
    last_exact = 0.0

    perm = torch.randperm(n_samples, generator=sample_gen)
    perm_pos = 0
    cached_probs: torch.Tensor | None = None
    cached_entropy = math.log(max(1, n_samples))

    t_train_start = time.perf_counter()
    train_span_sec = max(1.0, deadline - t_train_start)

    model.train()
    while time.perf_counter() < deadline:
        now = time.perf_counter()
        progress = min(1.0, (now - t_start) / max(1.0, train_budget_sec))
        train_progress = min(1.0, (now - t_train_start) / train_span_sec)

        t_samp0 = time.perf_counter()
        if train_progress < warmup_frac or steps == 0:
            if perm_pos >= n_samples:
                perm = torch.randperm(n_samples, generator=sample_gen)
                perm_pos = 0
            idx = perm[perm_pos : perm_pos + cur_batch_size]
            perm_pos += idx.size(0)
        else:
            if cached_probs is None or (replay_active_steps % prob_refresh_interval == 0):
                ramp_ratio = min(1.0, (train_progress - warmup_frac) / max(1e-6, ramp_frac))
                hard_mix = max_hard_mix * ramp_ratio
                cached_probs, cached_entropy = _compute_replay_probs(
                    ema_loss=ema_loss,
                    visit_counts=visit_counts,
                    unsolved_mask=unsolved_mask,
                    hard_mix=hard_mix,
                    temperature=replay_temperature,
                    unsolved_boost=unsolved_boost,
                )
            idx = torch.multinomial(
                cached_probs,
                num_samples=cur_batch_size,
                replacement=True,
                generator=sample_gen,
            )
            replay_active_steps += 1
            weight_entropy_sum += cached_entropy
        sampler_total_sec += time.perf_counter() - t_samp0

        bx = train_x[idx].to(device)
        by = train_y[idx].to(device)

        t_aug0 = time.perf_counter()
        bx, by = augment_batch(bx, by, spec=spec, generator=aug_gen)
        aug_total_sec += time.perf_counter() - t_aug0

        # Simple cosine decay based on elapsed time ratio
        lr = 3e-4 + 0.5 * (3e-3 - 3e-4) * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss, batch_meta = model.compute_loss(bx, by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        t_upd0 = time.perf_counter()
        sample_losses = batch_meta["per_sample_loss"].to(device="cpu", dtype=torch.float32)
        exact_ok = batch_meta["exact_ok"].to(device="cpu", dtype=torch.bool)
        first_visit = visit_counts[idx] == 0
        ema_loss[idx] = torch.where(
            first_visit,
            sample_losses,
            ema_decay * ema_loss[idx] + (1.0 - ema_decay) * sample_losses,
        )
        visit_counts.index_add_(0, idx, torch.ones_like(idx))
        unsolved_mask[idx] = ~exact_ok
        sampler_total_sec += time.perf_counter() - t_upd0

        steps += 1
        total_examples_seen += idx.size(0)
        last_loss = float(loss.item())
        last_exact = float(batch_meta["train_exact_batch"])

    epochs = (total_examples_seen + n_samples - 1) // n_samples if total_examples_seen > 0 else 0
    mean_weight_entropy = (
        weight_entropy_sum / replay_active_steps
        if replay_active_steps > 0
        else math.log(max(1, n_samples))
    )
    unseen_pool_fraction = float((visit_counts == 0).float().mean().item())

    meta = {
        "steps": steps,
        "epochs": epochs,
        "data_gen_sec": round(data_gen_sec, 2),
        "aug_total_sec": round(aug_total_sec, 4),
        "aug_ms_per_batch": round((aug_total_sec * 1000.0) / max(1, steps), 4),
        "augmentation": AUGMENTATION_MODES.get(spec.name, "none"),
        "replay_active_steps": replay_active_steps,
        "mean_sample_weight_entropy": round(mean_weight_entropy, 4),
        "sampler_ms_per_batch": round((sampler_total_sec * 1000.0) / max(1, steps), 4),
        "unseen_pool_fraction": round(unseen_pool_fraction, 4),
        "final_train_loss": round(last_loss, 4),
        "final_train_exact_batch": round(last_exact, 4),
        "num_train_samples": n_samples,
    }
    return model, meta

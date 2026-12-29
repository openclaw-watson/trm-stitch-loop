"""Resolution-invariant CPU inference wrapper for Benchmark v2 (EDITABLE BY STITCH LOOP).

Supports zero-shot evaluation on arbitrary (grid_h, grid_w), including larger OOD grids.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from src.model import TinyRecursiveModel

TARGET_ACTIVE_ELEMENTS = 1_048_576
MIN_ACTIVE_SLOTS = 16
MAX_ACTIVE_SLOTS = 256


def compute_active_slot_cap(
    grid_h: int,
    grid_w: int,
    dim: int,
    target_elements: int = TARGET_ACTIVE_ELEMENTS,
) -> int:
    """Compute cache-friendly active slot cap bounded to [16, 256] from grid area and model width."""
    elements_per_item = max(1, grid_h * grid_w * dim)
    return max(MIN_ACTIVE_SLOTS, min(MAX_ACTIVE_SLOTS, target_elements // elements_per_item))


@torch.no_grad()
def predict_batch(
    model: TinyRecursiveModel,
    x: torch.Tensor,
    grid_h: int,
    grid_w: int,
    batch_size: int | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if batch_size is not None and batch_size < 1:
        raise ValueError(f"Expected batch_size >= 1, got {batch_size}")

    # Allow 36 steps on compact grids (<= 100 cells) for slow-channel convergence,
    # while capping larger grids (> 100 cells) at 24 steps to guard against OOD late-step drift.
    max_steps = 36 if grid_h * grid_w <= 100 else 24
    min_steps = 3
    patience = 2
    conf_threshold = 0.70
    fallback_patience = 6
    track_peak_conf = True

    n_total = x.size(0)
    device = x.device
    seq_len = grid_h * grid_w

    if n_total == 0:
        meta = {
            "mean_exit_steps": 0.0,
            "patience": patience,
            "stability_patience": patience,
            "fallback_patience": fallback_patience,
            "conf_threshold": conf_threshold,
            "track_peak_conf": track_peak_conf,
            "min_steps": min_steps,
            "max_steps": max_steps,
            "early_halt_rate": 0.0,
            "halt_head_trigger_rate": 0.0,
            "conf_trigger_rate": 0.0,
            "peak_restore_rate": 0.0,
        }
        return torch.empty_like(x), meta

    slot_cap = (
        compute_active_slot_cap(grid_h=grid_h, grid_w=grid_w, dim=model.dim)
        if batch_size is None
        else batch_size
    )
    n_active = min(n_total, slot_cap)

    final_preds = torch.zeros_like(x)
    exit_steps = torch.full((n_total,), max_steps, dtype=torch.long, device=device)

    x_emb = model.token_emb(x[:n_active].view(n_active, grid_h, grid_w))
    h = model.init_state(n_active, grid_h, grid_w, device).clone()
    prev_preds = torch.zeros((n_active, seq_len), dtype=x.dtype, device=device)
    stable_count = torch.zeros(n_active, dtype=torch.long, device=device)
    steps_taken = torch.zeros(n_active, dtype=torch.long, device=device)
    slot_global_idx = torch.arange(n_active, dtype=torch.long, device=device)

    best_score = torch.full((n_active,), -1.0, dtype=x_emb.dtype, device=device)
    best_preds = torch.zeros((n_active, seq_len), dtype=x.dtype, device=device)
    best_step = torch.zeros(n_active, dtype=torch.long, device=device)

    next_idx = n_active
    early_halt_total = 0
    halt_head_total = 0
    conf_total = 0
    peak_restore_total = 0

    while slot_global_idx.numel() > 0:
        cur_active = slot_global_idx.size(0)
        h, logits, _halt_logit = model.forward_step(x_emb, h)
        flat_logits = logits.reshape(cur_active, seq_len, model.vocab_size)
        preds = flat_logits.argmax(dim=-1)

        steps_taken += 1
        same = (preds == prev_preds).all(dim=1) & (steps_taken > 1)
        stable_count = torch.where(same, stable_count + 1, torch.zeros_like(stable_count))
        prev_preds = preds

        eligible_mask = steps_taken >= min_steps
        eligible_all = bool(eligible_mask.all().item())
        eligible_any = eligible_all or bool(eligible_mask.any().item())

        active_max_p: torch.Tensor | None = None
        eligible_slots: torch.Tensor | None = None
        if track_peak_conf and eligible_any:
            if eligible_all:
                active_max_p = F.softmax(flat_logits, dim=-1).max(dim=-1).values
                mean_conf = active_max_p.mean(dim=-1)
                improved = mean_conf >= best_score
                if improved.any():
                    best_score[improved] = mean_conf[improved]
                    best_preds[improved] = preds[improved]
                    best_step[improved] = steps_taken[improved]
            else:
                eligible_slots = torch.nonzero(eligible_mask, as_tuple=False).squeeze(1)
                active_max_p = F.softmax(flat_logits[eligible_slots], dim=-1).max(dim=-1).values
                mean_conf = active_max_p.mean(dim=-1)
                improved = mean_conf >= best_score[eligible_slots]
                if improved.any():
                    imp_slots = eligible_slots[improved]
                    best_score[imp_slots] = mean_conf[improved]
                    best_preds[imp_slots] = preds[imp_slots]
                    best_step[imp_slots] = steps_taken[imp_slots]

        early_halted = torch.zeros(cur_active, dtype=torch.bool, device=device)
        if eligible_any:
            can_early_halt = eligible_mask & (steps_taken < max_steps)
            if can_early_halt.any():
                is_stable = can_early_halt & (stable_count >= patience)
                fallback_gate = can_early_halt & (stable_count >= fallback_patience)

                if is_stable.any() or fallback_gate.any():
                    conf_gate = torch.zeros(cur_active, dtype=torch.bool, device=device)
                    if is_stable.any():
                        assert active_max_p is not None
                        if eligible_all:
                            min_cell_conf = active_max_p[is_stable].min(dim=-1).values
                        else:
                            assert eligible_slots is not None
                            is_stable_in_elig = is_stable[eligible_slots]
                            min_cell_conf = active_max_p[is_stable_in_elig].min(dim=-1).values
                        conf_gate[is_stable] = min_cell_conf >= conf_threshold

                    confident_halt = is_stable & conf_gate
                    early_halted = confident_halt | fallback_gate

                    if early_halted.any():
                        halted_global = slot_global_idx[early_halted]
                        halted_preds = preds[early_halted]
                        if track_peak_conf:
                            fallback_only = fallback_gate[early_halted] & (~confident_halt[early_halted])
                            halted_best_step = best_step[early_halted]
                            use_peak = fallback_only & (halted_best_step > 0)
                            if use_peak.any():
                                halted_preds = halted_preds.clone()
                                halted_preds[use_peak] = best_preds[early_halted][use_peak]
                                restored = use_peak & (halted_best_step < steps_taken[early_halted])
                                peak_restore_total += int(restored.sum().item())

                        final_preds[halted_global] = halted_preds
                        exit_steps[halted_global] = steps_taken[early_halted]

                        early_halt_total += int(early_halted.sum().item())
                        conf_total += int((early_halted & conf_gate).sum().item())

        timed_out = steps_taken >= max_steps
        if timed_out.any():
            timeout_global = slot_global_idx[timed_out]
            if track_peak_conf:
                timeout_best_step = best_step[timed_out]
                has_best = timeout_best_step > 0
                timeout_preds = preds[timed_out]
                if has_best.any():
                    timeout_preds = timeout_preds.clone()
                    timeout_preds[has_best] = best_preds[timed_out][has_best]
                    peak_restore_total += int((has_best & (timeout_best_step < max_steps)).sum().item())
                final_preds[timeout_global] = timeout_preds
            else:
                final_preds[timeout_global] = preds[timed_out]
            exit_steps[timeout_global] = steps_taken[timed_out]

        finished = early_halted | timed_out
        if finished.any():
            finished_slots = torch.nonzero(finished, as_tuple=False).squeeze(1)
            n_finished = int(finished_slots.numel())
            n_refill = min(n_finished, n_total - next_idx)

            if n_refill > 0:
                refill_slots = finished_slots[:n_refill]
                new_x = x[next_idx : next_idx + n_refill].view(n_refill, grid_h, grid_w)
                x_emb[refill_slots] = model.token_emb(new_x)
                h[refill_slots] = model.init_state(n_refill, grid_h, grid_w, device)
                prev_preds[refill_slots] = 0
                stable_count[refill_slots] = 0
                steps_taken[refill_slots] = 0
                slot_global_idx[refill_slots] = torch.arange(
                    next_idx, next_idx + n_refill, dtype=torch.long, device=device
                )
                best_score[refill_slots] = -1.0
                best_step[refill_slots] = 0
                next_idx += n_refill

            if n_refill < n_finished:
                keep = ~finished
                if n_refill > 0:
                    keep[finished_slots[:n_refill]] = True
                if not keep.any():
                    break
                x_emb = x_emb[keep]
                h = h[keep]
                prev_preds = prev_preds[keep]
                stable_count = stable_count[keep]
                steps_taken = steps_taken[keep]
                slot_global_idx = slot_global_idx[keep]
                best_score = best_score[keep]
                best_preds = best_preds[keep]
                best_step = best_step[keep]

    meta = {
        "mean_exit_steps": round(exit_steps.float().mean().item(), 2),
        "patience": patience,
        "stability_patience": patience,
        "fallback_patience": fallback_patience,
        "conf_threshold": conf_threshold,
        "track_peak_conf": track_peak_conf,
        "min_steps": min_steps,
        "max_steps": max_steps,
        "early_halt_rate": round(early_halt_total / n_total, 4),
        "halt_head_trigger_rate": round(halt_head_total / n_total, 4),
        "conf_trigger_rate": round(conf_total / n_total, 4),
        "peak_restore_rate": round(peak_restore_total / n_total, 4),
    }
    return final_preds, meta

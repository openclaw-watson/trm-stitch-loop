"""Smoke tests for Benchmark v2 generators, domain-agnostic AST guardrail, and OOD resolution invariance."""

from __future__ import annotations

import pytest
from eval.benchmark import MAX_PARAMS, compute_eval_integrity_hash, verify_domain_agnostic_src
from eval.tasks import TASK_SPECS, _sudoku9_count_solutions, generate_dataset


def test_domain_agnostic_src_guardrail() -> None:
    violations = verify_domain_agnostic_src()
    assert violations == [], f"Domain-agnostic violations found: {violations}"


def test_generators_deterministic_and_valid() -> None:
    for name, spec in TASK_SPECS.items():
        x1, y1 = generate_dataset(name, count=5, seed=101, mode="eval")
        x2, y2 = generate_dataset(name, count=5, seed=101, mode="eval")
        assert x1 == x2 and y1 == y2
        for x, y in zip(x1, y1):
            assert len(x) == spec.eval_seq_len
            assert len(y) == spec.eval_seq_len
            assert all(0 <= v < spec.vocab_size for v in x)
            assert all(0 <= v < spec.vocab_size for v in y)
        if name == "sudoku9":
            assert _sudoku9_count_solutions(x1[0].copy(), limit=2) == 1
        if name == "maze_ood":
            tx, ty = generate_dataset(name, count=3, seed=102, mode="train")
            assert len(tx[0]) == spec.train_seq_len == 81
            assert len(x1[0]) == spec.eval_seq_len == 225


def test_eval_integrity_hash_stable() -> None:
    h1 = compute_eval_integrity_hash()
    h2 = compute_eval_integrity_hash()
    assert len(h1) == 64 and h1 == h2


def test_model_ood_resolution_invariance_smoke() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    model = TinyRecursiveModel(vocab_size=12)
    params = sum(p.numel() for p in model.parameters())
    assert params <= MAX_PARAMS, f"Model exceeded MAX_PARAMS: {params}"

    # Train forward/backward on 9x9
    x_train = torch.randint(0, 12, (4, 81))
    y_train = torch.randint(0, 12, (4, 81))
    loss, meta = model.compute_loss(x_train, y_train, grid_h=9, grid_w=9)
    assert torch.isfinite(loss)
    loss.backward()
    assert "train_exact_batch" in meta

    # Zero-shot OOD predict on 15x15 with the EXACT SAME model weights
    model.eval()
    x_ood = torch.randint(0, 12, (3, 225))
    preds, exits = model.predict(x_ood, grid_h=15, grid_w=15, max_steps=4, min_steps=2)
    assert preds.shape == (3, 225)
    assert exits.shape == (3,)


def _reference_predict(
    model,
    x,
    grid_h: int,
    grid_w: int,
    max_steps: int = 12,
    min_steps: int = 3,
    patience: int | None = None,
    halt_threshold: float | None = None,
    stability_patience: int = 2,
    conf_threshold: float | None = None,
):
    """Unoptimized reference rollout using out-of-place residuals, EMA, and per-step heads."""
    import torch
    import torch.nn.functional as F

    effective_patience = stability_patience if patience is None else patience
    bsz = x.size(0)
    device = x.device
    final_preds = torch.zeros_like(x)
    exit_steps = torch.full((bsz,), max_steps, dtype=torch.long, device=device)

    if bsz == 0:
        return final_preds, exit_steps, {
            "early_halt_count": 0.0,
            "halt_head_trigger_count": 0.0,
            "conf_trigger_count": 0.0,
        }

    with torch.no_grad():
        x_emb = model.token_emb(x.view(bsz, grid_h, grid_w))
        h = model.init_state(bsz, grid_h, grid_w, device)
        active_idx = torch.arange(bsz, device=device)
        prev_preds = None
        stable_count = torch.zeros(bsz, dtype=torch.long, device=device)
        early_halt_count = 0
        halt_head_trigger_count = 0
        conf_trigger_count = 0
        preds = final_preds

        for step in range(1, max_steps + 1):
            alpha = model._sample_alpha(x_emb)
            y = x_emb + h
            for block in model.net.blocks:
                bh = block.norm_spatial(y)
                h_dw = block.dwconv(bh.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
                h_row = block.row_proj(bh.mean(dim=2, keepdim=True))
                h_col = block.col_proj(bh.mean(dim=1, keepdim=True))
                y = y + h_dw + h_row + h_col
                y = y + block.channel_mlp(block.norm_channel(y))
            h_cand = model.net.final_norm(y)
            h = ((1.0 - alpha) * h + alpha * h_cand).detach()

            logits = model.out_head(model._slow_channels(h))
            halt_logit = model.halt_head(h.mean(dim=(1, 2))).squeeze(-1)
            flat_logits = logits.reshape(active_idx.size(0), grid_h * grid_w, model.vocab_size)
            preds = flat_logits.argmax(dim=-1)

            if prev_preds is not None:
                same = (preds == prev_preds).all(dim=1)
                stable_count = torch.where(same, stable_count + 1, torch.zeros_like(stable_count))
            prev_preds = preds

            if step >= min_steps and step < max_steps:
                if effective_patience > 0:
                    is_stable = stable_count >= effective_patience
                else:
                    is_stable = torch.ones(active_idx.size(0), dtype=torch.bool, device=device)

                if is_stable.any():
                    use_gate = (halt_threshold is not None) or (conf_threshold is not None)
                    if use_gate:
                        if halt_threshold is not None:
                            halt_gate = torch.sigmoid(halt_logit) >= halt_threshold
                        else:
                            halt_gate = torch.zeros(active_idx.size(0), dtype=torch.bool, device=device)
                        if conf_threshold is not None:
                            probs = F.softmax(flat_logits, dim=-1)
                            min_cell_conf = probs.max(dim=-1).values.min(dim=-1).values
                            conf_gate = min_cell_conf >= conf_threshold
                        else:
                            conf_gate = torch.zeros(active_idx.size(0), dtype=torch.bool, device=device)
                        newly_halted = is_stable & (halt_gate | conf_gate)
                    else:
                        halt_gate = torch.zeros(active_idx.size(0), dtype=torch.bool, device=device)
                        conf_gate = torch.zeros(active_idx.size(0), dtype=torch.bool, device=device)
                        newly_halted = is_stable

                    if newly_halted.any():
                        halted_global = active_idx[newly_halted]
                        final_preds[halted_global] = preds[newly_halted]
                        exit_steps[halted_global] = step
                        early_halt_count += int(newly_halted.sum().item())
                        halt_head_trigger_count += int((newly_halted & halt_gate).sum().item())
                        conf_trigger_count += int((newly_halted & conf_gate).sum().item())

                        keep = ~newly_halted
                        if not keep.any():
                            active_idx = active_idx[keep]
                            break
                        active_idx = active_idx[keep]
                        x_emb = x_emb[keep]
                        h = h[keep]
                        prev_preds = prev_preds[keep]
                        stable_count = stable_count[keep]

        if active_idx.numel() > 0:
            final_preds[active_idx] = preds

    stats = {
        "early_halt_count": float(early_halt_count),
        "halt_head_trigger_count": float(halt_head_trigger_count),
        "conf_trigger_count": float(conf_trigger_count),
    }
    return final_preds, exit_steps, stats


def test_predict_and_predict_batch_bit_identical_regressions() -> None:
    torch = pytest.importorskip("torch")
    from src.infer import predict_batch
    from src.model import TinyRecursiveModel

    torch.manual_seed(1234)
    model = TinyRecursiveModel(vocab_size=10, dim=64, depth=2)
    x = torch.randint(0, 10, (12, 36))

    cases = [
        # Default settings
        dict(max_steps=12, min_steps=3, patience=2, stability_patience=2, halt_threshold=None, conf_threshold=None),
        # Pre-check steps skipped (steps 1..3 skip out_head)
        dict(max_steps=10, min_steps=6, patience=None, stability_patience=2, halt_threshold=None, conf_threshold=None),
        # stability_patience=0 (ungated and gated)
        dict(max_steps=8, min_steps=4, patience=None, stability_patience=0, halt_threshold=None, conf_threshold=None),
        dict(max_steps=8, min_steps=4, patience=None, stability_patience=0, halt_threshold=0.5, conf_threshold=0.15),
        # min_steps >= max_steps (equal and greater)
        dict(max_steps=4, min_steps=4, patience=2, stability_patience=2, halt_threshold=None, conf_threshold=None),
        dict(max_steps=4, min_steps=6, patience=2, stability_patience=2, halt_threshold=0.5, conf_threshold=0.2),
        # Gated halting with stability patience
        dict(max_steps=10, min_steps=3, patience=None, stability_patience=1, halt_threshold=0.45, conf_threshold=0.12),
    ]

    model.eval()
    for kwargs in cases:
        ref_preds, ref_exits, ref_stats = _reference_predict(model, x, grid_h=6, grid_w=6, **kwargs)
        opt_preds, opt_exits, opt_stats = model.predict(x, grid_h=6, grid_w=6, return_stats=True, **kwargs)
        assert torch.equal(opt_preds, ref_preds), f"Predictions diverged for {kwargs}"
        assert torch.equal(opt_exits, ref_exits), f"Exit steps diverged for {kwargs}"
        assert opt_stats == ref_stats, f"Halt stats diverged for {kwargs}: {opt_stats} != {ref_stats}"

    # Training mode (seeded so _sample_alpha jitter draws match identically)
    model.train()
    torch.manual_seed(99)
    ref_preds_tr, ref_exits_tr, ref_stats_tr = _reference_predict(
        model, x, grid_h=6, grid_w=6, max_steps=8, min_steps=5, stability_patience=2, halt_threshold=0.5
    )
    torch.manual_seed(99)
    opt_preds_tr, opt_exits_tr, opt_stats_tr = model.predict(
        x, grid_h=6, grid_w=6, max_steps=8, min_steps=5, stability_patience=2, halt_threshold=0.5, return_stats=True
    )
    assert torch.equal(opt_preds_tr, ref_preds_tr)
    assert torch.equal(opt_exits_tr, ref_exits_tr)
    assert opt_stats_tr == ref_stats_tr

    # predict_batch (multi-batch and 15x15 OOD grid)
    model.eval()
    for gh, gw, n_items, bs in [(6, 6, 12, 5), (15, 15, 6, 4)]:
        xb = torch.randint(0, 10, (n_items, gh * gw))
        max_steps = max(12, min(24, gh + gw))
        ref_preds_b, ref_exits_b, ref_stats_b = _reference_predict(
            model, xb, grid_h=gh, grid_w=gw, max_steps=max_steps, min_steps=3, patience=2
        )
        opt_preds_b, meta_b = predict_batch(model, xb, grid_h=gh, grid_w=gw, batch_size=bs)
        assert torch.equal(opt_preds_b, ref_preds_b)
        assert meta_b["mean_exit_steps"] == round(ref_exits_b.float().mean().item(), 2)
        assert meta_b["early_halt_rate"] == round(ref_stats_b["early_halt_count"] / n_items, 4)
        assert meta_b["halt_head_trigger_rate"] == round(ref_stats_b["halt_head_trigger_count"] / n_items, 4)
        assert meta_b["conf_trigger_rate"] == round(ref_stats_b["conf_trigger_count"] / n_items, 4)


def test_predict_skips_precheck_heads() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(7)
    model = TinyRecursiveModel(vocab_size=8, dim=32, depth=1)
    model.eval()
    x = torch.randint(0, 8, (4, 16))

    out_calls = 0
    halt_calls = 0

    def _count_out(_m, _inp, _out) -> None:
        nonlocal out_calls
        out_calls += 1

    def _count_halt(_m, _inp, _out) -> None:
        nonlocal halt_calls
        halt_calls += 1

    h1 = model.out_head.register_forward_hook(_count_out)
    h2 = model.halt_head.register_forward_hook(_count_halt)
    try:
        # min_steps >= max_steps: out_head should run only on final step, halt_head never
        model.predict(x, grid_h=4, grid_w=4, max_steps=5, min_steps=5, patience=2)
        assert out_calls == 1
        assert halt_calls == 0

        # min_steps=6, max_steps=8, stability_patience=2: steps 1..3 skip out_head (at most 5 calls), halt_head never
        out_calls = 0
        halt_calls = 0
        model.predict(x, grid_h=4, grid_w=4, max_steps=8, min_steps=6, stability_patience=2)
        assert 1 <= out_calls <= 5
        assert halt_calls == 0
    finally:
        h1.remove()
        h2.remove()


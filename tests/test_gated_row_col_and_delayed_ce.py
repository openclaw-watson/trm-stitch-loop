"""Unit tests for 4D gated row/col projections, delayed fresh CE, label smoothing, and uniform 36-step inference."""

from __future__ import annotations

import pytest


def test_row_col_gates_zero_init_shape_param_counts_and_weight_decay() -> None:
    """row_gate and col_gate are 4D zero-init, placed in weight_decay group, and add +384 params at dim=96, depth=2."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel
    from src.train import _build_optimizer

    expected_counts = {5: 143_382, 10: 144_107, 12: 144_397}
    for vocab_size, expected_params in expected_counts.items():
        model = TinyRecursiveModel(vocab_size=vocab_size, dim=96, depth=2)
        param_count = sum(p.numel() for p in model.parameters())
        assert param_count == expected_params, f"vocab={vocab_size}: expected {expected_params}, got {param_count}"
        assert param_count < 150_000

    model = TinyRecursiveModel(vocab_size=5, dim=96, depth=2)
    optimizer = _build_optimizer(model, lr=3e-3, weight_decay=0.05)
    decay_ids = {id(p) for p in optimizer.param_groups[0]["params"]}

    for block in model.net.blocks:
        assert block.row_gate.shape == (1, 1, 1, 96)
        assert block.col_gate.shape == (1, 1, 1, 96)
        assert torch.all(block.row_gate == 0.0)
        assert torch.all(block.col_gate == 0.0)
        assert id(block.row_gate) in decay_ids
        assert id(block.col_gate) in decay_ids
        assert id(block.row_proj.weight) in decay_ids
        assert id(block.col_proj.weight) in decay_ids


def test_row_col_gate_and_projection_gradient_flow() -> None:
    """row_gate and col_gate receive nonzero grads at step 0; row_proj and col_proj receive nonzero grads at step 1."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel
    from src.train import _build_optimizer

    torch.manual_seed(42)
    model = TinyRecursiveModel(vocab_size=8, dim=32, depth=2, n_sup_steps=2, alpha_jitter_std=0.0)
    optimizer = _build_optimizer(model, lr=3e-3, weight_decay=0.05)

    x = torch.randint(0, 8, (4, 64))
    y = torch.randint(0, 8, (4, 64))

    # Step 0: gates == 0 -> gates get finite nonzero grads and open after optimizer step
    optimizer.zero_grad(set_to_none=True)
    loss0, _ = model.compute_loss(x, y, grid_h=8, grid_w=8)
    assert torch.isfinite(loss0)
    loss0.backward()
    for block in model.net.blocks:
        assert block.row_gate.grad is not None
        assert block.col_gate.grad is not None
        assert torch.isfinite(block.row_gate.grad).all()
        assert torch.isfinite(block.col_gate.grad).all()
        assert block.row_gate.grad.abs().sum().item() > 0.0
        assert block.col_gate.grad.abs().sum().item() > 0.0
    optimizer.step()

    # Step 1: gates are now nonzero -> row_proj and col_proj weights get finite nonzero grads
    optimizer.zero_grad(set_to_none=True)
    loss1, _ = model.compute_loss(x, y, grid_h=8, grid_w=8)
    assert torch.isfinite(loss1)
    loss1.backward()
    for block in model.net.blocks:
        assert block.row_gate.abs().sum().item() > 0.0
        assert block.col_gate.abs().sum().item() > 0.0
        assert block.row_proj.weight.grad is not None
        assert block.col_proj.weight.grad is not None
        assert torch.isfinite(block.row_proj.weight.grad).all()
        assert torch.isfinite(block.col_proj.weight.grad).all()
        assert block.row_proj.weight.grad.abs().sum().item() > 0.0
        assert block.col_proj.weight.grad.abs().sum().item() > 0.0


def test_post_burnin_fresh_ce_masking_vs_replay_ce() -> None:
    """Fresh items skip CE during burn-in and scale tail CE; replayed items receive 1.0 CE weight on every step."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from src.model import TinyRecursiveModel

    class StepCounterModel(TinyRecursiveModel):
        """Produces deterministic per-step logits so we can verify exact per-step CE weights."""

        def __init__(self, vocab_size: int = 4) -> None:
            super().__init__(vocab_size=vocab_size, dim=16, depth=1, n_sup_steps=6, bptt_window=3, alpha_jitter_std=0.0)
            self.step_logits: list[torch.Tensor] = []

        def _strm_step_with_cand(self, x_emb: torch.Tensor, h: torch.Tensor):
            # Step counter encoded in h[..., 0]
            h_next = h + 1.0
            return h_next, h_next

    torch.manual_seed(0)
    model = StepCounterModel(vocab_size=4)
    B, gh, gw = 4, 4, 4
    x = torch.zeros(B, gh * gw, dtype=torch.long)
    targets = torch.zeros(B, gh * gw, dtype=torch.long)

    # Script distinct logits per step (1..6) via a forward hook on out_head
    step_calls = {"n": 0}
    per_step_ce = []
    for s in range(1, 7):
        # Logit for class 0 = 0.0, other classes = float(s) -> distinct CE per step
        logit_val = torch.full((B, gh * gw, 4), float(s))
        logit_val[..., 0] = 0.0
        ce_val = F.cross_entropy(logit_val.reshape(-1, 4), targets.reshape(-1)).item()
        per_step_ce.append(ce_val)

    def _hook(_mod, _inp, out):
        step_calls["n"] += 1
        s = step_calls["n"]
        logits = torch.full((B, gh, gw, 4), float(s), device=out.device, dtype=out.dtype)
        logits[..., 0] = 0.0
        return logits

    handle = model.out_head.register_forward_hook(_hook)
    try:
        # 1) Fresh-only batch with fresh_ce_start_step=4: steps 1..3 weight 0.0, steps 4..6 weight 2.0
        step_calls["n"] = 0
        loss_fresh, _, _ = model.compute_loss_and_state(
            x,
            targets,
            grid_h=gh,
            grid_w=gw,
            n_sup_steps=6,
            is_replay=torch.zeros(B, dtype=torch.bool),
            halt_weight=0.0,
            fp_weight=0.0,
            fresh_ce_start_step=4,
            label_smoothing=0.0,
        )
        expected_fresh = sum(2.0 * ce for ce in per_step_ce[3:]) / 6.0
        assert loss_fresh.item() == pytest.approx(expected_fresh, rel=1e-5)

        # 2) Replay-only batch with fresh_ce_start_step=4: all steps 1..6 weight 1.0
        step_calls["n"] = 0
        loss_replay, _, _ = model.compute_loss_and_state(
            x,
            targets,
            grid_h=gh,
            grid_w=gw,
            n_sup_steps=6,
            is_replay=torch.ones(B, dtype=torch.bool),
            halt_weight=0.0,
            fp_weight=0.0,
            fresh_ce_start_step=4,
            label_smoothing=0.0,
        )
        expected_replay = sum(per_step_ce) / 6.0
        assert loss_replay.item() == pytest.approx(expected_replay, rel=1e-5)

        # 3) Mixed batch (half replay, half fresh)
        step_calls["n"] = 0
        mixed_mask = torch.tensor([True, True, False, False], dtype=torch.bool)
        loss_mixed, _, _ = model.compute_loss_and_state(
            x,
            targets,
            grid_h=gh,
            grid_w=gw,
            n_sup_steps=6,
            is_replay=mixed_mask,
            halt_weight=0.0,
            fp_weight=0.0,
            fresh_ce_start_step=4,
            label_smoothing=0.0,
        )
        expected_mixed = 0.5 * expected_replay + 0.5 * expected_fresh
        assert loss_mixed.item() == pytest.approx(expected_mixed, rel=1e-5)
    finally:
        handle.remove()


def test_label_smoothing_validation_changed_weight_and_clamping() -> None:
    """Verify label_smoothing=0.03 finite grads, validation errors, changed_weight_scale compat, and clamping."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(7)
    model = TinyRecursiveModel(vocab_size=6, dim=32, depth=2, n_sup_steps=6, bptt_window=3, alpha_jitter_std=0.0)
    x = torch.randint(0, 6, (4, 36))
    y = torch.randint(0, 6, (4, 36))

    # Validation errors
    with pytest.raises(ValueError, match="fresh_ce_start_step"):
        model.compute_loss_and_state(x, y, grid_h=6, grid_w=6, fresh_ce_start_step=0)
    with pytest.raises(ValueError, match="label_smoothing"):
        model.compute_loss_and_state(x, y, grid_h=6, grid_w=6, label_smoothing=-0.01)
    with pytest.raises(ValueError, match="label_smoothing"):
        model.compute_loss_and_state(x, y, grid_h=6, grid_w=6, label_smoothing=1.0)

    # label_smoothing=0.03 + fresh_ce_start_step=4 + changed_weight_scale > 0 produces finite loss & grads
    model.zero_grad(set_to_none=True)
    loss, meta, _ = model.compute_loss_and_state(
        x,
        y,
        grid_h=6,
        grid_w=6,
        fresh_ce_start_step=4,
        label_smoothing=0.03,
        changed_weight_scale=0.5,
        changed_weight_max=5.0,
    )
    assert torch.isfinite(loss)
    assert meta["changed_cell_weight"] >= 1.0
    loss.backward()
    assert model.out_head.weight.grad is not None
    assert torch.isfinite(model.out_head.weight.grad).all()
    assert model.out_head.weight.grad.abs().sum().item() > 0.0

    # Clamping when n_sup_steps <= bptt_window still supervises the final step
    model.zero_grad(set_to_none=True)
    loss_short, _, _ = model.compute_loss_and_state(
        x,
        y,
        grid_h=6,
        grid_w=6,
        n_sup_steps=2,
        halt_weight=0.0,
        fp_weight=0.0,
        fresh_ce_start_step=4,
        label_smoothing=0.03,
    )
    assert torch.isfinite(loss_short)
    assert loss_short.item() > 0.0
    loss_short.backward()
    assert model.out_head.weight.grad is not None
    assert torch.isfinite(model.out_head.weight.grad).all()
    assert model.out_head.weight.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("grid_h,grid_w", [(1, 1), (8, 8), (9, 9), (15, 15), (7, 13)])
def test_row_col_gated_model_arbitrary_grid_shapes_no_nans(grid_h: int, grid_w: int) -> None:
    """Model with open row_gate/col_gate handles arbitrary grid shapes without NaNs or buffers."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(19)
    model = TinyRecursiveModel(vocab_size=10, dim=32, depth=2, n_sup_steps=2, alpha_jitter_std=0.0)
    with torch.no_grad():
        for block in model.net.blocks:
            block.row_gate.fill_(0.35)
            block.col_gate.fill_(0.35)

    x = torch.randint(0, 10, (2, grid_h * grid_w))
    y = torch.randint(0, 10, (2, grid_h * grid_w))
    loss, _, _ = model.compute_loss_and_state(
        x, y, grid_h=grid_h, grid_w=grid_w, fresh_ce_start_step=4, label_smoothing=0.03
    )
    assert torch.isfinite(loss)
    model.eval()
    preds, exits = model.predict(x, grid_h=grid_h, grid_w=grid_w, max_steps=4, min_steps=2)
    assert preds.shape == (2, grid_h * grid_w)
    assert exits.shape == (2,)
    assert list(model.buffers()) == []


def test_train_model_records_fresh_ce_and_label_smoothing_in_meta() -> None:
    """train_model passes fresh_ce_start_step=bptt_window+1 and label_smoothing=0.0 and logs them in meta."""
    torch = pytest.importorskip("torch")
    from src.train import train_model

    x = torch.randint(0, 5, (32, 81))
    y = torch.randint(0, 5, (32, 81))
    _, meta = train_model(
        x, y, grid_h=9, grid_w=9, vocab_size=5, train_budget_sec=30.0, seed=42, max_train_samples=32
    )
    assert meta["fresh_ce_start_step"] == meta["bptt_window"] + 1 == 4
    assert meta["label_smoothing"] == pytest.approx(0.0)

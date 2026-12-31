"""Unit tests for mild label smoothing in recursive cross-entropy loss and train_model."""

from __future__ import annotations

import pytest


@pytest.mark.parametrize("bad_value", [-0.01, -1.0, 1.0, 1.25, float("nan"), float("inf"), float("-inf")])
def test_compute_loss_and_state_rejects_invalid_label_smoothing(bad_value: float) -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    model = TinyRecursiveModel(vocab_size=6, dim=16, depth=1, n_sup_steps=2, alpha_jitter_std=0.0)
    x = torch.randint(0, 6, (2, 16))
    targets = torch.randint(0, 6, (2, 16))

    with pytest.raises(ValueError, match="label_smoothing"):
        model.compute_loss_and_state(x, targets, grid_h=4, grid_w=4, label_smoothing=bad_value)

    with pytest.raises(ValueError, match="label_smoothing"):
        model.compute_loss(x, targets, grid_h=4, grid_w=4, label_smoothing=bad_value)


def test_label_smoothing_zero_matches_default_exactly() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(123)
    model = TinyRecursiveModel(vocab_size=6, dim=24, depth=1, n_sup_steps=3, alpha_jitter_std=0.0)
    model.train()

    x = torch.randint(0, 6, (4, 16))
    targets = torch.randint(0, 6, (4, 16))

    # Uniform branch
    loss_default, meta_default, h_default = model.compute_loss_and_state(
        x, targets, grid_h=4, grid_w=4, fp_weight=0.20, halt_weight=0.5
    )
    loss_zero, meta_zero, h_zero = model.compute_loss_and_state(
        x, targets, grid_h=4, grid_w=4, fp_weight=0.20, halt_weight=0.5, label_smoothing=0.0
    )
    assert torch.allclose(loss_default, loss_zero, atol=0.0, rtol=0.0)
    assert meta_default == meta_zero
    assert torch.allclose(h_default, h_zero, atol=0.0, rtol=0.0)

    # Weighted branch
    loss_w_default, meta_w_default, h_w_default = model.compute_loss_and_state(
        x,
        targets,
        grid_h=4,
        grid_w=4,
        fp_weight=0.20,
        halt_weight=0.5,
        changed_weight_scale=1.0,
        changed_weight_max=5.0,
    )
    loss_w_zero, meta_w_zero, h_w_zero = model.compute_loss_and_state(
        x,
        targets,
        grid_h=4,
        grid_w=4,
        fp_weight=0.20,
        halt_weight=0.5,
        changed_weight_scale=1.0,
        changed_weight_max=5.0,
        label_smoothing=0.0,
    )
    assert torch.allclose(loss_w_default, loss_w_zero, atol=0.0, rtol=0.0)
    assert meta_w_default == meta_w_zero
    assert torch.allclose(h_w_default, h_w_zero, atol=0.0, rtol=0.0)


def test_label_smoothing_uniform_and_weighted_paths_match_cross_entropy() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from src.model import TinyRecursiveModel

    torch.manual_seed(7)
    vocab_size = 5
    bsz, gh, gw = 3, 4, 4
    model = TinyRecursiveModel(vocab_size=vocab_size, dim=16, depth=1, n_sup_steps=2, alpha_jitter_std=0.0)
    model.train()

    x = torch.zeros(bsz, gh * gw, dtype=torch.long)
    targets = x.clone()
    targets[:, :4] = 3  # 25% changed cells -> raw_w = 3.0

    # Deterministic logits via forward hook so we can verify exact F.cross_entropy values
    fixed_logits = torch.randn(bsz, gh, gw, vocab_size)

    def _hook(_mod, _inp, _out):
        return fixed_logits

    handle = model.out_head.register_forward_hook(_hook)
    try:
        eps = 0.03
        # Uniform path (halt_weight=0.0, fp_weight=0.0 isolates pure CE)
        loss_u0, _, _ = model.compute_loss_and_state(
            x, targets, grid_h=gh, grid_w=gw, halt_weight=0.0, fp_weight=0.0, label_smoothing=0.0
        )
        loss_us, _, _ = model.compute_loss_and_state(
            x, targets, grid_h=gh, grid_w=gw, halt_weight=0.0, fp_weight=0.0, label_smoothing=eps
        )
        expected_u0 = F.cross_entropy(fixed_logits.reshape(-1, vocab_size), targets.reshape(-1), label_smoothing=0.0)
        expected_us = F.cross_entropy(fixed_logits.reshape(-1, vocab_size), targets.reshape(-1), label_smoothing=eps)
        assert loss_u0.item() == pytest.approx(expected_u0.item(), rel=1e-5, abs=1e-6)
        assert loss_us.item() == pytest.approx(expected_us.item(), rel=1e-5, abs=1e-6)
        assert loss_us.item() != pytest.approx(loss_u0.item(), abs=1e-5)

        # Weighted path (changed_weight_scale=1.0, changed_weight_max=5.0)
        loss_w0, _, _ = model.compute_loss_and_state(
            x,
            targets,
            grid_h=gh,
            grid_w=gw,
            halt_weight=0.0,
            fp_weight=0.0,
            changed_weight_scale=1.0,
            changed_weight_max=5.0,
            label_smoothing=0.0,
        )
        loss_ws, _, _ = model.compute_loss_and_state(
            x,
            targets,
            grid_h=gh,
            grid_w=gw,
            halt_weight=0.0,
            fp_weight=0.0,
            changed_weight_scale=1.0,
            changed_weight_max=5.0,
            label_smoothing=eps,
        )
        changed_mask = (targets != x).float()
        ce_cell_w = 1.0 + (3.0 - 1.0) * changed_mask
        ce_cell_w = ce_cell_w / ce_cell_w.mean()
        expected_w0 = (
            F.cross_entropy(
                fixed_logits.reshape(-1, vocab_size), targets.reshape(-1), reduction="none", label_smoothing=0.0
            ).reshape(bsz, gh * gw)
            * ce_cell_w
        ).mean()
        expected_ws = (
            F.cross_entropy(
                fixed_logits.reshape(-1, vocab_size), targets.reshape(-1), reduction="none", label_smoothing=eps
            ).reshape(bsz, gh * gw)
            * ce_cell_w
        ).mean()
        assert loss_w0.item() == pytest.approx(expected_w0.item(), rel=1e-5, abs=1e-6)
        assert loss_ws.item() == pytest.approx(expected_ws.item(), rel=1e-5, abs=1e-6)
        assert loss_ws.item() != pytest.approx(loss_w0.item(), abs=1e-5)
    finally:
        handle.remove()

    # Verify finite backward gradients with label_smoothing > 0 on both compute_loss and compute_loss_and_state
    model.zero_grad(set_to_none=True)
    loss_grad, _ = model.compute_loss(x, targets, grid_h=gh, grid_w=gw, label_smoothing=0.03)
    assert torch.isfinite(loss_grad)
    loss_grad.backward()
    assert model.out_head.weight.grad is not None
    assert torch.isfinite(model.out_head.weight.grad).all()


def test_train_model_default_label_smoothing_and_meta_reporting() -> None:
    torch = pytest.importorskip("torch")
    from src.train import train_model

    x = torch.randint(0, 5, (32, 36))
    y = torch.randint(0, 5, (32, 36))

    _, meta_default = train_model(
        x, y, grid_h=6, grid_w=6, vocab_size=5, train_budget_sec=30.0, seed=11, max_train_samples=32
    )
    assert meta_default["label_smoothing"] == pytest.approx(0.0)
    assert meta_default["fp_weight"] == pytest.approx(0.20)
    assert meta_default["halt_weight"] == pytest.approx(0.5)
    assert meta_default["final_changed_weight_scale"] == pytest.approx(0.0)

    _, meta_custom = train_model(
        x,
        y,
        grid_h=6,
        grid_w=6,
        vocab_size=5,
        train_budget_sec=30.0,
        seed=11,
        max_train_samples=32,
        label_smoothing=0.03,
    )
    assert meta_custom["label_smoothing"] == pytest.approx(0.03)

    with pytest.raises(ValueError, match="label_smoothing"):
        train_model(
            x,
            y,
            grid_h=6,
            grid_w=6,
            vocab_size=5,
            train_budget_sec=30.0,
            seed=11,
            max_train_samples=32,
            label_smoothing=1.0,
        )

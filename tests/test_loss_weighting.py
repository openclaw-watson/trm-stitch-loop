"""Unit tests for sparsity-adaptive changed-cell loss weighting with annealing."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from src.model import TinyRecursiveModel


def _make_batch_with_changed_count(batch_size: int, seq_len: int, num_changed_per_sample: int, vocab_size: int = 8):
    x = torch.zeros((batch_size, seq_len), dtype=torch.long)
    y = x.clone()
    if num_changed_per_sample > 0:
        y[:, :num_changed_per_sample] = (x[:, :num_changed_per_sample] + 1) % vocab_size
    return x, y


def test_sparse_batch_gets_higher_weight_than_dense_batch() -> None:
    torch.manual_seed(0)
    model = TinyRecursiveModel(vocab_size=8, dim=32, depth=1, n_sup_steps=2)

    # Sparse (~12.3% changed) vs moderate (~22.2% changed) vs dense (~51.9% changed) on 9x9
    x_sparse, y_sparse = _make_batch_with_changed_count(4, 81, 10)
    x_mod, y_mod = _make_batch_with_changed_count(4, 81, 18)
    x_dense, y_dense = _make_batch_with_changed_count(4, 81, 42)

    _, meta_sparse = model.compute_loss(x_sparse, y_sparse, grid_h=9, grid_w=9, progress=0.0)
    _, meta_mod = model.compute_loss(x_mod, y_mod, grid_h=9, grid_w=9, progress=0.0)
    _, meta_dense = model.compute_loss(x_dense, y_dense, grid_h=9, grid_w=9, progress=0.0)

    w_sparse = meta_sparse["changed_cell_weight"]
    w_mod = meta_mod["changed_cell_weight"]
    w_dense = meta_dense["changed_cell_weight"]

    assert w_sparse > w_mod > w_dense
    assert w_dense == pytest.approx(1.0)
    assert w_sparse <= model.changed_weight_max


def test_zero_changed_cells_stays_finite_and_backward_safe() -> None:
    torch.manual_seed(1)
    model = TinyRecursiveModel(vocab_size=8, dim=32, depth=1, n_sup_steps=2)

    x, y = _make_batch_with_changed_count(4, 81, 0)
    loss, meta = model.compute_loss(x, y, grid_h=9, grid_w=9, progress=0.0)
    assert torch.isfinite(loss)
    assert "train_exact_batch" in meta

    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_default_progress_matches_zero_progress() -> None:
    model = TinyRecursiveModel(
        vocab_size=8,
        dim=32,
        depth=1,
        n_sup_steps=2,
        ema_alpha_min=0.5,
        ema_alpha_max=0.5,
        alpha_jitter_std=0.0,
    )
    x, y = _make_batch_with_changed_count(4, 81, 10)

    loss_default, meta_default = model.compute_loss(x, y, grid_h=9, grid_w=9)
    loss_zero, meta_zero = model.compute_loss(x, y, grid_h=9, grid_w=9, progress=0.0)

    assert torch.allclose(loss_default, loss_zero)
    assert meta_default["changed_cell_weight"] == pytest.approx(meta_zero["changed_cell_weight"])


def test_weight_anneals_smoothly_toward_floor_as_progress_approaches_one() -> None:
    model = TinyRecursiveModel(vocab_size=8, dim=32, depth=1, n_sup_steps=2)
    x, y = _make_batch_with_changed_count(4, 81, 10)  # ~12.3% changed

    start = model.changed_weight_anneal_start
    span = 1.0 - start
    progress_points = [0.0, 0.5 * start, start, start + 0.25 * span, start + 0.5 * span, start + 0.75 * span, 1.0]
    weights = [
        model.compute_loss(x, y, grid_h=9, grid_w=9, progress=p)[1]["changed_cell_weight"]
        for p in progress_points
    ]

    # Constant before anneal_start, then strictly decreasing toward changed_weight_final
    assert weights[0] == pytest.approx(weights[1])
    assert weights[1] == pytest.approx(weights[2])
    for prev, curr in zip(weights[2:], weights[3:]):
        assert curr < prev
    assert weights[-1] == pytest.approx(model.changed_weight_final)


def test_dense_batch_never_increases_weight_during_annealing() -> None:
    model = TinyRecursiveModel(vocab_size=8, dim=32, depth=1, n_sup_steps=2)
    x_dense, y_dense = _make_batch_with_changed_count(4, 81, 45)  # >50% changed

    for p in (0.0, 0.5, 0.75, 1.0):
        _, meta = model.compute_loss(x_dense, y_dense, grid_h=9, grid_w=9, progress=p)
        assert meta["changed_cell_weight"] == pytest.approx(1.0)


def test_resolution_invariance_across_grid_sizes() -> None:
    torch.manual_seed(2)
    model = TinyRecursiveModel(vocab_size=8, dim=32, depth=1, n_sup_steps=2)

    x_9, y_9 = _make_batch_with_changed_count(2, 81, 11)   # 13.6% changed
    x_15, y_15 = _make_batch_with_changed_count(2, 225, 31)  # 13.8% changed

    loss_9, meta_9 = model.compute_loss(x_9, y_9, grid_h=9, grid_w=9, progress=0.2)
    loss_15, meta_15 = model.compute_loss(x_15, y_15, grid_h=15, grid_w=15, progress=0.2)

    assert torch.isfinite(loss_9) and torch.isfinite(loss_15)
    assert meta_9["changed_cell_weight"] == pytest.approx(meta_15["changed_cell_weight"], abs=0.05)

"""Unit tests for compact width (dim=96), token-budget batching, decoupled weight decay, and LR warmup."""

from __future__ import annotations

import pytest


def test_compute_batch_size_area_adaptive() -> None:
    pytest.importorskip("torch")
    from src.train import _compute_batch_size

    assert _compute_batch_size(15, 15) == 12
    assert _compute_batch_size(9, 9) == 16
    assert _compute_batch_size(8, 8) == 16
    assert _compute_batch_size(12, 12) == 12
    # Intermediate grid size scales smoothly inside [12, 16]
    assert _compute_batch_size(11, 11) == 14
    # Clamps cleanly at extremes
    assert _compute_batch_size(4, 4) == 16
    assert _compute_batch_size(25, 25) == 12


def test_decoupled_weight_decay_groups() -> None:
    pytest.importorskip("torch")
    from src.model import TinyRecursiveModel
    from src.train import _build_optimizer

    model = TinyRecursiveModel(vocab_size=5, dim=96, depth=2)
    model_128 = TinyRecursiveModel(vocab_size=5, dim=128, depth=2)
    param_count = sum(p.numel() for p in model.parameters())
    param_count_128 = sum(p.numel() for p in model_128.parameters())
    assert param_count < 150_000
    assert param_count < 0.6 * param_count_128

    optimizer = _build_optimizer(model, lr=3e-3, weight_decay=0.05)
    assert len(optimizer.param_groups) == 2

    decay_group, no_decay_group = optimizer.param_groups
    assert decay_group["weight_decay"] == pytest.approx(0.05)
    assert no_decay_group["weight_decay"] == pytest.approx(0.0)

    assert len(decay_group["params"]) > 0
    assert len(no_decay_group["params"]) > 0
    assert all(p.ndim >= 2 for p in decay_group["params"])
    assert all(p.ndim < 2 for p in no_decay_group["params"])

    # Every trainable parameter is accounted for exactly once
    grouped_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    model_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert grouped_ids == model_ids


def test_lr_linear_warmup_and_cosine_decay() -> None:
    pytest.importorskip("torch")
    from src.train import _compute_lr

    lr0 = _compute_lr(0.0)
    lr_mid_warm = _compute_lr(0.025)
    lr_peak = _compute_lr(0.05)
    lr_mid_decay = _compute_lr(0.525)
    lr_end = _compute_lr(1.0)

    assert lr0 == pytest.approx(3e-4)
    assert lr_mid_warm == pytest.approx(0.5 * (3e-4 + 3e-3))
    assert lr_peak == pytest.approx(3e-3)
    assert lr_mid_decay == pytest.approx(0.5 * (3e-4 + 3e-3))
    assert lr_end == pytest.approx(3e-4)
    assert lr0 < lr_mid_warm < lr_peak
    assert lr_peak > lr_mid_decay > lr_end


def test_train_model_selects_dim96_and_area_batch_size() -> None:
    torch = pytest.importorskip("torch")
    from src.train import train_model

    # 15x15 -> batch_size=12, dim=96 (32 samples -> 3 optimizer steps: 12 + 12 + 8)
    x15 = torch.randint(0, 5, (32, 225))
    y15 = torch.randint(0, 5, (32, 225))
    model15, meta15 = train_model(
        x15, y15, grid_h=15, grid_w=15, vocab_size=5, train_budget_sec=30.0, seed=7, max_train_samples=32
    )
    assert model15.dim == 96
    assert meta15["dim"] == 96
    assert meta15["batch_size"] == 12
    assert meta15["steps"] == 3
    assert meta15["samples_seen"] == 32

    # 9x9 -> batch_size=16, dim=96 (32 samples -> 2 optimizer steps)
    x9 = torch.randint(0, 10, (32, 81))
    y9 = torch.randint(0, 10, (32, 81))
    model9, meta9 = train_model(
        x9, y9, grid_h=9, grid_w=9, vocab_size=10, train_budget_sec=30.0, seed=7, max_train_samples=32
    )
    assert model9.dim == 96
    assert meta9["dim"] == 96
    assert meta9["batch_size"] == 16
    assert meta9["steps"] == 2
    assert meta9["samples_seen"] == 32


def test_train_model_deterministic_steps_and_loss() -> None:
    torch = pytest.importorskip("torch")
    from src.train import train_model

    g = torch.Generator().manual_seed(123)
    x15 = torch.randint(0, 5, (36, 225), generator=g)
    y15 = torch.randint(0, 5, (36, 225), generator=g)
    _, meta_a = train_model(
        x15, y15, grid_h=15, grid_w=15, vocab_size=5, train_budget_sec=30.0, seed=42, max_train_samples=36
    )
    _, meta_b = train_model(
        x15, y15, grid_h=15, grid_w=15, vocab_size=5, train_budget_sec=30.0, seed=42, max_train_samples=36
    )
    assert meta_a["batch_size"] == 12
    assert meta_a["steps"] == 3
    assert meta_a["samples_seen"] == 36
    assert meta_a == meta_b

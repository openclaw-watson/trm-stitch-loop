"""Unit tests for changed-cell weighted loss and x_emb input conditioning."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from src.model import TinyRecursiveModel


def test_compute_loss_unchanged_only_batch_matches_uniform() -> None:
    torch.manual_seed(0)
    model = TinyRecursiveModel(vocab_size=7, seq_len=16, dim=32, depth=1, n_latent_steps=2, n_sup_steps=3)
    x = torch.randint(0, 7, (4, 16))
    targets = x.clone()

    loss_weighted, meta_w = model.compute_loss(x, targets, changed_cell_weight=5.0)
    loss_uniform, meta_u = model.compute_loss(x, targets, changed_cell_weight=1.0)

    assert torch.isfinite(loss_weighted)
    assert torch.allclose(loss_weighted, loss_uniform, atol=1e-6)
    assert meta_w == meta_u


def test_compute_loss_changed_cell_weight_emphasizes_changed_cells() -> None:
    torch.manual_seed(1)
    model = TinyRecursiveModel(vocab_size=5, seq_len=12, dim=32, depth=1, n_latent_steps=1, n_sup_steps=1)
    x = torch.zeros((2, 12), dtype=torch.long)
    targets = x.clone()
    targets[:, 0] = 1  # single changed cell per sample

    # Force logits to predict class 0 everywhere so unchanged cells have ~0 CE and changed cells have large CE.
    with torch.no_grad():
        model.out_head.weight.zero_()
        model.out_head.bias.copy_(torch.tensor([5.0, -5.0, -5.0, -5.0, -5.0]))
        model.halt_head.weight.zero_()
        model.halt_head.bias.zero_()

    loss_uniform, _ = model.compute_loss(x, targets, n_sup_steps=1, changed_cell_weight=1.0)
    loss_weighted, _ = model.compute_loss(x, targets, n_sup_steps=1, changed_cell_weight=5.0)
    assert loss_weighted.item() > loss_uniform.item() * 2.0


def test_latent_recursion_conditions_on_x_emb_and_bounds_y_norm() -> None:
    torch.manual_seed(2)
    model = TinyRecursiveModel(vocab_size=6, seq_len=16, dim=32, depth=2, n_latent_steps=0, n_sup_steps=4)
    x1 = torch.zeros((2, 16), dtype=torch.long)
    x2 = torch.ones((2, 16), dtype=torch.long)
    y0, z0 = model.init_states(2, x1.device)

    # With n_latent_steps=0, y update still depends directly on x_emb.
    y1, _ = model.latent_recursion(model.token_emb(x1) + model.pos_emb, y0, z0, n_latent_steps=0)
    y2, _ = model.latent_recursion(model.token_emb(x2) + model.pos_emb, y0, z0, n_latent_steps=0)
    assert not torch.allclose(y1, y2)

    # Across max_steps=8 recurrent steps, y RMS norm remains bounded near 1.0 (RMSNorm with unit weights).
    y, z = y0, z0
    x_emb = model.token_emb(x1) + model.pos_emb
    for _ in range(8):
        y, z = model.latent_recursion(x_emb, y, z, n_latent_steps=2)
        rms = y.pow(2).mean(dim=-1).sqrt()
        assert torch.all(torch.isfinite(rms))
        assert rms.max().item() < 2.0

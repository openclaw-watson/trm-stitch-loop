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


def test_compact_width_and_channel_expansion_wiring() -> None:
    torch = pytest.importorskip("torch")
    from src.model import ResolutionInvariantNet, SpatialConvBlock, TinyRecursiveModel

    default_model = TinyRecursiveModel(vocab_size=12)
    assert default_model.dim == 96
    assert default_model.channel_expansion == 1.5
    default_params = sum(p.numel() for p in default_model.parameters())
    assert default_params <= MAX_PARAMS

    for block in default_model.net.blocks:
        assert isinstance(block, SpatialConvBlock)
        assert block.channel_mlp[0].in_features == 96
        assert block.channel_mlp[0].out_features == max(32, int(96 * 1.5))
        assert block.channel_mlp[2].out_features == 96

    for exp in (1.0, 1.5, 2.0):
        net = ResolutionInvariantNet(dim=96, depth=2, channel_expansion=exp)
        expected_hidden = max(32, int(96 * exp))
        for block in net.blocks:
            assert block.channel_mlp[0].out_features == expected_hidden

        model = TinyRecursiveModel(vocab_size=5, dim=96, depth=2, channel_expansion=exp)
        assert model.channel_expansion == exp
        assert sum(p.numel() for p in model.parameters()) <= MAX_PARAMS
        for block in model.net.blocks:
            assert block.channel_mlp[0].out_features == expected_hidden

        # Forward/backward on 9x9 and zero-shot forward/predict on 15x15
        x_9 = torch.randint(0, 5, (2, 81))
        y_9 = torch.randint(0, 5, (2, 81))
        loss_9, _ = model.compute_loss(x_9, y_9, grid_h=9, grid_w=9, n_sup_steps=2)
        assert torch.isfinite(loss_9)
        loss_9.backward()

        model.eval()
        x_15 = torch.randint(0, 5, (2, 225))
        y_15 = torch.randint(0, 5, (2, 225))
        with torch.no_grad():
            loss_15, _ = model.compute_loss(x_15, y_15, grid_h=15, grid_w=15, n_sup_steps=2)
            preds_15, exits_15 = model.predict(x_15, grid_h=15, grid_w=15, max_steps=4, min_steps=2)
        assert torch.isfinite(loss_15)
        assert preds_15.shape == (2, 225)
        assert exits_15.shape == (2,)

    with pytest.raises(ValueError):
        SpatialConvBlock(dim=96, channel_expansion=0.0)
    with pytest.raises(ValueError):
        TinyRecursiveModel(vocab_size=5, channel_expansion=-0.5)


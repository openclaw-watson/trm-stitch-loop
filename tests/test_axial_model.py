"""Unit tests for 2D axial token mixing and position-shared init states."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from eval.tasks import TASK_SPECS
from src.model import MixerBlock, MLPMixer1D, TinyRecursiveModel


def _count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def test_task_param_counts_and_axial_token_mixing() -> None:
    expected_total = {
        "maze": 145_922,
        "sudoku6": 140_128,
        "arc_mini": 140_899,
    }
    expected_token_mix = {
        "maze": 1_404,
        "sudoku6": 856,
        "arc_mini": 856,
    }

    for name, spec in TASK_SPECS.items():
        model = TinyRecursiveModel(
            vocab_size=spec.vocab_size,
            seq_len=spec.seq_len,
            grid_h=spec.grid_h,
            grid_w=spec.grid_w,
        )
        assert _count_params(model) == expected_total[name]

        token_mix_params = sum(
            _count_params(block.row_mlp) + _count_params(block.col_mlp)
            for block in model.net.blocks
        )
        assert token_mix_params == expected_token_mix[name]
        assert model.y_init.shape == (1, 1, model.dim)
        assert model.z_init.shape == (1, 1, model.dim)

        y, z = model.init_states(batch_size=4, device=torch.device("cpu"))
        assert y.shape == (4, spec.seq_len, model.dim)
        assert z.shape == (4, spec.seq_len, model.dim)


def test_inferred_square_grid_matches_explicit_grid() -> None:
    for spec in TASK_SPECS.values():
        inferred = TinyRecursiveModel(vocab_size=spec.vocab_size, seq_len=spec.seq_len)
        explicit = TinyRecursiveModel(
            vocab_size=spec.vocab_size,
            seq_len=spec.seq_len,
            grid_h=spec.grid_h,
            grid_w=spec.grid_w,
        )
        assert (inferred.grid_h, inferred.grid_w) == (spec.grid_h, spec.grid_w)
        assert _count_params(inferred) == _count_params(explicit)
        for block in inferred.net.blocks:
            assert block.row_mlp is not None
            assert block.col_mlp is not None
            assert block.token_mlp is None


def test_rectangular_grid_support() -> None:
    model = TinyRecursiveModel(vocab_size=6, seq_len=12, dim=32, depth=2, grid_h=3, grid_w=4)
    assert (model.grid_h, model.grid_w) == (3, 4)
    for block in model.net.blocks:
        assert block.row_mlp is not None
        assert block.col_mlp is not None
        assert block.row_mlp[0].in_features == 4
        assert block.col_mlp[0].in_features == 3
        assert block.token_mlp is None

    x = torch.randint(0, 6, (2, 12))
    y = torch.randint(0, 6, (2, 12))
    loss, _ = model.compute_loss(x, y)
    assert torch.isfinite(loss)
    loss.backward()
    preds, exits = model.predict(x, max_steps=2)
    assert preds.shape == (2, 12)
    assert exits.shape == (2,)


def test_non_square_fallback_to_1d_mixing() -> None:
    model = TinyRecursiveModel(vocab_size=6, seq_len=12, dim=32, depth=2)
    assert model.grid_h is None
    assert model.grid_w is None
    for block in model.net.blocks:
        assert block.row_mlp is None
        assert block.col_mlp is None
        assert block.token_mlp is not None

    x = torch.randint(0, 6, (2, 12))
    y = torch.randint(0, 6, (2, 12))
    loss, _ = model.compute_loss(x, y)
    assert torch.isfinite(loss)
    loss.backward()
    preds, exits = model.predict(x, max_steps=2)
    assert preds.shape == (2, 12)
    assert exits.shape == (2,)


@pytest.mark.parametrize(
    ("grid_h", "grid_w"),
    [
        (3, 5),
        (0, 12),
        (-3, -4),
        (3, None),
        (None, 4),
    ],
)
def test_invalid_grid_dimensions_raise_value_error(
    grid_h: int | None, grid_w: int | None
) -> None:
    with pytest.raises(ValueError):
        MixerBlock(seq_len=12, dim=32, grid_h=grid_h, grid_w=grid_w)
    with pytest.raises(ValueError):
        MLPMixer1D(seq_len=12, dim=32, depth=1, grid_h=grid_h, grid_w=grid_w)
    with pytest.raises(ValueError):
        TinyRecursiveModel(vocab_size=6, seq_len=12, dim=32, grid_h=grid_h, grid_w=grid_w)

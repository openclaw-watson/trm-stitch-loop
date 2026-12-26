"""Fast smoke tests for generators, model shapes, and guardrails.

Run locally or in Stitch Loop's cloud sandbox:
    pytest -q
"""

from __future__ import annotations

import pytest
from eval.benchmark import MAX_PARAMS, compute_eval_integrity_hash
from eval.tasks import TASK_SPECS, _sudoku6_count_solutions, generate_dataset


def test_generators_deterministic_and_valid() -> None:
    for name, spec in TASK_SPECS.items():
        x1, y1 = generate_dataset(name, count=10, seed=101)
        x2, y2 = generate_dataset(name, count=10, seed=101)
        assert x1 == x2 and y1 == y2
        for x, y in zip(x1, y1):
            assert len(x) == spec.seq_len
            assert len(y) == spec.seq_len
            assert all(0 <= v < spec.vocab_size for v in x)
            assert all(0 <= v < spec.vocab_size for v in y)
        if name == "sudoku6":
            assert _sudoku6_count_solutions(x1[0].copy(), limit=2) == 1


def test_eval_integrity_hash_stable() -> None:
    h1 = compute_eval_integrity_hash()
    h2 = compute_eval_integrity_hash()
    assert len(h1) == 64 and h1 == h2


def test_model_forward_loss_and_predict_smoke() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    for name, spec in TASK_SPECS.items():
        model = TinyRecursiveModel(
            vocab_size=spec.vocab_size,
            seq_len=spec.seq_len,
        )
        params = sum(p.numel() for p in model.parameters())
        assert params <= MAX_PARAMS, f"{name} exceeded MAX_PARAMS: {params}"

        x = torch.randint(0, spec.vocab_size, (4, spec.seq_len))
        y = torch.randint(0, spec.vocab_size, (4, spec.seq_len))
        loss, meta = model.compute_loss(x, y)
        assert torch.isfinite(loss)
        loss.backward()
        assert "train_exact_batch" in meta

        model.eval()
        preds, exits = model.predict(x, max_steps=3, halt_threshold=0.9)
        assert preds.shape == x.shape
        assert exits.shape == (4,)


def test_single_shared_mixer_block_params_and_depth_sharing() -> None:
    torch = pytest.importorskip("torch")
    from src.model import MLPMixer1D, MixerBlock, TinyRecursiveModel

    expected_params = {
        "sudoku6": 82_740,
        "maze": 114_941,
        "arc_mini": 83_511,
    }
    for name, spec in TASK_SPECS.items():
        model = TinyRecursiveModel(vocab_size=spec.vocab_size, seq_len=spec.seq_len)
        assert model.depth == 1
        assert model.net.step_norms is None
        mixer_blocks = [m for m in model.net.modules() if isinstance(m, MixerBlock)]
        assert len(mixer_blocks) == 1
        params = sum(p.numel() for p in model.parameters())
        assert params == expected_params[name], f"{name}: got {params}, expected {expected_params[name]}"

    # When depth > 1, a single MixerBlock is reused with lightweight per-step RMSNorms
    net_d1 = MLPMixer1D(seq_len=36, dim=128, depth=1)
    net_d3 = MLPMixer1D(seq_len=36, dim=128, depth=3)
    assert len([m for m in net_d3.modules() if isinstance(m, MixerBlock)]) == 1
    assert net_d3.step_norms is not None and len(net_d3.step_norms) == 2
    params_d1 = sum(p.numel() for p in net_d1.parameters())
    params_d3 = sum(p.numel() for p in net_d3.parameters())
    assert params_d3 - params_d1 == 2 * 128

    x = torch.randn(2, 36, 128, requires_grad=True)
    out = net_d3(x)
    assert out.shape == x.shape
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()

    with pytest.raises(ValueError, match="depth must be >= 1"):
        MLPMixer1D(seq_len=36, dim=128, depth=0)


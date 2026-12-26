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


def test_model_default_width_and_shared_state_init() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    for spec in TASK_SPECS.values():
        model = TinyRecursiveModel(
            vocab_size=spec.vocab_size,
            seq_len=spec.seq_len,
        )
        assert model.dim == 96
        assert model.h_init.shape == (1, 1, 96)
        h0 = model.init_state(batch_size=3, device=torch.device("cpu"))
        assert h0.shape == (3, spec.seq_len, 96)

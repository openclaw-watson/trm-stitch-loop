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


def test_predict_active_batch_compaction_and_order() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    model = TinyRecursiveModel(vocab_size=7, seq_len=6, dim=16, depth=1, n_latent_steps=1, n_sup_steps=4)
    model.eval()

    # Track batch sizes seen by forward_step and script deterministic per-item halting:
    # Item 0 halts at step 2, item 1 halts at step 1, item 2 never halts early (step 4), item 3 halts at step 1.
    observed_batch_sizes: list[int] = []
    step_counter = {"step": 0}

    def fake_forward_step(
        x_emb: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        step_counter["step"] += 1
        step = step_counter["step"]
        b = x_emb.size(0)
        observed_batch_sizes.append(b)

        # Recover original item ids encoded in x_emb[:, 0, 0] via token_emb
        logits = torch.zeros((b, 6, 7), dtype=x_emb.dtype)
        # Predict token equal to step for every active item so we can verify exact restored order
        logits[:, :, min(step, 6)] = 10.0

        halt_logit = torch.full((b,), -10.0, dtype=x_emb.dtype)
        if step == 1:
            # Items 1 and 3 halt at step 1
            halt_logit[1] = 10.0
            halt_logit[3] = 10.0
        elif step == 2:
            # Remaining active items are [0, 2]; item 0 (local index 0) halts at step 2
            halt_logit[0] = 10.0
        return y, z, logits, halt_logit

    model.forward_step = fake_forward_step  # type: ignore[method-assign]
    x = torch.zeros((4, 6), dtype=torch.long)
    preds, exits = model.predict(x, max_steps=4, halt_threshold=0.75, stability_conf_threshold=None)

    assert observed_batch_sizes == [4, 2, 1, 1]
    assert exits.tolist() == [2, 1, 4, 1]
    assert torch.all(preds[0] == 2)
    assert torch.all(preds[1] == 1)
    assert torch.all(preds[2] == 4)
    assert torch.all(preds[3] == 1)


def test_predict_confidence_gated_stability_halting() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    model = TinyRecursiveModel(vocab_size=5, seq_len=4, dim=16, depth=1, n_latent_steps=1, n_sup_steps=4)
    model.eval()

    # Item 0: stable predictions across steps 1->2 with HIGH confidence (should halt at step 2)
    # Item 1: stable predictions across steps 1->2 with LOW confidence (must NOT halt at step 2)
    # Item 2: changing predictions across steps 1->2 with HIGH confidence (must NOT halt at step 2)
    observed_batch_sizes: list[int] = []
    step_counter = {"step": 0}

    def fake_forward_step(
        x_emb: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        step_counter["step"] += 1
        step = step_counter["step"]
        b = x_emb.size(0)
        observed_batch_sizes.append(b)

        logits = torch.zeros((b, 4, 5), dtype=x_emb.dtype)
        halt_logit = torch.full((b,), -10.0, dtype=x_emb.dtype)  # disable halt_prob trigger

        if step == 1:
            logits[0, :, 1] = 10.0  # high conf (~0.999)
            logits[1, :, 2] = 0.5   # low conf (~0.29)
            logits[2, :, 3] = 10.0  # high conf (~0.999)
        elif step == 2:
            logits[0, :, 1] = 10.0  # stable + high conf -> halt at step 2
            logits[1, :, 2] = 0.5   # stable + low conf -> stay active
            logits[2, :, 4] = 10.0  # changed pred + high conf -> stay active
        else:
            # Remaining active items are [1, 2]; keep low conf for item 1, stable high conf for item 2 at step 3
            logits[0, :, 2] = 0.5
            if b > 1:
                logits[1, :, 4] = 10.0  # item 2 now stable (4 == 4) + high conf -> halt at step 3
        return y, z, logits, halt_logit

    model.forward_step = fake_forward_step  # type: ignore[method-assign]
    x = torch.zeros((3, 4), dtype=torch.long)
    preds, exits = model.predict(x, max_steps=4, halt_threshold=0.95, stability_conf_threshold=0.85)

    assert observed_batch_sizes == [3, 3, 2, 1]
    assert exits.tolist() == [2, 4, 3]
    assert torch.all(preds[0] == 1)
    assert torch.all(preds[1] == 2)
    assert torch.all(preds[2] == 4)


def test_predict_edge_cases() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    model = TinyRecursiveModel(vocab_size=7, seq_len=6, dim=16, depth=1, n_latent_steps=1, n_sup_steps=4)
    model.eval()

    empty_x = torch.zeros((0, 6), dtype=torch.long)
    preds_empty, exits_empty = model.predict(empty_x, max_steps=4)
    assert preds_empty.shape == (0, 6)
    assert exits_empty.shape == (0,)

    x = torch.randint(0, 7, (3, 6))
    preds_one, exits_one = model.predict(x, max_steps=1)
    assert preds_one.shape == (3, 6)
    assert exits_one.tolist() == [1, 1, 1]


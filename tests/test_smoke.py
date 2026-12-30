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


def test_chunked_bptt_fast_channel_and_h_init_grad_flow() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    with pytest.raises(ValueError, match="bptt_window"):
        TinyRecursiveModel(vocab_size=12, bptt_window=0)
    with pytest.raises(ValueError, match="bptt_window"):
        TinyRecursiveModel(vocab_size=12, bptt_window=-2)

    torch.manual_seed(0)
    model = TinyRecursiveModel(vocab_size=12)
    assert model.bptt_window == 6
    assert model.n_sup_steps == 6
    assert model.slow_dim == 64

    x = torch.randint(0, 12, (4, 81))
    y = torch.randint(0, 12, (4, 81))

    loss, _ = model.compute_loss(x, y, grid_h=9, grid_w=9)
    assert torch.isfinite(loss)
    loss.backward()

    assert model.log_alpha_c.grad is not None
    assert torch.isfinite(model.log_alpha_c.grad).all()
    assert model.log_alpha_c.grad[:64].norm().item() > 0.0
    assert model.h_init.grad is not None
    assert torch.isfinite(model.h_init.grad).all()
    assert model.h_init.grad.norm().item() > 0.0

    # Explicit bptt_window=3 still detaches at step_idx=4, producing different h_init.grad than bptt_window=6
    model_w6 = TinyRecursiveModel(vocab_size=12, alpha_jitter_std=0.0, bptt_window=6)
    model_w3 = TinyRecursiveModel(vocab_size=12, alpha_jitter_std=0.0, bptt_window=3)
    model_w3.load_state_dict(model_w6.state_dict())
    loss_w6, _ = model_w6.compute_loss(x, y, grid_h=9, grid_w=9)
    loss_w3, _ = model_w3.compute_loss(x, y, grid_h=9, grid_w=9)
    assert torch.allclose(loss_w6, loss_w3)
    loss_w6.backward()
    loss_w3.backward()
    assert model_w6.h_init.grad is not None and model_w3.h_init.grad is not None
    assert not torch.allclose(model_w6.h_init.grad, model_w3.h_init.grad)

    # With 1-step detachment, fast-channel decay rates receive zero task gradient
    model_1step = TinyRecursiveModel(vocab_size=12, bptt_window=1)
    loss_1step, _ = model_1step.compute_loss(x, y, grid_h=9, grid_w=9)
    loss_1step.backward()
    assert model_1step.log_alpha_c.grad is not None
    assert model_1step.log_alpha_c.grad[:64].norm().item() == 0.0

    # Replayed init_h stays detached and compute_loss_and_state returns detached final_h
    model.zero_grad(set_to_none=True)
    replay_h = torch.randn(4, 9, 9, model.dim, requires_grad=True)
    loss_rep, _, final_h = model.compute_loss_and_state(
        x, y, grid_h=9, grid_w=9, init_h=replay_h, fp_weight=0.20
    )
    assert not final_h.requires_grad
    loss_rep.backward()
    assert model.h_init.grad is None
    assert replay_h.grad is None
    assert model.log_alpha_c.grad is not None
    assert model.log_alpha_c.grad[:64].norm().item() > 0.0


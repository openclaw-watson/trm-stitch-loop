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


def test_rmsnorm_fused_matches_reference_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    import src.model as model_mod

    torch.manual_seed(0)
    dim = 128
    eps = 1e-6
    norm_layer = model_mod.RMSNorm(dim=dim, eps=eps)
    with torch.no_grad():
        norm_layer.weight.copy_(torch.randn(dim))

    x_ref = torch.randn(4, 36, dim, requires_grad=True)
    x_fused = x_ref.detach().clone().requires_grad_(True)
    x_fallback = x_ref.detach().clone().requires_grad_(True)

    # Reference 6-op formula
    ref_out = x_ref * x_ref.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt() * norm_layer.weight
    ref_out.sum().backward()
    ref_x_grad = x_ref.grad.detach().clone()
    ref_w_grad = norm_layer.weight.grad.detach().clone()

    # Fused path (when available on torch >= 2.4)
    if hasattr(torch.nn.functional, "rms_norm"):
        norm_layer.zero_grad()
        fused_out = norm_layer(x_fused)
        assert torch.allclose(fused_out, ref_out, atol=1e-5, rtol=1e-5)
        fused_out.sum().backward()
        assert torch.allclose(x_fused.grad, ref_x_grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(norm_layer.weight.grad, ref_w_grad, atol=1e-5, rtol=1e-5)

    # Fallback path (torch 2.3.x compatibility)
    monkeypatch.setattr(model_mod, "_HAS_FUSED_RMS_NORM", False)
    norm_layer.zero_grad()
    fallback_out = norm_layer(x_fallback)
    assert torch.allclose(fallback_out, ref_out, atol=1e-5, rtol=1e-5)
    fallback_out.sum().backward()
    assert torch.allclose(x_fallback.grad, ref_x_grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(norm_layer.weight.grad, ref_w_grad, atol=1e-5, rtol=1e-5)


def test_compute_loss_gradients_finite_and_predict_batch_inference_mode() -> None:
    torch = pytest.importorskip("torch")
    from src.infer import predict_batch
    from src.model import TinyRecursiveModel

    torch.manual_seed(123)
    spec = TASK_SPECS["sudoku6"]
    model = TinyRecursiveModel(vocab_size=spec.vocab_size, seq_len=spec.seq_len)
    x = torch.randint(0, spec.vocab_size, (4, spec.seq_len))
    y = torch.randint(0, spec.vocab_size, (4, spec.seq_len))

    loss, _ = model.compute_loss(x, y)
    assert torch.isfinite(loss)
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"

    model.eval()
    preds, meta = predict_batch(model, x, spec=spec, batch_size=64)
    assert preds.shape == x.shape
    assert "mean_exit_steps" in meta
    assert meta["max_steps"] == 8


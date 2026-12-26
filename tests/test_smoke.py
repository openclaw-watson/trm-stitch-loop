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


def test_eval_spatial_fusion_equivalence_and_cache_modes() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(123)
    configs = [
        ("sudoku6", 128, (2, 3), "full"),
        ("arc_mini", 128, None, "full"),
        ("maze", 96, None, "full"),
        ("maze", 128, None, "grouped"),
    ]

    for task_name, dim, box_shape, expected_mode in configs:
        spec = TASK_SPECS[task_name]
        model = TinyRecursiveModel(
            vocab_size=spec.vocab_size,
            seq_len=spec.seq_len,
            dim=dim,
            depth=2,
            grid_h=spec.grid_h,
            grid_w=spec.grid_w,
            box_shape=box_shape,
            ema_alpha_min=0.5,
            ema_alpha_max=0.5,
            ema_alpha_eval=0.5,
        )
        # Set non-zero dwconv bias to ensure bias fusion is verified
        with torch.no_grad():
            for block in model.net.blocks:
                assert block.dwconv.bias is not None
                block.dwconv.bias.normal_(std=0.1)

        keys_before = set(model.state_dict().keys())

        x = torch.randint(0, spec.vocab_size, (4, spec.seq_len))
        x_emb = model.token_emb(x) + model._pos_emb()
        h0 = model.init_state(x.size(0), x.device)

        # Unfused train-mode forward
        model.train()
        with torch.no_grad():
            h_train, logits_train, halt_train = model.forward_step(x_emb, h0)

        # Fused eval-mode forward (inference_mode + no_grad)
        model.eval()
        with torch.inference_mode():
            h_eval, logits_eval, halt_eval = model.forward_step(x_emb, h0)

        assert torch.allclose(h_train, h_eval, atol=1e-5, rtol=1e-5), f"{task_name} dim={dim} h mismatch"
        assert torch.allclose(logits_train, logits_eval, atol=1e-5, rtol=1e-5), f"{task_name} dim={dim} logits mismatch"
        assert torch.allclose(halt_train, halt_eval, atol=1e-5, rtol=1e-5), f"{task_name} dim={dim} halt mismatch"

        for block in model.net.blocks:
            assert block._fused_spatial_mode == expected_mode
            assert block._fused_spatial_weight is not None

        # Cached tensors must not leak into state_dict()
        assert set(model.state_dict().keys()) == keys_before

        # Gradients enabled in eval mode should fall back to unfused path and allow backward
        x_emb_grad = x_emb.detach().requires_grad_(True)
        h_grad, logits_grad, _ = model.forward_step(x_emb_grad, h0.detach())
        assert torch.allclose(logits_train, logits_grad.detach(), atol=1e-5, rtol=1e-5)
        logits_grad.sum().backward()
        assert x_emb_grad.grad is not None


def test_eval_spatial_fusion_cache_invalidation() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(456)
    spec = TASK_SPECS["sudoku6"]
    model = TinyRecursiveModel(
        vocab_size=spec.vocab_size,
        seq_len=spec.seq_len,
        dim=128,
        depth=2,
        grid_h=spec.grid_h,
        grid_w=spec.grid_w,
        box_shape=(2, 3),
        ema_alpha_min=0.5,
        ema_alpha_max=0.5,
        ema_alpha_eval=0.5,
    )
    x = torch.randint(0, spec.vocab_size, (4, spec.seq_len))
    x_emb = model.token_emb(x) + model._pos_emb()
    h0 = model.init_state(x.size(0), x.device)

    # 1. Build cache in eval mode
    model.eval()
    with torch.inference_mode():
        _, logits_before, _ = model.forward_step(x_emb, h0)
    assert all(b._fused_spatial_weight is not None for b in model.net.blocks)

    # 2. Switching to train() clears the cache; weight update produces matching new eval outputs
    model.train()
    assert all(b._fused_spatial_weight is None for b in model.net.blocks)

    with torch.no_grad():
        for block in model.net.blocks:
            block.row_weight.add_(0.2)
            assert block.box_weight is not None
            block.box_weight.sub_(0.15)
            block.dwconv.weight.add_(0.1)
        _, logits_train_after, _ = model.forward_step(x_emb, h0)

    model.eval()
    with torch.inference_mode():
        _, logits_eval_after, _ = model.forward_step(x_emb, h0)

    assert not torch.allclose(logits_before, logits_eval_after, atol=1e-4)
    assert torch.allclose(logits_train_after, logits_eval_after, atol=1e-5, rtol=1e-5)

    # 3. In-place parameter update while staying in eval mode invalidates via _version
    with torch.no_grad():
        model.net.blocks[0].col_weight.add_(0.25)
    model.train()
    with torch.no_grad():
        _, logits_train_v2, _ = model.forward_step(x_emb, h0)
    # Re-populate cache, then mutate in eval mode without calling train()
    model.eval()
    with torch.inference_mode():
        _, logits_eval_v2_ref, _ = model.forward_step(x_emb, h0)
    assert torch.allclose(logits_train_v2, logits_eval_v2_ref, atol=1e-5, rtol=1e-5)

    with torch.no_grad():
        model.net.blocks[0].col_weight.sub_(0.25)
    with torch.inference_mode():
        _, logits_eval_v3, _ = model.forward_step(x_emb, h0)
    assert torch.allclose(logits_eval_after, logits_eval_v3, atol=1e-5, rtol=1e-5)

    # 4. load_state_dict in eval mode clears cache and rebuilds accurately
    saved_state = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        model.net.blocks[0].row_weight.zero_()
    with torch.inference_mode():
        _, logits_zeroed, _ = model.forward_step(x_emb, h0)
    assert not torch.allclose(logits_eval_after, logits_zeroed, atol=1e-4)

    model.load_state_dict(saved_state)
    assert all(b._fused_spatial_weight is None for b in model.net.blocks)
    with torch.inference_mode():
        _, logits_restored, _ = model.forward_step(x_emb, h0)
    assert torch.allclose(logits_eval_after, logits_restored, atol=1e-5, rtol=1e-5)

    # 5. dtype change in eval mode rebuilds cache without error
    model_f64 = model.double()
    x_emb_f64 = x_emb.double()
    h0_f64 = h0.double()
    with torch.inference_mode():
        _, logits_f64, _ = model_f64.forward_step(x_emb_f64, h0_f64)
    assert logits_f64.dtype == torch.float64
    assert torch.allclose(logits_eval_after.double(), logits_f64, atol=1e-5, rtol=1e-5)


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


def test_rope_axial_attention_multi_shape_and_gradients() -> None:
    torch = pytest.importorskip("torch")
    from src.model import AxialRoPESelfAttention2D, TinyRecursiveModel

    torch.manual_seed(0)
    model = TinyRecursiveModel(vocab_size=12, dim=128, depth=2, n_sup_steps=2)
    axial_modules = [m for m in model.modules() if isinstance(m, AxialRoPESelfAttention2D)]
    assert len(axial_modules) >= 1

    # Verify dynamic 2D RoPE works across multiple square and rectangular shapes
    # with finite losses and finite gradients during training.
    for grid_h, grid_w in [(8, 8), (9, 9), (15, 15), (7, 13)]:
        model.train()
        model.zero_grad(set_to_none=True)
        seq_len = grid_h * grid_w
        x = torch.randint(0, 12, (2, seq_len))
        y = torch.randint(0, 12, (2, seq_len))
        loss, _ = model.compute_loss(x, y, grid_h=grid_h, grid_w=grid_w, n_sup_steps=2)
        assert torch.isfinite(loss), f"Non-finite loss on {grid_h}x{grid_w}"
        loss.backward()

        for mod in axial_modules:
            for name, param in mod.named_parameters():
                assert param.grad is not None, f"Missing grad for {name} on {grid_h}x{grid_w}"
                assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name} on {grid_h}x{grid_w}"
                assert param.grad.abs().sum().item() > 0.0, f"Zero grad for {name} on {grid_h}x{grid_w}"

        model.eval()
        preds, exits = model.predict(x, grid_h=grid_h, grid_w=grid_w, max_steps=3, min_steps=2)
        assert preds.shape == (2, seq_len)
        assert exits.shape == (2,)


def test_rope_axial_attention_is_position_sensitive() -> None:
    torch = pytest.importorskip("torch")
    from src.model import AxialRoPESelfAttention2D

    torch.manual_seed(7)
    attn = AxialRoPESelfAttention2D(dim=64, attn_dim=32, num_heads=4)
    h = torch.randn(1, 5, 7, 64)
    # Permute two columns in the middle of a row; unlike uniform mean pooling,
    # 2D RoPE axial attention must respond to the relative position change.
    h_perm = h.clone()
    h_perm[:, :, [1, 4], :] = h[:, :, [4, 1], :]

    out = attn(h)
    out_perm = attn(h_perm)
    assert out.shape == h.shape
    # Check an unswapped cell (e.g., col 0): its relative offsets to cols 1 and 4 changed
    assert not torch.allclose(out[:, :, 0, :], out_perm[:, :, 0, :], atol=1e-5)


def test_rope_axial_attention_caches_frequencies_dynamically() -> None:
    torch = pytest.importorskip("torch")
    from src.model import AxialRoPESelfAttention2D

    torch.manual_seed(11)
    attn = AxialRoPESelfAttention2D(dim=64, attn_dim=32, num_heads=4)
    assert len(attn._cis_cache) == 0

    h1 = torch.randn(2, 8, 8, 64)
    out1 = attn(h1)
    assert len(attn._cis_cache) == 1
    out2 = attn(h1)
    assert len(attn._cis_cache) == 1
    assert torch.allclose(out1, out2)

    # Arbitrary rectangular shape adds distinct H and W entries dynamically
    h_rect = torch.randn(2, 7, 13, 64)
    out_rect = attn(h_rect)
    assert out_rect.shape == h_rect.shape
    assert len(attn._cis_cache) == 3

    # Cache must not leak into state_dict (strictly ephemeral, zero fixed grid buffers)
    assert all("cis" not in k for k in attn.state_dict().keys())


def test_predict_batch_perimeter_min_steps_and_peak_conf_fallback() -> None:
    torch = pytest.importorskip("torch")
    from src.infer import predict_batch
    from src.model import TinyRecursiveModel

    model = TinyRecursiveModel(vocab_size=6, dim=32, depth=1)
    model.eval()
    for gh, gw, expected_min in [(4, 4, 3), (8, 8, 4), (9, 9, 4), (15, 15, 7)]:
        x = torch.randint(0, 6, (2, gh * gw))
        preds, meta = predict_batch(model, x, grid_h=gh, grid_w=gw, batch_size=2)
        assert preds.shape == (2, gh * gw)
        assert meta["min_steps"] == expected_min
        assert meta["conf_threshold"] == pytest.approx(0.55)
        assert meta["halt_threshold"] == pytest.approx(0.85)

    class PeakConfModel(TinyRecursiveModel):
        """Emits a high-confidence peak at step 4 then drifts to low confidence later."""

        def __init__(self) -> None:
            super().__init__(vocab_size=4, dim=16, depth=1)
            self._step = 0

        def forward_step(
            self,
            x_emb: torch.Tensor,
            h: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            self._step += 1
            bsz, gh, gw, _ = x_emb.shape
            logits = torch.zeros(bsz, gh, gw, self.vocab_size, device=x_emb.device)
            if self._step == 4:
                # Peak min_cell_conf (~0.52, below 0.55 gate so it continues to max_steps)
                logits[..., 2] = 1.18
            else:
                # Lower confidence drifted prediction
                logits[..., 1] = 0.20
            halt_logit = torch.full((bsz,), -10.0, device=x_emb.device)
            return h.detach(), logits, halt_logit

    peak_model = PeakConfModel()
    peak_model.eval()
    x_small = torch.zeros(2, 16, dtype=torch.long)
    preds, exits = peak_model.predict(
        x_small,
        grid_h=4,
        grid_w=4,
        max_steps=6,
        min_steps=3,
        patience=2,
        conf_threshold=0.55,
    )
    assert exits.tolist() == [6, 6]
    assert torch.all(preds == 2)




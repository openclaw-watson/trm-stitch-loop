"""Unit tests for factored precomputed input and state projection in TinyRecursiveModel."""

from __future__ import annotations

import pytest


def test_factored_projection_algebraic_equivalence_forward_and_gradients() -> None:
    """Simplified input path _project_input(x_emb) + in_proj_h(h) matches x_norm(x_emb) + in_proj_h(h)."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(0)
    dim = 96
    model = TinyRecursiveModel(vocab_size=10, dim=dim, depth=2, alpha_jitter_std=0.0)
    assert not hasattr(model, "in_proj_x")

    x_emb_a = torch.randn(4, 9, 9, dim, requires_grad=True)
    h_a = torch.randn(4, 9, 9, dim, requires_grad=True)
    x_emb_b = x_emb_a.detach().clone().requires_grad_(True)
    h_b = h_a.detach().clone().requires_grad_(True)

    # Precomputed input helper forward
    out_factored = model._project_input(x_emb_a) + model.in_proj_h(h_a)
    # Direct reference forward
    out_direct = model.x_norm(x_emb_b) + model.in_proj_h(h_b)

    max_fwd_diff = (out_factored - out_direct).abs().max().item()
    assert max_fwd_diff < 1e-6, f"Expected float32 forward diff < 1e-6, got {max_fwd_diff}"

    # Verify backward gradient equivalence w.r.t. inputs and projection weights
    grad_out = torch.randn_like(out_factored) / out_factored.numel()
    model.zero_grad(set_to_none=True)

    out_factored.backward(grad_out)
    grad_wh_factored = model.in_proj_h.weight.grad.detach().clone()
    grad_xnorm_factored = model.x_norm.weight.grad.detach().clone()
    grad_x_factored = x_emb_a.grad.detach().clone()
    grad_h_factored = h_a.grad.detach().clone()

    model.zero_grad(set_to_none=True)
    out_direct.backward(grad_out)
    grad_wh_direct = model.in_proj_h.weight.grad.detach().clone()
    grad_xnorm_direct = model.x_norm.weight.grad.detach().clone()
    grad_x_direct = x_emb_b.grad.detach().clone()
    grad_h_direct = h_b.grad.detach().clone()

    assert torch.allclose(grad_wh_factored, grad_wh_direct, atol=1e-6)
    assert torch.allclose(grad_xnorm_factored, grad_xnorm_direct, atol=1e-6)
    assert torch.allclose(grad_x_factored, grad_x_direct, atol=1e-6)
    assert torch.allclose(grad_h_factored, grad_h_direct, atol=1e-6)


def test_factored_projection_parameter_count_and_weight_decay_groups() -> None:
    """Input norm + state projection total dim + dim^2 params and sort cleanly into decay vs no-decay groups."""
    pytest.importorskip("torch")
    from src.model import TinyRecursiveModel
    from src.train import _build_optimizer

    dim = 96
    model = TinyRecursiveModel(vocab_size=10, dim=dim, depth=2)
    assert not hasattr(model, "in_proj_x")
    added_params = (
        sum(p.numel() for p in model.x_norm.parameters())
        + sum(p.numel() for p in model.in_proj_h.parameters())
    )
    assert added_params == dim + dim * dim == 9_312
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params == 116_075
    assert total_params < 150_000

    optimizer = _build_optimizer(model, lr=3e-3, weight_decay=0.05)
    decay_ids = {id(p) for p in optimizer.param_groups[0]["params"]}
    no_decay_ids = {id(p) for p in optimizer.param_groups[1]["params"]}

    assert id(model.in_proj_h.weight) in decay_ids
    assert id(model.x_norm.weight) in no_decay_ids


def test_precomputed_vs_fallback_parity_in_steps_and_predict() -> None:
    """Precomputed x_proj path matches on-the-fly fallback across strm_step, forward_step, loss, and predict."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(17)
    model = TinyRecursiveModel(vocab_size=6, dim=32, depth=2, n_sup_steps=4, alpha_jitter_std=0.0)
    model.eval()

    bsz, gh, gw = 4, 6, 6
    x = torch.randint(0, 6, (bsz, gh * gw))
    x_emb = model.token_emb(x.view(bsz, gh, gw))
    x_proj = model._project_input(x_emb)
    h = model.init_state(bsz, gh, gw, x.device)

    # 1) _strm_step_with_cand & strm_step & forward_step parity
    h_next_fb, h_cand_fb = model._strm_step_with_cand(x_emb, h)
    h_next_pre, h_cand_pre = model._strm_step_with_cand(x_emb, h, x_proj=x_proj)
    assert torch.allclose(h_next_fb, h_next_pre, atol=1e-6)
    assert torch.allclose(h_cand_fb, h_cand_pre, atol=1e-6)

    assert torch.allclose(model.strm_step(x_emb, h), model.strm_step(x_emb, h, x_proj=x_proj), atol=1e-6)

    h_fb, logits_fb, halt_fb = model.forward_step(x_emb, h)
    h_pre, logits_pre, halt_pre = model.forward_step(x_emb, h, x_proj=x_proj)
    assert torch.allclose(h_fb, h_pre, atol=1e-6)
    assert torch.allclose(logits_fb, logits_pre, atol=1e-6)
    assert torch.allclose(halt_fb, halt_pre, atol=1e-6)

    # 2) predict parity with active-item compaction (force fallback via subclass overriding forward_step)
    class FallbackForwardStepModel(TinyRecursiveModel):
        def forward_step(
            self,
            x_emb: torch.Tensor,
            h: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return super().forward_step(x_emb, h)

    fallback_model = FallbackForwardStepModel(vocab_size=6, dim=32, depth=2, n_sup_steps=4, alpha_jitter_std=0.0)
    fallback_model.load_state_dict(model.state_dict())
    fallback_model.eval()

    # Use patience=1, min_steps=2, max_steps=8 so early halting & compaction exercise x_proj[keep]
    preds_pre, exits_pre, stats_pre = model.predict(
        x,
        grid_h=gh,
        grid_w=gw,
        max_steps=8,
        min_steps=2,
        patience=1,
        fallback_patience=2,
        track_peak_conf=True,
        return_stats=True,
    )
    preds_fb, exits_fb, stats_fb = fallback_model.predict(
        x,
        grid_h=gh,
        grid_w=gw,
        max_steps=8,
        min_steps=2,
        patience=1,
        fallback_patience=2,
        track_peak_conf=True,
        return_stats=True,
    )
    assert torch.equal(preds_pre, preds_fb)
    assert torch.equal(exits_pre, exits_fb)
    assert stats_pre == stats_fb


def test_predict_precomputes_x_proj_once_and_compacts_active_items() -> None:
    """Verify predict invokes _project_input exactly once per call and compacts x_proj when items halt early."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(23)
    model = TinyRecursiveModel(vocab_size=5, dim=24, depth=1, alpha_jitter_std=0.0)
    model.eval()

    proj_calls = 0
    orig_project_input = model._project_input

    def counting_project_input(x_emb: torch.Tensor) -> torch.Tensor:
        nonlocal proj_calls
        proj_calls += 1
        return orig_project_input(x_emb)

    model._project_input = counting_project_input  # type: ignore[method-assign]
    x = torch.randint(0, 5, (6, 25))
    preds, exits = model.predict(x, grid_h=5, grid_w=5, max_steps=8, min_steps=2, patience=1)
    assert proj_calls == 1
    assert preds.shape == (6, 25)
    assert exits.shape == (6,)


def test_compute_loss_precomputes_x_proj_once_with_identical_gradients() -> None:
    """compute_loss_and_state precomputes x_proj once and matches fallback loss & gradients."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    class FallbackStepModel(TinyRecursiveModel):
        def _strm_step_with_cand(self, x_emb: torch.Tensor, h: torch.Tensor):
            return super()._strm_step_with_cand(x_emb, h)

    torch.manual_seed(31)
    model_pre = TinyRecursiveModel(vocab_size=6, dim=32, depth=1, n_sup_steps=4, alpha_jitter_std=0.0)
    model_fb = FallbackStepModel(vocab_size=6, dim=32, depth=1, n_sup_steps=4, alpha_jitter_std=0.0)
    model_fb.load_state_dict(model_pre.state_dict())

    proj_calls = 0
    orig_proj = model_pre._project_input

    def counting_proj(x_emb: torch.Tensor) -> torch.Tensor:
        nonlocal proj_calls
        proj_calls += 1
        return orig_proj(x_emb)

    model_pre._project_input = counting_proj  # type: ignore[method-assign]

    x = torch.randint(0, 6, (4, 25))
    y = torch.randint(0, 6, (4, 25))

    loss_pre, _, h_pre = model_pre.compute_loss_and_state(x, y, grid_h=5, grid_w=5, fp_weight=0.2)
    loss_pre.backward()
    assert proj_calls == 1

    loss_fb, _, h_fb = model_fb.compute_loss_and_state(x, y, grid_h=5, grid_w=5, fp_weight=0.2)
    loss_fb.backward()

    assert torch.allclose(loss_pre, loss_fb, atol=1e-6)
    assert torch.allclose(h_pre, h_fb, atol=1e-6)
    assert not hasattr(model_pre, "in_proj_x")
    assert model_pre.in_proj_h.weight.grad is not None
    assert model_pre.x_norm.weight.grad is not None
    for (name, p_pre), (_, p_fb) in zip(model_pre.named_parameters(), model_fb.named_parameters()):
        if p_pre.grad is None or p_fb.grad is None:
            assert p_pre.grad is None and p_fb.grad is None, f"Grad presence mismatch for {name}"
        else:
            assert torch.allclose(p_pre.grad, p_fb.grad, atol=1e-5), f"Grad mismatch for {name}"


@pytest.mark.parametrize("grid_h,grid_w", [(6, 6), (8, 8), (9, 9), (15, 15), (7, 13)])
def test_factored_projection_zero_shot_resolution_invariance(grid_h: int, grid_w: int) -> None:
    """Single model trained on 9x9 transfers zero-shot to arbitrary (H, W) grids with finite outputs."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(99)
    model = TinyRecursiveModel(vocab_size=8, dim=48, depth=2, n_sup_steps=2)
    x_train = torch.randint(0, 8, (2, 81))
    y_train = torch.randint(0, 8, (2, 81))
    loss, _ = model.compute_loss(x_train, y_train, grid_h=9, grid_w=9)
    assert torch.isfinite(loss)
    loss.backward()
    assert not hasattr(model, "in_proj_x")
    assert model.in_proj_h.weight.grad is not None and torch.isfinite(model.in_proj_h.weight.grad).all()
    assert model.x_norm.weight.grad is not None and torch.isfinite(model.x_norm.weight.grad).all()

    model.eval()
    x_eval = torch.randint(0, 8, (2, grid_h * grid_w))
    preds, exits = model.predict(x_eval, grid_h=grid_h, grid_w=grid_w, max_steps=4, min_steps=2)
    assert preds.shape == (2, grid_h * grid_w)
    assert exits.shape == (2,)
    assert torch.all((preds >= 0) & (preds < 8))


def test_shared_row_col_projections_and_optimizer_deduplication() -> None:
    """Blocks share row_proj and col_proj, deduplicate params accurately, and assign each unique param once."""
    torch = pytest.importorskip("torch")
    from src.model import SpatialConvBlock, TinyRecursiveModel
    from src.train import _build_optimizer

    # 1) Shared modules across blocks in TinyRecursiveModel
    model_sudoku = TinyRecursiveModel(vocab_size=10, dim=96, depth=2)
    model_maze = TinyRecursiveModel(vocab_size=5, dim=96, depth=2)
    model_arc = TinyRecursiveModel(vocab_size=12, dim=96, depth=2)

    b0, b1 = model_sudoku.net.blocks[0], model_sudoku.net.blocks[1]
    assert b0.row_proj is b1.row_proj
    assert b0.col_proj is b1.col_proj
    assert b0.row_proj is not b0.col_proj

    # 2) Exact deduplicated parameter counts across all four benchmark tasks
    p_sudoku = sum(p.numel() for p in model_sudoku.parameters())
    p_maze = sum(p.numel() for p in model_maze.parameters())
    p_arc = sum(p.numel() for p in model_arc.parameters())
    assert p_sudoku == 116_075
    assert p_maze == 115_350
    assert p_arc == 116_365
    assert (p_sudoku + p_maze + p_maze + p_arc) // 4 == 115_785

    # Verify parameter count is strictly less than naive per-block sum by 2 * dim^2
    naive_block_params = sum(p.numel() for b in model_sudoku.net.blocks for p in b.parameters())
    dedup_block_params = sum(p.numel() for p in model_sudoku.net.blocks.parameters())
    assert naive_block_params - dedup_block_params == 2 * 96 * 96

    # 3) _build_optimizer assigns every unique trainable parameter to exactly one decay group
    optimizer = _build_optimizer(model_sudoku, lr=3e-3, weight_decay=0.05)
    decay_list = optimizer.param_groups[0]["params"]
    no_decay_list = optimizer.param_groups[1]["params"]
    all_grouped = decay_list + no_decay_list
    all_grouped_ids = [id(p) for p in all_grouped]
    assert len(all_grouped_ids) == len(set(all_grouped_ids)), "Duplicate parameters found in optimizer groups"

    unique_trainable_ids = {id(p) for p in model_sudoku.parameters() if p.requires_grad}
    assert set(all_grouped_ids) == unique_trainable_ids
    assert sum(1 for p in decay_list if p is b0.row_proj.weight) == 1
    assert sum(1 for p in decay_list if p is b0.col_proj.weight) == 1
    assert id(b0.row_proj.weight) not in {id(p) for p in no_decay_list}
    assert id(b0.col_proj.weight) not in {id(p) for p in no_decay_list}

    # 4) Standalone SpatialConvBlock creates its own independent row_proj and col_proj when omitted
    standalone_a = SpatialConvBlock(dim=32)
    standalone_b = SpatialConvBlock(dim=32)
    assert standalone_a.row_proj is not standalone_b.row_proj
    assert standalone_a.col_proj is not standalone_b.col_proj
    x = torch.randn(2, 5, 7, 32)
    out = standalone_a(x)
    assert out.shape == x.shape and torch.isfinite(out).all()

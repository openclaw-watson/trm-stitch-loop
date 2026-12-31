"""Unit tests for factored precomputed input and state projection in TinyRecursiveModel."""

from __future__ import annotations

import pytest


def test_factored_projection_algebraic_equivalence_forward_and_gradients() -> None:
    """Factored W_x(RMSNorm(x_emb)) + W_h(h) matches Linear(2D->D)(cat([RMSNorm(x_emb), h])) in forward & backward."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from src.model import TinyRecursiveModel

    torch.manual_seed(0)
    dim = 96
    model = TinyRecursiveModel(vocab_size=10, dim=dim, depth=2, alpha_jitter_std=0.0)

    # Build an unfactored reference Linear(2D -> D, bias=False) with identical concatenated weights [W_x | W_h]
    ref_proj = nn.Linear(2 * dim, dim, bias=False)
    with torch.no_grad():
        ref_proj.weight.copy_(torch.cat([model.in_proj_x.weight, model.in_proj_h.weight], dim=1))

    x_emb_a = torch.randn(4, 9, 9, dim, requires_grad=True)
    h_a = torch.randn(4, 9, 9, dim, requires_grad=True)
    x_emb_b = x_emb_a.detach().clone().requires_grad_(True)
    h_b = h_a.detach().clone().requires_grad_(True)

    # Factored forward
    out_factored = model._project_input(x_emb_a) + model.in_proj_h(h_a)
    # Unfactored concatenated forward
    x_norm_b = model.x_norm(x_emb_b)
    out_concat = ref_proj(torch.cat([x_norm_b, h_b], dim=-1))

    max_fwd_diff = (out_factored - out_concat).abs().max().item()
    assert max_fwd_diff < 1e-5, f"Expected float32 forward diff < 1e-5, got {max_fwd_diff}"

    # Verify backward gradient equivalence w.r.t. inputs and projection weights
    grad_out = torch.randn_like(out_factored) / out_factored.numel()
    model.zero_grad(set_to_none=True)
    ref_proj.zero_grad(set_to_none=True)

    out_factored.backward(grad_out)
    grad_wx_factored = model.in_proj_x.weight.grad.detach().clone()
    grad_wh_factored = model.in_proj_h.weight.grad.detach().clone()
    grad_xnorm_factored = model.x_norm.weight.grad.detach().clone()
    grad_x_factored = x_emb_a.grad.detach().clone()
    grad_h_factored = h_a.grad.detach().clone()

    model.zero_grad(set_to_none=True)
    out_concat.backward(grad_out)
    grad_wx_concat = ref_proj.weight.grad[:, :dim].detach().clone()
    grad_wh_concat = ref_proj.weight.grad[:, dim:].detach().clone()
    grad_xnorm_concat = model.x_norm.weight.grad.detach().clone()
    grad_x_concat = x_emb_b.grad.detach().clone()
    grad_h_concat = h_b.grad.detach().clone()

    assert torch.allclose(grad_wx_factored, grad_wx_concat, atol=1e-6)
    assert torch.allclose(grad_wh_factored, grad_wh_concat, atol=1e-6)
    assert torch.allclose(grad_xnorm_factored, grad_xnorm_concat, atol=1e-6)
    assert torch.allclose(grad_x_factored, grad_x_concat, atol=1e-6)
    assert torch.allclose(grad_h_factored, grad_h_concat, atol=1e-6)


def test_factored_projection_parameter_count_and_weight_decay_groups() -> None:
    """Added layers add dim + 2 * dim^2 params and sort cleanly into decay vs no-decay optimizer groups."""
    pytest.importorskip("torch")
    from src.model import TinyRecursiveModel
    from src.train import _build_optimizer

    dim = 96
    model = TinyRecursiveModel(vocab_size=10, dim=dim, depth=2)
    added_params = (
        sum(p.numel() for p in model.x_norm.parameters())
        + sum(p.numel() for p in model.in_proj_x.parameters())
        + sum(p.numel() for p in model.in_proj_h.parameters())
    )
    assert added_params == dim + 2 * dim * dim == 18_528
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params < 175_000

    optimizer = _build_optimizer(model, lr=3e-3, weight_decay=0.05)
    decay_ids = {id(p) for p in optimizer.param_groups[0]["params"]}
    no_decay_ids = {id(p) for p in optimizer.param_groups[1]["params"]}

    assert id(model.in_proj_x.weight) in decay_ids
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
    assert model_pre.in_proj_x.weight.grad is not None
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
    assert model.in_proj_x.weight.grad is not None and torch.isfinite(model.in_proj_x.weight.grad).all()
    assert model.in_proj_h.weight.grad is not None and torch.isfinite(model.in_proj_h.weight.grad).all()
    assert model.x_norm.weight.grad is not None and torch.isfinite(model.x_norm.weight.grad).all()

    model.eval()
    x_eval = torch.randint(0, 8, (2, grid_h * grid_w))
    preds, exits = model.predict(x_eval, grid_h=grid_h, grid_w=grid_w, max_steps=4, min_steps=2)
    assert preds.shape == (2, grid_h * grid_w)
    assert exits.shape == (2,)
    assert torch.all((preds >= 0) & (preds < 8))


def test_eval_fast_path_parity_folded_gate_and_halt_head_skip() -> None:
    """Fused eval path matches fallback bit-for-bit with open global gate and skips halt_head when unset."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    class FallbackForwardStepModel(TinyRecursiveModel):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.forward_step_calls = 0

        def forward_step(
            self,
            x_emb: torch.Tensor,
            h: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            self.forward_step_calls += 1
            return super().forward_step(x_emb, h)

    torch.manual_seed(41)
    model = TinyRecursiveModel(vocab_size=8, dim=32, depth=2, n_sup_steps=4, alpha_jitter_std=0.0)
    with torch.no_grad():
        b0 = model.net.blocks[0]
        assert b0.global_attn_gate is not None
        b0.global_attn_gate.uniform_(-0.75, 0.75)

    fallback_model = FallbackForwardStepModel(
        vocab_size=8, dim=32, depth=2, n_sup_steps=4, alpha_jitter_std=0.0
    )
    fallback_model.load_state_dict(model.state_dict())

    model.eval()
    fallback_model.eval()

    x = torch.randint(0, 8, (6, 81))
    h_init_before = model.h_init.detach().clone()

    # Track halt_head invocations via a forward hook
    halt_calls = 0

    def count_halt_hook(_module, _inputs, _output) -> None:
        nonlocal halt_calls
        halt_calls += 1

    hook_handle = model.halt_head.register_forward_hook(count_halt_hook)
    try:
        # 1) halt_threshold=None: halt_head is skipped; outputs match fallback bit-for-bit
        preds_fast, exits_fast, stats_fast = model.predict(
            x,
            grid_h=9,
            grid_w=9,
            max_steps=8,
            min_steps=2,
            patience=1,
            conf_threshold=0.70,
            fallback_patience=3,
            track_peak_conf=True,
            return_stats=True,
        )
        preds_fb, exits_fb, stats_fb = fallback_model.predict(
            x,
            grid_h=9,
            grid_w=9,
            max_steps=8,
            min_steps=2,
            patience=1,
            conf_threshold=0.70,
            fallback_patience=3,
            track_peak_conf=True,
            return_stats=True,
        )
        assert halt_calls == 0
        assert fallback_model.forward_step_calls > 0
        assert torch.equal(preds_fast, preds_fb)
        assert torch.equal(exits_fast, exits_fb)
        assert stats_fast == stats_fb
        assert torch.equal(model.h_init, h_init_before)
        assert list(model.buffers()) == []

        # 2) halt_threshold set: halt_head runs and outputs still match fallback bit-for-bit
        preds_fast_h, exits_fast_h, stats_fast_h = model.predict(
            x,
            grid_h=9,
            grid_w=9,
            max_steps=8,
            min_steps=2,
            patience=1,
            halt_threshold=0.50,
            conf_threshold=0.70,
            fallback_patience=3,
            track_peak_conf=True,
            return_stats=True,
        )
        preds_fb_h, exits_fb_h, stats_fb_h = fallback_model.predict(
            x,
            grid_h=9,
            grid_w=9,
            max_steps=8,
            min_steps=2,
            patience=1,
            halt_threshold=0.50,
            conf_threshold=0.70,
            fallback_patience=3,
            track_peak_conf=True,
            return_stats=True,
        )
        assert halt_calls > 0
        assert torch.equal(preds_fast_h, preds_fb_h)
        assert torch.equal(exits_fast_h, exits_fb_h)
        assert stats_fast_h == stats_fb_h
        assert torch.equal(model.h_init, h_init_before)
        assert list(model.buffers()) == []
    finally:
        hook_handle.remove()


@pytest.mark.parametrize(
    "axial_kernel,use_global_attn",
    [(0, True), (7, False), (7, True)],
)
def test_standalone_spatial_conv_block_eval_does_not_mutate_input(
    axial_kernel: int,
    use_global_attn: bool,
) -> None:
    """Standalone SpatialConvBlock.eval()(x) preserves caller-owned x and keeps zero registered buffers."""
    torch = pytest.importorskip("torch")
    from src.model import SpatialConvBlock

    torch.manual_seed(53)
    block = SpatialConvBlock(dim=24, axial_kernel=axial_kernel, use_global_attn=use_global_attn)
    if block.global_attn_gate is not None:
        with torch.no_grad():
            block.global_attn_gate.fill_(0.4)
    block.eval()

    x = torch.randn(2, 9, 9, 24)
    x_orig = x.clone()
    with torch.inference_mode():
        out = block(x)
    assert torch.equal(x, x_orig)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    assert list(block.buffers()) == []


def test_training_gradients_unchanged_with_open_global_gate() -> None:
    """Training mode stays out-of-place and produces identical loss and gradients against fallback."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    class FallbackStepModel(TinyRecursiveModel):
        def _strm_step_with_cand(self, x_emb: torch.Tensor, h: torch.Tensor):
            return super()._strm_step_with_cand(x_emb, h)

    torch.manual_seed(67)
    model_a = TinyRecursiveModel(vocab_size=6, dim=32, depth=2, n_sup_steps=3, alpha_jitter_std=0.0)
    with torch.no_grad():
        assert model_a.net.blocks[0].global_attn_gate is not None
        model_a.net.blocks[0].global_attn_gate.fill_(0.3)

    model_b = FallbackStepModel(vocab_size=6, dim=32, depth=2, n_sup_steps=3, alpha_jitter_std=0.0)
    model_b.load_state_dict(model_a.state_dict())

    model_a.train()
    model_b.train()

    x = torch.randint(0, 6, (4, 36))
    y = torch.randint(0, 6, (4, 36))

    loss_a, _, h_a = model_a.compute_loss_and_state(x, y, grid_h=6, grid_w=6, fp_weight=0.2)
    loss_a.backward()

    loss_b, _, h_b = model_b.compute_loss_and_state(x, y, grid_h=6, grid_w=6, fp_weight=0.2)
    loss_b.backward()

    assert torch.allclose(loss_a, loss_b, atol=1e-6)
    assert torch.allclose(h_a, h_b, atol=1e-6)
    assert list(model_a.buffers()) == []
    for (name, p_a), (_, p_b) in zip(model_a.named_parameters(), model_b.named_parameters()):
        if p_a.grad is None or p_b.grad is None:
            assert p_a.grad is None and p_b.grad is None, f"Grad presence mismatch for {name}"
        else:
            assert torch.allclose(p_a.grad, p_b.grad, atol=1e-5), f"Grad mismatch for {name}"


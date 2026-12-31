"""Unit tests for eval buffer release, norm weight folding, and token-gated oneDNN MLP fusion."""

from __future__ import annotations

import pytest


def _randomize_norms_and_gates(model) -> None:
    import torch

    with torch.no_grad():
        model.x_norm.weight.uniform_(0.5, 1.5)
        model.net.final_norm.weight.uniform_(0.5, 1.5)
        for block in model.net.blocks:
            block.norm_spatial.weight.uniform_(0.5, 1.5)
            block.norm_channel.weight.uniform_(0.5, 1.5)
            block.row_gate.uniform_(-0.75, 0.75)
            block.col_gate.uniform_(-0.75, 0.75)
            if block.wide_gate is not None:
                block.wide_gate.uniform_(-0.75, 0.75)
            if block.global_attn_gate is not None:
                block.global_attn_gate.uniform_(-0.75, 0.75)


@pytest.mark.parametrize(
    "batch_size,grid_h,grid_w",
    [
        (8, 9, 9),      # 648 tokens (< 3072 -> eager-freed F.linear/F.gelu path)
        (16, 15, 15),   # 3600 tokens (>= 3072 -> oneDNN fused MLP path on CPU float32)
    ],
)
def test_eval_fast_path_matches_fallback_across_resolutions_and_token_gate(
    batch_size: int,
    grid_h: int,
    grid_w: int,
) -> None:
    """Folded eval path matches fallback across 9x9 and 15x15 grids with non-unit norms and open gates."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    class FallbackForwardStepModel(TinyRecursiveModel):
        def forward_step(
            self,
            x_emb: torch.Tensor,
            h: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return super().forward_step(x_emb, h)

    torch.manual_seed(101)
    model = TinyRecursiveModel(vocab_size=8, dim=32, depth=2, n_sup_steps=4, alpha_jitter_std=0.0)
    _randomize_norms_and_gates(model)

    fallback = FallbackForwardStepModel(vocab_size=8, dim=32, depth=2, n_sup_steps=4, alpha_jitter_std=0.0)
    fallback.load_state_dict(model.state_dict())

    model.eval()
    fallback.eval()

    x = torch.randint(0, 8, (batch_size, grid_h * grid_w))
    h_init_before = model.h_init.detach().clone()

    preds_fast, exits_fast, stats_fast = model.predict(
        x,
        grid_h=grid_h,
        grid_w=grid_w,
        max_steps=8,
        min_steps=2,
        patience=1,
        conf_threshold=0.70,
        fallback_patience=3,
        track_peak_conf=True,
        return_stats=True,
    )
    preds_fb, exits_fb, stats_fb = fallback.predict(
        x,
        grid_h=grid_h,
        grid_w=grid_w,
        max_steps=8,
        min_steps=2,
        patience=1,
        conf_threshold=0.70,
        fallback_patience=3,
        track_peak_conf=True,
        return_stats=True,
    )

    assert torch.equal(preds_fast, preds_fb)
    assert torch.equal(exits_fast, exits_fb)
    assert stats_fast == stats_fb
    assert torch.equal(model.h_init, h_init_before)
    assert list(model.buffers()) == []


@pytest.mark.parametrize(
    "batch_size,grid_h,grid_w",
    [
        (4, 9, 9),      # below _MKLDNN_MLP_MIN_TOKENS
        (16, 15, 15),   # at/above _MKLDNN_MLP_MIN_TOKENS
    ],
)
def test_spatial_conv_block_eval_cache_matches_train_forward(
    batch_size: int,
    grid_h: int,
    grid_w: int,
) -> None:
    """SpatialConvBlock folded eval path matches training-mode forward numerically and preserves caller x."""
    torch = pytest.importorskip("torch")
    from src.model import ResolutionInvariantNet

    torch.manual_seed(202)
    net = ResolutionInvariantNet(dim=32, depth=2, local_kernel=5)
    with torch.no_grad():
        net.final_norm.weight.uniform_(0.5, 1.5)
        for block in net.blocks:
            block.norm_spatial.weight.uniform_(0.5, 1.5)
            block.norm_channel.weight.uniform_(0.5, 1.5)
            block.row_gate.uniform_(-0.75, 0.75)
            block.col_gate.uniform_(-0.75, 0.75)
            if block.wide_gate is not None:
                block.wide_gate.uniform_(-0.75, 0.75)
            if block.global_attn_gate is not None:
                block.global_attn_gate.uniform_(-0.75, 0.75)

    x = torch.randn(batch_size, grid_h, grid_w, 32)
    x_orig = x.clone()

    net.train()
    with torch.no_grad():
        out_train = net(x)

    net.eval()
    with torch.inference_mode():
        eval_cache = [block._build_eval_cache() for block in net.blocks]
        out_eval_non_inplace = net._forward_eval(x, inplace_input=False, eval_block_cache=eval_cache)
        assert torch.equal(x, x_orig)
        out_eval_inplace = net._forward_eval(x.clone(), inplace_input=True, eval_block_cache=eval_cache)

    assert torch.allclose(out_eval_non_inplace, out_train, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_eval_inplace, out_train, atol=1e-5, rtol=1e-5)


def test_eval_fast_path_does_not_mutate_h_init_across_repeated_predicts() -> None:
    """h.lerp_ is never called on step 1, so self.h_init remains unchanged across repeated calls."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(303)
    model = TinyRecursiveModel(vocab_size=6, dim=24, depth=2, alpha_jitter_std=0.0)
    _randomize_norms_and_gates(model)
    model.eval()

    h_init_orig = model.h_init.detach().clone()
    x = torch.randint(0, 6, (4, 81))

    preds_1, exits_1 = model.predict(x, grid_h=9, grid_w=9, max_steps=6, min_steps=2, patience=2)
    assert torch.equal(model.h_init, h_init_orig)

    preds_2, exits_2 = model.predict(x, grid_h=9, grid_w=9, max_steps=6, min_steps=2, patience=2)
    assert torch.equal(model.h_init, h_init_orig)
    assert torch.equal(preds_1, preds_2)
    assert torch.equal(exits_1, exits_2)


def test_mkldnn_fallback_dispatch_disabled_and_non_float32(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disabling oneDNN fusion or using non-float32 dtype falls back cleanly with numerical parity."""
    torch = pytest.importorskip("torch")
    import src.model as model_mod
    from src.model import TinyRecursiveModel

    torch.manual_seed(404)
    model = TinyRecursiveModel(vocab_size=6, dim=24, depth=2, alpha_jitter_std=0.0)
    _randomize_norms_and_gates(model)
    model.eval()

    # 16 * 15 * 15 = 3600 >= 3072 tokens
    x = torch.randint(0, 6, (16, 225))
    preds_default, exits_default = model.predict(x, grid_h=15, grid_w=15, max_steps=5, min_steps=2, patience=2)

    # Force fallback path by disabling _HAS_MKLDNN_LINEAR_POINTWISE
    monkeypatch.setattr(model_mod, "_HAS_MKLDNN_LINEAR_POINTWISE", False)
    preds_no_mkldnn, exits_no_mkldnn = model.predict(x, grid_h=15, grid_w=15, max_steps=5, min_steps=2, patience=2)
    assert torch.equal(preds_default, preds_no_mkldnn)
    assert torch.equal(exits_default, exits_no_mkldnn)

    # Non-float32 (float64) also falls back cleanly without hitting mkldnn float32 path
    monkeypatch.undo()
    model_f64 = TinyRecursiveModel(vocab_size=6, dim=24, depth=2, alpha_jitter_std=0.0).double()
    model_f64.load_state_dict({k: v.double() for k, v in model.state_dict().items()})
    model_f64.eval()
    preds_f64, exits_f64 = model_f64.predict(x, grid_h=15, grid_w=15, max_steps=5, min_steps=2, patience=2)
    assert preds_f64.shape == (16, 225)
    assert exits_f64.shape == (16,)
    assert torch.equal(preds_f64, preds_default)


def test_project_input_override_guards_x_table_fast_path() -> None:
    """Subclass overriding _project_input bypasses x_table lookup while still matching reference output."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    class CustomProjectInputModel(TinyRecursiveModel):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.saw_4d = False

        def _project_input(self, x_emb: torch.Tensor) -> torch.Tensor:
            assert x_emb.ndim == 4, f"Expected 4D [B, H, W, D] input, got shape {tuple(x_emb.shape)}"
            self.saw_4d = True
            return super()._project_input(x_emb)

    torch.manual_seed(505)
    base = TinyRecursiveModel(vocab_size=6, dim=24, depth=2, alpha_jitter_std=0.0)
    _randomize_norms_and_gates(base)
    custom = CustomProjectInputModel(vocab_size=6, dim=24, depth=2, alpha_jitter_std=0.0)
    custom.load_state_dict(base.state_dict())

    base.eval()
    custom.eval()

    x = torch.randint(0, 6, (4, 81))
    preds_base, exits_base = base.predict(x, grid_h=9, grid_w=9, max_steps=6, min_steps=2, patience=2)
    preds_custom, exits_custom = custom.predict(x, grid_h=9, grid_w=9, max_steps=6, min_steps=2, patience=2)

    assert custom.saw_4d is True
    assert torch.equal(preds_base, preds_custom)
    assert torch.equal(exits_base, exits_custom)


def test_training_autograd_parity_unchanged() -> None:
    """Training mode forward and backward gradients remain finite and match fallback exactly."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    class FallbackStepModel(TinyRecursiveModel):
        def _strm_step_with_cand(self, x_emb: torch.Tensor, h: torch.Tensor):
            return super()._strm_step_with_cand(x_emb, h)

    torch.manual_seed(606)
    model_a = TinyRecursiveModel(vocab_size=6, dim=32, depth=2, n_sup_steps=4, alpha_jitter_std=0.0)
    _randomize_norms_and_gates(model_a)

    model_b = FallbackStepModel(vocab_size=6, dim=32, depth=2, n_sup_steps=4, alpha_jitter_std=0.0)
    model_b.load_state_dict(model_a.state_dict())

    model_a.train()
    model_b.train()

    x = torch.randint(0, 6, (4, 81))
    y = torch.randint(0, 6, (4, 81))

    loss_a, _, h_a = model_a.compute_loss_and_state(x, y, grid_h=9, grid_w=9, fp_weight=0.2)
    loss_a.backward()

    loss_b, _, h_b = model_b.compute_loss_and_state(x, y, grid_h=9, grid_w=9, fp_weight=0.2)
    loss_b.backward()

    assert torch.allclose(loss_a, loss_b, atol=1e-6)
    assert torch.allclose(h_a, h_b, atol=1e-6)
    for (name, p_a), (_, p_b) in zip(model_a.named_parameters(), model_b.named_parameters()):
        if p_a.grad is None or p_b.grad is None:
            assert p_a.grad is None and p_b.grad is None, f"Grad presence mismatch for {name}"
        else:
            assert torch.allclose(p_a.grad, p_b.grad, atol=1e-5), f"Grad mismatch for {name}"

"""Unit tests for gated row/col projections, gated 5x5 residual, and eval-time weight folding."""

from __future__ import annotations

import pytest


def test_zero_init_gate_parity_block0_and_block1() -> None:
    """At step 0 (all gates == 0), Block 0 matches pure 3x3 dwconv + MLP and Block 1 matches pure axial convs + MLP."""
    torch = pytest.importorskip("torch")
    from src.model import SpatialConvBlock

    torch.manual_seed(0)
    x = torch.randn(2, 9, 9, 32)

    b0 = SpatialConvBlock(dim=32, axial_kernel=0, local_kernel=5, use_global_attn=True)
    assert b0.wide_gate is not None
    assert b0.global_attn_gate is not None
    assert torch.all(b0.row_gate == 0.0)
    assert torch.all(b0.col_gate == 0.0)
    assert torch.all(b0.wide_gate == 0.0)
    assert torch.all(b0.global_attn_gate == 0.0)

    with torch.no_grad():
        out0 = b0(x)
        h0 = b0.norm_spatial(x)
        h0_nchw = h0.permute(0, 3, 1, 2)
        assert b0.dwconv is not None
        h0_local = b0.local_proj(
            torch.nn.functional.avg_pool2d(h0_nchw, kernel_size=3, stride=1, padding=1).permute(0, 2, 3, 1)
        )
        expected0 = x + b0.dwconv(h0_nchw).permute(0, 2, 3, 1) + h0_local
        expected0 = expected0 + b0.channel_mlp(b0.norm_channel(expected0))
    assert torch.allclose(out0, expected0, atol=1e-6)

    b1 = SpatialConvBlock(dim=32, axial_kernel=7, local_kernel=5, use_global_attn=False)
    assert b1.wide_gate is None
    assert b1.dwconv_wide is None
    assert torch.all(b1.row_gate == 0.0)
    assert torch.all(b1.col_gate == 0.0)

    with torch.no_grad():
        out1 = b1(x)
        h1 = b1.norm_spatial(x)
        h1_nchw = h1.permute(0, 3, 1, 2)
        assert b1.dw_row is not None and b1.dw_col is not None
        h1_local = b1.local_proj(
            torch.nn.functional.avg_pool2d(h1_nchw, kernel_size=3, stride=1, padding=1).permute(0, 2, 3, 1)
        )
        expected1 = x + (b1.dw_row(h1_nchw) + b1.dw_col(h1_nchw)).permute(0, 2, 3, 1) + h1_local
        expected1 = expected1 + b1.channel_mlp(b1.norm_channel(expected1))
    assert torch.allclose(out1, expected1, atol=1e-6)


def test_eval_folded_weights_match_unfolded_block_and_predict() -> None:
    """Eval-time folded row/col/wide/global_attn weights match unfolded forward and fallback predict."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from src.model import SpatialConvBlock, TinyRecursiveModel

    torch.manual_seed(19)
    # 1) Block-level equivalence (including nonzero bias on dwconv_wide if present)
    block = SpatialConvBlock(dim=32, axial_kernel=0, local_kernel=5, use_global_attn=True)
    assert block.dwconv_wide is not None
    assert block.wide_gate is not None
    assert block.global_attn_gate is not None
    # Attach a nonzero bias to verify bias folding path as well
    block.dwconv_wide.bias = nn.Parameter(torch.randn(32) * 0.1)
    with torch.no_grad():
        block.row_gate.uniform_(-0.8, 0.8)
        block.col_gate.uniform_(-0.8, 0.8)
        block.wide_gate.uniform_(-0.8, 0.8)
        block.global_attn_gate.uniform_(-0.8, 0.8)
    block.eval()

    x = torch.randn(3, 9, 11, 32)
    with torch.inference_mode():
        unfolded_out = block._forward_impl(x, folded_weights=None, inplace_input=False)
        folded = block._fold_eval_weights()
        folded_out = block._forward_impl(x, folded_weights=folded, inplace_input=False)
    assert torch.allclose(folded_out, unfolded_out, atol=1e-6)

    # 2) Full TinyRecursiveModel.predict fast path vs fallback subclass with all gates open
    class FallbackForwardStepModel(TinyRecursiveModel):
        def forward_step(
            self,
            x_emb: torch.Tensor,
            h: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return super().forward_step(x_emb, h)

    model = TinyRecursiveModel(vocab_size=8, dim=32, depth=2, n_sup_steps=4, alpha_jitter_std=0.0)
    with torch.no_grad():
        for blk in model.net.blocks:
            blk.row_gate.uniform_(-0.7, 0.7)
            blk.col_gate.uniform_(-0.7, 0.7)
            if blk.wide_gate is not None:
                blk.wide_gate.uniform_(-0.7, 0.7)
            if blk.global_attn_gate is not None:
                blk.global_attn_gate.uniform_(-0.7, 0.7)

    fb_model = FallbackForwardStepModel(vocab_size=8, dim=32, depth=2, n_sup_steps=4, alpha_jitter_std=0.0)
    fb_model.load_state_dict(model.state_dict())
    model.eval()
    fb_model.eval()

    inp = torch.randint(0, 8, (5, 81))
    preds_fast, exits_fast, stats_fast = model.predict(
        inp,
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
    preds_fb, exits_fb, stats_fb = fb_model.predict(
        inp,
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
    assert torch.equal(preds_fast, preds_fb)
    assert torch.equal(exits_fast, exits_fb)
    assert stats_fast == stats_fb


def test_gates_in_weight_decay_group_and_gradient_flow() -> None:
    """All 4D gates are weight-decayed, open at step 0, and flow finite nonzero gradients to projections at step 1."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel
    from src.train import _build_optimizer

    torch.manual_seed(42)
    model = TinyRecursiveModel(vocab_size=8, dim=32, depth=2, n_sup_steps=2, alpha_jitter_std=0.0)
    optimizer = _build_optimizer(model, lr=3e-3, weight_decay=0.05)

    b0, b1 = model.net.blocks[0], model.net.blocks[1]
    assert b0.wide_gate is not None and b0.dwconv_wide is not None
    decay_ids = {id(p) for p in optimizer.param_groups[0]["params"]}

    for gate in (b0.row_gate, b0.col_gate, b0.wide_gate, b1.row_gate, b1.col_gate):
        assert gate.ndim == 4
        assert id(gate) in decay_ids

    x = torch.randint(0, 8, (4, 64))
    y = torch.randint(0, 8, (4, 64))

    # Step 0: gates start at 0 -> receive finite nonzero gradients and open on optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    loss0, _ = model.compute_loss(x, y, grid_h=8, grid_w=8)
    assert torch.isfinite(loss0)
    loss0.backward()
    for gate in (b0.row_gate, b0.col_gate, b0.wide_gate, b1.row_gate, b1.col_gate):
        assert gate.grad is not None
        assert torch.isfinite(gate.grad).all()
        assert gate.grad.abs().sum().item() > 0.0
    optimizer.step()

    # Step 1: gates are now open -> row_proj, col_proj, and dwconv_wide all receive finite nonzero gradients
    optimizer.zero_grad(set_to_none=True)
    loss1, _ = model.compute_loss(x, y, grid_h=8, grid_w=8)
    assert torch.isfinite(loss1)
    loss1.backward()
    for param in (
        b0.row_proj.weight,
        b0.col_proj.weight,
        b0.dwconv_wide.weight,
        b1.row_proj.weight,
        b1.col_proj.weight,
    ):
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()
        assert param.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("grid_h,grid_w", [(1, 1), (8, 8), (9, 9), (15, 15), (7, 13)])
def test_arbitrary_grid_shapes_invariance_with_open_gates(grid_h: int, grid_w: int) -> None:
    """Model with open row/col/wide/global_attn gates handles arbitrary (H, W) with zero spatial buffers."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(77)
    model = TinyRecursiveModel(vocab_size=10, dim=32, depth=2, n_sup_steps=2, alpha_jitter_std=0.0)
    with torch.no_grad():
        for blk in model.net.blocks:
            blk.row_gate.fill_(0.25)
            blk.col_gate.fill_(-0.20)
            if blk.wide_gate is not None:
                blk.wide_gate.fill_(0.30)
            if blk.global_attn_gate is not None:
                blk.global_attn_gate.fill_(0.15)

    x = torch.randint(0, 10, (2, grid_h * grid_w))
    y = torch.randint(0, 10, (2, grid_h * grid_w))

    model.train()
    loss, _ = model.compute_loss(x, y, grid_h=grid_h, grid_w=grid_w)
    assert torch.isfinite(loss)
    loss.backward()
    assert list(model.buffers()) == []

    model.eval()
    preds, exits = model.predict(x, grid_h=grid_h, grid_w=grid_w, max_steps=4, min_steps=2)
    assert preds.shape == (2, grid_h * grid_w)
    assert exits.shape == (2,)
    assert torch.all((preds >= 0) & (preds < 10))
    assert list(model.buffers()) == []

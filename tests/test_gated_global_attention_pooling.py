"""Unit tests for gated scale-normalized global attention pooling in SpatialConvBlock."""

from __future__ import annotations

import math

import pytest


def test_global_attention_pooling_zero_init_exact_baseline_parity() -> None:
    """At step 0 (all gates == 0), SpatialConvBlock matches pure 3x3 dwconv + MLP; with row/col open and global_attn_gate == 0 it matches gated row/col."""
    torch = pytest.importorskip("torch")
    from src.model import SpatialConvBlock

    torch.manual_seed(0)
    block = SpatialConvBlock(dim=32, axial_kernel=0, use_global_attn=True)
    assert block.global_attn_gate is not None
    assert block.wide_gate is not None
    assert torch.all(block.global_attn_gate == 0.0)
    assert torch.all(block.row_gate == 0.0)
    assert torch.all(block.col_gate == 0.0)
    assert torch.all(block.wide_gate == 0.0)

    x = torch.randn(2, 8, 8, 32)
    with torch.no_grad():
        out = block(x)
        # At step 0, wide_gate == row_gate == col_gate == global_attn_gate == 0
        h = block.norm_spatial(x)
        h_nchw = h.permute(0, 3, 1, 2)
        assert block.dwconv is not None
        h_spatial = block.dwconv(h_nchw).permute(0, 2, 3, 1)
        h_local = block.local_proj(
            torch.nn.functional.avg_pool2d(h_nchw, kernel_size=3, stride=1, padding=1).permute(0, 2, 3, 1)
        )
        expected = x + h_spatial + h_local
        expected = expected + block.channel_mlp(block.norm_channel(expected))

    assert torch.allclose(out, expected, atol=1e-6)

    # With row/col gates open and global_attn_gate still 0, output matches gated row/col pooling exactly
    with torch.no_grad():
        block.row_gate.fill_(0.35)
        block.col_gate.fill_(-0.25)
        out_rc = block(x)
        h_global = (
            block.row_proj(h.mean(dim=2, keepdim=True)) * torch.tanh(block.row_gate)
            + block.col_proj(h.mean(dim=1, keepdim=True)) * torch.tanh(block.col_gate)
        )
        expected_rc = x + h_spatial + h_local + h_global
        expected_rc = expected_rc + block.channel_mlp(block.norm_channel(expected_rc))

    assert torch.allclose(out_rc, expected_rc, atol=1e-6)


def test_global_attention_pooling_broadcasts_salient_cell_when_gate_open() -> None:
    """With an open gate, a salient cell influences all spatial positions via log-area-scaled attention."""
    torch = pytest.importorskip("torch")
    from src.model import SpatialConvBlock

    torch.manual_seed(7)
    dim = 16
    block = SpatialConvBlock(dim=dim, axial_kernel=0, use_global_attn=True)
    assert block.global_attn_score is not None
    assert block.global_attn_proj is not None
    assert block.global_attn_gate is not None
    with torch.no_grad():
        # Zero local conv, row/col proj, and channel MLP to isolate global attention pooling
        assert block.dwconv is not None
        block.dwconv.weight.zero_()
        if block.dwconv.bias is not None:
            block.dwconv.bias.zero_()
        block.row_proj.weight.zero_()
        block.col_proj.weight.zero_()
        block.local_proj.weight.zero_()
        for p in block.channel_mlp.parameters():
            p.zero_()

        # Score channel 0 positively, identity projection, open gate
        block.global_attn_score.weight.zero_()
        block.global_attn_score.weight[0, 0] = 2.0
        block.global_attn_proj.weight.copy_(torch.eye(dim))
        block.global_attn_gate.fill_(1.0)

        # Put a unique signal at cell (0, 0) in channel 1 while channel 0 marks it as salient
        x = torch.zeros(1, 9, 9, dim)
        x[0, 0, 0, 0] = 1.0
        x[0, 0, 0, 1] = 3.0
        out = block(x)

    # Even the farthest corner (8, 8) receives the broadcasted global residual from (0, 0)
    delta_corner = out[0, 8, 8, 1].item() - x[0, 8, 8, 1].item()
    assert delta_corner > 0.5, f"Expected salient cue broadcast to (8, 8), got delta={delta_corner}"

    # Verify log-area scaling preserves sharpness on 15x15 (225 cells vs 81 cells)
    with torch.no_grad():
        x_large = torch.zeros(1, 15, 15, dim)
        x_large[0, 0, 0, 0] = 1.0
        x_large[0, 0, 0, 1] = 3.0
        out_large = block(x_large)
    delta_large = out_large[0, 14, 14, 1].item() - x_large[0, 14, 14, 1].item()
    assert math.isfinite(delta_large)
    assert delta_large > 0.5, f"Expected log-area scaling to preserve broadcast on 15x15, got delta={delta_large}"


def test_global_attention_pooling_gradient_flow_and_optimizer_groups() -> None:
    """Gate receives nonzero grad at step 0; score and proj receive finite nonzero grads once gate opens."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel
    from src.train import _build_optimizer

    torch.manual_seed(42)
    model = TinyRecursiveModel(vocab_size=8, dim=32, depth=2, n_sup_steps=2, alpha_jitter_std=0.0)
    optimizer = _build_optimizer(model, lr=3e-3, weight_decay=0.05)

    # Block 0 has gated global attention pooling; Block 1 keeps axial convs + row/col projections
    b0, b1 = model.net.blocks[0], model.net.blocks[1]
    assert b0.use_global_attn is True
    assert b0.global_attn_score is not None and b0.global_attn_proj is not None and b0.global_attn_gate is not None
    assert b1.use_global_attn is False
    assert b1.global_attn_score is None and b1.global_attn_proj is None and b1.global_attn_gate is None

    decay_ids = {id(p) for p in optimizer.param_groups[0]["params"]}
    assert id(b0.global_attn_score.weight) in decay_ids
    assert id(b0.global_attn_proj.weight) in decay_ids
    assert id(b0.global_attn_gate) in decay_ids

    x = torch.randint(0, 8, (4, 64))
    y = torch.randint(0, 8, (4, 64))

    # Step 0: gate == 0.0 -> gate gets nonzero gradient and opens after optimizer step
    optimizer.zero_grad(set_to_none=True)
    loss0, _ = model.compute_loss(x, y, grid_h=8, grid_w=8)
    assert torch.isfinite(loss0)
    loss0.backward()
    assert b0.global_attn_gate.grad is not None
    assert torch.isfinite(b0.global_attn_gate.grad).all()
    assert b0.global_attn_gate.grad.abs().sum().item() > 0.0
    optimizer.step()

    # Step 1: gate is now nonzero -> score, proj, and gate all receive finite nonzero gradients
    optimizer.zero_grad(set_to_none=True)
    loss1, _ = model.compute_loss(x, y, grid_h=8, grid_w=8)
    assert torch.isfinite(loss1)
    loss1.backward()
    assert b0.global_attn_gate.abs().sum().item() > 0.0
    assert b0.global_attn_score.weight.grad is not None
    assert torch.isfinite(b0.global_attn_score.weight.grad).all()
    assert b0.global_attn_score.weight.grad.abs().sum().item() > 0.0
    assert b0.global_attn_proj.weight.grad is not None
    assert torch.isfinite(b0.global_attn_proj.weight.grad).all()
    assert b0.global_attn_proj.weight.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("grid_h,grid_w", [(1, 1), (8, 8), (9, 9), (15, 15), (7, 13)])
def test_global_attention_pooling_resolution_invariance_edge_cases(grid_h: int, grid_w: int) -> None:
    """SpatialConvBlock handles arbitrary grid shapes including 1x1 without NaNs or fixed spatial buffers."""
    torch = pytest.importorskip("torch")
    from src.model import SpatialConvBlock

    torch.manual_seed(11)
    block = SpatialConvBlock(dim=24, axial_kernel=0, use_global_attn=True)
    assert block.global_attn_gate is not None
    with torch.no_grad():
        block.global_attn_gate.fill_(0.25)

    x = torch.randn(2, grid_h, grid_w, 24)
    y = block(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert list(block.buffers()) == []

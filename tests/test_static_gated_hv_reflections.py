"""Unit tests for Block-0 static zero-init 4D gated H/V reflections."""

from __future__ import annotations

import math

import pytest


def test_hv_flip_zero_init_exact_baseline_parity() -> None:
    """At step 0 (flip_h_gate == flip_v_gate == 0), SpatialConvBlock matches baseline output exactly."""
    torch = pytest.importorskip("torch")
    from src.model import SpatialConvBlock

    torch.manual_seed(0)
    block = SpatialConvBlock(dim=32, axial_kernel=0, use_global_attn=True, use_hv_flip=True)
    assert block.use_hv_flip is True
    assert block.flip_h_gate is not None
    assert block.flip_v_gate is not None
    assert block.flip_h_gate.shape == (1, 1, 1, 32)
    assert block.flip_v_gate.shape == (1, 1, 1, 32)
    assert torch.all(block.flip_h_gate == 0.0)
    assert torch.all(block.flip_v_gate == 0.0)

    x = torch.randn(2, 8, 8, 32)
    with torch.no_grad():
        out = block(x)
        h = block.norm_spatial(x)
        assert block.dwconv is not None
        h_spatial = block.dwconv(h.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        h_global = block.row_proj(h.mean(dim=2, keepdim=True)) + block.col_proj(h.mean(dim=1, keepdim=True))
        expected = x + h_spatial + h_global
        expected = expected + block.channel_mlp(block.norm_channel(expected))

    assert torch.allclose(out, expected, atol=1e-6)


def test_hv_flip_block0_only_and_param_count_delta() -> None:
    """ResolutionInvariantNet enables H/V reflection gates only on Block 0, adding exactly 2 * dim params."""
    pytest.importorskip("torch")
    from src.model import SpatialConvBlock, TinyRecursiveModel

    model = TinyRecursiveModel(vocab_size=12, dim=96, depth=2)
    b0, b1 = model.net.blocks[0], model.net.blocks[1]
    assert b0.use_hv_flip is True
    assert b0.flip_h_gate is not None and b0.flip_v_gate is not None
    assert b0.flip_h_gate.shape == (1, 1, 1, 96)
    assert b0.flip_v_gate.shape == (1, 1, 1, 96)
    assert b1.use_hv_flip is False
    assert b1.flip_h_gate is None and b1.flip_v_gate is None

    block_off = SpatialConvBlock(dim=96, axial_kernel=0, use_global_attn=True, use_hv_flip=False)
    block_on = SpatialConvBlock(dim=96, axial_kernel=0, use_global_attn=True, use_hv_flip=True)
    delta = sum(p.numel() for p in block_on.parameters()) - sum(p.numel() for p in block_off.parameters())
    assert delta == 192
    assert list(model.buffers()) == []


@pytest.mark.parametrize("grid_h,grid_w", [(8, 8), (7, 13)])
def test_hv_flip_routes_horizontal_and_vertical_reflections_when_open(grid_h: int, grid_w: int) -> None:
    """Opening flip_h_gate routes (r, c) <-> (r, W-1-c) and flip_v_gate routes (r, c) <-> (H-1-r, c)."""
    torch = pytest.importorskip("torch")
    from src.model import SpatialConvBlock

    dim = 16
    block = SpatialConvBlock(dim=dim, axial_kernel=0, use_global_attn=True, use_hv_flip=True)
    assert block.dwconv is not None
    assert block.flip_h_gate is not None
    assert block.flip_v_gate is not None

    with torch.no_grad():
        block.dwconv.weight.zero_()
        if block.dwconv.bias is not None:
            block.dwconv.bias.zero_()
        block.row_proj.weight.zero_()
        block.col_proj.weight.zero_()
        for p in block.channel_mlp.parameters():
            p.zero_()

        # Place a distinct signal at asymmetric coordinate (r=1, c=2)
        r, c = 1, 2
        mr, mc = grid_h - 1 - r, grid_w - 1 - c
        x = torch.zeros(1, grid_h, grid_w, dim)
        x[0, r, c, 0] = 2.0
        h = block.norm_spatial(x)
        expected_scale = 0.5 * math.tanh(1.0) * h[0, r, c, 0].item()

        # 1) Horizontal reflection only
        block.flip_h_gate.fill_(1.0)
        block.flip_v_gate.zero_()
        out_h = block(x)
        assert out_h[0, r, mc, 0].item() == pytest.approx(expected_scale, rel=1e-5, abs=1e-6)
        assert out_h[0, mr, c, 0].item() == pytest.approx(0.0, abs=1e-6)

        # 2) Vertical reflection only
        block.flip_h_gate.zero_()
        block.flip_v_gate.fill_(1.0)
        out_v = block(x)
        assert out_v[0, mr, c, 0].item() == pytest.approx(expected_scale, rel=1e-5, abs=1e-6)
        assert out_v[0, r, mc, 0].item() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("grid_h,grid_w", [(1, 1), (8, 8), (9, 9), (15, 15), (7, 13)])
def test_hv_flip_resolution_invariance_and_zero_buffers(grid_h: int, grid_w: int) -> None:
    """SpatialConvBlock with open H/V reflection gates handles arbitrary (H, W) with zero buffers."""
    torch = pytest.importorskip("torch")
    from src.model import SpatialConvBlock

    torch.manual_seed(19)
    block = SpatialConvBlock(dim=24, axial_kernel=0, use_global_attn=True, use_hv_flip=True)
    assert block.flip_h_gate is not None and block.flip_v_gate is not None
    with torch.no_grad():
        block.flip_h_gate.fill_(0.35)
        block.flip_v_gate.fill_(-0.25)

    x = torch.randn(2, grid_h, grid_w, 24)
    y = block(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert list(block.buffers()) == []


def test_hv_flip_eval_fast_path_parity_and_no_mutation() -> None:
    """Eval fast path with precomputed flip scales matches fallback forward_step exactly."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    class FallbackPredictModel(TinyRecursiveModel):
        def forward_step(self, x_emb: torch.Tensor, h: torch.Tensor, x_proj: torch.Tensor | None = None):
            return super().forward_step(x_emb, h, x_proj=x_proj)

    torch.manual_seed(29)
    model_fast = TinyRecursiveModel(vocab_size=8, dim=32, depth=2, n_sup_steps=4, alpha_jitter_std=0.0)
    b0 = model_fast.net.blocks[0]
    assert b0.flip_h_gate is not None and b0.flip_v_gate is not None
    assert b0.global_attn_gate is not None
    with torch.no_grad():
        b0.global_attn_gate.fill_(0.3)
        b0.flip_h_gate.fill_(0.45)
        b0.flip_v_gate.fill_(-0.35)

    model_fb = FallbackPredictModel(vocab_size=8, dim=32, depth=2, n_sup_steps=4, alpha_jitter_std=0.0)
    model_fb.load_state_dict(model_fast.state_dict())
    model_fast.eval()
    model_fb.eval()

    x = torch.randint(0, 8, (4, 91))
    x_orig = x.clone()
    h_init_orig = model_fast.h_init.clone()

    preds_fast, exits_fast = model_fast.predict(x, grid_h=7, grid_w=13, max_steps=6, min_steps=2)
    preds_fb, exits_fb = model_fb.predict(x, grid_h=7, grid_w=13, max_steps=6, min_steps=2)

    assert torch.equal(preds_fast, preds_fb)
    assert torch.equal(exits_fast, exits_fb)
    assert torch.equal(x, x_orig)
    assert torch.equal(model_fast.h_init, h_init_orig)
    assert list(model_fast.buffers()) == []


def test_hv_flip_finite_gradients_and_optimizer_weight_decay_group() -> None:
    """flip_h_gate and flip_v_gate receive finite nonzero grads at step 0 and weight_decay=0.25 in AdamW."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel
    from src.train import _build_optimizer

    torch.manual_seed(42)
    model = TinyRecursiveModel(vocab_size=8, dim=32, depth=2, n_sup_steps=2, alpha_jitter_std=0.0)
    optimizer = _build_optimizer(model, lr=3e-3, weight_decay=0.05)

    b0 = model.net.blocks[0]
    assert b0.flip_h_gate is not None and b0.flip_v_gate is not None

    assert len(optimizer.param_groups) == 3
    decay_ids = {id(p) for p in optimizer.param_groups[0]["params"]}
    no_decay_ids = {id(p) for p in optimizer.param_groups[1]["params"]}
    flip_ids = {id(p) for p in optimizer.param_groups[2]["params"]}

    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.05)
    assert optimizer.param_groups[1]["weight_decay"] == pytest.approx(0.0)
    assert optimizer.param_groups[2]["weight_decay"] == pytest.approx(0.25)

    assert flip_ids == {id(b0.flip_h_gate), id(b0.flip_v_gate)}
    assert id(b0.flip_h_gate) not in decay_ids and id(b0.flip_h_gate) not in no_decay_ids
    assert id(b0.flip_v_gate) not in decay_ids and id(b0.flip_v_gate) not in no_decay_ids

    x = torch.randint(0, 8, (4, 64))
    y = torch.randint(0, 8, (4, 64))

    optimizer.zero_grad(set_to_none=True)
    loss, _ = model.compute_loss(x, y, grid_h=8, grid_w=8)
    assert torch.isfinite(loss)
    loss.backward()

    assert b0.flip_h_gate.grad is not None
    assert b0.flip_v_gate.grad is not None
    assert torch.isfinite(b0.flip_h_gate.grad).all()
    assert torch.isfinite(b0.flip_v_gate.grad).all()
    assert b0.flip_h_gate.grad.abs().sum().item() > 0.0
    assert b0.flip_v_gate.grad.abs().sum().item() > 0.0

    optimizer.step()
    assert b0.flip_h_gate.abs().sum().item() > 0.0
    assert b0.flip_v_gate.abs().sum().item() > 0.0

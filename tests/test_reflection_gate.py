"""Unit tests for the bottlenecked context-gated H/V reflection residual in SpatialConvBlock."""

from __future__ import annotations

import pytest


def test_reflection_gate_parameter_budget_and_init() -> None:
    """Bottlenecked reflection gate adds 4,608 params/block (9,216 across depth=2) at dim=96."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    model = TinyRecursiveModel(vocab_size=5, dim=96, depth=2)
    model_128 = TinyRecursiveModel(vocab_size=5, dim=128, depth=2)

    total_flip_params = 0
    for block in model.net.blocks:
        assert block.flip_gate_down.in_features == 96
        assert block.flip_gate_down.out_features == 16
        assert block.flip_gate_down.bias is None
        assert block.flip_gate_up.in_features == 16
        assert block.flip_gate_up.out_features == 192
        assert block.flip_gate_up.bias is None
        assert torch.all(block.flip_gate_up.weight == 0.0)
        assert block.flip_gate_down.weight.abs().sum().item() > 0.0

        block_flip_params = (
            block.flip_gate_down.weight.numel() + block.flip_gate_up.weight.numel()
        )
        assert block_flip_params == 4_608
        total_flip_params += block_flip_params

    assert total_flip_params == 9_216
    total_params = sum(p.numel() for p in model.parameters())
    total_params_128 = sum(p.numel() for p in model_128.parameters())
    assert total_params == 152_214
    assert total_params < 0.6 * total_params_128
    assert list(model.buffers()) == []


@pytest.mark.parametrize("axial_kernel", [0, 7])
def test_reflection_gate_step0_baseline_parity(axial_kernel: int) -> None:
    """At step 0 (flip_gate_up == 0), SpatialConvBlock matches pre-change output within 1e-6."""
    torch = pytest.importorskip("torch")
    from src.model import SpatialConvBlock

    torch.manual_seed(0)
    block = SpatialConvBlock(dim=32, axial_kernel=axial_kernel, use_global_attn=(axial_kernel == 0))
    assert torch.all(block.flip_gate_up.weight == 0.0)

    x = torch.randn(2, 8, 8, 32)
    with torch.no_grad():
        out = block(x)
        h = block.norm_spatial(x)
        h_nchw = h.permute(0, 3, 1, 2)
        if block.dw_row is not None and block.dw_col is not None:
            h_spatial = (block.dw_row(h_nchw) + block.dw_col(h_nchw)).permute(0, 2, 3, 1)
        else:
            assert block.dwconv is not None
            h_spatial = block.dwconv(h_nchw).permute(0, 2, 3, 1)
        h_global = block.row_proj(h.mean(dim=2, keepdim=True)) + block.col_proj(h.mean(dim=1, keepdim=True))
        expected = x + h_spatial + h_global
        expected = expected + block.channel_mlp(block.norm_channel(expected))

    assert torch.allclose(out, expected, atol=1e-6)


def test_reflection_gate_routes_horizontal_and_vertical_reflections() -> None:
    """Opening g_h routes (r, c) -> (r, W-1-c) and opening g_v routes (r, c) -> (H-1-r, c)."""
    torch = pytest.importorskip("torch")
    from src.model import SpatialConvBlock

    torch.manual_seed(7)
    dim = 16
    H, W = 6, 8
    block = SpatialConvBlock(dim=dim, axial_kernel=0, use_global_attn=False)
    with torch.no_grad():
        assert block.dwconv is not None
        block.dwconv.weight.zero_()
        if block.dwconv.bias is not None:
            block.dwconv.bias.zero_()
        block.row_proj.weight.zero_()
        block.col_proj.weight.zero_()
        for p in block.channel_mlp.parameters():
            p.zero_()

        # Activate bottleneck unit 0 whenever mean of channel 0 is positive
        block.flip_gate_down.weight.zero_()
        block.flip_gate_down.weight[0, 0] = 4.0

        # Case 1: Horizontal reflection gate open on channel 1
        block.flip_gate_up.weight.zero_()
        block.flip_gate_up.weight[1, 0] = 4.0  # g_h channel 1

        x = torch.zeros(1, H, W, dim)
        x[0, :, :, 0] = 1.0  # positive global context on channel 0
        x[0, 1, 2, 1] = 3.0  # source cell (r=1, c=2) -> horizontal mirror (1, 5)
        out_h = block(x)

        delta_h_mirror = out_h[0, 1, W - 1 - 2, 1].item() - x[0, 1, W - 1 - 2, 1].item()
        delta_h_vert = out_h[0, H - 1 - 1, 2, 1].item() - x[0, H - 1 - 1, 2, 1].item()
        assert delta_h_mirror > 0.5, f"Expected horizontal mirror routing to (1, 5), got {delta_h_mirror}"
        assert abs(delta_h_vert) < 1e-6, f"Expected no vertical routing when g_v==0, got {delta_h_vert}"

        # Case 2: Vertical reflection gate open on channel 1
        block.flip_gate_up.weight.zero_()
        block.flip_gate_up.weight[dim + 1, 0] = 4.0  # g_v channel 1

        out_v = block(x)
        delta_v_mirror = out_v[0, H - 1 - 1, 2, 1].item() - x[0, H - 1 - 1, 2, 1].item()
        delta_v_horiz = out_v[0, 1, W - 1 - 2, 1].item() - x[0, 1, W - 1 - 2, 1].item()
        assert delta_v_mirror > 0.5, f"Expected vertical mirror routing to (4, 2), got {delta_v_mirror}"
        assert abs(delta_v_horiz) < 1e-6, f"Expected no horizontal routing when g_h==0, got {delta_v_horiz}"


def test_reflection_gate_gradient_flow_and_weight_decay_groups() -> None:
    """Both bottleneck layers sit in the AdamW decay group and receive finite nonzero grads after 1 step."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel
    from src.train import _build_optimizer

    torch.manual_seed(42)
    model = TinyRecursiveModel(vocab_size=8, dim=32, depth=2, n_sup_steps=2, alpha_jitter_std=0.0)
    optimizer = _build_optimizer(model, lr=3e-3, weight_decay=0.05)

    decay_ids = {id(p) for p in optimizer.param_groups[0]["params"]}
    for block in model.net.blocks:
        assert id(block.flip_gate_down.weight) in decay_ids
        assert id(block.flip_gate_up.weight) in decay_ids

    x = torch.randint(0, 8, (4, 64))
    y = torch.randint(0, 8, (4, 64))

    # Step 0: flip_gate_up.weight == 0 -> flip_gate_up gets finite nonzero grad and opens after step
    optimizer.zero_grad(set_to_none=True)
    loss0, _ = model.compute_loss(x, y, grid_h=8, grid_w=8)
    assert torch.isfinite(loss0)
    loss0.backward()
    for block in model.net.blocks:
        assert block.flip_gate_up.weight.grad is not None
        assert torch.isfinite(block.flip_gate_up.weight.grad).all()
        assert block.flip_gate_up.weight.grad.abs().sum().item() > 0.0
    optimizer.step()

    # Step 1: flip_gate_up is now nonzero -> both flip_gate_down and flip_gate_up get finite nonzero grads
    optimizer.zero_grad(set_to_none=True)
    loss1, _ = model.compute_loss(x, y, grid_h=8, grid_w=8)
    assert torch.isfinite(loss1)
    loss1.backward()
    for block in model.net.blocks:
        assert block.flip_gate_up.weight.abs().sum().item() > 0.0
        assert block.flip_gate_up.weight.grad is not None
        assert torch.isfinite(block.flip_gate_up.weight.grad).all()
        assert block.flip_gate_up.weight.grad.abs().sum().item() > 0.0
        assert block.flip_gate_down.weight.grad is not None
        assert torch.isfinite(block.flip_gate_down.weight.grad).all()
        assert block.flip_gate_down.weight.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("grid_h,grid_w", [(1, 1), (8, 8), (15, 15), (7, 13)])
def test_reflection_gate_arbitrary_grid_shapes(grid_h: int, grid_w: int) -> None:
    """Reflection gate handles arbitrary grid shapes including (1,1) and non-square grids with no buffers."""
    torch = pytest.importorskip("torch")
    from src.model import SpatialConvBlock

    torch.manual_seed(11)
    block = SpatialConvBlock(dim=24, axial_kernel=7, use_global_attn=False)
    with torch.no_grad():
        block.flip_gate_up.weight.normal_(std=0.1)

    x = torch.randn(2, grid_h, grid_w, 24, requires_grad=True)
    y = block(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert list(block.buffers()) == []

    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert block.flip_gate_down.weight.grad is not None and torch.isfinite(block.flip_gate_down.weight.grad).all()
    assert block.flip_gate_up.weight.grad is not None and torch.isfinite(block.flip_gate_up.weight.grad).all()

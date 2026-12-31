"""Unit tests for O(L) 1D depthwise axial convolutions in the final SpatialConvBlock."""

from __future__ import annotations

import pytest


def test_resolution_invariant_net_axial_dwconv_configuration() -> None:
    pytest.importorskip("torch")
    from eval.benchmark import MAX_PARAMS
    from src.model import TinyRecursiveModel

    model = TinyRecursiveModel(vocab_size=5, dim=96, depth=2)
    params = sum(p.numel() for p in model.parameters())
    assert params <= MAX_PARAMS, f"Expected params <= {MAX_PARAMS}, got {params}"
    assert params < 175_000, f"Expected compact parameter count at dim=96, got {params}"

    # Block 0 uses 3x3 base depthwise conv + gated 5x5 parallel wide residual + gated row/col projections
    b0 = model.net.blocks[0]
    assert b0.axial_kernel == 0
    assert b0.local_kernel == 5
    assert b0.dwconv is not None
    assert b0.dwconv.kernel_size == (3, 3)
    assert b0.dwconv.padding == (1, 1)
    assert b0.dwconv.groups == 96
    assert b0.dwconv_wide is not None
    assert b0.dwconv_wide.kernel_size == (5, 5)
    assert b0.dwconv_wide.padding == (2, 2)
    assert b0.dwconv_wide.groups == 96
    assert b0.dwconv_wide.bias is None
    assert b0.wide_gate is not None and b0.wide_gate.shape == (1, 1, 1, 96)
    assert b0.dw_row is None and b0.dw_col is None
    assert b0.row_proj is not None and b0.col_proj is not None
    assert b0.row_gate.shape == (1, 1, 1, 96) and b0.col_gate.shape == (1, 1, 1, 96)

    # Final block uses O(L) 1D depthwise axial convs (1x7 + 7x1) while retaining gated row/col projections
    b1 = model.net.blocks[1]
    assert b1.axial_kernel == 7
    assert b1.dwconv is None
    assert b1.dwconv_wide is None and b1.wide_gate is None
    assert b1.dw_row is not None and b1.dw_col is not None
    assert b1.dw_row.kernel_size == (1, 7)
    assert b1.dw_row.padding == (0, 3)
    assert b1.dw_row.groups == 96
    assert b1.dw_col.kernel_size == (7, 1)
    assert b1.dw_col.padding == (3, 0)
    assert b1.dw_col.groups == 96
    assert b1.row_proj is not None and b1.col_proj is not None
    assert b1.row_gate.shape == (1, 1, 1, 96) and b1.col_gate.shape == (1, 1, 1, 96)

    # Zero fixed-size spatial buffers registered on the model
    assert list(model.buffers()) == []


def test_axial_dwconv_relative_translation_equivariance() -> None:
    torch = pytest.importorskip("torch")
    from src.model import SpatialConvBlock

    torch.manual_seed(0)
    block = SpatialConvBlock(dim=16, axial_kernel=7)
    block.eval()

    # Compare pure axial conv response to two interior shifted impulses
    h1 = torch.zeros(1, 16, 15, 15)
    h2 = torch.zeros(1, 16, 15, 15)
    impulse = torch.randn(16)
    h1[0, :, 6, 6] = impulse
    h2[0, :, 8, 9] = impulse

    assert block.dw_row is not None and block.dw_col is not None
    with torch.no_grad():
        # Zero bias to test pure linear shift equivariance
        block.dw_row.bias.zero_()
        y1 = block.dw_row(h1) + block.dw_col(h1)
        y2 = block.dw_row(h2) + block.dw_col(h2)

    # Interior 7x7 cross around (6,6) matches shifted 7x7 cross around (8,9)
    assert torch.allclose(y1[0, :, 6, 3:10], y2[0, :, 8, 6:13], atol=1e-6)
    assert torch.allclose(y1[0, :, 3:10, 6], y2[0, :, 5:12, 9], atol=1e-6)


@pytest.mark.parametrize("grid_h,grid_w", [(1, 1), (8, 8), (9, 9), (15, 15), (7, 13)])
def test_forward_backward_arbitrary_grid_shapes(grid_h: int, grid_w: int) -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(123)
    model = TinyRecursiveModel(vocab_size=12, dim=96, depth=2, n_sup_steps=2)
    assert list(model.buffers()) == []
    model.train()

    bsz = 2
    seq_len = grid_h * grid_w
    x = torch.randint(0, 12, (bsz, seq_len))
    y = torch.randint(0, 12, (bsz, seq_len))

    loss, _ = model.compute_loss(x, y, grid_h=grid_h, grid_w=grid_w)
    assert torch.isfinite(loss)
    loss.backward()

    first_block = model.net.blocks[0]
    assert first_block.dwconv is not None
    assert first_block.dwconv.weight.grad is not None and torch.isfinite(first_block.dwconv.weight.grad).all()

    final_block = model.net.blocks[-1]
    assert final_block.dw_row is not None and final_block.dw_col is not None
    assert final_block.dw_row.weight.grad is not None and torch.isfinite(final_block.dw_row.weight.grad).all()
    assert final_block.dw_col.weight.grad is not None and torch.isfinite(final_block.dw_col.weight.grad).all()
    assert final_block.row_proj.weight.grad is not None and torch.isfinite(final_block.row_proj.weight.grad).all()
    assert final_block.col_proj.weight.grad is not None and torch.isfinite(final_block.col_proj.weight.grad).all()

    model.eval()
    preds, exits = model.predict(x, grid_h=grid_h, grid_w=grid_w, max_steps=4, min_steps=2)
    assert preds.shape == (bsz, seq_len)
    assert exits.shape == (bsz,)
    assert list(model.buffers()) == []


@pytest.mark.parametrize("bad_kernel", [0, -1, -3, 2, 4, 6])
def test_local_kernel_validation_rejects_invalid_values(bad_kernel: int) -> None:
    pytest.importorskip("torch")
    from src.model import ResolutionInvariantNet, SpatialConvBlock, TinyRecursiveModel

    with pytest.raises(ValueError, match="local_kernel"):
        SpatialConvBlock(dim=16, local_kernel=bad_kernel)
    with pytest.raises(ValueError, match="local_kernel"):
        ResolutionInvariantNet(dim=16, depth=2, local_kernel=bad_kernel)
    with pytest.raises(ValueError, match="local_kernel"):
        TinyRecursiveModel(vocab_size=5, dim=16, depth=2, local_kernel=bad_kernel)


@pytest.mark.parametrize("local_kernel", [3, 5, 7])
def test_local_kernel_configuration_and_init_scaling(local_kernel: int) -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(0)
    # Use larger dim so empirical std closely matches theoretical normal init std
    model = TinyRecursiveModel(vocab_size=5, dim=256, depth=2, local_kernel=local_kernel)
    b0 = model.net.blocks[0]
    assert b0.local_kernel == local_kernel
    assert b0.dwconv is not None
    assert b0.dwconv.kernel_size == (3, 3)
    assert b0.dwconv.padding == (1, 1)
    assert b0.dwconv.groups == 256
    assert b0.dwconv.bias is not None
    assert torch.all(b0.dwconv.bias == 0.0)
    assert b0.dwconv.weight.std().item() == pytest.approx(0.05, rel=0.1)

    if local_kernel > 3:
        assert b0.dwconv_wide is not None
        assert b0.dwconv_wide.kernel_size == (local_kernel, local_kernel)
        assert b0.dwconv_wide.padding == (local_kernel // 2, local_kernel // 2)
        assert b0.dwconv_wide.groups == 256
        assert b0.dwconv_wide.bias is None
        assert b0.dwconv_wide.weight.std().item() == pytest.approx(0.02, rel=0.1)
        assert b0.wide_gate is not None
        assert b0.wide_gate.shape == (1, 1, 1, 256)
        assert torch.all(b0.wide_gate == 0.0)
    else:
        assert b0.dwconv_wide is None
        assert b0.wide_gate is None


def test_local_dwconv_5x5_translation_equivariance() -> None:
    torch = pytest.importorskip("torch")
    from src.model import SpatialConvBlock

    torch.manual_seed(0)
    block = SpatialConvBlock(dim=16, axial_kernel=0, local_kernel=5)
    block.eval()

    h1 = torch.zeros(1, 16, 15, 15)
    h2 = torch.zeros(1, 16, 15, 15)
    impulse = torch.randn(16)
    h1[0, :, 5, 5] = impulse
    h2[0, :, 8, 9] = impulse

    assert block.dwconv_wide is not None
    with torch.no_grad():
        y1 = block.dwconv_wide(h1)
        y2 = block.dwconv_wide(h2)

    # Interior 5x5 patch around (5,5) matches shifted 5x5 patch around (8,9)
    assert torch.allclose(y1[0, :, 3:8, 3:8], y2[0, :, 6:11, 7:12], atol=1e-6)
    # Corner at Chebyshev distance 2 receives nonzero response in a single pass
    assert y1[0, :, 3, 3].abs().max().item() > 0.0

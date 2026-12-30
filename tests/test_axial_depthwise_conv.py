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
    assert params < 150_000, f"Expected compact parameter count at dim=96, got {params}"

    # Block 0 retains 3x3 depthwise conv + global row/col projections
    b0 = model.net.blocks[0]
    assert b0.axial_kernel == 0
    assert b0.dwconv is not None
    assert b0.dw_row is None and b0.dw_col is None
    assert b0.row_proj is not None and b0.col_proj is not None

    # Final block combines 3x3 depthwise conv with O(L) 1D depthwise axial convs (1x7 + 7x1)
    # while retaining global row/col projections
    b1 = model.net.blocks[1]
    assert b1.axial_kernel == 7
    assert b1.dwconv is not None
    assert b1.dwconv.kernel_size == (3, 3)
    assert b1.dwconv.padding == (1, 1)
    assert b1.dwconv.groups == 96
    assert b1.dwconv.bias is not None
    assert b1.dw_row is not None and b1.dw_col is not None
    assert b1.dw_row.kernel_size == (1, 7)
    assert b1.dw_row.padding == (0, 3)
    assert b1.dw_row.groups == 96
    assert b1.dw_row.bias is None
    assert b1.dw_col.kernel_size == (7, 1)
    assert b1.dw_col.padding == (3, 0)
    assert b1.dw_col.groups == 96
    assert b1.dw_col.bias is None
    assert b1.row_proj is not None and b1.col_proj is not None

    # Zero fixed-size spatial buffers registered on the model
    assert list(model.buffers()) == []


def test_axial_dwconv_relative_translation_equivariance() -> None:
    torch = pytest.importorskip("torch")
    from src.model import SpatialConvBlock

    torch.manual_seed(0)
    block = SpatialConvBlock(dim=16, axial_kernel=7)
    block.eval()

    # Compare combined 3x3 + axial conv response to two interior shifted impulses
    h1 = torch.zeros(1, 16, 15, 15)
    h2 = torch.zeros(1, 16, 15, 15)
    impulse = torch.randn(16)
    h1[0, :, 6, 6] = impulse
    h2[0, :, 8, 9] = impulse

    assert block.dwconv is not None and block.dwconv.bias is not None
    assert block.dw_row is not None and block.dw_col is not None
    assert block.dw_row.bias is None and block.dw_col.bias is None
    with torch.no_grad():
        # Zero bias to test pure linear shift equivariance
        block.dwconv.bias.zero_()
        y1 = block.dwconv(h1) + block.dw_row(h1) + block.dw_col(h1)
        y2 = block.dwconv(h2) + block.dw_row(h2) + block.dw_col(h2)

    # Interior 7x7 cross and 3x3 local neighborhood (including diagonals) match after shift
    assert torch.allclose(y1[0, :, 6, 3:10], y2[0, :, 8, 6:13], atol=1e-6)
    assert torch.allclose(y1[0, :, 3:10, 6], y2[0, :, 5:12, 9], atol=1e-6)
    assert torch.allclose(y1[0, :, 5:8, 5:8], y2[0, :, 7:10, 8:11], atol=1e-6)


@pytest.mark.parametrize("grid_h,grid_w", [(8, 8), (9, 9), (15, 15), (7, 13)])
def test_forward_backward_arbitrary_grid_shapes(grid_h: int, grid_w: int) -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(123)
    model = TinyRecursiveModel(vocab_size=12, dim=96, depth=2, n_sup_steps=2)
    model.train()

    bsz = 2
    seq_len = grid_h * grid_w
    x = torch.randint(0, 12, (bsz, seq_len))
    y = torch.randint(0, 12, (bsz, seq_len))

    loss, _ = model.compute_loss(x, y, grid_h=grid_h, grid_w=grid_w)
    assert torch.isfinite(loss)
    loss.backward()

    final_block = model.net.blocks[-1]
    assert final_block.dwconv is not None and final_block.dwconv.bias is not None
    assert final_block.dwconv.weight.grad is not None and torch.isfinite(final_block.dwconv.weight.grad).all()
    assert final_block.dwconv.bias.grad is not None and torch.isfinite(final_block.dwconv.bias.grad).all()
    assert final_block.dw_row is not None and final_block.dw_col is not None
    assert final_block.dw_row.weight.grad is not None and torch.isfinite(final_block.dw_row.weight.grad).all()
    assert final_block.dw_col.weight.grad is not None and torch.isfinite(final_block.dw_col.weight.grad).all()
    assert final_block.row_proj.weight.grad is not None and torch.isfinite(final_block.row_proj.weight.grad).all()
    assert final_block.col_proj.weight.grad is not None and torch.isfinite(final_block.col_proj.weight.grad).all()

    model.eval()
    preds, exits = model.predict(x, grid_h=grid_h, grid_w=grid_w, max_steps=4, min_steps=2)
    assert preds.shape == (bsz, seq_len)
    assert exits.shape == (bsz,)

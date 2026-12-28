"""Unit tests for bottleneck 2D RoPE axial attention in the final SpatialConvBlock."""

from __future__ import annotations

import pytest


def test_resolution_invariant_net_block_configuration() -> None:
    torch = pytest.importorskip("torch")
    from eval.benchmark import MAX_PARAMS
    from src.model import BottleneckAxialRoPEAttention, TinyRecursiveModel

    model = TinyRecursiveModel(vocab_size=12, dim=128, depth=2)
    params = sum(p.numel() for p in model.parameters())
    assert params <= MAX_PARAMS, f"Expected params <= {MAX_PARAMS}, got {params}"
    assert params < 250_000, f"Expected compact parameter count, got {params}"

    # Block 0 remains lightweight with dwconv + row/col mean projections
    b0 = model.net.blocks[0]
    assert b0.use_axial_attn is False
    assert b0.axial_attn is None
    assert b0.row_proj is not None and b0.col_proj is not None
    assert b0.dwconv is not None

    # Final block replaces row_proj/col_proj with bottleneck 2D RoPE axial attention while retaining dwconv
    b1 = model.net.blocks[1]
    assert b1.use_axial_attn is True
    assert isinstance(b1.axial_attn, BottleneckAxialRoPEAttention)
    assert b1.row_proj is None and b1.col_proj is None
    assert b1.dwconv is not None
    assert b1.axial_attn.attn_dim == 32
    assert b1.axial_attn.num_heads == 4
    assert b1.axial_attn.head_dim == 8
    assert b1.axial_attn.qkv.in_features == 128
    assert b1.axial_attn.qkv.out_features == 96
    assert b1.axial_attn.out_proj.in_features == 64
    assert b1.axial_attn.out_proj.out_features == 128

    # No fixed-size spatial buffers registered on the model
    assert list(b1.axial_attn.buffers()) == []
    assert list(model.buffers()) == []


def test_1d_rope_relative_position_property() -> None:
    torch = pytest.importorskip("torch")
    from src.model import _apply_1d_rope, _build_1d_rope

    torch.manual_seed(0)
    cos, sin = _build_1d_rope(max_len=16, head_dim=8, device=torch.device("cpu"), dtype=torch.float32)
    assert cos.shape == (16, 4)
    assert sin.shape == (16, 4)

    q_vec = torch.randn(1, 1, 1, 8)
    k_vec = torch.randn(1, 1, 1, 8)
    q = q_vec.expand(1, 1, 16, 8)
    k = k_vec.expand(1, 1, 16, 8)

    q_rot = _apply_1d_rope(q, cos.view(1, 1, 16, 4), sin.view(1, 1, 16, 4))
    k_rot = _apply_1d_rope(k, cos.view(1, 1, 16, 4), sin.view(1, 1, 16, 4))

    # Dot product q_rot[i] . k_rot[j] depends only on relative offset (i - j)
    dot_2_5 = (q_rot[0, 0, 2] * k_rot[0, 0, 5]).sum()
    dot_7_10 = (q_rot[0, 0, 7] * k_rot[0, 0, 10]).sum()
    dot_2_6 = (q_rot[0, 0, 2] * k_rot[0, 0, 6]).sum()
    assert torch.allclose(dot_2_5, dot_7_10, atol=1e-5)
    assert not torch.allclose(dot_2_5, dot_2_6, atol=1e-3)


@pytest.mark.parametrize("grid_h,grid_w", [(8, 8), (9, 9), (15, 15), (7, 13)])
def test_forward_backward_arbitrary_grid_shapes(grid_h: int, grid_w: int) -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(123)
    model = TinyRecursiveModel(vocab_size=12, dim=128, depth=2, n_sup_steps=2)
    model.train()

    bsz = 2
    seq_len = grid_h * grid_w
    x = torch.randint(0, 12, (bsz, seq_len))
    y = torch.randint(0, 12, (bsz, seq_len))

    loss, _ = model.compute_loss(x, y, grid_h=grid_h, grid_w=grid_w)
    assert torch.isfinite(loss)
    loss.backward()

    attn = model.net.blocks[-1].axial_attn
    assert attn is not None
    assert attn.qkv.weight.grad is not None and torch.isfinite(attn.qkv.weight.grad).all()
    assert attn.out_proj.weight.grad is not None and torch.isfinite(attn.out_proj.weight.grad).all()
    assert model.net.blocks[-1].dwconv.weight.grad is not None

    model.eval()
    preds, exits = model.predict(x, grid_h=grid_h, grid_w=grid_w, max_steps=4, min_steps=2)
    assert preds.shape == (bsz, seq_len)
    assert exits.shape == (bsz,)

"""Unit tests for exact-MAC-parity SwiGLU channel_mlp in SpatialConvBlock."""

from __future__ import annotations

import pytest


def test_swiglu_dimensions_mac_parity_and_compact_params() -> None:
    pytest.importorskip("torch")
    from eval.benchmark import MAX_PARAMS
    from src.model import SpatialConvBlock, SwiGLU, TinyRecursiveModel

    model = TinyRecursiveModel(vocab_size=5, dim=96, depth=2)
    params = sum(p.numel() for p in model.parameters())
    assert params <= MAX_PARAMS, f"Expected params <= {MAX_PARAMS}, got {params}"
    assert params < 120_000, f"Expected compact parameter count < 120_000 at dim=96, got {params}"

    dim = 96
    expansion = 2.0
    baseline_hidden = max(32, int(dim * expansion))
    baseline_macs = 2 * dim * baseline_hidden

    for block in model.net.blocks:
        mlp = block.channel_mlp
        assert isinstance(mlp, SwiGLU)
        assert mlp.dim == dim
        assert mlp.hidden_dim == 128
        assert mlp.w_gate_val.in_features == dim
        assert mlp.w_gate_val.out_features == 2 * 128
        assert mlp.w_gate_val.bias is not None
        assert mlp.w_out.in_features == 128
        assert mlp.w_out.out_features == dim
        assert mlp.w_out.bias is not None

        # Exact matmul MAC parity per token per block: 3 * dim * glu_hidden == 2 * dim * channel_hidden == 36,864
        swiglu_macs = (
            mlp.w_gate_val.in_features * mlp.w_gate_val.out_features
            + mlp.w_out.in_features * mlp.w_out.out_features
        )
        assert swiglu_macs == baseline_macs == 36_864

    # Narrow width clamps glu_hidden to 32
    narrow_block = SpatialConvBlock(dim=16, axial_kernel=7)
    assert isinstance(narrow_block.channel_mlp, SwiGLU)
    assert narrow_block.channel_mlp.hidden_dim == 32
    assert narrow_block.channel_mlp.w_gate_val.out_features == 64
    assert narrow_block.channel_mlp.w_out.in_features == 32


@pytest.mark.parametrize("grid_h,grid_w", [(8, 8), (9, 9), (15, 15), (7, 13)])
def test_swiglu_forward_backward_arbitrary_grid_shapes(grid_h: int, grid_w: int) -> None:
    torch = pytest.importorskip("torch")
    from src.model import SwiGLU, TinyRecursiveModel

    torch.manual_seed(42)
    model = TinyRecursiveModel(vocab_size=12, dim=96, depth=2, n_sup_steps=2)
    model.train()

    bsz = 2
    seq_len = grid_h * grid_w
    x = torch.randint(0, 12, (bsz, seq_len))
    y = torch.randint(0, 12, (bsz, seq_len))

    loss, _ = model.compute_loss(x, y, grid_h=grid_h, grid_w=grid_w)
    assert torch.isfinite(loss)
    loss.backward()

    for block in model.net.blocks:
        mlp = block.channel_mlp
        assert isinstance(mlp, SwiGLU)
        assert mlp.w_gate_val.weight.grad is not None and torch.isfinite(mlp.w_gate_val.weight.grad).all()
        assert mlp.w_out.weight.grad is not None and torch.isfinite(mlp.w_out.weight.grad).all()
        assert mlp.w_gate_val.bias is not None
        assert mlp.w_out.bias is not None
        assert mlp.w_gate_val.bias.grad is not None and torch.isfinite(mlp.w_gate_val.bias.grad).all()
        assert mlp.w_out.bias.grad is not None and torch.isfinite(mlp.w_out.bias.grad).all()

    model.eval()
    preds, exits = model.predict(x, grid_h=grid_h, grid_w=grid_w, max_steps=4, min_steps=2)
    assert preds.shape == (bsz, seq_len)
    assert exits.shape == (bsz,)


def test_swiglu_bias_false_support() -> None:
    torch = pytest.importorskip("torch")
    from src.model import SwiGLU

    torch.manual_seed(7)
    mlp_bias = SwiGLU(dim=96, hidden_dim=128, bias=True)
    mlp_no_bias = SwiGLU(dim=96, hidden_dim=128, bias=False)

    assert mlp_no_bias.w_gate_val.bias is None
    assert mlp_no_bias.w_out.bias is None

    params_bias = sum(p.numel() for p in mlp_bias.parameters())
    params_no_bias = sum(p.numel() for p in mlp_no_bias.parameters())
    assert params_no_bias == 3 * 96 * 128 == 36_864
    assert params_bias - params_no_bias == 2 * 128 + 96 == 352

    x = torch.randn(2, 7, 13, 96, requires_grad=True)
    out = mlp_no_bias(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert mlp_no_bias.w_gate_val.weight.grad is not None and torch.isfinite(mlp_no_bias.w_gate_val.weight.grad).all()
    assert mlp_no_bias.w_out.weight.grad is not None and torch.isfinite(mlp_no_bias.w_out.weight.grad).all()

"""Unit tests for 3x3 local average-pooling cross-channel projection in SpatialConvBlock."""

from __future__ import annotations

import pytest


@pytest.mark.parametrize(
    "vocab_size,expected_params",
    [(5, 162_966), (10, 163_691), (12, 163_981)],
)
def test_local_proj_parameter_count_and_configuration(vocab_size: int, expected_params: int) -> None:
    """Verify exact dim=96 parameter counts, local_proj init/shape, and zero registered buffers."""
    torch = pytest.importorskip("torch")
    from eval.benchmark import MAX_PARAMS
    from src.model import TinyRecursiveModel

    torch.manual_seed(0)
    dim = 96
    model = TinyRecursiveModel(vocab_size=vocab_size, dim=dim, depth=2)
    params = sum(p.numel() for p in model.parameters())
    assert params == expected_params, f"Expected {expected_params} params for vocab={vocab_size}, got {params}"
    assert params <= MAX_PARAMS
    assert params < 175_000

    model_128 = TinyRecursiveModel(vocab_size=vocab_size, dim=128, depth=2)
    params_128 = sum(p.numel() for p in model_128.parameters())
    assert params < 0.6 * params_128

    for block in model.net.blocks:
        assert block.local_proj is not None
        assert block.local_proj.in_features == dim
        assert block.local_proj.out_features == dim
        assert block.local_proj.bias is None
        assert sum(p.numel() for p in block.local_proj.parameters()) == dim * dim
        empirical_std = block.local_proj.weight.std().item()
        assert empirical_std == pytest.approx(0.02, rel=0.15)

    assert list(model.buffers()) == []


def test_local_proj_weight_decay_group_placement() -> None:
    """local_proj.weight in every SpatialConvBlock belongs to the decoupled weight-decay group."""
    pytest.importorskip("torch")
    from src.model import TinyRecursiveModel
    from src.train import _build_optimizer

    model = TinyRecursiveModel(vocab_size=10, dim=96, depth=2)
    optimizer = _build_optimizer(model, lr=3e-3, weight_decay=0.05)

    decay_ids = {id(p) for p in optimizer.param_groups[0]["params"]}
    no_decay_ids = {id(p) for p in optimizer.param_groups[1]["params"]}

    assert len(model.net.blocks) == 2
    for block in model.net.blocks:
        assert id(block.local_proj.weight) in decay_ids
        assert id(block.local_proj.weight) not in no_decay_ids


def test_local_avg_pool_projection_3x3_cross_channel_mixing() -> None:
    """An impulse in channel 0 mixes into channel 1 across its 3x3 neighborhood and nowhere outside it."""
    torch = pytest.importorskip("torch")
    from src.model import SpatialConvBlock

    dim = 16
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

        # Route channel 0 into channel 1 via local_proj
        block.local_proj.weight.zero_()
        block.local_proj.weight[1, 0] = 1.0

    block.eval()
    x = torch.zeros(1, 9, 9, dim)
    x[0, 4, 4, 0] = 1.0

    with torch.inference_mode():
        out = block(x)

    delta_ch1 = out[0, :, :, 1] - x[0, :, :, 1]
    # Every cell in the 3x3 neighborhood around (4, 4) receives a positive cross-channel signal
    assert (delta_ch1[3:6, 3:6] > 0.0).all()
    # Every cell outside the 3x3 neighborhood receives zero signal
    mask_3x3 = torch.zeros(9, 9, dtype=torch.bool)
    mask_3x3[3:6, 3:6] = True
    assert torch.all(delta_ch1[~mask_3x3] == 0.0)


@pytest.mark.parametrize(
    "axial_kernel,use_global_attn",
    [(0, True), (0, False), (7, False), (7, True)],
)
def test_local_proj_eval_fast_path_parity_and_no_input_mutation(
    axial_kernel: int,
    use_global_attn: bool,
) -> None:
    """Eval fast path (inplace_input=True) matches standard forward without mutating caller input when False."""
    torch = pytest.importorskip("torch")
    from src.model import ResolutionInvariantNet, SpatialConvBlock, TinyRecursiveModel

    torch.manual_seed(19)
    dim = 32
    block = SpatialConvBlock(dim=dim, axial_kernel=axial_kernel, use_global_attn=use_global_attn)
    if block.global_attn_gate is not None:
        with torch.no_grad():
            block.global_attn_gate.uniform_(-0.5, 0.5)
    block.eval()

    x = torch.randn(2, 9, 9, dim)
    x_orig = x.clone()
    x_inplace = x.clone()

    folded_w = (
        block.global_attn_proj.weight * torch.tanh(block.global_attn_gate).view(-1, 1)
        if (
            block.global_attn_score is not None
            and block.global_attn_proj is not None
            and block.global_attn_gate is not None
        )
        else None
    )

    with torch.inference_mode():
        out_std = block._forward_impl(x, inplace_input=False)
        out_fast = block._forward_impl(x_inplace, folded_gate_weight=folded_w, inplace_input=True)

    # Caller-owned input must not be mutated when inplace_input=False
    assert torch.equal(x, x_orig)
    assert torch.allclose(out_fast, out_std, atol=1e-6)
    assert list(block.buffers()) == []

    # Check ResolutionInvariantNet._forward_eval parity
    net = ResolutionInvariantNet(dim=dim, depth=2)
    net.eval()
    x_net = torch.randn(2, 9, 9, dim)
    x_net_orig = x_net.clone()
    with torch.inference_mode():
        net_std = net(x_net)
        net_eval_out = net._forward_eval(x_net.clone(), inplace_input=True)
    assert torch.equal(x_net, x_net_orig)
    assert torch.allclose(net_eval_out, net_std, atol=1e-6)

    # Check TinyRecursiveModel.predict eval fast-path parity against fallback
    class FallbackForwardStepModel(TinyRecursiveModel):
        def forward_step(
            self,
            x_emb: torch.Tensor,
            h: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return super().forward_step(x_emb, h)

    model = TinyRecursiveModel(vocab_size=10, dim=dim, depth=2, n_sup_steps=4, alpha_jitter_std=0.0)
    fallback = FallbackForwardStepModel(vocab_size=10, dim=dim, depth=2, n_sup_steps=4, alpha_jitter_std=0.0)
    fallback.load_state_dict(model.state_dict())
    model.eval()
    fallback.eval()

    x_tok = torch.randint(0, 10, (4, 81))
    preds_fast, exits_fast = model.predict(x_tok, grid_h=9, grid_w=9, max_steps=6, min_steps=2, patience=1)
    preds_fb, exits_fb = fallback.predict(x_tok, grid_h=9, grid_w=9, max_steps=6, min_steps=2, patience=1)
    assert torch.equal(preds_fast, preds_fb)
    assert torch.equal(exits_fast, exits_fb)


@pytest.mark.parametrize("grid_h,grid_w", [(1, 1), (8, 8), (9, 9), (15, 15), (7, 13)])
def test_local_proj_gradients_and_zero_shot_resolution_invariance(grid_h: int, grid_w: int) -> None:
    """local_proj receives finite gradients in both blocks and extrapolates zero-shot to arbitrary grids."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(77)
    model = TinyRecursiveModel(vocab_size=10, dim=48, depth=2, n_sup_steps=2, alpha_jitter_std=0.0)
    model.train()

    bsz = 2
    x_train = torch.randint(0, 10, (bsz, 81))
    y_train = torch.randint(0, 10, (bsz, 81))
    loss, _ = model.compute_loss(x_train, y_train, grid_h=9, grid_w=9)
    assert torch.isfinite(loss)
    loss.backward()

    for idx, block in enumerate(model.net.blocks):
        grad = block.local_proj.weight.grad
        assert grad is not None, f"Missing gradient on block {idx} local_proj.weight"
        assert torch.isfinite(grad).all(), f"Non-finite gradient on block {idx} local_proj.weight"
        assert grad.abs().sum().item() > 0.0, f"Zero gradient on block {idx} local_proj.weight"

    # Zero-shot forward/backward and inference on arbitrary (grid_h, grid_w)
    model.zero_grad(set_to_none=True)
    seq_len = grid_h * grid_w
    x_eval = torch.randint(0, 10, (bsz, seq_len))
    y_eval = torch.randint(0, 10, (bsz, seq_len))

    loss_ood, _ = model.compute_loss(x_eval, y_eval, grid_h=grid_h, grid_w=grid_w)
    assert torch.isfinite(loss_ood)
    loss_ood.backward()
    for block in model.net.blocks:
        assert block.local_proj.weight.grad is not None
        assert torch.isfinite(block.local_proj.weight.grad).all()

    model.eval()
    preds, exits = model.predict(x_eval, grid_h=grid_h, grid_w=grid_w, max_steps=4, min_steps=2)
    assert preds.shape == (bsz, seq_len)
    assert exits.shape == (bsz,)
    assert torch.all((preds >= 0) & (preds < 10))
    assert list(model.buffers()) == []

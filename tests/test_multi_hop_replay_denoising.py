"""Unit tests for chained multi-hop replay, clean-anchored latent denoising, and OOD resolution invariance."""

from __future__ import annotations

import pytest


def test_multi_hop_replay_chaining_up_to_max_hops() -> None:
    """Multi-epoch training on a solvable task chains replay across hops 1, 2, 3 and never past max_hops=3."""
    torch = pytest.importorskip("torch")
    from src.train import train_model

    torch.manual_seed(7)
    # Identity mapping on 4x4 grids solves quickly so exact_ema > 0 and multi-hop replay activates.
    n_samples = 64
    grid_h, grid_w, vocab_size = 4, 4, 4
    train_x = torch.randint(0, vocab_size, (n_samples, grid_h * grid_w))
    train_y = train_x.clone()

    _, meta = train_model(
        train_x=train_x,
        train_y=train_y,
        grid_h=grid_h,
        grid_w=grid_w,
        vocab_size=vocab_size,
        train_budget_sec=30.0,
        seed=42,
        max_train_samples=1600,
    )

    assert meta["epochs"] >= 2
    assert meta["replay_max_hops"] == 3
    assert meta["latent_noise_std"] == pytest.approx(0.05)
    assert meta["replay_batches"] > 0

    hop_counts = meta["replay_hop_counts"]
    assert set(hop_counts.keys()) == {"1", "2", "3"}
    assert hop_counts["1"] > 0
    assert hop_counts["2"] > 0
    assert hop_counts["3"] > 0
    assert hop_counts["1"] >= hop_counts["2"] >= hop_counts["3"]


def test_clean_anchored_latent_denoising_train_and_eval() -> None:
    """Verify step/replay noise gating, clean-anchored fp drift, eval silence, and default backward compatibility."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    class RecordingIdentityModel(TinyRecursiveModel):
        """Returns h_cand = h_prev so clean-anchored cell_drift equals ||h_prev - h_prev_clean||^2."""

        def __init__(self, vocab_size: int = 5) -> None:
            super().__init__(vocab_size=vocab_size, dim=16, depth=1, n_sup_steps=3, alpha_jitter_std=0.0)
            self.recorded_h_prev: list[torch.Tensor] = []

        def _strm_step_with_cand(self, x_emb: torch.Tensor, h: torch.Tensor):
            self.recorded_h_prev.append(h.detach().clone())
            return h, h

    torch.manual_seed(0)
    model = RecordingIdentityModel(vocab_size=5)
    bsz, gh, gw = 4, 4, 4
    x = torch.zeros(bsz, gh * gw, dtype=torch.long)
    targets = x.clone()
    init_h = torch.zeros(bsz, gh, gw, model.dim)
    is_replay = torch.tensor([True, True, False, False], dtype=torch.bool)

    def _exact_hook(_mod, _inp, out):
        logits = torch.full((bsz, gh, gw, model.vocab_size), -10.0, device=out.device)
        logits.scatter_(-1, targets.view(bsz, gh, gw, 1), 10.0)
        return logits

    handle = model.out_head.register_forward_hook(_exact_hook)
    try:
        # 1) Training mode with latent_noise_std > 0:
        #    - step 1 perturbs ONLY replayed items (indices 0, 1); fresh items (2, 3) stay exact zeros
        #    - step >= 2 perturbs ALL items
        #    - clean-anchored fp_loss is strictly positive even though h_cand == h_prev
        model.train()
        model.recorded_h_prev.clear()
        torch.manual_seed(123)
        loss_noisy, meta_noisy, _ = model.compute_loss_and_state(
            x,
            targets,
            grid_h=gh,
            grid_w=gw,
            n_sup_steps=3,
            init_h=init_h,
            is_replay=is_replay,
            fp_weight=0.20,
            latent_noise_std=0.1,
        )
        assert torch.isfinite(loss_noisy)
        assert len(model.recorded_h_prev) == 3

        step1_h = model.recorded_h_prev[0]
        assert step1_h[:2].abs().max().item() > 0.0
        assert torch.allclose(step1_h[2:], torch.zeros_like(step1_h[2:]), atol=0.0)

        step2_h = model.recorded_h_prev[1]
        assert (step2_h[2:] - step1_h[2:]).abs().max().item() > 0.0

        # Because h_cand == h_prev = h_prev_clean + noise, clean-anchored drift ||h_cand - h_prev_clean||^2 > 0
        assert meta_noisy["train_fp_loss"] > 0.002

        # 2) Eval mode with latent_noise_std > 0 must inject zero noise
        model.eval()
        model.recorded_h_prev.clear()
        loss_eval_noisy, meta_eval_noisy, final_h_eval_noisy = model.compute_loss_and_state(
            x,
            targets,
            grid_h=gh,
            grid_w=gw,
            n_sup_steps=3,
            init_h=init_h,
            is_replay=is_replay,
            fp_weight=0.20,
            latent_noise_std=0.1,
        )
        assert all(torch.allclose(h_step, torch.zeros_like(h_step), atol=0.0) for h_step in model.recorded_h_prev)
        assert meta_eval_noisy["train_fp_loss"] == pytest.approx(0.0, abs=1e-7)

        # 3) Backward compatibility: omitting latent_noise_std matches latent_noise_std=0.0
        model.train()
        loss_omitted, meta_omitted, final_h_omitted = model.compute_loss_and_state(
            x,
            targets,
            grid_h=gh,
            grid_w=gw,
            n_sup_steps=3,
            init_h=init_h,
            is_replay=is_replay,
            fp_weight=0.20,
        )
        loss_zero, meta_zero, final_h_zero = model.compute_loss_and_state(
            x,
            targets,
            grid_h=gh,
            grid_w=gw,
            n_sup_steps=3,
            init_h=init_h,
            is_replay=is_replay,
            fp_weight=0.20,
            latent_noise_std=0.0,
        )
        assert torch.allclose(loss_omitted, loss_zero, atol=1e-7)
        assert torch.allclose(loss_eval_noisy, loss_zero, atol=1e-7)
        assert torch.allclose(final_h_omitted, final_h_zero, atol=1e-7)
        assert torch.allclose(final_h_eval_noisy, final_h_zero, atol=1e-7)
        assert meta_omitted["train_fp_loss"] == pytest.approx(0.0, abs=1e-7)
        assert meta_zero["train_fp_loss"] == pytest.approx(0.0, abs=1e-7)

        with pytest.raises(ValueError, match="latent_noise_std"):
            model.compute_loss_and_state(x, targets, grid_h=gh, grid_w=gw, latent_noise_std=-0.01)
    finally:
        handle.remove()


def test_zero_shot_ood_resolution_invariance_after_denoising_training() -> None:
    """A model trained on 5x5 grids with multi-hop replay + denoising runs zero-shot on 9x9 and 15x15 grids."""
    torch = pytest.importorskip("torch")
    from src.train import train_model

    torch.manual_seed(11)
    vocab_size = 5
    train_x = torch.randint(0, vocab_size, (32, 25))
    train_y = train_x.clone()

    model, meta = train_model(
        train_x=train_x,
        train_y=train_y,
        grid_h=5,
        grid_w=5,
        vocab_size=vocab_size,
        train_budget_sec=20.0,
        seed=11,
        max_train_samples=64,
    )
    assert meta["steps"] > 0
    assert sum(p.numel() for p in model.parameters()) < 2_000_000

    model.eval()
    for gh, gw in ((5, 5), (9, 9), (15, 15)):
        x_eval = torch.randint(0, vocab_size, (2, gh * gw))
        preds, exit_steps = model.predict(x_eval, grid_h=gh, grid_w=gw, max_steps=12, min_steps=3)
        assert preds.shape == (2, gh * gw)
        assert exit_steps.shape == (2,)
        assert (preds >= 0).all() and (preds < vocab_size).all()
        assert (exit_steps >= 3).all() and (exit_steps <= 12).all()

"""Unit tests for multi-timescale STRM slow-channel readout and stability halting."""

from __future__ import annotations

import pytest


def test_per_channel_timescale_ordering() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    model = TinyRecursiveModel(
        vocab_size=10,
        dim=64,
        depth=2,
        ema_alpha_min=0.05,
        ema_alpha_max=0.85,
    )
    alpha = model.get_alpha()
    assert alpha.shape == (64,)
    assert torch.all(alpha > 0.0) and torch.all(alpha < 1.0)
    assert alpha[0].item() == pytest.approx(0.85, abs=1e-4)
    assert alpha[-1].item() == pytest.approx(0.05, abs=1e-4)
    # Fast working-memory channels precede slow readout channels (monotonically non-increasing)
    assert torch.all(alpha[:-1] >= alpha[1:] - 1e-6)
    fast_alpha = alpha[: model.dim - model.slow_dim]
    slow_alpha = alpha[-model.slow_dim :]
    assert fast_alpha.mean().item() > slow_alpha.mean().item() * 2.0


def test_training_alpha_jitter_and_eval_determinism() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(0)
    model = TinyRecursiveModel(vocab_size=8, dim=32, depth=1, alpha_jitter_std=0.5)
    x_emb = torch.randn(4, 5, 5, 32)
    h = model.init_state(4, 5, 5, x_emb.device)

    model.train()
    h1 = model.strm_step(x_emb, h)
    h2 = model.strm_step(x_emb, h)
    assert not torch.allclose(h1, h2), "Expected logit-space jitter to vary updates in train mode"

    model.eval()
    e1 = model.strm_step(x_emb, h)
    e2 = model.strm_step(x_emb, h)
    assert torch.allclose(e1, e2), "Expected deterministic updates in eval mode"


def test_slow_channel_readout_shapes() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    model = TinyRecursiveModel(vocab_size=12, dim=64, depth=2, slow_dim=32)
    assert model.slow_dim == 32
    assert model.out_head.in_features == 32
    assert model.out_head.out_features == 12

    h = torch.randn(2, 6, 6, 64)
    slow_slice = model._slow_channels(h)
    assert slow_slice.shape == (2, 6, 6, 32)
    logits_a = model.out_head(slow_slice)
    assert logits_a.shape == (2, 6, 6, 12)

    # Perturbing only fast channels leaves slow-channel readout unchanged
    h_perturbed = h.clone()
    h_perturbed[..., :32] += 100.0
    logits_b = model.out_head(model._slow_channels(h_perturbed))
    assert torch.allclose(logits_a, logits_b)

    # Full state h is still fed into self.net(x_emb + h)
    x_emb = torch.randn(2, 6, 6, 64)
    model.eval()
    h_next_a, step_logits_a, halt_a = model.forward_step(x_emb, h)
    h_next_b, step_logits_b, _ = model.forward_step(x_emb, h_perturbed)
    assert h_next_a.shape == (2, 6, 6, 64)
    assert step_logits_a.shape == (2, 6, 6, 12)
    assert halt_a.shape == (2,)
    assert not torch.allclose(step_logits_a, step_logits_b)


def test_prediction_stability_early_exit() -> None:
    torch = pytest.importorskip("torch")
    from src.infer import predict_batch
    from src.model import TinyRecursiveModel

    class ControlledStepModel(TinyRecursiveModel):
        """Model whose discrete argmax grid stabilizes at puzzle-specific steps."""

        def __init__(self, stabilize_at: list[int], vocab_size: int = 5) -> None:
            super().__init__(vocab_size=vocab_size, dim=16, depth=1)
            self._stabilize_at = stabilize_at
            self._step_counter = 0

        def forward_step(
            self,
            x_emb: torch.Tensor,
            h: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            self._step_counter += 1
            bsz, grid_h, grid_w, _ = x_emb.shape
            # Encode puzzle index in token 0 of x_emb via h_init channel 0
            logits = torch.zeros(bsz, grid_h, grid_w, self.vocab_size, device=x_emb.device)
            # Recover puzzle IDs stored in h[:, 0, 0, 0]
            puzzle_ids = h[:, 0, 0, 0].long().tolist()
            for row, pid in enumerate(puzzle_ids):
                target_step = self._stabilize_at[pid]
                tok = 1 if self._step_counter >= target_step else (self._step_counter % (self.vocab_size - 1)) + 1
                # Ensure token changes every step before target_step
                if self._step_counter < target_step:
                    tok = (self._step_counter % 3) + 2
                else:
                    tok = 1
                logits[row, :, :, tok] = 10.0
            # Keep halt_logit very negative so halt_head never triggers
            halt_logit = torch.full((bsz,), -10.0, device=x_emb.device)
            return h.detach(), logits, halt_logit

        def init_state(self, batch_size: int, grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
            state = torch.zeros(batch_size, grid_h, grid_w, self.dim, device=device)
            for idx in range(batch_size):
                state[idx, :, :, 0] = float(idx)
            return state

    # Puzzle 0 stabilizes at step 1 -> stable transitions at steps 2, 3 -> halts at step 3 (min_steps=3, patience=2)
    # Puzzle 1 stabilizes at step 4 -> stable transitions at steps 5, 6 -> halts at step 6
    # Puzzle 2 never stabilizes before max_steps=8 -> runs to step 8
    model = ControlledStepModel(stabilize_at=[1, 4, 20], vocab_size=5)
    model.eval()
    x = torch.zeros(3, 16, dtype=torch.long)

    preds, exits = model.predict(x, grid_h=4, grid_w=4, max_steps=8, min_steps=3, patience=2)
    assert exits.tolist() == [3, 6, 8]
    assert torch.all(preds[0] == 1)
    assert torch.all(preds[1] == 1)
    assert torch.all(preds[2] != 1)

    # Also verify predict_batch metadata contract
    base_model = TinyRecursiveModel(vocab_size=5, dim=16, depth=1)
    base_model.eval()
    preds_b, meta = predict_batch(base_model, x, grid_h=4, grid_w=4, batch_size=2)
    assert preds_b.shape == (3, 16)
    for key in ("mean_exit_steps", "patience", "min_steps", "max_steps"):
        assert key in meta
    assert meta["patience"] == 2
    assert meta["min_steps"] == 3
    assert meta["max_steps"] == 12
    assert meta["min_steps"] <= meta["mean_exit_steps"] <= meta["max_steps"]


def test_zero_shot_9x9_to_15x15_rollout_stability() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(7)
    model = TinyRecursiveModel(vocab_size=5, dim=64, depth=2, ema_alpha_min=0.05, ema_alpha_max=0.85)

    # Brief training step on 9x9
    x_train = torch.randint(0, 5, (4, 81))
    y_train = torch.randint(0, 5, (4, 81))
    model.train()
    loss, _ = model.compute_loss(x_train, y_train, grid_h=9, grid_w=9)
    assert torch.isfinite(loss)
    loss.backward()

    # Zero-shot 24-step rollout on 15x15
    model.eval()
    x_ood = torch.randint(0, 5, (2, 225))
    x_emb = model.token_emb(x_ood.view(2, 15, 15))
    h = model.init_state(2, 15, 15, x_ood.device)

    fast_dim = model.dim - model.slow_dim
    fast_deltas: list[float] = []
    slow_deltas: list[float] = []
    with torch.no_grad():
        for _ in range(24):
            h_next, logits, _ = model.forward_step(x_emb, h)
            assert torch.isfinite(h_next).all()
            assert torch.isfinite(logits).all()
            delta = (h_next - h).abs()
            fast_deltas.append(delta[..., :fast_dim].mean().item())
            slow_deltas.append(delta[..., -model.slow_dim :].mean().item())
            h = h_next

    # Slow channels should integrate more smoothly than fast working-memory channels
    assert sum(slow_deltas) < sum(fast_deltas)
    # State norm stays bounded over 24 OOD steps
    assert h.norm(dim=-1).max().item() < 1e3

    preds, exits = model.predict(x_ood, grid_h=15, grid_w=15, max_steps=24, min_steps=3, patience=2)
    assert preds.shape == (2, 225)
    assert exits.shape == (2,)
    assert torch.all((exits >= 3) & (exits <= 24))


def test_multi_timescale_fixed_point_replay_integration() -> None:
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(11)
    model = TinyRecursiveModel(
        vocab_size=6,
        dim=32,
        depth=1,
        n_sup_steps=4,
        ema_alpha_min=0.05,
        ema_alpha_max=0.85,
        alpha_jitter_std=0.35,
    )
    model.train()

    bsz, gh, gw = 4, 5, 5
    x = torch.randint(0, 6, (bsz, gh * gw))
    y = torch.randint(0, 6, (bsz, gh * gw))

    # First pass produces detached end-of-horizon latent states for replay
    loss1, meta1, final_h = model.compute_loss_and_state(
        x,
        y,
        grid_h=gh,
        grid_w=gw,
        fp_weight=0.20,
        halt_weight=0.5,
        tail_start_step=3,
    )
    assert torch.isfinite(loss1)
    assert not final_h.requires_grad
    assert final_h.shape == (bsz, gh, gw, 32)
    assert "train_fp_loss" in meta1 and "train_halt_loss" in meta1

    # Second pass replays half the batch from detached latent states
    is_replay = torch.tensor([True, True, False, False])
    init_h = model.init_state(bsz, gh, gw, x.device).clone()
    init_h[:2] = final_h[:2]

    model.zero_grad(set_to_none=True)
    loss2, meta2, final_h2 = model.compute_loss_and_state(
        x,
        y,
        grid_h=gh,
        grid_w=gw,
        init_h=init_h,
        is_replay=is_replay,
        fp_weight=0.20,
        halt_weight=0.5,
        tail_start_step=3,
    )
    assert torch.isfinite(loss2)
    assert not final_h2.requires_grad
    assert meta2["train_fp_loss"] >= 0.0
    loss2.backward()
    assert model.log_alpha_c.grad is not None and torch.isfinite(model.log_alpha_c.grad).all()
    assert model.out_head.weight.grad is not None and torch.isfinite(model.out_head.weight.grad).all()

    # Verify predict return_stats contract in eval mode
    model.eval()
    preds, exits, stats = model.predict(
        x,
        grid_h=gh,
        grid_w=gw,
        max_steps=8,
        min_steps=3,
        patience=2,
        return_stats=True,
    )
    assert preds.shape == (bsz, gh * gw)
    assert exits.shape == (bsz,)
    for key in ("early_halt_count", "halt_head_trigger_count", "conf_trigger_count"):
        assert key in stats


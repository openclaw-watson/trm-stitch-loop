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
    for key in (
        "mean_exit_steps",
        "patience",
        "fallback_patience",
        "conf_threshold",
        "min_steps",
        "max_steps",
        "early_halt_rate",
        "conf_trigger_rate",
    ):
        assert key in meta
    assert meta["patience"] == 2
    assert meta["fallback_patience"] == 6
    assert meta["conf_threshold"] == pytest.approx(0.70)
    assert meta["min_steps"] == 3
    assert meta["max_steps"] == 36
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


def test_confidence_gated_and_fallback_halting_with_compaction() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from src.model import TinyRecursiveModel

    class ConfidenceControlledModel(TinyRecursiveModel):
        """Per-item scripted stability and minimum-cell confidence schedule."""

        def __init__(self, schedule: dict[int, tuple[int, int | None]], vocab_size: int = 4) -> None:
            # schedule[pid] = (stabilize_at, high_conf_at)
            # Before stabilize_at: token oscillates every step.
            # From stabilize_at onward: token is fixed at (pid + 1) % vocab_size.
            # Confidence is high (logit=5.0 -> softmax > 0.96) once step >= high_conf_at,
            # else low (logit=0.5 -> softmax ~ 0.35 < 0.70).
            super().__init__(vocab_size=vocab_size, dim=16, depth=1)
            self._schedule = schedule
            self._step_counter = 0
            self.active_batch_sizes: list[int] = []

        def init_state(self, batch_size: int, grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
            state = torch.zeros(batch_size, grid_h, grid_w, self.dim, device=device)
            for idx in range(batch_size):
                state[idx, :, :, 0] = float(idx)
            return state

        def forward_step(
            self,
            x_emb: torch.Tensor,
            h: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            self._step_counter += 1
            bsz, grid_h, grid_w, _ = x_emb.shape
            self.active_batch_sizes.append(bsz)
            logits = torch.zeros(bsz, grid_h, grid_w, self.vocab_size, device=x_emb.device)
            puzzle_ids = h[:, 0, 0, 0].long().tolist()
            for row, pid in enumerate(puzzle_ids):
                stabilize_at, high_conf_at = self._schedule[pid]
                if self._step_counter < stabilize_at:
                    tok = self._step_counter % self.vocab_size
                    amp = 5.0
                else:
                    tok = (pid + 1) % self.vocab_size
                    is_high = high_conf_at is not None and self._step_counter >= high_conf_at
                    amp = 5.0 if is_high else 0.5
                logits[row, :, :, tok] = amp
            halt_logit = torch.full((bsz,), -10.0, device=x_emb.device)
            return h.detach(), logits, halt_logit

    # Item 0: stabilizes at step 1, high conf from step 1 -> stable_count=2 at step 3 -> conf-gated halt at step 3
    # Item 1: stabilizes at step 1, high conf at step 5 -> stable_count>=2 at steps 3,4 (low conf) -> conf-gated halt at step 5
    # Item 2: stabilizes at step 1, never high conf -> hits fallback_patience=6 at step 7 (stable_count=6)
    # Item 3: never stabilizes -> runs to max_steps=10
    schedule = {
        0: (1, 1),
        1: (1, 5),
        2: (1, None),
        3: (99, None),
    }
    model = ConfidenceControlledModel(schedule=schedule, vocab_size=4)
    model.eval()
    x = torch.zeros(4, 16, dtype=torch.long)

    softmax_batch_sizes: list[int] = []
    orig_softmax = F.softmax

    def tracking_softmax(inp: torch.Tensor, *args, **kwargs):
        softmax_batch_sizes.append(inp.size(0))
        return orig_softmax(inp, *args, **kwargs)

    # Patch F.softmax inside src.model to verify softmax runs only on is_stable active items
    import src.model as model_module

    orig_mod_softmax = model_module.F.softmax
    model_module.F.softmax = tracking_softmax
    try:
        preds, exits, stats = model.predict(
            x,
            grid_h=4,
            grid_w=4,
            max_steps=10,
            min_steps=3,
            patience=2,
            conf_threshold=0.70,
            fallback_patience=6,
            return_stats=True,
        )
    finally:
        model_module.F.softmax = orig_mod_softmax

    assert exits.tolist() == [3, 5, 7, 10]
    assert torch.all(preds[0] == 1)
    assert torch.all(preds[1] == 2)
    assert torch.all(preds[2] == 3)
    assert stats["early_halt_count"] == 3.0
    assert stats["conf_trigger_count"] == 2.0
    assert stats["halt_head_trigger_count"] == 0.0

    # Active-item compaction: batch shrinks after steps 3, 5, and 7
    assert model.active_batch_sizes == [4, 4, 4, 3, 3, 2, 2, 1, 1, 1]

    # Softmax was called only on is_stable subset (never on unstable item 3, and never at steps 8-9 when only item 3 remains)
    # Step 3: items {0,1,2} stable -> 3
    # Step 4: items {1,2} stable -> 2
    # Step 5: items {1,2} stable -> 2
    # Step 6: item {2} stable -> 1
    # Step 7: item {2} stable -> 1
    # Steps 8,9: only item 3 active & unstable -> 0 calls
    assert softmax_batch_sizes == [3, 2, 2, 1, 1]

    # With fallback_patience=None, item 2 (stable at low confidence) runs all the way to max_steps=10
    model_no_fb = ConfidenceControlledModel(schedule=schedule, vocab_size=4)
    model_no_fb.eval()
    _, exits_no_fb, stats_no_fb = model_no_fb.predict(
        x,
        grid_h=4,
        grid_w=4,
        max_steps=10,
        min_steps=3,
        patience=2,
        conf_threshold=0.70,
        fallback_patience=None,
        return_stats=True,
    )
    assert exits_no_fb.tolist() == [3, 5, 10, 10]
    assert stats_no_fb["early_halt_count"] == 2.0
    assert stats_no_fb["conf_trigger_count"] == 2.0

    # Invalid fallback_patience raises ValueError
    with pytest.raises(ValueError, match="fallback_patience"):
        model_no_fb.predict(x, grid_h=4, grid_w=4, fallback_patience=0)


def test_predict_batch_resolution_invariance_step_budgets() -> None:
    torch = pytest.importorskip("torch")
    from src.infer import predict_batch
    from src.model import TinyRecursiveModel

    torch.manual_seed(42)
    model = TinyRecursiveModel(vocab_size=12, dim=32, depth=1)
    model.eval()

    for grid_h, grid_w, expected_max_steps in ((8, 8, 36), (9, 9, 36), (15, 15, 24)):
        x = torch.randint(0, 12, (3, grid_h * grid_w))
        preds, meta = predict_batch(model, x, grid_h=grid_h, grid_w=grid_w, batch_size=2)
        assert preds.shape == (3, grid_h * grid_w)
        assert meta["max_steps"] == expected_max_steps
        assert meta["conf_threshold"] == pytest.approx(0.70)
        assert meta["fallback_patience"] == 6
        assert meta["track_peak_conf"] is True
        assert 0.0 <= meta["early_halt_rate"] <= 1.0
        assert 0.0 <= meta["conf_trigger_rate"] <= meta["early_halt_rate"] + 1e-9
        assert 0.0 <= meta["peak_restore_rate"] <= 1.0
        assert meta["min_steps"] <= meta["mean_exit_steps"] <= meta["max_steps"]


def test_peak_confidence_drift_guard() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    import src.model as model_module
    from src.model import TinyRecursiveModel

    class DriftControlledModel(TinyRecursiveModel):
        """Scripted per-item confidence and token trajectory to test peak-confidence rollback."""

        def __init__(self, vocab_size: int = 4) -> None:
            super().__init__(vocab_size=vocab_size, dim=16, depth=1)
            self._step_counter = 0

        def init_state(self, batch_size: int, grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
            state = torch.zeros(batch_size, grid_h, grid_w, self.dim, device=device)
            for idx in range(batch_size):
                state[idx, :, :, 0] = float(idx)
            return state

        def forward_step(
            self,
            x_emb: torch.Tensor,
            h: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            self._step_counter += 1
            step = self._step_counter
            bsz, grid_h, grid_w, _ = x_emb.shape
            logits = torch.zeros(bsz, grid_h, grid_w, self.vocab_size, device=x_emb.device)
            puzzle_ids = h[:, 0, 0, 0].long().tolist()

            for row, pid in enumerate(puzzle_ids):
                if pid == 0:
                    # Item 0: oscillates and drifts after peaking at step 4 (tok=1, amp=3.0 -> high mean_conf),
                    # then drops confidence (amp=0.3) and changes token -> hits max_steps=9 -> restores tok=1.
                    if step == 4:
                        tok, amp = 1, 3.0
                    else:
                        tok, amp = (step % 2) + 2, 0.3
                elif pid == 1:
                    # Item 1: peaks at step 3 (tok=2, amp=1.5 -> below 0.70 min_conf? wait: exp(1.5)/(exp(1.5)+3)=0.599 < 0.70),
                    # then stabilizes at tok=3 with lower amp=0.4 from step 4 onward -> hits fallback_patience=4 at step 8
                    # (stable transitions 5,6,7,8 -> stable_count=4) -> restores peak tok=2!
                    if step == 3:
                        tok, amp = 2, 1.5
                    else:
                        tok, amp = 3, 0.4
                elif pid == 2:
                    # Item 2: stabilizes immediately at tok=1 with high confidence (amp=5.0 -> > 0.96 >= 0.70)
                    # -> exits via conf_gate at step 3 with tok=1 (no rollback).
                    tok, amp = 1, 5.0
                else:
                    # Item 3: never stabilizes (oscillates), confidence rises monotonically up to max_steps=9
                    # -> keeps final step prediction (tok=1 at step 9), no rollback.
                    tok = 1 if step == 9 else (step % 2) + 2
                    amp = 0.2 * step
                logits[row, :, :, tok] = amp

            halt_logit = torch.full((bsz,), -10.0, device=x_emb.device)
            return h.detach(), logits, halt_logit

    model = DriftControlledModel(vocab_size=4)
    model.eval()
    x = torch.zeros(4, 16, dtype=torch.long)

    softmax_calls = 0
    orig_softmax = F.softmax

    def counting_softmax(inp: torch.Tensor, *args, **kwargs):
        nonlocal softmax_calls
        softmax_calls += 1
        return orig_softmax(inp, *args, **kwargs)

    orig_mod_softmax = model_module.F.softmax
    model_module.F.softmax = counting_softmax
    try:
        preds, exits, stats = model.predict(
            x,
            grid_h=4,
            grid_w=4,
            max_steps=9,
            min_steps=3,
            patience=2,
            conf_threshold=0.70,
            fallback_patience=4,
            track_peak_conf=True,
            return_stats=True,
        )
    finally:
        model_module.F.softmax = orig_mod_softmax

    assert exits.tolist() == [9, 8, 3, 9]
    assert torch.all(preds[0] == 1), "Expected drifted timeout item 0 to restore peak-confidence prediction"
    assert torch.all(preds[1] == 2), "Expected drifted fallback item 1 to restore peak-confidence prediction"
    assert torch.all(preds[2] == 1), "Expected confident early-exit item 2 to keep its exit prediction"
    assert torch.all(preds[3] == 1), "Expected monotonically rising item 3 to keep final step prediction"
    assert stats["early_halt_count"] == 2.0
    assert stats["conf_trigger_count"] == 1.0
    assert stats["peak_restore_count"] == 2.0
    # Single-pass softmax reuse: called once per step for steps 3..9 (7 calls total, never duplicated for conf_gate)
    assert softmax_calls == 7


def test_compute_active_slot_cap_element_budget_scaling() -> None:
    from src.infer import compute_active_slot_cap

    # dim=128: 1_048_576 // (H * W * 128) == 8192 // (H * W)
    assert compute_active_slot_cap(15, 15, dim=128) == 36
    assert compute_active_slot_cap(9, 9, dim=128) == 101
    assert compute_active_slot_cap(8, 8, dim=128) == 128

    # dim=96: scales automatically with 1 / (H * W * dim)
    assert compute_active_slot_cap(15, 15, dim=96) == 48
    assert compute_active_slot_cap(9, 9, dim=96) == 134
    assert compute_active_slot_cap(8, 8, dim=96) == 170
    assert compute_active_slot_cap(15, 15, dim=96) > compute_active_slot_cap(15, 15, dim=128)
    assert compute_active_slot_cap(8, 8, dim=96) > compute_active_slot_cap(9, 9, dim=96) > compute_active_slot_cap(15, 15, dim=96)

    # Clamped within [16, 256] for extreme grid sizes
    assert compute_active_slot_cap(1, 1, dim=16) == 256
    assert compute_active_slot_cap(4, 4, dim=64) == 256
    assert compute_active_slot_cap(64, 64, dim=128) == 16


def test_predict_batch_bit_identical_across_grids_empty_and_explicit_cap() -> None:
    torch = pytest.importorskip("torch")
    from src.infer import predict_batch
    from src.model import TinyRecursiveModel

    torch.manual_seed(123)
    model = TinyRecursiveModel(vocab_size=10, dim=96, depth=2)
    model.eval()

    # Empty batch handling
    x_empty = torch.empty((0, 64), dtype=torch.long)
    preds_empty, meta_empty = predict_batch(model, x_empty, grid_h=8, grid_w=8)
    assert preds_empty.shape == (0, 64)
    assert meta_empty["mean_exit_steps"] == 0.0
    assert meta_empty["early_halt_rate"] == 0.0
    assert meta_empty["halt_head_trigger_rate"] == 0.0
    assert meta_empty["conf_trigger_rate"] == 0.0
    assert meta_empty["peak_restore_rate"] == 0.0
    assert meta_empty["max_steps"] == 36

    with pytest.raises(ValueError, match="batch_size"):
        predict_batch(model, x_empty, grid_h=8, grid_w=8, batch_size=0)

    # Bit-identical predictions and exit metadata vs model.predict across 8x8, 9x9, and 15x15
    for grid_h, grid_w, n_items, explicit_cap in (
        (8, 8, 12, 5),
        (9, 9, 10, 4),
        (15, 15, 8, 3),
    ):
        x = torch.randint(0, 10, (n_items, grid_h * grid_w))
        max_steps = 36 if grid_h * grid_w <= 100 else 24

        ref_preds, ref_exits, ref_stats = model.predict(
            x,
            grid_h=grid_h,
            grid_w=grid_w,
            max_steps=max_steps,
            min_steps=3,
            patience=2,
            conf_threshold=0.70,
            fallback_patience=6,
            track_peak_conf=True,
            return_stats=True,
        )
        ref_meta = {
            "mean_exit_steps": round(ref_exits.float().mean().item(), 2),
            "patience": 2,
            "stability_patience": 2,
            "fallback_patience": 6,
            "conf_threshold": 0.70,
            "track_peak_conf": True,
            "min_steps": 3,
            "max_steps": max_steps,
            "early_halt_rate": round(ref_stats["early_halt_count"] / n_items, 4),
            "halt_head_trigger_rate": round(ref_stats["halt_head_trigger_count"] / n_items, 4),
            "conf_trigger_rate": round(ref_stats["conf_trigger_count"] / n_items, 4),
            "peak_restore_rate": round(ref_stats["peak_restore_count"] / n_items, 4),
        }

        for cap in (None, explicit_cap):
            preds, meta = predict_batch(model, x, grid_h=grid_h, grid_w=grid_w, batch_size=cap)
            assert torch.equal(preds, ref_preds), f"Mismatch for {(grid_h, grid_w)} cap={cap}"
            assert meta == ref_meta, f"Meta mismatch for {(grid_h, grid_w)} cap={cap}: {meta} != {ref_meta}"


def test_predict_batch_continuous_refill_heterogeneous_halt_steps() -> None:
    torch = pytest.importorskip("torch")
    from src.infer import predict_batch
    from src.model import TinyRecursiveModel

    class PerPuzzleScheduleModel(TinyRecursiveModel):
        """Encodes puzzle ID in x[:, 0] and tracks per-slot step count in h[..., 0] so
        both model.predict and continuous refilling execute identical per-puzzle trajectories."""

        def __init__(self, schedules: list[tuple[int, int | None, int | None]], vocab_size: int = 8) -> None:
            # schedules[pid] = (stabilize_at, high_conf_at, peak_step)
            super().__init__(vocab_size=vocab_size, dim=16, depth=1)
            self._schedules = schedules
            self.active_batch_sizes: list[int] = []

        def init_state(self, batch_size: int, grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
            return torch.zeros(batch_size, grid_h, grid_w, self.dim, device=device)

        def forward_step(
            self,
            x_emb: torch.Tensor,
            h: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            bsz, grid_h, grid_w, _ = x_emb.shape
            self.active_batch_sizes.append(bsz)
            h_next = h.clone()
            h_next[:, :, :, 0] = h_next[:, :, :, 0] + 1.0
            steps = h_next[:, 0, 0, 0].long().tolist()

            # Recover puzzle ID from nearest embedding row of cell (0, 0)
            emb_table = self.token_emb.weight  # [V, D]
            pids = (x_emb[:, 0, 0, :].unsqueeze(1) - emb_table.unsqueeze(0)).abs().sum(dim=-1).argmin(dim=-1).tolist()

            logits = torch.zeros(bsz, grid_h, grid_w, self.vocab_size, device=x_emb.device)
            for row, (pid, step) in enumerate(zip(pids, steps)):
                stabilize_at, high_conf_at, peak_step = self._schedules[pid]
                if peak_step is not None and step == peak_step:
                    tok, amp = 7, 2.5
                elif step < stabilize_at:
                    tok, amp = (step % 3) + 1, 0.3
                else:
                    tok = (pid % 4) + 2
                    is_high = high_conf_at is not None and step >= high_conf_at
                    amp = 5.0 if is_high else 0.4
                logits[row, :, :, tok] = amp

            halt_logit = torch.full((bsz,), -10.0, device=x_emb.device)
            return h_next.detach(), logits, halt_logit

    # 6 heterogeneous puzzles covering:
    # - pid 0: fast confident exit at step 3
    # - pid 1: delayed confident exit at step 6
    # - pid 2: fallback exit at step 10 with peak-confidence restore from step 3
    # - pid 3: timeout at max_steps=36 with peak-confidence restore from step 5
    # - pid 4: fast confident exit at step 3 (refilled into pid 0's slot)
    # - pid 5: fallback exit at step 8 without earlier higher peak (refilled into second freed slot)
    schedules: list[tuple[int, int | None, int | None]] = [
        (1, 1, None),
        (1, 6, None),
        (4, None, 3),
        (99, None, 5),
        (1, 1, None),
        (2, None, None),
    ]
    model = PerPuzzleScheduleModel(schedules=schedules, vocab_size=8)
    model.eval()

    x = torch.arange(len(schedules), dtype=torch.long).unsqueeze(1).repeat(1, 16)

    ref_preds, ref_exits, ref_stats = model.predict(
        x,
        grid_h=4,
        grid_w=4,
        max_steps=36,
        min_steps=3,
        patience=2,
        conf_threshold=0.70,
        fallback_patience=6,
        track_peak_conf=True,
        return_stats=True,
    )
    ref_meta = {
        "mean_exit_steps": round(ref_exits.float().mean().item(), 2),
        "patience": 2,
        "stability_patience": 2,
        "fallback_patience": 6,
        "conf_threshold": 0.70,
        "track_peak_conf": True,
        "min_steps": 3,
        "max_steps": 36,
        "early_halt_rate": round(ref_stats["early_halt_count"] / len(schedules), 4),
        "halt_head_trigger_rate": round(ref_stats["halt_head_trigger_count"] / len(schedules), 4),
        "conf_trigger_rate": round(ref_stats["conf_trigger_count"] / len(schedules), 4),
        "peak_restore_rate": round(ref_stats["peak_restore_count"] / len(schedules), 4),
    }

    model.active_batch_sizes.clear()
    preds, meta = predict_batch(model, x, grid_h=4, grid_w=4, batch_size=3)

    assert torch.equal(preds, ref_preds)
    assert meta == ref_meta
    # Active batch size must stay at cap=3 while queued puzzles remain (refilled in place),
    # never exceed cap=3, and only compact once the queue is empty.
    assert max(model.active_batch_sizes) == 3
    assert model.active_batch_sizes[:6] == [3, 3, 3, 3, 3, 3]
    assert model.active_batch_sizes[-1] == 1





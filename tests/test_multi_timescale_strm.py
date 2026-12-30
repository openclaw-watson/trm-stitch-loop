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
        assert meta["peak_patience"] == 7
        assert 0.0 <= meta["early_halt_rate"] <= 1.0
        assert 0.0 <= meta["conf_trigger_rate"] <= meta["early_halt_rate"] + 1e-9
        assert 0.0 <= meta["peak_restore_rate"] <= 1.0
        assert 0.0 <= meta["peak_halt_rate"] <= meta["early_halt_rate"] + 1e-9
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


def test_peak_patience_staleness_exit_gate() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    import src.model as model_module
    from src.model import TinyRecursiveModel

    class PeakPatienceControlledModel(TinyRecursiveModel):
        """Scripted per-item trajectory to verify peak-staleness exit, rollback, and compaction."""

        def __init__(self, vocab_size: int = 4) -> None:
            super().__init__(vocab_size=vocab_size, dim=16, depth=1)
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
            step = self._step_counter
            bsz, grid_h, grid_w, _ = x_emb.shape
            self.active_batch_sizes.append(bsz)
            logits = torch.zeros(bsz, grid_h, grid_w, self.vocab_size, device=x_emb.device)
            puzzle_ids = h[:, 0, 0, 0].long().tolist()

            for row, pid in enumerate(puzzle_ids):
                if pid == 0:
                    # Item 0: peaks at step 4 (tok=1, amp=3.0), then oscillates with low amp=0.3.
                    # With peak_patience=3, exits at step 4 + 3 = 7 and restores tok=1.
                    if step == 4:
                        tok, amp = 1, 3.0
                    else:
                        tok, amp = (step % 2) + 2, 0.3
                elif pid == 1:
                    # Item 1: peaks at step 3 (tok=2, amp=1.5), then stabilizes at tok=3 (amp=0.4) from step 4.
                    # With fallback_patience=6 and peak_patience=3, hits peak_stale_gate at step 3 + 3 = 6
                    # before fallback_patience (which would be step 10), and restores tok=2.
                    if step == 3:
                        tok, amp = 2, 1.5
                    else:
                        tok, amp = 3, 0.4
                elif pid == 2:
                    # Item 2: stabilizes immediately at tok=1 with high confidence (amp=5.0 -> > 0.96 >= 0.70)
                    # -> exits via conf_gate at step 3 with tok=1 (no rollback, no peak_halt_count).
                    tok, amp = 1, 5.0
                else:
                    # Item 3: oscillates but confidence rises monotonically up to max_steps=10
                    # -> never stale, runs to step 10, keeps final prediction (tok=1).
                    tok = 1 if step == 10 else (step % 2) + 2
                    amp = 0.2 * step
                logits[row, :, :, tok] = amp

            halt_logit = torch.full((bsz,), -10.0, device=x_emb.device)
            return h.detach(), logits, halt_logit

    x = torch.zeros(4, 16, dtype=torch.long)

    # 1. Peak-staleness exit, rollback, active-batch compaction, and single-pass softmax reuse
    model = PeakPatienceControlledModel(vocab_size=4)
    model.eval()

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
            max_steps=10,
            min_steps=3,
            patience=2,
            conf_threshold=0.70,
            fallback_patience=6,
            track_peak_conf=True,
            peak_patience=3,
            return_stats=True,
        )
    finally:
        model_module.F.softmax = orig_mod_softmax

    assert exits.tolist() == [7, 6, 3, 10]
    assert torch.all(preds[0] == 1), "Expected peak-stale item 0 to restore peak prediction"
    assert torch.all(preds[1] == 2), "Expected peak-stale item 1 to restore peak prediction"
    assert torch.all(preds[2] == 1), "Expected confident early-exit item 2 to keep its exit prediction"
    assert torch.all(preds[3] == 1), "Expected monotonically rising item 3 to keep final step prediction"
    assert stats["early_halt_count"] == 3.0
    assert stats["conf_trigger_count"] == 1.0
    assert stats["peak_halt_count"] == 2.0
    assert stats["peak_restore_count"] == 2.0
    # Active-batch compaction: 4 active for steps 1..3, 3 active for steps 4..6, 2 active at step 7, 1 active for steps 8..10
    assert model.active_batch_sizes == [4, 4, 4, 3, 3, 3, 2, 1, 1, 1]
    # Single-pass softmax reuse: called once per step for steps 3..10 (8 calls total)
    assert softmax_calls == 8

    # 2. Backward compatibility when peak_patience=None
    model_none = PeakPatienceControlledModel(vocab_size=4)
    model_none.eval()
    preds_none, exits_none, stats_none = model_none.predict(
        x,
        grid_h=4,
        grid_w=4,
        max_steps=10,
        min_steps=3,
        patience=2,
        conf_threshold=0.70,
        fallback_patience=6,
        track_peak_conf=True,
        peak_patience=None,
        return_stats=True,
    )
    assert exits_none.tolist() == [10, 10, 3, 10]
    assert torch.all(preds_none[0] == 1)
    assert torch.all(preds_none[1] == 2)
    assert stats_none["peak_halt_count"] == 0.0
    assert stats_none["peak_restore_count"] == 2.0
    assert model_none.active_batch_sizes == [4, 4, 4, 3, 3, 3, 3, 3, 3, 3]

    # 3. No-op when track_peak_conf=False even if peak_patience is provided
    model_no_track = PeakPatienceControlledModel(vocab_size=4)
    model_no_track.eval()
    _, exits_no_track, stats_no_track = model_no_track.predict(
        x,
        grid_h=4,
        grid_w=4,
        max_steps=10,
        min_steps=3,
        patience=2,
        conf_threshold=0.70,
        fallback_patience=6,
        track_peak_conf=False,
        peak_patience=3,
        return_stats=True,
    )
    assert exits_no_track.tolist() == [10, 10, 3, 10]
    assert stats_no_track["peak_halt_count"] == 0.0

    # 4. Empty batch returns peak_halt_count=0.0 in stats
    empty_x = torch.zeros(0, 16, dtype=torch.long)
    empty_preds, empty_exits, empty_stats = model.predict(
        empty_x,
        grid_h=4,
        grid_w=4,
        track_peak_conf=True,
        peak_patience=3,
        return_stats=True,
    )
    assert empty_preds.shape == (0, 16)
    assert empty_exits.shape == (0,)
    assert empty_stats["peak_halt_count"] == 0.0

    # 5. Invalid peak_patience raises ValueError
    with pytest.raises(ValueError, match="peak_patience"):
        model.predict(x, grid_h=4, grid_w=4, peak_patience=0)
    with pytest.raises(ValueError, match="peak_patience"):
        model.predict(x, grid_h=4, grid_w=4, peak_patience=-2)





"""Unit tests for gated fixed-point contraction, inverse-sparsity CE weighting, and solving-gated replay."""

from __future__ import annotations

import pytest


def test_unsolved_unchanged_cells_zero_fp_contraction() -> None:
    """On unsolved grids where only unchanged cells are argmax-correct, fp_loss must be 0.0."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    class UnchangedCorrectModel(TinyRecursiveModel):
        """Model that predicts input tokens everywhere (all unchanged cells correct, all changed cells wrong)."""

        def __init__(self, vocab_size: int = 5) -> None:
            super().__init__(vocab_size=vocab_size, dim=16, depth=1, n_sup_steps=4, alpha_jitter_std=0.0)
            self._x_ref: torch.Tensor | None = None

        def _strm_step_with_cand(self, x_emb: torch.Tensor, h: torch.Tensor):
            # Non-zero drift so any positive fp_cell_w would produce non-zero fp_loss
            h_cand = h + 1.0
            h_next = h + 0.5
            return h_next, h_cand

        def forward_logits(self, h: torch.Tensor) -> torch.Tensor:
            assert self._x_ref is not None
            bsz, gh, gw, _ = h.shape
            logits = torch.full((bsz, gh, gw, self.vocab_size), -10.0, device=h.device)
            logits.scatter_(-1, self._x_ref.view(bsz, gh, gw, 1), 10.0)
            return logits

    torch.manual_seed(0)
    model = UnchangedCorrectModel(vocab_size=5)
    # Override out_head to output exact input-matching logits (86% unchanged cells argmax-correct, 14% changed wrong)
    bsz, gh, gw = 4, 9, 9
    x = torch.zeros(bsz, gh * gw, dtype=torch.long)
    targets = x.clone()
    targets[:, :11] = 4  # ~13.6% changed cells, ~86.4% unchanged cells
    model._x_ref = x

    # Patch out_head via forward hook to return deterministic logits predicting x
    def _hook(_mod, _inp, out):
        return model.forward_logits(out.new_zeros(bsz, gh, gw, model.dim))

    handle = model.out_head.register_forward_hook(_hook)
    try:
        loss, meta, _ = model.compute_loss_and_state(
            x,
            targets,
            grid_h=gh,
            grid_w=gw,
            n_sup_steps=6,
            fp_weight=0.20,
            halt_weight=0.5,
            tail_start_step=3,
        )
        assert torch.isfinite(loss)
        assert meta["train_exact_batch"] == 0.0
        # Because exact_ok == 0 and all changed cells are incorrect, fp_cell_w must be 0.0 on all unchanged cells
        assert meta["train_fp_loss"] == pytest.approx(0.0, abs=1e-7)
    finally:
        handle.remove()


def test_solved_grid_receives_fp_contraction() -> None:
    """When a grid is fully solved (exact_ok == 1), fixed-point contraction remains active."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    class AlwaysExactModel(TinyRecursiveModel):
        def __init__(self, vocab_size: int = 5) -> None:
            super().__init__(vocab_size=vocab_size, dim=16, depth=1, n_sup_steps=4, alpha_jitter_std=0.0)
            self._targets_ref: torch.Tensor | None = None

        def _strm_step_with_cand(self, x_emb: torch.Tensor, h: torch.Tensor):
            h_cand = h + 1.0
            h_next = h + 0.5
            return h_next, h_cand

    model = AlwaysExactModel(vocab_size=5)
    bsz, gh, gw = 2, 5, 5
    x = torch.zeros(bsz, gh * gw, dtype=torch.long)
    targets = x.clone()
    targets[:, :3] = 2

    def _hook(_mod, _inp, out):
        logits = torch.full((bsz, gh, gw, model.vocab_size), -10.0, device=out.device)
        logits.scatter_(-1, targets.view(bsz, gh, gw, 1), 10.0)
        return logits

    handle = model.out_head.register_forward_hook(_hook)
    try:
        loss, meta, _ = model.compute_loss_and_state(
            x,
            targets,
            grid_h=gh,
            grid_w=gw,
            n_sup_steps=4,
            fp_weight=0.20,
            tail_start_step=3,
        )
        assert torch.isfinite(loss)
        assert meta["train_exact_batch"] == 1.0
        assert meta["train_fp_loss"] == pytest.approx(1.0, abs=1e-5)
    finally:
        handle.remove()


def test_inverse_sparsity_ce_weighting_clamping_and_annealing() -> None:
    """Verify inverse-sparsity changed-cell weight clamping [1.0, 5.0], mean-1 normalization, and annealing."""
    torch = pytest.importorskip("torch")
    from src.model import TinyRecursiveModel

    torch.manual_seed(42)
    model = TinyRecursiveModel(vocab_size=6, dim=32, depth=1, n_sup_steps=2, alpha_jitter_std=0.0)
    model.train()

    bsz, gh, gw = 4, 6, 6  # 36 cells/grid, 144 total
    # 1) Sparse-edit batch: 10% changed -> ratio 9.0 -> clamped to 5.0
    x_sparse = torch.zeros(bsz, gh * gw, dtype=torch.long)
    y_sparse = x_sparse.clone()
    y_sparse[:, :3] = 3  # 3/36 = 8.33% changed -> unchanged/changed = 11.0 -> clamped to 5.0

    loss_scale0, meta0, _ = model.compute_loss_and_state(
        x_sparse, y_sparse, grid_h=gh, grid_w=gw, changed_weight_scale=0.0, changed_weight_max=5.0
    )
    loss_default, meta_def, _ = model.compute_loss_and_state(x_sparse, y_sparse, grid_h=gh, grid_w=gw)
    assert torch.allclose(loss_scale0, loss_default, atol=1e-6)
    assert meta0["changed_cell_weight"] == pytest.approx(1.0)
    assert meta_def["changed_cell_weight"] == pytest.approx(1.0)

    loss_scale1, meta1, _ = model.compute_loss_and_state(
        x_sparse, y_sparse, grid_h=gh, grid_w=gw, changed_weight_scale=1.0, changed_weight_max=5.0
    )
    assert torch.isfinite(loss_scale1)
    assert meta1["changed_cell_weight"] == pytest.approx(5.0, abs=1e-5)

    loss_half, meta_half, _ = model.compute_loss_and_state(
        x_sparse, y_sparse, grid_h=gh, grid_w=gw, changed_weight_scale=0.5, changed_weight_max=5.0
    )
    assert torch.isfinite(loss_half)
    assert meta_half["changed_cell_weight"] == pytest.approx(3.0, abs=1e-5)

    # 2) Dense-edit batch: 60% changed -> ratio 0.67 -> clamped to 1.0
    y_dense = x_sparse.clone()
    y_dense[:, :22] = 2
    _, meta_dense, _ = model.compute_loss_and_state(
        x_sparse, y_dense, grid_h=gh, grid_w=gw, changed_weight_scale=1.0, changed_weight_max=5.0
    )
    assert meta_dense["changed_cell_weight"] == pytest.approx(1.0, abs=1e-5)

    # 3) Edge cases: all unchanged and all changed
    loss_none_ch, meta_none_ch, _ = model.compute_loss_and_state(
        x_sparse, x_sparse.clone(), grid_h=gh, grid_w=gw, changed_weight_scale=1.0, changed_weight_max=5.0
    )
    assert torch.isfinite(loss_none_ch)
    assert meta_none_ch["changed_cell_weight"] == pytest.approx(1.0, abs=1e-5)

    loss_all_ch, meta_all_ch, _ = model.compute_loss_and_state(
        x_sparse, torch.ones_like(x_sparse), grid_h=gh, grid_w=gw, changed_weight_scale=1.0, changed_weight_max=5.0
    )
    assert torch.isfinite(loss_all_ch)
    assert meta_all_ch["changed_cell_weight"] == pytest.approx(1.0, abs=1e-5)


def test_gated_replay_stays_zero_when_unsolved() -> None:
    """Verify train_model keeps replay_batches == 0 when no grids are solved."""
    torch = pytest.importorskip("torch")
    from src.train import train_model

    torch.manual_seed(123)
    # Random unlearnable labels on 6x6 grids -> train_exact_batch stays 0.0 -> replay stays gated off
    train_x = torch.randint(0, 6, (64, 36))
    train_y = torch.randint(0, 6, (64, 36))
    _, meta = train_model(
        train_x=train_x,
        train_y=train_y,
        grid_h=6,
        grid_w=6,
        vocab_size=6,
        train_budget_sec=5.0,
        seed=42,
        max_train_samples=64,
    )
    assert meta["steps"] > 0
    assert meta["exact_ema_final"] == 0.0
    assert meta["replay_batches"] == 0

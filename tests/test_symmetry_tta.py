"""Unit tests for task-aware symmetry TTA and logit averaging."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from eval.tasks import TASK_SPECS, _sudoku6_count_solutions, generate_dataset
from src.infer import (
    TASK_TTA_CONFIGS,
    _TASK_TRANSFORM_POOLS,
    get_task_symmetries,
    predict_batch,
)
from src.model import TinyRecursiveModel


def _is_valid_sudoku6_solution(board: list[int]) -> bool:
    expected = {1, 2, 3, 4, 5, 6}
    for r in range(6):
        if set(board[r * 6 : (r + 1) * 6]) != expected:
            return False
    for c in range(6):
        if {board[r * 6 + c] for r in range(6)} != expected:
            return False
    for br in (0, 2, 4):
        for bc in (0, 3):
            box = {board[(br + dr) * 6 + (bc + dc)] for dr in range(2) for dc in range(3)}
            if box != expected:
                return False
    return True


def test_predict_logits_matches_predict_contract() -> None:
    torch.manual_seed(0)
    for spec in TASK_SPECS.values():
        model = TinyRecursiveModel(vocab_size=spec.vocab_size, seq_len=spec.seq_len)
        model.eval()
        x = torch.randint(0, spec.vocab_size, (5, spec.seq_len))

        logits, exits_logits = model.predict_logits(x, max_steps=4, halt_threshold=0.5)
        preds, exits_preds = model.predict(x, max_steps=4, halt_threshold=0.5)

        assert logits.shape == (5, spec.seq_len, spec.vocab_size)
        assert exits_logits.shape == (5,)
        assert torch.equal(logits.argmax(dim=-1), preds)
        assert torch.equal(exits_logits, exits_preds)

        logits_full, exits_full = model.predict_logits(x, max_steps=4, halt_threshold=1.1)
        assert logits_full.shape == (5, spec.seq_len, spec.vocab_size)
        assert torch.all(exits_full == 4)


@pytest.mark.parametrize("task_name", ["sudoku6", "maze", "arc_mini"])
def test_symmetry_forward_then_inverse_identity_tokens_and_logits(task_name: str) -> None:
    torch.manual_seed(123)
    spec = TASK_SPECS[task_name]
    pool = _TASK_TRANSFORM_POOLS[task_name]
    assert len(pool) >= TASK_TTA_CONFIGS[task_name].num_views

    x = torch.randint(0, spec.vocab_size, (6, spec.seq_len))
    logits = torch.randn(6, spec.seq_len, spec.vocab_size)
    one_hot_logits = F.one_hot(x, num_classes=spec.vocab_size).float()

    for tfm in pool:
        x_view = tfm.apply_tokens(x)
        assert torch.equal(tfm.invert_tokens(x_view), x), f"{task_name}:{tfm.name} failed token round-trip"

        logits_view = tfm.apply_logits(logits)
        assert torch.allclose(tfm.invert_logits(logits_view), logits), (
            f"{task_name}:{tfm.name} failed logit round-trip"
        )

        # Equivariance between token transform and logit channel transform
        assert torch.equal(tfm.apply_logits(one_hot_logits).argmax(dim=-1), x_view), (
            f"{task_name}:{tfm.name} failed forward token/logit equivariance"
        )
        view_one_hot = F.one_hot(x_view, num_classes=spec.vocab_size).float()
        assert torch.equal(tfm.invert_logits(view_one_hot).argmax(dim=-1), x), (
            f"{task_name}:{tfm.name} failed inverse token/logit equivariance"
        )


def test_sudoku6_transforms_preserve_2x3_boxes_and_blanks() -> None:
    xs, ys = generate_dataset("sudoku6", count=8, seed=777)
    x_tensor = torch.tensor(xs, dtype=torch.long)
    y_tensor = torch.tensor(ys, dtype=torch.long)

    for tfm in _TASK_TRANSFORM_POOLS["sudoku6"]:
        assert tfm.token_perm[0].item() == 0, f"{tfm.name} must fix blank token 0"
        assert sorted(tfm.token_perm[1:].tolist()) == [1, 2, 3, 4, 5, 6]

        x_view = tfm.apply_tokens(x_tensor)
        y_view = tfm.apply_tokens(y_tensor)

        # Verify 0s stay 0s and non-zeros stay non-zeros
        assert torch.equal(x_view == 0, x_tensor.index_select(1, tfm.spatial_perm) == 0)

        for row_x, row_y in zip(x_view.tolist(), y_view.tolist()):
            assert _is_valid_sudoku6_solution(row_y), f"{tfm.name} broke 2x3 box/row/col Sudoku constraints"
            assert _sudoku6_count_solutions(row_x.copy(), limit=2) == 1, (
                f"{tfm.name} broke Sudoku unique-solution invariant"
            )
            for px, py in zip(row_x, row_y):
                if px != 0:
                    assert px == py


def test_arc_mini_transforms_preserve_fixed_tokens_and_rule_cue() -> None:
    xs, ys = generate_dataset("arc_mini", count=20, seed=888)
    x_tensor = torch.tensor(xs, dtype=torch.long)
    y_tensor = torch.tensor(ys, dtype=torch.long)

    for tfm in _TASK_TRANSFORM_POOLS["arc_mini"]:
        assert tfm.spatial_perm.tolist() == list(range(36)), f"{tfm.name} must keep spatial positions fixed"
        assert tfm.token_perm[0].item() == 0
        assert tfm.token_perm[4].item() == 4
        assert tfm.token_perm[5:].tolist() == [5, 6, 7, 8, 9]
        assert sorted(tfm.token_perm[1:4].tolist()) == [1, 2, 3]

        x_view = tfm.apply_tokens(x_tensor)
        y_view = tfm.apply_tokens(y_tensor)

        # Rule indicator at (0, 0) and background/fill tokens (0, 4, 5..9) must be untouched
        assert torch.equal(x_view[:, 0], x_tensor[:, 0])
        assert torch.equal(y_view[:, 0], y_tensor[:, 0])
        for fixed_tok in (0, 4, 5, 6, 7, 8, 9):
            assert torch.equal(x_view == fixed_tok, x_tensor == fixed_tok)
            assert torch.equal(y_view == fixed_tok, y_tensor == fixed_tok)


def test_maze_transforms_are_valid_dihedral_symmetries() -> None:
    pool = _TASK_TRANSFORM_POOLS["maze"]
    assert len(pool) == 8
    # All 8 spatial permutations must be distinct bijections of 0..80
    seen = set()
    for tfm in pool:
        sp = tuple(tfm.spatial_perm.tolist())
        assert sorted(sp) == list(range(81))
        assert tfm.token_perm.tolist() == [0, 1, 2, 3, 4]
        seen.add(sp)
    assert len(seen) == 8


def test_predict_batch_meta_and_combine_modes() -> None:
    torch.manual_seed(42)
    for task_name, spec in TASK_SPECS.items():
        model = TinyRecursiveModel(vocab_size=spec.vocab_size, seq_len=spec.seq_len)
        model.eval()
        x = torch.randint(0, spec.vocab_size, (4, spec.seq_len))

        preds_avg, meta_avg = predict_batch(model, x, spec=spec, combine_mode="logit_avg")
        assert preds_avg.shape == x.shape
        assert meta_avg["tta_views"] == len(get_task_symmetries(spec))
        assert meta_avg["max_steps"] == TASK_TTA_CONFIGS[task_name].max_steps
        assert "mean_exit_steps" in meta_avg

        preds_vote, meta_vote = predict_batch(model, x, spec=spec, combine_mode="majority_vote")
        assert preds_vote.shape == x.shape
        assert meta_vote["tta_views"] == meta_avg["tta_views"]
        assert meta_vote["combine_mode"] == "majority_vote"

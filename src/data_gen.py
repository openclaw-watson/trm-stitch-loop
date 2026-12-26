"""Synthetic training data & curriculum generation (EDITABLE BY STITCH LOOP).

Stitch Loop can improve training sample efficiency dramatically here:
- Easy-to-hard curricula (e.g., fewer blanks -> more blanks in Sudoku)
- Symmetry / dihedral / color-permutation augmentations
- Online hard-example mining or balanced rule sampling for Mini-ARC
"""

from __future__ import annotations

import torch
from eval.tasks import TaskSpec, generate_dataset

# Per-task default training pool sizes tuned to keep data generation < 3% of the 90s CPU budget.
DEFAULT_POOL_SIZES: dict[str, int] = {
    "sudoku6": 1200,
    "maze": 4800,
    "arc_mini": 6000,
}

AUGMENTATION_MODES: dict[str, str] = {
    "sudoku6": "digit_perm+band_stack_row_col_perm",
    "maze": "d4_dihedral_8x",
    "arc_mini": "rule_aware_color_perm",
}


def _build_maze_d4_index() -> torch.Tensor:
    """Precompute flat gather indices for all 8 dihedral (D4) symmetries of a 9x9 grid."""
    base = torch.arange(81, dtype=torch.long).reshape(9, 9)
    tables: list[torch.Tensor] = []
    for k in range(4):
        rot = torch.rot90(base, k=k, dims=(0, 1))
        tables.append(rot.reshape(-1))
        tables.append(torch.flip(rot, dims=(1,)).reshape(-1))
    return torch.stack(tables, dim=0)  # (8, 81)


_MAZE_D4_INDEX: torch.Tensor = _build_maze_d4_index()


def build_training_tensors(
    spec: TaskSpec,
    seed: int,
    num_samples: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate training (X, Y) tensors on CPU using task-appropriate pool sizes.

    Note: Always uses seeds disjoint from eval/benchmark.py dev & holdout seeds.
    """
    count = DEFAULT_POOL_SIZES.get(spec.name, 1200) if num_samples is None else num_samples
    train_seed = seed * 7919 + 13
    xs, ys = generate_dataset(spec.name, count=count, seed=train_seed)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)


def _augment_sudoku6(
    bx: torch.Tensor,
    by: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply exact 6x6 (2x3 box) Sudoku symmetries vectorized across the batch.

    Symmetries applied per grid:
    - Random permutation of digits 1..6 (keeping blank token 0 fixed)
    - Random permutation of 3 row bands (2 rows each) and rows within each band
    - Random permutation of 2 column stacks (3 columns each) and columns within each stack
    Never applies raw 6x6 matrix transpose because boxes are 2x3.
    """
    B = bx.size(0)
    device = bx.device

    # 1. Digit permutation (0 -> 0, 1..6 -> random bijection of 1..6)
    perm_1_6 = torch.rand((B, 6), generator=generator, device=device).argsort(dim=1) + 1
    zeros = torch.zeros((B, 1), dtype=torch.long, device=device)
    digit_lut = torch.cat([zeros, perm_1_6], dim=1)  # (B, 7)

    aug_x = torch.gather(digit_lut, 1, bx)
    aug_y = torch.gather(digit_lut, 1, by)

    # 2. Row band (3 bands of 2 rows) and within-band row permutations
    band_perm = torch.rand((B, 3), generator=generator, device=device).argsort(dim=1)  # (B, 3)
    band_flip = torch.randint(0, 2, (B, 3, 1), generator=generator, device=device)
    in_band = torch.cat([band_flip, 1 - band_flip], dim=2)  # (B, 3, 2)
    row_perm = (band_perm.unsqueeze(2) * 2 + in_band).reshape(B, 6)  # (B, 6)

    # 3. Column stack (2 stacks of 3 cols) and within-stack column permutations
    stack_flip = torch.randint(0, 2, (B, 1), generator=generator, device=device)
    stack_perm = torch.cat([stack_flip, 1 - stack_flip], dim=1)  # (B, 2)
    in_stack = torch.rand((B, 2, 3), generator=generator, device=device).argsort(dim=2)  # (B, 2, 3)
    col_perm = (stack_perm.unsqueeze(2) * 3 + in_stack).reshape(B, 6)  # (B, 6)

    # 4. Combine row and column permutations into a single flat gather index (B, 36)
    flat_idx = (row_perm.unsqueeze(2) * 6 + col_perm.unsqueeze(1)).reshape(B, 36)
    aug_x = torch.gather(aug_x, 1, flat_idx)
    aug_y = torch.gather(aug_y, 1, flat_idx)
    return aug_x, aug_y


def _augment_maze(
    bx: torch.Tensor,
    by: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply uniform random D4 dihedral symmetries to 9x9 maze grids."""
    B = bx.size(0)
    device = bx.device
    sym_ids = torch.randint(0, 8, (B,), generator=generator, device=device)
    d4_table = _MAZE_D4_INDEX if _MAZE_D4_INDEX.device == device else _MAZE_D4_INDEX.to(device)
    gather_idx = d4_table[sym_ids]  # (B, 81)
    return torch.gather(bx, 1, gather_idx), torch.gather(by, 1, gather_idx)


def _augment_arc_mini(
    bx: torch.Tensor,
    by: torch.Tensor,
    vocab_size: int = 10,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rule-aware color permutations to 6x6 Mini-ARC grids.

    - Preserves token 0 (background) and rule indicator tokens 5..9 at (0, 0).
    - Permutes colors 1..4 on rules 5, 6, 8, and 9.
    - Permutes only colors 1..3 (keeping color 4 fixed) on rule 7 because
      `_arc_fill_bounding_box` hardcodes interior fill to color 4.
    """
    B = bx.size(0)
    device = bx.device

    lut = torch.arange(vocab_size, dtype=torch.long, device=device).unsqueeze(0).expand(B, vocab_size).clone()

    perm4 = torch.rand((B, 4), generator=generator, device=device).argsort(dim=1) + 1  # (B, 4)
    perm3 = torch.rand((B, 3), generator=generator, device=device).argsort(dim=1) + 1  # (B, 3)
    fixed4 = torch.full((B, 1), 4, dtype=torch.long, device=device)
    perm3_fixed4 = torch.cat([perm3, fixed4], dim=1)  # (B, 4)

    is_rule7 = (bx[:, 0] == 7).unsqueeze(1)  # (B, 1)
    lut[:, 1:5] = torch.where(is_rule7, perm3_fixed4, perm4)

    return torch.gather(lut, 1, bx), torch.gather(lut, 1, by)


def augment_batch(
    bx: torch.Tensor,
    by: torch.Tensor,
    spec: TaskSpec,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply exact, vectorized, task-specific symmetry transforms jointly to (bx, by)."""
    if bx.size(0) == 0:
        return bx, by
    if spec.name == "sudoku6":
        return _augment_sudoku6(bx, by, generator=generator)
    if spec.name == "maze":
        return _augment_maze(bx, by, generator=generator)
    if spec.name == "arc_mini":
        return _augment_arc_mini(bx, by, vocab_size=spec.vocab_size, generator=generator)
    return bx, by

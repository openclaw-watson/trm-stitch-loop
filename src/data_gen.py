"""Synthetic training data & curriculum generation (EDITABLE BY STITCH LOOP).

Stitch Loop can improve training sample efficiency dramatically here:
- Easy-to-hard curricula (e.g., fewer blanks -> more blanks in Sudoku)
- Symmetry / dihedral / color-permutation augmentations
- Online hard-example mining or balanced rule sampling for Mini-ARC
"""

from __future__ import annotations

import torch
from eval.tasks import TaskSpec, generate_dataset


def build_training_tensors(
    spec: TaskSpec,
    seed: int,
    num_samples: int = 1200,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate baseline training (X, Y) tensors on CPU.

    Note: Always uses seeds disjoint from eval/benchmark.py dev & holdout seeds.
    """
    train_seed = seed * 7919 + 13
    xs, ys = generate_dataset(spec.name, count=num_samples, seed=train_seed)
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)

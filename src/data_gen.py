"""Universal batch preprocessing & curriculum hook for Benchmark v2 (EDITABLE BY STITCH LOOP).

Must remain strictly domain-agnostic: no task names or task-specific symmetries.
Examples of allowed universal techniques:
- Difficulty/entropy ordering or online hard-example weighting
- Universal batch shuffling / curriculum pacing
"""

from __future__ import annotations

import torch


def prepare_batch(
    bx: torch.Tensor,
    by: torch.Tensor,
    grid_h: int,
    grid_w: int,
    vocab_size: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Identity baseline hook for universal batch transforms."""
    del grid_h, grid_w, vocab_size, generator
    return bx, by

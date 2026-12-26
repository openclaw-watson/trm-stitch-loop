"""CPU inference wrapper with task-aware symmetry TTA and logit averaging.

Applies exact task symmetries (spatial and token/color permutations), runs neural
inference on each view, inverts both spatial positions and token-channel indices
back to the canonical frame, and averages logits across views within the CPU
latency budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from eval.tasks import TaskSpec
from src.model import TinyRecursiveModel


@dataclass(frozen=True)
class SymmetryTransform:
    """Exact bijection on grid positions and token IDs with precomputed inverses."""

    name: str
    spatial_perm: torch.Tensor
    inv_spatial_perm: torch.Tensor
    token_perm: torch.Tensor
    inv_token_perm: torch.Tensor

    @classmethod
    def from_perms(
        cls,
        name: str,
        spatial_perm: list[int],
        token_perm: list[int],
    ) -> SymmetryTransform:
        sp = torch.tensor(spatial_perm, dtype=torch.long)
        inv_sp = torch.empty_like(sp)
        inv_sp[sp] = torch.arange(len(spatial_perm), dtype=torch.long)

        tp = torch.tensor(token_perm, dtype=torch.long)
        inv_tp = torch.empty_like(tp)
        inv_tp[tp] = torch.arange(len(token_perm), dtype=torch.long)
        return cls(
            name=name,
            spatial_perm=sp,
            inv_spatial_perm=inv_sp,
            token_perm=tp,
            inv_token_perm=inv_tp,
        )

    def apply_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Transform canonical token grid [B, L] into the augmented view."""
        sp = self.spatial_perm if self.spatial_perm.device == x.device else self.spatial_perm.to(x.device)
        tp = self.token_perm if self.token_perm.device == x.device else self.token_perm.to(x.device)
        return tp[x.index_select(1, sp)]

    def invert_tokens(self, x_view: torch.Tensor) -> torch.Tensor:
        """Invert augmented token grid [B, L] back to the canonical frame."""
        inv_sp = (
            self.inv_spatial_perm
            if self.inv_spatial_perm.device == x_view.device
            else self.inv_spatial_perm.to(x_view.device)
        )
        inv_tp = (
            self.inv_token_perm
            if self.inv_token_perm.device == x_view.device
            else self.inv_token_perm.to(x_view.device)
        )
        return inv_tp[x_view.index_select(1, inv_sp)]

    def apply_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Transform canonical logits [B, L, V] into the augmented view."""
        sp = self.spatial_perm if self.spatial_perm.device == logits.device else self.spatial_perm.to(logits.device)
        inv_tp = (
            self.inv_token_perm
            if self.inv_token_perm.device == logits.device
            else self.inv_token_perm.to(logits.device)
        )
        return logits.index_select(1, sp).index_select(2, inv_tp)

    def invert_logits(self, logits_view: torch.Tensor) -> torch.Tensor:
        """Invert augmented logits [B, L, V] back to the canonical frame.

        If canonical token c maps to c' = token_perm[c], then the canonical logit
        for token c is found at channel c' = token_perm[c] of logits_view.
        """
        inv_sp = (
            self.inv_spatial_perm
            if self.inv_spatial_perm.device == logits_view.device
            else self.inv_spatial_perm.to(logits_view.device)
        )
        tp = (
            self.token_perm
            if self.token_perm.device == logits_view.device
            else self.token_perm.to(logits_view.device)
        )
        return logits_view.index_select(1, inv_sp).index_select(2, tp)


@dataclass(frozen=True)
class TaskTTAConfig:
    num_views: int
    max_steps: int
    halt_threshold: float


# Calibrated per-task TTA and halting defaults targeting <= 35.0 ms/puzzle on CPU
# (leaving >= 15.0 ms headroom below the 50.0 ms/puzzle CI guardrail).
TASK_TTA_CONFIGS: dict[str, TaskTTAConfig] = {
    "sudoku6": TaskTTAConfig(num_views=6, max_steps=8, halt_threshold=1.1),
    "maze": TaskTTAConfig(num_views=2, max_steps=8, halt_threshold=1.1),
    "arc_mini": TaskTTAConfig(num_views=6, max_steps=4, halt_threshold=0.50),
}


def _grid_perm_from_row_col(row_perm: list[int], col_perm: list[int], width: int) -> list[int]:
    return [r * width + c for r in row_perm for c in col_perm]


def _build_sudoku6_transforms() -> list[SymmetryTransform]:
    """Exact 2x3-box-preserving spatial + digit permutations (never raw 6x6 transpose)."""
    specs: list[tuple[str, list[int], list[int], list[int]]] = [
        ("identity", [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5, 6]),
        ("flip_h_shift1", [0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0], [0, 2, 3, 4, 5, 6, 1]),
        ("flip_v_shift2", [5, 4, 3, 2, 1, 0], [0, 1, 2, 3, 4, 5], [0, 3, 4, 5, 6, 1, 2]),
        ("rot180_shift3", [5, 4, 3, 2, 1, 0], [5, 4, 3, 2, 1, 0], [0, 4, 5, 6, 1, 2, 3]),
        ("band_cycle1_shift4", [3, 2, 5, 4, 1, 0], [4, 5, 3, 1, 2, 0], [0, 5, 6, 1, 2, 3, 4]),
        ("band_cycle2_shift5", [4, 5, 1, 0, 3, 2], [2, 0, 1, 5, 3, 4], [0, 6, 1, 2, 3, 4, 5]),
        ("band_swap_shift6", [1, 0, 4, 5, 2, 3], [3, 5, 4, 0, 2, 1], [0, 2, 1, 4, 3, 6, 5]),
        ("band_swap_rev", [2, 3, 1, 0, 5, 4], [1, 0, 2, 4, 3, 5], [0, 6, 5, 4, 3, 2, 1]),
    ]
    return [
        SymmetryTransform.from_perms(
            name=name,
            spatial_perm=_grid_perm_from_row_col(rows, cols, width=6),
            token_perm=digits,
        )
        for name, rows, cols, digits in specs
    ]


def _build_maze_transforms() -> list[SymmetryTransform]:
    """Exact 8x dihedral group (D4) on the 9x9 grid with identity token mapping."""
    h, w = 9, 9
    token_id = [0, 1, 2, 3, 4]
    dihedral_maps: list[tuple[str, Any]] = [
        ("identity", lambda r, c: (r, c)),
        ("rot180", lambda r, c: (h - 1 - r, w - 1 - c)),
        ("rot90", lambda r, c: (w - 1 - c, r)),
        ("rot270", lambda r, c: (c, h - 1 - r)),
        ("flip_h", lambda r, c: (r, w - 1 - c)),
        ("flip_v", lambda r, c: (h - 1 - r, c)),
        ("transpose", lambda r, c: (c, r)),
        ("anti_transpose", lambda r, c: (w - 1 - c, h - 1 - r)),
    ]
    transforms: list[SymmetryTransform] = []
    for name, fn in dihedral_maps:
        spatial_perm = [fn(r, c)[0] * w + fn(r, c)[1] for r in range(h) for c in range(w)]
        transforms.append(SymmetryTransform.from_perms(name=name, spatial_perm=spatial_perm, token_perm=token_id))
    return transforms


def _build_arc_mini_transforms() -> list[SymmetryTransform]:
    """Exact color permutations over 1..3 fixing 0 (bg), 4 (Rule 7 fill), and 5..9 (rule cues)."""
    spatial_id = list(range(36))
    color_perms: list[tuple[str, list[int]]] = [
        ("identity", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        ("cycle_231", [0, 2, 3, 1, 4, 5, 6, 7, 8, 9]),
        ("cycle_312", [0, 3, 1, 2, 4, 5, 6, 7, 8, 9]),
        ("swap_12", [0, 2, 1, 3, 4, 5, 6, 7, 8, 9]),
        ("swap_23", [0, 1, 3, 2, 4, 5, 6, 7, 8, 9]),
        ("swap_13", [0, 3, 2, 1, 4, 5, 6, 7, 8, 9]),
    ]
    return [
        SymmetryTransform.from_perms(name=name, spatial_perm=spatial_id, token_perm=perm)
        for name, perm in color_perms
    ]


_TASK_TRANSFORM_POOLS: dict[str, list[SymmetryTransform]] = {
    "sudoku6": _build_sudoku6_transforms(),
    "maze": _build_maze_transforms(),
    "arc_mini": _build_arc_mini_transforms(),
}


def get_task_symmetries(spec: TaskSpec, num_views: int | None = None) -> list[SymmetryTransform]:
    """Return the deterministic list of exact symmetry transforms for a task."""
    pool = _TASK_TRANSFORM_POOLS.get(spec.name)
    if pool is None:
        return [
            SymmetryTransform.from_perms(
                name="identity",
                spatial_perm=list(range(spec.seq_len)),
                token_perm=list(range(spec.vocab_size)),
            )
        ]
    if num_views is None:
        cfg = TASK_TTA_CONFIGS.get(spec.name)
        count = cfg.num_views if cfg is not None else 1
    else:
        count = num_views
    count = max(1, min(count, len(pool)))
    return pool[:count]


@torch.no_grad()
def predict_batch(
    model: TinyRecursiveModel,
    x: torch.Tensor,
    spec: TaskSpec,
    batch_size: int = 64,
    num_views: int | None = None,
    combine_mode: str = "logit_avg",
) -> tuple[torch.Tensor, dict[str, Any]]:
    if combine_mode not in ("logit_avg", "majority_vote"):
        raise ValueError(f"Unsupported combine_mode: {combine_mode!r}")

    cfg = TASK_TTA_CONFIGS.get(spec.name, TaskTTAConfig(num_views=1, max_steps=8, halt_threshold=0.85))
    transforms = get_task_symmetries(spec, num_views=num_views if num_views is not None else cfg.num_views)
    max_steps = cfg.max_steps
    halt_threshold = cfg.halt_threshold

    preds_all: list[torch.Tensor] = []
    exit_all: list[torch.Tensor] = []

    for i in range(0, x.size(0), batch_size):
        bx = x[i : i + batch_size]
        sum_logits: torch.Tensor | None = None
        votes: torch.Tensor | None = None

        for tfm in transforms:
            bx_view = tfm.apply_tokens(bx)
            logits_view, exits = model.predict_logits(
                bx_view,
                max_steps=max_steps,
                halt_threshold=halt_threshold,
            )
            exit_all.append(exits)

            if combine_mode == "logit_avg":
                logits_canon = tfm.invert_logits(logits_view)
                if sum_logits is None:
                    sum_logits = logits_canon
                else:
                    sum_logits = sum_logits + logits_canon
            else:
                preds_canon = tfm.invert_tokens(logits_view.argmax(dim=-1))
                if votes is None:
                    votes = torch.zeros(
                        (bx.size(0), bx.size(1), spec.vocab_size),
                        dtype=torch.int32,
                        device=bx.device,
                    )
                votes.scatter_add_(
                    2,
                    preds_canon.unsqueeze(-1),
                    torch.ones_like(preds_canon, dtype=torch.int32).unsqueeze(-1),
                )

        if combine_mode == "logit_avg":
            assert sum_logits is not None
            preds = (sum_logits / len(transforms)).argmax(dim=-1)
        else:
            assert votes is not None
            preds = votes.argmax(dim=-1)
        preds_all.append(preds)

    preds_cat = torch.cat(preds_all, dim=0)
    exits_cat = torch.cat(exit_all, dim=0)
    meta = {
        "mean_exit_steps": round(exits_cat.float().mean().item(), 2),
        "max_steps": max_steps,
        "tta_views": len(transforms),
        "halt_threshold": halt_threshold,
        "combine_mode": combine_mode,
    }
    return preds_cat, meta

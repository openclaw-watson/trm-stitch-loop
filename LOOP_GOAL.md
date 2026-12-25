# Stitch Loop Custom Goal: Tiny Recursive Reasoning on CPU

## Objective
Maximize `composite_exact_match` (mean exact-match grid solve accuracy across `sudoku6`, `maze`, and `arc_mini`) on unseen held-out puzzles, trained strictly from scratch on CPU within the time budget.

## Target KPIs
- **Primary KPI:** `composite_exact_match` (0.0 -> 1.0, higher is better; aim for >= 0.85)
- **Secondary KPIs:**
  - `sudoku6.exact_match` and `sudoku6.blank_cell_accuracy`
  - `maze.exact_match` and `maze.path_f1`
  - `arc_mini.exact_match`
  - `mean_infer_ms_per_puzzle` (lower is better)

## Hard Guardrails (PRs Failing Any Guardrail Will Be Rejected)
1. **Immutable Evaluator:** NEVER modify any file under `eval/` or `.github/workflows/`.
2. **Model Size Cap:** `param_count <= 2,000,000` per task.
3. **Training Budget:** Must finish strictly within `train_budget_sec` (90s/task on CPU).
4. **Inference Speed Cap:** `infer_ms_per_puzzle <= 50.0` ms on CPU.
5. **Genuine Neural Generalization:** Do NOT hardcode symbolic puzzle solvers, BFS, backtracking, or hand-coded ARC rules in `src/model.py` or `src/infer.py`. All predictions must come from learned neural network parameters (data augmentation and test-time voting over learned neural predictions are allowed).

## Editable Files
- `src/model.py` — Architecture, recursive state equations, halting head
- `src/train.py` — Optimizer, LR schedule, EMA weights, loss weighting, batching
- `src/data_gen.py` — Synthetic curriculum, data augmentation, hardness mixing
- `src/infer.py` — Test-time refinement steps, adaptive halting, symmetry voting

## Local Verification Command (Run Inside Cloud Sandbox Before Opening PR)
```bash
# Fast sanity check (15s budget per task):
python -m eval.benchmark --split dev --budget-sec 15

# Full dev benchmark (90s budget per task):
python -m eval.benchmark --split dev --output metrics/dev_latest.json
```

## Research Ideas Backlog (Prioritized by Expected Impact)
1. **STRM State Update (arXiv:2611.23677):** Replace TRM's dual nested `(y, z)` loops with a single recurrent state using exponential moving state updates with jittered rates for faster CPU convergence and stronger generalization.
2. **2D Spatial Inductive Bias:** Upgrade `MLPMixer1D` to a 2D axial mixer (row-mixing + column-mixing + optional 2x3 box-mixing or lightweight 2D depthwise conv) while staying <2M params and fast on CPU.
3. **EMA Weights & Grokking-Friendly Regularization:** Maintain Exponential Moving Average (EMA) weights for evaluation; tune AdamW weight decay, warmup, and label smoothing.
4. **Symmetry & Permutation Augmentation (`src/data_gen.py` & `src/infer.py`):**
   - For `sudoku6`: digit relabeling (6! permutations), band/stack swaps, transpose — plus test-time majority voting!
   - For `maze`: 8x dihedral symmetries (rotations + flips).
   - For `arc_mini`: color permutations for colors 1..4 (preserving rule indicator token 5..9 at `(0,0)`).
5. **Curriculum Learning:** Start training on easier puzzles (fewer Sudoku blanks / shorter paths) and ramp difficulty over the 90s budget.
6. **Input-Aware Conditioning & Loss Focusing:** Weight loss higher on blank cells (Sudoku) or non-trivial changed cells (Maze/ARC), and inject `x_emb` cleanly at every recursion step.
7. **Test-Time Compute Scaling (`src/infer.py`):** Tune `max_steps` vs. `halt_threshold` to trade inference ms (budget 50ms/puzzle) for higher exact-match accuracy.

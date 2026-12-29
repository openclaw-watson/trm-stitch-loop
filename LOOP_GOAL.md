# Stitch Loop Custom Goal (Benchmark v2 — Paper-Grade Universal Recursive Reasoning)

## Scientific Objective
Discover **strictly domain-agnostic** recursive reasoning mechanisms that maximize `composite_exact_match` across four hard, diverse tasks — including **zero-shot out-of-distribution (OOD) grid-size extrapolation (`9x9 -> 15x15`)** — trained from scratch on CPU under a **100% deterministic fixed-sample budget** (`32,000` training samples on 8×8/9×9 grids, `16,000` on 15×15 grids; hard `210s/task` wall-clock safety ceiling) from a fixed 2,000-example dataset.

Unlike Benchmark v1 (which reached 94.83% holdout on 6x6 Sudoku, 9x9 Maze, and 6x6 Mini-ARC, tagged `v1-94.83`), Benchmark v2 enforces **zero task-specific branching** so every winning PR represents a genuinely general algorithmic advance.

## Tasks (All Opaque to `src/`)
| Task | Train Grid | Eval Grid | Vocab | What It Tests |
| :--- | :---: | :---: | :---: | :--- |
| `sudoku9` | 9×9 (81) | 9×9 (81) | 10 | Real 9×9 Sudoku (38–46 blanks, unique solution) — hard global constraint satisfaction |
| `maze15` | 15×15 (225) | 15×15 (225) | 5 | Long-horizon multi-hop shortest-path planning (path ≥ 16) |
| `maze_ood` | **9×9 (81)** | **15×15 (225)** | 5 | **Zero-shot OOD size/depth extrapolation** — model must learn a true iterative algorithm |
| `arc_comp` | 8×8 (64) | 8×8 (64) | 12 | 6 compositional 2-step 2D visual-spatial algorithms |

## Hard Guardrails (CI-Enforced)
1. **Immutable Evaluator:** NEVER modify any file under `eval/` or `.github/workflows/`.
2. **Strict Domain-Agnosticism (AST-checked):** NEVER import `eval.*`, NEVER reference task names (`sudoku`, `maze`, `arc`, `spec.name`, `box_shape`, `maze_loss_mode`), and NEVER branch on task identity or hardcode task-specific symmetries/rules in `src/`.
3. **Resolution Invariance:** Models trained on `(H_train, W_train)` MUST run zero-shot on arbitrary `(H_eval, W_eval)` grids (`maze_ood`: 9×9 → 15×15).
4. **Fixed Training Data:** `eval/benchmark.py` passes a fixed 2,000-example training set directly to `src/train.py`. Do not generate external puzzles or leak eval logic.
5. **Resource Ceilings:** `param_count <= 2,000,000`, `samples_seen <= max_train_samples` (`32,000` on 8×8/9×9, `16,000` on 15×15), `train_wall_sec <= 210s/task` safety ceiling, and `infer_ms_per_puzzle <= 80.0 ms` on CPU. Always drive LR/schedule progress from `samples_seen / max_train_samples` (not wall-clock time) so results are 100% deterministic across CPU runners!

## Editable Files
- `src/model.py` — Universal resolution-invariant architecture, recursive update law, halting head
- `src/train.py` — Universal optimizer, LR schedule, loss formulation (e.g., class-frequency/entropy/focal/denoising), EMA
- `src/data_gen.py` — Universal (non-task-specific) batch ordering / curriculum / noise injection
- `src/infer.py` — Adaptive test-time compute depth scaling, convergence/stability halting, universal inference optimizations

## Local Verification Command
```bash
python -m pytest -q
python -m eval.benchmark --split dev --budget-sec 15
python -m eval.benchmark --split dev --output metrics/dev_latest.json
```

## Paper-Worthy Research Backlog (All Strictly Domain-Agnostic!)
1. **True Multi-Timescale STRM + Slow-Channel Readout (`arXiv:2611.23677`):** Instead of a single scalar `alpha` across all channels, assign log-spaced per-channel decay rates `alpha_c` (fast working-memory channels + slow readout channels), jittered during training, and read logits exclusively from the slow channels!
2. **Resolution-Invariant Global Mixing (2D RoPE / Relative-Pos Axial Attention or Multi-Scale Dilated Convs):** Add relative-position 2D axial attention (or gated dilated 3×3 convs + row/col/global attention) that solves BOTH 9×9 global Sudoku constraints AND generalizes zero-shot from 9×9 → 15×15!
3. **Contractive / Gated / Denoising-Recursion Updates (DRM + STRM):** Prevent state divergence when unrolling 20–48 steps on OOD 15×15 grids (e.g., norm-bounded updates, residual gating, or latent noise/denoising corruption during training so the network learns an attractive fixed point!).
4. **Universal Loss Focusing (Zero Task Hardcoding):** Automatically weight cells using purely data-driven statistics (e.g., `targets != x` changed-cell weighting, inverse batch token frequency, or focal loss) without knowing which task or token ID means what.
5. **Intrinsic Convergence / Energy Halting & Adaptive OOD Depth (`src/infer.py`):** Halt when consecutive discrete predictions stabilize with high confidence (or latent state delta `||h_t - h_{t-1}||` converges), allowing easy grids to exit fast while OOD 15×15 grids automatically think longer!
6. **Grokking & Stability Dynamics:** Decoupled weight decay (`p.ndim >= 2`), warmup, and gradient/state regularization for higher generalization from only 2,000 training examples.
7. **Ternary / 1.58-Bit Recursive Weights (`BitNet × STRM`, Optional Track):** Quantization-aware ternary linear weights for ultra-fast L1/L2 cache-resident CPU recursion.

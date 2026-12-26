# `trm-stitch-loop`: Universal CPU Tiny Recursive Reasoning Benchmark (v2)

A self-contained, CPU-native **Tiny Recursive Model (TRM / STRM)** research repository built for autonomous scientific discovery with **Google Stitch Loop**.

> **Benchmark v1 Milestone (`v1-94.83`):** Starting from `28.92%` holdout exact match (`6.38 ms/puzzle`), Stitch Loop autonomously climbed to **`94.83%` holdout exact match (`1.09 ms/puzzle`)** across `sudoku6` (`98.75%`), `maze` (`90.50%`), and `arc_mini` (`95.25%`) in ~145K parameters. See git tag [`v1-94.83`](../../releases/tag/v1-94.83).

---

## Benchmark v2: Paper-Grade Universal Suite

Benchmark v2 removes all task-specific shortcuts (`eval/benchmark.py` passes only opaque `(train_x, train_y, grid_h, grid_w, vocab_size)` tensors and runs an AST check forbidding task names in `src/`) and upgrades to four genuinely hard tasks, including **zero-shot OOD grid-size extrapolation**:

| Task | Train Grid | Eval Grid | Vocab | Train Pool | What It Tests |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `sudoku9` | 9×9 (81) | 9×9 (81) | 10 | 2,000 | Real 9×9 Sudoku (38–46 blanks, unique solution) |
| `maze15` | 15×15 (225) | 15×15 (225) | 5 | 2,000 | 15×15 shortest-path planning (path ≥ 16) |
| `maze_ood` | **9×9 (81)** | **15×15 (225)** | 5 | 2,000 | **Zero-shot OOD size/depth extrapolation** |
| `arc_comp` | 8×8 (64) | 8×8 (64) | 12 | 2,000 | 6 compositional 2-step 2D visual-spatial rules |

### Guardrails Enforced Automatically in CI
- `eval/` and `.github/workflows/` immutable on PRs
- **AST domain-agnosticism check:** zero task names, task-specific branches, or `eval.*` imports in `src/`
- **Resolution invariance:** `maze_ood` verifies zero-shot `9×9 → 15×15` inference
- `param_count <= 2,000,000`, `train_budget_sec = 90s/task`, `infer_ms_per_puzzle <= 80.0 ms` on CPU
- Secret-seeded `holdout` evaluation (`secrets.HOLDOUT_SEED`) auto-posted to every PR

See [`LOOP_GOAL.md`](LOOP_GOAL.md) for the research backlog and [`STITCH_PROMPTS.md`](STITCH_PROMPTS.md) for the ready-to-paste Stitch Loop prompt.

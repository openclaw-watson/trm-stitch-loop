# Ready-to-Paste Prompts for Google Stitch Loop (Benchmark v2 — Paper-Grade Universal Suite)

---

## Primary Custom Loop Prompt (Copy & Paste into Stitch Loop)

**Loop Title:** `Universal STRM & OOD Extrapolation Researcher`

**Goal / Prompt:**
```text
Discover strictly domain-agnostic architectural, recursive-update, training, and test-time-compute improvements in `src/` to maximize `composite_exact_match` on Benchmark v2 (`sudoku9`, `maze15`, `maze_ood`, `arc_comp`), evaluated on unseen secret-seeded holdout puzzles in GitHub Actions after training from scratch on CPU in 90s per task from a fixed 2,000-example dataset.

Read `LOOP_GOAL.md` and `README.md` before proposing changes.

Rules & Guardrails (strictly CI-enforced):
1. Only edit files in `src/` (`src/model.py`, `src/train.py`, `src/data_gen.py`, `src/infer.py`) and optionally add unit tests in `tests/`. NEVER modify `eval/` or `.github/workflows/`.
2. STRICTLY DOMAIN-AGNOSTIC: `eval/benchmark.py` runs an AST guardrail forbidding any import from `eval.*`, any task-name strings (`sudoku`, `maze`, `arc`, `box_shape`, etc.), or task-specific branching/symmetries. Every improvement MUST be a universal mechanism that works purely from opaque `(train_x, train_y, grid_h, grid_w, vocab_size)` tensors.
3. RESOLUTION INVARIANCE: Models trained on 9x9 grids MUST run zero-shot on 15x15 grids (`maze_ood`). Never hardcode fixed `seq_len`, fixed `(H, W)` positional tables, or fixed `(H, H)` mixing matrices.
4. Keep `param_count <= 2,000,000`, `samples_seen <= max_train_samples` (deterministic fixed-sample budget: 32,000 on 8x8/9x9, 16,000 on 15x15; drive schedule progress from `samples_seen / max_train_samples`, not wall-clock time), `train_wall_sec <= 210s/task` safety ceiling, and `infer_ms_per_puzzle <= 80.0 ms` on CPU.
5. Verify before opening each PR with `python -m pytest -q`, `python -m eval.benchmark --split dev --sample-scale 0.15`, and a full dev run (`python -m eval.benchmark --split dev`), reporting before/after dev metrics and a clear scientific hypothesis in the PR description.
6. Focus on one clean, publishable mechanism per PR — prioritize the research backlog in `LOOP_GOAL.md`: true multi-timescale per-channel STRM EMA + slow-channel readout (arXiv:2611.23677), resolution-invariant 2D RoPE / relative axial attention or multi-scale dilated convolutions, contractive/denoising recursion for OOD 9x9->15x15 stability, universal data-driven loss weighting (e.g., changed-cell / inverse-frequency / focal without task IDs), and intrinsic convergence-based adaptive halting.
```

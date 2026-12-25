# Ready-to-Paste Prompts for Google Stitch Loop

Connect your GitHub repository (`trm-stitch-loop`) in Google Stitch Loop, then create a **Custom Loop** and paste the prompt below.

---

## Primary Custom Loop Prompt (Copy & Paste)

**Loop Title:** `TRM CPU Reasoning Optimizer`

**Goal / Prompt:**
```text
Continuously improve the CPU-trained Tiny Recursive Model (TRM) in this repository to maximize `composite_exact_match` across our 3 procedural reasoning benchmarks (`sudoku6`, `maze`, `arc_mini`), measured on unseen held-out puzzles in GitHub Actions after training from scratch on CPU within 90s per task.

Read `LOOP_GOAL.md` and `README.md` before proposing changes.

Rules & Guardrails (strict):
1. Only edit files in `src/` (`src/model.py`, `src/train.py`, `src/data_gen.py`, `src/infer.py`). NEVER touch `eval/` or `.github/workflows/`.
2. Keep `param_count <= 2,000,000` per task, `train_wall_sec <= 90s` per task on CPU, and `infer_ms_per_puzzle <= 50.0` ms on CPU.
3. No hardcoded symbolic solvers (no backtracking/BFS/rule lookup in `src/model.py` or `src/infer.py`). All gains must come from learned neural architectures, recursive refinement, training dynamics, synthetic curricula/augmentations, or neural test-time compute (e.g., majority voting over augmented neural predictions).
4. Before opening each PR, verify inside the sandbox with `pytest -q` and `python -m eval.benchmark --split dev --budget-sec 15` (and ideally a full `--budget-sec 90` dev run), and include the before/after dev metrics and hypothesis in the PR description.
5. Make one focused, clean architectural or training improvement per PR (check the prioritized research backlog in `LOOP_GOAL.md`, starting with STRM single-state EMA recursion, 2D axial spatial mixing, EMA eval weights, symmetry augmentation + test-time voting, and curriculum schedules).
```

---

## Optional Second Loop Prompt (Inference Speed & Efficiency)

If you want a second parallel loop focused on shrinking latency/parameter count without hurting accuracy:

**Loop Title:** `TRM CPU Latency & Compression`

**Goal / Prompt:**
```text
Reduce `mean_infer_ms_per_puzzle` and `param_count` in `src/model.py` and `src/infer.py` without regressing `composite_exact_match` by more than 0.01 on the `dev` and `holdout` benchmarks. Explore weight sharing, adaptive early-halting calibration, fused tensor layouts, and cache-friendly CPU batching. Never modify `eval/` or `.github/workflows/`. Verify with `pytest -q` and `python -m eval.benchmark --split dev` before opening a PR.
```

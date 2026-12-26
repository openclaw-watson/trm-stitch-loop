# `trm-stitch-loop`: CPU Tiny Recursive Reasoning Benchmark for Google Stitch Loop

A self-contained, CPU-native **Tiny Recursive Model (TRM / STRM)** research repository built specifically for continuous autonomous iteration with **Google Stitch Loop**.

Every optimization cycle, Stitch Loop edits the neural architecture, recursive reasoning loop, synthetic training curriculum, or test-time refinement logic in `src/`, trains a **<2M parameter model from scratch on CPU** in 90 seconds per task, and opens a GitHub PR scored against an **unseen secret-seeded holdout suite**.

---

## Research Foundation
- **TRM:** *Less is More: Recursive Reasoning with Tiny Networks* ([arXiv:2510.04871](https://arxiv.org/abs/2510.04871)) & [`lucidrains/tiny-recursive-model`](https://github.com/lucidrains/tiny-recursive-model)
- **STRM:** *Simpler Tiny Recursive Models* ([arXiv:2611.23677](https://arxiv.org/abs/2611.23677)) — single-state exponential moving updates with jittered rates

## Benchmark Suite (`eval/` — Immutable)
All tasks use a unified 2D grid token representation and deterministic zero-download procedural generators:

| Task | Grid | Vocab | What It Tests | CPU Train Budget |
| :--- | :---: | :---: | :--- | :---: |
| `sudoku6` | 6×6 (36) | 7 | Multi-step constraint propagation & backtracking | 90s |
| `maze` | 9×9 (81) | 5 | Multi-hop shortest-path planning (BFS) | 90s |
| `arc_mini` | 6×6 (36) | 10 | Multi-rule 2D visual-spatial reasoning (gravity, ray-connect, bounding-box fill, mirror, majority filter) | 90s |

### Anti-Overfitting (`dev` vs. `holdout`)
- **`dev` split:** Fixed seed inside `eval/benchmark.py` so Stitch Loop can run fast iterations in its cloud sandbox.
- **`holdout` split:** Runs in GitHub Actions using the private `HOLDOUT_SEED` repository secret—never committed to Git—so Stitch Loop cannot memorize evaluation puzzles.
- **Guardrails enforced by CI:**
  - `eval/` and `.github/workflows/` are immutable on PRs.
  - `param_count <= 2,000,000`
  - `infer_ms_per_puzzle <= 50.0` ms on CPU
  - Strict wall-clock CPU training cap

---

## Baseline Scorecard (`4380ea3` on GitHub Actions CPU)
Measured automatically on `ubuntu-latest` CPU (90s train budget per task):

| Split | Composite Exact Match | `sudoku6` | `maze` | `arc_mini` | Mean Infer (ms/puzzle) | Guardrails |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Dev** | **28.83%** | 57.50% | 0.00% | 29.00% | 6.57 ms | Pass |
| **Holdout (Official)** | **28.92%** | 54.25% | 0.00% | 32.50% | 6.38 ms | Pass |

See [`STITCH_PROMPTS.md`](STITCH_PROMPTS.md) for copy-paste Custom Loop prompts and [`LOOP_GOAL.md`](LOOP_GOAL.md) for the full research backlog.

---

## Repository Layout
```text
trm-stitch-loop/
├── LOOP_GOAL.md                      # Paste into Stitch Loop Custom Goal
├── eval/                             # IMMUTABLE evaluator & puzzle generators
│   ├── tasks.py                      # Deterministic sudoku6, maze, arc_mini generators
│   └── benchmark.py                  # Trains from scratch on CPU & scores dev/holdout
├── src/                              # EDITABLE by Stitch Loop
│   ├── model.py                      # Baseline 2-layer TRM (MLPMixer1D + (y,z) recursion)
│   ├── data_gen.py                   # Synthetic training data & curriculum generator
│   ├── train.py                      # Time-budgeted fp32 CPU training loop
│   └── infer.py                      # Test-time refinement & halting wrapper
├── telemetry/
│   └── mcp_metrics_server.py         # Zero-dependency MCP server for Reflect telemetry
└── .github/workflows/benchmark.yml   # Automated PR guardrail + dev/holdout scorecard
```

---

## Quickstart

### 1. Run Locally (CPU-Only PyTorch)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install numpy

# Fast 15-second-per-task smoke test:
python -m eval.benchmark --split dev --budget-sec 15 --append-history metrics/history.jsonl

# Full 90-second-per-task baseline:
python -m eval.benchmark --split dev --output metrics/dev_latest.json --append-history metrics/history.jsonl
```

### 2. Push to GitHub & Set Secret Holdout Seed
```bash
git init && git add . && git commit -m "Initial TRM CPU baseline for Stitch Loop"
gh repo create trm-stitch-loop --public --source=. --push
gh secret set HOLDOUT_SEED --body "73918462"
```

### 3. Connect to Google Stitch Loop
1. Connect your GitHub repo (`trm-stitch-loop`) in **Stitch Loop**.
2. Create a **Custom Loop** and paste the objective, KPIs, guardrails, and research backlog from `LOOP_GOAL.md`.
3. (Optional) Connect `telemetry/mcp_metrics_server.py` (or configure `STITCH_TELEMETRY_WEBHOOK` in GitHub Secrets) so Stitch Loop's **Reflect** phase automatically ingests every PR's `holdout` scorecard.
4. Review and merge winning PRs—watch `composite_exact_match` climb from the baseline!

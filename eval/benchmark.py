"""Benchmark v2 Immutable Harness: Universal Domain-Agnostic Recursive Reasoning.

DO NOT MODIFY THIS FILE DURING STITCH LOOP RUNS.
Enforces:
1. eval/ integrity hash
2. Strict domain-agnosticism in src/ (AST check forbids task-name branching & eval.tasks imports)
3. Opaque training interface: src/ receives ONLY (train_x, train_y, grid_h, grid_w, vocab_size)
4. Model size (<= 2M params), wall-clock train budget (90s/task), and CPU infer latency (<= 80ms/puzzle)
5. Zero-shot OOD size extrapolation on maze_ood (train 9x9 -> eval 15x15)
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

from eval.tasks import TASK_SPECS, generate_dataset

# Guardrail ceilings enforced on every PR
MAX_PARAMS = 2_000_000
MAX_INFER_MS_PER_PUZZLE = 80.0
DEV_SEED_BASE = 20262000

_FORBIDDEN_TASK_STRINGS = (
    "sudoku",
    "maze",
    "arc_comp",
    "arc_mini",
    "maze_ood",
    "sudoku6",
    "sudoku9",
    "maze15",
)


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "uncommitted"


def compute_eval_integrity_hash() -> str:
    eval_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(eval_dir.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def verify_domain_agnostic_src() -> list[str]:
    """Static AST check ensuring src/ contains zero task-specific branching or eval.tasks imports."""
    src_dir = Path(__file__).resolve().parent.parent / "src"
    violations: list[str] = []
    for py_file in sorted(src_dir.glob("*.py")):
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            # Disallow importing eval.tasks (training data is supplied directly by eval/benchmark.py)
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("eval"):
                violations.append(f"{py_file.name}:{node.lineno}: forbidden import from '{node.module}'")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("eval"):
                        violations.append(f"{py_file.name}:{node.lineno}: forbidden import '{alias.name}'")
            # Disallow string literals referencing task names (ignore module/function docstrings)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                low = node.value.lower()
                # Skip multi-line docstrings / comments that merely explain the benchmark
                if "\n" in node.value or len(node.value) > 40:
                    continue
                for bad in _FORBIDDEN_TASK_STRINGS:
                    if bad in low:
                        violations.append(
                            f"{py_file.name}:{node.lineno}: task-specific string literal {node.value!r} forbidden in v2"
                        )
            # Disallow accessing `.name` on spec objects or branching on task names
            elif isinstance(node, ast.Attribute) and node.attr in ("task_name", "maze_loss_mode", "box_shape"):
                violations.append(f"{py_file.name}:{node.lineno}: task-specific attribute '.{node.attr}' forbidden in v2")
    return violations


def _score_model_on_split(
    model: Any,
    task_name: str,
    split: str,
    eval_seed: int,
    param_count: int,
    train_wall_sec: float,
    train_meta: dict[str, Any],
) -> dict[str, Any]:
    import torch
    from src.infer import predict_batch

    spec = TASK_SPECS[task_name]
    n_eval = spec.num_dev_eval if split == "dev" else spec.num_holdout_eval

    eval_x, eval_y = generate_dataset(task_name, count=n_eval, seed=eval_seed, mode="eval")
    x_tensor = torch.tensor(eval_x, dtype=torch.long)
    y_tensor = torch.tensor(eval_y, dtype=torch.long)

    model.eval()
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        preds, infer_meta = predict_batch(
            model,
            x_tensor,
            grid_h=spec.eval_h,
            grid_w=spec.eval_w,
        )
    infer_total_sec = time.perf_counter() - t_inf0
    infer_ms_per_puzzle = (infer_total_sec * 1000.0) / n_eval

    if preds.shape != y_tensor.shape:
        raise RuntimeError(f"Shape mismatch: preds={tuple(preds.shape)} vs targets={tuple(y_tensor.shape)}")

    cell_correct = (preds == y_tensor)
    exact_match = cell_correct.all(dim=1).float().mean().item()
    token_accuracy = cell_correct.float().mean().item()

    extra_metrics: dict[str, Any] = {}
    if task_name == "sudoku9":
        blank_mask = (x_tensor == 0)
        extra_metrics["blank_cell_accuracy"] = cell_correct[blank_mask].float().mean().item()
    elif task_name in ("maze15", "maze_ood"):
        path_mask = (y_tensor == 4)
        pred_path = (preds == 4)
        tp = (path_mask & pred_path).sum().item()
        fp = ((~path_mask) & pred_path).sum().item()
        fn = (path_mask & (~pred_path)).sum().item()
        extra_metrics["path_f1"] = (2 * tp) / max(1, 2 * tp + fp + fn)
        if task_name == "maze_ood":
            extra_metrics["ood_size"] = f"{spec.train_h}x{spec.train_w}->{spec.eval_h}x{spec.eval_w}"

    guardrail_pass = (
        param_count <= MAX_PARAMS
        and infer_ms_per_puzzle <= MAX_INFER_MS_PER_PUZZLE
    )

    return {
        "task": task_name,
        "split": split,
        "n_eval": n_eval,
        "exact_match": round(exact_match, 4),
        "token_accuracy": round(token_accuracy, 4),
        "param_count": param_count,
        "train_wall_sec": round(train_wall_sec, 2),
        "infer_ms_per_puzzle": round(infer_ms_per_puzzle, 3),
        "guardrail_pass": guardrail_pass,
        "train_meta": train_meta,
        "infer_meta": infer_meta,
        "extra": {k: round(v, 4) if isinstance(v, float) else v for k, v in extra_metrics.items()},
    }


def evaluate_task(
    task_name: str,
    splits: list[tuple[str, int]],
    train_seed: int,
    budget_override: float | None = None,
    sample_scale: float = 1.0,
) -> dict[str, dict[str, Any]]:
    import torch
    from src.train import train_model

    spec = TASK_SPECS[task_name]
    train_budget = budget_override if budget_override is not None else spec.train_budget_sec
    max_samples = max(64, int(round(spec.max_train_samples * sample_scale)))

    # Fixed standardized training set generated by eval/ (not charged against train budget)
    data_seed = train_seed * 7919 + 13
    tr_x_list, tr_y_list = generate_dataset(task_name, count=spec.num_train, seed=data_seed, mode="train")
    train_x = torch.tensor(tr_x_list, dtype=torch.long)
    train_y = torch.tensor(tr_y_list, dtype=torch.long)

    # Pass ONLY opaque tensor data + grid dims + vocab size + deterministic sample budget (no task name!)
    t0 = time.perf_counter()
    model, train_meta = train_model(
        train_x=train_x,
        train_y=train_y,
        grid_h=spec.train_h,
        grid_w=spec.train_w,
        vocab_size=spec.vocab_size,
        train_budget_sec=train_budget,
        max_train_samples=max_samples,
        seed=train_seed,
    )
    train_wall_sec = time.perf_counter() - t0

    param_count = sum(p.numel() for p in model.parameters())
    if param_count > MAX_PARAMS:
        raise RuntimeError(
            f"Guardrail violated on {task_name}: param_count={param_count:,} > {MAX_PARAMS:,}"
        )
    if train_wall_sec > train_budget * 1.15 + 5.0:
        raise RuntimeError(
            f"Guardrail violated on {task_name}: train_wall_sec={train_wall_sec:.1f}s exceeded ceiling {train_budget:.1f}s"
        )
    samples_seen = train_meta.get("samples_seen")
    if samples_seen is not None and int(samples_seen) > max_samples:
        raise RuntimeError(
            f"Guardrail violated on {task_name}: samples_seen={samples_seen:,} > max_train_samples={max_samples:,}"
        )

    return {
        split_name: _score_model_on_split(
            model=model,
            task_name=task_name,
            split=split_name,
            eval_seed=eval_seed,
            param_count=param_count,
            train_wall_sec=train_wall_sec,
            train_meta=train_meta,
        )
        for split_name, eval_seed in splits
    }


def _build_summary(split: str, task_results: list[dict[str, Any]]) -> dict[str, Any]:
    mean_exact = sum(r["exact_match"] for r in task_results) / len(task_results)
    mean_token = sum(r["token_accuracy"] for r in task_results) / len(task_results)
    mean_infer_ms = sum(r["infer_ms_per_puzzle"] for r in task_results) / len(task_results)
    all_pass = all(r["guardrail_pass"] for r in task_results)

    return {
        "benchmark_version": "v2-universal",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "split": split,
        "eval_integrity_sha256": compute_eval_integrity_hash(),
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
        "composite_exact_match": round(mean_exact, 4),
        "composite_token_accuracy": round(mean_token, 4),
        "mean_infer_ms_per_puzzle": round(mean_infer_ms, 3),
        "all_guardrails_pass": all_pass,
        "tasks": {r["task"]: r for r in task_results},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="TRM Stitch Loop Benchmark v2 (Universal CPU Suite)")
    parser.add_argument("--split", choices=["dev", "holdout", "both"], default="dev")
    parser.add_argument("--tasks", nargs="+", default=["sudoku9", "maze15", "maze_ood", "arc_comp"])
    parser.add_argument("--holdout-seed", type=int, default=None)
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--budget-sec", type=float, default=None, help="Override per-task wall-clock safety ceiling")
    parser.add_argument("--sample-scale", type=float, default=1.0, help="Scale max_train_samples (e.g. 0.1 for smoke)")
    parser.add_argument("--output", type=str, default=None, help="Write JSON summary (single split)")
    parser.add_argument("--output-dir", type=str, default=None, help="Write <split>_latest.json into this directory")
    parser.add_argument("--append-history", type=str, default=None, help="Append JSONL record to history file")
    args = parser.parse_args()

    violations = verify_domain_agnostic_src()
    if violations:
        print("ERROR: Domain-agnostic guardrail violated in src/:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 3

    env_seed = os.environ.get("HOLDOUT_SEED")
    holdout_base = args.holdout_seed if args.holdout_seed is not None else (int(env_seed) if env_seed else None)

    active_splits: list[str]
    if args.split == "both":
        active_splits = ["dev", "holdout"] if holdout_base is not None else ["dev"]
        if holdout_base is None:
            print("WARNING: HOLDOUT_SEED not set; running dev split only.", file=sys.stderr)
    elif args.split == "holdout":
        if holdout_base is None:
            print("ERROR: --split holdout requires --holdout-seed or HOLDOUT_SEED env var.", file=sys.stderr)
            return 2
        active_splits = ["holdout"]
    else:
        active_splits = ["dev"]

    per_split_results: dict[str, list[dict[str, Any]]] = {s: [] for s in active_splits}

    for idx, task_name in enumerate(args.tasks):
        split_seeds: list[tuple[str, int]] = []
        for s in active_splits:
            base = DEV_SEED_BASE if s == "dev" else int(holdout_base)  # type: ignore[arg-type]
            split_seeds.append((s, base + idx * 1009 + 17))

        print(f"\n=== Training & evaluating task: {task_name} (splits={active_splits}) ===", flush=True)
        res_map = evaluate_task(
            task_name=task_name,
            splits=split_seeds,
            train_seed=args.train_seed + idx * 31,
            budget_override=args.budget_sec,
            sample_scale=args.sample_scale,
        )
        for s in active_splits:
            res = res_map[s]
            per_split_results[s].append(res)
            print(
                f"[{task_name} | {s:7s}] exact_match={res['exact_match']*100:.2f}% | "
                f"token_acc={res['token_accuracy']*100:.2f}% | "
                f"params={res['param_count']:,} | "
                f"train={res['train_wall_sec']}s | "
                f"infer={res['infer_ms_per_puzzle']:.2f}ms/puzzle",
                flush=True,
            )

    all_pass = True
    for s in active_splits:
        summary = _build_summary(s, per_split_results[s])
        all_pass = all_pass and bool(summary["all_guardrails_pass"])
        print(f"\n=== SUMMARY ({s}) ===")
        print(json.dumps(summary, indent=2))

        if args.output and len(active_splits) == 1:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2) + "\n")

        if args.output_dir:
            out_dir = Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{s}_latest.json").write_text(json.dumps(summary, indent=2) + "\n")

        if args.append_history:
            hist_path = Path(args.append_history)
            hist_path.parent.mkdir(parents=True, exist_ok=True)
            with hist_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(summary) + "\n")

    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

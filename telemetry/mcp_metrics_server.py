"""Zero-dependency MCP (Model Context Protocol) server exposing benchmark history.

Allows Stitch Loop (or any local MCP client) to inspect historical dev/holdout
benchmark trajectories stored in metrics/history.jsonl during the Reflect phase.

Run via stdio:
    python telemetry/mcp_metrics_server.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
HISTORY_PATH = REPO_ROOT / "metrics" / "history.jsonl"


def _load_history() -> list[dict[str, Any]]:
    if not HISTORY_PATH.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in HISTORY_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


TOOLS = [
    {
        "name": "get_latest_metrics",
        "description": "Return the most recent benchmark run (optionally filtered by split: dev or holdout).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "split": {"type": "string", "enum": ["dev", "holdout"]},
            },
        },
    },
    {
        "name": "get_best_run",
        "description": "Return the highest composite_exact_match run passing all guardrails.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "split": {"type": "string", "enum": ["dev", "holdout"]},
            },
        },
    },
    {
        "name": "get_metric_trajectory",
        "description": "Return recent commit SHAs and composite_exact_match progression for Reflect analysis.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "split": {"type": "string", "enum": ["dev", "holdout"]},
                "limit": {"type": "integer", "default": 20},
            },
        },
    },
]


def _handle_tool_call(name: str, arguments: dict[str, Any]) -> Any:
    records = _load_history()
    split = arguments.get("split")
    if split:
        records = [r for r in records if r.get("split") == split]

    if name == "get_latest_metrics":
        return records[-1] if records else {"status": "empty", "message": "No runs recorded yet."}

    if name == "get_best_run":
        valid = [r for r in records if r.get("all_guardrails_pass")]
        if not valid:
            return {"status": "empty", "message": "No guardrail-passing runs recorded yet."}
        return max(valid, key=lambda r: r.get("composite_exact_match", -1.0))

    if name == "get_metric_trajectory":
        limit = int(arguments.get("limit", 20))
        tail = records[-limit:]
        return [
            {
                "timestamp_utc": r.get("timestamp_utc"),
                "git_sha": r.get("git_sha"),
                "split": r.get("split"),
                "composite_exact_match": r.get("composite_exact_match"),
                "composite_token_accuracy": r.get("composite_token_accuracy"),
                "mean_infer_ms_per_puzzle": r.get("mean_infer_ms_per_puzzle"),
                "all_guardrails_pass": r.get("all_guardrails_pass"),
                "task_exact_match": {
                    t: m.get("exact_match") for t, m in r.get("tasks", {}).items()
                },
            }
            for r in tail
        ]

    raise ValueError(f"Unknown tool: {name}")


def _write_message(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def main() -> None:
    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            req = json.loads(raw_line)
        except json.JSONDecodeError:
            continue

        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        if method == "initialize":
            _write_message(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "trm-stitch-metrics", "version": "0.1.0"},
                    },
                }
            )
        elif method == "tools/list":
            _write_message({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            try:
                result = _handle_tool_call(params.get("name", ""), params.get("arguments") or {})
                _write_message(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": json.dumps(result, indent=2)}]},
                    }
                )
            except Exception as exc:
                _write_message(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]},
                    }
                )
        elif req_id is not None:
            _write_message(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            )


if __name__ == "__main__":
    main()

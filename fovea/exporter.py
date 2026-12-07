"""Trajectory exporters for SFT, DPO, and RLVR JSONL datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fovea.store import TraceStore


def serialize_trajectory(store: TraceStore, trace_id: str) -> dict[str, Any]:
    spans = store.get_trace(trace_id)
    if not spans:
        raise ValueError(f"Trace '{trace_id}' not found")

    root = next((sp for sp in spans if sp.parent_span_id is None), spans[0])
    prompt = str(root.inputs.get("user_message") or root.inputs.get("msg") or "")
    final_answer = str(root.outputs.get("answer", ""))

    steps: list[dict[str, Any]] = []
    for sp in spans:
        if sp.kind == "tool":
            steps.append(
                {
                    "role": "tool_call",
                    "tool": sp.attributes.get("gen_ai.tool.name") or sp.name.removeprefix("tool."),
                    "arguments": sp.inputs,
                    "result": sp.outputs,
                }
            )
    steps.append({"role": "assistant", "content": final_answer})

    return {
        "trace_id": trace_id,
        "prompt": prompt,
        "trajectory": steps,
        "final_answer": final_answer,
    }


def export_sft_jsonl(
    store: TraceStore,
    passing_trace_ids: list[str],
    output_path: str | Path,
) -> int:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for tid in passing_trace_ids:
            traj = serialize_trajectory(store, tid)
            record = {
                "trace_id": tid,
                "messages": [
                    {"role": "user", "content": traj["prompt"]},
                    *traj["trajectory"],
                ],
            }
            fh.write(json.dumps(record, default=str) + "\n")
            count += 1
    return count


def export_dpo_jsonl(
    store: TraceStore,
    pairs: list[tuple[str, str]],
    output_path: str | Path,
) -> int:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for chosen_id, rejected_id in pairs:
            chosen = serialize_trajectory(store, chosen_id)
            rejected = serialize_trajectory(store, rejected_id)
            record = {
                "prompt": chosen["prompt"],
                "chosen": chosen["trajectory"],
                "rejected": rejected["trajectory"],
                "chosen_trace_id": chosen_id,
                "rejected_trace_id": rejected_id,
            }
            fh.write(json.dumps(record, default=str) + "\n")
            count += 1
    return count


def export_rlvr_jsonl(
    store: TraceStore,
    eval_results: list[dict[str, Any]],
    output_path: str | Path,
) -> int:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for res in eval_results:
            tid = res.get("trace_id")
            if not tid:
                continue
            traj = serialize_trajectory(store, tid)
            record = {
                "case_id": res.get("case_id", ""),
                "trace_id": tid,
                "prompt": traj["prompt"],
                "trajectory": traj["trajectory"],
                "reward": 1.0 if res.get("passed") else 0.0,
                "verifier_checks": res.get("checks", []),
            }
            fh.write(json.dumps(record, default=str) + "\n")
            count += 1
    return count

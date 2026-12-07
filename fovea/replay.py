"""Trace promotion to golden cases and step-N fork/replay proxy."""

from __future__ import annotations

import uuid
from typing import Any, Callable

from fovea.store import TraceStore


def extract_recorded_tools(store: TraceStore, trace_id: str) -> tuple[str, list[dict[str, Any]]]:
    spans = store.get_trace(trace_id)
    if not spans:
        raise ValueError(f"Trace '{trace_id}' not found in TraceStore")

    root = next((sp for sp in spans if sp.parent_span_id is None), spans[0])
    user_message = str(root.inputs.get("user_message") or root.inputs.get("msg") or "")

    recorded_tools: list[dict[str, Any]] = []
    for idx, sp in enumerate(spans):
        if sp.kind == "tool":
            tool_name = sp.attributes.get("gen_ai.tool.name") or sp.name.removeprefix("tool.")
            recorded_tools.append(
                {
                    "step_index": len(recorded_tools) + 1,
                    "tool_name": tool_name,
                    "inputs": sp.inputs,
                    "outputs": sp.outputs,
                    "span_id": sp.span_id,
                }
            )
    return user_message, recorded_tools


def promote_trace_to_case(
    store: TraceStore,
    trace_id: str,
    case_id: str | None = None,
    expected_tools: list[str] | None = None,
    forbidden_tools: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save a stored trace as a replayable golden test case."""
    user_message, recorded_tools = extract_recorded_tools(store, trace_id)
    cid = case_id or f"CASE-{uuid.uuid4().hex[:6].upper()}"
    inferred_tools = [t["tool_name"] for t in recorded_tools]

    store.save_golden_case(
        case_id=cid,
        source_trace_id=trace_id,
        user_message=user_message,
        expected_tools=expected_tools if expected_tools is not None else inferred_tools,
        forbidden_tools=forbidden_tools or [],
        recorded_tools=recorded_tools,
        metadata=metadata or {},
    )
    return {
        "case_id": cid,
        "source_trace_id": trace_id,
        "user_message": user_message,
        "recorded_tool_count": len(recorded_tools),
    }


class ReplayToolProxy:
    """Replays recorded tool outputs before fork_step, then runs live tools from fork_step onward."""

    def __init__(
        self,
        recorded_tools: list[dict[str, Any]],
        live_tools: Any,
        fork_step: int = 1,
    ) -> None:
        self.recorded_tools = recorded_tools
        self.live_tools = live_tools
        self.fork_step = max(1, fork_step)
        self.call_count = 0
        self.replay_log: list[dict[str, Any]] = []

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.call_count += 1
        idx = self.call_count - 1

        if self.call_count < self.fork_step and idx < len(self.recorded_tools):
            rec = self.recorded_tools[idx]
            if rec["tool_name"] == name:
                self.replay_log.append(
                    {"call": self.call_count, "tool": name, "mode": "replayed"}
                )
                return dict(rec["outputs"])

        result = self.live_tools.execute(name, arguments)
        self.replay_log.append(
            {"call": self.call_count, "tool": name, "mode": "live"}
        )
        return result


def fork_replay_from_step(
    store: TraceStore,
    trace_id: str,
    fork_step: int,
    agent_builder: Callable[[ReplayToolProxy], Any],
) -> dict[str, Any]:
    user_message, recorded_tools = extract_recorded_tools(store, trace_id)
    result = agent_builder(
        ReplayToolProxy(recorded_tools=recorded_tools, live_tools=None, fork_step=fork_step)
    )
    return {
        "source_trace_id": trace_id,
        "fork_step": fork_step,
        "user_message": user_message,
        "recorded_steps_available": len(recorded_tools),
        "replay_result": result,
    }

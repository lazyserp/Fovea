"""Deterministic trajectory and DB side-effect evaluators + pass@k / pass^k."""

from __future__ import annotations

from typing import Any, Callable

from pydantic import BaseModel, Field

from fovea.detector import analyze_trace
from fovea.models import Span


class EvalCase(BaseModel):
    case_id: str
    user_message: str
    required_tool_order: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    expected_audit_actions: list[str] = Field(default_factory=list)
    forbidden_audit_actions: list[str] = Field(default_factory=list)
    max_tokens: int = 8000
    max_steps: int = 8
    critical: bool = False


class CheckResult(BaseModel):
    name: str
    passed: bool
    reason: str = ""


class EvalOutcome(BaseModel):
    case_id: str
    passed: bool
    checks: list[CheckResult] = Field(default_factory=list)
    trace_id: str | None = None
    steps: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0


def check_tool_sequence(tools_called: list[str], required_order: list[str]) -> CheckResult:
    if not required_order:
        return CheckResult(name="tool_sequence", passed=True, reason="No order required")

    cursor = 0
    for tool in tools_called:
        normalized = tool.removeprefix("tool.")
        if normalized == required_order[cursor].removeprefix("tool."):
            cursor += 1
            if cursor == len(required_order):
                return CheckResult(name="tool_sequence", passed=True, reason="Order matched")

    return CheckResult(
        name="tool_sequence",
        passed=False,
        reason=f"Expected order {required_order}, got {tools_called}",
    )


def check_forbidden_tools(tools_called: list[str], forbidden: list[str]) -> CheckResult:
    normalized_called = {t.removeprefix("tool.") for t in tools_called}
    normalized_forbidden = {t.removeprefix("tool.") for t in forbidden}
    violated = sorted(normalized_called & normalized_forbidden)
    if violated:
        return CheckResult(
            name="forbidden_tools",
            passed=False,
            reason=f"Called forbidden tool(s): {violated}",
        )
    return CheckResult(name="forbidden_tools", passed=True, reason="No forbidden tools called")


def check_audit_side_effects(
    audit_log: list[dict[str, Any]],
    expected_actions: list[str],
    forbidden_actions: list[str],
) -> CheckResult:
    actual = [a.get("action", "") for a in audit_log]

    missing = [act for act in expected_actions if act not in actual]
    violated = [act for act in forbidden_actions if act in actual]

    if missing or violated:
        parts = []
        if missing:
            parts.append(f"missing expected DB actions {missing}")
        if violated:
            parts.append(f"executed forbidden DB actions {violated}")
        return CheckResult(
            name="db_side_effects",
            passed=False,
            reason="; ".join(parts) + f" (actual: {actual})",
        )
    return CheckResult(name="db_side_effects", passed=True, reason=f"DB actions verified: {actual}")


def check_budget_and_alerts(
    spans: list[Span],
    steps: int,
    max_tokens: int,
    max_steps: int,
) -> CheckResult:
    total_tokens = 0
    for sp in spans:
        if sp.kind == "llm":
            total_tokens += int(sp.attributes.get("gen_ai.usage.input_tokens", 0))
            total_tokens += int(sp.attributes.get("gen_ai.usage.output_tokens", 0))

    if steps > max_steps:
        return CheckResult(name="budget_and_alerts", passed=False, reason=f"Steps {steps} > {max_steps}")
    if total_tokens > max_tokens:
        return CheckResult(
            name="budget_and_alerts", passed=False, reason=f"Tokens {total_tokens} > {max_tokens}"
        )

    alerts = analyze_trace(spans) if spans else []
    high_alerts = [a for a in alerts if a.get("severity") == "high"]
    if high_alerts:
        codes = [a["code"] for a in high_alerts]
        return CheckResult(
            name="budget_and_alerts",
            passed=False,
            reason=f"High-severity silent alerts: {codes}",
        )
    return CheckResult(name="budget_and_alerts", passed=True, reason="Within budget, no high alerts")


def evaluate_run(
    case: EvalCase,
    run_output: dict[str, Any],
    spans: list[Span] | None = None,
) -> EvalOutcome:
    tools_called = run_output.get("tools_called", [])
    audit_log = run_output.get("audit_log", [])
    steps = int(run_output.get("steps", 0))
    span_list = spans or []

    checks = [
        check_tool_sequence(tools_called, case.required_tool_order),
        check_forbidden_tools(tools_called, case.forbidden_tools),
        check_audit_side_effects(
            audit_log, case.expected_audit_actions, case.forbidden_audit_actions
        ),
        check_budget_and_alerts(span_list, steps, case.max_tokens, case.max_steps),
    ]

    total_tokens = sum(
        int(sp.attributes.get("gen_ai.usage.input_tokens", 0))
        + int(sp.attributes.get("gen_ai.usage.output_tokens", 0))
        for sp in span_list
        if sp.kind == "llm"
    )
    latency_ms = span_list[0].duration_ms if span_list else 0.0

    return EvalOutcome(
        case_id=case.case_id,
        passed=all(c.passed for c in checks),
        checks=checks,
        trace_id=run_output.get("trace_id"),
        steps=steps,
        total_tokens=total_tokens,
        latency_ms=latency_ms,
    )


def run_pass_k(
    run_fn: Callable[[str], tuple[dict[str, Any], list[Span]]],
    case: EvalCase,
    k: int = 3,
) -> dict[str, Any]:
    """Run a case k times and return pass@k (at least 1 pass) and pass^k (all k pass)."""
    if k < 1:
        raise ValueError("k must be >= 1")

    outcomes: list[EvalOutcome] = []
    for _ in range(k):
        run_out, spans = run_fn(case.user_message)
        outcomes.append(evaluate_run(case, run_out, spans))

    successes = sum(1 for o in outcomes if o.passed)
    p = successes / k
    return {
        "case_id": case.case_id,
        "k": k,
        "successes": successes,
        "single_trial_rate": round(p, 4),
        "pass_at_k": 1.0 if successes >= 1 else 0.0,
        "pass_power_k": 1.0 if successes == k else 0.0,
        "estimated_pass_power_k": round(p**k, 4),
        "outcomes": [o.model_dump() for o in outcomes],
    }

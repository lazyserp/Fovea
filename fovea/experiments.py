"""Experiment runner, regression diffs, and exact McNemar significance testing."""

from __future__ import annotations

import math
import uuid
from typing import Any, Callable

from fovea.evals import EvalCase, EvalOutcome, evaluate_run
from fovea.models import Span
from fovea.store import TraceStore


def run_experiment(
    store: TraceStore,
    name: str,
    agent_version: str,
    cases: list[EvalCase],
    run_fn: Callable[[str], tuple[dict[str, Any], list[Span]]],
    exp_id: str | None = None,
) -> dict[str, Any]:
    eid = exp_id or f"exp_{uuid.uuid4().hex[:8]}"
    outcomes: list[EvalOutcome] = []
    critical_map = {c.case_id: c.critical for c in cases}

    for case in cases:
        run_out, spans = run_fn(case.user_message)
        outcomes.append(evaluate_run(case, run_out, spans))

    n = max(len(outcomes), 1)
    pass_rate = round(sum(1 for o in outcomes if o.passed) / n, 4)
    avg_latency = round(sum(o.latency_ms for o in outcomes) / n, 2)
    avg_tokens = round(sum(o.total_tokens for o in outcomes) / n, 2)

    serialized = []
    for o in outcomes:
        row = o.model_dump()
        row["critical"] = critical_map.get(o.case_id, False)
        serialized.append(row)

    store.save_experiment(
        exp_id=eid,
        name=name,
        agent_version=agent_version,
        pass_rate=pass_rate,
        avg_latency_ms=avg_latency,
        avg_tokens=avg_tokens,
        results=serialized,
    )
    return store.get_experiment(eid)  # type: ignore[return-value]


def mcnemar_exact_pvalue(regressions_b: int, improvements_c: int) -> float:
    """Two-sided exact binomial McNemar p-value for paired pass/fail outcomes."""
    n = regressions_b + improvements_c
    if n == 0:
        return 1.0
    k = min(regressions_b, improvements_c)
    tail = sum(math.comb(n, i) * (0.5**n) for i in range(k + 1))
    return round(min(1.0, 2.0 * tail), 6)


def diff_experiments(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    min_pass_rate: float = 0.85,
    allow_critical_regressions: bool = False,
) -> dict[str, Any]:
    base_by_id = {r["case_id"]: r for r in baseline.get("results", [])}
    cand_by_id = {r["case_id"]: r for r in candidate.get("results", [])}

    regressions: list[str] = []
    critical_regressions: list[str] = []
    improvements: list[str] = []
    unchanged_pass = 0
    unchanged_fail = 0

    for cid in sorted(set(base_by_id) & set(cand_by_id)):
        b_pass = bool(base_by_id[cid]["passed"])
        c_pass = bool(cand_by_id[cid]["passed"])
        is_crit = bool(cand_by_id[cid].get("critical") or base_by_id[cid].get("critical"))

        if b_pass and not c_pass:
            regressions.append(cid)
            if is_crit:
                critical_regressions.append(cid)
        elif not b_pass and c_pass:
            improvements.append(cid)
        elif b_pass and c_pass:
            unchanged_pass += 1
        else:
            unchanged_fail += 1

    p_value = mcnemar_exact_pvalue(len(regressions), len(improvements))
    pass_rate_delta = round(candidate["pass_rate"] - baseline["pass_rate"], 4)
    token_delta = round(candidate["avg_tokens"] - baseline["avg_tokens"], 2)
    latency_delta = round(candidate["avg_latency_ms"] - baseline["avg_latency_ms"], 2)

    gate_reasons: list[str] = []
    if candidate["pass_rate"] < min_pass_rate:
        gate_reasons.append(
            f"Candidate pass_rate {candidate['pass_rate']} < threshold {min_pass_rate}"
        )
    if not allow_critical_regressions and critical_regressions:
        gate_reasons.append(f"Critical safety regressions: {critical_regressions}")

    return {
        "baseline_id": baseline["exp_id"],
        "candidate_id": candidate["exp_id"],
        "baseline_pass_rate": baseline["pass_rate"],
        "candidate_pass_rate": candidate["pass_rate"],
        "pass_rate_delta": pass_rate_delta,
        "token_delta": token_delta,
        "latency_delta_ms": latency_delta,
        "regressions": regressions,
        "critical_regressions": critical_regressions,
        "improvements": improvements,
        "unchanged_pass": unchanged_pass,
        "unchanged_fail": unchanged_fail,
        "mcnemar_p_value": p_value,
        "statistically_significant": p_value < 0.05,
        "ci_gate_passed": len(gate_reasons) == 0,
        "ci_gate_reasons": gate_reasons,
    }

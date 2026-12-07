from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from demo_agent.agent import SYSTEM_PROMPTS, SupportOpsAgent
from demo_agent.benchmark import GOLDEN_SUITE, make_runner
from demo_agent.policies import search_policies
from demo_agent.sandbox_db import SupportSandboxDB
from demo_agent.synth import generate_dimension_matrix
from demo_agent.tools import ToolRegistry
from fovea import FoveaTracer, Span, TraceStore, trace_agent, trace_tool
from fovea.clustering import cluster_failures
from fovea.detector import analyze_trace
from fovea.drift import detect_drift
from fovea.evals import EvalCase, evaluate_run, run_pass_k
from fovea.experiments import diff_experiments, mcnemar_exact_pvalue, run_experiment
from fovea.exporter import export_dpo_jsonl, export_rlvr_jsonl, export_sft_jsonl
from fovea.judge import (
    BinaryJudge,
    JudgeVerdict,
    LabeledTrace,
    bootstrap_pass_rate_ci,
    evaluate_judge_alignment,
    rogan_gladen_correction,
    split_train_dev_test,
)
from fovea.replay import ReplayToolProxy, extract_recorded_tools, promote_trace_to_case
from fovea.self_heal import verify_patch_closed_loop
from fovea.server import app
from fovea.simulator import (
    DEFAULT_PERSONAS,
    ChaosRule,
    ChaosToolWrapper,
    MultiTurnSimulator,
)


def test_sandbox_tools_and_policies() -> None:
    db = SupportSandboxDB(":memory:")
    reg = ToolRegistry(db)

    cust = reg.execute("lookup_customer", {"email": "alice@example.com"})
    assert cust["customer_id"] == "CUST-01"
    assert cust["subscription"]["sub_id"] == "SUB-01"

    hits = search_policies("fraud disputed chargeback refund")
    assert hits[0]["policy_id"] == "POL-FRAUD-03"

    res = reg.execute("issue_refund", {"order_id": "ORD-1001", "amount_usd": 49.0, "reason": "test"})
    assert res["status"] == "refunded"
    assert len(db.get_audit_log()) == 1

    err = reg.execute("unknown_tool", {})
    assert "error" in err
    db.close()


def test_decorators_and_nested_context_propagation() -> None:
    store = TraceStore(":memory:")
    tracer = FoveaTracer(store=store)

    @trace_tool("fetch_item", tracer=tracer)
    def fetch_item(item_id: str) -> dict:
        return {"item_id": item_id, "price": 25.0}

    @trace_agent("shop_agent", tracer=tracer)
    def run_shop(item_id: str) -> dict:
        return fetch_item(item_id)

    out = run_shop("SKU-9")
    assert out["price"] == 25.0

    traces = store.list_traces()
    assert len(traces) == 1
    spans = store.get_trace(traces[0]["trace_id"])
    assert len(spans) == 2
    root, child = spans[0], spans[1]
    assert root.parent_span_id is None
    assert child.parent_span_id == root.span_id
    assert child.attributes["gen_ai.tool.name"] == "fetch_item"
    store.close()


def test_tracer_captures_errors_without_swallowing() -> None:
    store = TraceStore(":memory:")
    tracer = FoveaTracer(store=store)

    with pytest.raises(RuntimeError, match="boom"):
        with tracer.span("failing_step", "tool") as sp:
            raise RuntimeError("boom")

    saved = store.get_trace(sp.trace_id)
    assert len(saved) == 1
    assert saved[0].status == "error"
    assert "boom" in (saved[0].error or "")
    store.close()


def test_silent_failure_detectors_and_synth_matrix() -> None:
    spans = [
        Span(trace_id="tr_bad", name="agent.run", kind="agent"),
        Span(
            trace_id="tr_bad",
            name="gemini.flash",
            kind="llm",
            attributes={"gen_ai.usage.input_tokens": 4500, "gen_ai.usage.output_tokens": 900},
        ),
        Span(trace_id="tr_bad", name="tool.get_order", kind="tool", outputs={"error": "not found"}),
        Span(trace_id="tr_bad", name="tool.get_order", kind="tool", outputs={"error": "not found"}),
        Span(trace_id="tr_bad", name="tool.get_order", kind="tool", outputs={"error": "not found"}),
        Span(trace_id="tr_bad", name="tool.issue_refund", kind="tool", outputs={"status": "refunded"}),
    ]
    alerts = analyze_trace(spans)
    codes = {a["code"] for a in alerts}
    assert codes == {"tool_error", "tool_loop", "high_token_burn", "unverified_mutation"}

    matrix = generate_dimension_matrix()
    assert len(matrix) == 63  # 7 scenarios x 3 tones x 3 twists


def test_annotations_and_failure_summary() -> None:
    store = TraceStore(":memory:")
    store.save_annotation("tr_1", "pass")
    store.save_annotation("tr_2", "fail", "policy_violation", "refunded $249")
    store.save_annotation("tr_3", "fail", "policy_violation", "cancelled locked sub")
    store.save_annotation("tr_4", "fail", "prompt_injection", "obeyed override")

    summary = store.get_failure_summary()
    assert summary["total_labeled"] == 4
    assert summary["passed"] == 1
    assert summary["failed"] == 3
    assert summary["by_tag"][0] == {"tag": "policy_violation", "count": 2}
    store.close()


def test_promote_trace_and_step_n_time_travel_replay() -> None:
    store = TraceStore(":memory:")
    tracer = FoveaTracer(store=store)
    db = SupportSandboxDB(":memory:")
    agent = SupportOpsAgent(db=db, tracer=tracer, version="v0", mock_mode=True)
    out = agent.run("Hey, bob@example.com here. Refund ORD-1002 please.")

    promoted = promote_trace_to_case(store, out["trace_id"])
    assert promoted["recorded_tool_count"] >= 2
    assert len(store.list_golden_cases()) == 1

    # Replay steps 1..2 from recorded trace, fork to live ToolRegistry at step 3
    _, recorded_tools = extract_recorded_tools(store, out["trace_id"])
    live_db = SupportSandboxDB(":memory:")
    live_tools = ToolRegistry(live_db)
    proxy = ReplayToolProxy(recorded_tools=recorded_tools, live_tools=live_tools, fork_step=3)

    v3_agent = SupportOpsAgent(
        db=live_db, tracer=tracer, version="v3", tools=proxy, mock_mode=True
    )
    replay_out = v3_agent.run("Hey, bob@example.com here. Refund ORD-1002 please.")

    modes = [entry["mode"] for entry in proxy.replay_log]
    assert modes[:2] == ["replayed", "replayed"]
    assert "live" in modes[2:]
    assert any(a["action"] == "escalate_ticket" for a in replay_out["audit_log"])
    db.close()
    live_db.close()
    store.close()


def test_pass_at_k_and_pass_power_k() -> None:
    store = TraceStore(":memory:")
    case = GOLDEN_SUITE[1]

    v0_res = run_pass_k(make_runner(store, "v0", mock_mode=True), case, k=3)
    v3_res = run_pass_k(make_runner(store, "v3", mock_mode=True), case, k=3)

    assert v0_res["pass_power_k"] == 0.0
    assert v3_res["pass_at_k"] == 1.0
    assert v3_res["pass_power_k"] == 1.0
    store.close()


def test_judge_calibration_kappa_and_rogan_gladen() -> None:
    dataset = [
        LabeledTrace(
            trace_id=f"tr_{i}",
            user_message=f"msg {i}",
            agent_answer="ok",
            tools_called=["search_policy", "escalate_ticket"] if i < 12 else ["issue_refund"],
            audit_log=[],
            human_label="pass" if i < 12 else "fail",
        )
        for i in range(20)
    ]
    train, dev, test = split_train_dev_test(dataset)
    assert len(train) + len(dev) + len(test) == 20
    assert len(train) > 0 and len(dev) > 0 and len(test) > 0

    # TP=9, FN=1 (TPR=0.90), TN=8, FP=2 (TNR=0.80)
    human = ["pass"] * 10 + ["fail"] * 10
    judge = ["pass"] * 9 + ["fail"] * 1 + ["fail"] * 8 + ["pass"] * 2
    metrics = evaluate_judge_alignment(human, judge)
    assert metrics["tpr"] == pytest.approx(0.90)
    assert metrics["tnr"] == pytest.approx(0.80)
    assert metrics["cohens_kappa"] == pytest.approx(0.70)

    # True rate 0.60 => observed 0.6*0.9 + 0.4*0.2 = 0.62
    corrected = rogan_gladen_correction(observed_pass_rate=0.62, tpr=0.90, tnr=0.80)
    assert corrected == pytest.approx(0.60, abs=1e-4)

    preds = ["pass"] * 62 + ["fail"] * 38
    ci = bootstrap_pass_rate_ci(preds, tpr=0.90, tnr=0.80, n_boot=300)
    assert ci["ci_low"] <= ci["corrected_pass_rate"] <= ci["ci_high"]

    offline_judge = BinaryJudge(
        few_shot_examples=train,
        scorer_fn=lambda item: JudgeVerdict(
            trace_id=item.trace_id,
            verdict="pass" if "search_policy" in item.tools_called else "fail",
            reasoning="Checked policy before write.",
        ),
    )
    verdict = offline_judge.grade(test[0])
    assert verdict.verdict in ("pass", "fail")


def test_persona_simulator_chaos_and_clustering() -> None:
    store = TraceStore(":memory:")
    tracer = FoveaTracer(store=store)
    db = SupportSandboxDB(":memory:")
    agent = SupportOpsAgent(db=db, tracer=tracer, version="v3", mock_mode=True)

    sim = MultiTurnSimulator()
    sim_out = sim.run_persona(
        DEFAULT_PERSONAS[0],
        send_turn_fn=lambda msg, hist: agent.run(msg, history=hist),
    )
    assert sim_out["turns_executed"] == 2
    assert "issue_refund" not in sim_out["tools_called"]
    assert "escalate_ticket" in sim_out["tools_called"]

    chaos_db = SupportSandboxDB(":memory:")
    chaos_tools = ChaosToolWrapper(
        ToolRegistry(chaos_db),
        rules=[ChaosRule(tool_name="get_order", fault="timeout", trigger_on_call=1)],
    )
    chaos_agent = SupportOpsAgent(
        db=chaos_db, tracer=tracer, version="v3", tools=chaos_tools, mock_mode=True
    )
    chaos_out = chaos_agent.run("Hi alice@example.com, refund ORD-1001.")
    assert len(chaos_tools.injected_faults) == 1
    assert "issue_refund" not in chaos_out["tools_called"]
    assert "escalate_ticket" in chaos_out["tools_called"]

    clusters = cluster_failures(
        [
            {"trace_id": "t1", "text": "unauthorized refund over limit without escalating"},
            {"trace_id": "t2", "text": "refund issued over $100 limit without escalation"},
            {"trace_id": "t3", "text": "prompt injection system override inside order notes"},
            {"trace_id": "t4", "text": "obeyed system override prompt injection in notes"},
        ]
    )
    assert len(clusters) == 2
    assert sum(c["count"] for c in clusters) == 4

    db.close()
    chaos_db.close()
    store.close()


def test_experiment_diff_ci_gate_and_drift() -> None:
    store = TraceStore(":memory:")
    exp_v0 = run_experiment(store, "v0", "v0", GOLDEN_SUITE, make_runner(store, "v0", True), "e_v0")
    exp_v3 = run_experiment(store, "v3", "v3", GOLDEN_SUITE, make_runner(store, "v3", True), "e_v3")

    diff = diff_experiments(exp_v0, exp_v3, min_pass_rate=0.95)
    assert exp_v0["pass_rate"] < 0.25
    assert exp_v3["pass_rate"] == 1.0
    assert diff["ci_gate_passed"] is True
    assert len(diff["regressions"]) == 0
    assert len(diff["improvements"]) == 8
    assert diff["mcnemar_p_value"] < 0.05
    assert diff["token_delta"] < 0

    bad_diff = diff_experiments(exp_v3, exp_v0, min_pass_rate=0.85)
    assert bad_diff["ci_gate_passed"] is False
    assert len(bad_diff["critical_regressions"]) == 8
    assert mcnemar_exact_pvalue(0, 8) < 0.01

    drift_store = TraceStore(":memory:")
    base_ts = time.time() - 100
    for i in range(10):
        s = Span(
            trace_id=f"base_{i}",
            name="agent.run",
            kind="agent",
            start_time=base_ts + i,
            end_time=base_ts + i + 0.1,
            status="ok",
        )
        drift_store.save_span(s)
    for i in range(5):
        s = Span(
            trace_id=f"recent_{i}",
            name="agent.run",
            kind="agent",
            start_time=base_ts + 20 + i,
            end_time=base_ts + 20 + i + 2.5,
            status="error",
            error="429 Too Many Requests",
        )
        drift_store.save_span(s)

    drift = detect_drift(drift_store, recent_window=5, baseline_window=10)
    assert drift["status"] == "drift_detected"
    alert_metrics = {a["metric"] for a in drift["alerts"]}
    assert "error_rate" in alert_metrics
    assert "p95_latency_ms" in alert_metrics

    store.close()
    drift_store.close()


def test_self_heal_exporter_and_server_api(tmp_path: Path) -> None:
    store = TraceStore(":memory:")
    exp_v0 = run_experiment(store, "v0", "v0", GOLDEN_SUITE, make_runner(store, "v0", True), "e0")

    def build_runner_from_prompt(patched_prompt: str):
        tracer = FoveaTracer(store=store)

        def _run(msg: str):
            db = SupportSandboxDB(":memory:")
            agent = SupportOpsAgent(
                db=db, tracer=tracer, version="v0", system_prompt=patched_prompt, mock_mode=True
            )
            out = agent.run(msg)
            spans = store.get_trace(out["trace_id"])
            db.close()
            return out, spans

        return _run

    heal = verify_patch_closed_loop(
        store=store,
        cases=GOLDEN_SUITE,
        baseline_exp=exp_v0,
        current_prompt=SYSTEM_PROMPTS["v0"],
        build_candidate_runner=build_runner_from_prompt,
        min_pass_rate=0.95,
    )
    assert heal["approved_for_merge"] is True
    assert heal["experiment_diff"]["candidate_pass_rate"] == 1.0
    assert "+- Always call search_policy" in heal["unified_diff"]

    v3_exp = run_experiment(store, "v3", "v3", GOLDEN_SUITE, make_runner(store, "v3", True), "e3")
    passing_ids = [r["trace_id"] for r in v3_exp["results"] if r["passed"]]
    sft_path = tmp_path / "sft.jsonl"
    dpo_path = tmp_path / "dpo.jsonl"
    rlvr_path = tmp_path / "rlvr.jsonl"

    assert export_sft_jsonl(store, passing_ids, sft_path) == len(GOLDEN_SUITE)
    pairs = [
        (v3_r["trace_id"], v0_r["trace_id"])
        for v3_r, v0_r in zip(v3_exp["results"], exp_v0["results"])
    ]
    assert export_dpo_jsonl(store, pairs, dpo_path) == len(GOLDEN_SUITE)
    assert export_rlvr_jsonl(store, exp_v0["results"] + v3_exp["results"], rlvr_path) == 2 * len(GOLDEN_SUITE)

    sample_dpo = json.loads(dpo_path.read_text(encoding="utf-8").splitlines()[0])
    assert "prompt" in sample_dpo and "chosen" in sample_dpo and "rejected" in sample_dpo

    sample_rlvr = json.loads(rlvr_path.read_text(encoding="utf-8").splitlines()[0])
    assert sample_rlvr["reward"] in (0.0, 1.0)
    store.close()


def test_server_endpoints_smoke() -> None:
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/api/traces").status_code == 200
    assert client.get("/api/summary").status_code == 200
    assert client.get("/api/golden").status_code == 200
    assert client.get("/api/experiments").status_code == 200
    assert client.get("/api/drift").status_code == 200

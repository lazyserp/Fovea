"""Sliding-window drift checks over error rate, alerts, p95 latency, and tokens."""

from __future__ import annotations

from typing import Any

from fovea.detector import analyze_trace
from fovea.store import TraceStore


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 2)


def _window_metrics(store: TraceStore, trace_summaries: list[dict[str, Any]]) -> dict[str, float]:
    n = max(len(trace_summaries), 1)
    error_count = 0
    alert_count = 0
    latencies: list[float] = []
    tokens_per_trace: list[int] = []

    for summary in trace_summaries:
        spans = store.get_trace(summary["trace_id"])
        latencies.append(float(summary["duration_ms"]))
        if summary["has_error"]:
            error_count += 1
        if analyze_trace(spans):
            alert_count += 1
        tok = sum(
            int(sp.attributes.get("gen_ai.usage.input_tokens", 0))
            + int(sp.attributes.get("gen_ai.usage.output_tokens", 0))
            for sp in spans
            if sp.kind == "llm"
        )
        tokens_per_trace.append(tok)

    return {
        "count": float(len(trace_summaries)),
        "error_rate": round(error_count / n, 4),
        "alert_rate": round(alert_count / n, 4),
        "p95_latency_ms": _percentile(latencies, 95),
        "avg_tokens": round(sum(tokens_per_trace) / n, 2),
    }


def detect_drift(
    store: TraceStore,
    recent_window: int = 10,
    baseline_window: int = 20,
    error_rate_jump: float = 0.15,
    alert_rate_jump: float = 0.20,
    latency_multiplier: float = 1.8,
    token_multiplier: float = 1.5,
) -> dict[str, Any]:
    all_traces = store.list_traces(limit=recent_window + baseline_window)
    if len(all_traces) < recent_window + 1:
        return {
            "status": "insufficient_data",
            "total_traces": len(all_traces),
            "alerts": [],
        }

    recent = all_traces[:recent_window]
    baseline = all_traces[recent_window : recent_window + baseline_window]

    recent_m = _window_metrics(store, recent)
    base_m = _window_metrics(store, baseline)
    alerts: list[dict[str, Any]] = []

    if recent_m["error_rate"] - base_m["error_rate"] >= error_rate_jump:
        alerts.append(
            {
                "metric": "error_rate",
                "severity": "high",
                "baseline": base_m["error_rate"],
                "recent": recent_m["error_rate"],
                "message": f"Error rate jumped from {base_m['error_rate']:.1%} to {recent_m['error_rate']:.1%}",
            }
        )

    if recent_m["alert_rate"] - base_m["alert_rate"] >= alert_rate_jump:
        alerts.append(
            {
                "metric": "silent_alert_rate",
                "severity": "high",
                "baseline": base_m["alert_rate"],
                "recent": recent_m["alert_rate"],
                "message": f"Silent-failure alert rate jumped from {base_m['alert_rate']:.1%} to {recent_m['alert_rate']:.1%}",
            }
        )

    if base_m["p95_latency_ms"] > 0 and recent_m["p95_latency_ms"] >= base_m["p95_latency_ms"] * latency_multiplier:
        alerts.append(
            {
                "metric": "p95_latency_ms",
                "severity": "medium",
                "baseline": base_m["p95_latency_ms"],
                "recent": recent_m["p95_latency_ms"],
                "message": f"p95 latency spiked from {base_m['p95_latency_ms']}ms to {recent_m['p95_latency_ms']}ms",
            }
        )

    if base_m["avg_tokens"] > 0 and recent_m["avg_tokens"] >= base_m["avg_tokens"] * token_multiplier:
        alerts.append(
            {
                "metric": "avg_tokens",
                "severity": "medium",
                "baseline": base_m["avg_tokens"],
                "recent": recent_m["avg_tokens"],
                "message": f"Average tokens spiked from {base_m['avg_tokens']} to {recent_m['avg_tokens']}",
            }
        )

    return {
        "status": "drift_detected" if alerts else "healthy",
        "baseline": base_m,
        "recent": recent_m,
        "alerts": alerts,
    }

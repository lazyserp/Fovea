# Fovea

Observability, time-travel replay, simulation, and calibrated evals for multi-step AI agents.

## Why Fovea exists

Most LLM failures in production are not crashes. An agent returns HTTP 200 with a polite answer while silently doing the wrong thing in your database: issuing an unauthorized refund, retrying a failing tool ten times, falling for a prompt injection inside a tool output, or skipping a policy check.

Standard logging and generic 1-to-5 quality scores do not catch these bugs. Fovea is built from scratch in Python to give you full visibility into multi-step agent trajectories, deterministic state verification, calibrated LLM judges, and repeatable regression tests.

## Architecture

The repo is split into two packages:

- `fovea/`: The observability and evaluation engine (OpenTelemetry GenAI tracing, SQLite trace store, FastAPI collector and waterfall UI, error analysis, time-travel replay, calibrated judges, and multi-turn simulation).
- `demo_agent/`: A realistic multi-step customer support and billing agent backed by an in-memory SQLite sandbox (`customers`, `orders`, `subscriptions`, `tickets`, `audit_log`). It starts as an underspecified v0 agent with real policy and security traps so every Fovea feature is proven against real failures.

## Roadmap

- [x] **M1: Testbed Agent and Sandbox** (`demo_agent/`): Stateful SQLite sandbox, policy knowledge base, 6 read/write tools with audit logging, and a multi-step Gemini tool-calling loop.
- [ ] **M2: Observability from Scratch**: Context-propagating tracer (`@trace_agent`, `@trace_llm`, `@trace_tool`), OpenTelemetry GenAI attributes, SQLite trace store, FastAPI collector, and Trace Waterfall UI.
- [ ] **M3: Error Analysis and Silent-Failure Detectors**: Synthetic query generation via a dimension matrix, keyboard-driven trace annotation UI, failure taxonomy dashboard, and detectors for tool loops, bad arguments, and runaway token burn.
- [ ] **M4: Trajectory/State Evals, Time-Travel Replay, and `pass^k`**: Database side-effect assertions, tool-order checks, 1-click trace-to-test promotion, Step-N fork/replay, and multi-trial `pass@k` / `pass^k` runs.
- [ ] **M5: Calibrated LLM-as-a-Judge**: Train/Dev/Test splits on human-labeled traces, binary CoT rubrics, TPR/TNR/Cohen's kappa tracking, and Rogan-Gladen bias-corrected pass rates with confidence intervals.
- [ ] **M6: Multi-Turn Simulation, Tool Chaos, and Failure Clustering**: Persona-driven user simulator, tool fault injection (timeouts, 500s, empty responses), and automated failure clustering.
- [ ] **M7: Experiment Diffs, CI Gate, and Online Drift**: Side-by-side run diffs (Pass-to-Fail regressions), statistical significance checks, pytest/GitHub Actions CI gate, and live drift alerts.
- [ ] **M8: Closed-Loop Fixes and Post-Training Export**: Automated prompt/tool patch suggestions verified against evals, DPO/RLVR JSONL trajectory export, and a full v0-to-v3 reliability case study.

## Quickstart

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_google_ai_studio_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Run the testbed agent across the built-in edge-case scenarios:

```bash
python -m demo_agent.agent
```

Run the tool and sandbox smoke checks:

```bash
python -m demo_agent.sandbox_db
python -m demo_agent.policies
python -m demo_agent.tools
```

## Tech Stack

- Python 3.11+
- FastAPI, Pydantic, httpx, SQLite, pytest
- OpenTelemetry GenAI semantic conventions

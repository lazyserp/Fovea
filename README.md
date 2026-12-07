# Fovea

Local observability, step-N replay, multi-turn simulation, and eval tooling for multi-step AI agents.

## Why Fovea

Agent failures are usually silent: the API returns 200 and the reply looks fine, while the agent issued an unauthorized refund, looped on a failing tool, followed a prompt injection inside tool output, or skipped a policy check.

Fovea is a lightweight Python toolkit (FastAPI + SQLite + Pydantic) to trace, inspect, replay, and evaluate multi-step agents locally:

- **Tracing (`fovea/tracer.py`, `fovea/models.py`, `fovea/store.py`)**: `ContextVar`-based nested spans (`with tracer.span(...)` or `@trace_agent` / `@trace_llm` / `@trace_tool`) with OpenTelemetry `gen_ai.*` attributes, local SQLite storage, and optional HTTP shipping via `POST /api/spans`.
- **Waterfall UI & detectors (`fovea/server.py`, `fovea/detector.py`)**: Web UI with latency bars, span JSON inspector, silent-failure detectors (`tool_error`, `tool_loop`, `high_token_burn`, `unverified_mutation`), keyboard review (`p` / `f` / `j` / `k`), failure tag counts, and trace-to-test promotion.
- **Trajectory evals, replay & `pass^k` (`fovea/evals.py`, `fovea/replay.py`)**: Assertions over tool order, forbidden tools, and SQLite `audit_log` state; `ReplayToolProxy` to replay tool outputs for steps `1..N-1` and fork live at step `N`; multi-trial `pass@k` and `pass^k`.
- **Calibrated LLM judge (`fovea/judge.py`)**: Stratified train/dev/test splits, binary CoT judging, TPR/TNR/Cohen's kappa alignment checks, Rogan-Gladen bias correction, and bootstrap 95% confidence intervals.
- **Simulation, chaos & clustering (`fovea/simulator.py`, `fovea/clustering.py`)**: Multi-turn persona scripts, `ChaosToolWrapper` fault injection (timeouts, HTTP 500s, empty/malformed payloads), and TF-IDF cosine failure clustering.
- **Experiment diffs, CI gate & drift (`fovea/experiments.py`, `fovea/drift.py`)**: Side-by-side pass/fail diffing, exact McNemar p-values, critical regression gating in GitHub Actions, and sliding-window drift checks.
- **Auto-patching & dataset export (`fovea/self_heal.py`, `fovea/exporter.py`)**: Rule-based prompt patch proposals verified against the eval suite, plus SFT, DPO, and RLVR JSONL exporters.

## Layout

- `fovea/` - core tracer, SQLite store, detectors, evals, replay, judge, simulator, drift, exporters, and FastAPI UI
- `demo_agent/` - sample billing/support agent (`v0`..`v3`) backed by an in-memory SQLite sandbox, policy search, 6 tools, query generator, and benchmark runner
- `tests/` - end-to-end `pytest` suite and regression gate checks
- `docs/case_study_v0_to_v3.md` - walkthrough of taking `demo_agent` from `v0` to `v3`

## Usage

```python
from fovea import configure, trace_agent, trace_tool

configure(db_path="fovea_traces.db")  # or endpoint="http://127.0.0.1:8000"

@trace_tool("lookup_order")
def lookup_order(order_id: str) -> dict:
    return {"order_id": order_id, "amount_usd": 49.0}

@trace_agent("support_bot")
def handle_request(order_id: str) -> dict:
    return lookup_order(order_id)
```

## Quickstart

```bash
pip install -e ".[dev]"
pytest
```

Run the `v0 -> v3` benchmark (writes traces, experiment records, and JSONL exports):

```bash
python -m demo_agent.benchmark
```

Start the local web UI at `http://127.0.0.1:8000`:

```bash
python -m uvicorn fovea.server:app --reload
```

To run `demo_agent` against live Gemini instead of offline mode, add a `.env` file:

```env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

```bash
python -m demo_agent.agent
```

## Stack

- Python 3.11+
- FastAPI, Pydantic, httpx, SQLite, pytest
- OpenTelemetry GenAI attribute conventions

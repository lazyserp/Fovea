# Fovea

Observability, time-travel replay, simulation, and calibrated evals for multi-step AI agents.

## What it does

Most AI agent failures in production are silent. An agent returns HTTP 200 with a polite response while doing the wrong thing in your database: issuing an unauthorized refund, retrying a failing tool in a loop, following a prompt injection inside a tool output, or skipping a required policy check.

Fovea is a Python observability and evaluation engine built from scratch to catch those failures before and after deployment. It gives you:

- **Step-level tracing**: Captures parent-child execution trees across agent loops, LLM calls, and tool calls using OpenTelemetry GenAI attributes, with per-step latency, token counts, and cost.
- **Error analysis and silent-failure detection**: Flags tool loops, invalid tool arguments, runaway token burn, and lets you label traces quickly to build a failure taxonomy.
- **Trajectory and state verification**: Checks both the sequence of tool calls and the actual database side effects, rather than grading only the final text reply.
- **Time-travel replay and reliability testing**: Promotes failed production traces into repeatable regression tests, forks/replays from step N, and measures consistency with `pass@k` and `pass^k`.
- **Calibrated LLM-as-a-Judge**: Splits labeled traces into train/dev/test sets, tracks judge TPR, TNR, and Cohen's kappa against human labels, and computes bias-corrected pass rates.
- **Multi-turn simulation and chaos testing**: Stress-tests agents with simulated user personas and injected tool faults (timeouts, 500s, empty responses).
- **CI gates and post-training export**: Compares experiments side by side with statistical checks, blocks regressions in CI, and exports verified pass/fail trajectories as JSONL for fine-tuning or RL.

## Architecture

The repository is split into two packages:

- `fovea/`: Core observability and evaluation engine (tracer SDK, SQLite trace store, FastAPI collector and waterfall UI, deterministic and calibrated evaluators, replay engine, and user simulator).
- `demo_agent/`: A multi-step customer support and billing agent backed by an in-memory SQLite sandbox (`customers`, `orders`, `subscriptions`, `tickets`, `audit_log`), a policy knowledge base, and 6 read/write tools with audit logging. It acts as a realistic testbed with policy and security edge cases.

## Uses

- Debug slow or failing multi-step agents by inspecting exact tool arguments, tool outputs, token spend, and step-by-step latency.
- Catch silent business-logic and security regressions (unauthorized mutations, prompt injection, chargeback double-payouts) in CI before shipping prompt or model changes.
- Turn real production failures into deterministic replay tests in one step.
- Measure real reliability across repeated runs (`pass^k`) and compare models or prompts on quality, cost, and latency.
- Generate clean, reward-labeled trajectory datasets from agent runs for DPO or RL post-training.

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

Run the sandbox and tool checks:

```bash
python -m demo_agent.sandbox_db
python -m demo_agent.policies
python -m demo_agent.tools
```

## Tech Stack

- Python 3.11+
- FastAPI, Pydantic, httpx, SQLite, pytest
- OpenTelemetry GenAI semantic conventions

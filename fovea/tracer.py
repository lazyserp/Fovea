"""Automatic span recorder for Fovea.

Wraps any agent step, LLM call, or tool call in a `with tracer.span(...)` block
so timing, parent-child links, error capture, and SQLite saving happen automatically.
"""

import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Literal

from fovea.models import Span
from fovea.store import TraceStore

# ContextVar acts like a private variable per user request.
# Unlike a plain global variable, if Alice and Bob hit our FastAPI server at the same time,
# Bob's trace_id / span_id will NEVER overwrite Alice's.
_current_trace_id: ContextVar[str | None] = ContextVar("fovea_trace_id", default=None)
_current_span_id: ContextVar[str | None] = ContextVar("fovea_span_id", default=None)


class FoveaTracer:
    def __init__(self, store: TraceStore | None = None) -> None:
        self.store = store or TraceStore()

    # @contextmanager lets this function be used with Python's `with` statement:
    #   with tracer.span("tool.get_order", "tool") as s:
    #       ...
    # Code BEFORE `yield` runs when entering `with`.
    # Code AFTER `yield` (inside `finally`) ALWAYS runs when leaving `with`, even on crash.
    @contextmanager
    def span(
        self,
        name: str,
        kind: Literal["agent", "llm", "tool"],
        inputs: dict[str, Any] | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[Span]:
        # 1. If we are already inside a trace, reuse its trace_id; otherwise start a new trace
        trace_id = _current_trace_id.get() or f"tr_{uuid.uuid4().hex[:12]}"

        # 2. Whoever is currently active becomes this new span's parent (None if we are the root)
        parent_id = _current_span_id.get()

        # 3. Create the Span (start_time is stamped automatically right now)
        s = Span(
            trace_id=trace_id,
            parent_span_id=parent_id,
            name=name,
            kind=kind,
            inputs=inputs or {},
            attributes=attributes or {},
        )

        # 4. Mark THIS span as the active parent for any nested `with tracer.span(...)` inside.
        #    .set() returns a "token" so we can cleanly restore the previous value on exit.
        trace_token = _current_trace_id.set(trace_id)
        span_token = _current_span_id.set(s.span_id)

        try:
            # 5. Pause here and hand `s` to the caller's `with ... as s:` block
            yield s
        except Exception as exc:
            # 6. If the user's code crashes, record the error on the span,
            #    then `raise` so we NEVER silently hide real bugs!
            s.status = "error"
            s.error = str(exc)
            raise
        finally:
            # 7. ALWAYS runs on exit (success OR crash): stop clock, save to SQLite,
            #    and reset ContextVars back to the parent span ("walk back out of the room").
            s.end_time = time.time()
            self.store.save_span(s)
            _current_span_id.reset(span_token)
            _current_trace_id.reset(trace_token)


if __name__ == "__main__":
    tracer = FoveaTracer(TraceStore(":memory:"))

    # Entering root sets _current_span_id = root.span_id
    with tracer.span("agent.run", "agent", inputs={"msg": "refund ORD-1001"}) as root:
        # Both children below automatically read parent_span_id = root.span_id
        with tracer.span("llm.gemini", "llm") as llm_span:
            time.sleep(0.03)
            llm_span.attributes["gen_ai.usage.input_tokens"] = 120

        with tracer.span("tool.get_order", "tool", inputs={"order_id": "ORD-1001"}) as tool_span:
            time.sleep(0.01)
            tool_span.outputs = {"amount_usd": 49.0}

    for sp in tracer.store.get_trace(root.trace_id):
        print(f"{sp.name:<16} | id: {sp.span_id} | parent: {str(sp.parent_span_id):<12} | {sp.duration_ms} ms")

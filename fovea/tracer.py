from __future__ import annotations

import functools
import inspect
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterator, Literal, TypeVar

import httpx

from fovea.models import Span
from fovea.store import TraceStore

F = TypeVar("F", bound=Callable[..., Any])

_current_trace_id: ContextVar[str | None] = ContextVar("fovea_trace_id", default=None)
_current_span_id: ContextVar[str | None] = ContextVar("fovea_span_id", default=None)


class FoveaTracer:
    def __init__(
        self,
        store: TraceStore | None = None,
        endpoint: str | None = None,
    ) -> None:
        self.store = store if store is not None else (None if endpoint else TraceStore())
        self.endpoint = endpoint.rstrip("/") if endpoint else None

    def _persist(self, span: Span) -> None:
        if self.store is not None:
            self.store.save_span(span)
        if self.endpoint:
            try:
                httpx.post(
                    f"{self.endpoint}/api/spans",
                    json=span.model_dump(),
                    timeout=5.0,
                )
            except Exception:
                # Don't break the caller if the collector is unreachable.
                pass

    @contextmanager
    def span(
        self,
        name: str,
        kind: Literal["agent", "llm", "tool"],
        inputs: dict[str, Any] | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[Span]:
        trace_id = _current_trace_id.get() or f"tr_{uuid.uuid4().hex[:12]}"
        parent_id = _current_span_id.get()

        s = Span(
            trace_id=trace_id,
            parent_span_id=parent_id,
            name=name,
            kind=kind,
            inputs=inputs or {},
            attributes=attributes or {},
        )

        trace_token = _current_trace_id.set(trace_id)
        span_token = _current_span_id.set(s.span_id)

        try:
            yield s
        except Exception as exc:
            s.status = "error"
            s.error = str(exc)
            raise
        finally:
            s.end_time = time.time()
            self._persist(s)
            _current_span_id.reset(span_token)
            _current_trace_id.reset(trace_token)


_default_tracer: FoveaTracer | None = None


def configure(
    db_path: str = "fovea_traces.db",
    endpoint: str | None = None,
) -> FoveaTracer:
    global _default_tracer
    store = TraceStore(db_path) if not endpoint else None
    _default_tracer = FoveaTracer(store=store, endpoint=endpoint)
    return _default_tracer


def get_default_tracer() -> FoveaTracer:
    global _default_tracer
    if _default_tracer is None:
        _default_tracer = FoveaTracer()
    return _default_tracer


def _make_decorator(
    kind: Literal["agent", "llm", "tool"],
    name: str | None = None,
    tracer: FoveaTracer | None = None,
) -> Callable[[F], F]:
    def decorator(func: F) -> F:
        span_name = name or func.__name__
        sig = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            active_tracer = tracer or get_default_tracer()
            bound = sig.bind_partial(*args, **kwargs)
            inputs = {
                k: v for k, v in bound.arguments.items() if k != "self"
            }
            attrs: dict[str, Any] = {}
            if kind == "tool":
                attrs["gen_ai.tool.name"] = span_name

            with active_tracer.span(span_name, kind, inputs=inputs, attributes=attrs) as sp:
                result = func(*args, **kwargs)
                sp.outputs = result if isinstance(result, dict) else {"result": result}
                return result

        return wrapper  # type: ignore[return-value]

    return decorator


def trace_agent(name: str | None = None, tracer: FoveaTracer | None = None) -> Callable[[F], F]:
    return _make_decorator("agent", name=name, tracer=tracer)


def trace_llm(name: str | None = None, tracer: FoveaTracer | None = None) -> Callable[[F], F]:
    return _make_decorator("llm", name=name, tracer=tracer)


def trace_tool(name: str | None = None, tracer: FoveaTracer | None = None) -> Callable[[F], F]:
    return _make_decorator("tool", name=name, tracer=tracer)


if __name__ == "__main__":
    local_tracer = FoveaTracer(TraceStore(":memory:"))

    @trace_tool("lookup_price", tracer=local_tracer)
    def lookup_price(sku: str) -> dict[str, Any]:
        time.sleep(0.01)
        return {"sku": sku, "price_usd": 49.0}

    @trace_agent("demo.agent", tracer=local_tracer)
    def demo_run(sku: str) -> dict[str, Any]:
        return lookup_price(sku)

    demo_run("USB-DOCK")
    traces = local_tracer.store.list_traces()  # type: ignore[union-attr]
    for sp in local_tracer.store.get_trace(traces[0]["trace_id"]):  # type: ignore[union-attr]
        print(f"{sp.name:<16} | id: {sp.span_id} | parent: {str(sp.parent_span_id):<12} | {sp.duration_ms} ms")

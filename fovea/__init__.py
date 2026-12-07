from fovea.models import Span
from fovea.store import TraceStore
from fovea.tracer import (
    FoveaTracer,
    configure,
    get_default_tracer,
    trace_agent,
    trace_llm,
    trace_tool,
)

__version__ = "0.2.0"

__all__ = [
    "Span",
    "TraceStore",
    "FoveaTracer",
    "configure",
    "get_default_tracer",
    "trace_agent",
    "trace_llm",
    "trace_tool",
]

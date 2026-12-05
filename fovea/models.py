"""Core data model for Fovea.

A Span is a single recorded step inside an agent run (for example:
the whole agent run, one Gemini API call, or one tool call).
"""

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field


class Span(BaseModel):
    # Shared ID for the whole customer request (links all steps together)
    trace_id: str

    # default_factory runs the function FRESH every time a new Span() is created.
    # Here, every span gets its own random 12-character ID.
    span_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])

    # Points to the span_id of whoever called this step (None for the top-level root span)
    parent_span_id: str | None = None

    name: str

    # Literal restricts this field to ONLY these 3 exact strings
    kind: Literal["agent", "llm", "tool"]

    # Pass time.time (no parentheses!) so Pydantic calls it fresh when the Span is created
    start_time: float = Field(default_factory=time.time)
    end_time: float | None = None

    status: Literal["ok", "error"] = "ok"
    error: str | None = None

    # Use default_factory=dict (not = {}) so each Span gets its own fresh empty dict
    # instead of accidentally sharing one dict across multiple spans.
    inputs: dict[str, Any] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)
    attributes: dict[str, Any] = Field(default_factory=dict)

    # @property lets you read `span.duration_ms` like a normal field (no parentheses)
    # while computing the value fresh from start_time and end_time.
    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return 0.0
        return round((self.end_time - self.start_time) * 1000, 2)


# Runs ONLY when you execute this file directly (`python -m fovea.models`),
# skipped when another file imports Span.
if __name__ == "__main__":
    span = Span(trace_id="tr_001", name="agent.run", kind="agent")
    span.end_time = time.time()
    print(span.duration_ms, span.model_dump_json(indent=2))

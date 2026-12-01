"""Core Pydantic data models for Fovea traces and spans."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field


class Span(BaseModel):
    trace_id: str
    span_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    parent_span_id: str | None = None
    name: str
    kind: Literal["agent", "llm", "tool"]
    start_time: float = Field(default_factory=time.time)
    end_time: float | None = None
    status: Literal["ok", "error"] = "ok"
    error: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)
    attributes: dict[str, Any] = Field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return 0.0
        return round((self.end_time - self.start_time) * 1000, 2)


if __name__ == "__main__":
    span = Span(trace_id="tr_001", name="agent.run", kind="agent")
    span.end_time = time.time()
    print(span.duration_ms, span.model_dump_json(indent=2))

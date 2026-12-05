"""SQLite database for saving and reading Fovea traces and spans."""

import json
import sqlite3
import time
from typing import Any

from fovea.models import Span


class TraceStore:
    def __init__(self, db_path: str = "fovea_traces.db") -> None:
        self.db_path = db_path
        # check_same_thread=False lets FastAPI handle requests across multiple threads safely
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        # row_factory = sqlite3.Row lets us access columns by name like row["span_id"]
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS spans (
                span_id TEXT PRIMARY KEY,
                trace_id TEXT NOT NULL,
                parent_span_id TEXT,
                name TEXT NOT NULL,
                kind TEXT NOT NULL,
                start_time REAL NOT NULL,
                end_time REAL,
                status TEXT NOT NULL,
                error TEXT,
                inputs_json TEXT NOT NULL,
                outputs_json TEXT NOT NULL,
                attributes_json TEXT NOT NULL
            );

            -- Indexes let SQLite find a trace's spans fast without scanning every row
            CREATE INDEX IF NOT EXISTS idx_spans_trace_id ON spans(trace_id);
            CREATE INDEX IF NOT EXISTS idx_spans_start_time ON spans(start_time);
            """
        )
        self.conn.commit()

    def save_span(self, span: Span) -> None:
        # INSERT OR REPLACE updates the row if the same span_id is saved again.
        # SQLite cannot store Python dicts directly, so we turn them into JSON strings.
        # default=str converts any unusual Python object to text instead of crashing json.dumps.
        self.conn.execute(
            """
            INSERT OR REPLACE INTO spans (
                span_id, trace_id, parent_span_id, name, kind,
                start_time, end_time, status, error,
                inputs_json, outputs_json, attributes_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                span.span_id,
                span.trace_id,
                span.parent_span_id,
                span.name,
                span.kind,
                span.start_time,
                span.end_time,
                span.status,
                span.error,
                json.dumps(span.inputs, default=str),
                json.dumps(span.outputs, default=str),
                json.dumps(span.attributes, default=str),
            ),
        )
        self.conn.commit()

    def get_trace(self, trace_id: str) -> list[Span]:
        # Note the trailing comma in (trace_id,) so Python treats it as a 1-item tuple
        rows = self.conn.execute(
            "SELECT * FROM spans WHERE trace_id = ? ORDER BY start_time ASC",
            (trace_id,),
        ).fetchall()

        spans: list[Span] = []
        for row in rows:
            spans.append(
                Span(
                    span_id=row["span_id"],
                    trace_id=row["trace_id"],
                    parent_span_id=row["parent_span_id"],
                    name=row["name"],
                    kind=row["kind"],
                    start_time=row["start_time"],
                    end_time=row["end_time"],
                    status=row["status"],
                    error=row["error"],
                    inputs=json.loads(row["inputs_json"]),
                    outputs=json.loads(row["outputs_json"]),
                    attributes=json.loads(row["attributes_json"]),
                )
            )
        return spans

    def list_traces(self, limit: int = 20) -> list[dict[str, Any]]:
        # GROUP BY trace_id collapses all spans of one run into 1 summary row for the sidebar
        rows = self.conn.execute(
            """
            SELECT
                trace_id,
                MIN(start_time) AS started_at,
                MAX(end_time) AS ended_at,
                COUNT(*) AS span_count,
                SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS error_count,
                MAX(CASE WHEN parent_span_id IS NULL THEN name END) AS root_name
            FROM spans
            GROUP BY trace_id
            ORDER BY started_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

        traces: list[dict[str, Any]] = []
        for row in rows:
            started = row["started_at"]
            ended = row["ended_at"]
            duration_ms = round((ended - started) * 1000, 2) if (started and ended) else 0.0
            traces.append(
                {
                    "trace_id": row["trace_id"],
                    "root_name": row["root_name"] or "unknown",
                    "started_at": started,
                    "duration_ms": duration_ms,
                    "span_count": row["span_count"],
                    "has_error": bool(row["error_count"]),
                }
            )
        return traces

    def close(self) -> None:
        self.conn.close()


if __name__ == "__main__":
    store = TraceStore(":memory:")
    root = Span(trace_id="tr_demo", name="agent.run", kind="agent")
    child = Span(trace_id="tr_demo", parent_span_id=root.span_id, name="tool.get_order", kind="tool")
    child.end_time = time.time()
    root.end_time = time.time()

    store.save_span(root)
    store.save_span(child)
    print("Traces:", store.list_traces())
    print("Spans:", [(s.name, s.parent_span_id, s.duration_ms) for s in store.get_trace("tr_demo")])
    store.close()

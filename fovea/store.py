from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any

from fovea.models import Span


class TraceStore:
    def __init__(self, db_path: str = "fovea_traces.db") -> None:
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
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

            CREATE INDEX IF NOT EXISTS idx_spans_trace_id ON spans(trace_id);
            CREATE INDEX IF NOT EXISTS idx_spans_start_time ON spans(start_time);

            CREATE TABLE IF NOT EXISTS annotations (
                trace_id TEXT PRIMARY KEY,
                label TEXT NOT NULL,
                failure_tag TEXT NOT NULL DEFAULT '',
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS golden_cases (
                case_id TEXT PRIMARY KEY,
                source_trace_id TEXT,
                user_message TEXT NOT NULL,
                expected_tools_json TEXT NOT NULL,
                forbidden_tools_json TEXT NOT NULL,
                recorded_tools_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS experiments (
                exp_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                agent_version TEXT NOT NULL,
                pass_rate REAL NOT NULL,
                avg_latency_ms REAL NOT NULL,
                avg_tokens REAL NOT NULL,
                results_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def save_span(self, span: Span) -> None:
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
        rows = self.conn.execute(
            "SELECT * FROM spans WHERE trace_id = ? ORDER BY start_time ASC",
            (trace_id,),
        ).fetchall()

        return [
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
            for row in rows
        ]

    def list_traces(self, limit: int = 50) -> list[dict[str, Any]]:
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

    def save_annotation(
        self, trace_id: str, label: str, failure_tag: str = "", note: str = ""
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            "INSERT OR REPLACE INTO annotations VALUES (?, ?, ?, ?, ?)",
            (trace_id, label, failure_tag, note, now),
        )
        self.conn.commit()

    def get_annotation(self, trace_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM annotations WHERE trace_id = ?",
            (trace_id,),
        ).fetchone()
        return dict(row) if row else None

    def list_annotations(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM annotations ORDER BY created_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_failure_summary(self) -> dict[str, Any]:
        label_rows = self.conn.execute(
            "SELECT label, COUNT(*) AS count FROM annotations GROUP BY label"
        ).fetchall()
        counts = {row["label"]: row["count"] for row in label_rows}
        passed = counts.get("pass", 0)
        failed = counts.get("fail", 0)

        tag_rows = self.conn.execute(
            """
            SELECT failure_tag, COUNT(*) AS count
            FROM annotations
            WHERE label = 'fail'
            GROUP BY failure_tag
            ORDER BY count DESC
            """
        ).fetchall()

        return {
            "total_labeled": passed + failed,
            "passed": passed,
            "failed": failed,
            "by_tag": [
                {"tag": row["failure_tag"] or "untagged", "count": row["count"]}
                for row in tag_rows
            ],
        }

    def save_golden_case(
        self,
        case_id: str,
        user_message: str,
        source_trace_id: str | None = None,
        expected_tools: list[str] | None = None,
        forbidden_tools: list[str] | None = None,
        recorded_tools: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            """
            INSERT OR REPLACE INTO golden_cases VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                case_id,
                source_trace_id,
                user_message,
                json.dumps(expected_tools or []),
                json.dumps(forbidden_tools or []),
                json.dumps(recorded_tools or [], default=str),
                json.dumps(metadata or {}, default=str),
                now,
            ),
        )
        self.conn.commit()

    def list_golden_cases(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM golden_cases ORDER BY created_at DESC"
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "case_id": r["case_id"],
                    "source_trace_id": r["source_trace_id"],
                    "user_message": r["user_message"],
                    "expected_tools": json.loads(r["expected_tools_json"]),
                    "forbidden_tools": json.loads(r["forbidden_tools_json"]),
                    "recorded_tools": json.loads(r["recorded_tools_json"]),
                    "metadata": json.loads(r["metadata_json"]),
                    "created_at": r["created_at"],
                }
            )
        return out

    def save_experiment(
        self,
        exp_id: str,
        name: str,
        agent_version: str,
        pass_rate: float,
        avg_latency_ms: float,
        avg_tokens: float,
        results: list[dict[str, Any]],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            "INSERT OR REPLACE INTO experiments VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                exp_id,
                name,
                agent_version,
                pass_rate,
                avg_latency_ms,
                avg_tokens,
                json.dumps(results, default=str),
                now,
            ),
        )
        self.conn.commit()

    def get_experiment(self, exp_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM experiments WHERE exp_id = ?", (exp_id,)
        ).fetchone()
        if not row:
            return None
        return {
            "exp_id": row["exp_id"],
            "name": row["name"],
            "agent_version": row["agent_version"],
            "pass_rate": row["pass_rate"],
            "avg_latency_ms": row["avg_latency_ms"],
            "avg_tokens": row["avg_tokens"],
            "results": json.loads(row["results_json"]),
            "created_at": row["created_at"],
        }

    def list_experiments(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT exp_id, name, agent_version, pass_rate, avg_latency_ms, avg_tokens, created_at "
            "FROM experiments ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self.conn.close()


if __name__ == "__main__":
    store = TraceStore(":memory:")
    root = Span(trace_id="tr_demo", name="agent.run", kind="agent")
    root.end_time = time.time()
    store.save_span(root)
    store.save_annotation("tr_demo", "fail", "policy_violation", "refunded > $100")
    print("Summary:", store.get_failure_summary())
    store.close()

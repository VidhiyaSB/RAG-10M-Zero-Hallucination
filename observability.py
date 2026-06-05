"""
Component 10: Observability Everywhere
Structured JSON tracing for the entire RAG pipeline.
"""

import json
import time
from datetime import datetime, timezone
from typing import Optional

import config


# ─────────────────────────────────────────────
# Trace Span
# ─────────────────────────────────────────────
class TraceSpan:
    """A single span within a pipeline trace."""

    def __init__(self, name: str, trace_id: str):
        self.name = name
        self.trace_id = trace_id
        self.start_time = time.time()
        self.end_time: Optional[float] = None
        self.duration_ms: Optional[float] = None
        self.input_summary: Optional[str] = None
        self.output_summary: Optional[str] = None
        self.metadata: dict = {}
        self.status: str = "running"
        self.error: Optional[str] = None

    def finish(self, status: str = "ok"):
        """Mark span as complete."""
        self.end_time = time.time()
        self.duration_ms = round((self.end_time - self.start_time) * 1000, 2)
        self.status = status

    def to_dict(self) -> dict:
        """Serialize span to dictionary."""
        return {
            "span_name": self.name,
            "trace_id": self.trace_id,
            "status": self.status,
            "start_time": datetime.fromtimestamp(self.start_time, tz=timezone.utc).isoformat(),
            "duration_ms": self.duration_ms,
            "input_summary": self.input_summary,
            "output_summary": self.output_summary,
            "metadata": self.metadata,
            "error": self.error,
        }


# ─────────────────────────────────────────────
# Pipeline Tracer
# ─────────────────────────────────────────────
class PipelineTracer:
    """
    Records and manages trace spans across the entire RAG pipeline.
    Each query gets a unique trace_id with multiple spans.
    """

    def __init__(self, trace_id: Optional[str] = None):
        self.trace_id = trace_id or self._generate_trace_id()
        self.spans: list[TraceSpan] = []
        self.start_time = time.time()
        self.query: Optional[str] = None
        self.final_status: str = "pending"

    @staticmethod
    def _generate_trace_id() -> str:
        """Generate a unique trace ID."""
        import hashlib
        timestamp = str(time.time()).encode()
        return hashlib.md5(timestamp).hexdigest()[:16]

    def start_span(self, name: str) -> TraceSpan:
        """Start a new trace span."""
        span = TraceSpan(name, self.trace_id)
        self.spans.append(span)
        return span

    def set_query(self, query: str):
        """Record the user query for this trace."""
        self.query = query

    def finish(self, status: str = "ok"):
        """Finalize the trace."""
        self.final_status = status

    def total_duration_ms(self) -> float:
        """Total pipeline execution time."""
        return round((time.time() - self.start_time) * 1000, 2)

    def to_dict(self) -> dict:
        """Serialize full trace to dictionary."""
        return {
            "trace_id": self.trace_id,
            "query": self.query,
            "status": self.final_status,
            "total_duration_ms": self.total_duration_ms(),
            "timestamp": datetime.fromtimestamp(self.start_time, tz=timezone.utc).isoformat(),
            "spans": [s.to_dict() for s in self.spans],
        }

    def get_summary(self) -> str:
        """Generate a human-readable trace summary."""
        lines = [
            f"═══ TRACE {self.trace_id} ═══",
            f"Query: {self.query}",
            f"Status: {self.final_status}",
            f"Total Duration: {self.total_duration_ms():.1f}ms",
            f"Spans ({len(self.spans)}):",
        ]

        for i, span in enumerate(self.spans):
            icon = "✓" if span.status == "ok" else "✗" if span.status == "error" else "…"
            duration = f"{span.duration_ms:.1f}ms" if span.duration_ms else "running"
            lines.append(f"  {icon} [{i+1}] {span.name}: {duration}")
            if span.input_summary:
                lines.append(f"       Input: {span.input_summary}")
            if span.output_summary:
                lines.append(f"       Output: {span.output_summary}")
            if span.error:
                lines.append(f"       Error: {span.error}")

        return "\n".join(lines)

    def save_to_file(self):
        """Append trace to the log file."""
        if not config.ENABLE_TRACING:
            return

        try:
            with open(config.LOG_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(self.to_dict(), ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[OBSERVABILITY] Failed to save trace: {e}")


# ─────────────────────────────────────────────
# Trace Context Manager
# ─────────────────────────────────────────────
class traced_span:
    """Context manager for tracing a pipeline span."""

    def __init__(self, tracer: PipelineTracer, span_name: str):
        self.tracer = tracer
        self.span_name = span_name
        self.span: Optional[TraceSpan] = None

    def __enter__(self) -> TraceSpan:
        self.span = self.tracer.start_span(self.span_name)
        return self.span

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type:
            self.span.status = "error"
            self.span.error = str(exc_val)
            self.span.finish("error")
        else:
            self.span.finish("ok")
        return False  # Don't suppress exceptions


# ─────────────────────────────────────────────
# Trace Log Reader
# ─────────────────────────────────────────────
def read_recent_traces(n: int = 20) -> list[dict]:
    """Read the N most recent traces from the log file."""
    if not config.LOG_FILE.exists():
        return []

    traces = []
    try:
        with open(config.LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        traces.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    except Exception:
        return []

    return traces[-n:]


def get_pipeline_metrics(traces: list[dict] = None) -> dict:
    """Compute aggregate pipeline metrics from recent traces."""
    if traces is None:
        traces = read_recent_traces(100)

    if not traces:
        return {"total_queries": 0}

    durations = [t.get("total_duration_ms", 0) for t in traces]
    statuses = [t.get("status", "unknown") for t in traces]

    return {
        "total_queries": len(traces),
        "avg_duration_ms": round(sum(durations) / len(durations), 1),
        "p95_duration_ms": round(sorted(durations)[int(len(durations) * 0.95)], 1) if len(durations) >= 20 else None,
        "success_rate": round(statuses.count("ok") / len(statuses), 4),
        "fallback_rate": round(statuses.count("fallback") / len(statuses), 4),
        "error_rate": round(statuses.count("error") / len(statuses), 4),
    }

"""Tracing: one trace per pipeline run or Q&A question, made of spans (one per step).

Each span records what ran, which model, tokens, cost, time and outcome. Spans and a one-line
trace summary are appended to results/traces.jsonl (the monitoring page and the interim eval
read it); a pipeline run also gets its own trace.json.

Only metadata is traced: ids, counts, statuses, tokens, cost, timings. Never document text,
field values or answers, so the trace store holds no personal data.

In production this would be OpenTelemetry spans sent to a tracing backend; the fields map 1:1.
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import config

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "results" / "traces.jsonl"


def cost_usd(model: str | None, input_tokens: int, output_tokens: int) -> float:
    price = config.PRICES_USD_PER_MTOK.get(model or "")
    if not price:
        return 0.0
    return round(input_tokens / 1e6 * price[0] + output_tokens / 1e6 * price[1], 6)


class Trace:
    def __init__(self, kind: str, case_id: str, *, run_dir: Path | None = None,
                 path: Path = TRACES, client: str = "claude"):
        self.trace_id = uuid.uuid4().hex[:12]
        self.kind, self.case_id, self.run_dir, self.path, self.client = kind, case_id, run_dir, path, client
        self.started = datetime.now()
        self._t0 = time.perf_counter()
        self.spans: list[dict] = []

    def span(self, name: str, *, model: str | None = None, input_tokens: int = 0, output_tokens: int = 0,
             latency_ms: float = 0, status: str = "ok", **attrs) -> dict:
        s = {"type": "span", "trace_id": self.trace_id, "kind": self.kind, "case_id": self.case_id,
             "client": self.client, "name": name, "time": datetime.now().isoformat(timespec="seconds"),
             "model": model, "input_tokens": input_tokens, "output_tokens": output_tokens,
             "cost_usd": cost_usd(model, input_tokens, output_tokens) if self.client != "fake" else 0.0,
             "latency_ms": round(latency_ms), "status": status, **attrs}
        self.spans.append(s)
        return s

    @contextmanager
    def timed(self, name: str, **attrs):
        """with trace.timed("rules") as s: ...; s["status"] = "..."; s["checks"] = 8"""
        extra = dict(attrs)
        t0 = time.perf_counter()
        try:
            yield extra
        except Exception as e:
            extra["status"] = "error"
            extra["error"] = type(e).__name__
            raise
        finally:
            self.span(name, latency_ms=(time.perf_counter() - t0) * 1000, **extra)

    def finish(self, status: str = "ok", **attrs) -> dict:
        summary = {"type": "trace", "trace_id": self.trace_id, "kind": self.kind, "case_id": self.case_id,
                   "client": self.client, "time": self.started.isoformat(timespec="seconds"),
                   "status": status, "spans": len(self.spans),
                   "input_tokens": sum(s["input_tokens"] for s in self.spans),
                   "output_tokens": sum(s["output_tokens"] for s in self.spans),
                   "cost_usd": round(sum(s["cost_usd"] for s in self.spans), 6),
                   "latency_ms": round((time.perf_counter() - self._t0) * 1000),
                   "run": self.run_dir.name if self.run_dir else None, **attrs}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            for s in self.spans:
                f.write(json.dumps(s) + "\n")
            f.write(json.dumps(summary) + "\n")
        if self.run_dir:
            (self.run_dir / "trace.json").write_text(json.dumps({"summary": summary, "spans": self.spans},
                                                                indent=2), encoding="utf-8")
        return summary


def read_traces(path: Path = TRACES) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

"""Operational metrics from traces, reviews and the outbox (no UI code, so it can be tested).

Signals that need NO labels, so they work on production data:
  cost and latency per case, extraction needing review, summary sentences rejected by the
  verifier, Q&A withheld, underwriter edit/reject rate (free human feedback), outbox health.
"""
from __future__ import annotations

import json
from collections import defaultdict
from statistics import mean

import config


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _p95(values: list[float]) -> float | None:
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, int(round(0.95 * (len(v) - 1))))]


def compute(traces: list[dict], reviews: list[dict], outbox_rows: list[dict], client: str | None = "claude") -> dict:
    """client: 'claude', 'fake' or None (all)."""
    rows = [t for t in traces if client is None or t.get("client") == client]
    runs = [t for t in rows if t["type"] == "trace" and t["kind"] == "pipeline"]
    spans = [t for t in rows if t["type"] == "span"]
    extracts = [s for s in spans if s["name"].startswith("extract ")]
    verifies = [s for s in spans if s["name"] == "verify summary"]
    qa = [s for s in spans if s["kind"] == "qa"]

    shown = sum(s.get("shown", 0) for s in verifies)
    rejected = sum(s.get("rejected", 0) for s in verifies)
    sentences = [x for r in reviews for x in r.get("summary_review", [])]
    changed = sum(x["action"] in ("edit", "reject") for x in sentences)
    costs = [r["cost_usd"] for r in runs]
    m = {
        "cases": len(runs),
        "cost_total_usd": round(sum(costs), 4),
        "cost_avg_usd": round(mean(costs), 4) if costs else None,
        "cost_p95_usd": _p95(costs),
        "latency_avg_s": round(mean(r["latency_ms"] for r in runs) / 1000, 1) if runs else None,
        "cases_over_cost_alert": sum(c > config.COST_ALERT_PER_CASE_USD for c in costs),
        "extraction_review_rate": _rate(sum(s["status"] != "ok" for s in extracts), len(extracts)),
        "summary_rejection_rate": _rate(rejected, shown + rejected),
        "qa_questions": len(qa),
        "qa_withheld_rate": _rate(sum(s["status"] == "withheld" for s in qa), len(qa)),
        "qa_policy_rate": _rate(sum(s["status"] == "policy" for s in qa), len(qa)),
        "qa_repaired_rate": _rate(sum(bool(s.get("repaired")) for s in qa), len(qa)),
        "reviews": len(reviews),
        "reviewed_sentences": len(sentences),
        "edit_reject_rate": _rate(changed, len(sentences)),
        "decisions": dict(sorted(_count(r["decision"] for r in reviews).items())),
        "outbox": dict(sorted(_count(r["status"] for r in outbox_rows).items())),
    }
    m["alerts"] = alerts(m)
    return m


def _count(items) -> dict:
    c: dict = defaultdict(int)
    for i in items:
        c[i] += 1
    return dict(c)


def alerts(m: dict) -> list[str]:
    t, out = config.MONITOR, []

    def over(key, limit, label):
        if m[key] is not None and m[key] > t[limit]:
            out.append(f"{label} {m[key]:.0%} is above {t[limit]:.0%}")

    over("extraction_review_rate", "extraction_review_rate_max", "Extractions needing review")
    over("summary_rejection_rate", "summary_rejection_rate_max", "Summary sentences rejected by the verifier")
    over("qa_withheld_rate", "qa_withheld_rate_max", "Q&A answers withheld")
    over("edit_reject_rate", "edit_reject_rate_max", "Underwriter edit/reject rate")
    if (m["edit_reject_rate"] is not None and m["reviewed_sentences"] >= 50
            and m["edit_reject_rate"] < t["edit_reject_rate_min"]):
        out.append(f"Underwriter edit/reject rate {m['edit_reject_rate']:.1%} is very low: "
                   "check reviews are not being rubber-stamped")
    if m["cases_over_cost_alert"]:
        out.append(f"{m['cases_over_cost_alert']} case(s) cost more than ${config.COST_ALERT_PER_CASE_USD:.2f}")
    dead = m["outbox"].get("dead", 0)
    if dead > t["outbox_dead_max"]:
        out.append(f"{dead} outbox message(s) dead: delivery to origination needs a person")
    return out


def per_run(traces: list[dict], client: str | None = "claude") -> list[dict]:
    """One row per pipeline run, oldest first (for the trend charts)."""
    rows = [t for t in traces if t["type"] == "trace" and t["kind"] == "pipeline"
            and (client is None or t.get("client") == client)]
    return sorted(({"time": r["time"], "case": r["case_id"], "cost_usd": r["cost_usd"],
                    "latency_s": round(r["latency_ms"] / 1000, 1), "status": r["status"],
                    "rejected_sentences": r.get("rejected_sentences", 0), "trace": r["trace_id"]}
                   for r in rows), key=lambda r: r["time"])


def per_step(traces: list[dict], client: str | None = "claude") -> list[dict]:
    """Average cost and time by pipeline step: where the money and the seconds go."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for s in traces:
        if s["type"] == "span" and (client is None or s.get("client") == client):
            groups["extract" if s["name"].startswith("extract ") else s["name"]].append(s)
    return sorted(({"step": k, "calls": len(v), "avg_cost_usd": round(mean(x["cost_usd"] for x in v), 5),
                    "total_cost_usd": round(sum(x["cost_usd"] for x in v), 4),
                    "avg_latency_s": round(mean(x["latency_ms"] for x in v) / 1000, 2)}
                   for k, v in groups.items()), key=lambda r: -r["total_cost_usd"])


def load_reviews(con) -> list[dict]:
    return [json.loads(r["record"]) for r in con.execute("SELECT record FROM reviews ORDER BY id")]

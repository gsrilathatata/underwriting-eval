"""Monitoring: cost, latency and quality signals across all cases (no personal data shown)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

import config  # noqa: E402
from uw import monitoring, outbox  # noqa: E402
from uw.trace import read_traces  # noqa: E402

st.set_page_config(page_title="Monitoring", layout="wide")
st.title("Monitoring")
st.caption("From traces, reviews and the outbox. Metadata only: no document values or answers.")

client = st.radio("Runs", ["claude", "fake", "all"], horizontal=True,
                  help="claude = real model runs; fake = test runs with no cost")
client = None if client == "all" else client

traces = read_traces(ROOT / "results" / "traces.jsonl")
con = outbox.connect()
reviews = monitoring.load_reviews(con)
m = monitoring.compute(traces, reviews, outbox.status(con), client)


def pct(v):
    return "–" if v is None else f"{v:.0%}"


def usd(v):
    return "–" if v is None else f"${v:.4f}"


st.subheader("Alerts")
if m["alerts"]:
    for a in m["alerts"]:
        st.warning(a, icon="⚠️")
else:
    st.success("No alerts.", icon="✅")

latest = ROOT / "results" / "interim" / "latest.json"
if latest.exists():
    import json
    im = json.loads(latest.read_text(encoding="utf-8"))
    st.subheader("Latest interim evaluation (production sample)")
    c = st.columns(4)
    c[0].metric("Judged supported", pct(im["supported_rate"]),
                help=f"Gate {config.INTERIM['supported_rate_min']:.0%}; judge {im['judge']}, rubric {im['rubric']}")
    c[1].metric("Cases sampled", f"{im['sampled_runs']} of {im['population_runs']}")
    c[2].metric("Promotion candidates", im["promotion_candidates"])
    c[3].metric("Run", im["time"][:16].replace("T", " "))
    for a in im["alerts"]:
        st.warning(a, icon="⚠️")

st.subheader("Cost and speed")
c = st.columns(5)
c[0].metric("Cases", m["cases"])
c[1].metric("Avg cost / case", usd(m["cost_avg_usd"]))
c[2].metric("p95 cost / case", usd(m["cost_p95_usd"]))
c[3].metric("Total cost", usd(m["cost_total_usd"]))
c[4].metric("Avg time / case", "–" if m["latency_avg_s"] is None else f"{m['latency_avg_s']} s")

st.subheader("Quality signals (no labels needed)")
t = config.MONITOR
c = st.columns(4)
c[0].metric("Extractions needing review", pct(m["extraction_review_rate"]),
            help=f"Alert above {t['extraction_review_rate_max']:.0%}")
c[1].metric("Summary sentences rejected", pct(m["summary_rejection_rate"]),
            help=f"Alert above {t['summary_rejection_rate_max']:.0%}")
c[2].metric("Q&A withheld", pct(m["qa_withheld_rate"]),
            help=f"{m['qa_questions']} question(s); alert above {t['qa_withheld_rate_max']:.0%}")
c[3].metric("Underwriter edit/reject", pct(m["edit_reject_rate"]),
            help=f"{m['reviewed_sentences']} sentence(s) reviewed; alert above {t['edit_reject_rate_max']:.0%}")

c = st.columns(3)
c[0].metric("Reviews saved", m["reviews"])
c[1].markdown("**Decisions (by underwriters)**  \n" + (", ".join(f"{k}: {v}" for k, v in m["decisions"].items()) or "–"))
c[2].markdown("**Outbox**  \n" + (", ".join(f"{k}: {v}" for k, v in m["outbox"].items()) or "–"))

runs = monitoring.per_run(traces, client)
if runs:
    st.subheader("Cost per case, by run")
    st.line_chart(runs, x="time", y="cost_usd", y_label="USD per case", x_label="")
    st.subheader("Where the cost goes, by step")
    st.dataframe(monitoring.per_step(traces, client), hide_index=True, width="stretch")
    st.subheader("Runs")
    st.dataframe(list(reversed(runs)), hide_index=True, width="stretch")
else:
    st.info("No pipeline runs for this filter yet.")

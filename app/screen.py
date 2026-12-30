"""Underwriter screen.

Run from the project folder:
    py -m streamlit run app/screen.py

Reads a finished pipeline run (results/..._pipeline_<case>), shows the cited summary, the
checks, what needs a person, the extracted values next to the page images, and a Q&A box.
The underwriter accepts/edits/rejects each summary sentence and records THEIR decision.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # so "uw" and "config" import when Streamlit runs this file

import streamlit as st                  # noqa: E402

from uw.review import DECISIONS, GOOD, list_runs, load_run, save_review  # noqa: E402

RESULTS = ROOT / "results"
STATUS_MARK = {**{s: "OK" for s in GOOD}, "mismatch": "CHECK", "fail": "CHECK",
               "not_verified": "NOT VERIFIED", "flag": "CHECK"}

st.set_page_config(page_title="Underwriter review", layout="wide")

# ------------------------------------------------------------------ pick a run
runs = list_runs(RESULTS)
st.sidebar.title("Underwriter review")
if not runs:
    st.info("No pipeline runs found. Run:  py -m uw.pipeline --case-dir <case folder> --client claude")
    st.stop()
run_dir = st.sidebar.selectbox("Case run", runs, format_func=lambda p: p.name)
reviewer = st.sidebar.text_input("Underwriter name")
st.sidebar.caption("The assistant prepares evidence only. Lending decisions are made by the underwriter.")

run = load_run(run_dir)
ev = run["evidence"]


def sources(ids):
    with st.expander("Sources: " + ", ".join(ids)):
        for i in ids:
            st.markdown(f"**[{i}]** {ev.get(i, '(not in evidence list)')}")


st.title(f"Case {run['case_id']}")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Documents", len(run["docs"]))
c2.metric("Checks OK", sum(c["status"] in GOOD for c in run["checks"]))
c3.metric("Checks to look at", sum(c["status"] not in GOOD for c in run["checks"]))
c4.metric("Needs a person", len(run["needs_person"]))
if run["reviews"]:
    st.caption(f"Already reviewed {len(run['reviews'])} time(s). Saving again adds a new version.")

tab_sum, tab_checks, tab_docs, tab_qa = st.tabs(["Summary and decision", "Checks", "Documents", "Ask"])

# ------------------------------------------------------------------ summary + decision
with tab_sum:
    st.subheader("Summary")
    st.caption("Every sentence cites evidence. Accept, edit or reject each one.")
    actions = []
    for i, s in enumerate(run["shown"], 1):
        st.markdown(f"**{i}.** {s['text']}")
        sources(s["citations"])
        a = st.radio("Action", ["accept", "edit", "reject"], key=f"act{i}", horizontal=True,
                     index=None, label_visibility="collapsed")   # no default: each one is a choice
        edited = st.text_area("Edited sentence", s["text"], key=f"edit{i}") if a == "edit" else None
        actions.append({"action": a, "edited_text": edited})
        st.divider()
    if run["rejected"]:
        with st.expander(f"Withheld by the verifier ({len(run['rejected'])})"):
            for s in run["rejected"]:
                st.markdown(f"- {s['text']}  \n  *Reason: {s['reason']}*")

    st.subheader("Underwriter decision")
    decision = st.radio("Decision", DECISIONS, index=None, horizontal=True,
                        format_func={"approve": "Approve", "decline": "Decline",
                                     "refer": "Refer (need more information)"}.get)
    reason = st.text_area("Reason")
    if st.button("Save review", type="primary"):
        try:
            path, msg_id = save_review(run_dir, reviewer=reviewer, actions=actions,
                                       decision=decision or "", reason=reason, sentences=run["shown"],
                                       case_id=run["case_id"])
            st.success(f"Saved {path.name}. Queued for the origination system (message {msg_id[:8]}).")
        except ValueError as e:
            for msg in str(e).split("; "):
                st.error(msg)

    from uw import outbox
    sent = outbox.status(outbox.connect(), run["case_id"])
    if sent:
        st.subheader("Sent to origination")
        st.dataframe([{"Message": r["msg_id"][:8], "Status": r["status"], "Attempts": r["attempts"],
                       "Last error": r["last_error"] or "", "Queued": r["created_at"],
                       "Sent": r["sent_at"] or ""} for r in sent], hide_index=True, width="stretch")
        st.caption("Delivered by:  py -m uw.outbox --send")

# ------------------------------------------------------------------ checks
with tab_checks:
    st.subheader("Checks (run in code, not by the model)")
    st.dataframe([{"ID": c["id"], "Check": c["check"], "Result": STATUS_MARK.get(c["status"], c["status"]),
                   "Status": c["status"], "Detail": c["detail"]} for c in run["checks"]],
                 hide_index=True, width="stretch")
    st.subheader("Needs a person")
    if run["needs_person"]:
        for item in run["needs_person"]:
            st.warning(item)
    else:
        st.success("Nothing flagged.")

# ------------------------------------------------------------------ documents
with tab_docs:
    doc = st.selectbox("Document", run["docs"], format_func=lambda d: f"{d['doc_id']} {d['doc_type']}")
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Extracted values")
        rows = [{"Field": k, "Value": f.get("value"), "As printed": f.get("raw") or "",
                 "Page": f.get("page"), "Confidence": f.get("confidence")}
                for k, f in (doc.get("fields") or {}).items() if f]
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch")
        if doc.get("salary_credits"):
            st.markdown("**Salary credits**")
            st.dataframe([{"Date": c["date"], "As printed": c.get("raw_date") or "", "Amount": c["amount"],
                           "Description": c["description"], "Page": c["page"],
                           "Confidence": c.get("confidence")} for c in doc["salary_credits"]],
                         hide_index=True, width="stretch")
    with right:
        st.subheader("Pages")
        images = run["page_images"].get(doc["doc_id"], [])
        if not images:
            st.info("Page images not found (case folder moved or not available).")
        for p in images:
            st.image(str(p), caption=p.name, width="stretch")

# ------------------------------------------------------------------ Q&A
with tab_qa:
    st.subheader("Ask about this case")
    st.caption("Answers cite evidence and are checked before they are shown. "
               "Decision questions are answered by policy, not by the model.")
    key = f"qa::{run_dir.name}"
    if key not in st.session_state:
        st.session_state[key] = {"history": [], "tools": None}
    state = st.session_state[key]
    question = st.text_input("Question", key=f"q::{run_dir.name}")
    if st.button("Ask") and question.strip():
        from uw.qa import CaseTools, ask
        if state["tools"] is None:
            state["tools"] = CaseTools(run_dir)
        client = None
        if os.environ.get("ANTHROPIC_API_KEY"):
            from uw.model_client import make_anthropic_client
            client = make_anthropic_client()
        from uw.qa import is_decision_question
        if client is None and not is_decision_question(question):
            st.error("Set ANTHROPIC_API_KEY (and ANTHROPIC_WORKSPACE_ID) in this terminal, then restart.")
        else:
            with st.spinner("Working..."):
                state["history"].insert(0, (question, ask(client, state["tools"], question)))
    for q, rec in state["history"]:
        st.markdown(f"**Q: {q}**")
        if rec["status"] == "withheld":
            st.warning(rec["answer"])
            st.caption("Why withheld: " + "; ".join(rec["check_errors"]))
        else:
            st.markdown(rec["answer"])
            from uw.qa import cited_ids
            ids = sorted(set(cited_ids(rec["answer"])))
            if ids:
                with st.expander("Sources: " + ", ".join(ids)):
                    for i in ids:
                        st.markdown(f"**[{i}]** {state['tools'].citable.get(i, '')[:400]}")
        tokens = rec["tokens"]["input"] + rec["tokens"]["output"]
        st.caption(f"{rec['status']}; {rec['tool_steps']} tool step(s); {tokens:,} tokens; "
                   f"${rec.get('cost_usd', 0):.4f}")
        st.divider()

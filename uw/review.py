"""Underwriter review: everything the screen needs, with no UI code (so it can be tested).

    load_run(run_dir)      -> one view of a finished pipeline run
    list_runs(results)     -> pipeline runs, newest first
    save_review(...)       -> review + outbox message in one DB transaction, plus review_<n>.json copy

The assistant never makes the lending decision. The screen records the UNDERWRITER's
decision and their reason, next to what they accepted, edited or rejected in the summary.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import config

GOOD = {"pass", "consistent", "match"}
SENTENCE_ACTIONS = ("accept", "edit", "reject")
DECISIONS = ("approve", "decline", "refer")   # refer = needs more information


def list_runs(results_dir: Path) -> list[Path]:
    runs = [p for p in results_dir.glob("*_pipeline_*")
            if (p / "summary.json").exists() and (p / "evidence.json").exists()]
    return sorted(runs, key=lambda p: p.name, reverse=True)


def _check(cid: str, text: str) -> dict:
    """'C4 check net_vs_credit:D1 payslip ...: CONSISTENT. net ...' -> parts."""
    body = text.split(" check ", 1)[-1]
    m = re.match(r"(?P<name>.+?): (?P<status>[A-Z_]+)\. ?(?P<detail>.*)", body, re.S)
    if not m:
        return {"id": cid, "check": body, "status": "unknown", "detail": ""}
    return {"id": cid, "check": m["name"], "status": m["status"].lower(), "detail": m["detail"]}


def _page_images(case_dir: Path | None) -> dict[str, list[Path]]:
    """doc_id -> page image paths, from the case folder (intake.json or labels.json)."""
    if not case_dir or not case_dir.exists():
        return {}
    from uw.pipeline import load_case
    try:
        docs, _, _ = load_case(case_dir)
    except SystemExit:
        return {}
    return {d["doc_id"]: [p for p in d["pages"] if p.exists()] for d in docs}


def needs_a_person(checks: list[dict], docs: list[dict]) -> list[str]:
    items = [f"{c['id']} {c['check']}: {c['status'].upper()}. {c['detail']}"
             for c in checks if c["status"] not in GOOD]
    for d in docs:
        for p, ok in d.get("page_legible", {}).items():
            if not ok:
                items.append(f"{d['doc_id']} page {p} could not be read")
        for name, f in (d.get("fields") or {}).items():
            if f is None:
                continue
            if f.get("value") in (None, ""):
                items.append(f"{d['doc_id']}.{name} missing")
            elif f.get("confidence", 1.0) < config.LOW_CONFIDENCE_THRESHOLD:
                items.append(f"{d['doc_id']}.{name} low confidence ({f['confidence']:.2f}): {f['value']}")
            if f.get("ambiguous"):
                items.append(f"{d['doc_id']}.{name} date is ambiguous as printed: {f.get('raw')}")
        for c in d.get("salary_credits") or []:
            if c.get("confidence", 1.0) < config.LOW_CONFIDENCE_THRESHOLD:
                items.append(f"{d['doc_id']} credit {c['date']} low confidence ({c['confidence']:.2f})")
        items += [f"{d['doc_id']} note: {n}" for n in d.get("notes") or []]
    return items


def load_run(run_dir: Path) -> dict:
    read = lambda name: json.loads((run_dir / name).read_text(encoding="utf-8"))
    meta = read("run.json") if (run_dir / "run.json").exists() else {}
    case_dir = Path(meta["case_dir"]) if meta.get("case_dir") else None
    evidence = read("evidence.json")
    docs = read("extracted.json")
    summary = read("summary.json")
    checks = [_check(k, v) for k, v in evidence.items() if re.fullmatch(r"C\d+", k)]
    return {
        "run_dir": run_dir, "case_id": meta.get("case_id", run_dir.name), "case_dir": case_dir,
        "evidence": evidence, "docs": docs, "checks": checks,
        "shown": summary.get("shown", []), "rejected": summary.get("rejected", []),
        "needs_person": needs_a_person(checks, docs),
        "page_images": _page_images(case_dir),
        "reviews": sorted(run_dir.glob("review_*.json")),
    }


def validate_review(reviewer: str, actions: list[dict], decision: str, reason: str,
                    n_sentences: int) -> list[str]:
    errors = []
    if not reviewer.strip():
        errors.append("Enter the underwriter's name.")
    if len(actions) != n_sentences:
        errors.append("Every summary sentence needs accept, edit or reject.")
    for i, a in enumerate(actions, 1):
        if a.get("action") not in SENTENCE_ACTIONS:
            errors.append(f"Sentence {i}: choose accept, edit or reject.")
        elif a["action"] == "edit" and not (a.get("edited_text") or "").strip():
            errors.append(f"Sentence {i}: the edited text is empty.")
    if decision not in DECISIONS:
        errors.append("Choose the decision: approve, decline or refer.")
    if not reason.strip():
        errors.append("Give the reason for the decision.")
    return errors


def save_review(run_dir: Path, *, reviewer: str, actions: list[dict], decision: str, reason: str,
                sentences: list[dict], case_id: str | None = None, con=None) -> tuple[Path, str]:
    """Save the review AND queue it for the origination system in one transaction (outbox).
    Returns (readable JSON copy, outbox message id). The database is the record of truth."""
    from uw import outbox
    errors = validate_review(reviewer, actions, decision, reason, len(sentences))
    if errors:
        raise ValueError("; ".join(errors))
    con = con or outbox.connect()
    n = outbox.next_version(con, run_dir)
    record = {
        "version": n,
        "time": datetime.now().isoformat(timespec="seconds"),
        "reviewer": reviewer.strip(),
        "decision": decision,          # the underwriter's decision, not the assistant's
        "reason": reason.strip(),
        "summary_review": [
            {"original": s["text"], "citations": s.get("citations", []), "action": a["action"],
             **({"edited_text": a["edited_text"].strip()} if a["action"] == "edit" else {})}
            for s, a in zip(sentences, actions)],
    }
    msg_id = outbox.record_review(con, run_dir, case_id or run_dir.name, record)
    path = run_dir / f"review_{n}.json"                 # readable copy for people
    path.write_text(json.dumps({**record, "outbox_msg_id": msg_id}, indent=2), encoding="utf-8")
    return path, msg_id

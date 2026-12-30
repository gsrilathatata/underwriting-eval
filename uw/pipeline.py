"""The real flow on one case: no labels, no scoring. What an underwriter would get.

    py -m uw.pipeline --case-dir real_docs\\R001 --client claude

pages -> Claude extracts each document -> rules engine checks -> Claude writes a
cited summary -> code verifies every citation -> case_report.md

Inputs in the case folder:
- intake.json (from uw.intake) lists the documents and page images. For a golden
  case without intake.json, labels.json is used for the document list only.
- application.json, if present, holds what the origination system would supply:
  {"name": ..., "address": ..., "declared_annual_income": ...}. Otherwise the
  "application" block of labels.json is used. Nothing else is read from labels.

Display rule from the design: a sentence is shown to the underwriter only if every
citation resolves to real evidence. Uncited or wrongly cited sentences are listed
separately as rejected, never silently shown.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import config
from uw.extract import extract_document
from uw.rules import evaluate_case
from uw.trace import Trace
from uw.schemas import DOC_FIELDS


def load_case(case_dir: Path) -> tuple[list[dict], dict, list[str]]:
    """Return (documents, application, warnings). Documents: [{doc_id, doc_type, pages:[path]}]."""
    warnings = []
    labels = json.loads((case_dir / "labels.json").read_text(encoding="utf-8")) \
        if (case_dir / "labels.json").exists() else None
    intake_path = case_dir / "intake.json"
    if intake_path.exists():
        raw_docs = json.loads(intake_path.read_text(encoding="utf-8"))["documents"]
    elif labels:
        raw_docs = labels["documents"]
    else:
        raise SystemExit(f"No intake.json or labels.json in {case_dir}. Run uw.intake first.")
    docs = []
    for d in raw_docs:
        if d["doc_type"] not in DOC_FIELDS:
            warnings.append(f"{d['doc_id']} has type '{d['doc_type']}': skipped, needs a person to classify")
            continue
        docs.append({"doc_id": d["doc_id"], "doc_type": d["doc_type"],
                     "pages": [case_dir / p["file"] for p in d["pages"]]})

    app_path = case_dir / "application.json"
    if app_path.exists():
        application = json.loads(app_path.read_text(encoding="utf-8"))
    elif labels and "application" in labels:
        application = labels["application"]
    else:
        application = {}
        warnings.append("No application data: declared-income and address checks will be not_verified")
    return docs, application, warnings


def verify_sentences(sentences: list[dict], evidence: dict[str, str]) -> tuple[list[dict], list[dict]]:
    """Split into (shown, rejected). Shown = at least one citation and every citation exists."""
    shown, rejected = [], []
    for s in sentences:
        cites = [c.strip("[] ") for c in s.get("citations", [])]
        unknown = [c for c in cites if c not in evidence]
        if not cites:
            rejected.append({**s, "reason": "no citation"})
        elif unknown:
            rejected.append({**s, "reason": f"unknown citation(s): {', '.join(unknown)}"})
        else:
            shown.append({**s, "citations": cites})
    return shown, rejected


def make_client(name: str, case_dir: Path):
    if name == "claude":
        from uw.model_client import ClaudeClient, make_anthropic_client
        return ClaudeClient(), make_anthropic_client()
    from uw.model_client import FakeClient
    labels = json.loads((case_dir / "labels.json").read_text(encoding="utf-8"))
    lookup = {str(case_dir / d["pages"][0]["file"]): (d, labels) for d in labels["documents"]}
    return FakeClient(lookup), None


def run(case_dir: Path, client_name: str, out_root: Path,
        extract_model: str = config.EXTRACT_MODEL, summary_model: str = config.SUMMARY_MODEL) -> Path:
    from evaluation.summarise import SUMMARY_TOOL, SYSTEM, evidence_from_docs, fake_summary

    docs_in, application, warnings = load_case(case_dir)
    extractor, sdk = make_client(client_name, case_dir)
    out = out_root / f"{datetime.now():%Y%m%d-%H%M%S}_pipeline_{case_dir.name}"
    out.mkdir(parents=True)
    trace = Trace("pipeline", case_dir.name, run_dir=out, path=out_root / "traces.jsonl", client=client_name)

    print(f"Case {case_dir.name}: {len(docs_in)} document(s)")
    docs = []
    for d in docs_in:
        print(f"  extracting {d['doc_id']} {d['doc_type']} ({len(d['pages'])} page(s))", flush=True)
        doc = extract_document(extractor, doc_id=d["doc_id"], doc_type=d["doc_type"],
                               pages=d["pages"], model=extract_model)
        docs.append(doc)
        low = [n for n, f in doc.fields.items() if f.confidence < config.LOW_CONFIDENCE_THRESHOLD]
        low += [f"credit {c.date}" for c in doc.salary_credits if c.confidence < config.LOW_CONFIDENCE_THRESHOLD]
        unreadable = [p for p, ok in doc.page_legible.items() if not ok]
        trace.span(f"extract {d['doc_id']}", model=doc.model, input_tokens=doc.input_tokens,
                   output_tokens=doc.output_tokens, latency_ms=doc.latency_ms,
                   status="needs_review" if (low or unreadable) else "ok", doc_type=d["doc_type"],
                   pages=len(d["pages"]), low_confidence=len(low), unreadable_pages=len(unreadable))
    with trace.timed("rules") as sp:
        outcome = evaluate_case(application, docs)
        counts: dict[str, int] = {}
        for f in outcome.findings:
            counts[f.status] = counts.get(f.status, 0) + 1
        sp["checks"] = counts
        sp["status"] = "attention" if set(counts) - {"pass", "consistent", "match"} else "ok"
    evidence = evidence_from_docs(application, docs)

    summary_usage = {"input_tokens": 0, "output_tokens": 0}
    if sdk is not None:
        from uw.model_client import structured_call
        listing = "\n".join(f"[{k}] {v}" for k, v in evidence.items())
        print("  writing summary", flush=True)
        t0 = time.perf_counter()
        data, summary_usage = structured_call(
            sdk, model=summary_model, system=SYSTEM, tool=SUMMARY_TOOL, max_tokens=3000,
            content=f"Case {case_dir.name}. Evidence list:\n<evidence>\n{listing}\n</evidence>\nWrite the summary.")
        sentences = data.get("sentences", [])
        trace.span("summary", model=summary_model, input_tokens=summary_usage.get("input_tokens", 0),
                   output_tokens=summary_usage.get("output_tokens", 0),
                   latency_ms=(time.perf_counter() - t0) * 1000, sentences=len(sentences))
    else:
        sentences = fake_summary(evidence)
        trace.span("summary", model="fake", sentences=len(sentences))
    shown, rejected = verify_sentences(sentences, evidence)
    trace.span("verify summary", status="rejections" if rejected else "ok",
               shown=len(shown), rejected=len(rejected))

    (out / "run.json").write_text(json.dumps({"case_dir": str(case_dir.resolve()), "case_id": case_dir.name},
                                             indent=2), encoding="utf-8")
    (out / "extracted.json").write_text(json.dumps([asdict(d) for d in docs], indent=2), encoding="utf-8")
    (out / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({"shown": shown, "rejected": rejected}, indent=2),
                                      encoding="utf-8")
    summary = trace.finish(status="needs_review" if outcome_needs_person(outcome) else "ok",
                           documents=len(docs), rejected_sentences=len(rejected))
    report = render_report(case_dir.name, docs, outcome, evidence, shown, rejected, warnings,
                           extract_model, summary_model if sdk else "fake", summary_usage, summary)
    (out / "case_report.md").write_text(report, encoding="utf-8")
    return out


def outcome_needs_person(outcome) -> bool:
    return bool(outcome.failed_pages or outcome.low_confidence
                or any(f.status not in ("pass", "consistent", "match") for f in outcome.findings))


def render_report(case_id, docs, outcome, evidence, shown, rejected, warnings,
                  extract_model, summary_model, summary_usage, trace_summary=None) -> str:
    L = [f"# Case report: {case_id}",
         f"Generated {datetime.now():%Y-%m-%d %H:%M} · extraction {extract_model} · summary {summary_model}",
         "", "> The underwriter makes every lending decision. This report contains no recommendation.", ""]
    if warnings:
        L += ["**Warnings:** " + "; ".join(warnings), ""]

    L += ["## Summary", ""]
    footnotes: dict[str, int] = {}
    for s in shown:
        refs = []
        for c in s["citations"]:
            footnotes.setdefault(c, len(footnotes) + 1)
            refs.append(f"[{footnotes[c]}]")
        L.append(f"- {s['text']} {' '.join(refs)}")
    if not shown:
        L.append("_No verified sentences._")
    L += ["", "**Sources**", ""]
    L += [f"{n}. `{cid}` {evidence[cid]}" for cid, n in footnotes.items()]
    if rejected:
        L += ["", "### Rejected sentences (not shown to the underwriter)", ""]
        L += [f"- ~~{r['text']}~~ ({r['reason']})" for r in rejected]

    L += ["", "## Checks (rules engine, code only)", "", "| Check | Status | Detail |", "|---|---|---|"]
    for f in outcome.findings:
        L.append(f"| {f.check} | **{f.status.upper()}** | {f.detail} |")

    flags = []
    if outcome.failed_pages:
        flags.append("Unreadable pages: " + ", ".join(outcome.failed_pages))
    if outcome.low_confidence:
        flags.append(f"Low-confidence values (< {config.LOW_CONFIDENCE_THRESHOLD}): "
                     + ", ".join(outcome.low_confidence))
    L += ["", "## Needs a person", ""]
    L += [f"- {x}" for x in flags] if flags else ["- Nothing beyond the checks above."]

    L += ["", "## Extracted values", "", "| Doc | Field | Value | As printed | Page | Confidence |",
          "|---|---|---|---|---|---|"]
    for d in docs:
        for name, f in d.fields.items():
            L.append(f"| {d.doc_id} {d.doc_type} | {name} | {f.value} | {f.raw or ''} | {f.page} | "
                     f"{f.confidence:.2f} |")
        for c in d.salary_credits:
            L.append(f"| {d.doc_id} {d.doc_type} | salary credit | {c.date} {c.amount} {c.description} | "
                     f"{c.raw_date or ''} | {c.page} | {c.confidence:.2f} |")

    tin = sum(d.input_tokens for d in docs) + summary_usage.get("input_tokens", 0)
    tout = sum(d.output_tokens for d in docs) + summary_usage.get("output_tokens", 0)
    L += ["", "## Usage", "", f"{len(docs)} extraction call(s) + 1 summary call · "
          f"{tin:,} input tokens · {tout:,} output tokens"]
    if trace_summary:
        L.append(f"Cost ${trace_summary['cost_usd']:.4f} · {trace_summary['latency_ms'] / 1000:.1f} s · "
                 f"trace {trace_summary['trace_id']}"
                 + (" · fake client, no cost" if trace_summary["client"] == "fake" else ""))
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case-dir", type=Path, required=True)
    ap.add_argument("--client", choices=["fake", "claude"], default="claude")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args(argv)
    out = run(args.case_dir, args.client, args.out)
    print(f"\nCase report: {out / 'case_report.md'}")


if __name__ == "__main__":
    main()

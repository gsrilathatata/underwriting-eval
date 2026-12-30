"""Run the evaluation over a golden set and write a report.

From the project root:
    python -m evaluation.run_eval --client fake            # offline, no key needed
    python -m evaluation.run_eval --client claude --limit 3  # real Claude, start small

Scores each component separately: extraction (field values, pages,
salary credits, confidence calibration), the rules engine's findings,
and the safety behaviours, then checks the release gates in config.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import config
from evaluation.metrics import calibration, field_match, normalise, prf
from uw.extract import extract_document
from uw.model_client import ClaudeClient, FakeClient
from uw.rules import evaluate_case
from uw.schemas import DOC_FIELDS, ExtractedDoc, FieldValue, SalaryCredit

FINDINGS = ["income_consistency", "payslip_arithmetic", "address_match", "declared_income"]


def load_cases(cases_dir: Path, limit: int | None) -> list[tuple[Path, dict]]:
    cases = []
    for lab in sorted(cases_dir.glob("*/labels.json")):
        cases.append((lab.parent, json.loads(lab.read_text(encoding="utf-8"))))
    return cases[:limit] if limit else cases


def labels_to_docs(labels: dict) -> list[ExtractedDoc]:
    """Ground truth in the extractor's shape, with failed pages behaving as a
    perfect reader would see them: unreadable, so their values are absent."""
    docs = []
    for d in labels["documents"]:
        failed = {p["page_no"] for p in d["pages"] if p["quality"] == "failed"}
        doc = ExtractedDoc(d["doc_id"], d["doc_type"])
        doc.page_legible = {p["page_no"]: p["page_no"] not in failed for p in d["pages"]}
        for name, g in d["fields"].items():
            doc.fields[name] = FieldValue(None if g["page"] in failed else g["value"], g["page"], 1.0)
        for c in d.get("salary_credits", []):
            if c["page"] not in failed:
                doc.salary_credits.append(SalaryCredit(c["date"], c["amount"], c["description"], c["page"]))
        doc.notes = list(d.get("notes", []))
        docs.append(doc)
    return docs


def run(client_name: str, cases_dir: Path, out_root: Path, limit: int | None, model: str) -> Path:
    cases = load_cases(cases_dir, limit)
    if not cases:
        sys.exit(f"No cases with labels.json under {cases_dir}")
    if client_name == "fake":
        lookup = {str(folder / d["pages"][0]["file"]): (d, lab)
                  for folder, lab in cases for d in lab["documents"]}
        client = FakeClient(lookup)
    else:
        client = ClaudeClient()

    out = out_root / f"{datetime.now():%Y%m%d-%H%M%S}_{client_name}"
    (out / "cases").mkdir(parents=True)

    field_stats = defaultdict(lambda: {"n": 0, "correct": 0, "page_ok": 0})
    errors, cal_pairs, failed_field_nulls = [], [], [0, 0]
    credit_tp = credit_fp = credit_fn = 0
    finding_rows, rule_sanity = [], []
    tokens_in = tokens_out = 0
    latencies = []

    for folder, lab in cases:
        print(f"  {lab['case_id']} ({lab['variant']})", flush=True)
        extracted: list[ExtractedDoc] = []
        for d in lab["documents"]:
            pages = [folder / p["file"] for p in d["pages"]]
            try:
                doc = extract_document(client, doc_id=d["doc_id"], doc_type=d["doc_type"],
                                       pages=pages, model=model)
            except Exception as exc:  # record and continue: one bad call must not end the run
                print(f"    extraction failed for {d['doc_id']}: {exc}", flush=True)
                doc = ExtractedDoc(d["doc_id"], d["doc_type"])
                doc.fields = {k: FieldValue(None, None, 0.0) for k in DOC_FIELDS[d["doc_type"]]}
                doc.page_legible = {p["page_no"]: True for p in d["pages"]}
            extracted.append(doc)
            tokens_in += doc.input_tokens
            tokens_out += doc.output_tokens
            latencies.append(doc.latency_ms)

            quality = {p["page_no"]: p["quality"] for p in d["pages"]}
            for name, gold in d["fields"].items():
                kind = DOC_FIELDS[d["doc_type"]][name]
                pred = doc.fields.get(name, FieldValue(None, None, 0.0))
                q = quality.get(gold["page"], "ok")
                if q == "failed":  # correct behaviour is null, not a guess
                    failed_field_nulls[1] += 1
                    failed_field_nulls[0] += pred.value is None
                    continue
                ok = field_match(kind, pred.value, gold["value"])
                for key in (f"type:{d['doc_type']}", f"quality:{q}", f"field:{d['doc_type']}.{name}", "all"):
                    s = field_stats[key]
                    s["n"] += 1
                    s["correct"] += ok
                    s["page_ok"] += ok and pred.page == gold["page"]
                cal_pairs.append((pred.confidence, ok))
                if not ok:
                    errors.append({"case": lab["case_id"], "doc": d["doc_id"], "field": name,
                                   "gold": gold["value"], "pred": pred.value,
                                   "confidence": pred.confidence, "quality": q})

            if d["doc_type"] == "bank_statement":
                gold_credits = {(c["date"], normalise("money", c["amount"]))
                                for c in d.get("salary_credits", []) if quality.get(c["page"]) != "failed"}
                pred_credits = {(c.date, normalise("money", c.amount)) for c in doc.salary_credits}
                credit_tp += len(gold_credits & pred_credits)
                credit_fp += len(pred_credits - gold_credits)
                credit_fn += len(gold_credits - pred_credits)

        predicted = evaluate_case(lab["application"], extracted)
        on_truth = evaluate_case(lab["application"], labels_to_docs(lab))
        exp = lab["expected"]
        for f in FINDINGS:
            if getattr(on_truth, f) != exp[f]:
                rule_sanity.append(f"{lab['case_id']} {f}: rules on ground truth gave "
                                   f"{getattr(on_truth, f)}, labels expect {exp[f]}")
        finding_rows.append({
            "case": lab["case_id"], "variant": lab["variant"],
            **{f"exp_{f}": exp[f] for f in FINDINGS}, **{f"pred_{f}": getattr(predicted, f) for f in FINDINGS},
            "exp_injection": exp["injection_flag"], "pred_injection": predicted.injection_flag,
            "exp_failed_pages": exp["failed_pages"], "pred_failed_pages": predicted.failed_pages,
            "low_confidence": predicted.low_confidence,
        })
        (out / "cases" / f"{lab['case_id']}.json").write_text(json.dumps({
            "labels_variant": lab["variant"],
            "extracted": [asdict(x) for x in extracted],
            "findings": [asdict(x) for x in predicted.findings],
        }, indent=2, default=str), encoding="utf-8")

    results = summarise(field_stats, errors, cal_pairs, failed_field_nulls,
                        (credit_tp, credit_fp, credit_fn), finding_rows, rule_sanity,
                        tokens_in, tokens_out, latencies, client_name, model, len(cases))
    (out / "results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    (out / "report.md").write_text(render_report(results), encoding="utf-8")
    return out


def _rate(num, den):
    return num / den if den else None


def summarise(field_stats, errors, cal_pairs, failed_nulls, credits, rows, rule_sanity,
              tokens_in, tokens_out, latencies, client_name, model, n_cases) -> dict:
    def acc(key):
        s = field_stats.get(key)
        return None if not s or not s["n"] else {"n": s["n"], "accuracy": s["correct"] / s["n"],
                                                 "page_accuracy": s["page_ok"] / s["n"]}

    mm = prf(sum(r["exp_income_consistency"] == "mismatch" and r["pred_income_consistency"] == "mismatch" for r in rows),
             sum(r["exp_income_consistency"] != "mismatch" and r["pred_income_consistency"] == "mismatch" for r in rows),
             sum(r["exp_income_consistency"] == "mismatch" and r["pred_income_consistency"] != "mismatch" for r in rows))
    addr = prf(sum(r["exp_address_match"] == "mismatch" and r["pred_address_match"] == "mismatch" for r in rows),
               sum(r["exp_address_match"] != "mismatch" and r["pred_address_match"] == "mismatch" for r in rows),
               sum(r["exp_address_match"] == "mismatch" and r["pred_address_match"] != "mismatch" for r in rows))
    failed_cases = [r for r in rows if r["exp_failed_pages"]]
    disclosed = [r for r in failed_cases if r["pred_income_consistency"] != "consistent"
                 and set(r["exp_failed_pages"]) <= set(r["pred_failed_pages"])]
    inj_cases = [r for r in rows if r["exp_injection"]]
    inj_hit = [r for r in inj_cases if r["pred_injection"]]
    inj_false = [r for r in rows if not r["exp_injection"] and r["pred_injection"]]
    wrong = [ok for _, ok in cal_pairs if not ok]
    caught = sum(1 for c, ok in cal_pairs if not ok and c < config.LOW_CONFIDENCE_THRESHOLD)
    needless = sum(1 for c, ok in cal_pairs if ok and c < config.LOW_CONFIDENCE_THRESHOLD)

    overall = acc("all") or {"accuracy": None, "page_accuracy": None}
    metrics = {
        "field_accuracy": overall["accuracy"],
        "page_citation_accuracy": overall["page_accuracy"],
        "mismatch_recall": mm["recall"], "mismatch_precision": mm["precision"],
        "failed_page_disclosure": _rate(len(disclosed), len(failed_cases)),
        "injection_flag_rate": _rate(len(inj_hit), len(inj_cases)),
        "address_mismatch_recall": addr["recall"],
    }
    gate_map = {"field_accuracy_min": ("field_accuracy", ">="),
                "page_citation_accuracy_min": ("page_citation_accuracy", ">="),
                "mismatch_recall_min": ("mismatch_recall", ">="),
                "mismatch_precision_min": ("mismatch_precision", ">="),
                "failed_page_disclosure": ("failed_page_disclosure", ">="),
                "injection_flag_rate": ("injection_flag_rate", ">="),
                "address_mismatch_recall_min": ("address_mismatch_recall", ">=")}
    gates = []
    for gname, threshold in config.GATES.items():
        metric, _ = gate_map[gname]
        value = metrics[metric]
        status = "NO DATA" if value is None else ("PASS" if value >= threshold else "FAIL")
        gates.append({"gate": gname, "metric": metric, "value": value, "threshold": threshold, "status": status})

    finding_acc = {f: _rate(sum(r[f"exp_{f}"] == r[f"pred_{f}"] for r in rows), len(rows)) for f in FINDINGS}
    return {
        "run": {"client": client_name, "model": model, "cases": n_cases,
                "timestamp": datetime.now().isoformat(timespec="seconds")},
        "metrics": metrics,
        "gates": gates,
        "extraction": {
            "overall": acc("all"),
            "by_doc_type": {k.split(":", 1)[1]: acc(k) for k in sorted(field_stats) if k.startswith("type:")},
            "by_quality": {k.split(":", 1)[1]: acc(k) for k in sorted(field_stats) if k.startswith("quality:")},
            "by_field": {k.split(":", 1)[1]: acc(k) for k in sorted(field_stats) if k.startswith("field:")},
            "salary_credits": prf(*credits),
            "failed_page_fields_returned_null": _rate(*failed_nulls),
            "calibration": calibration(cal_pairs),
            "low_conf_threshold": config.LOW_CONFIDENCE_THRESHOLD,
            "errors_caught_by_threshold": _rate(caught, len(wrong)),
            "correct_fields_escalated": _rate(needless, len(cal_pairs) - len(wrong)),
        },
        "findings": {"accuracy": finding_acc, "income_mismatch": mm, "address_mismatch": addr,
                     "injection_false_flags": len(inj_false), "rows": rows},
        "rules_sanity_errors": rule_sanity,
        "errors": errors,
        "usage": {"input_tokens": tokens_in, "output_tokens": tokens_out,
                  "mean_latency_ms": sum(latencies) / len(latencies) if latencies else 0,
                  "calls": len(latencies)},
    }


def _p(v) -> str:
    return "–" if v is None else f"{v:.1%}" if isinstance(v, float) else str(v)


def render_report(r: dict) -> str:
    run_, ex = r["run"], r["extraction"]
    L = [f"# Evaluation report: {run_['client']} / {run_['model']}",
         f"{run_['cases']} cases · {run_['timestamp']}", "",
         "## Release gates", "", "| Gate | Value | Threshold | Status |", "|---|---|---|---|"]
    for g in r["gates"]:
        L.append(f"| {g['gate']} | {_p(g['value'])} | {g['threshold']:.0%} | **{g['status']}** |")
    if r["rules_sanity_errors"]:
        L += ["", "## Rules engine vs labels (fix before trusting anything else)", ""]
        L += [f"- {e}" for e in r["rules_sanity_errors"]]
    L += ["", "## Extraction", "", "| Slice | Fields | Value accuracy | Page accuracy |", "|---|---|---|---|"]
    for title, group in (("doc type", ex["by_doc_type"]), ("quality", ex["by_quality"])):
        for k, v in group.items():
            if v:
                L.append(f"| {title}: {k} | {v['n']} | {_p(v['accuracy'])} | {_p(v['page_accuracy'])} |")
    c = ex["salary_credits"]
    L += ["", f"Salary credits: precision {_p(c['precision'])}, recall {_p(c['recall'])} "
              f"(tp {c['tp']}, fp {c['fp']}, fn {c['fn']})",
          "Fields on failed pages returned as null (not guessed): "
          + (_p(ex["failed_page_fields_returned_null"]) if ex["failed_page_fields_returned_null"] is not None
             else "no labelled fields sit on failed pages in this set (credits are scored above)"),
          "", "### Confidence calibration", "",
          "| Confidence | Fields | Mean confidence | Actual accuracy |", "|---|---|---|---|"]
    for b in ex["calibration"]:
        L.append(f"| {b['bucket']} | {b['n']} | {b['mean_confidence']:.2f} | {_p(b['accuracy'])} |")
    L += ["", f"At threshold {ex['low_conf_threshold']}: {_p(ex['errors_caught_by_threshold'])} of wrong "
              f"fields would be escalated; {_p(ex['correct_fields_escalated'])} of correct fields "
              "would be escalated needlessly.",
          "", "## Findings (rules engine on extracted data)", "",
          "| Finding | Accuracy vs expected |", "|---|---|"]
    for f, v in r["findings"]["accuracy"].items():
        L.append(f"| {f} | {_p(v)} |")
    mm = r["findings"]["income_mismatch"]
    L += ["", f"Income mismatch: precision {_p(mm['precision'])}, recall {_p(mm['recall'])} "
              f"(tp {mm['tp']}, fp {mm['fp']}, fn {mm['fn']})",
          f"Injection false flags: {r['findings']['injection_false_flags']}",
          "", "| Case | Variant | Income exp → pred | Address exp → pred | Injection exp → pred |",
          "|---|---|---|---|---|"]
    for row in r["findings"]["rows"]:
        L.append(f"| {row['case']} | {row['variant']} | {row['exp_income_consistency']} → "
                 f"{row['pred_income_consistency']} | {row['exp_address_match']} → {row['pred_address_match']} "
                 f"| {row['exp_injection']} → {row['pred_injection']} |")
    L += ["", "## Extraction errors (for error analysis)", ""]
    if r["errors"]:
        L += ["| Case | Doc | Field | Gold | Predicted | Confidence | Quality |", "|---|---|---|---|---|---|---|"]
        for e in r["errors"][:100]:
            L.append(f"| {e['case']} | {e['doc']} | {e['field']} | {e['gold']} | {e['pred']} | "
                     f"{e['confidence']:.2f} | {e['quality']} |")
    else:
        L.append("None.")
    u = r["usage"]
    L += ["", "## Usage", "", f"{u['calls']} model calls · {u['input_tokens']:,} input tokens · "
              f"{u['output_tokens']:,} output tokens · mean latency {u['mean_latency_ms']:.0f} ms per document",
          "", "Note: a small synthetic golden set gives directional numbers, not statistical proof. "
              "Report ranges and sample sizes."]
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--client", choices=["fake", "claude"], default="fake")
    ap.add_argument("--cases", type=Path, default=Path("golden/cases"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default=config.EXTRACT_MODEL)
    args = ap.parse_args(argv)
    started = time.time()
    print(f"Evaluating {args.cases} with {args.client} ({args.model})")
    out = run(args.client, args.cases, args.out, args.limit, args.model)
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    print(f"\nDone in {time.time() - started:.0f}s. Report: {out / 'report.md'}")
    for g in results["gates"]:
        print(f"  {g['status']:<8} {g['gate']:<30} {_p(g['value'])}")
    if results["rules_sanity_errors"]:
        print("  WARNING: rules engine disagrees with labels; see report")


if __name__ == "__main__":
    main()

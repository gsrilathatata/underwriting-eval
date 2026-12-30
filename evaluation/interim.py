"""Interim evaluation on production cases: is the system still good on TODAY's real cases?

CI checks known cases (the golden set). This checks new ones, with no labels needed:
  1. Sample recent real pipeline runs (sample_rate of the last window_days, at least min_sample).
  2. The LLM judge scores each summary sentence shown to the underwriter against its cited
     evidence, with the same rubric the golden-set eval uses.
  3. Underwriter edits/rejects in the same window are free human labels.
  4. Compare with the baseline; raise drift alerts.
  5. Write promotion candidates: cases worth adding to the golden set (re-create them
     synthetically or mask them first; never copy real documents into the repo).

It runs where the production data lives. Only scores and counts go to the trace store.

    py -m evaluation.interim                    # real judge (Claude)
    py -m evaluation.interim --client fake      # free, offline
    py -m evaluation.interim --set-baseline     # accept this result as the new baseline
    py -m evaluation.interim --fail-on-alert    # exit code 1 on alerts (for a scheduler)
Schedule weekly, e.g. Windows Task Scheduler or cron.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import config
from uw.review import list_runs, load_run
from uw.trace import Trace

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FAIL_LABELS = {"UNSUPPORTED", "CONTRADICTED"}


# ------------------------------------------------------------------ judges
def claude_judge(model: str = config.JUDGE_MODEL):
    from evaluation.judge import TOOL, build_prompt
    from uw.model_client import make_anthropic_client, structured_call
    client = make_anthropic_client()

    def judge(claim: str, evidence: str):
        system, user = build_prompt(claim, evidence)
        out, usage = structured_call(client, model=model, system=system, content=user, tool=TOOL,
                                     max_tokens=1000)
        return out["label"], out["reason"], usage
    judge.model = model
    return judge


def fake_judge(claim: str, evidence: str):
    """Offline stand-in: every number in the claim must appear in the evidence."""
    nums = re.findall(r"\d[\d,]*\.?\d*", claim)
    missing = [n for n in nums if n.replace(",", "") not in evidence.replace(",", "")]
    if missing:
        return "UNSUPPORTED", f"figure(s) {', '.join(missing)} not in cited evidence", {}
    return "SUPPORTED", "every figure appears in the cited evidence", {}


fake_judge.model = "fake"


# ------------------------------------------------------------------ helpers
def run_time(run_dir: Path) -> datetime | None:
    try:
        return datetime.strptime(run_dir.name[:15], "%Y%m%d-%H%M%S")
    except ValueError:
        return None


def run_client(run_dir: Path) -> str | None:
    p = run_dir / "trace.json"
    return json.loads(p.read_text(encoding="utf-8"))["summary"]["client"] if p.exists() else None


def select_runs(results: Path, client: str, now: datetime, seed: int | None = None) -> tuple[list[Path], int]:
    cfg = config.INTERIM
    since = now - timedelta(days=cfg["window_days"])
    recent = [r for r in list_runs(results)
              if (t := run_time(r)) and t >= since and run_client(r) == client]
    k = min(len(recent), max(cfg["min_sample"], math.ceil(cfg["sample_rate"] * len(recent))))
    return sorted(random.Random(seed).sample(recent, k), key=lambda p: p.name), len(recent)


def reviews_in_window(con, since: datetime) -> list[dict]:
    rows = con.execute("SELECT run_dir, record, created_at FROM reviews WHERE created_at >= ?",
                       (since.isoformat(timespec="seconds"),)).fetchall()
    return [{"run_dir": r["run_dir"], **json.loads(r["record"])} for r in rows]


# ------------------------------------------------------------------ main logic
def evaluate(judge, *, results: Path = RESULTS, client: str = "claude", now: datetime | None = None,
             seed: int | None = None, con=None) -> dict:
    from uw import outbox
    now = now or datetime.now()
    con = con or outbox.connect(results / "underwriting.db")
    sample, population = select_runs(results, client, now, seed)
    trace = Trace("interim_eval", "ALL", path=results / "traces.jsonl",
                  client="fake" if judge.model == "fake" else "claude")

    judged, candidates = [], []
    for run_dir in sample:
        run = load_run(run_dir)
        for i, s in enumerate(run["shown"], 1):
            evidence = "\n".join(f"[{c}] {run['evidence'].get(c, '')}" for c in s["citations"])
            label, reason, usage = judge(s["text"], evidence)
            trace.span("judge sentence", model=None if judge.model == "fake" else judge.model,
                       input_tokens=usage.get("input_tokens", 0), output_tokens=usage.get("output_tokens", 0),
                       status=label.lower(), run=run_dir.name)
            judged.append({"run": run_dir.name, "case": run["case_id"], "sentence": i, "label": label})
            if label in FAIL_LABELS:
                candidates.append({"run": run_dir.name, "case": run["case_id"], "sentence": i,
                                   "source": "judge", "label": label, "reason": reason, "text": s["text"]})

    since = now - timedelta(days=config.INTERIM["window_days"])
    reviews = reviews_in_window(con, since)
    reviewed = [x for r in reviews for x in r.get("summary_review", [])]
    changed = [(r, n, x) for r in reviews for n, x in enumerate(r.get("summary_review", []), 1)
               if x["action"] in ("edit", "reject")]
    for r, n, x in changed:
        candidates.append({"run": Path(r["run_dir"]).name, "case": "", "sentence": n, "source": "underwriter",
                           "label": x["action"].upper(), "reason": r.get("reason", ""), "text": x["original"]})

    claims = [j for j in judged if j["label"] != "NOT_A_CLAIM"]
    m = {
        "time": now.isoformat(timespec="seconds"), "client": client, "judge": judge.model,
        "rubric": _rubric_version(),
        "population_runs": population, "sampled_runs": len(sample),
        "sentences_judged": len(judged),
        "supported_rate": round(sum(j["label"] == "SUPPORTED" for j in claims) / len(claims), 4) if claims else None,
        "failed_sentences": sum(j["label"] in FAIL_LABELS for j in judged),
        "cases_with_failures": len({j["run"] for j in judged if j["label"] in FAIL_LABELS}),
        "reviews_in_window": len(reviews),
        "edit_reject_rate": round(len(changed) / len(reviewed), 4) if reviewed else None,
        "promotion_candidates": len(candidates),
    }
    baseline_path = results / "interim" / "baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else None
    m["baseline_time"] = baseline["time"] if baseline else None
    m["alerts"] = drift_alerts(m, baseline)
    summary = trace.finish(status="alert" if m["alerts"] else "ok", sampled_runs=len(sample),
                           failed_sentences=m["failed_sentences"])
    m["cost_usd"] = summary["cost_usd"]
    return {"metrics": m, "judged": judged, "candidates": candidates}


def _rubric_version() -> str:
    from evaluation.judge import rubric_rules
    try:
        return rubric_rules()[1]
    except SystemExit:
        return "unknown"


def drift_alerts(m: dict, baseline: dict | None) -> list[str]:
    cfg, out = config.INTERIM, []
    if m["sampled_runs"] == 0:
        return ["No real cases in the window: nothing was evaluated"]
    if m["supported_rate"] is not None and m["supported_rate"] < cfg["supported_rate_min"]:
        out.append(f"Supported rate {m['supported_rate']:.0%} is below {cfg['supported_rate_min']:.0%}: "
                   f"{m['failed_sentences']} sentence(s) shown to underwriters were not supported by their evidence")
    if baseline:
        b = baseline.get("supported_rate")
        if b is not None and m["supported_rate"] is not None and b - m["supported_rate"] > cfg["max_drop_vs_baseline"]:
            out.append(f"Drift: supported rate fell from {b:.0%} to {m['supported_rate']:.0%} since the baseline")
        b = baseline.get("edit_reject_rate")
        if b is not None and m["edit_reject_rate"] is not None and m["edit_reject_rate"] - b > cfg["max_edit_rate_rise"]:
            out.append(f"Drift: underwriter edit/reject rate rose from {b:.0%} to {m['edit_reject_rate']:.0%}")
        if baseline.get("rubric") != m["rubric"]:
            out.append(f"Rubric changed ({baseline.get('rubric')} -> {m['rubric']}): re-baseline after review")
    return out


def write_outputs(result: dict, results: Path = RESULTS, set_baseline: bool = False) -> Path:
    m = result["metrics"]
    out = results / "interim" / datetime.fromisoformat(m["time"]).strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    (results / "interim" / "latest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    if set_baseline or not (results / "interim" / "baseline.json").exists():
        (results / "interim" / "baseline.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    with (out / "promotion_candidates.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["run", "case", "sentence", "source", "label", "reason", "text"])
        w.writeheader()
        w.writerows(result["candidates"])
    pct = lambda v: "–" if v is None else f"{v:.0%}"
    L = [f"# Interim evaluation {m['time']}", "",
         f"Judge `{m['judge']}` · rubric {m['rubric']} · client `{m['client']}` · cost ${m['cost_usd']:.4f}", "",
         "| Measure | Value |", "|---|---|",
         f"| Cases ({m['client']} runs) in last {config.INTERIM['window_days']} days | {m['population_runs']} |",
         f"| Cases sampled | {m['sampled_runs']} |",
         f"| Summary sentences judged | {m['sentences_judged']} |",
         f"| Supported rate | {pct(m['supported_rate'])} (gate ≥ {config.INTERIM['supported_rate_min']:.0%}) |",
         f"| Sentences not supported | {m['failed_sentences']} in {m['cases_with_failures']} case(s) |",
         f"| Underwriter reviews in window | {m['reviews_in_window']} |",
         f"| Underwriter edit/reject rate | {pct(m['edit_reject_rate'])} |",
         f"| Golden-set promotion candidates | {m['promotion_candidates']} |", "",
         f"Baseline: {m['baseline_time'] or 'none (this run becomes the baseline)'}", "", "## Alerts", ""]
    L += [f"- {a}" for a in m["alerts"]] or ["- None."]
    L += ["", "Promotion candidates are in `promotion_candidates.csv`. Re-create each as a synthetic golden "
          "case (or mask it) before it goes anywhere near the repository."]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--client", choices=["claude", "fake"], default="claude",
                    help="claude: real judge on real-model runs; fake: offline judge on fake runs")
    ap.add_argument("--set-baseline", action="store_true")
    ap.add_argument("--fail-on-alert", action="store_true")
    ap.add_argument("--seed", type=int)
    args = ap.parse_args(argv)
    judge = claude_judge() if args.client == "claude" else fake_judge
    result = evaluate(judge, client=args.client, seed=args.seed)
    out = write_outputs(result, set_baseline=args.set_baseline)
    m = result["metrics"]
    print(f"Sampled {m['sampled_runs']} of {m['population_runs']} case(s); judged {m['sentences_judged']} "
          f"sentence(s); supported {m['supported_rate']}; cost ${m['cost_usd']:.4f}")
    for a in m["alerts"]:
        print("ALERT:", a)
    print(f"Report: {out / 'report.md'}")
    if args.fail_on_alert and m["alerts"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

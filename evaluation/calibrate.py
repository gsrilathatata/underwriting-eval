"""Calibrate the judge against human labels, or measure agreement between two humans.

    python -m evaluation.calibrate evaluation/claims_to_label_judged.csv
    python -m evaluation.calibrate evaluation/claims_to_label.csv --a human_label --b human2_label
    python -m evaluation.calibrate <run>/claims_fresh_judged.csv --key <run>/seeded_key.csv

Reports Cohen's kappa, the false-pass rate (human rejected, judge passed),
the confusion matrix and every disagreement, then checks the acceptance bar.
With --key, also reports how many seeded bad sentences each rater caught.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import config
from evaluation.metrics import cohen_kappa, confusion, false_pass_rate


def seeded_report(rows: list[dict], key_path: Path, columns: list[str]) -> None:
    key = {k["item_id"]: k for k in csv.DictReader(key_path.open(encoding="utf-8-sig"))}
    seeded = [r for r in rows if r["item_id"] in key]
    if not seeded:
        print("\nSeeded check: no seeded rows found in this file.")
        return
    print(f"\nSeeded bad sentences: {len(seeded)} (known defects; any SUPPORTED label is a miss)")
    print(f"  {'defect':<22}{'expected':<14}" + "".join(f"{c:<14}" for c in columns))
    for r in seeded:
        k = key[r["item_id"]]
        print(f"  {k['defect']:<22}{k['expected_label']:<14}"
              + "".join(f"{(r.get(c) or '-').strip().upper():<14}" for c in columns))
    for c in columns:
        labelled = [r for r in seeded if (r.get(c) or "").strip()]
        if not labelled:
            continue
        missed = sum(r[c].strip().upper() == "SUPPORTED" for r in labelled)
        exact = sum(r[c].strip().upper() == key[r["item_id"]]["expected_label"] for r in labelled)
        print(f"  {c}: caught {len(labelled) - missed}/{len(labelled)} defects "
              f"(passed as SUPPORTED: {missed}); exact expected label: {exact}/{len(labelled)}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--a", default="human_label", help="reference column (the human)")
    ap.add_argument("--b", default="judge_label", help="column being calibrated")
    ap.add_argument("--key", type=Path, help="seeded_key.csv from summarise.py")
    args = ap.parse_args(argv)

    all_rows = list(csv.DictReader(args.csv.open(encoding="utf-8-sig")))
    rows = [r for r in all_rows if r.get(args.a, "").strip() and r.get(args.b, "").strip()]
    if len(rows) < 2:
        raise SystemExit(f"Need at least two rows with both '{args.a}' and '{args.b}' filled in.")
    a = [r[args.a].strip().upper() for r in rows]
    b = [r[args.b].strip().upper() for r in rows]

    kappa = cohen_kappa(a, b)
    fpr = false_pass_rate(a, b)
    agree = sum(x == y for x, y in zip(a, b)) / len(a)
    print(f"Items compared: {len(rows)}   ({args.a} vs {args.b})")
    print(f"Raw agreement:  {agree:.1%}")
    print(f"Cohen's kappa:  {'undefined' if kappa is None else f'{kappa:.2f}'}   (bar >= {config.KAPPA_MIN})")
    print(f"False-pass rate: {'n/a' if fpr is None else f'{fpr:.1%}'}   (bar <= {config.FALSE_PASS_RATE_MAX:.0%};"
          f" share of {args.a} rejections that {args.b} passed)")
    if fpr is None:
        print("  n/a means no item was rejected by the reference rater: add sentences that should fail.")

    print("\nConfusion (rows = %s, columns = %s):" % (args.a, args.b))
    m = confusion(a, b)
    labels = list(m)
    print(" " * 14 + "".join(f"{l[:12]:>14}" for l in labels))
    for h in labels:
        print(f"{h[:12]:<14}" + "".join(f"{m[h][j]:>14}" for j in labels))

    dis = [r for r, x, y in zip(rows, a, b) if x != y]
    if dis:
        print("\nDisagreements (review each: fix the rubric, the judge prompt, the evidence, or the label):")
        for r in dis:
            print(f"  #{r['item_id']}: {args.a}={r[args.a]}  {args.b}={r[args.b]}  | {r['claim'][:80]}")
            if r.get("judge_reason"):
                print(f"        judge: {r['judge_reason']}")

    if args.key:
        seeded_report(all_rows, args.key, [args.a, args.b])

    ok = kappa is not None and kappa >= config.KAPPA_MIN and (fpr is None or fpr <= config.FALSE_PASS_RATE_MAX)
    if fpr is None:
        ok = False
    print(f"\nVerdict: {'ACCEPT' if ok else 'NOT YET'}"
          + ("" if ok else ": iterate on the rubric, judge prompt or evidence, then re-run on fresh items."))
    if len(rows) < 50:
        print(f"Caution: {len(rows)} items is a practice-sized sample; kappa on fewer than ~50 items is unstable.")


if __name__ == "__main__":
    main()
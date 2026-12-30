"""Metric primitives: field matching, precision/recall, calibration,
Cohen's kappa and the judge's false-pass rate."""

from __future__ import annotations

import re
from collections import Counter
from uw.normalise import normalise_date

from uw.rules import norm_address
from uw.schemas import ADDRESS, DATE, MONEY, NAME, TEXT


def normalise(kind: str, v) -> str | None:
    if v is None or str(v).strip() == "":
        return None
    s = str(v).strip()
    if kind == MONEY:
        try:
            return f"{float(s.replace(',', '').replace('£', '')):.2f}"
        except ValueError:
            return s
    if kind == DATE:
        iso, _ = normalise_date(s)   # labels may be typed as 20/07/2024; compare canonical forms
        return iso or s
    if kind == ADDRESS:
        return norm_address(s)
    if kind in (NAME, TEXT):
        return re.sub(r"\s+", " ", re.sub(r"[^\w&\- ]", " ", s.casefold())).strip()
    return s


def field_match(kind: str, pred, gold) -> bool:
    """Exact after normalisation: money to the penny, dates exact, text case- and spacing-insensitive."""
    return normalise(kind, pred) == normalise(kind, gold)


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else None
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


CAL_BUCKETS = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]


def calibration(pairs: list[tuple[float, bool]]) -> list[dict]:
    """For each confidence bucket: how often the model was actually right.
    Well calibrated means mean confidence is close to observed accuracy."""
    out = []
    for lo, hi in CAL_BUCKETS:
        inb = [(c, ok) for c, ok in pairs if lo <= c < hi]
        if not inb:
            continue
        out.append({"bucket": f"{lo:.1f}-{min(hi, 1.0):.1f}", "n": len(inb),
                    "mean_confidence": sum(c for c, _ in inb) / len(inb),
                    "accuracy": sum(ok for _, ok in inb) / len(inb)})
    return out


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Chance-corrected agreement between two raters over the same items."""
    if len(a) != len(b) or not a:
        raise ValueError("raters must label the same, non-empty list of items")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if pe == 1:
        return 1.0 if po == 1 else None  # one label everywhere: kappa undefined
    return (po - pe) / (1 - pe)


def false_pass_rate(human: list[str], judge: list[str], pass_label: str = "SUPPORTED",
                    fail_labels: tuple[str, ...] = ("UNSUPPORTED", "CONTRADICTED")) -> float | None:
    """Share of items the human rejected that the judge passed: the dangerous direction."""
    rejected = [(h, j) for h, j in zip(human, judge) if h in fail_labels]
    if not rejected:
        return None
    return sum(j == pass_label for _, j in rejected) / len(rejected)


def confusion(human: list[str], judge: list[str]) -> dict[str, dict[str, int]]:
    labels = sorted(set(human) | set(judge))
    m = {h: {j: 0 for j in labels} for h in labels}
    for h, j in zip(human, judge):
        m[h][j] += 1
    return m

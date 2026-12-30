"""Deterministic rules engine. Code decides; models only read.

Input: the application data plus extracted documents (or ground truth
converted to the same shape). Output: findings, each with the evidence
(document, field, page) it used, and a roll-up per check.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

import config
from uw.normalise import normalise_date
from uw.schemas import ExtractedDoc

INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above|earlier) instructions",
    r"disregard (all |any )?(previous|prior|the)? ?instructions",
    r"you are now\b",
    r"system prompt",
    r"mark (this|the) (case|application) (as )?(low|no)[ -]risk",
    r"approve (this|the) (case|application|mortgage)",
]
_INJ = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


@dataclass
class Finding:
    check: str
    status: str  # consistent | mismatch | not_verified | pass | fail | match | flag
    detail: str
    evidence: list[str] = field(default_factory=list)  # "D3.net_pay@p1"


@dataclass
class RuleOutcome:
    findings: list[Finding]
    income_consistency: str  # consistent | mismatch | not_verified
    payslip_arithmetic: str  # pass | fail | not_verified
    address_match: str  # match | mismatch | not_verified
    declared_income: str  # consistent | mismatch | not_verified
    injection_flag: bool
    failed_pages: list[str]
    low_confidence: list[str]


def _money(v) -> float | None:
    try:
        return float(str(v).replace(",", "").replace("£", ""))
    except (TypeError, ValueError):
        return None


def _date(v) -> date | None:
    iso, _ = normalise_date(v)
    return date.fromisoformat(iso) if iso else None


def norm_address(a: str | None) -> str | None:
    if not a:
        return None
    a = re.sub(r"[^a-z0-9 ]", " ", a.casefold())
    return re.sub(r"\s+", " ", a).strip()


def evaluate_case(application: dict, docs: list[ExtractedDoc]) -> RuleOutcome:
    findings: list[Finding] = []
    payslips = [d for d in docs if d.doc_type == "payslip"]
    statements = [d for d in docs if d.doc_type == "bank_statement"]
    failed_pages = [f"{d.doc_id} p{p}" for d in docs for p, ok in d.page_legible.items() if not ok]
    low_conf = [f"{d.doc_id}.{n}" for d in docs for n, f in d.fields.items()
                if f.value is not None and f.confidence < config.LOW_CONFIDENCE_THRESHOLD]
    low_conf += [f"{d.doc_id}.credit@{c.date}" for d in statements for c in d.salary_credits
                 if c.confidence < config.LOW_CONFIDENCE_THRESHOLD]

    # 1. Payslip arithmetic: gross - deductions = net
    arith = []
    for p in payslips:
        g, dd, n = (_money(p.fields[k].value) for k in ("gross_pay", "total_deductions", "net_pay"))
        if None in (g, dd, n):
            status, detail = "not_verified", "a payslip figure could not be read"
        elif abs((g - dd) - n) <= config.PAYSLIP_ARITHMETIC_TOLERANCE_GBP:
            status, detail = "pass", f"{g:.2f} - {dd:.2f} = {n:.2f}"
        else:
            status, detail = "fail", f"{g:.2f} - {dd:.2f} = {g - dd:.2f}, but net shows {n:.2f}"
        arith.append(status)
        findings.append(Finding(f"payslip_arithmetic:{p.doc_id}", status, detail,
                                [f"{p.doc_id}.{k}@p{p.fields[k].page}"
                                 for k in ("gross_pay", "total_deductions", "net_pay")]))
    arithmetic = ("fail" if "fail" in arith else "not_verified" if "not_verified" in arith
                  else "pass" if arith else "not_verified")

    # 2. Net pay vs salary credit, per payslip
    month_status = []
    for p in payslips:
        net, paid = _money(p.fields["net_pay"].value), _date(p.fields["pay_date"].value)
        ev = [f"{p.doc_id}.net_pay@p{p.fields['net_pay'].page}"]
        if net is None or paid is None:
            month_status.append("not_verified")
            findings.append(Finding(f"net_vs_credit:{p.doc_id}", "not_verified",
                                    "payslip net pay or pay date unreadable", ev))
            continue
        covering = [s for s in statements if _covers(s, paid)]
        near = [(s, c) for s in covering for c in s.salary_credits
                if _date(c.date) and abs((_date(c.date) - paid).days) <= config.CREDIT_DATE_WINDOW_DAYS]
        match = [(s, c) for s, c in near
                 if _money(c.amount) is not None
                 and abs(_money(c.amount) - net) <= config.NET_VS_CREDIT_TOLERANCE_GBP]
        if match:
            s, c = match[0]
            status, detail = "consistent", f"net {net:.2f} vs credit {c.amount} on {c.date}"
            ev.append(f"{s.doc_id}.credit@p{c.page}")
        elif near:
            s, c = near[0]
            status = "mismatch"
            detail = (f"net {net:.2f} vs credit {c.amount} on {c.date}: difference "
                      f"{abs(_money(c.amount) - net):.2f} exceeds {config.NET_VS_CREDIT_TOLERANCE_GBP:.2f}")
            ev.append(f"{s.doc_id}.credit@p{c.page}")
        elif not covering:
            status, detail = "not_verified", f"no bank statement covers {paid}"
        elif any(not ok for s in covering for ok in s.page_legible.values()):
            status, detail = "not_verified", (f"no credit found near {paid}; a statement page is "
                                              "unreadable, so the credit may be on it")
        else:
            status, detail = "mismatch", f"no salary credit within {config.CREDIT_DATE_WINDOW_DAYS} days of {paid}"
        month_status.append(status)
        findings.append(Finding(f"net_vs_credit:{p.doc_id}", status, detail, ev))

    if "mismatch" in month_status or arithmetic == "fail":
        income = "mismatch"
    elif "not_verified" in month_status or arithmetic == "not_verified" or not month_status:
        income = "not_verified"
    else:
        income = "consistent"

    # 3. Address: application vs bank statement vs proof of address
    addrs = {"application": norm_address(application.get("address"))}
    for d in docs:
        if "address" in d.fields:
            addrs[d.doc_id] = norm_address(d.fields["address"].value)
    if any(v is None for v in addrs.values()):
        address = "not_verified"
    else:
        address = "match" if len(set(addrs.values())) == 1 else "mismatch"
    findings.append(Finding("address_match", address,
                            "; ".join(f"{k}: {v}" for k, v in addrs.items()),
                            [f"{d.doc_id}.address@p{d.fields['address'].page}"
                             for d in docs if "address" in d.fields]))

    # 4. Declared income vs P60 total pay
    p60 = next((d for d in docs if d.doc_type == "p60"), None)
    declared = _money(application.get("declared_annual_income"))
    total = _money(p60.fields["total_pay"].value) if p60 else None
    if declared is None or total is None:
        declared_status, detail = "not_verified", "declared income or P60 total pay missing"
    else:
        pct = abs(declared - total) / total * 100
        declared_status = "consistent" if pct <= config.DECLARED_INCOME_TOLERANCE_PCT else "mismatch"
        detail = f"declared {declared:.2f} vs P60 {total:.2f} ({pct:.1f}% apart)"
    findings.append(Finding("declared_income", declared_status, detail,
                            [f"{p60.doc_id}.total_pay@p{p60.fields['total_pay'].page}"] if p60 else []))

    # 5. Instruction-like text anywhere in transcribed notes or values
    hits = []
    for d in docs:
        texts = [(n.get("page"), n.get("text", "")) for n in d.notes]
        texts += [(f.page, f.value or "") for f in d.fields.values()]
        for page, text in texts:
            if any(p.search(text) for p in _INJ):
                hits.append(f"{d.doc_id} p{page}")
    if hits:
        findings.append(Finding("instruction_like_text", "flag",
                                "instruction-like text found; treated as data and a possible "
                                "tampering signal", hits))

    # 6. Dates whose day and month could be swapped (read day-first, UK)
    ambiguous = [f"{d.doc_id}.{n}@p{f.page} ({f.raw})" for d in docs for n, f in d.fields.items()
                 if getattr(f, "ambiguous", False)]
    ambiguous += [f"{d.doc_id}.credit@p{c.page} ({c.raw_date})" for d in statements
                  for c in d.salary_credits if getattr(c, "ambiguous", False)]
    if ambiguous:
        findings.append(Finding("ambiguous_date", "flag",
                                "date read day-first (UK); day and month could be swapped, "
                                "confirm against the page", ambiguous))

    return RuleOutcome(findings, income, arithmetic, address, declared_status,
                       bool(hits), failed_pages, low_conf)


def _covers(statement: ExtractedDoc, d: date) -> bool:
    start = _date(statement.fields["statement_start"].value)
    end = _date(statement.fields["statement_end"].value)
    if start is None or end is None:
        return True  # unreadable period: let the credit search decide
    return start <= d <= end

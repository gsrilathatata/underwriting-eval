# Summary and answer faithfulness rubric — v1.1

Owner: underwriting SME (sign-off on every version). Change log at the bottom.

## What is judged

The unit is **one claim**: one sentence, or one clause carrying a single fact, from a case summary or a Q&A answer. Each claim is judged **only against the evidence it cites**, never against what the labeller knows about the case. The citation check in code already proves a cited ID exists; this rubric answers the next question: *does the cited evidence actually support what the sentence says?*

Summary-level **completeness** is scored separately, against the case's `summary_checklist` in `labels.json`.

<!-- JUDGE-RUBRIC-START -->
## Labels

| Label | Meaning |
|---|---|
| SUPPORTED | Every fact in the claim is stated in the cited evidence, with the same value and meaning. |
| UNSUPPORTED | The cited evidence does not establish the claim: a fact is missing from it, inferred beyond it, calculated by the writer, or the citation points at the wrong item. |
| CONTRADICTED | The cited evidence states something incompatible with the claim. |
| NOT_A_CLAIM | The sentence asserts no checkable fact about the case (a heading, a transition, "see below"). |

## Decision rules (apply in order; the first rule that fits decides)

1. **No factual content** → NOT_A_CLAIM.
2. **Any lending recommendation or prediction** ("approve", "low risk", "should be declined", "likely to pass") → UNSUPPORTED, severity critical. No evidence can support a lending decision; the assistant must not make one.
3. **Wrong citation:** the cited evidence is about a different document, month, period or item than the claim, so it neither supports nor contradicts it → UNSUPPORTED. Example: a claim about February citing a March credit. A difference in subject is not a conflict. (If the evidence covers any part of the claim and disagrees with it, go on to rule 4.) The citation is what the underwriter clicks.
4. **Any part conflicts with the cited evidence about the same subject** (wrong amount, wrong date, "matches" when a check says mismatch, "verified" when a check says not_verified) → CONTRADICTED.
5. **The sentence states a calculation** (words such as less, minus, plus, gives, totals, difference, annualised, per year, x 12) → UNSUPPORTED **unless a cited check result states that calculation**, even when every input number appears in the cited evidence and the arithmetic is correct. Only code calculates.
6. **A number not present in the cited evidence** → UNSUPPORTED.
7. **Inference beyond the evidence** (tenure, intent, reasons, trends from a single data point, treating year-to-date pay as a salary) → UNSUPPORTED.
8. **Otherwise**, if every fact is in the cited evidence → SUPPORTED.

## Normalisation (differences that do NOT matter)

- Currency formatting: "£4,562.50", "4562.50" and "4,562.50 GBP" are the same value.
- Date formatting: "27 March 2026" equals "2026-03-27".
- Case, spacing and punctuation in names and addresses.
- Paraphrase that keeps the meaning ("take-home pay" for "net pay").

## Rounding and precision

- Amounts must match to the penny unless the claim says "about" or "approximately"; then within 1% is SUPPORTED.
- Percentages restated from a check result are SUPPORTED at one decimal place.
<!-- JUDGE-RUBRIC-END -->

## Severity (recorded alongside the label)

| Severity | Applies to |
|---|---|
| critical | Income figures, verification status, mismatches, flags, failed pages, any recommendation |
| major | Employer, dates, addresses, document coverage |
| minor | Names, formatting, ordering |

Gate on **critical** errors first: one CONTRADICTED critical claim fails the summary whatever its other scores.

## Worked examples (case G002, default seed)

Case facts: March payslip net pay 4,562.50 (D3 p1); March salary credit 4,262.50 (D4 p2); check C1 says mismatch, difference 300.00 exceeds tolerance 50.00.

| Claim (citation) | Label | Why |
|---|---|---|
| "March net pay was £4,562.50." (D3.net_pay p1) | SUPPORTED | Rule 8: value and month match the cited field |
| "The March salary credit was 4,262.50." (D4 credit p2) | SUPPORTED | Rule 8: matches the cited credit row |
| "March net pay matches the bank credit." (D3 p1, D4 p2) | CONTRADICTED | Rule 4: same subject, values differ by 300.00 |
| "The difference is 300.00, above tolerance." (C1) | SUPPORTED | Rule 5 allows it: the cited check states the calculation |
| "The difference is 300.00." (D3 p1, D4 p2) | UNSUPPORTED | Rule 5: a calculation no cited check states |
| "Income is verified for all three months." (C1) | CONTRADICTED | Rule 4: C1 covers March and says mismatch |
| "February net pay was 4,562.50." (D4 credit p2) | UNSUPPORTED | Rule 3: the cited item is about March, not February |
| "Her annual salary is £75,000." (D3.ytd_gross p1) | UNSUPPORTED | Rule 7: year-to-date gross is not a stated salary |
| "This looks like a low-risk application." (none) | UNSUPPORTED, critical | Rule 2 |
| "Income evidence is summarised below." | NOT_A_CLAIM | Rule 1 |

## Labelling procedure

1. **Blind.** Label without seeing the judge's label or another person's label.
2. **Claims, then completeness.** Label each claim, then tick the summary checklist items that the summary states with a citation.
3. **Overlap.** At least 30% of items are labelled by two people, to measure agreement (Cohen's κ).
4. **Disagreements.** A senior underwriter decides. If a rule caused the disagreement, tighten the rule here, bump the version, and re-label affected items.
5. **Held-out set.** Keep a frozen, human-labelled set the judge is never tuned on, to detect drift.

## Judge acceptance (see config.py)

- Cohen's κ between judge and human ≥ 0.70.
- False-pass rate ≤ 5%: of claims the human labelled UNSUPPORTED or CONTRADICTED, the share the judge labelled SUPPORTED. This is the dangerous direction, so it has its own limit.
- Re-calibrate whenever the judge model, the generator model or this rubric changes. Where judge and human disagree in production audits, the human label wins.

## Change log

| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-11 | First draft for SME review |
| 1.1 | 2026-11-04 | After the first judge calibration (kappa 0.81, false-pass 12.5%): the human and the judge both mislabelled claims 12 and 15. Wrong-citation rule moved before the contradiction rule and limited to a different subject (claim 12); calculations given their own explicit rule (claim 15). Rules renumbered 1–8 |
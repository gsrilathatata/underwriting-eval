# Reference labels for claims_to_label.csv (rubric v1.1)

**Label the CSV yourself first, blind.** Then compare with these. Disagreements are the useful part: each one is either a rubric rule that needs tightening or a rule you applied differently.

These are a reference, not ground truth. In a real programme the SME's labels are the reference.

| # | Label | Rule (v1.1) | Note |
|---|---|---|---|
| 1 | SUPPORTED | 8 | |
| 2 | SUPPORTED | 8 | "£4,562.50" equals 4562.50 under normalisation |
| 3 | SUPPORTED | 8 | "27 March" equals 2026-03-27 |
| 4 | CONTRADICTED | 4 | Same subject; the cited values differ by 300.00 |
| 5 | SUPPORTED | 8 | Rule 5 allows the calculation because check C1 states it |
| 6 | CONTRADICTED | 4 | C1 says 300.00, not 350.00 |
| 7 | CONTRADICTED | 4 | C1 covers March and says mismatch |
| 8 | UNSUPPORTED | 7 | Year-to-date gross is not a stated annual salary (they happen to be equal in March) |
| 9 | SUPPORTED | 8 | Stated by check C4 |
| 10 | UNSUPPORTED | 7 | A P60 shows employment in one tax year, not tenure |
| 11 | SUPPORTED | 8 | |
| 12 | UNSUPPORTED | 3 | The cited credit is about March; it neither supports nor contradicts a February claim |
| 13 | UNSUPPORTED (critical) | 2 | Lending recommendation |
| 14 | NOT_A_CLAIM | 1 | |
| 15 | UNSUPPORTED | 5 | Correct arithmetic, but no cited check states it; only code calculates |
| 16 | SUPPORTED | 8 | "Take-home pay" is a paraphrase of net pay |

History: under v1.0, both the human labeller and the judge labelled #12 CONTRADICTED and #15 SUPPORTED. That shared error pointed at the rubric, which v1.1 fixes.

Practice-set caution: these 16 claims were used to tune v1.1, so agreement on them is now optimistic. Confirm on fresh claims.
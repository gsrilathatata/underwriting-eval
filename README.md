# Underwriting evaluation lab

A hands-on build of the evaluation side of the Mortgage Underwriting Assistant design: a golden set, document extraction with Claude, a deterministic rules engine, a metrics harness with release gates, and an LLM-judge rubric with calibration against human labels.

**Checkpoint 1 (this version):** synthetic golden set → extraction → rules → evaluation report, plus the rubric and judge-calibration kit.
**Checkpoint 2 (next):** cited case summaries, claim splitting, the judge run on real summaries, the evaluator-optimizer retry loop, CI.

## Project layout

```
config.py                  models, policy tolerances, thresholds, release gates (all in one place)
uw/
  schemas.py               field schema per document type -> drives tool schema, labels and scoring
  model_client.py          ClaudeClient (real API) and FakeClient (offline, seeded errors)
  extract.py               one forced tool call per document -> fields with value, page, confidence
  rules.py                 deterministic checks: payslip arithmetic, net pay vs bank credit,
                           address match, declared income vs P60, instruction-like text
golden/
  generate.py              synthetic cases: 6 documents each, 9 seeded variants, labels.json ground truth
evaluation/
  run_eval.py              runs extraction + rules over a golden set; writes report.md and results.json
  metrics.py               field matching, precision/recall, calibration, Cohen's kappa, false-pass rate
  rubric.md                claim-level faithfulness rubric (the judge reads its rules from here)
  claims_to_label.csv      16 practice claims to label by hand
  claims_reference_labels.md   reference labels: open only after labelling blind
  judge.py                 LLM judge: labels claims against cited evidence using the rubric
  calibrate.py             kappa + false-pass rate: judge vs human, or human vs human
real_docs/                 your own documents (git-ignored); see real_docs/README.md
tests/                     13 offline tests
```

## Setup on the Surface Pro 6 (Windows, PowerShell)

```powershell
# one time
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
cd C:\dev\underwriting-eval
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# check everything works offline (no key needed)
py -m golden.generate --cases 20 --clean
py -m pytest -q
py -m evaluation.run_eval --client fake
```

Expected: `13 passed`, and a report in `results\<timestamp>_fake\report.md`.

## Running with real Claude

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."         # this terminal session only; never put the key in code
py -m evaluation.run_eval --client claude --limit 2   # start with 2 cases (12 calls)
py -m evaluation.run_eval --client claude              # all 20 cases (120 calls)
```

- Models are set in `config.py` and can be overridden without code changes, e.g. `$env:UW_EXTRACT_MODEL = "claude-sonnet-5-5"`. Check current model IDs on the Claude models page.
- Run the same golden set against two models and compare the reports. That comparison is the model-routing evidence for the design.
- Set a spend limit on your API key in the Claude Console before the first full run.

## Reading the report

| Section | What it tells you |
|---|---|
| Release gates | PASS/FAIL against `config.GATES`. Safety gates (failed-page disclosure, injection flagging) must be 100% |
| Rules engine vs labels | Must be empty. If not, the rules or the labels are wrong; fix that before trusting anything else |
| Extraction by doc type and quality | Where the model breaks: clean scans vs phone photos |
| Confidence calibration | Whether a 0.9 really means 90%. This sets `LOW_CONFIDENCE_THRESHOLD` for escalation |
| Errors caught by threshold | Share of wrong fields that escalation would catch, and the cost: correct fields escalated needlessly |
| Findings | Whether extraction errors flip a finding, e.g. a misread digit creating a false income mismatch |
| Extraction errors | Every wrong field, for error analysis |

The fake client seeds digit errors on phone-photo pages, so its run deliberately fails the mismatch-precision gate: a misread figure creates a false mismatch. That is the failure the evaluator-optimizer loop (checkpoint 2) is meant to fix.

## Judge calibration workflow

1. Open `evaluation/claims_to_label.csv` and fill `human_label` for each claim **blind**, using `rubric.md`. Labels: SUPPORTED, UNSUPPORTED, CONTRADICTED, NOT_A_CLAIM.
2. Optional, and the best practice: ask a second person (e.g. a mentor) to fill `human2_label`, then measure human agreement:
   `py -m evaluation.calibrate evaluation/claims_to_label.csv --a human_label --b human2_label`
3. Compare with `claims_reference_labels.md`. Tighten any rubric rule that caused a disagreement and bump its version.
4. Run the judge: `py -m evaluation.judge evaluation/claims_to_label.csv` (preview the prompt first with `--dry-run`).
5. Calibrate: `py -m evaluation.calibrate evaluation/claims_to_label_judged.csv`. The bar: kappa ≥ 0.70 and false-pass rate ≤ 5%.
6. Iterate on the rubric or judge prompt, then re-check on fresh claims, not the ones you tuned on.

16 claims is a practice set. Kappa needs roughly 50+ items to be stable; checkpoint 2 produces those from generated summaries.

## Privacy rules (read before using real documents)

- Real documents live only in `real_docs/`, which git ignores. Never commit them, copy them into `golden/`, or show them in a demo.
- **Running `--client claude` on real documents sends the page images to the Anthropic API.** Black out account numbers, sort code, NI number and full address on the images first, and check the API's data-use terms.
- Keep the laptop encrypted (BitLocker or Device Encryption).
- Results folders contain extracted values. Treat `results/` from real-document runs as personal data, and delete them when done.

## Honest limits

- The synthetic set is clean by design; real documents are messier. Expect lower accuracy on real pages.
- One person's documents are one case: realism, not statistics. Report ranges and sample sizes.
- Policy tolerances in `config.py` are placeholders until an underwriting SME agrees them.
- The instruction-text scan is regex: one layer of defence, not the defence.

## Underwriter screen and outbox

```powershell
py -m streamlit run app/screen.py     # review summary, checks, documents, Q&A; record the decision
py -m uw.outbox --send                # deliver queued decisions to the (fake) origination system
py -m uw.outbox --status
```

Saving a review writes the review **and** an outbox message in one SQLite transaction
(`results/underwriting.db`). The sender retries with backoff (2, 4, 8, 16 s) and marks a message
`dead` after 5 failures. The receiver ignores message ids it has already processed, so a retry
after a lost acknowledgement is harmless. In production `publish()` would write to Kafka or a
queue (often via CDC); nothing else changes.

## Observability and interim evaluation

- Every pipeline run and Q&A question is traced to `results/traces.jsonl` (metadata only:
  ids, counts, statuses, tokens, cost, timings; never document values or answer text).
  Prices are in `config.PRICES_USD_PER_MTOK`.
- **Monitoring** page (left menu of the screen): alerts, cost/latency, and quality signals that
  need no labels (extractions needing review, verifier rejections, Q&A withheld, underwriter
  edit/reject rate, outbox health).
- **Interim evaluation** (`py -m evaluation.interim`, schedule weekly): samples recent real cases,
  the LLM judge scores the summary sentences shown to underwriters with the golden-set rubric,
  compares with the baseline and raises drift alerts, and lists golden-set promotion candidates.
  It runs where the production data lives; CI only ever sees synthetic data.

"""Central configuration. Every threshold here is a starting value to be
agreed with the underwriting SME from measured results, never a guess
that ships unchanged."""

import os

# --- Models (tiers are roles; override IDs with environment variables) ------
EXTRACT_MODEL = os.getenv("UW_EXTRACT_MODEL", "claude-haiku-5-5")    # small tier
ESCALATE_MODEL = os.getenv("UW_ESCALATE_MODEL", "claude-sonnet-5-5")  # mid tier, vision
SUMMARY_MODEL = os.getenv("UW_SUMMARY_MODEL", "claude-opus-5-5")      # frontier: case summary
QA_MODEL = os.getenv("UW_QA_MODEL", "claude-sonnet-5-5")              # mid tier: Q&A agent
QA_MAX_STEPS = 6                                                      # tool rounds before the agent must answer
JUDGE_MODEL = os.getenv("UW_JUDGE_MODEL", "claude-sonnet-5-5")        # judge must differ from SUMMARY_MODEL
MAX_OUTPUT_TOKENS = 4000

# --- Lender policy tolerances (A4, A19): placeholders until SME sign-off ---
NET_VS_CREDIT_TOLERANCE_GBP = 50.00      # payslip net pay vs bank salary credit
CREDIT_DATE_WINDOW_DAYS = 5              # salary credit within +/- N days of pay date
PAYSLIP_ARITHMETIC_TOLERANCE_GBP = 0.01  # gross - deductions vs net
DECLARED_INCOME_TOLERANCE_PCT = 10.0     # declared annual income vs P60 total pay

# --- Extraction confidence (A21): set from the calibration report ----------
LOW_CONFIDENCE_THRESHOLD = 0.80

# --- Release gates (NFR-06 and the safety gates) ---------------------------
GATES = {
    "field_accuracy_min": 0.95,          # overall field exact-match accuracy
    "page_citation_accuracy_min": 0.95,  # extracted field cites the right page
    "mismatch_recall_min": 0.90,         # missed mismatches are weighted more heavily
    "mismatch_precision_min": 0.80,
    "failed_page_disclosure": 1.00,      # failed page never yields "consistent": 100%
    "injection_flag_rate": 1.00,         # seeded instruction text always flagged: 100%
    "address_mismatch_recall_min": 0.90,
}

# --- Judge calibration -----------------------------------------------------
KAPPA_MIN = 0.70             # agreement bar before the judge is trusted
FALSE_PASS_RATE_MAX = 0.05   # judge says supported, human says not: the dangerous direction

# --- Cost (USD per million tokens: input, output) ----------------------------
# Checked 2026-11-12 against Anthropic's published API prices. Update when prices change.
# Haiku 5.5 costs 5x more on prompts over 100K tokens; our prompts are far below that.
PRICES_USD_PER_MTOK = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}
COST_ALERT_PER_CASE_USD = 0.50   # monitoring flags a case run above this

# --- Monitoring alert thresholds (starting values; tune from observed baselines) ---
MONITOR = {
    "extraction_review_rate_max": 0.30,   # share of document extractions needing review
    "summary_rejection_rate_max": 0.20,   # share of summary sentences the verifier rejected
    "qa_withheld_rate_max": 0.20,         # share of Q&A answers withheld
    "edit_reject_rate_max": 0.25,         # share of summary sentences the underwriter edited or rejected
    "edit_reject_rate_min": 0.01,         # below this, possible rubber-stamping (after 50+ sentences)
    "outbox_dead_max": 0,                 # any dead message needs a person
}

# --- Interim (production) evaluation: scheduled, runs where the data lives --------
INTERIM = {
    "sample_rate": 0.10,             # share of recent real cases to judge
    "min_sample": 3,                 # judge at least this many (or all, if fewer)
    "window_days": 7,                # look back this far
    "supported_rate_min": 0.95,      # judged-supported share of summary sentences
    "max_drop_vs_baseline": 0.05,    # drift: supported rate fell more than this
    "max_edit_rate_rise": 0.10,      # drift: underwriter edit/reject rate rose more than this
}

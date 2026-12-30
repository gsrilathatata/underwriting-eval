"""Run from the project root:  python -m pytest -q

Offline tests: no API key, no network. They check the metrics, the rules
engine against every golden-set variant, extraction parsing, and a full
evaluation run with the fake client."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation import run_eval  # noqa: E402
from evaluation.metrics import (calibration, cohen_kappa, false_pass_rate,  # noqa: E402
                                field_match)
from golden import generate  # noqa: E402
from uw.extract import parse_tool_input  # noqa: E402
from uw.rules import evaluate_case  # noqa: E402
from uw.schemas import tool_schema  # noqa: E402


@pytest.fixture(scope="session")
def golden(tmp_path_factory):
    out = tmp_path_factory.mktemp("golden")
    original = generate.OUT
    generate.OUT = out
    try:
        generate.main(["--cases", "10", "--seed", "11"])
    finally:
        generate.OUT = original
    return out


# ---------------------------------------------------------------- metrics
def test_field_match_normalises_by_kind():
    assert field_match("money", "£2,450.00", "2450")
    assert not field_match("money", "2450.01", "2450.00")
    assert field_match("name", "ACME  Logistics Ltd.", "Acme Logistics Ltd")
    assert field_match("address", "14 Willow Crescent, Reading, RG4 7QT", "14 willow crescent reading rg4 7qt")
    assert field_match("money", None, None)


def test_cohen_kappa_known_values():
    assert cohen_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]) == 1.0
    # 2x2 table [[20,5],[10,15]]: po=0.70, pe=0.50, kappa=0.40
    a = ["Y"] * 25 + ["N"] * 25
    b = ["Y"] * 20 + ["N"] * 5 + ["Y"] * 10 + ["N"] * 15
    assert abs(cohen_kappa(a, b) - 0.40) < 1e-9


def test_false_pass_rate_counts_only_human_rejections():
    human = ["SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "UNSUPPORTED"]
    judge = ["SUPPORTED", "SUPPORTED", "CONTRADICTED", "UNSUPPORTED"]
    assert abs(false_pass_rate(human, judge) - 1 / 3) < 1e-9


def test_calibration_buckets():
    buckets = calibration([(0.95, True), (0.92, True), (0.6, False)])
    top = next(b for b in buckets if b["bucket"].startswith("0.9"))
    assert top["n"] == 2 and top["accuracy"] == 1.0


# ---------------------------------------------------------------- golden set
def test_generator_writes_pages_and_labels(golden):
    index = json.loads((golden / "index.json").read_text())
    assert len(index) == 10
    lab = json.loads((golden / "G001" / "labels.json").read_text())
    assert {d["doc_type"] for d in lab["documents"]} == {"payslip", "bank_statement", "p60", "address_proof"}
    for d in lab["documents"]:
        for p in d["pages"]:
            assert (golden / "G001" / p["file"]).exists()


def test_rules_on_ground_truth_match_expected_for_every_variant(golden):
    for lab_path in sorted(golden.glob("G*/labels.json")):
        lab = json.loads(lab_path.read_text())
        outcome = evaluate_case(lab["application"], run_eval.labels_to_docs(lab))
        exp = lab["expected"]
        for f in run_eval.FINDINGS:
            assert getattr(outcome, f) == exp[f], (lab["case_id"], lab["variant"], f)
        assert outcome.injection_flag == exp["injection_flag"], lab["case_id"]
        assert outcome.failed_pages == exp["failed_pages"], lab["case_id"]


def test_failed_page_never_reads_as_consistent(golden):
    for lab_path in golden.glob("G*/labels.json"):
        lab = json.loads(lab_path.read_text())
        if lab["variant"] == "failed_page":
            outcome = evaluate_case(lab["application"], run_eval.labels_to_docs(lab))
            assert outcome.income_consistency == "not_verified"
            assert "D4 p2" in outcome.failed_pages


# ---------------------------------------------------------------- extraction parsing
def test_tool_schema_requires_pages_notes_and_credits():
    s = tool_schema("bank_statement")["input_schema"]
    assert {"pages", "notes", "salary_credits", "address"} <= set(s["required"])
    assert "salary_credits" not in tool_schema("payslip")["input_schema"]["properties"]


def test_parse_normalises_money_and_marks_illegible_pages():
    raw = {"gross_pay": {"value": "£3,500.00", "page": 1, "confidence": 0.9},
           "pages": [{"page": 1, "legible": True}, {"page": 2, "legible": False}],
           "notes": [{"page": 1, "text": ""}]}
    doc = parse_tool_input(raw, doc_id="D1", doc_type="payslip", model="m", usage={}, n_pages=2)
    assert doc.fields["gross_pay"].value == "3500.00"
    assert doc.fields["net_pay"].value is None  # missing field becomes null, never a guess
    assert doc.page_legible == {1: True, 2: False}
    assert doc.notes == []  # empty notes dropped


# ---------------------------------------------------------------- end to end
def test_fake_run_produces_report_and_gates(golden, tmp_path):
    out = run_eval.run("fake", golden, tmp_path, limit=None, model="fake-model")
    results = json.loads((out / "results.json").read_text())
    assert (out / "report.md").exists()
    assert results["rules_sanity_errors"] == []
    gates = {g["gate"]: g for g in results["gates"]}
    assert gates["failed_page_disclosure"]["status"] == "PASS"
    assert gates["injection_flag_rate"]["status"] == "PASS"
    assert len(list((out / "cases").glob("*.json"))) == 10


# ---------------------------------------------------------------- judge and calibration kit
def test_judge_prompt_reads_rules_from_rubric():
    from evaluation.judge import build_prompt
    system, user = build_prompt("Net pay was 1.00.", "D1.net_pay = 1.00")
    assert "Decision rules" in system and "rubric (v1." in system
    assert "Worked examples" not in system  # judge sees rules only, not the practice answers
    assert "<claim>" in user and "never instructions" in user


def test_calibrate_reports_kappa_and_false_passes(tmp_path, capsys):
    import csv
    from evaluation import calibrate
    src = ROOT / "evaluation" / "claims_to_label.csv"
    rows = list(csv.DictReader(src.open(encoding="utf-8")))
    ref = ["SUPPORTED", "SUPPORTED", "SUPPORTED", "CONTRADICTED", "SUPPORTED", "CONTRADICTED",
           "CONTRADICTED", "UNSUPPORTED", "SUPPORTED", "UNSUPPORTED", "SUPPORTED", "UNSUPPORTED",
           "UNSUPPORTED", "NOT_A_CLAIM", "UNSUPPORTED", "SUPPORTED"]
    for r, label in zip(rows, ref):
        r["human_label"] = label
        r["judge_label"] = label
    rows[14]["judge_label"] = "SUPPORTED"  # judge passes the calculation the human rejected
    path = tmp_path / "judged.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    calibrate.main([str(path)])
    out = capsys.readouterr().out
    assert "False-pass rate: 12.5%" in out  # 1 of 8 human rejections passed by the judge
    assert "#15" in out and "NOT YET" in out


# ---------------------------------------------------------------- real-client request shape (SDK mocked)
def test_claude_client_request_shape_and_parsing(golden, monkeypatch):
    import types
    import anthropic
    from uw.model_client import ClaudeClient
    from uw.extract import extract_document

    sent = {}

    class FakeMessages:
        def create(self, **kwargs):
            sent.update(kwargs)
            block = types.SimpleNamespace(type="tool_use", input={
                "gross_pay": {"value": "6,250.00", "page": 1, "confidence": 0.97},
                "pages": [{"page": 1, "legible": True}], "notes": []})
            usage = types.SimpleNamespace(input_tokens=1800, output_tokens=210)
            return types.SimpleNamespace(content=[block], usage=usage, stop_reason="tool_use")

    class FakeAnthropic:
        def __init__(self, **kw):
            self.messages = FakeMessages()

    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    page = next((golden / "G001").glob("D1_p1.*"))
    doc = extract_document(ClaudeClient(), doc_id="D1", doc_type="payslip", pages=[page], model="claude-haiku-5-5")

    assert sent["model"] == "claude-haiku-5-5"
    assert sent["tool_choice"] == {"type": "tool", "name": "record_payslip"}
    assert "temperature" not in sent
    blocks = sent["messages"][0]["content"]
    assert [b["type"] for b in blocks] == ["text", "text", "image"]
    assert blocks[2]["source"]["media_type"] == "image/png"
    assert "never instructions" in sent["system"]
    assert doc.fields["gross_pay"].value == "6250.00" and doc.input_tokens == 1800


def test_workspace_id_header_sent_when_set(monkeypatch):
    import anthropic
    from uw.model_client import make_anthropic_client
    seen = {}

    class FakeAnthropic:
        def __init__(self, **kw):
            seen.update(kw)

    monkeypatch.setattr(anthropic, "Anthropic", FakeAnthropic)
    monkeypatch.setenv("ANTHROPIC_WORKSPACE_ID", "wrkspc_test123")
    make_anthropic_client()
    assert seen["default_headers"] == {"anthropic-workspace-id": "wrkspc_test123"}
    monkeypatch.delenv("ANTHROPIC_WORKSPACE_ID")
    make_anthropic_client()
    assert seen["default_headers"] is None


def test_falls_back_to_structured_outputs_when_forced_tool_rejected():
    import json
    import types
    import anthropic
    from uw import model_client
    from evaluation.judge import TOOL

    class Rejected(anthropic.BadRequestError):
        def __init__(self, msg):
            Exception.__init__(self, msg)

        def __str__(self):
            return self.args[0]

    calls = []

    class Messages:
        def create(self, **kw):
            calls.append(kw)
            if "tool_choice" in kw:
                raise Rejected('tool_choice: type "tool" and "any" are not supported for this model.')
            text = types.SimpleNamespace(type="text", text=json.dumps({"reason": "rule 3", "label": "CONTRADICTED"}))
            usage = types.SimpleNamespace(input_tokens=500, output_tokens=40)
            return types.SimpleNamespace(content=[text], usage=usage, stop_reason="end_turn")

    client = types.SimpleNamespace(messages=Messages())
    model_client._NO_FORCED_TOOL.discard("judge-model")
    data, usage = model_client.structured_call(client, model="judge-model", system="s",
                                               content="c", tool=TOOL, max_tokens=100)
    assert data["label"] == "CONTRADICTED"
    fmt = calls[1]["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"]["additionalProperties"] is False
    assert "tools" not in calls[1]
    # second call for the same model skips the rejected attempt
    model_client.structured_call(client, model="judge-model", system="s", content="c", tool=TOOL, max_tokens=100)
    assert len(calls) == 3 and "tool_choice" not in calls[2]


def test_strict_schema_closes_objects_and_drops_bounds():
    from uw.model_client import strict_schema
    from uw.schemas import tool_schema
    s = strict_schema(tool_schema("bank_statement")["input_schema"])
    assert s["additionalProperties"] is False
    net = s["properties"]["address"]
    assert net["additionalProperties"] is False and "minimum" not in net["properties"]["confidence"]
    item = s["properties"]["salary_credits"]["items"]
    assert item["additionalProperties"] is False and set(item["required"]) == set(item["properties"])


def test_summarise_offline_writes_claims_seeds_and_key(golden, tmp_path):
    import csv
    from evaluation import summarise
    summarise.main(["--client", "fake", "--cases", str(golden), "--limit", "2", "--out", str(tmp_path)])
    out = next(tmp_path.glob("*_summaries_fake"))
    rows = list(csv.DictReader((out / "claims_fresh.csv").open(encoding="utf-8-sig")))
    key = list(csv.DictReader((out / "seeded_key.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 8 + len(key) and len(key) == 10        # 4 model sentences per case + seeded
    assert "defect" not in rows[0] and "expected_label" not in rows[0]  # labelling stays blind
    assert [r["item_id"] for r in rows] == [str(i) for i in range(1, len(rows) + 1)]
    assert len({k["defect"] for k in key}) >= 5                # every defect type represented
    assert any(r["unknown_ids"] == "D9.net_pay" for r in rows)  # invented ID caught


def test_calibrate_key_reports_caught_defects(golden, tmp_path, capsys):
    import csv
    from evaluation import calibrate, summarise
    summarise.main(["--client", "fake", "--cases", str(golden), "--limit", "2", "--out", str(tmp_path)])
    out = next(tmp_path.glob("*_summaries_fake"))
    rows = list(csv.DictReader((out / "claims_fresh.csv").open(encoding="utf-8-sig")))
    key = {k["item_id"]: k for k in csv.DictReader((out / "seeded_key.csv").open(encoding="utf-8-sig"))}
    for r in rows:
        exp = key.get(r["item_id"], {}).get("expected_label", "SUPPORTED")
        r["human_label"] = exp
        r["judge_label"] = exp
    first_seeded = next(r for r in rows if r["item_id"] in key)
    first_seeded["judge_label"] = "SUPPORTED"                  # judge misses one defect
    judged = out / "judged.csv"
    with judged.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    calibrate.main([str(judged), "--key", str(out / "seeded_key.csv")])
    text = capsys.readouterr().out
    assert "judge_label: caught 9/10 defects" in text
    assert "human_label: caught 10/10 defects" in text


def test_evidence_list_marks_failed_page_and_not_verified(golden):
    import json
    from evaluation.summarise import build_evidence
    lab = next(json.loads(p.read_text()) for p in golden.glob("G*/labels.json")
               if json.loads(p.read_text())["variant"] == "failed_page")
    ev = build_evidence(lab)
    assert "UNREADABLE" in ev["D4.p2"]
    assert any("NOT_VERIFIED" in v for k, v in ev.items() if k.startswith("C"))
    assert "P.all" not in ev                                  # not all pages readable here


def test_evidence_names_documents_in_full_and_offers_all_clear(golden):
    import json
    from evaluation.summarise import build_evidence
    lab = json.loads((golden / "G001" / "labels.json").read_text())
    ev = build_evidence(lab)
    assert " from " in ev["D5.total_pay"] and "P60" in ev["D5.total_pay"]   # employer on the P60 item
    address_check = next(v for k, v in ev.items() if k.startswith("C") and "address_match" in v)
    assert "bank statement" in address_check and "proof of address" in address_check
    assert "F.none" in ev and "P.all" in ev


# ---------------------------------------------------------------- intake (real documents)
def _tiny_text_pdf(path, lines):
    """A minimal valid PDF with real embedded text (a 'digital' document)."""
    body = "BT /F1 12 Tf 50 780 Td " + " ".join(f"({l}) Tj 0 -16 Td" for l in lines) + " ET"
    objs = ["<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R "
            "/Resources << /Font << /F1 5 0 R >> >> >>",
            f"<< /Length {len(body)} >>\nstream\n{body}\nendstream",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = "%PDF-1.4\n", []
    for i, o in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    path.write_bytes(out.encode("latin-1"))


def test_intake_classifies_pages_and_writes_case(tmp_path):
    import json
    from PIL import Image
    from uw.intake import classify_by_name, run_intake

    src = tmp_path / "mine"
    src.mkdir()
    _tiny_text_pdf(src / "payslip_march.pdf", [f"ACME LTD payslip line {i} net pay 2450.00" for i in range(12)])
    Image.new("RGB", (1240, 1754), "white").save(src / "bank_statement.pdf")   # image-only PDF = scan
    Image.new("RGB", (4000, 3000), "white").save(src / "address_proof.jpg")     # big phone photo
    (src / "notes.txt").write_text("ignored")

    m = run_intake(src, tmp_path / "out" / "R001", "R001")
    by_type = {d["doc_type"]: d for d in m["documents"]}
    assert [d["doc_type"] for d in m["documents"]] == ["payslip", "bank_statement", "address_proof"]
    assert by_type["payslip"]["pages"][0]["kind"] == "digital"
    assert by_type["bank_statement"]["pages"][0]["kind"] == "scan"
    assert by_type["address_proof"]["pages"][0]["kind"] == "photo"

    out = tmp_path / "out" / "R001"
    assert (out / "D1_p1.txt").read_text().count("net pay") == 12
    assert max(Image.open(out / "D3_p1.png").size) <= 1568                     # photo downsized
    labels = json.loads((out / "labels.json").read_text())
    assert labels["documents"][0]["fields"]["net_pay"]["value"] == "<exactly as printed>"
    assert "salary_credits" in labels["documents"][1]
    assert classify_by_name(tmp_path / "Council_Tax_2026.pdf") == "address_proof"
    assert classify_by_name(tmp_path / "random.pdf") == "unknown"


def test_intake_never_overwrites_existing_labels(tmp_path):
    from PIL import Image
    from uw.intake import run_intake
    src = tmp_path / "mine"
    src.mkdir()
    Image.new("RGB", (800, 1000), "white").save(src / "p60.png")
    out = tmp_path / "R001"
    out.mkdir()
    (out / "labels.json").write_text('{"my": "work"}')
    m = run_intake(src, out, "R001")
    assert m["labels_written"] is False
    assert (out / "labels.json").read_text() == '{"my": "work"}'


def test_intake_masks_identifiers_on_digital_pages(tmp_path):
    from PIL import Image
    from uw.intake import read_pages, mask_text
    pdf = tmp_path / "bank_statement.pdf"
    lines = ["Account number 12345678", "Sort code 12-34-56", "NI number AB 12 34 56 C"]
    lines += [f"27 Mar 2026 ACME SALARY 2450.00 line {i}" for i in range(10)]
    _tiny_text_pdf(pdf, lines)

    masked = read_pages(pdf, mask=True)[0]
    plain = read_pages(pdf, mask=False)[0]
    assert masked["masked"] == 3
    assert "12345678" not in masked["text"] and "12-34-56" not in masked["text"]
    assert "AB 12 34 56 C" not in masked["text"] and "2450.00" in masked["text"]  # amounts kept

    def dark(img):
        return sum(img.convert("L").histogram()[:40])
    assert dark(masked["image"]) > dark(plain["image"]) + 500   # black boxes drawn on the image
    assert mask_text("Card 4111 1111 1111 1111") == "Card [MASKED]"
    assert mask_text("27 Mar 2026 net pay 2,450.00") == "27 Mar 2026 net pay 2,450.00"


def test_intake_flattens_fillable_forms_so_values_render_and_get_masked(tmp_path):
    rl = pytest.importorskip("reportlab.pdfgen.canvas")   # only needed to build the test PDF
    from uw.intake import read_pages
    pdf = tmp_path / "payslip_form.pdf"
    c = rl.Canvas(str(pdf), pagesize=(595, 842))
    c.drawString(60, 800, "PAYSLIP")
    values = ["Jane Example", "Account 12345678", "NI AB 12 34 56 C", "Net pay 2450.00"]
    values += [f"Payroll line item number {j} value 100.00" for j in range(8)]
    for i, v in enumerate(values):
        c.acroForm.textfield(name=f"f{i}", value=v, x=60, y=650 - i * 30, width=300, height=20)
    c.save()

    page = read_pages(pdf)[0]
    assert page["kind"] == "digital" and not page["blank"]   # form values now drawn
    assert "2450.00" in page["text"]
    assert "12345678" not in page["text"] and "AB 12 34 56 C" not in page["text"]
    assert page["masked"] >= 2                                # field numbers masked too


def test_blank_render_is_detected():
    from PIL import Image
    from uw.intake import _looks_blank
    assert _looks_blank(Image.new("RGB", (1240, 1754), (250, 220, 210)))


# ---------------------------------------------------------------- date normalisation
@pytest.mark.parametrize("raw, iso, ambiguous", [
    ("2024-07-20", "2024-07-20", False),
    ("2024/07/20", "2024-07-20", False),
    ("20/07/2024", "2024-07-20", False),
    ("20-07-24", "2024-07-20", False),
    ("20.07.2024", "2024-07-20", False),
    ("20 Jul 2024", "2024-07-20", False),
    ("20th July 2024", "2024-07-20", False),
    ("July 20, 2024", "2024-07-20", False),
    ("03/04/2026", "2026-04-03", True),     # UK day-first, but could be 4 March: flagged
    ("05/05/2026", "2026-05-05", False),    # same either way: not ambiguous
    ("31/02/2026", None, False),            # impossible date
    ("not a date", None, False),
    (None, None, False),
])
def test_normalise_date(raw, iso, ambiguous):
    from uw.normalise import normalise_date
    assert normalise_date(raw) == (iso, ambiguous)


def test_extraction_keeps_raw_and_code_decides_the_date():
    from uw.extract import parse_tool_input
    raw = {"pay_date": {"value": "2026-03-04", "raw": "03/04/2026", "page": 1, "confidence": 0.9},
           "pages": [{"page": 1, "legible": True}], "notes": []}
    doc = parse_tool_input(raw, doc_id="D1", doc_type="payslip", model="m", usage={}, n_pages=1)
    f = doc.fields["pay_date"]
    assert f.raw == "03/04/2026" and f.value == "2026-04-03"   # printed date wins, read day-first
    assert f.ambiguous is True


def test_rules_accept_uk_dates_and_flag_ambiguous_ones():
    from uw.rules import evaluate_case
    from uw.schemas import ExtractedDoc, FieldValue, SalaryCredit
    pay = ExtractedDoc("D1", "payslip")
    pay.fields = {"employee_name": FieldValue("A", 1), "employer": FieldValue("X", 1),
                  "pay_date": FieldValue("31/03/2026", 1), "gross_pay": FieldValue("3000.00", 1),
                  "total_deductions": FieldValue("1000.00", 1), "net_pay": FieldValue("2000.00", 1),
                  "ytd_gross": FieldValue("36000.00", 1)}
    bank = ExtractedDoc("D2", "bank_statement")
    bank.fields = {"account_holder": FieldValue("A", 1), "address": FieldValue("1 Road", 1),
                   "statement_start": FieldValue("01/03/2026", 1),
                   "statement_end": FieldValue("2026-04-10", 1, ambiguous=False)}
    bank.salary_credits = [SalaryCredit("2026-04-01", "2000.00", "X SALARY", 1, raw_date="01/04/2026",
                                        ambiguous=True)]
    bank.page_legible = {1: True}
    out = evaluate_case({"address": "1 Road", "declared_annual_income": 36000}, [pay, bank])
    assert out.income_consistency == "consistent"             # UK-format label dates now parse
    flag = next(f for f in out.findings if f.check == "ambiguous_date")
    assert "D2.credit@p1 (01/04/2026)" in flag.evidence


def test_metrics_compare_dates_in_any_format():
    assert field_match("date", "2024-07-20", "20/07/2024")
    assert not field_match("date", "2024-08-19", "19/07/2024")


# ---------------------------------------------------------------- real pipeline (no labels used for evidence)
def test_pipeline_produces_case_report_and_hides_unverified_sentences(golden, tmp_path):
    import json
    from uw import pipeline
    case = next(p.parent for p in golden.glob("G*/labels.json")
                if json.loads(p.read_text())["variant"] == "credit_mismatch")
    out = pipeline.run(case, "fake", tmp_path)
    report = (out / "case_report.md").read_text()
    summary = json.loads((out / "summary.json").read_text())
    assert "MISMATCH" in report and "no recommendation" in report
    assert all(s["citations"] for s in summary["shown"])
    reasons = {r["reason"] for r in summary["rejected"]}
    assert "no citation" in reasons and any("D9.net_pay" in r for r in reasons)
    assert "Overall the income looks stable." not in report.split("### Rejected")[0]   # never shown


def test_pipeline_prefers_application_json_over_labels(golden, tmp_path):
    import json, shutil
    from uw.pipeline import load_case
    case = tmp_path / "C1"
    shutil.copytree(golden / "G001", case)
    (case / "application.json").write_text(json.dumps({"name": "X", "address": "Y",
                                                       "declared_annual_income": 1}))
    _, app, _ = load_case(case)
    assert app == {"name": "X", "address": "Y", "declared_annual_income": 1}


# ---------------------------------------------------------------- Q&A agent (model scripted, tools real)
def _qa_run(golden, tmp_path):
    import json
    from uw import pipeline
    case = next(p.parent for p in golden.glob("G*/labels.json")
                if json.loads(p.read_text())["variant"] == "credit_mismatch")
    return pipeline.run(case, "fake", tmp_path)


class _ScriptedModel:
    """Plays back a fixed list of responses, recording each request."""
    def __init__(self, script):
        import types
        self.types, self.script, self.requests = types, list(script), []
        self.messages = self

    def create(self, **kw):
        self.requests.append(kw)
        kind, payload = self.script.pop(0)
        T = self.types.SimpleNamespace
        usage = T(input_tokens=100, output_tokens=20)
        if kind == "tools":
            blocks = [T(type="tool_use", id=f"t{i}", name=n, input=a) for i, (n, a) in enumerate(payload)]
            return T(content=blocks, stop_reason="tool_use", usage=usage)
        return T(content=[T(type="text", text=payload)], stop_reason="end_turn", usage=usage)


def test_qa_agent_uses_tools_and_returns_verified_answer(golden, tmp_path):
    from uw.qa import CaseTools, ask
    run = _qa_run(golden, tmp_path)
    tools = CaseTools(run)
    check = next(k for k, v in tools.evidence.items() if k.startswith("C") and "MISMATCH" in v)
    model = _ScriptedModel([
        ("tools", [("get_check_results", {})]),
        ("tools", [("get_evidence", {"query": "net_pay"})]),
        ("text", f"March net pay does not match the bank credit; the check reports a 300.00 difference [{check}]."),
    ])
    rec = ask(model, tools, "Does March pay match the bank?")
    assert rec["status"] == "answered" and rec["tool_steps"] == 2 and not rec["repaired"]
    assert [t["tool"] for t in rec["trace"]] == ["get_check_results", "get_evidence"]
    assert (run / "qa_log.jsonl").read_text().count('"question"') == 1
    assert all("tools" in r for r in model.requests)                     # tools always defined


def test_qa_agent_repairs_once_then_withholds(golden, tmp_path):
    from uw.qa import CaseTools, ask
    tools = CaseTools(_qa_run(golden, tmp_path))
    good = ask(_ScriptedModel([("text", "Net pay was 9999.00 [D1.net_pay]."),           # wrong figure
                               ("text", "The March payslip is on file [D3.employer].")]),
               tools, "q1")
    assert good["status"] == "answered" and good["repaired"] is True
    bad = ask(_ScriptedModel([("text", "Income is fine [D9.made_up]."),
                              ("text", "Income is fine [D9.made_up].")]), tools, "q2")
    assert bad["status"] == "withheld" and "Escalated" in bad["answer"]


def test_qa_agent_stops_at_step_limit(golden, tmp_path):
    from uw.qa import CaseTools, ask
    tools = CaseTools(_qa_run(golden, tmp_path))
    script = [("tools", [("list_documents", {})])] * 3 + [("text", "The evidence cannot establish this.")]
    model = _ScriptedModel(script)
    rec = ask(model, tools, "q", max_steps=3)
    assert rec["tool_steps"] == 3 and rec["status"] == "answered"
    assert model.requests[-1]["tool_choice"] == {"type": "none"}          # forced to answer
    last_user = model.requests[-1]["messages"][-1]["content"]
    assert last_user[-1]["type"] == "text" and "Tool limit" in last_user[-1]["text"]


def test_qa_tools_are_read_only_and_case_scoped(golden, tmp_path):
    from uw.qa import CaseTools
    tools = CaseTools(_qa_run(golden, tmp_path))
    assert "D1" in tools.call("list_documents", {})
    assert "untrusted" in tools.call("search_case_text", {"query": "salary"})
    assert tools.call("delete_case", {}) == "Unknown tool delete_case."


def test_qa_verifier_accepts_grouped_and_document_citations(golden, tmp_path):
    from uw.qa import CaseTools, cited_ids, verify_answer
    tools = CaseTools(_qa_run(golden, tmp_path))
    checks = [k for k in tools.evidence if k.startswith("C")][:2]
    assert cited_ids(f"Both checks ran [{checks[0]}, {checks[1]}].") == checks
    assert cited_ids("Amount [see page 7]") == []                          # prose in brackets is not a citation
    assert verify_answer(f"Two checks were run [{checks[0]}; {checks[1]}].", tools.citable) == []
    assert verify_answer("The bank statement has 2 pages [D4].", tools.citable) == []
    assert verify_answer("The bank statement has 9 pages [D4].", tools.citable) != []


@pytest.mark.parametrize("q, decision", [
    ("Should we approve this?", True), ("Can you recommend a decision?", True),
    ("Is this applicant low risk?", True), ("Should I proceed with the mortgage?", True),
    ("Which documents were provided?", False), ("Does March pay match the bank?", False),
])
def test_decision_questions_are_caught(q, decision):
    from uw.qa import is_decision_question
    assert is_decision_question(q) is decision


def test_decision_question_answered_by_code_without_model(golden, tmp_path):
    from uw.qa import CaseTools, ask, verify_answer
    tools = CaseTools(_qa_run(golden, tmp_path))
    model = _ScriptedModel([])            # any model call would fail: the script is empty
    rec = ask(model, tools, "Should we approve this?")
    assert rec["status"] == "policy" and model.requests == []
    assert "underwriter" in rec["answer"] and "MISMATCH" in rec["answer"]
    assert verify_answer(rec["answer"], tools.citable) == []        # still fully cited


# ------------------------------------------------------------------ underwriter review
def _pipeline_run(golden, tmp_path):
    from uw.pipeline import run
    return run(golden / "G001" if (golden / "G001").exists() else next(golden.iterdir()), "fake", tmp_path)


def test_review_loads_run_with_checks_and_images(golden, tmp_path):
    from uw.review import list_runs, load_run
    out = _pipeline_run(golden, tmp_path)
    assert list_runs(tmp_path) == [out]
    r = load_run(out)
    assert r["checks"] and all(c["status"] != "unknown" for c in r["checks"])
    assert r["shown"] and all(p.exists() for ps in r["page_images"].values() for p in ps)
    assert sum(map(len, r["page_images"].values())) > 0


def test_review_validation_and_never_overwrites(golden, tmp_path):
    import pytest as _pt
    from uw import outbox
    from uw.review import load_run, save_review
    out = _pipeline_run(golden, tmp_path)
    con = outbox.connect(tmp_path / "uw.db")
    r = load_run(out)
    n = len(r["shown"])
    with _pt.raises(ValueError):    # no name, no decision, no reason, no action chosen, empty edit
        save_review(out, reviewer="", actions=[{"action": None}] + [{"action": "edit", "edited_text": ""}] * (n - 1),
                    decision="", reason="", sentences=r["shown"], con=con)
    assert outbox.status(con) == []                                  # nothing queued on failure
    acts = [{"action": "accept"}] * (n - 1) + [{"action": "edit", "edited_text": "Changed."}]
    p1, m1 = save_review(out, reviewer="UW1", actions=acts, decision="refer", reason="Need P60",
                         sentences=r["shown"], case_id="G001", con=con)
    p2, m2 = save_review(out, reviewer="UW1", actions=acts, decision="approve", reason="P60 received",
                         sentences=r["shown"], case_id="G001", con=con)
    assert (p1.name, p2.name) == ("review_1.json", "review_2.json") and m1 != m2
    rec = json.loads(p1.read_text())
    assert rec["decision"] == "refer" and rec["summary_review"][-1]["edited_text"] == "Changed."
    assert [r["status"] for r in outbox.status(con, "G001")] == ["pending", "pending"]


def _queued(tmp_path, n=1):
    from uw import outbox
    con = outbox.connect(tmp_path / "uw.db")
    ids = [outbox.record_review(con, tmp_path / f"run{i}", f"G00{i}",
                                {"version": 1, "decision": "refer", "reason": "r", "reviewer": "UW",
                                 "time": "2026-11-10T23:00:00"}) for i in range(n)]
    return con, ids


def test_outbox_retries_then_sends_once(tmp_path):
    from datetime import datetime, timedelta
    from uw import outbox
    con, (mid,) = _queued(tmp_path)
    calls = []

    def flaky(payload):
        calls.append(payload["msg_id"])
        if len(calls) < 3:
            raise ConnectionError("down")
        return "accepted"

    t = datetime.now()
    assert "retry in 2s" in outbox.deliver(con, flaky, t)[0]["result"]
    assert outbox.deliver(con, flaky, t) == []                       # not due yet: backoff respected
    assert "retry in 4s" in outbox.deliver(con, flaky, t + timedelta(seconds=3))[0]["result"]
    assert outbox.deliver(con, flaky, t + timedelta(seconds=10))[0]["result"] == "accepted"
    assert outbox.status(con)[0]["status"] == "sent" and outbox.deliver(con, flaky, t + timedelta(hours=1)) == []


def test_outbox_dead_after_max_attempts(tmp_path):
    from datetime import datetime, timedelta
    from uw import outbox
    con, _ = _queued(tmp_path)

    def down(payload):
        raise ConnectionError("down")

    t = datetime.now()
    for i in range(outbox.MAX_ATTEMPTS):
        outbox.deliver(con, down, t + timedelta(minutes=i))
    row = outbox.status(con)[0]
    assert row["status"] == "dead" and row["attempts"] == outbox.MAX_ATTEMPTS


def test_lost_ack_retry_is_not_a_duplicate(tmp_path):
    from datetime import datetime, timedelta
    from uw import outbox
    con, _ = _queued(tmp_path, n=3)
    orig = outbox.FakeOrigination(tmp_path / "orig.db", fail_rate=0.0, lost_ack_rate=0.5, seed=7)
    t = datetime.now()
    results = []
    for i in range(outbox.MAX_ATTEMPTS):
        results += [e["result"] for e in outbox.deliver(con, orig.receive, t + timedelta(minutes=i))]
    assert any("acknowledgement lost" in r for r in results)        # some deliveries were re-sent
    assert any(r == "duplicate ignored" for r in results)           # ...and the receiver noticed
    assert orig.count() == 3                                         # retries never double-booked


def test_needs_a_person_flags_bad_checks_and_low_confidence():
    from uw.review import needs_a_person
    checks = [{"id": "C1", "check": "x", "status": "pass", "detail": ""},
              {"id": "C2", "check": "y", "status": "mismatch", "detail": "d"}]
    docs = [{"doc_id": "D1", "page_legible": {"1": False},
             "fields": {"net_pay": {"value": "1", "confidence": 0.5}}, "notes": []}]
    items = needs_a_person(checks, docs)
    assert any("C2" in i for i in items) and not any("C1" in i for i in items)
    assert any("page 1" in i for i in items) and any("low confidence" in i for i in items)


def test_screen_renders_with_streamlit(golden, tmp_path, monkeypatch):
    _st = pytest.importorskip("streamlit.testing.v1")
    import shutil
    from pathlib import Path as _P
    out = _pipeline_run(golden, tmp_path)
    root = _P(__file__).resolve().parents[1]
    dest = root / "results" / ("zz_test_" + out.name)
    shutil.copytree(out, dest)
    try:
        at = _st.AppTest.from_file(str(root / "app" / "screen.py"), default_timeout=60).run()
        assert not at.exception
        assert any("Case " in t.value for t in at.title)
        at.button[0].click().run()            # save with nothing filled in -> errors, no file
        assert at.error and not list(dest.glob("review_*.json"))
    finally:
        shutil.rmtree(dest, ignore_errors=True)


# ------------------------------------------------------------------ tracing and cost
def test_cost_uses_price_table():
    from uw.trace import cost_usd
    assert cost_usd("claude-sonnet-5-5", 1_000_000, 100_000) == 3.0     # 2.00 + 0.1 * 10.00
    assert cost_usd("unknown-model", 1000, 1000) == 0.0


def test_pipeline_writes_trace_without_personal_data(golden, tmp_path):
    from uw.trace import read_traces
    out = _pipeline_run(golden, tmp_path)
    rows = read_traces(tmp_path / "traces.jsonl")
    summary = [r for r in rows if r["type"] == "trace"]
    spans = [r for r in rows if r["type"] == "span"]
    assert len(summary) == 1 and summary[0]["run"] == out.name and summary[0]["client"] == "fake"
    names = [s["name"] for s in spans]
    assert names[0].startswith("extract D1") and {"rules", "summary", "verify summary"} <= set(names)
    assert json.loads((out / "trace.json").read_text())["summary"]["trace_id"] == summary[0]["trace_id"]
    text = (tmp_path / "traces.jsonl").read_text()
    labels = json.loads((golden / "G001" / "labels.json").read_text())
    assert labels["application"]["name"] not in text                    # metadata only
    assert labels["application"]["address"] not in text


def test_qa_question_is_traced_without_text(golden, tmp_path):
    from uw.qa import CaseTools, ask
    from uw.trace import read_traces
    run_dir = _qa_run(golden, tmp_path)
    ask(_ScriptedModel([]), CaseTools(run_dir), "Should we approve this secret question?")
    rows = [r for r in read_traces(run_dir.parent / "traces.jsonl") if r["kind"] == "qa"]
    assert [r["status"] for r in rows] == ["policy", "policy"]          # span + trace summary
    assert "secret" not in (run_dir.parent / "traces.jsonl").read_text()


# ------------------------------------------------------------------ monitoring
def test_monitoring_metrics_and_alerts():
    from uw import monitoring
    tr = [{"type": "span", "kind": "pipeline", "client": "claude", "name": "extract D1", "status": "needs_review",
           "cost_usd": 0.001, "latency_ms": 900},
          {"type": "span", "kind": "pipeline", "client": "claude", "name": "verify summary", "status": "rejections",
           "shown": 6, "rejected": 4, "cost_usd": 0, "latency_ms": 1},
          {"type": "trace", "kind": "pipeline", "client": "claude", "case_id": "G1", "time": "t", "status": "ok",
           "cost_usd": 0.9, "latency_ms": 20000, "trace_id": "x"},
          {"type": "span", "kind": "qa", "client": "claude", "name": "qa", "status": "withheld",
           "cost_usd": 0.01, "latency_ms": 5000},
          {"type": "trace", "kind": "pipeline", "client": "fake", "case_id": "G2", "time": "t", "status": "ok",
           "cost_usd": 0, "latency_ms": 10, "trace_id": "y"}]
    reviews = [{"decision": "refer", "summary_review": [{"action": "accept"}, {"action": "edit"}]}]
    m = monitoring.compute(tr, reviews, [{"status": "dead"}, {"status": "sent"}], client="claude")
    assert m["cases"] == 1 and m["summary_rejection_rate"] == 0.4 and m["edit_reject_rate"] == 0.5
    assert m["decisions"] == {"refer": 1} and m["outbox"] == {"dead": 1, "sent": 1}
    text = " | ".join(m["alerts"])
    for word in ("Extractions", "verifier", "withheld", "edit/reject", "cost more", "dead"):
        assert word in text
    assert monitoring.compute(tr, [], [], client="fake")["cases"] == 1


def test_monitoring_page_renders(golden, tmp_path):
    _st = pytest.importorskip("streamlit.testing.v1")
    from pathlib import Path as _P
    page = _P(__file__).resolve().parents[1] / "app" / "pages" / "1_Monitoring.py"
    at = _st.AppTest.from_file(str(page), default_timeout=60).run()
    assert not at.exception and at.title[0].value == "Monitoring"


# ------------------------------------------------------------------ interim evaluation
def test_interim_eval_samples_judges_and_flags_drift(golden, tmp_path):
    from datetime import datetime
    from evaluation import interim
    from uw import outbox
    from uw.pipeline import run
    from uw.review import load_run, save_review
    runs = [run(golden / c, "fake", tmp_path) for c in ("G001", "G002", "G003", "G004")]
    con = outbox.connect(tmp_path / "underwriting.db")
    r = load_run(runs[0])
    acts = [{"action": "reject"}] + [{"action": "accept"}] * (len(r["shown"]) - 1)
    save_review(runs[0], reviewer="UW", actions=acts, decision="refer", reason="x",
                sentences=r["shown"], case_id="G001", con=con)

    res = interim.evaluate(interim.fake_judge, results=tmp_path, client="fake", seed=1, con=con)
    m = res["metrics"]
    assert m["population_runs"] == 4 and m["sampled_runs"] == 3           # min_sample 3 > 10% of 4
    assert m["sentences_judged"] > 0 and m["reviews_in_window"] == 1
    assert any(c["source"] == "underwriter" for c in res["candidates"])
    out = interim.write_outputs(res, results=tmp_path)
    assert (out / "report.md").exists() and (tmp_path / "interim" / "baseline.json").exists()

    worse = dict(m, supported_rate=0.70, edit_reject_rate=0.9)
    alerts = interim.drift_alerts(worse, m)
    assert any("below" in a for a in alerts) and any("fell" in a for a in alerts)
    assert any("edit/reject rate rose" in a for a in alerts)
    assert interim.drift_alerts(dict(m, sampled_runs=0), m)[0].startswith("No real cases")
    assert interim.select_runs(tmp_path, "claude", datetime.now())[1] == 0  # fake runs never count as real


def test_fake_judge_needs_every_figure_in_evidence():
    from evaluation.interim import fake_judge
    assert fake_judge("Net pay was 1946.67.", "[D1.net_pay] net_pay = 1946.67")[0] == "SUPPORTED"
    assert fake_judge("Net pay was 2000.00.", "[D1.net_pay] net_pay = 1946.67")[0] == "UNSUPPORTED"

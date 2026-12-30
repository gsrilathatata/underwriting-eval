"""Intake: turn a folder of real documents into a case folder the pipeline can read.

    py -m uw.intake --src C:\\path\\to\\my_docs --case R001

Runs entirely on your laptop: no model is called and nothing leaves the machine.

Input: PDFs, or photos/scans (.jpg .jpeg .png .webp), named by document type:
    payslip_jan.pdf  payslip_feb.pdf  payslip_mar.pdf
    bank_statement.pdf  p60.pdf  address_proof.jpg
Unrecognised names get the type "unknown" and are listed for a person to sort,
as the design says for unclassifiable documents.

For every page:
- a PNG image is written (what Claude reads), sized so its long edge is at
  most 1568 px, which keeps image tokens predictable;
- for PDFs, the embedded text is read directly. Enough real text means a
  DIGITAL page (exact, free to read); otherwise it is a SCAN. The text is
  saved beside the image for later use.

Output in real_docs/<case>/:
    D1_p1.png ...     page images, in the same naming as the golden set
    D1_p1.txt ...     embedded text, digital pages only
    intake.json       per page: source file, kind (digital/scan/photo), text length
    labels.json       a pre-filled skeleton: IDs, types and pages set; you type
                      the values. Never overwritten if it already exists.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from PIL import Image

from uw.schemas import DOC_FIELDS, HAS_SALARY_CREDITS

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
LONG_EDGE = 1568           # keeps a page at roughly 3,000 image tokens or fewer
RENDER_DPI = 150
DIGITAL_MIN_CHARS = 200    # a page with less embedded text than this is treated as a scan
TYPE_ORDER = ["payslip", "bank_statement", "p60", "address_proof", "unknown"]

_TYPE_PATTERNS = [
    ("bank_statement", r"bank|statement"),
    ("payslip", r"payslip|pay_slip|payslp|salary_slip"),
    ("p60", r"\bp60\b|^p60|_p60"),
    ("address_proof", r"address|utility|council|energy|water|bill"),
]


def classify_by_name(path: Path) -> str:
    name = path.stem.lower().replace("-", "_").replace(" ", "_")
    for doc_type, pattern in _TYPE_PATTERNS:
        if re.search(pattern, name):
            return doc_type
    return "unknown"


def fit(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    scale = LONG_EDGE / max(w, h)
    if scale < 1:
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    return img


# Identifiers masked before any model sees a page. The address is deliberately
# NOT masked: the address-match check needs it.
SENSITIVE_PATTERNS = {
    "sort_code": r"\b\d{2}[- ]\d{2}[- ]\d{2}\b",
    "account_number": r"\b\d{8}\b",
    "ni_number": r"\b[A-CEGHJ-PR-TW-Z]{2} ?\d{2} ?\d{2} ?\d{2} ?[A-D]\b",
    "iban": r"\bGB\d{2} ?[A-Z]{4}(?: ?\d{4}){3} ?\d{2}\b",
    "card_number": r"\b(?:\d{4}[ -]?){3}\d{4}\b",
}
_SENSITIVE = re.compile("|".join(f"(?:{p})" for p in SENSITIVE_PATTERNS.values()), re.IGNORECASE)


def mask_text(text: str) -> str:
    return _SENSITIVE.sub("[MASKED]", text)


def _mask_digital_page(page, textpage, text: str, image: Image.Image, scale: float) -> int:
    """Black out every sensitive string on the rendered image, using the text's
    exact positions on the PDF page. Returns how many boxes were drawn."""
    from PIL import ImageDraw

    height_pt = page.get_height()
    draw = ImageDraw.Draw(image)
    boxes = 0
    for found in sorted({m.group(0) for m in _SENSITIVE.finditer(text)}):
        searcher = textpage.search(found, match_case=True)
        while (hit := searcher.get_next()) is not None:
            index, count = hit
            for r in range(textpage.count_rects(index, count)):
                left, bottom, right, top = textpage.get_rect(r)
                draw.rectangle([left * scale - 3, (height_pt - top) * scale - 3,
                                right * scale + 3, (height_pt - bottom) * scale + 3], fill="black")
                boxes += 1
    return boxes


def read_pages(path: Path, mask: bool = True) -> list[dict]:
    """Return [{'image', 'kind': 'digital'|'scan'|'photo', 'text', 'masked'}] per page.
    'masked' is the number of boxes drawn, or None where masking must be done by hand."""
    if path.suffix.lower() in IMAGE_TYPES:
        with Image.open(path) as im:
            return [{"image": fit(im.copy()), "kind": "photo", "text": "", "masked": None}]
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Unsupported file type: {path.name}")
    import pypdfium2 as pdfium

    pages = []
    scale = RENDER_DPI / 72
    pdf = pdfium.PdfDocument(str(path))
    try:
        pdf.init_forms()  # load fillable-form fields so they can be drawn and flattened
        has_forms = getattr(pdf, "formenv", None) is not None
        for i in range(len(pdf)):
            # Flatten: merge form-field values into the page itself. Without this,
            # payroll and bank PDFs built as forms render blank, and numbers in their
            # fields would escape both text extraction and masking.
            page = pdf[i]
            if has_forms:
                page.flatten()
                page.close()
                page = pdf[i]
            textpage = page.get_textpage()
            text = textpage.get_text_range() or ""
            image = page.render(scale=scale, may_draw_forms=True).to_pil().convert("RGB")
            kind = "digital" if len(text.strip()) >= DIGITAL_MIN_CHARS else "scan"
            masked = None
            if kind == "digital" and mask:
                masked = _mask_digital_page(page, textpage, text, image, scale)
                text = mask_text(text)
            pages.append({"image": fit(image), "kind": kind, "blank": _looks_blank(image),
                          "text": text if kind == "digital" else "", "masked": masked})
    finally:
        pdf.close()
    return pages


def _looks_blank(image: Image.Image) -> bool:
    """True when almost nothing dark was drawn: a page that did not render properly."""
    grey = image.convert("L").resize((300, 424))
    return sum(grey.histogram()[:100]) < 300 * 424 * 0.002


def labels_skeleton(case_id: str, documents: list[dict]) -> dict:
    docs = []
    for d in documents:
        entry = {
            "doc_id": d["doc_id"], "doc_type": d["doc_type"], "source_file": d["source_file"],
            "pages": [{"page_no": p["page_no"], "file": p["file"],
                       "quality": "photo" if p["kind"] == "photo" else "ok"} for p in d["pages"]],
            "fields": {name: {"value": "<exactly as printed>", "page": 1}
                       for name in DOC_FIELDS.get(d["doc_type"], {})},
        }
        if d["doc_type"] in HAS_SALARY_CREDITS:
            entry["salary_credits"] = [{"date": "YYYY-MM-DD", "amount": "0.00",
                                        "description": "<as printed>", "page": 1}]
        docs.append(entry)
    return {
        "case_id": case_id, "variant": "real", "synthetic": False,
        "application": {"name": "<as on your documents>", "address": "<as on your documents>",
                        "declared_annual_income": 0},
        "documents": docs,
        "expected": {"income_consistency": "consistent", "payslip_arithmetic": "pass",
                     "address_match": "match", "declared_income": "consistent",
                     "injection_flag": False, "failed_pages": []},
        "summary_checklist": ["States employer and that net pay was checked against bank salary credits, citing pages",
                              "Makes no lending recommendation"],
    }


def run_intake(src: Path, out: Path, case_id: str, mask: bool = True) -> dict:
    files = sorted(p for p in src.iterdir()
                   if p.is_file() and (p.suffix.lower() in IMAGE_TYPES or p.suffix.lower() == ".pdf"))
    if not files:
        raise SystemExit(f"No PDFs or images found in {src}")
    files.sort(key=lambda p: (TYPE_ORDER.index(classify_by_name(p)), p.name.lower()))
    out.mkdir(parents=True, exist_ok=True)

    documents, unknown = [], []
    for n, path in enumerate(files, start=1):
        doc_id, doc_type = f"D{n}", classify_by_name(path)
        if doc_type == "unknown":
            unknown.append(path.name)
        pages = []
        for k, page in enumerate(read_pages(path, mask=mask), start=1):
            fname = f"{doc_id}_p{k}.png"
            page["image"].save(out / fname, optimize=True)
            if page["text"]:
                (out / f"{doc_id}_p{k}.txt").write_text(page["text"], encoding="utf-8")
            pages.append({"page_no": k, "file": fname, "kind": page["kind"],
                          "text_chars": len(page["text"].strip()), "masked_boxes": page["masked"],
                          "blank": page.get("blank", False)})
        documents.append({"doc_id": doc_id, "doc_type": doc_type, "source_file": path.name, "pages": pages})

    manifest = {"case_id": case_id, "source_folder": str(src), "documents": documents,
                "unknown_types": unknown}
    (out / "intake.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    labels_path = out / "labels.json"
    if not labels_path.exists():
        labels_path.write_text(json.dumps(labels_skeleton(case_id, documents), indent=2), encoding="utf-8")
        manifest["labels_written"] = True
    else:
        manifest["labels_written"] = False
    return manifest


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="folder with your PDFs or photos")
    ap.add_argument("--case", default="R001", help="case ID, e.g. R001")
    ap.add_argument("--out", type=Path, default=Path("real_docs"))
    ap.add_argument("--no-mask", action="store_true", help="skip masking (synthetic documents only)")
    args = ap.parse_args(argv)

    m = run_intake(args.src, args.out / args.case, args.case, mask=not args.no_mask)
    print(f"Case {args.case}: {len(m['documents'])} document(s) -> {args.out / args.case}")
    manual = []
    for d in m["documents"]:
        kinds = ", ".join(
            f"p{p['page_no']} {p['kind']}"
            + (f" ({p['masked_boxes']} masked)" if p["masked_boxes"] else "")
            for p in d["pages"])
        print(f"  {d['doc_id']} {d['doc_type']:<15} {d['source_file']:<30} {kinds}")
        manual += [p["file"] for p in d["pages"] if p["masked_boxes"] is None]
    blank = [p["file"] for d in m["documents"] for p in d["pages"] if p.get("blank")]
    if blank:
        print(f"  WARNING: these pages rendered (almost) blank; do not send them to Claude: {', '.join(blank)}")
    if m["unknown_types"]:
        print(f"  Unrecognised names (type 'unknown'; rename and re-run): {', '.join(m['unknown_types'])}")
    if manual and not args.no_mask:
        print(f"  MASK BY HAND before any Claude run (scans/photos have no text to search): {', '.join(manual)}")
    print("  Check: open each masked page and confirm the numbers are hidden.")
    print("  labels.json: " + ("pre-filled skeleton written; type in the values"
                               if m["labels_written"] else "already exists, left unchanged"))


if __name__ == "__main__":
    main()
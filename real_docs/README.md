# Your real documents

Git ignores this folder (except this file and the template).

## Layout

One folder per "case", same format as the golden set:

```
real_docs/
  R001/
    D1_p1.png          payslip (redacted)
    D2_p1.png          payslip
    D3_p1.png          payslip
    D4_p1.png          bank statement page 1
    D4_p2.png          bank statement page 2
    D5_p1.png          P60
    D6_p1.png          proof of address
    labels.json        your ground truth, copied from labels_template.json
```

Accepted image types: PNG, JPG, WEBP. For a PDF, export each page as an image first.

## Steps

1. **Redact first.** Black out account number, sort code, NI number and full address on every image. Keep amounts, dates, employer and the layout. Use the same redacted address string in `labels.json`.
2. **Make variants.** Photograph a printed payslip with your phone (skew, shadow) and add it as an extra case with `"quality": "photo"`. That's the realistic test the synthetic set can't give.
3. **Label.** Copy `labels_template.json` into the case folder as `labels.json`, and fill every field value exactly as printed, with its page. Amounts as plain decimals (2450.00), dates as YYYY-MM-DD.
4. **Run:** `py -m evaluation.run_eval --client claude --cases real_docs`
5. **Clean up** the `results\` folder from that run when you've read it: it contains extracted personal values.

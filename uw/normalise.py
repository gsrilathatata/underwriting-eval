"""Deterministic date normalisation: code, not the model, has the last word.

normalise_date("20/07/2024")   -> ("2024-07-20", False)
normalise_date("03/04/2026")   -> ("2026-04-03", True)   # ambiguous: both parts <= 12
normalise_date("20 Jul 2024")  -> ("2024-07-20", False)

UK documents are read day-first. A numeric date whose day and month could be
swapped (both 12 or less, and different) is returned with ambiguous=True so it
can be flagged for a person, instead of silently guessed.
"""

from __future__ import annotations

import re
from datetime import date

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


def _year(y: str) -> int:
    n = int(y)
    return n + 2000 if n < 100 else n


def _make(y: int, m: int, d: int) -> str | None:
    try:
        return date(y, m, d).isoformat()
    except ValueError:
        return None


def normalise_date(raw, day_first: bool = True) -> tuple[str | None, bool]:
    """Return (ISO date or None, ambiguous)."""
    if raw is None:
        return None, False
    s = str(raw).strip()
    if not s:
        return None, False

    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s)            # 2024-07-20, 2024/07/20
    if m:
        return _make(int(m[1]), int(m[2]), int(m[3])), False

    m = re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{2}|\d{4})", s)       # 20/07/2024, 20-07-24
    if m:
        a, b, y = int(m[1]), int(m[2]), _year(m[3])
        d, mo = (a, b) if day_first else (b, a)
        ambiguous = a <= 12 and b <= 12 and a != b
        return _make(y, mo, d), ambiguous

    m = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?[ -]([A-Za-z]{3,9})\.?,?[ -](\d{2}|\d{4})", s)  # 20 Jul 2024
    if m and m[2][:3].lower() in _MONTHS:
        return _make(_year(m[3]), _MONTHS[m[2][:3].lower()], int(m[1])), False

    m = re.fullmatch(r"([A-Za-z]{3,9})\.? (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})", s)               # July 20, 2024
    if m and m[1][:3].lower() in _MONTHS:
        return _make(int(m[3]), _MONTHS[m[1][:3].lower()], int(m[2])), False

    return None, False

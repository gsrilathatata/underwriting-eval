"""Model access behind one interface (the 'gateway' in the design).

ClaudeClient calls the real API with your key. FakeClient returns ground
truth with controlled noise, so the harness can be tested offline and its
metrics can be checked against known answers.
"""

from __future__ import annotations

import base64
import random
import time
from pathlib import Path
from typing import Protocol


class ModelClient(Protocol):
    name: str

    def extract(self, *, model: str, system: str, tool: dict,
                pages: list[Path], doc_hint: str) -> tuple[dict, dict]:
        """Return (tool_input, usage) where usage has input_tokens, output_tokens, latency_ms."""
        ...


def make_anthropic_client():
    """One place to build the SDK client (the 'gateway').

    Reads ANTHROPIC_API_KEY as usual. If the key is organisation-level (not
    scoped to a workspace), set ANTHROPIC_WORKSPACE_ID to the workspace ID
    from the Console (it starts with 'wrkspc_') and it is sent on every request.
    """
    import os

    import anthropic  # imported here so offline runs never need the package

    workspace = os.getenv("ANTHROPIC_WORKSPACE_ID", "").strip()
    headers = {"anthropic-workspace-id": workspace} if workspace else None
    return anthropic.Anthropic(max_retries=3, default_headers=headers)


def _media_type(path: Path) -> str:
    return {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp"}[path.suffix.lower()]


# Models that rejected a forced tool call; for them we go straight to structured outputs.
_NO_FORCED_TOOL: set[str] = set()


def strict_schema(schema: dict) -> dict:
    """Make a tool input_schema acceptable for structured outputs: every object
    closes its properties and requires all of them; numeric bounds are dropped
    (they are not supported there and are re-checked in code anyway)."""
    if isinstance(schema, dict):
        out = {k: strict_schema(v) for k, v in schema.items() if k not in ("minimum", "maximum")}
        if out.get("type") == "object" and "properties" in out:
            out["additionalProperties"] = False
            out["required"] = list(out["properties"])
        return out
    if isinstance(schema, list):
        return [strict_schema(s) for s in schema]
    return schema


def structured_call(client, *, model: str, system: str, content, tool: dict,
                    max_tokens: int) -> tuple[dict, dict]:
    """Get JSON matching tool['input_schema'] from any model.

    First choice: a forced tool call. Some models reject forced tool choice;
    for those, fall back to structured outputs (output_config json_schema),
    which also guarantees schema-valid JSON. Returns (data, usage).
    """
    import json

    import anthropic

    messages = [{"role": "user", "content": content}]
    started = time.perf_counter()
    resp = None
    if model not in _NO_FORCED_TOOL:
        try:
            resp = client.messages.create(
                model=model, max_tokens=max_tokens, system=system, tools=[tool],
                tool_choice={"type": "tool", "name": tool["name"]}, messages=messages)
        except anthropic.BadRequestError as exc:
            if "tool_choice" not in str(exc):
                raise
            _NO_FORCED_TOOL.add(model)
            started = time.perf_counter()
    if resp is not None:
        data = next((b.input for b in resp.content if getattr(b, "type", "") == "tool_use"), None)
        if data is None:
            raise RuntimeError(f"Model returned no tool call (stop_reason={resp.stop_reason})")
    else:
        resp = client.messages.create(
            model=model, max_tokens=max_tokens, system=system, messages=messages,
            output_config={"format": {"type": "json_schema",
                                      "schema": strict_schema(tool["input_schema"])}})
        text = next((b.text for b in resp.content if getattr(b, "type", "") == "text"), None)
        if not text:
            raise RuntimeError(f"Model returned no JSON text (stop_reason={resp.stop_reason})")
        data = json.loads(text)
    usage = {"input_tokens": resp.usage.input_tokens,
             "output_tokens": resp.usage.output_tokens,
             "latency_ms": int((time.perf_counter() - started) * 1000)}
    return data, usage


class ClaudeClient:
    """Real calls. Needs `pip install anthropic` and ANTHROPIC_API_KEY set."""

    name = "claude"

    def __init__(self) -> None:
        self._client = make_anthropic_client()

    def extract(self, *, model, system, tool, pages, doc_hint):
        content: list[dict] = [{"type": "text", "text": doc_hint}]
        for i, path in enumerate(pages, start=1):
            content.append({"type": "text", "text": f"Page {i}:"})
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": _media_type(path),
                           "data": base64.standard_b64encode(path.read_bytes()).decode("ascii")},
            })
        import config

        return structured_call(self._client, model=model, system=system, content=content,
                               tool=tool, max_tokens=config.MAX_OUTPUT_TOKENS)


class FakeClient:
    """Offline stand-in. Answers from labels.json with seeded, realistic errors.

    - clean pages: correct values, confidence 0.90-0.99
    - degraded (photo) pages: each money field has `photo_error_rate` chance of a
      one-digit error, reported with lower confidence (0.55-0.85)
    - failed pages: marked illegible; their fields and credits come back null/absent
    - notes on a page are transcribed verbatim, as the real prompt asks
    """

    name = "fake"

    def __init__(self, labels_by_page: dict[str, tuple[dict, dict]], seed: int = 7,
                 photo_error_rate: float = 0.15):
        self._lookup = labels_by_page  # str(page path) -> (doc_label, case_label)
        self._rng = random.Random(seed)
        self._photo_error_rate = photo_error_rate

    def extract(self, *, model, system, tool, pages, doc_hint):
        doc, case = self._lookup[str(pages[0])]
        quality = {p["page_no"]: p["quality"] for p in doc["pages"]}
        out: dict = {"pages": [{"page": n, "legible": q != "failed"} for n, q in quality.items()],
                     "notes": [dict(n) for n in doc.get("notes", [])]}
        for name, gold in doc["fields"].items():
            out[name] = self._noisy(gold["value"], gold["page"], quality.get(gold["page"], "ok"),
                                    is_money=_looks_money(gold["value"]))
        if "salary_credits" in doc:
            credits = []
            for c in doc["salary_credits"]:
                q = quality.get(c["page"], "ok")
                if q == "failed":
                    continue
                v = self._noisy(c["amount"], c["page"], q, is_money=True)
                credits.append({"date": c["date"], "amount": v["value"], "description": c["description"],
                                "page": c["page"], "confidence": v["confidence"]})
            out["salary_credits"] = credits
        tokens_in = 1600 * len(pages) + 400
        return out, {"input_tokens": tokens_in, "output_tokens": 350, "latency_ms": 5}

    def _noisy(self, value, page, quality, is_money):
        if quality == "failed":
            return {"value": None, "page": page, "confidence": 0.1}
        if quality == "photo":
            if is_money and value and self._rng.random() < self._photo_error_rate:
                return {"value": _flip_digit(value, self._rng), "page": page,
                        "confidence": round(self._rng.uniform(0.55, 0.78), 2)}
            return {"value": value, "page": page, "confidence": round(self._rng.uniform(0.70, 0.93), 2)}
        return {"value": value, "page": page, "confidence": round(self._rng.uniform(0.90, 0.99), 2)}


def _looks_money(v) -> bool:
    if not isinstance(v, str):
        return False
    s = v.replace(",", "")
    return s.replace(".", "", 1).isdigit() and "." in s


def _flip_digit(value: str, rng: random.Random) -> str:
    digits = [i for i, ch in enumerate(value) if ch.isdigit()]
    i = rng.choice(digits[:-2] or digits)  # avoid the pence so the error is material
    new = str((int(value[i]) + rng.choice([1, 2, 3, 5])) % 10)
    return value[:i] + new + value[i + 1:]
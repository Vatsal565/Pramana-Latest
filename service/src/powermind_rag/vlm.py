"""Page-image understanding: NVIDIA Nemotron VL (primary) with Gemini fallback.

Used twice:
- ingestion: full page analysis (summary, OCR text, visual data, tables) as markdown
- query time (visual_fallback node): answer a question from page images
"""

from __future__ import annotations

import base64
import json
import time
from io import BytesIO
from pathlib import Path
from urllib import parse, request
from urllib.error import HTTPError

from PIL import Image

from powermind_rag.graph.retry import is_transient_error


def analysis_prompt(page_number: int, doc_type: str, section: str, context: str) -> str:
    return f"""
Analyze page {page_number} of this document image for retrieval.

Document type: {doc_type}
Section: {section}
Context: {context}

Return markdown only, with exactly these sections:

## Page Summary
- Briefly explain what this page is about.

## OCR Text
- Extract all readable normal text from the page.

## Visual, Chart, And Infographic Data
- Explain charts, graphs, maps, flowcharts, icons, callouts, legends, color labels, arrows, and layout relationships.
- Extract all text embedded inside diagrams, shapes, banners, badges, callouts, arrows, axis ticks, legends, and data labels.
- Convert visible chart or infographic values into text with exact labels, numbers, units, periods, directions, and comparisons.

## Tables
- Recreate every visible table as a valid markdown table.
- Preserve row and column headers, units, footnotes, totals, percentages, currency symbols, and comparison periods.
- If there is no table, write: No table detected.

Rules:
- Do not use outside knowledge.
- Do not calculate values unless the page explicitly shows the calculation.
- If text is unreadable, write [unclear] rather than guessing.
- Keep the result factual and dense for search retrieval.
""".strip()


STRICT_VISUAL_SYSTEM_PROMPT = (
    "You are a precise document intelligence extractor. "
    "Read the page image only. Preserve visible text, numbers, labels, units, "
    "periods, and table relationships exactly as visible. "
    "Extract all numeric and text data from charts, tables, diagrams, footnotes, "
    "infographics, axes, legends, icons, and callouts. "
    "Do not infer missing values, round numbers, normalize formatting, or use outside knowledge."
)

PAGE_ANSWER_SYSTEM = (
    "You answer questions from document page images only. Copy numbers exactly as printed. "
    "Never guess. Cite the page as [pN:image]."
)


FINAL_MARKER = "FINAL ANSWER:"
EVIDENCE_MARKER = "EVIDENCE:"
PAGE_NOT_FOUND = "Not found in the document."


class VLMError(RuntimeError):
    pass


def _jpeg_data(image_path: Path, max_side: int = 1400, quality: int = 80) -> bytes:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side))
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=quality, optimize=True)
        return buffer.getvalue()


def _post_json(url: str, payload: dict, headers: dict, timeout: int) -> dict:
    req = request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise VLMError(f"HTTP {exc.code}: {body[:300]}") from exc


class NvidiaVLM:
    def __init__(self, api_key: str, model: str, base_url: str, timeout: int = 180):
        if not api_key:
            raise VLMError("NVIDIA_API_KEY is required for the page-image VLM.")
        self.api_key, self.model, self.base_url, self.timeout = api_key, model, base_url, timeout

    def generate(self, prompt: str, images: list[Path], system: str | None = None, max_tokens: int = 2048) -> str:
        content = [{"type": "text", "text": prompt}] + [
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(_jpeg_data(p)).decode()},
            }
            for p in images
        ]
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
        data = _post_json(
            f"{self.base_url}/chat/completions",
            {
                "model": self.model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": max_tokens,
                # Nemotron reasons by default; extraction does not need it and it costs tokens + latency.
                "chat_template_kwargs": {"enable_thinking": False},
            },
            {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            self.timeout,
        )
        text = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        if not text.strip():
            raise VLMError(f"NVIDIA {self.model} returned an empty answer.")
        return text.strip()


class GeminiVLM:
    def __init__(self, api_keys: tuple[str, ...], model: str, timeout: int = 180):
        if not api_keys:
            raise VLMError("No Gemini API key configured.")
        self.api_keys, self.model, self.timeout = api_keys, model, timeout

    def generate(self, prompt: str, images: list[Path], system: str | None = None, max_tokens: int = 2048) -> str:
        parts = [{"text": prompt}] + [
            {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(_jpeg_data(p)).decode()}}
            for p in images
        ]
        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens},
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        errors = []
        for key in self.api_keys:  # rotate keys on quota errors
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{parse.quote(self.model)}:generateContent"
            try:
                data = _post_json(
                    url, payload, {"Content-Type": "application/json", "x-goog-api-key": key}, self.timeout
                )
                parts_out = data["candidates"][0]["content"]["parts"]
                return "".join(p.get("text", "") for p in parts_out).strip()
            except (VLMError, KeyError, IndexError) as exc:
                errors.append(str(exc))
        raise VLMError("Gemini failed: " + " | ".join(errors))


class PageVLM:
    """NVIDIA first (one extra try on a transient error); Gemini only when NVIDIA still fails."""

    def __init__(self, primary: NvidiaVLM, fallback: GeminiVLM | None = None, retry_wait: float = 5.0):
        self.primary, self.fallback, self.retry_wait = primary, fallback, retry_wait

    def _primary(self, *args) -> str:
        try:
            return self.primary.generate(*args)
        except Exception as exc:
            if not is_transient_error(exc):
                raise
            time.sleep(self.retry_wait)
            return self.primary.generate(*args)

    def generate(self, prompt: str, images: list[Path], system: str | None = None, max_tokens: int = 2048) -> str:
        args = (prompt, images, system, max_tokens)
        try:
            return self._primary(*args)
        except Exception as nvidia_exc:
            if self.fallback is None:
                raise
            try:
                return self.fallback.generate(*args)
            except Exception as gemini_exc:
                raise VLMError(f"NVIDIA: {str(nvidia_exc)[:200]} | Gemini: {str(gemini_exc)[:200]}") from gemini_exc

    def analyze_page(self, page_image: Path, page_number: int, doc_type: str, section: str, context: str) -> str:
        prompt = analysis_prompt(page_number, doc_type, section, context)
        return self.generate(prompt, [page_image], system=STRICT_VISUAL_SYSTEM_PROMPT, max_tokens=4096)

    def answer_from_pages(self, query: str, pages: list[tuple[int, Path]]) -> str:
        order = ", ".join(f"p{n}" for n, _ in pages)
        prompt = (
            f"The attached images are pages {order}, in that order.\n"
            "Answer the question using only these pages. Be concise: a short table or 1-4 sentences, "
            "with [pN:image] after each fact.\n"
            "The answer must match every qualifier in the question: the person or role, company, metric, "
            "segment and period. A value shown for a different person, role, metric, segment or period is "
            "not the answer, even if it is the closest thing on the page.\n"
            f"Before the final line, write a line starting with '{EVIDENCE_MARKER}' that copies the exact words "
            "from the page that answer the question, including the words that tie the value to what was asked.\n"
            f"End your reply with a line that starts with '{FINAL_MARKER}' followed by the answer. "
            f"If no words on the pages answer the question, write: {EVIDENCE_MARKER} none\n"
            f"{FINAL_MARKER} Not found in the document.\n\nQUESTION: {query}"
        )
        raw = self.generate(prompt, [p for _, p in pages], system=PAGE_ANSWER_SYSTEM, max_tokens=2048)
        return grounded_answer(raw)


def final_answer(raw: str) -> str:
    """The model sometimes writes its reasoning first; keep only what follows the last marker."""
    head, marker, tail = raw.rpartition(FINAL_MARKER)
    return tail.strip() if marker and tail.strip() else raw.strip()


def grounded_answer(raw: str) -> str:
    """Final answer from a page-image reply, kept only when the model quoted evidence for it.

    Without the evidence line the model can return the nearest value on the page for a different
    person, metric or period (an investor-relations email offered as "the CEO's email").
    """
    answer = final_answer(raw)
    if "not found" in answer.lower():
        return PAGE_NOT_FOUND
    head = raw.rpartition(FINAL_MARKER)[0]
    _, marker, evidence = head.rpartition(EVIDENCE_MARKER)
    evidence = evidence.strip().strip('"').strip()
    if not marker or not evidence or evidence.lower().rstrip(".") in {"none", "n/a", "not found"}:
        return PAGE_NOT_FOUND
    return answer

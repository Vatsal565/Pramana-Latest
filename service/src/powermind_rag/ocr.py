"""Table OCR with GLM-OCR running locally in Ollama.

GLM-OCR is a 0.9B document-OCR model. Its task prompt "Table Recognition:"
returns the page's tables (HTML or markdown); body text is already covered by
PyMuPDF, so only tables are kept from OCR.

Decoding is greedy (temperature 0) for exact digits. Greedy decoding can get stuck
on rows of identical cells (e.g. a row of "NA" in the board-outcome ratio table),
and Ollama aborts with "token repeat limit reached". Only then the page is retried
with light seeded sampling, which breaks the loop and stays reproducible.
A repeat penalty was tested and rejected: at 1.03-1.05 it still looped, and at 1.1
it silently dropped the rows after the loop (Net Worth, PAT, EPS).
"""

from __future__ import annotations

from pathlib import Path

from powermind_rag.chunking import extract_tables
from powermind_rag.ollama_client import OllamaClient, OllamaError

LOOP_RETRY_TEMPERATURES = (0.4, 0.6)
SEED = 7


class GlmOcr:
    def __init__(self, client: OllamaClient, model: str = "glm-ocr"):
        self.client = client
        self.model = model

    def _read(self, page_image: Path, temperature: float = 0.0) -> str:
        return self.client.chat(
            self.model,
            "Table Recognition:",
            images=[page_image],
            max_tokens=8192,
            context_tokens=16384,
            temperature=temperature,
            seed=SEED if temperature else None,
        )

    def tables(self, page_image: Path) -> list[str]:
        try:
            return extract_tables(self._read(page_image))
        except OllamaError as exc:
            if "repeat" not in str(exc):
                raise
            last = exc
        for temperature in LOOP_RETRY_TEMPERATURES:
            try:
                return extract_tables(self._read(page_image, temperature))
            except OllamaError as exc:
                if "repeat" not in str(exc):
                    raise
                last = exc
        raise last

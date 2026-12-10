from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

# Each page is the combination of PyMuPDF text + GLM-OCR tables + VLM page analysis,
# split into prose ("text") and table ("table") chunks.
Source = Literal["text", "table"]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<document_id>:c<N>"
    document_id: str
    page_number: int
    source: Source
    text: str
    embedding: list[float] = field(default_factory=list)

    @property
    def label(self) -> str:
        return self.chunk_id.rsplit(":", 1)[-1]


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    page_number: int
    source: str
    text: str
    score: float = 0.0

    @property
    def citation(self) -> str:
        return f"[p{self.page_number}:{self.chunk_id.rsplit(':', 1)[-1]}]"

    @classmethod
    def from_chunk(cls, chunk: Chunk, score: float = 0.0) -> "RetrievedChunk":
        return cls(chunk.chunk_id, chunk.document_id, chunk.page_number, chunk.source, chunk.text, score)


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[RetrievedChunk]
    is_fallback: bool = False
    used_visual_fallback: bool = False
    pages: list[tuple[str, int]] = field(default_factory=list)  # (document_id, page) shown to the VLM
    trace: list[str] = field(default_factory=list)
    verifier_report: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0

"""PDF ingestion: per page, combine three extractions, chunk, embed, index.

    page text      (PyMuPDF)
  + page tables    (GLM-OCR, local in Ollama)
  + page analysis  (NVIDIA Nemotron VL -> Gemini fallback; summary, OCR text,
                    chart/infographic data, tables)
  = one combined page text -> chunks -> qwen3-embedding -> Pinecone (+ local BM25/keyword)

Before chunking, page furniture (letterheads, CIN/address footers, icon alt text) is removed
from the PDF text; every chunk is prefixed with "<document>, page N - <page title>".

OCR and VLM outputs are cached per page (ocr_tables.json, visual_page_analysis.json),
so re-ingesting only re-chunks and re-embeds. Delete a cache file to re-run it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

from powermind_rag.chunking import (
    chunk_page,
    context_header,
    normalize_for_dedupe,
    page_title,
    strip_page_furniture,
)
from powermind_rag.document import document_id_for, extract_page_texts, render_pages
from powermind_rag.schema import Chunk
from powermind_rag.store import save_chunks

Log = Callable[[str], None]


def combined_text(*parts: str) -> str:
    return "\n\n".join(part for part in parts if part and part.strip())


MIN_PDF_TEXT_WORDS = 30
_OCR_SECTION = re.compile(r"^## OCR Text\s*$.*?(?=^## |\Z)", re.M | re.S)


def analysis_for_index(analysis: str, page_text: str) -> str:
    """Drop the VLM's "OCR Text" section when PyMuPDF already has the page's text.

    That section repeats the text layer, and on chart slides it flattens bar values into an
    unlabelled run ("Total Income EBITDA PBT 49,263 17,287 31,976 44,281 ...") that the answer
    model misreads (H1-25 total reported as H1-26). The labelled values are kept in the
    "Visual, Chart, And Infographic Data" section. Image-only slides keep the VLM's OCR text.
    """
    if len(page_text.split()) < MIN_PDF_TEXT_WORDS:
        return analysis
    return _OCR_SECTION.sub("", analysis)


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save(path: Path, data: dict[str, object]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


class Ingestor:
    def __init__(
        self, storage_dir: Path, ocr, vlm, embed: Callable[[list[str]], list[list[float]]], index, log: Log = print
    ):
        self.storage_dir, self.ocr, self.vlm, self.embed, self.index, self.log = (
            storage_dir,
            ocr,
            vlm,
            embed,
            index,
            log,
        )

    def ingest_pdf(
        self,
        pdf_path: Path,
        doc_type: str = "PDF document",
        section: str = "document content",
        context: str | None = None,
    ) -> dict[str, object]:
        document_id = document_id_for(pdf_path)
        context = context or pdf_path.stem.replace("_", " ")
        base = self.storage_dir / document_id
        images = render_pages(pdf_path, base / "pages")
        texts = strip_page_furniture(extract_page_texts(pdf_path), extract_page_texts(pdf_path, sort=False))

        tables = self._per_page(base / "ocr_tables.json", images, "OCR", lambda img, n: self.ocr.tables(img))
        analyses = self._per_page(
            base / "visual_page_analysis.json",
            images,
            "VLM",
            lambda img, n: self.vlm.analyze_page(img, n, doc_type, section, context),
        )

        drafts: list[tuple[int, str, str]] = []
        seen: set[str] = set()
        for number, text in enumerate(texts, start=1):
            analysis = analysis_for_index(analyses.get(str(number)) or "", text)
            header = context_header(pdf_path.stem, number, page_title(text))
            for kind, chunk in chunk_page(combined_text(text, analysis), tables.get(str(number)) or []):
                key = normalize_for_dedupe(chunk)
                if key and key not in seen:
                    seen.add(key)
                    drafts.append((number, kind, f"{header}\n{chunk}"))

        vectors = self.embed([text for _, _, text in drafts])
        chunks = [
            Chunk(f"{document_id}:c{i}", document_id, page, kind, text, vector)
            for i, ((page, kind, text), vector) in enumerate(zip(drafts, vectors, strict=True), start=1)
        ]
        save_chunks(chunks, base / "chunks.json")
        self.index.delete_document(document_id)
        upserted = self.index.upsert(chunks)

        report = {
            "document_id": document_id,
            "pages": len(texts),
            "chunks": len(chunks),
            "table_chunks": sum(c.source == "table" for c in chunks),
            "ocr_pages_missing": len(texts) - len(tables),
            "vlm_pages_missing": len(texts) - len(analyses),
            "pinecone_upserted": upserted,
        }
        self.log(f"Ingested {document_id}: {report}")
        return report

    def _per_page(self, cache_path: Path, images: list[Path], label: str, extract) -> dict[str, object]:
        """Run an extractor per page with a cache; a failed page is logged and retried on the next run."""
        cache = _load(cache_path)
        for number, image in enumerate(images, start=1):
            if str(number) in cache:
                continue
            self.log(f"{label} {cache_path.parent.name} page {number}/{len(images)}")
            try:
                cache[str(number)] = extract(image, number)
                _save(cache_path, cache)
            except Exception as exc:
                self.log(f"{label} failed on page {number}: {type(exc).__name__}: {str(exc)[:200]}")
        return cache

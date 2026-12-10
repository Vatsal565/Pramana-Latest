"""``Pramana``: the one object the CLI, the HTTP API and the MCP server use."""

from __future__ import annotations

import shutil
from functools import cached_property
from pathlib import Path
from time import perf_counter

from powermind_rag.config import Settings
from powermind_rag.document import document_id_for
from powermind_rag.ingest import Ingestor
from powermind_rag.llm_tasks import LLMTasks
from powermind_rag.ocr import GlmOcr
from powermind_rag.ollama_client import OllamaClient
from powermind_rag.retrieval import HybridRetriever, keyword_terms
from powermind_rag.schema import Answer, RetrievedChunk
from powermind_rag.store import PineconeIndex, load_all_chunks
from powermind_rag.vlm import GeminiVLM, NvidiaVLM, PageVLM

SOURCE_PDF = "source.pdf"


class Pramana:
    def __init__(self, settings: Settings | None = None, log=print):
        self.settings = settings or Settings.from_env()
        self.log = log
        s = self.settings
        self.ollama = OllamaClient(s.ollama_url, s.ollama_timeout_seconds)
        self.llm = LLMTasks(self.ollama, s.llm_model)
        self.index = PineconeIndex(
            s.pinecone_api_key, s.pinecone_index, s.pinecone_namespace, s.pinecone_cloud, s.pinecone_region
        )
        self._retriever: HybridRetriever | None = None

    # ----------------------------------------------------------- components
    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.ollama.embed(self.settings.embedding_model, texts)

    def embed_query(self, query: str) -> list[float]:
        # qwen3-embedding is instruction-aware: queries get a task prefix, documents do not.
        instruct = "Instruct: Given a question about a company report, retrieve passages that answer it\nQuery: "
        return self.embed([instruct + query])[0]

    @cached_property
    def vlm(self) -> PageVLM:
        s = self.settings
        gemini = GeminiVLM(s.gemini_api_keys, s.gemini_vlm_model) if s.gemini_api_keys else None
        return PageVLM(NvidiaVLM(s.nvidia_api_key, s.nvidia_vlm_model, s.nvidia_base_url), gemini)

    @cached_property
    def verifier(self):
        if not self.settings.enable_lettuce:
            return None
        from powermind_rag.verifier import LettuceVerifier

        return LettuceVerifier(self.settings.lettuce_model, self.settings.lettuce_threshold)

    @property
    def retriever(self) -> HybridRetriever:
        if self._retriever is None:
            chunks = load_all_chunks(self.settings.storage_dir)
            if not chunks:
                raise RuntimeError(f"No ingested documents in {self.settings.storage_dir}. Run `pramana ingest` first.")
            self._retriever = HybridRetriever(chunks, self.embed_query, self.index, self.settings.rrf_k)
        return self._retriever

    @cached_property
    def graph(self):
        from powermind_rag.graph import build_rag_graph

        return build_rag_graph(self)

    def page_image(self, document_id: str, page_number: int) -> Path | None:
        path = self.settings.storage_dir / document_id / "pages" / f"page_{page_number:04d}.png"
        return path if path.exists() else None

    # ------------------------------------------------------------- actions
    def ingest(self, pdf_path: Path) -> dict[str, object]:
        ingestor = Ingestor(
            self.settings.storage_dir,
            GlmOcr(self.ollama, self.settings.ocr_model),
            self.vlm,
            self.embed,
            self.index,
            self.log,
        )
        report = ingestor.ingest_pdf(pdf_path)
        # keep the original PDF next to its chunks so the frontend can preview it
        shutil.copy2(pdf_path, self.settings.storage_dir / str(report["document_id"]) / SOURCE_PDF)
        self._retriever = None  # rebuild BM25 with the new chunks
        return report

    def retrieve(self, query: str, top_k: int | None = None, document_id: str | None = None) -> list[RetrievedChunk]:
        s = self.settings
        return self.retriever.search(
            query, keyword_terms(query), s.retriever_top_k, top_k or s.final_top_k, document_id
        )

    def ask(self, query: str, document_id: str | None = None) -> Answer:
        start = perf_counter()
        state = self.graph.invoke(
            {"query": query, "document_id": document_id, "trace": []}, config={"recursion_limit": 25}
        )
        return Answer(
            text=state["answer"],
            citations=state.get("citations", []),
            is_fallback=state.get("is_fallback", False),
            used_visual_fallback=state.get("used_visual_fallback", False),
            pages=state.get("fallback_pages", []) if state.get("used_visual_fallback") else [],
            trace=state.get("trace", []),
            verifier_report=state.get("verifier_report", {}),
            seconds=perf_counter() - start,
        )

    def documents(self) -> list[str]:
        return sorted(p.parent.name for p in self.settings.storage_dir.glob("*/chunks.json"))

    def document_details(self) -> list[dict[str, object]]:
        """Ingested documents for the frontend: id, file name, size and whether a PDF can be previewed."""
        details = []
        for document_id in self.documents():
            pdf = self.document_pdf(document_id)
            details.append(
                {
                    "id": document_id,
                    "name": pdf.name if pdf else f"{document_id}.pdf",
                    "size": pdf.stat().st_size if pdf else 0,
                    "has_pdf": pdf is not None,
                }
            )
        return details

    def document_pdf(self, document_id: str) -> Path | None:
        """The original PDF: the copy saved at ingestion, else a file in the data folder with this id."""
        if document_id not in self.documents():
            return None  # only ingested ids, never a caller-supplied path
        saved = self.settings.storage_dir / document_id / SOURCE_PDF
        if saved.exists():
            return saved
        for pdf in sorted(self.settings.data_dir.glob("*.pdf")):
            if document_id_for(pdf) == document_id:
                return pdf
        return None

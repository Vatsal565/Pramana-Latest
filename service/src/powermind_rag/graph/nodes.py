"""Node functions for the Pramana LangGraph.

Each node takes the current ``RAGGraphState`` and returns only the keys it
changes. Routing functions (``route_after_*``) read the state and return the
label of the next edge; they never call models.
"""
from __future__ import annotations

import re
from typing import Any

from powermind_rag.graph.retry import is_transient_error
from powermind_rag.graph.state import RAGGraphState
from powermind_rag.pipeline import (
    FALLBACK_NOT_FOUND,
    MAX_IMAGE_FALLBACK_PAGES,
    NOT_FOUND,
    MultimodalRAGPipeline,
    _expand_query,
    _generation_context_chunks,
    _lexical_crag_grade,
    _related_visual_evidence,
)
from powermind_rag.rrf import reciprocal_rank_fusion
from powermind_rag.schema import RetrievedChunk
from powermind_rag.verifier import LettuceClaimVerifier

MAX_QUERY_REWRITES = 2       # corrective-retrieval loop: grade -> rewrite -> retrieve
MAX_GENERATION_ATTEMPTS = 2  # self-correction loop: validate -> generate
CITATION_PATTERN = re.compile(r"\[p\d+:[^\]\s]+\]")

# Financial-report synonyms used by the deterministic rewrite fallback.
SYNONYMS = {
    "revenue": ["total income", "revenue from operations"],
    "income": ["total income", "revenue"],
    "profit": ["PAT", "net profit", "profit after tax"],
    "ebitda": ["EBITDA", "operating profit"],
    "debt": ["borrowings", "net debt"],
    "growth": ["YoY", "y-o-y", "increase"],
    "employees": ["headcount", "workforce"],
}


class RAGGraphNodes:
    def __init__(self, pipeline: MultimodalRAGPipeline, dense_store: Any | None = None):
        """``dense_store`` is a ``PineconeChunkStore``; ``None`` means local FAISS."""
        self.pipeline = pipeline
        self.config = pipeline.config
        self.dense_store = dense_store

    # ------------------------------------------------------------------ nodes
    def analyze_query(self, state: RAGGraphState) -> RAGGraphState:
        if not self.pipeline.text_records:
            self.pipeline.load_from_storage()  # BM25 + keyword legs are always local
        _, terms = _expand_query(state["query"])
        return {
            "search_query": state["query"],
            "keyword_terms": terms,
            "rewrite_count": 0,
            "generation_count": 0,
            "answer_feedback": "",
            "used_visual_fallback": False,
            "trace": ["analyze_query"],
        }

    def retrieve(self, state: RAGGraphState) -> RAGGraphState:
        """Hybrid retrieval: BM25 + keyword (local) + dense (Pinecone or FAISS), fused by RRF.

        Each rewrite widens the per-retriever ``top_k`` so the second pass can
        reach chunks the first pass ranked too low.
        """
        index = self.pipeline.text_index
        query = state["search_query"]
        top_k = self.config.text_top_k * (1 + state.get("rewrite_count", 0))

        bm25_hits = index.bm25_search(query, top_k)
        keyword_hits = index.keyword_search(state.get("keyword_terms", []), top_k)
        if self.dense_store is not None:
            dense_hits = self.dense_store.search(query, top_k, document_id=state.get("document_id"))
        else:
            dense_hits = index.dense_search(query, top_k)

        fused = reciprocal_rank_fusion([keyword_hits, bm25_hits, dense_hits], k=self.config.rrf_k)
        if state.get("document_id"):
            fused = [chunk for chunk in fused if chunk.document_id == state["document_id"]]
        return {"candidates": fused[: self.config.final_top_k], "trace": ["retrieve"]}

    def grade_documents(self, state: RAGGraphState) -> RAGGraphState:
        """CRAG step: an LLM (Gemini by default) scores each candidate 0..1 for relevance."""
        candidates = state.get("candidates", [])
        if self.config.relevance_provider in {"none", "lexical", "local"}:
            graded = _lexical_crag_grade(state["query"], candidates)
        else:
            try:
                graded = self.pipeline._relevance().grade(state["query"], candidates)
            except Exception as exc:
                if is_transient_error(exc) or not self.config.allow_lexical_crag_fallback:
                    raise  # transient -> RetryPolicy re-runs this node
                graded = _lexical_crag_grade(state["query"], candidates)
        supported = [chunk for chunk, score in graded if score >= self.config.relevance_threshold]
        return {
            "grades": [(chunk.id, round(score, 3)) for chunk, score in graded],
            "supported": supported,
            "trace": ["grade_documents"],
        }

    def rewrite_query(self, state: RAGGraphState) -> RAGGraphState:
        """Rewrite the search query when nothing passed grading.

        Uses the generation LLM; if that fails for any reason we fall back to a
        deterministic synonym expansion instead of failing the request.
        """
        rewritten = None
        if not self.config.local_only:
            try:
                rewritten = self._llm_rewrite(state)
            except Exception:
                rewritten = None
        if not rewritten:
            rewritten = _synonym_rewrite(state["search_query"])

        _, new_terms = _expand_query(rewritten)
        terms = list(dict.fromkeys(state.get("keyword_terms", []) + new_terms))
        return {
            "search_query": rewritten,
            "keyword_terms": terms,
            "rewrite_count": state.get("rewrite_count", 0) + 1,
            "trace": ["rewrite_query"],
        }

    def generate(self, state: RAGGraphState) -> RAGGraphState:
        text_evidence = [c for c in state.get("supported", []) if c.modality == "text"]
        visual_evidence: list[RetrievedChunk] = []
        if self.pipeline._can_generate_from_images():
            visual_evidence = _related_visual_evidence(
                state.get("candidates", []), text_evidence, None, self.config.storage_dir
            )
        evidence = text_evidence + visual_evidence

        prompt_query = state["query"]
        if state.get("answer_feedback"):
            prompt_query += (
                "\n\nYour previous answer was rejected because: "
                f"{state['answer_feedback']}. Answer again and cite every fact with the "
                "exact [pN:cK] labels shown in the context."
            )
        answer = self.pipeline._generate_grounded_answer(prompt_query, evidence)
        return {
            "answer": answer,
            "evidence": _generation_context_chunks(evidence),
            "retrieved": text_evidence,
            "generation_count": state.get("generation_count", 0) + 1,
            "trace": ["generate"],
        }

    def validate_answer(self, state: RAGGraphState) -> RAGGraphState:
        """Checks citations against the chunks the model actually saw, then (optionally) LettuceDetect."""
        answer = state.get("answer", "").strip()
        errors: list[str] = []
        report: dict[str, Any] = {}

        if answer == NOT_FOUND:
            errors.append("not_found")
        else:
            evidence = state.get("evidence", [])
            allowed = {c.citation for c in evidence} | {f"[p{c.page_number}:image]" for c in evidence}
            cited = CITATION_PATTERN.findall(answer)
            if not cited:
                errors.append("answer has no [pN:cK] citations")
            unknown = sorted({c for c in cited if c not in allowed})
            if unknown:
                errors.append(f"citations not in context: {', '.join(unknown)}")
            if not errors and self.config.enable_verification:
                report = self.pipeline._verifier().verify(
                    answer, [c.text for c in evidence if c.modality == "text"]
                )
                if LettuceClaimVerifier.has_unsupported_content(report):
                    errors.append("answer contains claims not supported by the context")

        return {
            "validation_errors": errors,
            "answer_feedback": "; ".join(e for e in errors if e != "not_found"),
            "verifier_report": report,
            "trace": ["validate_answer"],
        }

    def visual_fallback(self, state: RAGGraphState) -> RAGGraphState:
        """Last resort: send the top page images to the VLM (NVIDIA Phi-4 multimodal -> Gemini)."""
        candidates = state.get("candidates", [])
        answer = NOT_FOUND
        if self.pipeline._can_use_image_fallback():
            answer = self.pipeline._generate_image_fallback(state["query"], candidates)
        return {
            "answer": answer,
            "used_visual_fallback": True,
            "retrieved": candidates[:MAX_IMAGE_FALLBACK_PAGES],
            "trace": ["visual_fallback"],
        }

    def finalize(self, state: RAGGraphState) -> RAGGraphState:
        answer = state.get("answer", NOT_FOUND).strip() or NOT_FOUND
        is_fallback = False
        if not state.get("used_visual_fallback") and state.get("validation_errors"):
            answer, is_fallback = FALLBACK_NOT_FOUND, True  # never return an unverified answer
        return {"answer": answer, "is_fallback": is_fallback, "trace": ["finalize"]}

    # ---------------------------------------------------------------- helpers
    def _llm_rewrite(self, state: RAGGraphState) -> str | None:
        seen = "\n".join(f"- {c.text[:160]}" for c in state.get("candidates", [])[:3])
        prompt = f"""
The search query below did not retrieve relevant passages from a company report.
Rewrite it as ONE search query using words likely to appear verbatim in financial
reports and presentations: metric names, abbreviations, synonyms, period labels
(H1-26, Q2 FY26). Do not answer the question. Return only the query.

ORIGINAL QUESTION: {state["query"]}
LAST SEARCH QUERY: {state["search_query"]}
PASSAGES THAT WERE RETRIEVED BUT GRADED IRRELEVANT:
{seen or "- none"}
""".strip()
        text = self.pipeline._generation_llm().generate(
            system="You rewrite search queries for a document retrieval system.",
            user=prompt,
            max_new_tokens=64,
        )
        line = text.strip().splitlines()[0].strip().strip('"') if text.strip() else ""
        return line if 3 <= len(line) <= 300 else None


# ------------------------------------------------------------------ routing
def route_after_grading(state: RAGGraphState) -> str:
    if state.get("supported"):
        return "relevant"
    if state.get("rewrite_count", 0) < MAX_QUERY_REWRITES:
        return "rewrite"
    return "exhausted"


def route_after_validation(state: RAGGraphState) -> str:
    errors = state.get("validation_errors", [])
    if not errors:
        return "valid"
    if "not_found" in errors:
        return "not_found"
    if state.get("generation_count", 0) < MAX_GENERATION_ATTEMPTS:
        return "retry"
    return "give_up"


def _synonym_rewrite(query: str) -> str:
    lower = query.lower()
    extra = [syn for word, syns in SYNONYMS.items() if word in lower for syn in syns]
    return f"{query} {' '.join(extra)}".strip() if extra else f"{query} key figures table"

"""The 8 LangGraph nodes and the 2 routing functions.

Nodes call components on ``app`` (a ``Pramana`` instance, or a fake in tests):
``app.retriever`` (keyword + BM25 + Pinecone), ``app.llm`` (Ollama: grade / rewrite /
answer), ``app.verifier`` (LettuceDetect), ``app.vlm`` (NVIDIA -> Gemini page reader).
Routing functions only read state; they never call a model.
"""

from __future__ import annotations

import re
from typing import Any

from powermind_rag.graph.state import RAGGraphState
from powermind_rag.llm_tasks import FALLBACK_NOT_FOUND, NOT_FOUND, SMALL_TALK_REPLY
from powermind_rag.retrieval import keyword_terms

MAX_QUERY_REWRITES = 2  # corrective retrieval loop: grade -> rewrite -> retrieve
MAX_GENERATION_ATTEMPTS = 2  # self-correction loop: validate -> generate
MAX_FALLBACK_PAGES = 3
CITATION = re.compile(r"\[p(\d+):([^\]\s]+)\]")


class RAGGraphNodes:
    def __init__(self, app: Any):
        self.app = app
        self.settings = app.settings

    # 1 ------------------------------------------------------------------
    def analyze_query(self, state: RAGGraphState) -> RAGGraphState:
        if not self.app.llm.needs_documents(state["query"]):
            # small talk ("hi", "thanks") skips retrieval: any chunk would be an unrelated answer
            return {"answer": SMALL_TALK_REPLY, "small_talk": True, "citations": [], "trace": ["analyze_query"]}
        return {
            "small_talk": False,
            "search_query": state["query"],
            "keyword_terms": keyword_terms(state["query"]),
            "rewrite_count": 0,
            "generation_count": 0,
            "answer_feedback": "",
            "used_visual_fallback": False,
            "trace": ["analyze_query"],
        }

    # 2 ------------------------------------------------------------------
    def retrieve(self, state: RAGGraphState) -> RAGGraphState:
        """keyword + BM25 + Pinecone dense, fused with RRF. Each rewrite searches deeper."""
        depth = 1 + state.get("rewrite_count", 0)
        candidates = self.app.retriever.search(
            state["search_query"],
            state.get("keyword_terms", []),
            top_k=self.settings.retriever_top_k * depth,
            final_k=self.settings.final_top_k,
            document_id=state.get("document_id"),
        )
        return {"candidates": candidates, "trace": ["retrieve"]}

    # 3 ------------------------------------------------------------------
    def grade_documents(self, state: RAGGraphState) -> RAGGraphState:
        """CRAG: the local LLM scores every candidate 0..1.

        Chunks >= relevance_threshold (0.5, "related") go to the answer model, but only when at
        least one chunk reaches answer_threshold (0.9, "contains the answer"). Related-only chunks
        are not enough on their own: an answer built from them is an unrelated fact (asked "hi",
        the model answered with the rights-issue amount). Otherwise the query is rewritten.
        """
        candidates = state.get("candidates", [])
        scores = self.app.llm.grade(state["query"], candidates)
        supported = [c for c, s in zip(candidates, scores, strict=True) if s >= self.settings.relevance_threshold]
        if not any(s >= self.settings.answer_threshold for s in scores):
            supported = []
        return {
            "grades": [(c.chunk_id, round(s, 2)) for c, s in zip(candidates, scores, strict=True)],
            "supported": supported,
            "trace": ["grade_documents"],
        }

    # 4 ------------------------------------------------------------------
    def rewrite_query(self, state: RAGGraphState) -> RAGGraphState:
        """Nothing passed grading: rewrite the search query in report vocabulary."""
        try:
            rewritten = self.app.llm.rewrite(state["query"], state["search_query"], state.get("candidates", []))
        except Exception:
            rewritten = f"{state['search_query']} financial highlights table"  # degrade, don't fail
        terms = list(dict.fromkeys(state.get("keyword_terms", []) + keyword_terms(rewritten)))
        return {
            "search_query": rewritten,
            "keyword_terms": terms,
            "rewrite_count": state.get("rewrite_count", 0) + 1,
            "trace": ["rewrite_query"],
        }

    # 5 ------------------------------------------------------------------
    def generate(self, state: RAGGraphState) -> RAGGraphState:
        evidence = state.get("supported", [])
        answer = self.app.llm.answer(state["query"], evidence, feedback=state.get("answer_feedback", ""))
        return {
            "answer": answer,
            "citations": evidence,
            "generation_count": state.get("generation_count", 0) + 1,
            "trace": ["generate"],
        }

    # 6 ------------------------------------------------------------------
    def validate_answer(self, state: RAGGraphState) -> RAGGraphState:
        """Citation check (every [pN:cK] must be a chunk the model saw), then LettuceDetect."""
        answer = state.get("answer", "").strip()
        evidence = state.get("citations", [])
        errors: list[str] = []
        report: dict[str, Any] = {}

        if not answer or NOT_FOUND.rstrip(".").lower() in answer.lower():  # anywhere, with or without "."
            errors.append("not_found")
        else:
            allowed = {c.citation for c in evidence}
            cited = {m.group(0) for m in CITATION.finditer(answer)}
            if not cited:
                errors.append("answer has no [pN:cK] citations")
            unknown = sorted(cited - allowed)
            if unknown:
                errors.append(f"citations not in context: {', '.join(unknown)}")
            if not errors and self.app.verifier is not None:
                report = self.app.verifier.verify(state["query"], answer, [c.text for c in evidence])
                if not report.get("supported", True):
                    spans = "; ".join(s.get("text", "") for s in report.get("unsupported_spans", [])[:3])
                    errors.append(f"unsupported by context: {spans}")

        return {
            "validation_errors": errors,
            "answer_feedback": "; ".join(e for e in errors if e != "not_found"),
            "verifier_report": report,
            "trace": ["validate_answer"],
        }

    # 7 ------------------------------------------------------------------
    def visual_fallback(self, state: RAGGraphState) -> RAGGraphState:
        """Text could not answer: show the top candidate pages to the VLM (NVIDIA -> Gemini)."""
        pages: list[tuple[int, Any]] = []
        seen: list[tuple[str, int]] = []
        for chunk in state.get("candidates", []):
            key = (chunk.document_id, chunk.page_number)
            image = self.app.page_image(*key)
            if key not in seen and image is not None:
                seen.append(key)
                pages.append((chunk.page_number, image))
            if len(pages) == MAX_FALLBACK_PAGES:
                break
        answer = self.app.vlm.answer_from_pages(state["query"], pages) if pages else NOT_FOUND
        return {
            "answer": answer,
            "used_visual_fallback": True,
            "fallback_pages": seen,
            "citations": [],
            "trace": ["visual_fallback"],
        }

    # 8 ------------------------------------------------------------------
    def finalize(self, state: RAGGraphState) -> RAGGraphState:
        answer = (state.get("answer") or NOT_FOUND).strip()
        is_fallback = False
        if not state.get("used_visual_fallback") and state.get("validation_errors"):
            answer, is_fallback = FALLBACK_NOT_FOUND, True  # never return an unverified answer
        cited = {m.group(0) for m in CITATION.finditer(answer)}
        citations = [c for c in state.get("citations", []) if c.citation in cited]
        return {"answer": answer, "is_fallback": is_fallback, "citations": citations, "trace": ["finalize"]}


# ---------------------------------------------------------------- routing
def route_after_analysis(state: RAGGraphState) -> str:
    return "small_talk" if state.get("small_talk") else "search"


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

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from powermind_rag.schema import RetrievedChunk


class RAGGraphState(TypedDict, total=False):
    """State passed between nodes. Each node returns only the keys it changes.

    ``trace`` has an ``operator.add`` reducer: nodes append their name instead of
    overwriting, so the final state records the exact path a question took.
    """

    # input
    query: str
    document_id: str | None

    # analyze_query / rewrite_query
    small_talk: bool
    search_query: str
    keyword_terms: list[str]
    rewrite_count: int

    # retrieve / grade_documents
    candidates: list[RetrievedChunk]
    grades: list[tuple[str, float]]
    supported: list[RetrievedChunk]

    # generate / validate_answer
    answer: str
    generation_count: int
    answer_feedback: str
    validation_errors: list[str]
    verifier_report: dict[str, Any]

    # output
    citations: list[RetrievedChunk]
    used_visual_fallback: bool
    fallback_pages: list[tuple[str, int]]
    is_fallback: bool
    trace: Annotated[list[str], operator.add]

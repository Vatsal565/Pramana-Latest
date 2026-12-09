from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from powermind_rag.schema import RetrievedChunk


class RAGGraphState(TypedDict, total=False):
    """State passed between LangGraph nodes.

    Every node returns a partial dict; LangGraph merges it into this state.
    ``trace`` uses an ``operator.add`` reducer so each node appends its name
    instead of overwriting the list, which gives the exact path a query took.
    """

    # input
    query: str
    document_id: str | None

    # analyze_query / rewrite_query
    search_query: str
    keyword_terms: list[str]
    rewrite_count: int

    # retrieve
    candidates: list[RetrievedChunk]

    # grade_documents
    grades: list[tuple[str, float]]
    supported: list[RetrievedChunk]

    # generate / validate_answer
    evidence: list[RetrievedChunk]
    answer: str
    generation_count: int
    answer_feedback: str
    validation_errors: list[str]
    verifier_report: dict[str, Any]

    # output
    used_visual_fallback: bool
    is_fallback: bool
    retrieved: list[RetrievedChunk]
    trace: Annotated[list[str], operator.add]

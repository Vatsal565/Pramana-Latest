"""Builds and runs the Pramana LangGraph.

    START -> analyze_query -> retrieve -> grade_documents
    grade_documents --relevant--> generate
                    --rewrite---> rewrite_query -> retrieve        (max 2 rewrites)
                    --exhausted-> visual_fallback
    generate -> validate_answer
    validate_answer --valid-----> finalize
                    --retry-----> generate                         (max 2 generations)
                    --not_found-> visual_fallback
                    --give_up---> finalize (returns the safe fallback answer)
    visual_fallback -> finalize -> END

Node-level RetryPolicy (3 attempts, exponential backoff + jitter) wraps every
node that calls an external API: retrieve (NVIDIA embeddings / Pinecone),
grade_documents (Gemini), generate (NVIDIA / Gemini), visual_fallback (VLMs).
"""
from __future__ import annotations

from time import perf_counter
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from powermind_rag.graph.nodes import RAGGraphNodes, route_after_grading, route_after_validation
from powermind_rag.graph.retry import is_transient_error
from powermind_rag.graph.state import RAGGraphState
from powermind_rag.schema import Answer

NODE_NAMES = (
    "analyze_query",
    "retrieve",
    "grade_documents",
    "rewrite_query",
    "generate",
    "validate_answer",
    "visual_fallback",
    "finalize",
)

API_RETRY_POLICY = RetryPolicy(
    max_attempts=3,
    initial_interval=1.0,
    backoff_factor=2.0,
    max_interval=10.0,
    jitter=True,
    retry_on=is_transient_error,
)


def build_rag_graph(
    pipeline: Any,
    dense_store: Any | None = None,
    retry_policy: RetryPolicy | None = None,
    checkpointer: Any | None = None,
):
    nodes = RAGGraphNodes(pipeline, dense_store=dense_store)
    retry = retry_policy or API_RETRY_POLICY

    builder = StateGraph(RAGGraphState)
    builder.add_node("analyze_query", nodes.analyze_query)
    builder.add_node("retrieve", nodes.retrieve, retry_policy=retry)
    builder.add_node("grade_documents", nodes.grade_documents, retry_policy=retry)
    builder.add_node("rewrite_query", nodes.rewrite_query)
    builder.add_node("generate", nodes.generate, retry_policy=retry)
    builder.add_node("validate_answer", nodes.validate_answer)
    builder.add_node("visual_fallback", nodes.visual_fallback, retry_policy=retry)
    builder.add_node("finalize", nodes.finalize)

    builder.add_edge(START, "analyze_query")
    builder.add_edge("analyze_query", "retrieve")
    builder.add_edge("retrieve", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {"relevant": "generate", "rewrite": "rewrite_query", "exhausted": "visual_fallback"},
    )
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("generate", "validate_answer")
    builder.add_conditional_edges(
        "validate_answer",
        route_after_validation,
        {
            "valid": "finalize",
            "retry": "generate",
            "not_found": "visual_fallback",
            "give_up": "finalize",
        },
    )
    builder.add_edge("visual_fallback", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer)


def run_rag_graph(graph, query: str, document_id: str | None = None) -> tuple[Answer, RAGGraphState]:
    start = perf_counter()
    state: RAGGraphState = graph.invoke(
        {"query": query, "document_id": document_id, "trace": []},
        config={"recursion_limit": 25},
    )
    answer = Answer(
        text=state["answer"],
        retrieved=state.get("retrieved", []),
        is_fallback=state.get("is_fallback", False),
        verifier_report=state.get("verifier_report", {}),
        timings={"total": perf_counter() - start},
    )
    return answer, state

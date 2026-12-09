"""Path tests for the Pramana LangGraph, using a fake pipeline (no API calls)."""
from __future__ import annotations

from types import SimpleNamespace
from urllib.error import HTTPError

import pytest
from langgraph.types import RetryPolicy

from powermind_rag.graph import build_rag_graph, run_rag_graph
from powermind_rag.graph.pinecone_store import PineconeChunkStore, PineconeSettings
from powermind_rag.graph.retry import is_transient_error
from powermind_rag.pipeline import FALLBACK_NOT_FOUND, NOT_FOUND
from powermind_rag.schema import RetrievedChunk, TextChunkRecord

FAST_RETRY = RetryPolicy(max_attempts=3, initial_interval=0.0, jitter=False, retry_on=is_transient_error)


def chunk(cid: str, page: int, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        id=cid, text=text, document_id="doc", page_number=page, modality="text",
        rank=1, score=1.0, metadata={"chunk_label": cid},
    )


EBITDA = chunk("c1", 3, "EBITDA for H1-26 was Rs 7,688 crore")
NOISE = chunk("c2", 9, "Board meeting attendance list")


class FakeIndex:
    def __init__(self, hits_by_query):
        self.hits_by_query = hits_by_query
        self.dense_queries: list[tuple[str, int]] = []

    def bm25_search(self, query, top_k):
        return self.hits_by_query(query)

    def keyword_search(self, terms, top_k):
        return []

    def dense_search(self, query, top_k):
        self.dense_queries.append((query, top_k))
        return self.hits_by_query(query)


class FakePipeline:
    def __init__(self, hits_by_query, grade, answers, image_answer=NOT_FOUND):
        self.config = SimpleNamespace(
            text_top_k=12, final_top_k=16, rrf_k=60, relevance_provider="gemini",
            relevance_threshold=0.4, allow_lexical_crag_fallback=False, local_only=True,
            enable_verification=False, storage_dir=None,
        )
        self.text_records = ["loaded"]
        self.text_index = FakeIndex(hits_by_query)
        self._grade = grade
        self._answers = list(answers)
        self._image_answer = image_answer
        self.generate_calls: list[str] = []
        self.image_calls = 0

    def _relevance(self):
        return SimpleNamespace(grade=self._grade)

    def _can_generate_from_images(self):
        return False

    def _can_use_image_fallback(self):
        return True

    def _generate_grounded_answer(self, query, chunks):
        self.generate_calls.append(query)
        answer = self._answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def _generate_image_fallback(self, query, chunks):
        self.image_calls += 1
        return self._image_answer


def grade_by_id(scores):
    return lambda query, chunks: [(c, scores.get(c.id, 0.0)) for c in chunks]


def run(pipeline, **kwargs):
    graph = build_rag_graph(pipeline, retry_policy=FAST_RETRY, **kwargs)
    return run_rag_graph(graph, "What was EBITDA in H1-26?")


def test_happy_path_generates_cited_answer():
    p = FakePipeline(lambda q: [EBITDA, NOISE], grade_by_id({"c1": 0.9}), ["Rs 7,688 crore [p3:c1]"])
    answer, state = run(p)
    assert answer.text == "Rs 7,688 crore [p3:c1]"
    assert state["trace"] == ["analyze_query", "retrieve", "grade_documents", "generate", "validate_answer", "finalize"]


def test_irrelevant_results_trigger_rewrite_then_succeed():
    # first search only finds noise; rewritten query (synonym expansion) finds the EBITDA chunk
    p = FakePipeline(
        lambda q: [EBITDA] if "operating profit" in q else [NOISE],
        grade_by_id({"c1": 0.9}),
        ["Rs 7,688 crore [p3:c1]"],
    )
    answer, state = run(p)
    assert state["trace"].count("retrieve") == 2
    assert "rewrite_query" in state["trace"]
    assert state["rewrite_count"] == 1
    assert p.text_index.dense_queries[1][1] == 24  # top_k widened on retry
    assert answer.text.endswith("[p3:c1]")


def test_rewrites_exhausted_goes_to_visual_fallback():
    p = FakePipeline(lambda q: [NOISE], grade_by_id({}), [], image_answer="Rs 7,688 crore [p3:image]")
    answer, state = run(p)
    assert state["trace"].count("rewrite_query") == 2
    assert state["trace"][-2:] == ["visual_fallback", "finalize"]
    assert answer.text == "Rs 7,688 crore [p3:image]"
    assert p.generate_calls == []


def test_uncited_answer_is_regenerated_with_feedback():
    p = FakePipeline(
        lambda q: [EBITDA], grade_by_id({"c1": 0.9}),
        ["EBITDA was Rs 7,688 crore", "Rs 7,688 crore [p3:c1]"],
    )
    answer, state = run(p)
    assert state["trace"].count("generate") == 2
    assert "previous answer was rejected" in p.generate_calls[1]
    assert answer.text == "Rs 7,688 crore [p3:c1]"


def test_hallucinated_citation_twice_returns_safe_fallback():
    p = FakePipeline(lambda q: [EBITDA], grade_by_id({"c1": 0.9}), ["X [p99:c7]", "Y [p99:c7]"])
    answer, state = run(p)
    assert answer.text == FALLBACK_NOT_FOUND and answer.is_fallback
    assert state["generation_count"] == 2


def test_not_found_answer_routes_to_visual_fallback():
    p = FakePipeline(lambda q: [EBITDA], grade_by_id({"c1": 0.9}), [NOT_FOUND], image_answer="From chart [p3:image]")
    answer, state = run(p)
    assert state["trace"][-3:] == ["validate_answer", "visual_fallback", "finalize"]
    assert answer.text == "From chart [p3:image]"


def test_transient_error_is_retried_by_retry_policy():
    p = FakePipeline(
        lambda q: [EBITDA], grade_by_id({"c1": 0.9}),
        [HTTPError("url", 429, "Too Many Requests", None, None), "Rs 7,688 crore [p3:c1]"],
    )
    answer, state = run(p)
    assert len(p.generate_calls) == 2  # same node re-run by LangGraph, not a graph loop
    assert state["trace"].count("generate") == 1
    assert answer.text == "Rs 7,688 crore [p3:c1]"


def test_non_transient_error_fails_fast():
    p = FakePipeline(lambda q: [EBITDA], grade_by_id({"c1": 0.9}), [ValueError("bad prompt")])
    with pytest.raises(ValueError):
        run(p)
    assert len(p.generate_calls) == 1


def test_pinecone_store_upsert_and_query_with_fake_index():
    class FakeIndexAPI:
        def __init__(self):
            self.vectors = {}

        def upsert(self, vectors, namespace):
            for v in vectors:
                self.vectors[v["id"]] = v

        def query(self, vector, top_k, filter, include_metadata, namespace):
            hits = [v for v in self.vectors.values()
                    if not filter or v["metadata"]["document_id"] == filter["document_id"]["$eq"]]
            return {"matches": [{"id": v["id"], "score": 0.8, "metadata": dict(v["metadata"])} for v in hits[:top_k]]}

    embedder = SimpleNamespace(encode_queries=lambda texts: [[0.1, 0.2]])
    store = PineconeChunkStore(PineconeSettings(api_key=None), embedder, index=FakeIndexAPI())
    record = TextChunkRecord(
        text="EBITDA Rs 7,688 crore", embedding=[0.1, 0.2], chunk_id="c1", document_id="doc",
        page_number=3, modality="text", context_prefix="Results", metadata={"chunk_label": "c1"},
    )
    assert store.upsert_records([record]) == 1
    [hit] = store.search("EBITDA", top_k=5, document_id="doc")
    assert hit.citation == "[p3:c1]" and "7,688" in hit.text
    assert store.search("EBITDA", top_k=5, document_id="other") == []


@pytest.mark.parametrize(
    "exc,expected",
    [
        (HTTPError("u", 429, "", None, None), True),
        (HTTPError("u", 400, "", None, None), False),
        (TimeoutError(), True),
        (RuntimeError("Gemini RESOURCE_EXHAUSTED"), True),
        (ValueError("bad json"), False),
    ],
)
def test_is_transient_error(exc, expected):
    assert is_transient_error(exc) is expected

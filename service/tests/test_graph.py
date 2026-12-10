"""Every path through the 8-node graph, with a fake app (no models, no network)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest
from langgraph.types import RetryPolicy

from powermind_rag.graph import build_rag_graph
from powermind_rag.graph.retry import is_transient_error
from powermind_rag.llm_tasks import NOT_FOUND, SMALL_TALK_REPLY
from powermind_rag.schema import RetrievedChunk

FAST_RETRY = RetryPolicy(max_attempts=3, initial_interval=0.0, jitter=False, retry_on=is_transient_error)
EBITDA = RetrievedChunk("doc:c1", "doc", 3, "text", "EBITDA for H1-26 was Rs 7,688 crore")
NOISE = RetrievedChunk("doc:c2", "doc", 9, "text", "Board meeting attendance list")


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search(self, query, terms, top_k, final_k, document_id=None):
        self.calls.append((query, top_k))
        return self.hits(query)


class FakeLLM:
    def __init__(self, scores, answers):
        self.scores, self.answers, self.prompts = scores, list(answers), []

    def needs_documents(self, query):
        return query.strip().lower() not in {"hi", "thanks"}

    def grade(self, query, chunks):
        return [self.scores.get(c.chunk_id, 0.0) for c in chunks]

    def rewrite(self, query, last_query, rejected):
        return last_query + " operating profit"

    def answer(self, query, chunks, feedback=""):
        self.prompts.append(feedback)
        result = self.answers.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class FakeVLM:
    def __init__(self, answer):
        self.answer, self.calls = answer, 0

    def answer_from_pages(self, query, pages):
        self.calls += 1
        return self.answer


def make_app(hits, scores, answers, vlm_answer=NOT_FOUND, verifier=None):
    return SimpleNamespace(
        settings=SimpleNamespace(retriever_top_k=12, final_top_k=8, relevance_threshold=0.5, answer_threshold=0.9),
        retriever=FakeRetriever(hits),
        llm=FakeLLM(scores, answers),
        vlm=FakeVLM(vlm_answer),
        verifier=verifier,
        page_image=lambda doc, page: Path(f"/tmp/{doc}_{page}.png"),
    )


def run(app):
    graph = build_rag_graph(app, retry_policy=FAST_RETRY)
    return graph.invoke({"query": "What was EBITDA in H1-26?", "trace": []})


def test_happy_path():
    state = run(make_app(lambda q: [EBITDA, NOISE], {"doc:c1": 0.9}, ["Rs 7,688 crore [p3:c1]"]))
    assert state["trace"] == ["analyze_query", "retrieve", "grade_documents", "generate", "validate_answer", "finalize"]
    assert state["answer"] == "Rs 7,688 crore [p3:c1]"
    assert [c.chunk_id for c in state["citations"]] == ["doc:c1"]


def test_rewrite_loop_then_success_and_deeper_search():
    app = make_app(
        lambda q: [EBITDA] if "operating profit" in q else [NOISE], {"doc:c1": 0.9}, ["Rs 7,688 crore [p3:c1]"]
    )
    state = run(app)
    assert state["trace"].count("retrieve") == 2 and state["rewrite_count"] == 1
    assert app.retriever.calls[1][1] == 24  # top_k doubled on the second pass


def test_rewrites_exhausted_goes_to_visual_fallback():
    app = make_app(lambda q: [NOISE], {}, [], vlm_answer="Rs 7,688 crore [p9:image]")
    state = run(app)
    assert state["trace"].count("rewrite_query") == 2
    assert state["trace"][-2:] == ["visual_fallback", "finalize"]
    assert state["answer"] == "Rs 7,688 crore [p9:image]" and app.vlm.calls == 1


def test_uncited_answer_regenerated_with_feedback():
    app = make_app(lambda q: [EBITDA], {"doc:c1": 0.9}, ["EBITDA was Rs 7,688 crore", "Rs 7,688 crore [p3:c1]"])
    state = run(app)
    assert state["trace"].count("generate") == 2
    assert "no [pN:cK] citations" in app.llm.prompts[1]


def test_hallucinated_citation_twice_reads_pages_instead():
    app = make_app(lambda q: [EBITDA], {"doc:c1": 0.9}, ["X [p99:c7]", "Y [p99:c7]"], vlm_answer="7,688 [p3:image]")
    state = run(app)
    assert state["trace"][-4:] == ["generate", "validate_answer", "visual_fallback", "finalize"]
    assert state["answer"] == "7,688 [p3:image]" and app.vlm.calls == 1
    assert "[p99:c7]" not in state["answer"]  # the invalid text answer is never returned


def test_lettucedetect_rejection_triggers_regeneration():
    verdicts = iter([{"supported": False, "unsupported_spans": [{"text": "Rs 9,999"}]}, {"supported": True}])
    verifier = SimpleNamespace(verify=lambda q, a, ctx: next(verdicts))
    app = make_app(
        lambda q: [EBITDA], {"doc:c1": 0.9}, ["Rs 9,999 crore [p3:c1]", "Rs 7,688 crore [p3:c1]"], verifier=verifier
    )
    state = run(app)
    assert "unsupported by context: Rs 9,999" in app.llm.prompts[1]
    assert state["answer"] == "Rs 7,688 crore [p3:c1]"


def test_not_found_routes_to_visual_fallback():
    state = run(make_app(lambda q: [EBITDA], {"doc:c1": 0.9}, [NOT_FOUND], vlm_answer="From chart [p3:image]"))
    assert state["trace"][-3:] == ["validate_answer", "visual_fallback", "finalize"]


def test_transient_error_retried_by_retry_policy():
    app = make_app(
        lambda q: [EBITDA],
        {"doc:c1": 0.9},
        [HTTPError("u", 429, "Too Many Requests", None, None), "Rs 7,688 crore [p3:c1]"],
    )
    state = run(app)
    assert len(app.llm.prompts) == 2 and state["trace"].count("generate") == 1


def test_non_transient_error_fails_fast():
    app = make_app(lambda q: [EBITDA], {"doc:c1": 0.9}, [ValueError("bad prompt")])
    with pytest.raises(ValueError):
        run(app)
    assert len(app.llm.prompts) == 1


def test_partial_answer_ending_in_not_found_goes_to_visual_fallback():
    hedged = f"AEL holds 73.97% in subsidiaries [p3:c1], but the family stake is not stated.\n\n{NOT_FOUND}"
    state = run(make_app(lambda q: [EBITDA], {"doc:c1": 0.9}, [hedged], vlm_answer="73.97% [p6:image]"))
    assert state["trace"][-2:] == ["visual_fallback", "finalize"]


def test_not_found_inside_a_table_cell_still_routes_to_visual():
    hedged = "| Metric | H1-26 |\n|---|---|\n| Income | Not found in the document |"
    state = run(make_app(lambda q: [EBITDA], {"doc:c1": 0.9}, [hedged], vlm_answer="7,688 [p3:image]"))
    assert state["trace"][-2:] == ["visual_fallback", "finalize"]


def test_small_talk_skips_retrieval():
    app = make_app(lambda q: [EBITDA], {"doc:c1": 0.9}, ["should not be used [p3:c1]"])
    state = build_rag_graph(app, retry_policy=FAST_RETRY).invoke({"query": "hi", "trace": []})
    assert state["trace"] == ["analyze_query", "finalize"]
    assert state["answer"] == SMALL_TALK_REPLY and state["citations"] == []
    assert app.llm.prompts == []


def test_related_only_chunks_do_not_reach_the_answer_model():
    """0.5 = related but incomplete: without a chunk that holds the answer, rewrite, then read the pages."""
    app = make_app(lambda q: [EBITDA, NOISE], {"doc:c1": 0.5, "doc:c2": 0.5}, ["unrelated fact [p3:c1]"])
    state = run(app)
    assert "generate" not in state["trace"]
    assert state["trace"].count("rewrite_query") == 2 and state["trace"][-2:] == ["visual_fallback", "finalize"]


def test_related_chunks_ride_along_with_an_answering_chunk():
    app = make_app(lambda q: [EBITDA, NOISE], {"doc:c1": 1.0, "doc:c2": 0.5}, ["Rs 7,688 crore [p3:c1]"])
    state = run(app)
    assert [c.chunk_id for c in state["supported"]] == ["doc:c1", "doc:c2"]

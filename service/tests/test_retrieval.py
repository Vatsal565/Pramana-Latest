from powermind_rag.llm_tasks import parse_scores
from powermind_rag.retrieval import HybridRetriever, keyword_terms, reciprocal_rank_fusion
from powermind_rag.schema import Chunk, RetrievedChunk


def rc(cid):
    return RetrievedChunk(cid, "doc", 1, "text", cid)


def test_rrf_rewards_chunks_found_by_several_retrievers():
    fused = reciprocal_rank_fusion([[rc("a"), rc("b")], [rc("b"), rc("c")], [rc("b")]])
    assert [c.chunk_id for c in fused][0] == "b"


def test_keyword_terms_drop_stopwords_and_add_aliases():
    terms = keyword_terms("What is the EBIDTA CAGR for 'CAT (FFO)'?")
    assert "CAT (FFO)" in terms and "EBITDA" in terms and "the" not in terms


def test_hybrid_search_without_dense_index_uses_keyword_and_bm25():
    chunks = [
        Chunk("doc:c1", "doc", 1, "text", "Consolidated EBITDA at Rs. 7,688 cr"),
        Chunk("doc:c2", "doc", 2, "text", "Board meeting attendance"),
    ]
    results = HybridRetriever(chunks, embed_query=None).search("EBITDA", ["EBITDA"], top_k=5, final_k=5)
    assert results[0].chunk_id == "doc:c1"


def test_parse_scores_handles_json_and_loose_text():
    # passages are numbered from 1 in the grading prompt
    assert parse_scores('{"scores": {"1": 0.9, "2": 0.1}}', 2) == [0.9, 0.1]
    assert parse_scores('scores: "1": 1, "3": 0.5', 3) == [1.0, 0.0, 0.5]
    assert parse_scores('{"scores": {"0": 1.0, "4": 1.0}}', 3) == [0.0, 0.0, 0.0]  # out of range ignored


def test_rare_term_beats_many_common_words():
    common = ["Adani portfolio revenue grew", "The overview of the airports business", "Category wise EBITDA mix"]
    filler = [
        Chunk(f"doc:c{i}", "doc", i, "text", f"{common[i % 3]} in the quarter, which is on this page")
        for i in range(1, 30)
    ]
    target = Chunk("doc:c99", "doc", 6, "text", "Under Other: NDTV⁶ (64.71%) GCC (100%)")
    retriever = HybridRetriever([*filler, target], embed_query=None)
    q = "In the Adani Portfolio overview infographic on page 6, under which category column is 'NDTV' placed?"
    assert retriever.bm25_search(q, 3)[0].chunk_id == "doc:c99"
    assert retriever.keyword_search(keyword_terms(q), 3)[0].chunk_id == "doc:c99"


def test_tokenize_drops_stopwords_and_trailing_punctuation():
    from powermind_rag.retrieval import tokenize

    assert tokenize("Where is NDTV placed, on page 6?") == ["ndtv", "placed", "page", "6"]

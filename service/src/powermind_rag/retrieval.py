"""Hybrid retrieval: keyword + BM25 (local) + dense (Pinecone), fused with RRF.

- keyword: exact term / phrase hits; catches figures and codes ("7,688", "CAT (FFO)")
- BM25:    lexical relevance over all chunks
- dense:   semantic similarity (qwen3-embedding vectors in Pinecone)
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Callable

from rank_bm25 import BM25Okapi

from powermind_rag.schema import Chunk, RetrievedChunk

STOPWORDS = {
    "a",
    "about",
    "after",
    "also",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "did",
    "does",
    "for",
    "from",
    "has",
    "have",
    "how",
    "in",
    "into",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "shown",
    "that",
    "the",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
}
# Finance aliases so a query word also matches the term used in reports.
ALIASES = {
    "ebidta": ["EBITDA"],
    "ffo": ["Fund Flow from Operations", "CAT (FFO)"],
    "cagr": ["Compounded Annual Growth Rate"],
    "revenue": ["total income"],
    "profit": ["PAT", "PBT"],
    "debt": ["borrowings", "net debt"],
}


# Question words that say nothing about which passage holds the answer.
QUERY_NOISE = {"according", "exact", "exactly", "next", "page", "please", "show", "tell", "under", "placed", "value"}


def tokenize(text: str) -> list[str]:
    """Lowercase tokens with stopwords and trailing punctuation removed ("placed," -> "placed").

    Stopwords matter for BM25 on long questions: without this a 30-word question let chunks
    that merely contain "the / which / on / is" outrank the one chunk with the rare word "NDTV".
    """
    tokens = (t.rstrip(".,") for t in re.findall(r"[a-z0-9][a-z0-9.,%&/-]*", text.lower()))
    return [t for t in tokens if t and t not in STOPWORDS]


def keyword_terms(query: str) -> list[str]:
    phrases = re.findall(r"['\"]([^'\"]{3,})['\"]", query)
    words = [w.rstrip(".,") for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9&/.,%-]{1,}", query)]
    words = [w for w in words if len(w) > 1 and w.lower() not in STOPWORDS | QUERY_NOISE]
    extra = [alias for w in words for alias in ALIASES.get(w.lower(), [])]
    return list(dict.fromkeys(phrases + words + extra))


def reciprocal_rank_fusion(rankings: list[list[RetrievedChunk]], k: int = 60) -> list[RetrievedChunk]:
    scores: dict[str, float] = defaultdict(float)
    best: dict[str, RetrievedChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.chunk_id] += 1.0 / (k + rank)
            best.setdefault(chunk.chunk_id, chunk)
    fused = sorted(best.values(), key=lambda c: scores[c.chunk_id], reverse=True)
    return [
        RetrievedChunk(c.chunk_id, c.document_id, c.page_number, c.source, c.text, scores[c.chunk_id]) for c in fused
    ]


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embed_query: Callable[[str], list[float]] | None,
        dense_index=None,
        rrf_k: int = 60,
    ):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None
        self.embed_query = embed_query
        self.dense_index = dense_index
        self.rrf_k = rrf_k

    def keyword_search(self, terms: list[str], top_k: int) -> list[RetrievedChunk]:
        """Exact substring match, each term weighted by rarity (IDF): "NDTV" (5 chunks) counts far
        more than "Adani" (nearly every chunk)."""
        lowered = [t.lower() for t in terms if t.strip()]
        texts = [c.text.lower() for c in self.chunks]
        n = len(texts)
        weight = {}
        for t in lowered:
            df = sum(1 for text in texts if t in text)
            if df:
                weight[t] = math.log(1 + n / df)
        scored = []
        for chunk, text in zip(self.chunks, texts, strict=True):
            score = sum(w for t, w in weight.items() if t in text)
            if score:
                scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [RetrievedChunk.from_chunk(c, float(s)) for s, c in scored[:top_k]]

    def bm25_search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [RetrievedChunk.from_chunk(self.chunks[i], float(scores[i])) for i in ranked if scores[i] > 0]

    def dense_search(self, query: str, top_k: int, document_id: str | None = None) -> list[RetrievedChunk]:
        if self.dense_index is None or self.embed_query is None:
            return []
        return self.dense_index.query(self.embed_query(query), top_k, document_id)

    def search(
        self, query: str, terms: list[str], top_k: int, final_k: int, document_id: str | None = None
    ) -> list[RetrievedChunk]:
        fused = reciprocal_rank_fusion(
            [
                self.keyword_search(terms, top_k),
                self.bm25_search(query, top_k),
                self.dense_search(query, top_k, document_id),
            ],
            k=self.rrf_k,
        )
        if document_id:
            fused = [c for c in fused if c.document_id == document_id]
        return fused[:final_k]

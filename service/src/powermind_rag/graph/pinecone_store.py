"""Pinecone dense index for Pramana text chunks.

Embeddings come from NVIDIA ``nv-embed-v1`` (same vectors that the local FAISS
index uses), so the two backends are interchangeable for the ``retrieve`` node.
BM25 and keyword search stay local; only the dense leg moves to Pinecone.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Iterable

from powermind_rag.schema import RetrievedChunk, TextChunkRecord

# Pinecone limits metadata to 40 KB per vector; keep chunk text well below it.
MAX_METADATA_TEXT_CHARS = 8_000
UPSERT_BATCH_SIZE = 100


@dataclass(frozen=True)
class PineconeSettings:
    api_key: str | None
    index_name: str = "pramana-chunks"
    namespace: str = "default"
    cloud: str = "aws"
    region: str = "us-east-1"
    metric: str = "cosine"

    @classmethod
    def from_env(cls) -> "PineconeSettings":
        return cls(
            api_key=os.getenv("PINECONE_API_KEY"),
            index_name=os.getenv("PINECONE_INDEX", "pramana-chunks"),
            namespace=os.getenv("PINECONE_NAMESPACE", "default"),
            cloud=os.getenv("PINECONE_CLOUD", "aws"),
            region=os.getenv("PINECONE_REGION", "us-east-1"),
        )


class PineconeChunkStore:
    def __init__(self, settings: PineconeSettings, embedder: Any, index: Any | None = None):
        """``index`` can be injected (tests); otherwise it is created lazily."""
        self.settings = settings
        self.embedder = embedder
        self._index = index

    # ------------------------------------------------------------------ setup
    def _get_index(self, dimension: int | None = None):
        if self._index is not None:
            return self._index
        if not self.settings.api_key:
            raise RuntimeError("PINECONE_API_KEY is required for the Pinecone dense backend.")
        from pinecone import Pinecone, ServerlessSpec

        client = Pinecone(api_key=self.settings.api_key)
        if not client.has_index(self.settings.index_name):
            if dimension is None:
                raise RuntimeError(
                    f"Pinecone index '{self.settings.index_name}' does not exist. "
                    "Run `pramana-rag index-pinecone` first."
                )
            client.create_index(
                name=self.settings.index_name,
                dimension=dimension,
                metric=self.settings.metric,
                spec=ServerlessSpec(cloud=self.settings.cloud, region=self.settings.region),
            )
        self._index = client.Index(self.settings.index_name)
        return self._index

    # ----------------------------------------------------------------- upsert
    def upsert_records(self, records: Iterable[TextChunkRecord]) -> int:
        records = list(records)
        if not records:
            return 0
        index = self._get_index(dimension=len(records[0].embedding))
        total = 0
        for start in range(0, len(records), UPSERT_BATCH_SIZE):
            batch = records[start : start + UPSERT_BATCH_SIZE]
            index.upsert(
                vectors=[
                    {"id": r.chunk_id, "values": list(r.embedding), "metadata": _to_metadata(r)}
                    for r in batch
                ],
                namespace=self.settings.namespace,
            )
            total += len(batch)
        return total

    # ------------------------------------------------------------------ query
    def search(self, query: str, top_k: int, document_id: str | None = None) -> list[RetrievedChunk]:
        vector = self.embedder.encode_queries([query])[0]
        metadata_filter = {"document_id": {"$eq": document_id}} if document_id else None
        response = self._get_index().query(
            vector=[float(v) for v in vector],
            top_k=top_k,
            filter=metadata_filter,
            include_metadata=True,
            namespace=self.settings.namespace,
        )
        matches = response["matches"] if isinstance(response, dict) else response.matches
        return [_to_chunk(match, rank) for rank, match in enumerate(matches, start=1)]


def _to_metadata(record: TextChunkRecord) -> dict[str, Any]:
    return {
        "text": f"{record.context_prefix}\n{record.text}"[:MAX_METADATA_TEXT_CHARS],
        "document_id": record.document_id,
        "page_number": record.page_number,
        "chunk_label": str(record.metadata.get("chunk_label", record.chunk_id)),
    }


def _to_chunk(match: Any, rank: int) -> RetrievedChunk:
    get = match.get if isinstance(match, dict) else lambda key: getattr(match, key)
    metadata = dict(get("metadata") or {})
    return RetrievedChunk(
        id=get("id"),
        text=metadata.pop("text", ""),
        document_id=metadata.get("document_id", ""),
        page_number=int(metadata.get("page_number", 0)),
        modality="text",
        rank=rank,
        score=float(get("score")),
        metadata={"chunk_label": metadata.get("chunk_label", get("id")), "source": "pinecone"},
    )

"""Chunk storage.

- Local JSON (``storage/<document_id>/chunks.json``): source of truth for chunk
  text; BM25 and keyword search are built from it.
- Pinecone: the only vector index (dense retrieval). Embeddings come from
  Ollama ``qwen3-embedding``.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from powermind_rag.schema import Chunk, RetrievedChunk

PINECONE_TEXT_LIMIT = 8_000  # Pinecone metadata is capped at 40 KB per vector
UPSERT_BATCH = 100


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(c) for c in chunks], ensure_ascii=False), encoding="utf-8")


def load_all_chunks(storage_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(storage_dir.glob("*/chunks.json")):
        chunks.extend(Chunk(**item) for item in json.loads(path.read_text(encoding="utf-8")))
    return chunks


class PineconeIndex:
    def __init__(self, api_key: str, index_name: str, namespace: str, cloud: str, region: str, index: Any = None):
        """``index`` may be injected (tests); otherwise it is created on first use."""
        self.api_key, self.index_name, self.namespace = api_key, index_name, namespace
        self.cloud, self.region = cloud, region
        self._index = index

    def _get(self, dimension: int | None = None):
        if self._index is not None:
            return self._index
        if not self.api_key:
            raise RuntimeError("PINECONE_API_KEY is required for dense retrieval.")
        from pinecone import Pinecone, ServerlessSpec

        client = Pinecone(api_key=self.api_key)
        if not client.has_index(self.index_name):
            if dimension is None:
                raise RuntimeError(f"Pinecone index '{self.index_name}' does not exist; run `pramana ingest` first.")
            client.create_index(
                name=self.index_name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=self.cloud, region=self.region),
            )
        self._index = client.Index(self.index_name)
        return self._index

    def upsert(self, chunks: list[Chunk]) -> int:
        chunks = [c for c in chunks if c.embedding]
        if not chunks:
            return 0
        index = self._get(dimension=len(chunks[0].embedding))
        for start in range(0, len(chunks), UPSERT_BATCH):
            batch = chunks[start : start + UPSERT_BATCH]
            index.upsert(
                vectors=[
                    {
                        "id": c.chunk_id,
                        "values": c.embedding,
                        "metadata": {
                            "document_id": c.document_id,
                            "page_number": c.page_number,
                            "source": c.source,
                            "text": c.text[:PINECONE_TEXT_LIMIT],
                        },
                    }
                    for c in batch
                ],
                namespace=self.namespace,
            )
        return len(chunks)

    def delete_document(self, document_id: str) -> None:
        try:
            self._get().delete(filter={"document_id": {"$eq": document_id}}, namespace=self.namespace)
        except Exception:
            pass  # index or namespace may not exist yet

    def query(self, vector: list[float], top_k: int, document_id: str | None = None) -> list[RetrievedChunk]:
        response = self._get().query(
            vector=vector,
            top_k=top_k,
            filter={"document_id": {"$eq": document_id}} if document_id else None,
            include_metadata=True,
            namespace=self.namespace,
        )
        matches = response["matches"] if isinstance(response, dict) else response.matches
        results = []
        for match in matches:
            get = match.get if isinstance(match, dict) else (lambda k, m=match: getattr(m, k))
            meta = get("metadata") or {}
            results.append(
                RetrievedChunk(
                    chunk_id=get("id"),
                    document_id=meta.get("document_id", ""),
                    page_number=int(meta.get("page_number", 0)),
                    source=meta.get("source", "text"),
                    text=meta.get("text", ""),
                    score=float(get("score")),
                )
            )
        return results

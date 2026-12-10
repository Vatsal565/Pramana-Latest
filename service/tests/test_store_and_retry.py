from urllib.error import HTTPError

import pytest

from powermind_rag.graph.retry import is_transient_error
from powermind_rag.schema import Chunk
from powermind_rag.store import PineconeIndex


class FakePineconeIndex:
    def __init__(self):
        self.vectors = {}

    def upsert(self, vectors, namespace):
        self.vectors.update({v["id"]: v for v in vectors})

    def query(self, vector, top_k, filter, include_metadata, namespace):
        hits = [
            v
            for v in self.vectors.values()
            if not filter or v["metadata"]["document_id"] == filter["document_id"]["$eq"]
        ]
        return {"matches": [{"id": v["id"], "score": 0.8, "metadata": v["metadata"]} for v in hits[:top_k]]}

    def delete(self, filter, namespace):
        self.vectors = {
            k: v for k, v in self.vectors.items() if v["metadata"]["document_id"] != filter["document_id"]["$eq"]
        }


def test_pinecone_upsert_query_filter_and_skip_unembedded():
    index = PineconeIndex("", "idx", "ns", "aws", "us-east-1", index=FakePineconeIndex())
    chunks = [
        Chunk("doc:c1", "doc", 3, "text", "EBITDA Rs 7,688 cr", [0.1, 0.2]),
        Chunk("doc:c2", "doc", 4, "text", "no vector stored"),
    ]
    assert index.upsert(chunks) == 1
    [hit] = index.query([0.1, 0.2], top_k=5, document_id="doc")
    assert hit.citation == "[p3:c1]" and "7,688" in hit.text
    assert index.query([0.1, 0.2], top_k=5, document_id="other") == []
    index.delete_document("doc")
    assert index.query([0.1, 0.2], top_k=5) == []


@pytest.mark.parametrize(
    "exc,expected",
    [
        (HTTPError("u", 429, "", None, None), True),
        (HTTPError("u", 400, "", None, None), False),
        (TimeoutError(), True),
        (RuntimeError("HTTP 503 Service Unavailable"), True),
        (ValueError("bad json"), False),
        (type("PineconeConnectionError", (Exception,), {})("[Errno 8] nodename nor servname provided"), True),
        (RuntimeError("Temporary failure in name resolution"), True),
    ],
)
def test_is_transient_error(exc, expected):
    assert is_transient_error(exc) is expected

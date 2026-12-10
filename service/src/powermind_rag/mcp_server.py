"""MCP server: exposes Pramana to MCP hosts (Claude Desktop, IDEs, agents).

Tools
- ask(question)                 -> full LangGraph answer with citations
- retrieve_evidence(query)      -> raw cited chunks, for hosts that synthesize themselves
- ingest_pdf(path)              -> add a PDF
- list_documents()
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

from powermind_rag.schema import RetrievedChunk
from powermind_rag.service import Pramana

mcp = FastMCP(
    name="Pramana RAG",
    instructions=(
        "Pramana answers questions about ingested financial PDFs with page citations like [p3:c12]. "
        "Use `ask` for a verified answer, or `retrieve_evidence` to get cited passages and answer yourself "
        "using only those passages."
    ),
)


@lru_cache(maxsize=1)
def _app() -> Pramana:
    return Pramana(log=lambda _msg: None)


def _chunk(c: RetrievedChunk) -> dict[str, Any]:
    return {
        "citation": c.citation,
        "document_id": c.document_id,
        "page": c.page_number,
        "source": c.source,
        "text": c.text,
    }


@mcp.tool
def ask(question: str, document_id: str | None = None) -> dict[str, Any]:
    """Answer a question about the ingested documents. Returns the answer, citations and graph trace."""
    answer = _app().ask(question, document_id)
    return {
        "answer": answer.text,
        "citations": [_chunk(c) for c in answer.citations],
        "used_visual_fallback": answer.used_visual_fallback,
        "trace": answer.trace,
    }


@mcp.tool
def retrieve_evidence(query: str, top_k: int = 8, document_id: str | None = None) -> dict[str, Any]:
    """Hybrid retrieval (keyword + BM25 + Pinecone) without generation."""
    return {"query": query, "evidence": [_chunk(c) for c in _app().retrieve(query, top_k, document_id)]}


@mcp.tool
def ingest_pdf(path: str) -> dict[str, Any]:
    """Ingest a PDF from a local path (text + GLM-OCR tables + VLM visuals -> Pinecone)."""
    pdf = Path(path).expanduser()
    if not pdf.exists():
        return {"error": f"File not found: {pdf}"}
    return _app().ingest(pdf)


@mcp.tool
def list_documents() -> dict[str, Any]:
    """List ingested document ids."""
    return {"documents": _app().documents()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pramana MCP server")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    if args.transport == "stdio":
        mcp.run()
    else:
        mcp.run(transport="http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()

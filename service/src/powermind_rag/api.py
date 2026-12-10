"""HTTP API for the frontend. Same ``Pramana`` object as the CLI and MCP server.

Run: uvicorn powermind_rag.api:app --port 8000
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from powermind_rag.service import Pramana

app = FastAPI(title="Pramana API", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
_ingest_lock = asyncio.Lock()


@lru_cache(maxsize=1)
def pramana() -> Pramana:
    return Pramana()


class AskRequest(BaseModel):
    question: str
    document_id: str | None = None


class Citation(BaseModel):
    citation: str
    document_id: str
    page: int
    source: str
    text: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    used_visual_fallback: bool
    is_fallback: bool
    trace: list[str]
    seconds: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/documents")
def documents() -> dict:
    return {"documents": pramana().documents()}


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest) -> AskResponse:
    if not request.question.strip():
        raise HTTPException(400, "question is required")
    answer = await run_in_threadpool(pramana().ask, request.question, request.document_id)
    return AskResponse(
        answer=answer.text,
        citations=[
            Citation(citation=c.citation, document_id=c.document_id, page=c.page_number, source=c.source, text=c.text)
            for c in answer.citations
        ],
        used_visual_fallback=answer.used_visual_fallback,
        is_fallback=answer.is_fallback,
        trace=answer.trace,
        seconds=round(answer.seconds, 2),
    )


@app.post("/ingest")
async def ingest(file: UploadFile) -> dict:
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "only PDF files are supported")
    async with _ingest_lock:  # one ingestion at a time (OCR/VLM are heavy)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / Path(file.filename).name
            with path.open("wb") as out:
                shutil.copyfileobj(file.file, out)
            return await run_in_threadpool(pramana().ingest, path)

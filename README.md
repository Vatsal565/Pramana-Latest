# Pramana

Pramana is an explainable multimodal RAG system for financial documents: annual reports,
board outcomes and investor presentations, where facts live in text, tables, charts and
infographics. Every answer cites the page and chunk it came from (`[p7:c42]`), passes CRAG
relevance grading and a LettuceDetect hallucination check, or is refused.

Nothing is tuned to one document or question: the same pipeline runs on any financial PDF.

![Pramana Architecture](Architecture.jpeg)

The diagram source is [docs/architecture.svg](docs/architecture.svg). To regenerate it:
`rsvg-convert -w 3400 -b white docs/architecture.svg -o arch.png && sips -s format jpeg arch.png --out Architecture.jpeg`

## Architecture

| Stage | What | Where it runs |
| --- | --- | --- |
| Text | PyMuPDF page text, with page furniture removed (footers, letterheads, icon labels, page numbers) | local |
| OCR | GLM-OCR table recognition | local (Ollama) |
| VLM | Nemotron VL page analysis (summary, OCR text, chart/infographic data, captioned tables), Gemini as fallback | NVIDIA API / Gemini API |
| Chunking | Sentence-safe splitter (keeps `Rs. 7,688 cr` intact); small sections packed; tables keep caption + unit and repeat the header row; duplicate OCR/VLM tables and VLM filler dropped; every chunk starts with `<document>, page N - <page title>` | local |
| Embeddings | `qwen3-embedding:0.6b` (1024-dim) | local (Ollama) |
| Retrieval | keyword + BM25 (local) + dense (Pinecone), merged with Reciprocal Rank Fusion | local + Pinecone |
| Orchestration | LangGraph, 8 nodes: small-talk check, CRAG grading, query rewrite loop, cited generation, validation, VLM page fallback | local |
| LLM | `qwen3:4b-instruct` for intent, grading, rewriting and answers | local (Ollama) |
| Grading | an answer is written only if a chunk scores ≥ 0.9 (states the answer); chunks ≥ 0.5 ride along as support | local |
| Verification | citation check + LettuceDetect (ModernBERT); the page fallback must quote page evidence or answer "Not found" | local |

```mermaid
flowchart LR
    A[analyze_query] -- search --> R[retrieve] --> G[grade_documents]
    A -- small_talk --> F
    G -- relevant --> GEN[generate] --> VAL[validate_answer]
    G -- rewrite --> RW[rewrite_query] --> R
    G -- exhausted --> V[visual_fallback]
    VAL -- retry --> GEN
    VAL -- not_found --> V
    VAL -- valid --> F[finalize]
    VAL -- give_up --> V
    V --> F
```

- [LangGraph orchestration](docs/langgraph.md): nodes, edges and the three kinds of retries
- [Ingestion](docs/ingestion.md): text + OCR + VLM, the chunk splitter, Pinecone
- [Interfaces](docs/interfaces.md): HTTP API (frontend), MCP server, CLI

## Results

`pramana eval` on the 3 sample PDFs (78 pages, 380 chunks): **12 of 12 correct**, including
values that are only in charts and infographics, and "Not found in the document." for a question
the documents can't answer. Answers are in
[service/outputs/eval_results.json](service/outputs/eval_results.json).

## Repository layout

```text
service/src/powermind_rag/
  service.py        Pramana: the one object the CLI, API and MCP server use
  graph/            LangGraph: state, 8 nodes, builder, retry policy
  ingest.py         per-page text + OCR + VLM -> chunks -> embeddings -> Pinecone
  chunking.py       sentence-safe splitter, captioned tables, filler + page-furniture removal
  retrieval.py      keyword + BM25 + Pinecone, RRF
  llm_tasks.py      CRAG grading, query rewrite, cited answers (Ollama)
  verifier.py       LettuceDetect
  vlm.py            NVIDIA Nemotron VL + Gemini fallback, page analysis prompt
  ocr.py            GLM-OCR tables (Ollama)
  store.py          chunks.json + Pinecone index
  api.py            FastAPI for the frontend: /ask, /ingest, /documents, /documents/{id}/pdf
  mcp_server.py     MCP tools
  cli.py            pramana ingest | ask | eval | graph-diagram
service/tests/      unit + graph path tests (no network)
service/data/       sample PDFs
service/storage/    per document: OCR + VLM caches, page images, chunks.json
frontend/           Next.js UI: chat, upload, document list, PDF preview (proxied to api.py)
docs/               LangGraph, ingestion and interface docs; architecture.svg
```

## Setup

```bash
# 1. Local models
brew install ollama && ollama serve &
ollama pull qwen3:4b-instruct && ollama pull qwen3-embedding:0.6b && ollama pull glm-ocr

# 2. Python package
python -m venv .venv && source .venv/bin/activate
pip install -e "service[dev]" && pip install --no-deps lettucedetect==0.2.3

# 3. Keys (NVIDIA, optional Gemini, Pinecone)
cp .env.example .env
cp frontend/.env.example frontend/.env.local   # RAG_API_URL, default http://localhost:8000
```

Ingestion runs the VLM once per page (~75 s per page on the NVIDIA API) and caches the result, so
re-ingesting only re-chunks and re-embeds.

## Run

```bash
pramana ingest service/data
pramana ask "What is the consolidated total income in H1-26?" --show-trace

uvicorn powermind_rag.api:app --port 8000       # API for the frontend
cd frontend && npm install && npm run dev       # UI on http://localhost:3000
pramana-mcp                                     # MCP server (stdio)
```

Docker: `docker compose up` starts Ollama and the API. See the comments in
[docker-compose.yml](docker-compose.yml).

## Tests

```bash
cd service && pytest -q    # 60 tests, no network: graph paths, chunking, retrieval, OCR, VLM
```

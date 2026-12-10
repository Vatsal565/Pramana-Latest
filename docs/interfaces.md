# Interfaces: HTTP API, MCP server, CLI

All three wrap the same `Pramana` object (`service/src/powermind_rag/service.py`), so the
frontend, MCP hosts and the terminal get identical answers.

## HTTP API (used by the frontend)

```bash
uvicorn powermind_rag.api:app --port 8000
```

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| GET | `/health` | none | `{"status": "ok"}` |
| GET | `/documents` | none | ingested document ids |
| POST | `/ask` | `{"question": "...", "document_id": null}` | `answer`, `citations[]`, `trace[]`, `used_visual_fallback`, `is_fallback`, `seconds` |
| POST | `/ingest` | multipart `file=<pdf>` | ingestion report |

The Next.js frontend calls these through its own routes, `frontend/app/api/chat/route.ts` and
`frontend/app/api/upload/route.ts`. Set `RAG_API_URL` in `frontend/.env.local` (default
`http://localhost:8000`).

## MCP server

```bash
pramana-mcp                       # stdio (Claude Desktop, IDEs)
pramana-mcp --transport http --port 8001
```

| Tool | Purpose |
| --- | --- |
| `ask(question, document_id?)` | Full LangGraph answer with citations and trace |
| `retrieve_evidence(query, top_k?, document_id?)` | Cited chunks only, for hosts that write the answer themselves |
| `ingest_pdf(path)` | Ingest a local PDF |
| `list_documents()` | Ingested document ids |

Claude Desktop config example:

```json
{
  "mcpServers": {
    "pramana": {
      "command": "/path/to/Pramana-Latest/.venv/bin/pramana-mcp",
      "env": { "PRAMANA_STORAGE_DIR": "/path/to/Pramana-Latest/service/storage" }
    }
  }
}
```

## CLI

```bash
pramana ingest service/data                 # a PDF or a folder of PDFs
pramana ask "What is the consolidated total income in H1-26?" --show-trace
pramana eval --questions service/tests.json # answers every question and saves JSON
pramana graph-diagram                       # Mermaid diagram from the compiled graph
```

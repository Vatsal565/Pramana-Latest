# LangGraph Orchestration

`pramana-rag ask --graph` runs a question through an explicit LangGraph state machine
instead of the linear `MultimodalRAGPipeline.answer()` method. The building blocks are
the same (BM25 + keyword + dense retrieval, RRF, Gemini CRAG grading, NVIDIA/Gemini
generation, VLM page fallback). The graph makes every decision a visible node or edge:
when to rewrite the query, when to regenerate and when to fall back to page images.

Code: [`service/src/powermind_rag/graph/`](../service/src/powermind_rag/graph)

| File | Purpose |
| --- | --- |
| `state.py` | `RAGGraphState`, the typed dict passed between nodes |
| `nodes.py` | The 8 node functions and the 2 routing functions |
| `builder.py` | Wires nodes, edges and retry policies, then compiles the graph |
| `retry.py` | `is_transient_error()`, which decides what LangGraph retries |
| `pinecone_store.py` | Pinecone dense index (upsert + filtered query) |

## Graph

```mermaid
flowchart TD
    S([START]) --> A[analyze_query]
    A --> R["retrieve 🔁<br/>BM25 + keyword + dense<br/>(Pinecone or FAISS) → RRF"]
    R --> G["grade_documents 🔁<br/>Gemini CRAG relevance 0..1"]

    G -- "relevant<br/>(≥1 chunk ≥ 0.4)" --> GEN["generate 🔁<br/>NVIDIA / Gemini, cited answer"]
    G -- "rewrite<br/>(rewrite_count < 2)" --> RW["rewrite_query<br/>LLM rewrite → synonym fallback"]
    G -- "exhausted<br/>(2 rewrites used)" --> V["visual_fallback 🔁<br/>page images → NVIDIA Phi-4 → Gemini"]

    RW -- "top_k widens each pass" --> R

    GEN --> VAL["validate_answer<br/>citations ⊆ context, optional LettuceDetect"]
    VAL -- valid --> F[finalize]
    VAL -- "retry<br/>(generation_count < 2)" --> GEN
    VAL -- "not_found" --> V
    VAL -- "give_up" --> F

    V --> F
    F --> E([END])

    classDef api fill:#fff4e5,stroke:#e8a33d
    class R,G,GEN,V api
```

🔁 = node wrapped in a LangGraph `RetryPolicy` (it calls an external API).

You can regenerate the raw diagram from the compiled graph at any time:

```bash
cd service && python -m powermind_rag.cli graph-diagram
```

## Nodes

| Node | Reads | Writes | What it does |
| --- | --- | --- | --- |
| `analyze_query` | `query` | `search_query`, `keyword_terms`, counters | Loads local indexes, extracts keyword terms (quoted phrases, finance aliases like EBITDA/FFO/CAGR), resets counters |
| `retrieve` | `search_query`, `keyword_terms`, `rewrite_count` | `candidates` | Runs BM25 + keyword (local) + dense (Pinecone or FAISS), fuses them with Reciprocal Rank Fusion (k=60), keeps the top 16. `top_k = 12 × (1 + rewrite_count)`, so each retry searches deeper |
| `grade_documents` | `query`, `candidates` | `grades`, `supported` | CRAG: Gemini scores every candidate 0 to 1. Chunks scoring at least 0.4 are `supported` |
| `rewrite_query` | `query`, `search_query`, `candidates` | `search_query`, `keyword_terms`, `rewrite_count + 1` | Asks the LLM for one search query in report vocabulary and shows it the passages that were graded irrelevant. If the LLM fails, it falls back to a deterministic synonym expansion (revenue → total income, profit → PAT…) |
| `generate` | `supported`, `answer_feedback` | `answer`, `evidence`, `generation_count + 1` | Grounded answer with `[pN:cK]` citations. On a retry, the previous rejection reason is added to the prompt |
| `validate_answer` | `answer`, `evidence` | `validation_errors`, `answer_feedback` | Rejects answers with no citations or with citations to chunks the model never saw. Optionally runs the LettuceDetect hallucination verifier |
| `visual_fallback` | `query`, `candidates` | `answer`, `used_visual_fallback` | Sends the top 3 page images to the VLM (NVIDIA Phi-4 multimodal first, Gemini as fallback) for charts and infographics that text extraction missed |
| `finalize` | everything | `answer`, `is_fallback` | Never returns an unvalidated answer: if validation still fails, it returns `Fallback: Not found in the document.` |

## Edges

| From | Condition | To |
| --- | --- | --- |
| `START` | always | `analyze_query` |
| `analyze_query` | always | `retrieve` |
| `retrieve` | always | `grade_documents` |
| `grade_documents` | `relevant`: at least one chunk passed grading | `generate` |
| `grade_documents` | `rewrite`: none passed and `rewrite_count < 2` | `rewrite_query` |
| `grade_documents` | `exhausted`: none passed after 2 rewrites | `visual_fallback` |
| `rewrite_query` | always (loop) | `retrieve` |
| `generate` | always | `validate_answer` |
| `validate_answer` | `valid` | `finalize` |
| `validate_answer` | `retry`: bad or missing citations and `generation_count < 2` | `generate` |
| `validate_answer` | `not_found`: model said "Not found in the document." | `visual_fallback` |
| `validate_answer` | `give_up`: still invalid after 2 generations | `finalize` |
| `visual_fallback` | always | `finalize` |
| `finalize` | always | `END` |

Conditional edges are chosen by `route_after_grading()` and `route_after_validation()`
in `nodes.py`. These are pure functions of the state and never call a model.

## Retries: three different kinds

| Kind | Where | Limit | Triggered by |
| --- | --- | --- | --- |
| **Transient API retry** | `RetryPolicy` on `retrieve`, `grade_documents`, `generate`, `visual_fallback` | 3 attempts, backoff 1s → 2s → 4s (max 10s) with jitter | `is_transient_error()`: HTTP 408/429/5xx, timeouts, connection errors, "rate limit"/"RESOURCE_EXHAUSTED" messages. 400s and bugs fail fast |
| **Corrective retrieval loop** | `grade_documents → rewrite_query → retrieve` | 2 rewrites (`MAX_QUERY_REWRITES`) | No chunk passed CRAG grading |
| **Self-correcting generation** | `validate_answer → generate` | 2 generations (`MAX_GENERATION_ATTEMPTS`) | Answer had no citations or cited chunks not in the context |

The first kind re-runs the **same node** inside LangGraph, so it never appears in
the trace. The other two are **graph loops**, so they do appear in the trace.
`recursion_limit=25` is a hard stop on top of the counters.

## Pinecone

The dense leg of `retrieve` can run on Pinecone instead of the local FAISS index:

```bash
cd service
python -m powermind_rag.cli index-pinecone        # upsert stored chunks (NVIDIA nv-embed-v1 vectors)
python -m powermind_rag.cli ask --graph --pinecone --show-trace "What is the consolidated total income in H1-26?"
```

- It is a serverless index: cosine metric, and the dimension comes from the stored embeddings.
- Upserts go in batches of 100. Each vector carries metadata `{text, document_id, page_number, chunk_label}`, and the text is truncated to 8,000 characters because of Pinecone's 40 KB metadata limit.
- `--document-id` becomes a Pinecone metadata filter `{"document_id": {"$eq": ...}}`.
- BM25 and keyword search stay local, so hybrid retrieval still works when Pinecone is used.

Environment variables: `PINECONE_API_KEY`, `PINECONE_INDEX` (default `pramana-chunks`),
`PINECONE_NAMESPACE`, `PINECONE_CLOUD`, `PINECONE_REGION`.

## Example trace

Shape of the `--show-trace` output when the first search misses and one rewrite fixes it:

```text
$ python -m powermind_rag.cli ask --graph --show-trace "What drivers are mentioned for EBITDA changes in H1-26?"
<answer with [pN:cK] citations>
trace: analyze_query -> retrieve -> grade_documents -> rewrite_query -> retrieve -> grade_documents -> generate -> validate_answer -> finalize
query rewrites: 1, generations: 1
```

## Tests

`service/tests/test_langgraph_flow.py` runs every path with a fake pipeline (no API keys):
happy path, rewrite and then success, rewrites exhausted leading to VLM fallback, uncited answer
regenerated with feedback, hallucinated citation leading to the safe fallback, `NOT_FOUND`
leading to VLM fallback, 429 retried by `RetryPolicy`, `ValueError` failing fast, and Pinecone
upsert/query with a metadata filter.

```bash
cd service && pip install -e ".[graph]" pytest && pytest tests/test_langgraph_flow.py -q
```

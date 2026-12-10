# LangGraph Orchestration

Every question runs through an explicit LangGraph state machine. Each decision is a
visible node or edge: when to rewrite the query, when to regenerate an answer, and when
to fall back to reading page images.

Code: [`service/src/powermind_rag/graph/`](../service/src/powermind_rag/graph)

| File | Purpose |
| --- | --- |
| `state.py` | `RAGGraphState`, the typed dict passed between nodes |
| `nodes.py` | The 8 node functions and the 2 routing functions |
| `builder.py` | Wires nodes, edges and retry policies, then compiles the graph |
| `retry.py` | `is_transient_error()`, which decides what LangGraph retries |

The nodes call components on the `Pramana` object (`service.py`):

| Component | Implementation | Runs |
| --- | --- | --- |
| `app.retriever` | keyword + BM25 over local chunks, dense search in Pinecone, merged with RRF | local + Pinecone |
| `app.llm` | `qwen3:4b-instruct`: CRAG grading, query rewrite, cited answers | Ollama (local) |
| `app.verifier` | LettuceDetect (ModernBERT) hallucination detector | local |
| `app.vlm` | NVIDIA Nemotron VL, with Gemini as fallback | API |

## Graph

```mermaid
flowchart TD
    S([START]) --> A[analyze_query]
    A --> R["retrieve 🔁<br/>keyword + BM25 + Pinecone → RRF"]
    R --> G["grade_documents 🔁<br/>CRAG: local LLM scores each chunk 0..1"]

    G -- "relevant<br/>(≥1 chunk ≥ 0.5)" --> GEN["generate 🔁<br/>cited answer (local LLM)"]
    G -- "rewrite<br/>(rewrite_count < 2)" --> RW["rewrite_query<br/>report vocabulary"]
    G -- "exhausted<br/>(2 rewrites used)" --> V["visual_fallback 🔁<br/>page images → NVIDIA VL → Gemini"]

    RW -- "search goes deeper each pass" --> R

    GEN --> VAL["validate_answer<br/>citations ⊆ context + LettuceDetect"]
    VAL -- valid --> F[finalize]
    VAL -- "retry<br/>(generation_count < 2)" --> GEN
    VAL -- "not_found" --> V
    VAL -- "give_up<br/>(2 invalid answers)" --> V

    V --> F
    F --> E([END])

    classDef api fill:#fff4e5,stroke:#e8a33d
    class R,G,GEN,V api
```

🔁 = node wrapped in a LangGraph `RetryPolicy`, because it calls a model or service.

To print the diagram generated from the compiled graph: `pramana graph-diagram`.

## Nodes

| Node | Reads | Writes | What it does |
| --- | --- | --- | --- |
| `analyze_query` | `query` | `search_query`, `keyword_terms`, counters | Extracts keyword terms (quoted phrases, finance aliases like EBIDTA→EBITDA) and resets counters |
| `retrieve` | `search_query`, `keyword_terms`, `rewrite_count` | `candidates` | Runs keyword, BM25 and Pinecone search, merges them with Reciprocal Rank Fusion (k=60) and keeps the top 8. Per-retriever `top_k = 12 × (1 + rewrite_count)`, so each retry searches deeper |
| `grade_documents` | `query`, `candidates` | `grades`, `supported` | CRAG: one LLM call scores every candidate from 0 to 1. Chunks scoring at least 0.5 are `supported`, but only if at least one chunk scores at least 0.9 (it states the answer); related-only chunks never reach the answer model on their own (`PRAMANA_ANSWER_THRESHOLD`). Passages are numbered from 1 and the prompt shows only the output format (see below) |
| `rewrite_query` | `query`, `search_query`, `candidates` | `search_query`, `keyword_terms`, `rewrite_count + 1` | Rewrites the search in report vocabulary (metric names, periods), showing the LLM the passages that failed grading. Falls back to a fixed expansion if the LLM fails |
| `generate` | `supported`, `answer_feedback` | `answer`, `citations`, `generation_count + 1` | Grounded answer with a `[pN:cK]` label after every fact. On a retry, the rejection reason is added to the prompt |
| `validate_answer` | `answer`, `citations` | `validation_errors`, `answer_feedback`, `verifier_report` | 1) Rejects answers with no citations or with citations to chunks the model never saw. 2) Runs **LettuceDetect** on the answer with citation labels removed: any span flagged with confidence ≥ 0.9 rejects the answer |
| `visual_fallback` | `query`, `candidates` | `answer`, `used_visual_fallback` | Sends the top 3 candidate page images to the VLM (NVIDIA first, Gemini only if NVIDIA errors). Used when text retrieval found nothing relevant, the text answer was "not found", or 2 text answers failed validation. The VLM must quote the page words that answer the question (`EVIDENCE:`) and match every qualifier (person/role, metric, segment, period); a reply without evidence becomes "Not found" |
| `finalize` | everything | `answer`, `is_fallback`, `citations` | Keeps only the citations the answer actually uses. A text answer that failed validation is never returned |

## Edges

| From | Condition | To |
| --- | --- | --- |
| `START` | always | `analyze_query` |
| `analyze_query` | always | `retrieve` |
| `retrieve` | always | `grade_documents` |
| `grade_documents` | `relevant`: a chunk scored ≥ 0.9, plus any ≥ 0.5 alongside it | `generate` |
| `grade_documents` | `rewrite`: none passed and `rewrite_count < 2` | `rewrite_query` |
| `grade_documents` | `exhausted`: none passed after 2 rewrites | `visual_fallback` |
| `rewrite_query` | always (loop) | `retrieve` |
| `generate` | always | `validate_answer` |
| `validate_answer` | `valid` | `finalize` |
| `validate_answer` | `retry`: bad citations or LettuceDetect rejection, and `generation_count < 2` | `generate` |
| `validate_answer` | `not_found`: the answer contains "Not found in the document." | `visual_fallback` |
| `validate_answer` | `give_up`: still invalid after 2 generations | `visual_fallback` (the invalid text answer is discarded) |
| `visual_fallback` | always | `finalize` |
| `finalize` | always | `END` |

The conditional edges are chosen by `route_after_grading()` and `route_after_validation()`.
These are pure functions of the state and never call a model.

## Retries: three different kinds

| Kind | Where | Limit | Triggered by |
| --- | --- | --- | --- |
| **Transient retry** | `RetryPolicy` on `retrieve`, `grade_documents`, `generate`, `visual_fallback` | 3 attempts, backoff 1s → 2s → 4s (max 10s) with jitter | `is_transient_error()`: HTTP 408/429/5xx, timeouts, connection errors. 400s and bugs fail fast |
| **Corrective retrieval (CRAG)** | `grade_documents → rewrite_query → retrieve` | 2 rewrites | No chunk passed relevance grading |
| **Self-correcting generation** | `validate_answer → generate` | 2 generations | Missing or invented citations, or LettuceDetect found unsupported spans |

The first kind re-runs the **same node** inside LangGraph, so it never appears in the
trace. The other two are **graph loops**, so they do appear in the trace.
`recursion_limit=25` is a hard stop on top of the counters.

### Why the 0.9 LettuceDetect threshold

Measured on the press-release EBITDA table:

| Answer | Highest-confidence flagged span | Verdict |
| --- | --- | --- |
| EBITDA in H1 FY26 was Rs. 7,688 cr | ` cr.` 0.80 (unit noise) | supported |
| EBITDA in H1 FY26 was Rs. **9,999** cr | ` was Rs. 9,999 cr.` 0.98 | rejected |
| Total income Rs. 44,281 cr, down 10% | none | supported |
| Total income Rs. 44,281 cr, **up 25%** | whole sentence 0.99 | rejected |

Citation labels are removed before the check, because the classifier scored `[p2:c12]`
as unsupported text (0.99) even in correct answers.

## Real traces

From `pramana eval` on the 3 sample PDFs (78 pages, 380 chunks): **12 of 12 correct**.
Local models in Ollama on an M4 with 16 GB, VLM on the NVIDIA API.

| Question | Path | Answer |
| --- | --- | --- |
| Consolidated total income in H1-26? | happy path | 44,281 ₹ crore `[p2:c3]` |
| Total income of incubating businesses in H1-25? | happy path | 17,287 ₹ crore `[p2:c3]` |
| NDTV's parent category and promoter holding (infographic)? | happy path | Other, 64.71% `[p6:c15]` |
| Adani Family's equity stake in AEL (diagram)? | happy path (VLM chart description is indexed) | 73.97% `[p6:c15]` |
| EBITDA CAGR for CAT (FFO)? | happy path | 32% `[p7:c19]` |
| Summarize airport performance in H1-26 | happy path | Pax 46.0 Mn (+2%), ATM 301.7k (-1%), cargo 5.7 L-MT (+4%) |
| CEO's email address? | not found → `visual_fallback` | Not found in the document. |

### Fixed along the way: the grader always rejected passage 0

The grading prompt showed `{"scores": {"0": 0.0, "1": 1.0, ...}}` as its example, and qwen3:4b
copied it: whatever chunk ranked first scored 0.0, and the second scored 1.0. Moving the right
chunk from slot 0 to slot 3 changed its score from 0.0 to 0.5, which confirmed the bias. Passages are
now numbered from 1 and the prompt shows only the format (`{"<passage number>": <score>}`).
The best-ranked chunk is no longer thrown away.

### Fixed along the way: the page-image fallback answered for the wrong person

Asked for the CEO's email, the fallback returned the investor-relations email printed on the page.
The prompt now requires the answer to match every qualifier in the question. It also requires an
`EVIDENCE:` line copying the page words that answer it, and a reply without evidence is
returned as "Not found". This is a general rule, not one written for this question.

### Fixed along the way: the NDTV miss

The first eval answered 69.02% (a footnote) instead of 64.71% (the value in the diagram).
Three causes, all upstream of the graph:

1. **Chunking dropped the line.** `- NDTV⁶ (64.71%)` is mostly capital letters, so the splitter
   treated it as a heading and lost it. Bullets and lines with figures are now never headings.
2. **Fragments without context.** Each "Under Other:" list was its own ~25-word chunk, cut off from
   the chart description it belongs to. Sub-headings now stay inline, so the whole org chart is
   one chunk.
3. **Rare terms were drowned out.** BM25 counted stopwords, so in a 30-word question chunks
   containing "the / which / on" outranked the one with "NDTV" (rank 212). Keyword search weighted
   "Adani" (in nearly every chunk) the same as "NDTV" (5 chunks). Stopwords are now removed and
   keyword matches are IDF-weighted.

Measured on all 78 pages: the share of data lines that reach a chunk went from 96.6% to 98.2%; the
rest are scanner noise and signature stamps.

## Tests

`service/tests/test_graph.py` runs every path with a fake app (no models, no network):
- happy path
- rewrite then success (with a deeper search)
- rewrites exhausted, leading to the VLM fallback
- an uncited answer regenerated with feedback
- two invented citations, after which the graph reads the page images instead
- a partial answer ending in "Not found", sent to the VLM fallback
- a LettuceDetect rejection that leads to regeneration
- a `NOT_FOUND` answer that leads to the VLM fallback
- a 429 error retried by `RetryPolicy`
- a `ValueError` that fails fast

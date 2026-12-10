# Ingestion

Code: [`ingest.py`](../service/src/powermind_rag/ingest.py),
[`chunking.py`](../service/src/powermind_rag/chunking.py),
[`ocr.py`](../service/src/powermind_rag/ocr.py),
[`vlm.py`](../service/src/powermind_rag/vlm.py),
[`store.py`](../service/src/powermind_rag/store.py)

```mermaid
flowchart LR
    PDF --> T["PyMuPDF<br/>page text"]
    PDF --> IMG[page images]
    IMG --> O["GLM-OCR (Ollama)<br/>tables"]
    IMG --> V["Nemotron VL (NVIDIA)<br/>→ Gemini fallback<br/>page analysis"]
    T --> C["combined page text"]
    O --> C
    V --> C
    C --> S["chunk splitter<br/>prose + table chunks"]
    S --> E["qwen3-embedding (Ollama)"]
    E --> P[(Pinecone)]
    S --> J[("chunks.json<br/>keyword + BM25")]
```

## Per page

1. **Text**: PyMuPDF extracts the body text in reading order.
2. **OCR**: GLM-OCR (0.9B, running locally in Ollama) is given the `Table Recognition:` prompt
   and returns the page's tables as HTML or markdown. HTML tables are converted to markdown,
   with `colspan`/`rowspan` expanded so every value sits under its column header.
   The model runs with a 16K context window, because the page image alone uses about
   4K tokens and the default window cut the output off.
3. **VLM page analysis**: NVIDIA Nemotron VL reads the page image and returns markdown with
   four sections: Page Summary, OCR Text, Visual/Chart/Infographic Data, and Tables. Gemini is
   called only when the NVIDIA request fails.
4. The three outputs are joined into one **combined page text**. The VLM's "OCR Text" section is
   indexed only on image-only slides (under 30 words of PDF text). Elsewhere PyMuPDF already has
   the exact text, and on chart slides that section flattens bar values into an unlabelled run
   (`49,263 17,287 31,976 44,281`) that the answer model misread as the wrong period. The prompt
   and the cached analysis are unchanged; only what is indexed differs.

GLM-OCR and VLM results are cached per page in `ocr_tables.json` and
`visual_page_analysis.json`. Re-ingesting therefore only re-chunks and re-embeds; delete a
cache file to re-run that step. A failed page is logged and retried on the next run.

## Chunk splitter

- **Sentences are never split in the middle.** Sentence ends are detected with an abbreviation
  list, so `Rs. 7,688 cr`, `Adani Enterprises Ltd. announced`, `No. 5` and `12.4%` stay in one
  piece.
- **PDF line wraps are joined** into paragraphs. Bullets and heading-like lines start new
  paragraphs.
- **Bullets and figures are never headings.** `- NDTV⁶ (64.71%)` is mostly capitals, but it is data.
- **Sub-headings stay inline.** Inside a markdown section, a line like `Under Other:` becomes a label on
  the next paragraph instead of starting a new chunk, so a chart's lists stay with its description.
  Loose chart labels without a colon (`EBITDA`, `H1-25`) stay plain text.
- **Sentences are packed into chunks of at most 180 words.** The nearest heading is prefixed to
  every chunk (e.g. `Visual, Chart, And Infographic Data: ...`), so each chunk describes itself.
- **Tables are kept whole** if they are under 220 words. Larger tables are split by rows, and
  every piece repeats the header row.
- **Exact duplicate chunks are dropped**: the same sentence can appear in both the PDF text and
  the VLM's OCR section.

## Storage

- `service/storage/<document_id>/chunks.json`: chunk text and vectors. This is the source of
  truth, and keyword + BM25 search are built from it at startup.
- **Pinecone**: serverless index, cosine metric, dimension 1024. Each vector carries the
  metadata `{document_id, page_number, source, text}`. Re-ingesting a document deletes its old
  vectors first.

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

1. **Text**: PyMuPDF extracts the body text in reading order. **Page furniture is removed
   first**: lines at a page's edges (first/last 6 lines) that repeat on at least 25% of pages
   (digits ignored), such as the CIN/registered-office footer, "STRICTLY CONFIDENTIAL" and the
   slide icons' alt text ("Home outline", "Hamburger Menu Icon with solid fill"). Furniture is
   detected on the unsorted text layer, where those labels are clean lines. The sorted layer
   merges them into content ("... total home outline Hamburgersolid fill Menu Icon with"), so
   runs made only of those words are also cut from the edge lines. The bare page number is
   removed too.
2. **OCR**: GLM-OCR (0.9B, running locally in Ollama) is given the `Table Recognition:` prompt
   and returns the page's tables as HTML or markdown. HTML tables are converted to markdown,
   with `colspan`/`rowspan` expanded so every value sits under its column header.
   The model runs with a 16K context window, because the page image alone uses about
   4K tokens and the default window cut the output off.
3. **VLM page analysis**: NVIDIA Nemotron VL reads the page image and returns markdown with
   four sections: Page Summary, OCR Text, Visual/Chart/Infographic Data, and Tables. Gemini is
   called only when the NVIDIA request fails.
4. The PDF text and the VLM analysis are chunked together; the GLM-OCR tables are added as
   tables without captions (see below). The VLM's "OCR Text" section is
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
- **Small sections are packed together.** Sentences are packed into chunks of at most 180 words,
  each section written once as `Heading: ...`. A new chunk starts at a section boundary only once
  the current chunk has 60 words, so a slide's `Roads: ...` and `Mining Services: ...` share a
  chunk instead of becoming 8-word chunks.
- **Every chunk has a context header**: `<document>, page N - <page title>`, for example
  `AEL Earnings Presentation Q2-FY26, page 20 - AEL : Primary Industry`. The title is the page's
  first line when it reads like a title (short, not a quote, not an address).
- **Filler is dropped.** VLM sentences that only say what is absent (`No charts, graphs, maps ...
  detected.`) or describe styling (`a dark blue header and alternating row shading`) carry no
  information but still match every question about charts.
- **Table residue is dropped.** PyMuPDF reads a table as loose cells (`IRM Volume (MMT) 13.7 11.3
  (17%) ...`), with no column headers. A sentence containing numbers whose words are at least 60%
  cells of a table on the same page is skipped, because the table chunk already holds that row
  with its headers.
- **Tables carry their caption**: `Table: Consolidated Financial Highlights (Rs. in crore)`. The
  caption is the VLM's `### Table N: ...` heading or the short line above the table. A unit line
  (`(Rs. in crore)`) printed under the caption in the PDF is appended. `Note: ...` lines are never
  captions.
- **Duplicate tables are dropped.** GLM-OCR and the VLM often read the same table. A table whose
  cells all appear in another table on the page is dropped, and the larger one is kept. A
  table without a caption borrows the caption of the table it mostly overlaps (at least 50% of
  its cells).
- **Tables are kept whole** if they are under 220 words. Larger tables are split by rows, and
  every piece repeats the header row.
- **Exact duplicate chunks are dropped** (compared without the context header).

Known limit: when a slide has two tables with the same headers and no captions (slide 20: IRM and
Carmichael, both `Activity | Q2-25 | ... | Volume in MMT`), the PDF's reading order puts each
table's label next to the other table, so no caption is guessed. The chunk has the page header
only, and the VLM's chart description names both tables.

## Storage

- `service/storage/<document_id>/chunks.json`: chunk text and vectors. This is the source of
  truth, and keyword + BM25 search are built from it at startup.
- **Pinecone**: serverless index, cosine metric, dimension 1024. Each vector carries the
  metadata `{document_id, page_number, source, text}`. Re-ingesting a document deletes its old
  vectors first.

from __future__ import annotations

import argparse
import json
from pathlib import Path

from powermind_rag.config import RAGConfig
from powermind_rag.pipeline import MultimodalRAGPipeline


DEFAULT_QUESTIONS = [
    ("Q1", "What are the major business segments discussed in the document?"),
    ("Q2", "What is the consolidated total income in H1-26?"),
    ("Q3", "What drivers are mentioned for EBITDA changes in H1-26?"),
    ("Q4", "What is the CEO's email address?"),
    ("Q5 Part 1", "Summarize airport performance in H1-26."),
    ("Q5 Part 2", "Break airport performance in H1-26 down into passenger and cargo changes."),
    ("Q6", "What operational metrics are mentioned for airport performance in H1-26?"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Pramana multimodal RAG")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest")
    ingest.add_argument("pdf", type=Path)
    ingest.add_argument("--doc-type", default="PDF document")
    ingest.add_argument("--section", default="document content")
    ingest.add_argument("--context")

    ingest_dir = sub.add_parser("ingest-dir")
    ingest_dir.add_argument("folder", type=Path)
    ingest_dir.add_argument("--doc-type", default="PDF document")
    ingest_dir.add_argument("--section", default="document content")
    ingest_dir.add_argument("--context")

    embed_data = sub.add_parser(
        "embed-data",
        help="Generate Mistral OCR, VLM page analysis, proposition, and NVIDIA embedding records for every PDF in a folder.",
    )
    embed_data.add_argument("folder", type=Path)

    ask = sub.add_parser("ask")
    ask.add_argument("query")
    ask.add_argument("--show-timings", action="store_true")
    ask.add_argument("--graph", action="store_true", help="Run the LangGraph orchestration instead of the linear pipeline.")
    ask.add_argument("--pinecone", action="store_true", help="With --graph: use Pinecone for the dense retrieval leg.")
    ask.add_argument("--show-trace", action="store_true", help="With --graph: print the nodes the query visited.")
    ask.add_argument("--document-id", help="With --graph: restrict retrieval to one ingested document.")

    sub.add_parser(
        "index-pinecone",
        help="Upsert every stored text chunk (NVIDIA embeddings) into the Pinecone index.",
    )
    sub.add_parser("graph-diagram", help="Print the LangGraph structure as Mermaid.")

    ask_batch = sub.add_parser("ask-batch")
    ask_batch.add_argument("--output", type=Path, default=Path("outputs/qa_results.md"))
    ask_batch.add_argument("--json-output", type=Path, default=Path("outputs/qa_results.json"))

    args = parser.parse_args()
    if args.command == "ingest":
        pipeline = MultimodalRAGPipeline(RAGConfig.from_env())
        report = pipeline.ingest_pdf(args.pdf, args.doc_type, args.section, args.context)
        _print_ingest_report(report)
    elif args.command == "ingest-dir":
        _ingest_folder(
            folder=args.folder,
            doc_type=args.doc_type,
            section=args.section,
            context=args.context,
        )
    elif args.command == "embed-data":
        _ingest_folder(
            folder=args.folder,
            doc_type="PDF document",
            section="document content",
            context=None,
        )
    elif args.command == "ask" and args.graph:
        from powermind_rag.graph import build_rag_graph, run_rag_graph

        pipeline = MultimodalRAGPipeline(RAGConfig.from_env())
        pipeline.load_from_storage()
        graph = build_rag_graph(pipeline, dense_store=_pinecone_store(pipeline) if args.pinecone else None)
        answer, state = run_rag_graph(graph, args.query, document_id=args.document_id)
        print(answer.text)
        if args.show_trace:
            print("trace: " + " -> ".join(state["trace"]))
            print(f"query rewrites: {state.get('rewrite_count', 0)}, generations: {state.get('generation_count', 0)}")
            if state.get("search_query") != args.query:
                print(f"final search query: {state.get('search_query')}")
        if args.show_timings:
            print(f"total {answer.timings['total'] * 1000:.1f} ms")
    elif args.command == "ask":
        pipeline = MultimodalRAGPipeline(RAGConfig.from_env())
        pipeline.load_from_storage()
        answer = pipeline.answer(args.query)
        print(answer.text)
        if args.show_timings:
            print(_format_timing_summary(answer.timings))
    elif args.command == "index-pinecone":
        pipeline = MultimodalRAGPipeline(RAGConfig.from_env())
        pipeline.load_from_storage()
        count = _pinecone_store(pipeline).upsert_records(pipeline.text_records)
        print(f"Upserted {count} chunks into Pinecone.", flush=True)
    elif args.command == "graph-diagram":
        from types import SimpleNamespace

        from powermind_rag.graph import build_rag_graph

        stub = SimpleNamespace(config=SimpleNamespace())
        print(build_rag_graph(stub).get_graph().draw_mermaid())
    elif args.command == "ask-batch":
        print("Loading Pramana RAG pipeline for batch questions...", flush=True)
        pipeline = MultimodalRAGPipeline(RAGConfig.from_env())
        print("Loading stored records...", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("# Pramana RAG Question Results\n\nStarting batch run...\n", encoding="utf-8")
        args.json_output.write_text("[]", encoding="utf-8")
        results: list[dict] = []
        try:
            pipeline.load_from_storage()
        except Exception as exc:
            error_text = f"Batch run failed before questions could be asked: {exc}"
            args.output.write_text(
                f"# Pramana RAG Question Results\n\n{error_text}\n",
                encoding="utf-8",
            )
            args.json_output.write_text(json.dumps({"error": error_text}, indent=2), encoding="utf-8")
            print(error_text, flush=True)
            return
        for label, question in DEFAULT_QUESTIONS:
            print(f"Asking {label}...", flush=True)
            answer = pipeline.answer(question)
            results.append(
                {
                    "id": label,
                    "question": question,
                    "answer": answer.text,
                    "is_fallback": answer.is_fallback,
                    "citations": [chunk.citation for chunk in answer.retrieved],
                    "retrieved": [
                        {
                            "id": chunk.id,
                            "document_id": chunk.document_id,
                            "page_number": chunk.page_number,
                            "modality": chunk.modality,
                            "score": chunk.score,
                            "citation": chunk.citation,
                        }
                        for chunk in answer.retrieved
                    ],
                    "verifier_report": answer.verifier_report,
                    "timings": answer.timings,
                }
            )
        args.output.write_text(_format_markdown(results), encoding="utf-8")
        args.json_output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote {args.output}", flush=True)
        print(f"Wrote {args.json_output}", flush=True)


def _pinecone_store(pipeline: MultimodalRAGPipeline):
    from powermind_rag.graph.pinecone_store import PineconeChunkStore, PineconeSettings

    return PineconeChunkStore(PineconeSettings.from_env(), pipeline.embedder)


def _ingest_folder(
    folder: Path,
    doc_type: str,
    section: str,
    context: str | None,
) -> None:
    config = RAGConfig.from_env()
    pipeline = MultimodalRAGPipeline(config)
    pdfs = sorted(folder.glob("*.pdf"))
    if not pdfs:
        raise RuntimeError(f"No PDF files found in {folder}.")
    print(f"Embedding {len(pdfs)} PDF(s) from {folder} into {config.storage_dir}...", flush=True)
    for pdf in pdfs:
        print(f"Ingesting {pdf.name}...", flush=True)
        pipeline.ingest_pdf(
            pdf,
            doc_type,
            section,
            context or pdf.stem.replace("_", " "),
        )
        _print_ingest_report(pipeline.last_ingest_report)
    print(f"Ingestion complete for {len(pdfs)} PDF(s).", flush=True)


def _print_ingest_report(report: dict[str, object]) -> None:
    failures = list(report.get("visual_failures", []) or [])
    print(
        "Ingestion complete. "
        f"text_records={report.get('text_records', 0)} "
        f"visual_pages_succeeded={report.get('visual_pages_succeeded', 0)} "
        f"visual_pages_failed={report.get('visual_pages_failed', 0)}",
        flush=True,
    )
    if not failures:
        return
    print("Pages where both visual models failed:", flush=True)
    for failure in failures:
        page_number = failure.get("page_number", "?")
        error = failure.get("error", "")
        print(f"- page {page_number}: {error}", flush=True)


def _format_markdown(results: list[dict]) -> str:
    lines = ["# Pramana RAG Question Results", ""]
    for item in results:
        lines.extend(
            [
                f"## {item['id']}",
                "",
                f"**Question:** {item['question']}",
                "",
                f"**Answer:** {item['answer']}",
                "",
                f"**Fallback:** {item['is_fallback']}",
                "",
                f"**Citations:** {', '.join(item['citations']) if item['citations'] else 'None'}",
                "",
                f"**Timing:** {_format_timing_summary(item.get('timings', {}))}",
                "",
            ]
        )
    return "\n".join(lines)


def _format_timing_summary(timings: dict[str, float]) -> str:
    total = timings.get("total", 0.0)
    if total <= 0:
        return "Unavailable"
    ordered = [
        ("storage_load", "storage load"),
        ("query_expansion", "query expansion"),
        ("bm25_retrieval", "bm25 retrieval"),
        ("dense_retrieval", "dense retrieval"),
        ("keyword_retrieval", "keyword retrieval"),
        ("text_rrf", "text fusion"),
        ("visual_retrieval", "visual retrieval"),
        ("final_rrf", "final fusion"),
        ("relevance_grading", "relevance grading"),
        ("generation", "generation"),
        ("verification", "verification"),
    ]
    parts = [f"total {total * 1000:.1f} ms"]
    for key, label in ordered:
        value = timings.get(key, 0.0)
        if value <= 0:
            continue
        parts.append(f"{label} {value * 1000:.1f} ms")
    return "; ".join(parts)


if __name__ == "__main__":
    main()

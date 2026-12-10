"""Command line: pramana ingest | ask | eval | graph-diagram."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="pramana", description="Pramana multimodal RAG")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Ingest a PDF or every PDF in a folder.")
    ingest.add_argument("path", type=Path)

    ask = sub.add_parser("ask", help="Answer a question through the LangGraph.")
    ask.add_argument("question")
    ask.add_argument("--document-id")
    ask.add_argument("--show-trace", action="store_true")

    evaluate = sub.add_parser("eval", help="Run the questions in a tests JSON file and save answers.")
    evaluate.add_argument("--questions", type=Path, default=Path("service/tests.json"))
    evaluate.add_argument("--output", type=Path, default=Path("service/outputs/eval_results.json"))

    sub.add_parser("graph-diagram", help="Print the LangGraph structure as Mermaid.")

    args = parser.parse_args()

    if args.command == "graph-diagram":
        from types import SimpleNamespace

        from powermind_rag.graph import build_rag_graph

        print(build_rag_graph(SimpleNamespace(settings=None)).get_graph().draw_mermaid())
        return

    from powermind_rag.service import Pramana

    app = Pramana()
    if args.command == "ingest":
        pdfs = sorted(args.path.glob("*.pdf")) if args.path.is_dir() else [args.path]
        for pdf in pdfs:
            app.ingest(pdf)
    elif args.command == "ask":
        answer = app.ask(args.question, args.document_id)
        print(answer.text)
        if args.show_trace:
            print(f"\ntrace: {' -> '.join(answer.trace)}")
            print(f"citations: {', '.join(c.citation for c in answer.citations) or 'none'}")
            print(f"time: {answer.seconds:.1f}s")
    elif args.command == "eval":
        data = json.loads(args.questions.read_text(encoding="utf-8"))
        questions = data["questions"] if isinstance(data, dict) else data
        results = []
        for question in questions:
            try:
                answer = app.ask(question)
            except Exception as exc:  # one failed question must not lose the rest of the run
                print(f"\nQ: {question}\nERROR: {type(exc).__name__}: {exc}")
                results.append({"question": question, "error": f"{type(exc).__name__}: {exc}"})
                continue
            print(f"\nQ: {question}\nA: {answer.text}\n   trace: {' -> '.join(answer.trace)} ({answer.seconds:.1f}s)")
            results.append(
                {
                    "question": question,
                    "answer": answer.text,
                    "citations": [c.citation for c in answer.citations],
                    "trace": answer.trace,
                    "used_visual_fallback": answer.used_visual_fallback,
                    "seconds": round(answer.seconds, 2),
                }
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()

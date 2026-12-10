"""LLM tasks run on the local Ollama model: CRAG grading, query rewriting, grounded answers."""

from __future__ import annotations

import json
import re

from powermind_rag.ollama_client import OllamaClient
from powermind_rag.schema import RetrievedChunk

NOT_FOUND = "Not found in the document."
FALLBACK_NOT_FOUND = "Fallback: Not found in the document."
SMALL_TALK_REPLY = "Hi! Ask me a question about the indexed documents, and I'll answer with page citations."
CHUNK_CHARS_FOR_GRADING = 900
CHUNK_CHARS_FOR_ANSWER = 1800


class LLMTasks:
    def __init__(self, client: OllamaClient, model: str):
        self.client = client
        self.model = model

    # ---------------------------------------------------------------- CRAG
    def grade(self, query: str, chunks: list[RetrievedChunk]) -> list[float]:
        """One call scores every chunk 0..1 for whether it helps answer the query."""
        if not chunks:
            return []
        # Passages are numbered from 1 and the example shows only the format: with a concrete example
        # ({"0": 0.0, "1": 1.0}) the model copied it, so passage 0 always scored 0.0.
        listing = "\n\n".join(
            f"[{i}] (page {c.page_number}, {c.source}) {c.text[:CHUNK_CHARS_FOR_GRADING]}"
            for i, c in enumerate(chunks, start=1)
        )
        prompt = f"""Grade how useful each numbered passage is for answering the question.
1.0 = contains the answer or a required fact, 0.5 = related but incomplete, 0.0 = unrelated.
A passage that states the requested figure for the requested segment and period is 1.0, even if it is long.
Return JSON only, one entry per passage, keyed by its number:
{{"scores": {{"<passage number>": <score>, ...}}}}

QUESTION: {query}

PASSAGES:
{listing}"""
        raw = self.client.chat(self.model, prompt, json_mode=True, max_tokens=40 + 12 * len(chunks))
        return parse_scores(raw, len(chunks))

    # ------------------------------------------------------------- intent
    def needs_documents(self, query: str) -> bool:
        """False for greetings, thanks and small talk, which must not be answered from a random chunk."""
        prompt = f"""Classify the user's message for a question-answering system over company documents.
"documents": it asks for information, facts, figures, a summary or an explanation, however short.
"chat": a greeting, thanks, farewell or small talk that asks for no information.
Return JSON only: {{"intent": "documents" or "chat"}}

MESSAGE: {query}"""
        raw = self.client.chat(self.model, prompt, json_mode=True, max_tokens=20)
        try:
            return json.loads(raw).get("intent") != "chat"
        except (json.JSONDecodeError, AttributeError):
            return True  # when unsure, search the documents

    # ------------------------------------------------------------- rewrite
    def rewrite(self, query: str, last_query: str, rejected: list[RetrievedChunk]) -> str:
        seen = "\n".join(f"- {c.text[:160]}" for c in rejected[:3]) or "- none"
        prompt = f"""A search over company financial reports found nothing relevant for this question.
Write ONE better search query using words that appear verbatim in annual reports and investor
presentations (metric names, abbreviations like EBITDA/PAT/CAGR, segment names, periods like H1-26 or Q2 FY26).
Do not answer the question. Return only the query on one line.

QUESTION: {query}
LAST QUERY: {last_query}
PASSAGES THAT WERE NOT RELEVANT:
{seen}"""
        line = self.client.chat(self.model, prompt, max_tokens=60).strip().splitlines()
        candidate = line[0].strip().strip('"') if line else ""
        return candidate if 3 <= len(candidate) <= 300 else f"{query} financial highlights table"

    # ------------------------------------------------------------- answer
    def answer(self, query: str, chunks: list[RetrievedChunk], feedback: str = "") -> str:
        context = "\n\n".join(f"{c.citation} {c.text[:CHUNK_CHARS_FOR_ANSWER]}" for c in chunks)
        retry_note = f"\nYour previous answer was rejected because: {feedback}. Fix that.\n" if feedback else ""
        prompt = f"""Answer the question using ONLY the context passages.
- Put the passage label, e.g. {chunks[0].citation if chunks else "[p1:c1]"}, after every fact or number you use.
- Copy numbers, units and periods exactly. Do not calculate unless asked; never use outside knowledge.
- Use a markdown table when comparing several values.
- Be concise: a short table or 1-3 sentences. Give the answer once; no notes or restating.
- If the context does not contain the answer, reply exactly: {NOT_FOUND}
{retry_note}
QUESTION: {query}

CONTEXT:
{context}"""
        return self.client.chat(
            self.model,
            prompt,
            system="You are a precise financial document analyst. Zero tolerance for unsupported claims.",
            max_tokens=700,
        )


def parse_scores(raw: str, count: int) -> list[float]:
    scores = [0.0] * count
    try:
        data = json.loads(raw)
        items = (data.get("scores", data) if isinstance(data, dict) else {}).items()
    except json.JSONDecodeError:
        items = re.findall(r'"?(\d+)"?\s*:\s*([01](?:\.\d+)?)', raw)
    for key, value in items:
        try:
            index, score = int(key), float(value)
        except (TypeError, ValueError):
            continue
        if 1 <= index <= count:  # passages are numbered from 1
            scores[index - 1] = max(0.0, min(1.0, score))
    return scores

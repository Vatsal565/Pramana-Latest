from pathlib import Path

import pytest

from powermind_rag.ocr import GlmOcr
from powermind_rag.ollama_client import OllamaError

TABLE = "| Ratio | Q2 |\n|---|---|\n| Preference Shares | NA |"
LOOP = OllamaError('Ollama /api/chat HTTP 500: {"error":"prediction aborted, token repeat limit reached"}')


class FakeClient:
    def __init__(self, results):
        self.results, self.calls = list(results), []

    def chat(self, model, user, images, max_tokens, context_tokens, temperature, seed):
        self.calls.append((temperature, seed))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def test_greedy_first_then_seeded_sampling_on_repeat_loop():
    client = FakeClient([LOOP, TABLE])
    assert GlmOcr(client).tables(Path("p.png")) == [TABLE]
    assert client.calls == [(0.0, None), (0.4, 7)]


def test_other_errors_are_not_retried():
    client = FakeClient([OllamaError("HTTP 404 model not found")])
    with pytest.raises(OllamaError):
        GlmOcr(client).tables(Path("p.png"))
    assert len(client.calls) == 1


def test_gives_up_after_all_retries_loop():
    client = FakeClient([LOOP, LOOP, LOOP])
    with pytest.raises(OllamaError):
        GlmOcr(client).tables(Path("p.png"))
    assert [t for t, _ in client.calls] == [0.0, 0.4, 0.6]

from pathlib import Path

import pytest

from powermind_rag.vlm import PageVLM, VLMError


class Fake:
    def __init__(self, results):
        self.results, self.calls = list(results), 0

    def generate(self, *args):
        self.calls += 1
        r = self.results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_transient_nvidia_error_retried_before_gemini():
    nvidia, gemini = Fake([RuntimeError("HTTP 503"), "page analysis"]), Fake([])
    assert PageVLM(nvidia, gemini, retry_wait=0).generate("p", [Path("x.png")]) == "page analysis"
    assert nvidia.calls == 2 and gemini.calls == 0


def test_non_transient_error_goes_straight_to_gemini():
    nvidia, gemini = Fake([ValueError("422 content filter")]), Fake(["from gemini"])
    assert PageVLM(nvidia, gemini, retry_wait=0).generate("p", []) == "from gemini"
    assert nvidia.calls == 1


def test_both_failing_reports_both_errors():
    nvidia, gemini = Fake([ValueError("bad request")]), Fake([RuntimeError("HTTP 503 high demand")])
    with pytest.raises(VLMError, match="NVIDIA: bad request .* Gemini: HTTP 503"):
        PageVLM(nvidia, gemini, retry_wait=0).generate("p", [])


def test_final_answer_strips_reasoning():
    from powermind_rag.vlm import final_answer

    raw = "The user wants X.\n1. Look at image 1...\nFINAL ANSWER: 73.97% [p6:image]"
    assert final_answer(raw) == "73.97% [p6:image]"
    assert final_answer("Not found in the document.") == "Not found in the document."

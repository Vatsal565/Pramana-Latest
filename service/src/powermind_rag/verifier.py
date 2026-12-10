"""LettuceDetect: token-level hallucination detection for the final answer.

A ModernBERT classifier (runs locally) marks answer spans that are not
supported by the retrieved context. Citation labels like [p3:c12] are removed
first (the classifier reads them as unsupported text). Only confident spans
reject the answer: on these reports a wrong figure scores ~0.98, while a correct
answer only gets low-confidence noise on units and punctuation (<= 0.8).
"""

from __future__ import annotations

import re
from typing import Any

CITATION_LABEL = re.compile(r"\s*\[p\d+:(?:c\d+|image)\]")


class LettuceVerifier:
    def __init__(self, model_path: str, threshold: float = 0.9):
        from lettucedetect.models.inference import HallucinationDetector

        self.detector = HallucinationDetector(method="transformer", model_path=model_path)
        self.threshold = threshold

    def verify(self, question: str, answer: str, context: list[str]) -> dict[str, Any]:
        claim = CITATION_LABEL.sub("", answer)
        spans = self.detector.predict(context=context, question=question, answer=claim, output_format="spans")
        unsupported = [
            s for s in spans if s.get("confidence", 1.0) >= self.threshold and re.search(r"[A-Za-z0-9]", s["text"])
        ]
        return {"supported": not unsupported, "unsupported_spans": unsupported, "low_confidence_spans": len(spans)}

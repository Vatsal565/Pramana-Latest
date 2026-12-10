from powermind_rag.verifier import LettuceVerifier


class FakeDetector:
    def __init__(self, spans):
        self.spans, self.seen = spans, None

    def predict(self, context, question, answer, output_format):
        self.seen = answer
        return self.spans


def make(spans):
    v = LettuceVerifier.__new__(LettuceVerifier)
    v.detector, v.threshold = FakeDetector(spans), 0.9
    return v


def test_citation_labels_removed_before_detection():
    v = make([])
    v.verify("q", "EBITDA was Rs 7,688 cr [p2:c12], see chart [p5:image].", ["ctx"])
    assert v.detector.seen == "EBITDA was Rs 7,688 cr, see chart."


def test_only_confident_alphanumeric_spans_reject():
    v = make([{"text": " cr.", "confidence": 0.8}, {"text": ",", "confidence": 0.95}])
    assert v.verify("q", "a", ["ctx"])["supported"] is True
    v = make([{"text": " was Rs. 9,999 cr.", "confidence": 0.98}])
    assert v.verify("q", "a", ["ctx"])["supported"] is False

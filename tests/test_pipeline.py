from src.pipeline import ClaimVerificationPipeline
from src.schemas import Claim, ClaimVerdict, Evidence, Label


class FakeRetriever:
    def __init__(self):
        self.queries = []

    def search(self, query, k=5):
        self.queries.append(query)
        return [Evidence("d", f"passage for: {query}")]


class FakeGenerator:
    def answer(self, question):
        return "An answer.", [Evidence("q", "question passage")]


class FakeExtractor:
    def extract(self, answer):
        return [Claim(1, "claim one"), Claim(2, "claim two")]


class FakeVerifier:
    def verify(self, claim, evidence):
        return ClaimVerdict(claim, Label.SUPPORTED, 1.0, evidence)


def build(mode):
    retriever = FakeRetriever()
    pipe = ClaimVerificationPipeline(FakeGenerator(), FakeExtractor(),
                                     FakeVerifier(), retriever, mode=mode)
    return pipe, retriever


def test_per_claim_mode_searches_once_per_claim():
    pipe, retriever = build("per_claim")
    result = pipe.run("question?")
    assert retriever.queries == ["claim one", "claim two"]
    assert len(result.verdicts) == 2


def test_shared_mode_reuses_question_evidence():
    pipe, retriever = build("shared")
    result = pipe.run("question?")
    assert retriever.queries == []
    assert result.verdicts[0].evidence[0].doc_id == "q"

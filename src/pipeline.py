from src.schemas import VerifiedAnswer


class ClaimVerificationPipeline:
    """question -> answer -> claims -> evidence per claim -> verdict per claim.

    mode="per_claim": retrieve evidence separately for every claim (the thesis method).
    mode="shared":    reuse the evidence retrieved for the question (the baseline).
    """

    def __init__(self, generator, extractor, verifier, retriever,
                 k_claim: int = 5, mode: str = "per_claim"):
        if mode not in ("per_claim", "shared"):
            raise ValueError("mode must be 'per_claim' or 'shared'")
        self.generator = generator
        self.extractor = extractor
        self.verifier = verifier
        self.retriever = retriever
        self.k_claim = k_claim
        self.mode = mode

    def run(self, question: str) -> VerifiedAnswer:
        answer, question_evidence = self.generator.answer(question)
        claims = self.extractor.extract(answer)
        verdicts = []
        for claim in claims:
            if self.mode == "per_claim":
                evidence = self.retriever.search(claim.text, self.k_claim)
            else:
                evidence = question_evidence
            verdicts.append(self.verifier.verify(claim, evidence))
        return VerifiedAnswer(question, answer, verdicts)

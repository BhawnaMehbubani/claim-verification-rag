from src.schemas import Label
from src.verify.nli_verifier import contradiction_candidates, decide


def P(e, c, n):
    return {"entailment": e, "contradiction": c, "neutral": n}


def test_supported_when_a_passage_entails():
    label, conf, best = decide(
        [P(0.1, 0.1, 0.8), P(0.9, 0.05, 0.05)], [True, True])
    assert label == Label.SUPPORTED and best == 1 and conf == 0.9


def test_contradicted_when_a_relevant_passage_contradicts():
    label, _, best = decide(
        [P(0.05, 0.9, 0.05), P(0.1, 0.1, 0.8)], [True, True])
    assert label == Label.CONTRADICTED and best == 0


def test_unsupported_when_nothing_is_strong():
    label, _, _ = decide([P(0.2, 0.2, 0.6), P(0.3, 0.1, 0.6)], [True, True])
    assert label == Label.UNSUPPORTED


def test_irrelevant_contradiction_is_ignored():
    # This is the bug we saw: an unrelated passage 'contradicting' the claim.
    label, _, _ = decide([P(0.0, 1.0, 0.0), P(0.0, 0.0, 1.0)], [False, True])
    assert label == Label.UNSUPPORTED


def test_irrelevant_contradiction_cannot_beat_entailment():
    label, _, best = decide(
        [P(1.0, 0.0, 0.0), P(0.0, 1.0, 0.0)], [True, False])
    assert label == Label.SUPPORTED and best == 0


def test_related_contradiction_cannot_beat_entailment():
    # The bug from the Tagore run: a related passage "contradicts" at 0.999
    # while the right passage entails at 0.98.
    label, _, best = decide(
        [P(0.98, 0.0, 0.02), P(0.0, 0.999, 0.001)], [True, True])
    assert label == Label.SUPPORTED and best == 0


def test_only_most_relevant_passages_can_contradict():
    sims = [0.80, 0.75, 0.40, 0.10]
    assert contradiction_candidates(sims, min_relevance=0.25, margin=0.1) == [
        True, True, False, False]

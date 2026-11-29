# Findings log (for the thesis write-up)

1. NLI model alone: unrelated passages produce false "contradictions".
   Fix: relevance gate (embedding similarity >= 0.25).
2. Related-but-different passages still produce false contradictions
   (e.g. "educator" contradicted at 0.999 while d5 entailed it at 0.985).
   Fix: entailment takes priority over contradiction.
3. Contradictions only count from the most relevant passages (margin 0.1).
4. Known remaining failure: "Tagore wrote a famous novel called Gora" is
   true but absent from the corpus; the nearest passage (poems) is read as a
   contradiction. Thresholds not tuned on 5 hand-made claims; tune on dev data.
5. NLI probabilities are saturated (about 0.0 or 1.0): confidence needs
   calibration.
6. Multi-passage claims (Nobel Prize for Gitanjali) are marked unsupported
   because we verify one passage at a time.

from typing import Dict, List, Tuple

import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.schemas import Claim, ClaimVerdict, Evidence, Label


def decide(probs: List[Dict[str, float]], relevant: List[bool],
           threshold: float = 0.5) -> Tuple[Label, float, int]:
    """Turn per-passage NLI probabilities into one label for the claim.

    relevant[i] says whether passage i may vote 'contradicted'.
    Entailment is positive evidence, so it takes priority. NLI models often
    call a passage about a different fact a 'contradiction', so a
    contradiction only counts when no passage entails the claim.
    Returns (label, confidence, index of the deciding passage).
    """
    n = len(probs)
    best_support = max(range(n), key=lambda i: probs[i]["entailment"])
    support = probs[best_support]["entailment"]

    relevant_ids = [i for i in range(n) if relevant[i]]
    if relevant_ids:
        best_contra = max(
            relevant_ids, key=lambda i: probs[i]["contradiction"])
        contra = probs[best_contra]["contradiction"]
    else:
        best_contra, contra = best_support, 0.0

    if support >= threshold:
        return Label.SUPPORTED, support, best_support
    if contra >= threshold:
        return Label.CONTRADICTED, contra, best_contra
    return Label.UNSUPPORTED, 1.0 - max(support, contra), best_support


def contradiction_candidates(sims: List[float], min_relevance: float,
                             margin: float) -> List[bool]:
    """Only the passages closest to the claim may vote 'contradicted'."""
    top = max(sims)
    return [s >= min_relevance and s >= top - margin for s in sims]


class NLIVerifier:
    """Checks a claim against evidence passages with an NLI model."""

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-base",
                 embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 threshold: float = 0.5, min_relevance: float = 0.25,
                 contra_margin: float = 0.1, batch_size: int = 16):
        self.threshold = threshold
        self.min_relevance = min_relevance
        self.contra_margin = contra_margin
        self.batch_size = batch_size
        self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name)
        self.model.to(self.device).eval()
        self.embedder = SentenceTransformer(embed_model)
        # Read the label order from the model itself instead of assuming it.
        self.names = {i: n.lower()
                      for i, n in self.model.config.id2label.items()}
        needed = {"entailment", "contradiction", "neutral"}
        if not needed.issubset(set(self.names.values())):
            raise ValueError(f"Unexpected NLI labels: {self.names}")

    @torch.no_grad()
    def _probs(self, claim_text: str, passages: List[str]) -> List[Dict[str, float]]:
        out: List[Dict[str, float]] = []
        for start in range(0, len(passages), self.batch_size):
            chunk = passages[start:start + self.batch_size]
            enc = self.tokenizer(chunk, [claim_text] * len(chunk), padding=True,
                                 truncation=True, max_length=512,
                                 return_tensors="pt").to(self.device)
            p = torch.softmax(self.model(**enc).logits, dim=-1).cpu()
            for row in p:
                out.append({self.names[i]: float(row[i])
                           for i in range(len(row))})
        return out

    def _relevance(self, claim_text: str, passages: List[str]) -> List[float]:
        emb = self.embedder.encode([claim_text] + passages,
                                   normalize_embeddings=True,
                                   show_progress_bar=False)
        return [float(x) for x in emb[1:] @ emb[0]]

    def verify(self, claim: Claim, evidence: List[Evidence]) -> ClaimVerdict:
        if not evidence:
            return ClaimVerdict(claim, Label.UNSUPPORTED, 0.0, [],
                                "No evidence was retrieved for this claim.")
        texts = [e.text for e in evidence]
        probs = self._probs(claim.text, texts)
        sims = self._relevance(claim.text, texts)
        relevant = contradiction_candidates(
            sims, self.min_relevance, self.contra_margin)
        label, conf, best = decide(probs, relevant, self.threshold)
        p = probs[best]
        rationale = (f"Deciding passage {evidence[best].doc_id}: "
                     f"entail={p['entailment']:.2f} contra={p['contradiction']:.2f} "
                     f"neutral={p['neutral']:.2f} relevance={sims[best]:.2f}")
        ordered = [evidence[best]] + \
            [e for i, e in enumerate(evidence) if i != best]
        return ClaimVerdict(claim, label, conf, ordered, rationale)

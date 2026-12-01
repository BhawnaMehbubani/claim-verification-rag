import argparse
import json

from tqdm import tqdm

from src.data.fever import load_benchmark
from src.retrieval.retriever import build_hybrid
from src.verify.nli_verifier import NLIVerifier


def features(verifier, claim_text, passages):
    texts = [p.text for p in passages]
    if not texts:
        return {"ids": [], "texts": [], "probs": [], "sims": []}
    return {"ids": [p.doc_id for p in passages], "texts": texts,
            "probs": verifier._probs(claim_text, texts),
            "sims": verifier._relevance(claim_text, texts)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation")
    ap.add_argument("--per-label", type=int, default=100)
    ap.add_argument("--distractors", type=int, default=2000)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="results/features_validation.jsonl")
    a = ap.parse_args()

    examples, docs = load_benchmark(
        a.split, a.per_label, a.distractors, a.seed)
    retriever = build_hybrid(docs)
    verifier = NLIVerifier()
    with open(a.out, "w") as f:
        for ex in tqdm(examples):
            found = retriever.search(ex["claim"], a.k)
            row = {"id": ex["id"], "claim": ex["claim"], "true": ex["label"].value,
                   "retrieved": features(verifier, ex["claim"], found),
                   "gold": features(verifier, ex["claim"], ex["gold"])}
            f.write(json.dumps(row) + "\n")
    print("saved", a.out)


if __name__ == "__main__":
    main()

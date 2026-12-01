import argparse
import json

from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tqdm import tqdm

from src.data.fever import load_benchmark
from src.retrieval.retriever import build_hybrid
from src.schemas import Claim, Label
from src.verify.nli_verifier import NLIVerifier

ORDER = [Label.SUPPORTED.value,
         Label.CONTRADICTED.value, Label.UNSUPPORTED.value]


def report(name, y_true, y_pred):
    print(f"\n===== {name} =====")
    print(classification_report(y_true, y_pred,
          labels=ORDER, digits=3, zero_division=0))
    print("Confusion matrix (rows = true, columns = predicted):", ORDER)
    print(confusion_matrix(y_true, y_pred, labels=ORDER))
    print("macro-F1:", round(f1_score(y_true, y_pred, labels=ORDER, average="macro"), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation")
    ap.add_argument("--per-label", type=int, default=100)
    ap.add_argument("--distractors", type=int, default=2000)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    examples, docs = load_benchmark(
        a.split, a.per_label, a.distractors, a.seed)
    print(f"{len(examples)} claims, {len(docs)} passages in the corpus")
    retriever = build_hybrid(docs)
    verifier = NLIVerifier()

    y_true, y_ret, y_orc, rows = [], [], [], []
    hits, checked = 0, 0
    for ex in tqdm(examples):
        claim = Claim(0, ex["claim"])
        found = retriever.search(ex["claim"], a.k)
        ret = verifier.verify(claim, found)
        orc = verifier.verify(claim, ex["gold"])
        y_true.append(ex["label"].value)
        y_ret.append(ret.label.value)
        y_orc.append(orc.label.value)
        if ex["label"] != Label.UNSUPPORTED and ex["gold"]:  # gold exists for these
            checked += 1
            gold_ids = {e.doc_id for e in ex["gold"]}
            hits += any(e.doc_id in gold_ids for e in found)
        rows.append({"id": ex["id"], "claim": ex["claim"], "true": y_true[-1],
                     "pred_retrieved": y_ret[-1], "conf_retrieved": ret.confidence,
                     "pred_oracle": y_orc[-1], "conf_oracle": orc.confidence})

    print(f"\nRetrieval recall@{a.k} (supports/refutes claims): {hits}/{checked} = "
          f"{hits / max(checked, 1):.3f}")
    report("Verifier with RETRIEVED evidence", y_true, y_ret)
    report("Verifier with GOLD evidence (oracle)", y_true, y_orc)

    with open(f"results/eval_{a.split}_n{len(examples)}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()

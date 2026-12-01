import argparse
import json
from collections import Counter

from sklearn.metrics import confusion_matrix, f1_score
from tqdm import tqdm

from src.llm_client import LLMClient
from src.verify.llm_judge import LLMJudge
from src.verify.nli_verifier import contradiction_candidates, decide

LABELS = ["supported", "contradicted", "unsupported"]
TO_LABEL = {"supports": "supported", "refutes": "contradicted",
            "not_enough_info": "unsupported"}


def top_passages(feat, n=3):
    order = sorted(range(len(feat["texts"])),
                   key=lambda i: -feat["sims"][i])[:n]
    return [feat["texts"][i] for i in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="results/features_validation.jsonl")
    ap.add_argument("--cond", default="retrieved",
                    choices=["retrieved", "gold"])
    ap.add_argument("--limit", type=int, default=0,
                    help="max LLM calls (0 = all)")
    a = ap.parse_args()

    rows = [json.loads(line) for line in open(a.file)]
    judge = LLMJudge(LLMClient.from_config())
    y_true, y_nli, y_final, log = [], [], [], []
    calls = 0
    for r in tqdm(rows):
        feat = r[a.cond]
        if feat["probs"]:
            rel = contradiction_candidates(feat["sims"], 0.25, 0.1)
            nli = decide(feat["probs"], rel, 0.5)[0].value
        else:
            nli = "unsupported"
        final, verdict, reason = nli, None, ""
        if nli == "contradicted" and (a.limit == 0 or calls < a.limit):
            calls += 1
            out = judge.judge(r["claim"], top_passages(feat))
            if out:
                verdict, reason = out
                final = TO_LABEL[verdict]
        y_true.append(r["true"])
        y_nli.append(nli)
        y_final.append(final)
        log.append({"id": r["id"], "claim": r["claim"], "true": r["true"],
                    "nli": nli, "final": final, "judge": verdict, "reason": reason})

    print(f"\nLLM calls made: {calls}")
    for name, pred in [("NLI only", y_nli), ("NLI + LLM second opinion", y_final)]:
        f1 = f1_score(y_true, pred, labels=LABELS, average="macro")
        print(f"\n{name}: macro-F1 = {f1:.3f}")
        print(confusion_matrix(y_true, pred, labels=LABELS))
    print("\nOf the claims NLI called contradicted: (true label, final label) counts")
    for (t, f), n in sorted(Counter((l["true"], l["final"]) for l in log
                                    if l["nli"] == "contradicted").items()):
        print(f"  true={t:13s} -> final={f:13s} {n}")
    with open(f"results/judge_{a.cond}.jsonl", "w") as f:
        for l in log:
            f.write(json.dumps(l) + "\n")


if __name__ == "__main__":
    main()

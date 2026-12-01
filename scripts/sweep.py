import argparse
import json
from itertools import product

from sklearn.metrics import f1_score

from src.verify.nli_verifier import contradiction_candidates, decide

LABELS = ["supported", "contradicted", "unsupported"]


def predict(feat, thr, min_rel, margin):
    if not feat["probs"]:
        return "unsupported"
    rel = contradiction_candidates(feat["sims"], min_rel, margin)
    return decide(feat["probs"], rel, thr)[0].value


def evaluate(rows, cond, **kw):
    y = [r["true"] for r in rows]
    p = [predict(r[cond], **kw) for r in rows]
    f1 = f1_score(y, p, labels=LABELS, average="macro")
    nei = [pp for yy, pp in zip(y, p) if yy == "unsupported"]
    return f1, nei.count("unsupported") / max(len(nei), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="results/features_validation.jsonl")
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.file)]

    results = []
    for thr, min_rel, margin in product([0.5, 0.9], [0.25, 0.35, 0.45, 0.55, 0.65],
                                        [0.05, 0.1, 0.2, 1.0]):
        kw = dict(thr=thr, min_rel=min_rel, margin=margin)
        f_ret, r_ret = evaluate(rows, "retrieved", **kw)
        f_or, r_or = evaluate(rows, "gold", **kw)
        results.append((f_ret, f_or, r_ret, r_or, thr, min_rel, margin))

    results.sort(reverse=True)
    print("macroF1(retrieved)  macroF1(gold)  unsup.recall(ret)  unsup.recall(gold)  thr  min_rel  margin")
    for f1r, f1o, rr, ro, thr, mr, mg in results[:10]:
        print(f"{f1r:.3f}               {f1o:.3f}          {rr:.2f}               "
              f"{ro:.2f}                {thr}  {mr}     {mg}")
    print("\nBaseline (thr=0.5, min_rel=0.25, margin=0.1):")
    for res in results:
        if res[4:] == (0.5, 0.25, 0.1):
            print(
                f"  retrieved {res[0]:.3f}, gold {res[1]:.3f}, unsup.recall {res[2]:.2f}/{res[3]:.2f}")


if __name__ == "__main__":
    main()

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS = ["supported", "contradicted", "unsupported"]


def lg(p):
    """Log-odds: spreads out probabilities that are squashed near 0 or 1."""
    p = min(max(p, 1e-6), 1 - 1e-6)
    return float(np.log(p / (1 - p)))


def load(tag):
    feats = {}
    for line in open(f"results/features_{tag}.jsonl"):
        r = json.loads(line)
        feats[r["id"]] = r["retrieved"]
    X, y, raw = [], [], []
    for line in open(f"results/judge_retrieved_{tag}.jsonl"):
        j = json.loads(line)
        f = feats[j["id"]]
        probs = f["probs"] or [
            {"entailment": 0, "contradiction": 0, "neutral": 1}]
        ent = [p["entailment"] for p in probs]
        con = [p["contradiction"] for p in probs]
        neu = [p["neutral"] for p in probs]
        judged = 1 if j["judge"] else 0
        agreed = 1 if judged and j["final"] == j["nli"] else 0
        onehot = [1 if j["final"] == lab else 0 for lab in LABELS]
        X.append(onehot + [lg(max(ent)), lg(max(con)), lg(max(neu)),
                           max(f["sims"] or [0]),
                           sum(e >= 0.5 for e in ent), judged, agreed])
        y.append(1 if j["final"] == j["true"] else 0)
        raw.append({"supported": max(ent), "contradicted": max(con),
                    "unsupported": max(neu)}[j["final"]])
    return np.array(X, float), np.array(y), np.array(raw)


def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf <= hi) if lo == 0 else (
            conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def reliability(conf, correct, name, bins=5):
    print(
        f"\nReliability ({name}): confidence bin -> n, mean confidence, actual accuracy")
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf <= hi) if lo == 0 else (
            conf > lo) & (conf <= hi)
        if m.any():
            print(f"  {lo:.1f}-{hi:.1f}: n={int(m.sum()):3d}  conf={conf[m].mean():.2f}  "
                  f"acc={correct[m].mean():.2f}")


def main():
    Xtr, ytr, rtr = load("validation")
    Xte, yte, rte = load("test")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(Xtr, ytr)
    cal = model.predict_proba(Xte)[:, 1]
    const = np.full(len(yte), ytr.mean())

    print(f"Train (validation): {len(ytr)} claims, accuracy {ytr.mean():.3f}")
    print(f"Test: {len(yte)} claims, accuracy {yte.mean():.3f}")
    print(f"\n{'':22s}{'ECE':>8s}{'Brier':>8s}")
    print(f"{'Raw NLI confidence':22s}{ece(rte, yte):8.3f}{brier_score_loss(yte, rte):8.3f}")
    print(f"{'Calibrated (logreg)':22s}{ece(cal, yte):8.3f}{brier_score_loss(yte, cal):8.3f}")
    print(f"{'Constant (base rate)':22s}{ece(const, yte):8.3f}{brier_score_loss(yte, const):8.3f}")
    print(
        f"AUROC  raw: {roc_auc_score(yte, rte):.3f}   calibrated: {roc_auc_score(yte, cal):.3f}")
    reliability(rte, yte, "raw")
    reliability(cal, yte, "calibrated")


if __name__ == "__main__":
    main()

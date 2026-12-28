import csv
import json

feats = {}
for line in open("results/features_test.jsonl"):
    r = json.loads(line)
    feats[r["id"]] = r["retrieved"]

rows = []
for line in open("results/judge_retrieved_test.jsonl"):
    j = json.loads(line)
    if j["final"] == j["true"]:
        continue
    f = feats[j["id"]]
    order = sorted(range(len(f["texts"])), key=lambda i: -f["sims"][i])[:3]
    rows.append({
        "id": j["id"],
        "claim": j["claim"],
        "dataset_label": j["true"],
        "system_label": j["final"],
        "top3_passages": " || ".join(f["texts"][i] for i in order),
        "judge_reason": j["reason"],
        "your_verdict": "",
    })

with open("results/audit_test.csv", "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
print(len(rows), "wrong claims written to results/audit_test.csv")

import random
import re
from collections import defaultdict
from typing import Dict, List, Tuple

from datasets import load_dataset

from src.schemas import Evidence, Label

LABEL_MAP = {
    "SUPPORTS": Label.SUPPORTED,
    "REFUTES": Label.CONTRADICTED,
    "NOT ENOUGH INFO": Label.UNSUPPORTED,
}

_TOKENS = {"-LRB-": "(", "-RRB-": ")", "-LSB-": "[", "-RSB-": "]",
           "-LCB-": "{", "-RCB-": "}", "-COLON-": ":"}


def _replace_tokens(text: str) -> str:
    for k, v in _TOKENS.items():
        text = text.replace(k, v)
    return text


def clean_title(title: str) -> str:
    return _replace_tokens(title).replace("_", " ").strip()


def clean_text(text: str) -> str:
    text = _replace_tokens(text).replace("``", '"').replace("''", '"')
    # no space before ) . , etc.
    text = re.sub(r"\s+([.,;:!?)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)         # no space after ( [
    return re.sub(r"\s+", " ", text).strip()


def row_to_passages(evidence, with_title: bool = True) -> List[Tuple[str, str]]:
    """Turn one claim's evidence into (doc_id, text) pairs."""
    out = []
    for item in evidence or []:
        if len(item) < 3 or not item[2]:
            continue
        title, sent_id, text = item[0], item[1], item[2]
        body = clean_text(text)
        if with_title:
            body = f"{clean_title(title)}: {body}"
        out.append((f"{title}#{sent_id}", body))
    return out


def load_benchmark(split: str = "validation", per_label: int = 100,
                   n_distractor_claims: int = 2000, seed: int = 13,
                   with_title: bool = True):
    """Returns (examples, docs).

    examples: list of dicts with id, claim, label (Label), gold (list of Evidence).
    docs: {doc_id: text}, the searchable corpus (gold evidence + distractors).
    """
    ds = load_dataset("copenlu/fever_gold_evidence", split=split)
    labels = ds["label"]
    rng = random.Random(seed)

    by_label = defaultdict(list)
    for i, lab in enumerate(labels):
        if lab in LABEL_MAP:
            by_label[lab].append(i)

    chosen = []
    for lab in sorted(by_label):
        chosen += rng.sample(by_label[lab], min(per_label, len(by_label[lab])))
    rng.shuffle(chosen)

    docs: Dict[str, str] = {}
    examples = []
    for i in chosen:
        row = ds[i]
        passages = row_to_passages(row["evidence"], with_title)
        docs.update(passages)
        examples.append({
            "id": row["id"],
            "claim": row["claim"],
            "label": LABEL_MAP[row["label"]],
            "gold": [Evidence(d, t) for d, t in passages],
        })

    chosen_set = set(chosen)
    pool = [i for i in range(len(ds)) if i not in chosen_set]
    for i in rng.sample(pool, min(n_distractor_claims, len(pool))):
        docs.update(row_to_passages(ds[i]["evidence"], with_title))
    return examples, docs

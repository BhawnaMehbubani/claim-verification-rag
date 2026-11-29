import json
import re
from typing import List, Tuple

from src.schemas import Claim

SYSTEM_PROMPT = """You split an answer into atomic factual claims.

Rules:
- Each claim states exactly ONE fact that can be checked against a source.
- Each claim must make sense on its own: replace pronouns (he, she, it, they, this) with the actual name.
- Use the answer's own wording where possible. Do not add facts that are not in the answer.
- Skip opinions, greetings, hedges, and questions.
- For each claim, copy the sentence of the answer it came from.

Return ONLY valid JSON in this exact shape, with no other text:
{"claims": [{"text": "<claim>", "source_sentence": "<original sentence>"}]}"""

RETRY_SUFFIX = "\n\nIMPORTANT: Your last reply was not valid JSON. Return ONLY the JSON object."


def parse_claims(raw: str) -> List[Tuple[str, str]]:
    """Pull (claim, source_sentence) pairs out of the model's reply."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in reply")
    data = json.loads(text[start:end + 1])
    pairs, seen = [], set()
    for item in data["claims"]:
        claim = str(item.get("text", "")).strip()
        source = str(item.get("source_sentence", "")).strip()
        if claim and claim.lower() not in seen:
            seen.add(claim.lower())
            pairs.append((claim, source))
    return pairs


class ClaimExtractor:
    """Breaks an answer into atomic claims using an LLM."""

    def __init__(self, llm):
        self.llm = llm

    def extract(self, answer: str) -> List[Claim]:
        prompt = f"Answer:\n{answer}"
        try:
            pairs = parse_claims(self.llm.generate(
                prompt, system=SYSTEM_PROMPT))
        except (ValueError, KeyError, json.JSONDecodeError):
            # Retry once with a different prompt, so the cache cannot return
            # the same broken reply.
            pairs = parse_claims(
                self.llm.generate(prompt + RETRY_SUFFIX, system=SYSTEM_PROMPT))
        return [Claim(i, text, source) for i, (text, source) in enumerate(pairs, start=1)]

import json
import re
from typing import List, Optional, Tuple

SYSTEM_PROMPT = """You are a careful fact-checking assistant. You get a CLAIM and EVIDENCE passages. Decide using ONLY the evidence.

- Answer "refutes" ONLY if the evidence states, or logically implies, that the claim is false.
- Answer "supports" ONLY if the evidence states, or logically implies, that the claim is true.
- If the evidence is about a different subject, or describes a different fact that does not rule the claim out (for example, a person being an actor does not rule out also being a director), answer "not_enough_info".

Return ONLY JSON: {"verdict": "supports" | "refutes" | "not_enough_info", "reason": "<one sentence>"}"""

VALID = {"supports", "refutes", "not_enough_info"}


def parse_verdict(raw: Optional[str]) -> Optional[Tuple[str, str]]:
    """Returns (verdict, reason), or None if the reply cannot be understood."""
    match = re.search(r"\{.*\}", raw or "", flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    verdict = str(data.get("verdict", "")).strip().lower().replace(" ", "_")
    if verdict not in VALID:
        return None
    return verdict, str(data.get("reason", "")).strip()


class LLMJudge:
    """Asks an LLM whether evidence supports, refutes, or does not settle a claim."""

    def __init__(self, llm):
        self.llm = llm

    def judge(self, claim: str, passages: List[str]) -> Optional[Tuple[str, str]]:
        evidence = "\n".join(f"[{i}] {p}" for i,
                             p in enumerate(passages, start=1))
        prompt = f"CLAIM: {claim}\n\nEVIDENCE:\n{evidence}"
        return parse_verdict(self.llm.generate(prompt, system=SYSTEM_PROMPT))

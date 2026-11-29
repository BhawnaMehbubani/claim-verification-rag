from dataclasses import dataclass, field
from enum import Enum
from typing import List


class Label(str, Enum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNSUPPORTED = "unsupported"


@dataclass
class Evidence:
    doc_id: str
    text: str
    score: float = 0.0


@dataclass
class Claim:
    claim_id: int
    text: str
    source_sentence: str = ""


@dataclass
class ClaimVerdict:
    claim: Claim
    label: Label
    confidence: float
    evidence: List[Evidence] = field(default_factory=list)
    rationale: str = ""


@dataclass
class VerifiedAnswer:
    question: str
    answer: str
    verdicts: List[ClaimVerdict] = field(default_factory=list)
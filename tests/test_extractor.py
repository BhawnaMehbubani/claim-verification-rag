import json

from src.claims.extractor import ClaimExtractor, parse_claims


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def generate(self, prompt, system=None):
        self.calls += 1
        return self.replies.pop(0)


GOOD = json.dumps({"claims": [
    {"text": "Tagore was born in Kolkata.",
        "source_sentence": "He was born in Kolkata."},
    {"text": "Tagore won the Nobel Prize in 1913.",
        "source_sentence": "He won in 1913."},
]})


def test_parses_plain_json():
    assert len(parse_claims(GOOD)) == 2


def test_parses_json_inside_code_fence():
    assert len(parse_claims("```json\n" + GOOD + "\n```")) == 2


def test_drops_duplicates_and_empty_claims():
    raw = json.dumps({"claims": [
        {"text": "A is B.", "source_sentence": "x"},
        {"text": "a is b.", "source_sentence": "x"},
        {"text": "", "source_sentence": "x"},
    ]})
    assert len(parse_claims(raw)) == 1


def test_retries_once_after_bad_json():
    llm = FakeLLM(["not json at all", GOOD])
    claims = ClaimExtractor(llm).extract("Some answer.")
    assert llm.calls == 2 and [c.claim_id for c in claims] == [1, 2]

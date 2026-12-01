from src.verify.llm_judge import LLMJudge, parse_verdict


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def generate(self, prompt, system=None):
        return self.reply


def test_parses_plain_json():
    assert parse_verdict(
        '{"verdict": "refutes", "reason": "x"}') == ("refutes", "x")


def test_parses_json_inside_a_code_fence():
    raw = '```json\n{"verdict": "not_enough_info", "reason": "y"}\n```'
    assert parse_verdict(raw)[0] == "not_enough_info"


def test_rejects_unknown_verdicts_and_empty_replies():
    assert parse_verdict('{"verdict": "maybe"}') is None
    assert parse_verdict(None) is None
    assert parse_verdict("no json here") is None


def test_judge_returns_the_parsed_verdict():
    judge = LLMJudge(FakeLLM('{"verdict": "supports", "reason": "z"}'))
    assert judge.judge("claim", ["passage"]) == ("supports", "z")

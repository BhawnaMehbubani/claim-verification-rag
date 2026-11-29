from src.llm_client import LLMClient


def test_cache_avoids_second_call(tmp_path):
    client = LLMClient("groq", "fake-model", cache_dir=str(tmp_path))
    calls = []

    def fake_call(messages):
        calls.append(1)
        return "hello"

    client._call = fake_call
    assert client.generate("hi") == "hello"
    assert client.generate("hi") == "hello"
    assert len(calls) == 1  # second answer came from the cache
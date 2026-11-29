import hashlib
import json
import os
import time
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv

load_dotenv()


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


class LLMClient:
    """Calls an LLM and caches every response on disk."""

    def __init__(self, backend: str, model: str, temperature: float = 0.0,
                 max_tokens: int = 1024, cache_dir: str = ".cache/llm",
                 max_retries: int = 5):
        self.backend = backend
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = None  # created only when a real call is needed

    @classmethod
    def from_config(cls, path: str = "configs/config.yaml") -> "LLMClient":
        return cls(**load_config(path)["llm"])

    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        key = self._cache_key(messages)
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text())["response"]

        response = self._call_with_retry(messages)
        cache_file.write_text(json.dumps(
            {"model": self.model, "messages": messages, "response": response},
            ensure_ascii=False, indent=2))
        return response

    def _cache_key(self, messages) -> str:
        payload = json.dumps(
            {"model": self.model, "messages": messages,
             "temperature": self.temperature, "max_tokens": self.max_tokens},
            sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _call_with_retry(self, messages) -> str:
        for attempt in range(self.max_retries):
            try:
                return self._call(messages)
            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise
                wait = 2 ** attempt
                print(f"LLM call failed ({e}); retrying in {wait}s")
                time.sleep(wait)

    def _call(self, messages) -> str:
        if self.backend == "groq":
            if self._client is None:
                from groq import Groq
                self._client = Groq(api_key=os.environ["GROQ_API_KEY"])
            result = self._client.chat.completions.create(
                model=self.model, messages=messages,
                temperature=self.temperature, max_tokens=self.max_tokens)
            return result.choices[0].message.content
        raise ValueError(f"Unknown backend: {self.backend}")
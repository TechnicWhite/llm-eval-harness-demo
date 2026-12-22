"""Model providers. The default is an offline stub that replays recorded responses."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Protocol


class ProviderUnavailable(RuntimeError):
    """Raised when an optional provider cannot be used in this environment."""


class MissingFixture(KeyError):
    """Raised when the stub has no recorded response for a key."""


class Provider(Protocol):
    name: str

    def generate(self, prompt: str, *, key: str, attempt: int = 0, system: str = "") -> str:
        """Return the model text. `key` identifies the case (or grader call) for replay.

        `system` holds the instructions the application gives the model. The stub ignores it.
        """


class StubProvider:
    """Replays recorded responses. Attempt N uses response N modulo the recorded list."""

    name = "stub"

    def __init__(self, fixtures: dict[str, list[str]]):
        self.fixtures = fixtures

    @classmethod
    def from_file(cls, path: Path) -> "StubProvider":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def generate(self, prompt: str, *, key: str, attempt: int = 0, system: str = "") -> str:
        responses = self.fixtures.get(key)
        if not responses:
            raise MissingFixture(f"no recorded response for '{key}'")
        return responses[attempt % len(responses)]


def _post_json(url: str, payload: dict, headers: dict[str, str], timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return json.loads(response.read().decode("utf-8"))


class OllamaProvider:
    """Local Ollama server. Only constructed when the daemon answers on localhost."""

    name = "ollama"

    def __init__(self, model: str | None = None, host: str | None = None, timeout: float = 120.0):
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self.model = model or os.environ.get("OLLAMA_MODEL") or "llama3.2"
        self.timeout = timeout

    @classmethod
    def available(cls, host: str | None = None) -> bool:
        base = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        try:
            with urllib.request.urlopen(base + "/api/tags", timeout=1.5):  # noqa: S310
                return True
        except (urllib.error.URLError, OSError):
            return False

    def generate(self, prompt: str, *, key: str, attempt: int = 0, system: str = "") -> str:
        payload = {"model": self.model, "prompt": prompt, "stream": False}
        if system:
            payload["system"] = system
        body = _post_json(self.host + "/api/generate", payload, {}, self.timeout)
        return body["response"]


class AnthropicProvider:
    """Anthropic Messages API. The key is read from ANTHROPIC_API_KEY only, never from code."""

    name = "anthropic"
    DEFAULT_MODEL = "claude-sonnet-5-5"
    URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str | None = None, max_tokens: int = 1024, timeout: float = 60.0):
        self._key = os.environ.get("ANTHROPIC_API_KEY")
        if not self._key:
            raise ProviderUnavailable("ANTHROPIC_API_KEY is not set")
        self.model = model or os.environ.get("ANTHROPIC_MODEL") or self.DEFAULT_MODEL
        self.max_tokens = max_tokens
        self.timeout = timeout

    @staticmethod
    def available() -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))

    def generate(self, prompt: str, *, key: str, attempt: int = 0, system: str = "") -> str:
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            payload["system"] = system
        body = _post_json(
            self.URL,
            payload,
            {"x-api-key": self._key or "", "anthropic-version": "2023-06-01"},
            self.timeout,
        )
        return "".join(block.get("text", "") for block in body.get("content", []))


class RecordingProvider:
    """Wraps a provider and keeps every response by key, in call order, for writing a fixtures file."""

    def __init__(self, inner: Provider):
        self.inner = inner
        self.name = inner.name
        self.recorded: dict[str, list[str]] = {}

    def generate(self, prompt: str, *, key: str, attempt: int = 0, system: str = "") -> str:
        text = self.inner.generate(prompt, key=key, attempt=attempt, system=system)
        self.recorded.setdefault(key, []).append(text)
        return text


def make_provider(name: str, fixtures: Path | None = None, model: str | None = None) -> Provider:
    """Build a provider by name. Unknown or unavailable providers raise ProviderUnavailable.

    `model` overrides the live model name; the stub replays fixtures and ignores it.
    """
    if name == "stub":
        if fixtures is None:
            raise ProviderUnavailable("the stub provider needs a fixtures file")
        return StubProvider.from_file(fixtures)
    if name == "ollama":
        if not OllamaProvider.available():
            raise ProviderUnavailable("no Ollama server answered on localhost")
        return OllamaProvider(model=model)
    if name == "anthropic":
        return AnthropicProvider(model=model)
    raise ProviderUnavailable(f"unknown provider '{name}'")

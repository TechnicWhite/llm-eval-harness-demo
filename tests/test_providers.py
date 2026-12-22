"""Adapter tests use a fake opener. Nothing here touches the network."""
import io
import json
import urllib.error

import pytest

from llm_eval import providers
from llm_eval.providers import AnthropicProvider, OllamaProvider, ProviderUnavailable, make_provider
from llm_eval.runner import run_case


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_urlopen(captured, body):
    def opener(request, timeout=None):
        captured["url"] = request.full_url
        captured["headers"] = {k.lower(): v for k, v in request.header_items()}
        captured["body"] = json.loads(request.data.decode("utf-8")) if request.data else None
        return FakeResponse(json.dumps(body).encode("utf-8"))

    return opener


def test_anthropic_requires_env_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert not AnthropicProvider.available()
    with pytest.raises(ProviderUnavailable):
        AnthropicProvider()


def test_anthropic_request_shape_and_default_model(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    captured = {}
    monkeypatch.setattr(providers.urllib.request, "urlopen",
                        fake_urlopen(captured, {"content": [{"type": "text", "text": "hi"}, {"type": "text", "text": " there"}]}))
    provider = AnthropicProvider()
    assert provider.generate("hello", key="k") == "hi there"
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == "test-key-not-real"
    assert captured["body"]["model"] == "claude-sonnet-5-5"
    assert captured["body"]["messages"] == [{"role": "user", "content": "hello"}]


def test_ollama_request_shape(monkeypatch):
    captured = {}
    monkeypatch.setattr(providers.urllib.request, "urlopen", fake_urlopen(captured, {"response": "pong"}))
    provider = OllamaProvider(model="tiny")
    assert provider.generate("ping", key="k") == "pong"
    assert captured["url"].endswith("/api/generate")
    assert captured["body"] == {"model": "tiny", "prompt": "ping", "stream": False}


def test_suite_system_prompt_reaches_both_live_providers(monkeypatch, all_cases):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    case = next(c for c in all_cases if c.id == "refund_window")
    body = {"content": [{"type": "text", "text": "30 days"}], "response": "30 days"}  # answers either provider
    for provider in (AnthropicProvider(), OllamaProvider(model="tiny")):
        captured = {}
        monkeypatch.setattr(providers.urllib.request, "urlopen", fake_urlopen(captured, body))
        assert run_case(case, provider).passed
        assert "within 30 days" in captured["body"]["system"]


def test_ollama_unavailable_when_daemon_absent(monkeypatch):
    def refuse(*a, **k):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(providers.urllib.request, "urlopen", refuse)
    assert not OllamaProvider.available()
    with pytest.raises(ProviderUnavailable):
        make_provider("ollama")


def test_unknown_provider_and_stub_needs_fixtures():
    with pytest.raises(ProviderUnavailable):
        make_provider("nope")
    with pytest.raises(ProviderUnavailable):
        make_provider("stub")


def test_no_hardcoded_key_in_source():
    from pathlib import Path

    for path in (Path(providers.__file__).parent).glob("*.py"):
        assert "sk-ant-" not in path.read_text(encoding="utf-8"), path

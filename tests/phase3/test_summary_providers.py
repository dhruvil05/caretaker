"""
tests/phase3/test_summary_providers.py
0.7: summaries by Anthropic or any OpenAI-compatible API (OpenAI, OpenRouter,
Ollama, LM Studio, …). Older configs keep working; anything incomplete or
failing falls back to the on-device summariser; privacy labels say where text goes.
"""

import httpx
import pytest

from caretaker.compression import compressor as C
from caretaker.privacy import data_flow

KEY = "sk-ant-" + "api03-" + "Zz9Yy8Xx7Ww6Vv5Uu4Tt3Ss2Rr1Qq0Pp9"
TEXT = "I am building Orbit, a budgeting app for students. It uses FastAPI and Postgres."


@pytest.mark.parametrize("config, provider, ready, on_device", [
    ({}, "local", False, True),
    ({"compression_model": "local", "anthropic_api_key": KEY}, "local", False, True),
    ({"compression_model": C.HAIKU}, "anthropic", False, True),                     # no key yet
    ({"compression_model": C.HAIKU, "anthropic_api_key": KEY}, "anthropic", True, False),
    ({"compression_provider": "anthropic", "compression_model": "local", "anthropic_api_key": KEY}, "anthropic", True, False),
    ({"compression_provider": "openai", "compression_base_url": "https://api.openai.com/v1"}, "openai", False, True),
    ({"compression_provider": "openai", "compression_model": "gpt-4o-mini",
      "compression_base_url": "http://example.com/v1"}, "openai", False, True),     # plain http off this computer
    ({"compression_provider": "openai", "compression_model": "llama3.2",
      "compression_base_url": "http://localhost:11434/v1/"}, "openai", True, True),  # Ollama: on device
    ({"compression_provider": "openai", "compression_model": "gpt-4o-mini",
      "compression_base_url": "https://api.openai.com/v1"}, "openai", True, False),
])
def test_where_summaries_are_made(config, provider, ready, on_device):
    s = C.summary_settings(config)
    assert (s["provider"], s["ready"], s["on_device"]) == (provider, ready, on_device)
    flow = data_flow(config)
    assert flow["compression_on_device"] is on_device
    assert flow["compression_sent_to"] == (None if on_device else s["sent_to"])


def test_old_haiku_config_still_uses_haiku():
    s = C.summary_settings({"compression_model": C.HAIKU, "anthropic_api_key": KEY})
    assert s["model"] == C.HAIKU and s["sent_to"] == "Anthropic"
    assert C.summary_settings({"compression_provider": "anthropic", "anthropic_api_key": KEY})["model"] == C.HAIKU


def _openai_config(**extra):
    return {"compression_provider": "openai", "compression_model": "gpt-4o-mini",
            "compression_base_url": "https://api.example.com/v1/", **extra}


def test_openai_compatible_call(monkeypatch):
    seen = {}

    def fake_post(url, json, headers, timeout):
        seen.update(url=url, body=json, headers=headers, timeout=timeout)
        content = '<think>hmm</think>\n```json\n{"short": "Building Orbit, a student budgeting app.", ' \
                  '"keywords": ["orbit", "budgeting", "fastapi", "postgres"]}\n```'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    short, keywords = C.Compressor(_openai_config(compression_api_key="key-123456")).compress(TEXT, "project")
    assert short == "Building Orbit, a student budgeting app." and keywords[0] == "orbit"
    assert seen["url"] == "https://api.example.com/v1/chat/completions"
    assert seen["headers"] == {"Authorization": "Bearer key-123456"} and seen["timeout"] == C.API_TIMEOUT
    assert seen["body"]["model"] == "gpt-4o-mini" and "max_tokens" not in seen["body"]
    assert TEXT in seen["body"]["messages"][1]["content"]


def test_local_server_needs_no_key(monkeypatch):
    seen = {}

    def fake_post(url, json, headers, timeout):
        seen["headers"] = headers
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"short": "Orbit app", "keywords": ["a","b","c"]}'}}]},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    C.Compressor(_openai_config(compression_base_url="http://127.0.0.1:1234/v1")).compress(TEXT, "project")
    assert seen["headers"] == {}


@pytest.mark.parametrize("response", [
    httpx.Response(500, text="boom"),
    httpx.Response(200, json={"choices": [{"message": {"content": "Sure! Here is a summary."}}]}),
    httpx.Response(200, json={"unexpected": True}),
])
def test_failures_fall_back_to_local(monkeypatch, response):
    response.request = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    monkeypatch.setattr(httpx, "post", lambda *a, **k: response)
    assert C.Compressor(_openai_config()).compress(TEXT, "project") == C.compress_local(TEXT, "project")


def test_unreachable_server_falls_back_to_local(monkeypatch):
    def refuse(*a, **k):
        raise httpx.ConnectError("refused")
    monkeypatch.setattr(httpx, "post", refuse)
    assert C.Compressor(_openai_config())._parse_response("{}", TEXT, "project") == C.compress_local(TEXT, "project")
    assert C.Compressor(_openai_config()).compress(TEXT, "project") == C.compress_local(TEXT, "project")

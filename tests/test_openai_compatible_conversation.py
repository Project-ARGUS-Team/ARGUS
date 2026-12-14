"""Tests for the OpenAI-compatible hosted conversation provider."""

import json
from unittest.mock import patch

import pytest

from argus.llm.providers.openai_compatible import (
    OpenAICompatibleConversationProvider,
)
from argus.simulation.scenario import create_interaction_scenario


class FakeResponse:
    status = 200

    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def _agents():
    scenario = create_interaction_scenario()
    return list(scenario.simulation.agents.values())[:2]


def _provider(monkeypatch):
    monkeypatch.setenv("ARGUS_LLM_API_KEY", "test-secret")
    monkeypatch.setenv("ARGUS_LLM_API_MODEL", "test-model")
    return OpenAICompatibleConversationProvider()


def test_cloud_provider_requires_key_and_model(monkeypatch) -> None:
    monkeypatch.delenv("ARGUS_LLM_API_KEY", raising=False)
    monkeypatch.delenv("ARGUS_LLM_API_MODEL", raising=False)
    speaker, listener = _agents()
    provider = OpenAICompatibleConversationProvider()

    with pytest.raises(RuntimeError, match="ARGUS_LLM_API_KEY"):
        provider.generate(speaker, listener)


def test_cloud_provider_sends_chat_completion_and_parses_result(monkeypatch) -> None:
    speaker, listener = _agents()
    provider = _provider(monkeypatch)
    summary = "Maya invited Arun to visit the new market this weekend."
    response = FakeResponse({
        "choices": [{
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": json.dumps({
                    "topic": "Weekend plans",
                    "summary": summary,
                }),
                "reasoning_content": "Private reasoning field",
            },
        }],
        "usage": {
            "prompt_tokens": 110,
            "completion_tokens": 22,
        },
    })

    with patch(
        "argus.llm.providers.openai_compatible.request.urlopen",
        return_value=response,
    ) as urlopen:
        result = provider.generate(speaker, listener)

    assert result.summary == summary
    assert provider.call_count == 1
    assert provider.last_debug["provider"] == "cloud_api"
    assert provider.last_debug["http_status"] == 200
    assert provider.last_debug["finish_reason"] == "stop"
    assert provider.last_debug["content_type"] == "str"
    assert provider.last_debug["content_chars"] > 0
    assert provider.last_debug["reasoning_fields_present"] is True
    assert provider.last_debug["prompt_tokens"] == 110
    assert provider.last_debug["generation_tokens"] == 22
    assert "test-secret" not in repr(provider.last_debug)
    assert "Private reasoning field" not in repr(provider.last_debug)

    req = urlopen.call_args.args[0]
    assert req.full_url == "https://api.openai.com/v1/chat/completions"
    assert req.get_header("Authorization") == "Bearer test-secret"
    payload = json.loads(req.data)
    assert payload["model"] == "test-model"
    assert payload["max_completion_tokens"] == 128
    assert payload["response_format"] == {"type": "json_object"}


def test_cloud_provider_reports_empty_content_without_json_decode_error(monkeypatch) -> None:
    speaker, listener = _agents()
    provider = _provider(monkeypatch)
    response = FakeResponse({
        "choices": [{
            "finish_reason": "length",
            "message": {"role": "assistant", "content": ""},
        }],
    })

    with patch(
        "argus.llm.providers.openai_compatible.request.urlopen",
        return_value=response,
    ):
        with pytest.raises(ValueError, match="empty or non-string message.content"):
            provider.generate(speaker, listener)

    assert provider.last_debug["http_status"] == 200
    assert provider.last_debug["finish_reason"] == "length"
    assert provider.last_debug["content_chars"] == 0
    assert provider.last_debug["validation"] == "empty_or_non_string_content"


def test_cloud_provider_reports_invalid_json_metadata_without_content(monkeypatch) -> None:
    speaker, listener = _agents()
    provider = _provider(monkeypatch)
    response = FakeResponse({
        "choices": [{
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "not-json"},
        }],
    })

    with patch(
        "argus.llm.providers.openai_compatible.request.urlopen",
        return_value=response,
    ):
        with pytest.raises(ValueError, match="was not valid JSON"):
            provider.generate(speaker, listener)

    assert provider.last_debug["validation"] == "invalid_json_content"
    assert provider.last_debug["content_chars"] == len("not-json")
    assert "not-json" not in repr(provider.last_debug)


def test_cloud_provider_supports_custom_openai_compatible_endpoint(monkeypatch) -> None:
    monkeypatch.setenv("ARGUS_LLM_API_KEY", "test-secret")
    monkeypatch.setenv("ARGUS_LLM_API_MODEL", "hosted-model")
    provider = OpenAICompatibleConversationProvider(
        base_url="https://example.invalid/v1/"
    )

    assert provider.base_url == "https://example.invalid/v1"

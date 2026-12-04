"""Focused tests for the local Ollama conversation provider."""

import json
from unittest.mock import patch

import pytest

from argus.llm.conversation_llm import OllamaConversationProvider
from argus.simulation.scenario import create_interaction_scenario


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def test_compact_history_is_bounded() -> None:
    history = tuple(f"memory {index} " + ("x" * 200) for index in range(10))

    compacted = OllamaConversationProvider._compact_history(history)

    assert len(compacted) <= 4
    assert sum(len(item) for item in compacted) <= 480
    assert compacted[-1].startswith("memory 9")


def test_generate_uses_one_request_and_records_ollama_metrics() -> None:
    scenario = create_interaction_scenario()
    speaker, listener = list(scenario.simulation.agents.values())[:2]
    summary = "Maya invited Arun to a community picnic next Saturday."
    response = FakeResponse({
        "response": json.dumps({"topic": "Community plans", "summary": summary}),
        "prompt_eval_count": 120,
        "eval_count": 18,
        "eval_duration": 1_500_000_000,
        "load_duration": 250_000_000,
    })
    provider = OllamaConversationProvider()

    with patch(
        "argus.llm.conversation_llm.request.urlopen",
        return_value=response,
    ) as urlopen:
        with pytest.raises(ValueError, match="duplicate exchange"):
            provider.generate(
                speaker,
                listener,
                recent_topics=(summary,),
            )

    assert urlopen.call_count == 1
    assert provider.call_count == 1
    assert provider.last_debug["duplicate"] is True
    assert provider.last_debug["validation"] == "duplicate_rejected"
    assert provider.last_debug["tokens_per_second"] == 12.0
    assert provider.last_debug["load_seconds"] == 0.25
    assert "prompt" not in provider.last_debug

    request_object = urlopen.call_args.args[0]
    request_payload = json.loads(request_object.data)
    assert request_payload["options"]["num_ctx"] == 2048
    assert request_payload["options"]["num_predict"] == 64
    assert request_payload["stream"] is False

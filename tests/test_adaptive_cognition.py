"""Tests for structured routine cognition and adaptive scheduling."""

import json
from unittest.mock import patch

from argus.llm.routine_cognition import (
    OllamaRoutineCognitionProvider,
    _to_delta,
)
from argus.scheduling.adaptive import AdaptiveScheduler
from argus.simulation.agent import Action, ActionType, Vector2
from argus.simulation.context import StateDelta
from argus.simulation.scenario import create_interaction_scenario


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class CountingGateway:
    def __init__(self):
        self.call_count = 0

    def request_cognitive_update(self, context):
        self.call_count += 1
        return StateDelta(action=Action(action_type=ActionType.WAIT))


def test_routine_provider_parses_structured_move():
    simulation = create_interaction_scenario().simulation
    agent = next(iter(simulation.agents.values()))
    context = simulation.build_agent_context(agent.agent_id)

    delta = _to_delta(
        {"action": "move", "target_x": 12, "target_y": 18, "activity": "work"},
        context,
    )

    assert delta.action.action_type == ActionType.MOVE
    assert delta.action.target_position == Vector2(12.0, 18.0)


def test_interaction_target_must_be_nearby():
    simulation = create_interaction_scenario().simulation
    agent = next(iter(simulation.agents.values()))
    context = simulation.build_agent_context(agent.agent_id)

    delta = _to_delta(
        {"action": "interact", "target_agent_id": "not-nearby"},
        context,
    )

    assert delta.action.action_type == ActionType.WAIT
    assert delta.action.target_agent_id is None


def test_ollama_routine_provider_uses_bounded_json_generation():
    simulation = create_interaction_scenario().simulation
    agent = next(iter(simulation.agents.values()))
    context = simulation.build_agent_context(agent.agent_id)
    response = FakeResponse({
        "response": json.dumps({"action": "wait", "activity": "home"}),
        "prompt_eval_count": 100,
        "eval_count": 12,
    })
    provider = OllamaRoutineCognitionProvider()

    with patch(
        "argus.llm.routine_cognition.request.urlopen",
        return_value=response,
    ) as urlopen:
        delta = provider.request_cognitive_update(context)

    payload = json.loads(urlopen.call_args.args[0].data)
    assert payload["options"]["num_ctx"] == 2048
    assert payload["options"]["num_predict"] == 96
    assert delta.action.action_type == ActionType.WAIT
    assert provider.call_count == 1


def test_adaptive_scheduler_updates_initially_then_defers():
    simulation = create_interaction_scenario().simulation
    gateway = CountingGateway()
    scheduler = AdaptiveScheduler(
        simulation,
        gateway,
        relevance_threshold=1.0,
        max_update_interval=24,
        min_update_interval=3,
        max_updates_per_tick=len(simulation.agents),
    )

    try:
        first_updates = scheduler.step()
        assert first_updates == 0
        assert simulation.current_tick == 1
        pending = list(scheduler._pending.values())
        assert len(pending) == len(simulation.agents)
        for request in pending:
            request.future.result(timeout=2)

        applied_updates = scheduler.step()
        assert applied_updates == len(simulation.agents)
        assert gateway.call_count == len(simulation.agents)
        assert scheduler.total_cognitive_updates == len(simulation.agents)
        assert scheduler.pending_count == 0
        assert scheduler.total_deferred == len(simulation.agents)
    finally:
        scheduler.close()

"""Tests for asynchronous adaptive cognition."""
from concurrent.futures import TimeoutError
from threading import Event

from argus.scheduling.adaptive import AdaptiveScheduler
from argus.simulation.agent import Action, ActionType, Goal
from argus.simulation.context import StateDelta
from argus.simulation.scenario import create_interaction_scenario


class BlockingGateway:
    def __init__(self):
        self.started = Event()
        self.release = Event()
        self.call_count = 0

    def request_cognitive_update(self, context):
        self.call_count += 1
        self.started.set()
        if not self.release.wait(timeout=3):
            raise TimeoutError("test gateway was not released")
        return StateDelta(action=Action(action_type=ActionType.WAIT))


def _single_active_agent_simulation():
    simulation = create_interaction_scenario().simulation
    agents = list(simulation.agents.values())
    for agent in agents:
        agent.active = False
    agents[0].active = True
    return simulation, agents[0]


def test_simulation_advances_while_cognition_is_pending():
    simulation, agent = _single_active_agent_simulation()
    gateway = BlockingGateway()
    scheduler = AdaptiveScheduler(
        simulation, gateway, relevance_threshold=1.0,
        max_updates_per_tick=2, max_in_flight=1,
    )
    try:
        scheduler.step()
        assert simulation.current_tick == 1
        assert gateway.started.wait(timeout=1)
        assert scheduler.pending_count == 1
        scheduler.step()
        assert simulation.current_tick == 2
        assert gateway.call_count == 1
        pending = scheduler._pending[agent.agent_id]
        gateway.release.set()
        pending.future.result(timeout=2)
        scheduler.step()
        assert simulation.current_tick == 3
        assert scheduler.total_cognitive_updates == 1
        assert scheduler.pending_count == 0
        assert agent.current_action.action_type == ActionType.WAIT
    finally:
        gateway.release.set()
        scheduler.close()


def test_stale_cognition_result_is_discarded():
    simulation, agent = _single_active_agent_simulation()
    gateway = BlockingGateway()
    scheduler = AdaptiveScheduler(
        simulation, gateway, relevance_threshold=1.0,
        max_updates_per_tick=2, max_in_flight=1,
    )
    try:
        scheduler.step()
        assert gateway.started.wait(timeout=1)
        pending = scheduler._pending[agent.agent_id]
        agent.goal = Goal(
            goal_id="changed-goal", description="A newer goal",
            target_position=None, importance=1.0,
        )
        gateway.release.set()
        pending.future.result(timeout=2)
        scheduler.step()
        assert scheduler.total_stale_results == 1
        assert scheduler.total_cognitive_updates == 0
        assert agent.current_action is None
    finally:
        gateway.release.set()
        scheduler.close()

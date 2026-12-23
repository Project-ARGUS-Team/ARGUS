"""Regression tests for paired encounter outcomes and truthful conversation metrics."""

import unittest

from argus.llm.conversation_llm import ConversationCandidate
from argus.scheduling.adaptive import AdaptiveScheduler, AgentScheduleState
from argus.simulation.agent import Action, ActionType, Vector2
from argus.simulation.context import StateDelta
from argus.simulation.scenario import create_interaction_scenario


class Gateway:
    def __init__(self, action=ActionType.WAIT, fail=False):
        self.action = action
        self.fail = fail
        self.calls = 0

    def request_cognitive_update(self, context):
        self.calls += 1
        if self.fail:
            raise RuntimeError("test provider failure")
        target = (
            context.nearby_agents[0].agent_id
            if self.action == ActionType.INTERACT and context.nearby_agents else None
        )
        return StateDelta(action=Action(self.action, target_agent_id=target))


class ConversationProvider:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    def generate(self, speaker, listener, recent_topics=()):
        self.calls += 1
        if self.fail:
            raise ValueError("test conversation failure")
        return ConversationCandidate("work", "They discuss their day.")


class EncounterTimelineTests(unittest.TestCase):
    def setup_encounter(self, gateway, conversation=None, fallback=True):
        sim = create_interaction_scenario().simulation
        first, second = sim.agents.values()
        for agent in (first, second):
            agent.asleep = False
            agent.position = Vector2(30, 30)
        routine = Gateway()
        scheduler = AdaptiveScheduler(
            sim, gateway, routine_executor=routine,
            fallback_gateway=routine if fallback else None,
            conversation_provider=conversation, max_updates_per_tick=1,
        )
        return scheduler, first, second

    def assert_pair_logs(self, first, second, phrase, count=1):
        for agent in (first, second):
            self.assertEqual(
                sum(phrase in thought.summary for thought in agent.thoughts),
                count, (agent.agent_id, phrase, agent.thoughts),
            )

    def test_decline_is_written_to_both_timelines_once(self):
        gateway = Gateway()
        scheduler, first, second = self.setup_encounter(gateway)
        scheduler.run(3)
        self.assert_pair_logs(first, second, "[Encounter]")
        self.assert_pair_logs(first, second, "did not initiate a conversation")
        self.assertEqual(gateway.calls, 1)
        self.assertEqual(scheduler.total_conversations, 0)
        self.assertFalse(scheduler.recent_conversations)

        # Leaving the hysteresis radius and returning is a new encounter.
        second.position = Vector2(60, 60)
        scheduler.step()
        self.assert_pair_logs(first, second, "ended without", count=0)
        scheduler.run(120)
        second.position = first.position
        scheduler.step()
        self.assert_pair_logs(first, second, "[Encounter]", count=2)
        self.assert_pair_logs(first, second, "did not initiate a conversation", count=2)
        self.assertEqual(gateway.calls, 2)

    def test_short_encounter_during_cooldown_is_closed_without_claiming_a_decision(self):
        gateway = Gateway()
        scheduler, first, second = self.setup_encounter(gateway)
        for agent in (first, second):
            scheduler._states[agent.agent_id] = AgentScheduleState(last_update_tick=0)
        scheduler.step()
        self.assert_pair_logs(first, second, "[Encounter]")
        second.position = Vector2(70, 70)
        scheduler.step()
        self.assert_pair_logs(first, second, "encounter ended without a cognitive update")
        self.assertEqual(gateway.calls, 0)
        self.assertEqual(scheduler.total_conversations, 0)

    def test_llm_conversation_logged_and_highlighted_once(self):
        gateway = Gateway(ActionType.INTERACT)
        provider = ConversationProvider()
        scheduler, first, second = self.setup_encounter(gateway, provider)
        scheduler.step()
        self.assert_pair_logs(first, second, "chose to interact")
        self.assert_pair_logs(first, second, "[LLM conversation]")
        self.assert_pair_logs(first, second, "They discuss their day.")
        self.assertEqual(scheduler.total_conversations, 1)
        self.assertEqual(scheduler.total_conversation_requests, 1)
        self.assertEqual(scheduler.last_conversation_debug["speaker"], first.profile.name)
        self.assertTrue(scheduler.recent_conversations)
        for agent in (first, second):
            self.assertEqual(sum(m.kind == "conversation" for m in agent.memories), 1)
        scheduler.run(5)
        self.assertFalse(scheduler.recent_conversations)
        self.assertEqual(gateway.calls, 1)
        self.assertEqual(provider.calls, 1)

    def test_conversation_fallback_is_explicit_and_counted(self):
        scheduler, first, second = self.setup_encounter(
            Gateway(ActionType.INTERACT), ConversationProvider(fail=True)
        )
        scheduler.step()
        self.assert_pair_logs(first, second, "[Fallback conversation]")
        self.assert_pair_logs(first, second, "[LLM conversation]", count=0)
        self.assertEqual(scheduler.total_conversations, 1)
        self.assertEqual(scheduler.last_conversation_debug["status"], "fallback")
        self.assertTrue(scheduler.last_conversation_debug["topic"])
        self.assertTrue(scheduler.recent_conversations)

    def test_primary_failure_is_not_reported_as_an_llm_choice(self):
        for fallback in (True, False):
            with self.subTest(fallback=fallback):
                scheduler, first, second = self.setup_encounter(Gateway(fail=True), fallback=fallback)
                scheduler.step()
                self.assert_pair_logs(first, second, "cognition failed")
                self.assert_pair_logs(first, second, "did not initiate", count=0)
                self.assertEqual(scheduler.total_conversations, 0)


if __name__ == "__main__":
    unittest.main()

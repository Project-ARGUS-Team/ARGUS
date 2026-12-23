"""Manual-only events and regression tests for phantom-rain reasoning."""

import json
import unittest
from unittest.mock import patch

from argus.llm.conversation_llm import ConversationCandidate, OllamaConversationProvider
from argus.llm.event_grounding import UnsupportedWorldEvent, validate_event_claim
from argus.llm.providers.openai_compatible import OpenAICompatibleConversationProvider
from argus.llm.demo import ScenarioLLMProvider
from argus.llm.routine_cognition import _context_prompt, _to_delta
from argus.scheduling.adaptive import AdaptiveScheduler
from argus.scheduling.everyday import EVENT_PRESETS, activate_village_event
from argus.simulation.agent import Action, ActionType, Vector2
from argus.simulation.context import StateDelta
from argus.simulation.scenario import create_interaction_scenario


class Gateway:
    def __init__(self, reason="Choose a convenient place.", choose_shelter=False):
        self.reason = reason
        self.choose_shelter = choose_shelter
        self.contexts = []

    def request_cognitive_update(self, context):
        self.contexts.append(context)
        if not context.decision_options:
            return StateDelta(action=Action(ActionType.WAIT))
        option = next((o for o in context.decision_options
                       if self.choose_shelter and o.label.startswith("Shelter")),
                      context.decision_options[0])
        # Deliberately bypass JSON parsing to test the scheduler boundary.
        return StateDelta(decision_option_id=option.option_id, decision_reason=self.reason)


class HallucinatingConversation:
    def generate(self, speaker, listener, recent_topics=()):
        return ConversationCandidate("weather", "They rush to shelter from a sudden downpour.")


class EventGroundingTests(unittest.TestCase):
    def scheduler(self, tick=350, reason="Choose a convenient place.", choose_shelter=False,
                  one_agent=True, conversation=None):
        scenario = create_interaction_scenario()
        sim = scenario.simulation
        sim.state.tick = tick
        first, second = sim.agents.values()
        first.asleep = second.asleep = False
        first.position, second.position = Vector2(16, 18), Vector2(68, 50)
        second.active = not one_agent
        routine = ScenarioLLMProvider(roads=scenario.roads, allow_social=False)
        gateway = Gateway(reason, choose_shelter)
        sched = AdaptiveScheduler(sim, gateway, fallback_gateway=routine, routine_executor=routine,
                                  decision_landmarks=scenario.landmarks, demo_social=True,
                                  max_updates_per_tick=1, conversation_provider=conversation)
        return scenario, sched, gateway, first, second

    def test_no_random_events_over_two_days(self):
        for seed in (84, 123):
            scenario = create_interaction_scenario(seed=seed)
            sim = scenario.simulation
            routine = ScenarioLLMProvider(roads=scenario.roads, allow_social=False)
            gateway = Gateway()
            sched = AdaptiveScheduler(sim, gateway, routine_executor=routine,
                                      decision_landmarks=scenario.landmarks, demo_social=True)
            sched.run(1440)
            self.assertFalse(sim.state.events)
            self.assertFalse(any(set(c.decision_reasons) & EVENT_PRESETS.keys()
                                 for c in gateway.contexts))
            self.assertTrue(all(not c.world_event_types for c in gateway.contexts))

    def test_manual_event_activation_and_expiry(self):
        scenario, sched, gateway, first, _ = self.scheduler(tick=350)
        sim = scenario.simulation
        event = activate_village_event(sim, "rain", scenario.landmarks)
        self.assertIsNotNone(event)
        self.assertIsNone(activate_village_event(sim, "rain", scenario.landmarks))
        self.assertIn("rain", sim.build_agent_context(first.agent_id).world_event_types)
        self.assertEqual(sim.build_agent_context(first.agent_id).traffic_factor, 0.75)
        sim.state.tick = event.end_tick + 1
        self.assertNotIn("rain", sim.build_agent_context(first.agent_id).world_event_types)
        self.assertEqual(sim.build_agent_context(first.agent_id).traffic_factor, 1.0)
        self.assertIsNotNone(activate_village_event(sim, "rain", scenario.landmarks))

    def test_phantom_downpour_choice_is_rejected_and_not_stored(self):
        scenario, sched, gateway, first, _ = self.scheduler(reason="Seek shelter from the sudden downpour.")
        sim = scenario.simulation
        sim.add_memory(first.agent_id, kind="conversation", summary="Maya predicts heavy rain later.")
        sched.step()
        context = gateway.contexts[0]
        self.assertIn("NO RAIN", _context_prompt(context))
        self.assertNotIn("Maya predicts", _context_prompt(context))
        self.assertFalse(any("Shelter" in o.label or "(indoors)" in o.label for o in context.decision_options))
        self.assertEqual(sched.total_daily_choices, 0)
        self.assertEqual(sched.total_fallbacks, 1)
        self.assertTrue(any("Inactive event claim rejected" in t.summary for t in first.thoughts))
        self.assertFalse(any(m.kind == "daily_choice" for m in first.memories))
        self.assertFalse(sim.state.events)
        with self.assertRaises(UnsupportedWorldEvent):
            _to_delta({"choice": context.decision_options[0].option_id,
                       "reason": "Escape the rain"}, context)
        # A true negative isn't an invented event.
        validate_event_claim("Enjoy the park since there is no rain.", ())

    def test_real_rain_permits_shelter_only_until_rain_ends(self):
        scenario, sched, gateway, first, _ = self.scheduler(
            reason="Shelter from the downpour.", choose_shelter=True)
        event = activate_village_event(scenario.simulation, "rain", scenario.landmarks)
        sched.step()
        self.assertEqual(sched.total_daily_choices, 1)
        self.assertTrue(first.goal.description.startswith("Shelter"))
        self.assertEqual(sched._daily_plans[first.agent_id].expires, event.end_tick + 1)
        sched.run(event.end_tick - 350 + 1)
        self.assertNotIn(first.agent_id, sched._daily_plans)
        self.assertFalse(first.goal.description.startswith("Shelter"))

    def test_conversation_claim_cannot_pollute_memories(self):
        scenario, sched, gateway, first, second = self.scheduler(
            tick=100, one_agent=False, conversation=HallucinatingConversation())
        first.position = second.position = Vector2(60, 18)
        sched.step()
        self.assertEqual(sched.total_conversation_requests, 1)
        self.assertEqual(sched.last_conversation_debug["status"], "fallback")
        self.assertIn("Inactive world event", sched.last_conversation_debug["error"])
        self.assertFalse(any("downpour" in m.summary.lower() for a in (first, second) for m in a.memories))
        self.assertFalse(scenario.simulation.state.events)

    def test_both_llm_conversation_providers_have_world_facts_and_reject_false_rain(self):
        scenario = create_interaction_scenario()
        speaker, listener = scenario.simulation.agents.values()
        content = json.dumps({"topic": "weather", "summary": "They seek shelter from a downpour."})
        local = OllamaConversationProvider()
        cloud = OpenAICompatibleConversationProvider(model="test-model", api_key="test-key")
        cases = (
            (local, "argus.llm.conversation_llm.request.urlopen", {"response": content}),
            (cloud, "argus.llm.providers.openai_compatible.request.urlopen",
             {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}),
        )
        for provider, url, payload in cases:
            with self.subTest(provider=type(provider).__name__), patch(url) as urlopen:
                response = urlopen.return_value.__enter__.return_value
                response.status = 200
                response.read.return_value = json.dumps(payload).encode()
                with self.assertRaises(UnsupportedWorldEvent):
                    provider.generate(speaker, listener, recent_topics=("It might rain later.",))
                request_payload = json.loads(urlopen.call_args.args[0].data)
                prompt = request_payload.get("prompt") or request_payload["messages"][-1]["content"]
                self.assertIn("NO RAIN", prompt)
                self.assertNotIn("It might rain later", prompt)
                self.assertEqual(provider.last_debug["validation"], "inactive_event_rejected")
                self.assertEqual(urlopen.call_count, 1)
                # On explicit rain activation, the exact same content is allowed.
                self.assertIn("downpour", provider.generate(
                    speaker, listener, active_event_types=("rain",)).summary)


if __name__ == "__main__":
    unittest.main()

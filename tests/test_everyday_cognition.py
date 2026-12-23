"""Regressions for bounded, synchronous, non-social cognition."""

import json
import unittest
from unittest.mock import patch

from argus.llm.demo import ScenarioLLMProvider
from argus.llm.routine_cognition import OllamaRoutineCognitionProvider, _context_prompt, _to_delta
from argus.scheduling.adaptive import AdaptiveScheduler
from argus.scheduling.everyday import make_village_event
from argus.simulation.agent import Action, ActionType, ActivityType, Vector2
from argus.simulation.context import StateDelta
from argus.simulation.scenario import create_interaction_scenario


class Gateway:
    def __init__(self, choose=None, fail=False):
        self.contexts = []
        self.choose = choose
        self.fail = fail

    def request_cognitive_update(self, context):
        self.contexts.append(context)
        if not context.decision_options:
            return StateDelta(action=Action(ActionType.WAIT))
        if self.fail:
            raise ValueError("model unavailable")
        option = self.choose(context) if self.choose else context.decision_options[0]
        return _to_delta({"choice": option.option_id, "reason": "A sensible option."}, context)


class EverydayTests(unittest.TestCase):
    def setup_at(self, tick=350, choose=None, fail=False, demo_social=False, one_agent=True):
        scenario = create_interaction_scenario()
        sim = scenario.simulation
        first, second = sim.agents.values()
        sim.state.tick = tick
        first.asleep = second.asleep = False
        first.position, second.position = Vector2(16, 18), Vector2(68, 50)
        if one_agent:
            second.active = False
        routine = ScenarioLLMProvider(roads=scenario.roads, allow_social=False)
        gateway = Gateway(choose, fail)
        scheduler = AdaptiveScheduler(sim, gateway, routine_executor=routine,
                                      fallback_gateway=routine, decision_landmarks=scenario.landmarks,
                                      demo_social=demo_social, max_updates_per_tick=1)
        return scenario, scheduler, gateway, first, second

    def test_flexible_choice_is_committed_and_executed_without_repeated_inference(self):
        scenario, sched, gateway, first, _ = self.setup_at(
            choose=lambda c: next(o for o in c.decision_options if o.position == Vector2(45, 42)))
        sched.step()
        self.assertEqual(sched.total_daily_requests, 1)
        self.assertEqual(sched.total_daily_choices, 1)
        self.assertEqual(first.goal.target_position, Vector2(45, 42))
        self.assertEqual(first.travel_destination, Vector2(45, 42))
        self.assertEqual(first.current_action.action_type, ActionType.MOVE)
        self.assertTrue(any("[LLM choice]" in t.summary for t in first.thoughts))
        sched.run(60)
        self.assertEqual(first.position, Vector2(45, 42))
        self.assertEqual(first.goal.target_position, Vector2(45, 42))
        self.assertEqual(first.current_action.action_type, ActionType.WAIT)
        self.assertEqual(len(gateway.contexts), 1)
        self.assertEqual(sched.total_daily_requests, 1)
        sched.run(31)
        self.assertNotIn(first.agent_id, sched._daily_plans)
        self.assertEqual(first.goal.target_position, first.profile.home_position)

    def test_manual_event_and_free_time_are_combined_once(self):
        scenario, sched, gateway, first, second = self.setup_at(one_agent=False, demo_social=True)
        event = make_village_event("community_fair", 350, scenario.landmarks)
        scenario.simulation.state.events[event.event_id] = event
        first.position = second.position
        sched.step()
        self.assertEqual(sched.total_daily_requests, 1)
        self.assertIn("community_fair", gateway.contexts[0].decision_reasons)
        self.assertIn("free_time_choice", gateway.contexts[0].decision_reasons)
        self.assertEqual(sched.last_decisions[second.agent_id]["decision"], "queued")
        sched.step()
        self.assertEqual(sched.total_daily_requests, 2)
        self.assertEqual(sched.total_daily_choices, 2)
        sched.run(15)
        self.assertEqual(sched.total_daily_requests, 2)

    def test_fair_attendance_expires_when_fair_ends(self):
        scenario, sched, gateway, first, _ = self.setup_at(
            choose=lambda c: next(o for o in c.decision_options if o.option_id == "park"))
        event = make_village_event("community_fair", 350, scenario.landmarks)
        scenario.simulation.state.events[event.event_id] = event
        sched.step()
        self.assertEqual(sched._daily_plans[first.agent_id].expires, event.end_tick + 1)
        sched.run(event.end_tick - 350 + 1)
        self.assertNotIn(first.agent_id, sched._daily_plans)
        self.assertEqual(sched.total_daily_requests, 1)

    def test_closure_replans_and_removes_closed_location(self):
        scenario, sched, gateway, first, _ = self.setup_at(
            choose=lambda c: next((o for o in c.decision_options if o.position == Vector2(25,55)),
                                  c.decision_options[0]))
        sched.step()
        self.assertEqual(first.goal.target_position, Vector2(25,55))
        event = make_village_event("market_closure", scenario.simulation.current_tick, scenario.landmarks)
        scenario.simulation.state.events[event.event_id] = event
        sched.step()
        self.assertEqual(sched.total_daily_requests, 2)
        self.assertIn("market_closure", gateway.contexts[-1].decision_reasons)
        self.assertTrue(all(o.position != event.position for o in gateway.contexts[-1].decision_options))
        self.assertNotEqual(first.goal.target_position, event.position)
        sched.run(10)
        self.assertEqual(sched.total_daily_requests, 2)

    def test_sleep_and_ordinary_work_do_not_request_daily_cognition(self):
        for tick in (0, 110, 600):
            with self.subTest(tick=tick):
                _, sched, gateway, _, _ = self.setup_at(tick=tick)
                sched.run(5)
                self.assertEqual(sched.total_daily_requests, 0)
                self.assertFalse(gateway.contexts)

    def test_memory_is_bounded_and_prior_intention_is_retrieved(self):
        scenario, sched, gateway, first, second = self.setup_at()
        sim = scenario.simulation
        intended = sim.add_memory(first.agent_id, kind="conversation",
                                  summary="Arun and Maya agreed to visit the park later.",
                                  related_agent_ids=(second.agent_id,))
        for i in range(9):
            sim.add_memory(first.agent_id, kind="conversation", summary=f"Small talk {i}.")
        sched.step()
        context = gateway.contexts[0]
        self.assertLessEqual(len(context.memories), 2)
        self.assertIn(intended, context.memories)
        self.assertIn("remembered_plan", context.decision_reasons)
        self.assertIn("agreed to visit the park", _context_prompt(context))
        self.assertTrue(any(m.kind == "daily_choice" for m in first.memories))

    def test_invalid_choice_is_rejected_and_fallback_is_not_counted_as_llm(self):
        scenario, sched, gateway, first, _ = self.setup_at(fail=True)
        sched.step()
        ctx = gateway.contexts[0]
        with self.assertRaises(ValueError):
            _to_delta({"choice": "imaginary_place", "reason": "invented"}, ctx)
        with self.assertRaises(ValueError):
            _to_delta({"choice": ctx.decision_options[0].option_id}, ctx)
        self.assertEqual(sched.total_daily_choices, 0)
        self.assertEqual(sched.total_daily_requests, 1)
        self.assertEqual(sched.total_fallbacks, 1)
        self.assertTrue(any("[Fallback choice]" in t.summary for t in first.thoughts))
        sched.run(5)
        self.assertEqual(sched.total_daily_requests, 1)

    def test_rain_changes_walking_speed_and_triggers_one_choice(self):
        scenario, sched, gateway, first, _ = self.setup_at(tick=55)
        event = make_village_event("rain", 55, scenario.landmarks)
        scenario.simulation.state.events[event.event_id] = event
        self.assertEqual(scenario.simulation.build_agent_context(first.agent_id).traffic_factor, 0.75)
        sched.step()
        self.assertEqual(sched.total_daily_requests, 1)
        self.assertIn("rain", gateway.contexts[0].decision_reasons)
        sched.run(10)
        self.assertEqual(sched.total_daily_requests, 1)

    def test_ollama_schema_keeps_same_token_budget(self):
        _, sched, gateway, _, _ = self.setup_at()
        sched.step()
        context = gateway.contexts[0]
        result = {"choice": context.decision_options[0].option_id, "reason": "Time for a meal."}
        provider = OllamaRoutineCognitionProvider()
        with patch("argus.llm.routine_cognition.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(
                {"response": json.dumps(result)}
            ).encode()
            delta = provider.request_cognitive_update(context)
            payload = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(delta.decision_option_id, result["choice"])
        self.assertEqual(payload["options"]["num_predict"], 96)
        self.assertEqual(payload["options"]["num_ctx"], 2048)


if __name__ == "__main__":
    unittest.main()

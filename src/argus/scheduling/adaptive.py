"""Event-triggered adaptive cognitive scheduling for daily agent routines."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from argus.llm.gateway import LLMGateway
from argus.llm.memory_retrieval import MemoryRetriever
from argus.llm.conversation_llm import ConversationCognitionProvider, generate_grounded_conversation
from argus.llm.event_grounding import (
    UnsupportedWorldEvent, grounded_memories, unsupported_event, validate_event_claim, world_event_types,
)
from argus.scheduling.relevance import RuleBasedRelevanceScorer
from argus.simulation.agent import Action, ActionType, ActivityType, Goal
from argus.simulation.context import StateDelta
from argus.simulation.simulation import Simulation
from argus.scheduling.everyday import (
    DailyPlan, EVENT_PRESETS, FLEXIBLE, daily_options, relevant_event, remembered_plan, routine_key,
)


@dataclass(slots=True)
class AgentScheduleState:
    last_update_tick: int = -1
    last_activity: ActivityType | None = None
    last_routine_key: tuple[str, int, int] | None = None
    last_goal_id: str | None = None
    last_event_ids: frozenset[str] = field(default_factory=frozenset)
    last_nearby_agent_ids: frozenset[str] = field(default_factory=frozenset)
    last_position: tuple[float, float] | None = None


class AdaptiveScheduler:
    """Request cognition on meaningful triggers rather than every simulation tick.

    The policy is intentionally inspectable and deterministic. It combines
    hard triggers (routine transitions, changed events, goal changes and
    nearby social encounters) with a relevance threshold and a maximum
    deferral interval. The full-frequency BaselineScheduler remains separate.
    """

    def __init__(
        self,
        simulation: Simulation,
        gateway: LLMGateway,
        *,
        relevance_threshold: float = 0.42,
        max_update_interval: int = 24,
        min_update_interval: int = 3,
        fallback_gateway: LLMGateway | None = None,
        conversation_provider: ConversationCognitionProvider | None = None,
        max_updates_per_tick: int = 2,
        routine_executor: LLMGateway | None = None,
        demo_social: bool = False,
        decision_landmarks: tuple = (),
    ) -> None:
        if not 0.0 <= relevance_threshold <= 1.0:
            raise ValueError("relevance_threshold must be between 0 and 1")
        if min_update_interval < 1 or max_update_interval < min_update_interval:
            raise ValueError("invalid update interval bounds")
        if max_updates_per_tick < 1:
            raise ValueError("max_updates_per_tick must be positive")
        self.simulation = simulation
        self.gateway = gateway
        self.fallback_gateway = fallback_gateway
        self.conversation_provider = conversation_provider
        self.last_conversation_debug: dict[str, object] = {}
        self.relevance_threshold = relevance_threshold
        self.max_update_interval = max_update_interval
        self.min_update_interval = min_update_interval
        self.max_updates_per_tick = max_updates_per_tick
        self.scorer = RuleBasedRelevanceScorer()
        self.routine_executor = routine_executor
        self.demo_social = demo_social
        self.decision_landmarks = decision_landmarks
        if decision_landmarks and not callable(getattr(routine_executor, "execute_destination", None)):
            raise ValueError("Everyday cognition requires a route-capable routine executor")
        self._daily_plans: dict[str, DailyPlan] = {}
        self._daily_slots: dict[str, tuple] = {}
        self._daily_events: dict[str, set[str]] = {}
        self.total_daily_requests = 0
        self.total_daily_choices = 0
        self.last_daily_choice = ""
        self.total_routine_steps = 0
        self.total_primary_requests = 0
        self.total_conversation_requests = 0
        self.total_conversations = 0
        # Short-lived display markers for actual recorded conversations, not proximity.
        self.recent_conversations: dict[tuple[str, str], int] = {}
        self._evaluated_pairs: set[tuple[str, str]] = set()
        self._observed_pairs: set[tuple[str, str]] = set()
        self._timeline_states: dict[str, tuple] = {}
        self._overrides: dict[str, tuple[int, object]] = {}
        self._seen_social: dict[str, frozenset[str]] = {}
        self._seen_events: dict[str, frozenset[str]] = {}
        self._states: dict[str, AgentScheduleState] = {}
        self.total_cognitive_updates = 0
        self.total_deferred = 0
        self.total_fallbacks = 0
        self.last_decisions: dict[str, dict[str, object]] = {}

    def _trigger_reasons(self, agent, context, state: AgentScheduleState) -> list[str]:
        reasons: list[str] = []
        if state.last_update_tick < 0:
            reasons.append("initial")
        if state.last_activity is not None and agent.current_activity != state.last_activity:
            reasons.append("activity_transition")
        routine = context.current_routine
        routine_key = (
            (routine.activity.value, routine.start_tick, routine.end_tick)
            if routine is not None else None
        )
        if state.last_update_tick >= 0 and routine_key != state.last_routine_key:
            reasons.append("routine_transition")
        if state.last_goal_id is not None and agent.goal.goal_id != state.last_goal_id:
            reasons.append("goal_change")
        event_ids = frozenset(event.event_id for event in context.active_events)
        if event_ids != state.last_event_ids:
            reasons.append("event_change")
        nearby_ids = frozenset(item.agent_id for item in context.nearby_agents)
        newly_nearby = nearby_ids - state.last_nearby_agent_ids
        if newly_nearby and (
            agent.current_action is None
            or agent.current_action.action_type != ActionType.INTERACT
        ):
            reasons.append("new_social_encounter")
        if (
            agent.current_action is None
            and agent.current_activity not in {ActivityType.SLEEP, ActivityType.HOME}
        ):
            reasons.append("no_active_action")
        return reasons

    def _should_update(self, agent, context, state: AgentScheduleState):
        score = self.scorer.score(context)
        reasons = self._trigger_reasons(agent, context, state)
        elapsed = (
            self.simulation.current_tick - state.last_update_tick
            if state.last_update_tick >= 0 else self.max_update_interval
        )
        # A periodic refresh must not interrupt a valid wait/work/travel action.
        # Maximum-interval cognition is only a recovery mechanism when an agent
        # has no action to execute; routine and event transitions remain triggers.
        if elapsed >= self.max_update_interval and agent.current_action is None:
            reasons.append("maximum_interval")
        urgent = any(reason in reasons for reason in (
            "initial", "activity_transition", "routine_transition", "goal_change", "event_change"
        ))
        due_to_relevance = (
            elapsed >= self.min_update_interval
            and score.score >= self.relevance_threshold
        )
        return bool(urgent or due_to_relevance or "maximum_interval" in reasons), score, reasons

    def _hybrid_decision(self, agent, context, state):
        """Cheap routine execution plus selective, synchronous inference."""
        tick = self.simulation.current_tick
        nearby = tuple(item for item in context.nearby_agents
                       if item.distance <= 6.0 and not item.asleep)
        context = replace(context, nearby_agents=nearby)
        if not self.decision_landmarks:
            context = replace(context, active_events=tuple(
                event for event in context.active_events if event.is_participant or event.distance <= 25.0
            ))
        # The deterministic executor determines sleep and the default routine.
        # Expired choices release their destination before calculating a new trip.
        plan = self._daily_plans.get(agent.agent_id)
        if plan is not None and tick >= plan.expires:
            self._daily_plans.pop(agent.agent_id, None)
            self._overrides.pop(agent.agent_id, None)
            agent.travel_destination = None
            context = replace(context, travel_destination=None)
            plan = None
        routine_delta = self.routine_executor.request_cognitive_update(context)
        sleeping = routine_delta.activity == ActivityType.SLEEP
        if sleeping and plan is not None:
            self._daily_plans.pop(agent.agent_id, None)
            plan = None
        if plan is not None:
            routine_delta = self.routine_executor.execute_destination(context, plan.goal, plan.activity)
        events = tuple(event for event in context.active_events
                       if (relevant_event(event, context, routine_delta) if self.decision_landmarks
                           else event.is_participant or event.distance <= 25.0))
        context = replace(context, nearby_agents=nearby, active_events=events)
        score = self.scorer.score(context)
        social = frozenset(item.agent_id for item in nearby)
        event_ids = frozenset(event.event_id for event in events)
        new_social = {other for other in social if tuple(sorted((agent.agent_id, other))) not in self._evaluated_pairs}
        new_events = event_ids - self._seen_events.get(agent.agent_id, frozenset())
        interval = 120 if score.score < .25 else 60 if score.score < .5 else 20 if score.score < .75 else 5
        elapsed = tick - state.last_update_tick if state.last_update_tick >= 0 else 10000
        reasons = []
        if self.decision_landmarks and not sleeping and context.current_routine:
            slot = routine_key(context)
            flexible = (context.current_routine.activity in FLEXIBLE
                        or routine_delta.activity in FLEXIBLE)
            seen = self._daily_events.setdefault(agent.agent_id, set())
            seen.intersection_update(e.event_id for e in self.simulation.state.events.values()
                                     if e.is_active(tick))
            new_daily_events = [e for e in events if e.event_type in EVENT_PRESETS and e.event_id not in seen]
            new_slot = flexible and self._daily_slots.get(agent.agent_id) != slot
            if new_slot or new_daily_events:
                if new_slot:
                    reasons.append("meal_choice" if context.current_routine.activity == ActivityType.EAT
                                   else "free_time_choice")
                reasons.extend(e.event_type for e in new_daily_events)
                options = daily_options(context, routine_delta, self.decision_landmarks)
                if options:
                    # Retrieve at most two episodes in the actual inference call.
                    memories = MemoryRetriever(limit=2).retrieve(
                        [m for m in grounded_memories(agent.memories, world_event_types(context))
                         if m.kind in {"conversation", "daily_choice"}],
                        current_tick=tick,
                        query=" ".join([context.current_routine.description, *reasons,
                                        *(o.label for o in options)]),
                    )
                    intention = remembered_plan(
                        [m for m in grounded_memories(agent.memories, world_event_types(context))
                         if 0 <= tick - m.tick <= 720], options
                    ) if new_slot else None
                    if intention is not None:
                        memories = (*tuple(m for m in memories if m.summary != intention.summary)[-1:], intention)
                        reasons.append("remembered_plan")
                    elif memories:
                        memories = tuple({m.summary: m for m in memories}.values())
                        reasons.append("memory_context")
                    until = tick // 720 * 720 + context.current_routine.end_tick
                    context = replace(context, decision_options=options,
                                      decision_reasons=tuple(reasons), decision_until_tick=until,
                                      memories=memories)
                    return True, score, reasons, context, routine_delta, interval
            # Preset events are evaluated once per agent/event, rather than
            # repeatedly polling a model for unchanged conditions.
            new_events = {e.event_id for e in events if e.event_type not in EVENT_PRESETS
                          and e.event_id in new_events}
        if new_events:
            reasons.append("relevant_new_event")
        if new_social:
            reasons.append("new_social_encounter")
        if any(not self.decision_landmarks or e.event_type not in EVENT_PRESETS for e in events) and elapsed >= interval:
            reasons.append("event_reassessment")
        if not sleeping and reasons and (new_events or elapsed >= interval or (self.demo_social and new_social)):
            return True, score, reasons, context, routine_delta, interval
        override = self._overrides.get(agent.agent_id)
        if override is not None and tick < override[0] and not sleeping:
            action = override[1]
            if action.action_type == ActionType.MOVE:
                target = action.target_position
                if target is not None and (agent.position.x-target.x)**2 + (agent.position.y-target.y)**2 <= 16:
                    action = replace(action, action_type=ActionType.WAIT)
            self.simulation.apply_state_delta(agent.agent_id, replace(routine_delta,
                goal=None, activity=None, action=action,
                travel_destination=action.target_position if action.action_type == ActionType.MOVE else None))
        else:
            self._overrides.pop(agent.agent_id, None)
            self.simulation.apply_state_delta(agent.agent_id, routine_delta)
        signature = (agent.current_activity, agent.goal.description,
                     agent.current_action.action_type if agent.current_action else None,
                     override is not None and tick < override[0] and not sleeping)
        if self._timeline_states.get(agent.agent_id) != signature:
            mode = 'Override' if signature[3] else 'Plan' if plan else 'Routine'
            action_name = signature[2].value if signature[2] else 'idle'
            agent.add_thought(tick, f'[{mode}] {agent.current_activity.value}: {agent.goal.description} ({action_name}).')
            self._timeline_states[agent.agent_id] = signature
        self.total_routine_steps += 1
        self._seen_social[agent.agent_id] = social
        self._seen_events[agent.agent_id] = event_ids
        if sleeping:
            reasons = ['sleeping']
        elif reasons:
            reasons = ['cooldown'] + reasons
        elif social:
            reasons = ['encounter_already_evaluated']
        else:
            reasons = ['committed_choice'] if plan else ['routine_execution']
        return False, score, reasons, context, routine_delta, interval

    def _finish_daily_choice(self, agent, context, delta, provider_used, fallback_reason=None):
        """Commit a validated choice for the current routine window."""
        tick = self.simulation.current_tick
        options = {o.option_id: o for o in context.decision_options}
        if provider_used == "primary":
            if delta.decision_option_id not in options or not delta.decision_reason.strip():
                raise ValueError("Provider returned no valid everyday option/reason")
            option = options[delta.decision_option_id]
            reason = delta.decision_reason
            # Enforce grounding even for custom providers that bypass JSON parsing.
            validate_event_claim(reason, world_event_types(context))
        else:
            option = options.get("continue") or next(iter(options.values()))
            reason = fallback_reason or "Model unavailable; safe routine alternative."
        goal = Goal(f"{agent.agent_id}-choice-{tick}", option.label, option.position,
                    context.current_routine.importance)
        self._overrides.pop(agent.agent_id, None)
        expires = context.decision_until_tick
        if option.label == "Attend the park fair":
            fair_ends = [e.end_tick + 1 for e in self.simulation.state.events.values()
                         if e.event_type == "community_fair" and e.is_active(tick)]
            if fair_ends:
                expires = min(expires, max(fair_ends))
        if "rain" in world_event_types(context) and (
            option.label.startswith("Shelter") or unsupported_event(reason, world_event_types(context) - {"rain"}) == "rain"
        ):
            rain_ends = [e.end_tick + 1 for e in self.simulation.state.events.values()
                         if e.event_type == "rain" and e.is_active(tick)]
            if rain_ends:
                expires = min(expires, max(rain_ends))
        self._daily_plans[agent.agent_id] = DailyPlan(goal, option.activity, expires)
        self._daily_slots[agent.agent_id] = routine_key(context)
        self._daily_events.setdefault(agent.agent_id, set()).update(
            e.event_id for e in context.active_events if e.event_type in EVENT_PRESETS
        )
        if provider_used == "primary":
            self.total_daily_choices += 1
            self.simulation.add_memory(agent.agent_id, kind="daily_choice",
                                       summary=f"Chose {option.label}: {reason}", importance=0.65)
        until = (360 + expires * 2) % 1440
        self.last_daily_choice = (f"{self._name(agent)}: {option.label} ({provider_used})")
        agent.add_thought(tick, f"[{'LLM choice' if provider_used == 'primary' else 'Fallback choice'}] "
                          f"{option.label} until {until//60:02d}:{until%60:02d}. {reason}")
        print(f"[ARGUS DAILY CHOICE] agent={agent.agent_id} provider={provider_used} "
              f"choice={option.option_id} until_tick={expires} reason={reason}", flush=True)
        return self.routine_executor.execute_destination(
            replace(context, travel_destination=None), goal, option.activity)

    @staticmethod
    def _name(agent) -> str:
        return agent.profile.name if agent.profile else agent.agent_id

    def _log_pair(self, pair: tuple[str, str], message: str) -> None:
        """Record the same encounter outcome for both participants."""
        for agent_id in pair:
            agent = self.simulation.agents.get(agent_id)
            if agent is not None:
                agent.add_thought(self.simulation.current_tick, message)

    def _observe_pair(self, pair: tuple[str, str]) -> None:
        if pair in self._observed_pairs:
            return
        first, second = (self.simulation.agents[key] for key in pair)
        for observer, other in ((first, second), (second, first)):
            observer.add_thought(
                self.simulation.current_tick,
                f"[Encounter] Passed within social range of {self._name(other)}; awaiting evaluation.",
            )

    def step(self) -> int:
        """Evaluate all active agents, update selected agents, then advance time."""
        self.simulation.refresh_interaction_encounters(
            radius=8.0 if self.routine_executor is not None else 6.0
        )
        self.recent_conversations = {
            pair: until for pair, until in self.recent_conversations.items()
            if until > self.simulation.current_tick
        }
        present = set()
        active = [agent for agent in self.simulation.agents.values() if agent.active and not agent.asleep]
        for i, first in enumerate(active):
            for second in active[i+1:]:
                pair = tuple(sorted((first.agent_id, second.agent_id)))
                distance_sq = (first.position.x-second.position.x)**2 + (first.position.y-second.position.y)**2
                if distance_sq <= (64 if pair in self._observed_pairs else 36):
                    present.add(pair)
                    self._observe_pair(pair)
        if self.routine_executor is not None:
            for pair in sorted(self._observed_pairs - present - self._evaluated_pairs):
                names = " and ".join(
                    self._name(self.simulation.agents[key]) if key in self.simulation.agents else key
                    for key in pair
                )
                self._log_pair(pair, f"[Social decision] {names}: encounter ended without a cognitive update; no conversation.")
        self._observed_pairs = present
        self._evaluated_pairs.intersection_update(present)
        updates = 0
        decisions: dict[str, dict[str, object]] = {}

        # Previously queued agents get first access to the next inference slot.
        # This keeps a new event from being starved by repeated social triggers.
        ordered_agents = sorted(self.simulation.agents.values(),
                                key=lambda a: self.last_decisions.get(a.agent_id, {}).get("decision") != "queued")
        for agent in ordered_agents:
            if not agent.active:
                continue
            context = self.simulation.build_agent_context(agent.agent_id)
            state = self._states.setdefault(agent.agent_id, AgentScheduleState())
            if self.routine_executor is not None:
                should_update, score, reasons, context, routine_delta, interval = self._hybrid_decision(agent, context, state)
            else:
                should_update, score, reasons = self._should_update(agent, context, state)
                interval = self.max_update_interval
            if not should_update:
                self.total_deferred += 1
                decisions[agent.agent_id] = {
                    "decision": "deferred", "score": round(score.score, 3),
                    "reasons": reasons, "next_due_tick": max(self.simulation.current_tick, state.last_update_tick + interval),
                    "interval": interval, "last_update_tick": state.last_update_tick,
                }
                continue
            if updates >= self.max_updates_per_tick:
                if context.decision_options:
                    closed = {e.position for e in context.active_events if e.event_type == "market_closure"}
                    destination = routine_delta.travel_destination or (
                        routine_delta.goal.target_position if routine_delta.goal else None)
                    if destination is not None and destination in closed:
                        self.simulation.apply_state_delta(agent.agent_id, StateDelta(action=Action(ActionType.WAIT)))
                    else:
                        self.simulation.apply_state_delta(agent.agent_id, routine_delta)
                    self.total_routine_steps += 1
                decisions[agent.agent_id] = {
                    "decision": "queued", "score": round(score.score, 3),
                    "reasons": reasons,
                }
                continue

            new_pairs = set()
            everyday = bool(context.decision_options)
            if self.routine_executor is not None:
                for other in (() if everyday else context.nearby_agents):
                    pair = tuple(sorted((agent.agent_id, other.agent_id)))
                    if pair not in self._evaluated_pairs:
                        new_pairs.add(pair)
                        self._observe_pair(pair)
                        self._observed_pairs.add(pair)
                        self._evaluated_pairs.add(pair)
                agent.add_thought(self.simulation.current_tick, f"[Scheduler] Cognition requested: {', '.join(reasons)}; relevance={score.score:.2f}.")
            provider_used = "primary"
            primary_error = None
            try:
                if everyday:
                    self.total_primary_requests += 1
                    self.total_daily_requests += 1
                    if context.memories:
                        agent.add_thought(self.simulation.current_tick,
                            "[Memory context] " + " | ".join(m.summary[:120] for m in context.memories))
                    delta = self.gateway.request_cognitive_update(context)
                    delta = self._finish_daily_choice(agent, context, delta, provider_used)
                elif self.demo_social and new_pairs:
                    peer_id = next(key for key in sorted(new_pairs)[0] if key != agent.agent_id)
                    provider_used = "demo_policy"
                    delta = StateDelta(action=Action(ActionType.INTERACT, target_agent_id=peer_id))
                else:
                    self.total_primary_requests += 1
                    delta = self.gateway.request_cognitive_update(context)
                    if delta.goal is not None:
                        validate_event_claim(delta.goal.description, world_event_types(context))
            except Exception as exc:
                primary_error = f"{type(exc).__name__}: {exc}"
                print(
                    f"[ARGUS PROVIDER ERROR] agent={agent.agent_id} "
                    f"provider=primary error={primary_error}",
                    flush=True,
                )
                if self.fallback_gateway is None and not everyday:
                    for pair in sorted(new_pairs):
                        self._log_pair(pair, f"[Social decision] {self._name(agent)}: cognition failed; no conversation.")
                    decisions[agent.agent_id] = {
                        "decision": "error", "score": round(score.score, 3),
                        "reasons": reasons, "error": primary_error,
                    }
                    continue
                provider_used = "fallback"
                self.total_fallbacks += 1
                if everyday:
                    delta = self._finish_daily_choice(
                        agent, context, StateDelta(), provider_used,
                        fallback_reason="Inactive event claim rejected; following a valid routine option."
                        if isinstance(exc, UnsupportedWorldEvent) else None,
                    )
                else:
                    delta = routine_delta if self.routine_executor is not None else self.fallback_gateway.request_cognitive_update(context)

            if self.routine_executor is not None:
                self._seen_social[agent.agent_id] = frozenset(item.agent_id for item in context.nearby_agents)
                self._seen_events[agent.agent_id] = frozenset(event.event_id for event in context.active_events)
                if not everyday and provider_used in {"primary", "demo_policy"} and delta.action is not None:
                    action = delta.action
                    if action.action_type == ActionType.MOVE:
                        delta = replace(delta, travel_destination=action.target_position)
                    if action.action_type in {ActionType.MOVE, ActionType.WAIT}:
                        self._overrides[agent.agent_id] = (self.simulation.current_tick + 15, action)
                    elif action.action_type == ActionType.INTERACT:
                        self._overrides[agent.agent_id] = (self.simulation.current_tick + 3, replace(action, action_type=ActionType.WAIT))
            for pair in sorted(new_pairs):
                peer_id = next(key for key in pair if key != agent.agent_id)
                peer = self.simulation.agents[peer_id]
                name, peer_name = self._name(agent), self._name(peer)
                accepted = (delta.action is not None
                            and delta.action.action_type == ActionType.INTERACT
                            and delta.action.target_agent_id == peer_id)
                if provider_used == "fallback":
                    self._log_pair(pair, f"[Social decision] {name}: primary cognition failed; routine fallback, no conversation with {peer_name}.")
                elif not accepted:
                    self._log_pair(pair, f"[Social decision] {name} did not initiate a conversation with {peer_name} ({provider_used}).")
                else:
                    self._log_pair(pair, f"[Social decision] {name} initiated a conversation with {peer_name} (demo policy)." if provider_used == "demo_policy" else f"[Social decision] {name} chose to interact with {peer_name} ({provider_used}).")
            previous_action = agent.current_action
            self.simulation.apply_state_delta(agent.agent_id, delta)
            current_action = agent.current_action
            started_interaction = (
                delta.action is not None
                and current_action is not None
                and current_action.action_type == ActionType.INTERACT
                and current_action.target_agent_id is not None
                and (
                    previous_action is None
                    or previous_action.action_type != ActionType.INTERACT
                    or previous_action.target_agent_id != current_action.target_agent_id
                    or tuple(sorted((agent.agent_id, current_action.target_agent_id))) in new_pairs
                )
            )
            if started_interaction:
                target_id = current_action.target_agent_id
                target = self.simulation.agents.get(target_id)
                if target is not None and self.simulation.claim_interaction(agent.agent_id, target_id):
                    speaker_name = agent.profile.name if agent.profile else agent.agent_id
                    listener_name = target.profile.name if target.profile else target.agent_id
                    agent.add_thought(self.simulation.current_tick, f"[Interaction] Started conversation with {listener_name}.")
                    target.add_thought(self.simulation.current_tick, f"[Interaction] Started conversation with {speaker_name}.")
                    conversation = None
                    fallback_conversation = None
                    self.last_conversation_debug = {}
                    if self.conversation_provider is not None:
                        try:
                            shared = [m for m in grounded_memories(agent.memories, world_event_types(context))
                                      if m.kind == "conversation" and target_id in m.related_agent_ids]
                            latest = max(shared, key=lambda m: m.tick, default=None)
                            older = MemoryRetriever(limit=1).retrieve(
                                [m for m in shared if m != latest],
                                current_tick=self.simulation.current_tick,
                                query=agent.goal.description + " " + target.goal.description,
                                related_agent_ids=(target_id,),
                            )
                            selected = (*older, *((latest,) if latest else ()))
                            recent = tuple(" ".join(m.summary.split()[:30])[:160] for m in selected)
                            for memory in selected:
                                minutes = (360 + memory.tick * 2) % 1440
                                self._log_pair(tuple(sorted((agent.agent_id, target_id))),
                                    f"[Memory retrieval] {speaker_name} recalled D{memory.tick // 720 + 1} "
                                    f"{minutes // 60:02d}:{minutes % 60:02d}: {memory.summary[:160]}")
                            self.total_conversation_requests += 1
                            conversation = generate_grounded_conversation(
                                self.conversation_provider, agent, target, recent_topics=recent,
                                active_event_types=world_event_types(context),
                            )
                        except Exception as exc:
                            self.last_conversation_debug = {
                                "status": "fallback",
                                "speaker": speaker_name,
                                "listener": listener_name,
                                "error": f"{type(exc).__name__}: {exc}",
                                "provider_debug": getattr(self.conversation_provider, "last_debug", {}),
                            }
                    if conversation is not None:
                        self.last_conversation_debug = {
                            "status": "llm",
                            "speaker": speaker_name,
                            "listener": listener_name,
                            "topic": conversation.topic,
                            "summary": conversation.summary,
                            "provider_debug": getattr(self.conversation_provider, "last_debug", {}),
                        }
                        self.simulation.add_memory(
                            agent.agent_id, kind="conversation",
                            summary=f"Talked with {target_id} about {conversation.topic}: {conversation.summary}",
                            importance=0.8, related_agent_ids=(target_id,),
                        )
                        self.simulation.add_memory(
                            target_id, kind="conversation",
                            summary=f"Talked with {agent.agent_id} about {conversation.topic}: {conversation.summary}",
                            importance=0.8, related_agent_ids=(agent.agent_id,),
                        )
                        agent.add_thought(self.simulation.current_tick, f'[LLM conversation] With {listener_name}: {conversation.topic} — {conversation.summary}')
                        target.add_thought(self.simulation.current_tick, f'[LLM conversation] With {speaker_name}: {conversation.topic} — {conversation.summary}')
                    else:
                        pair = tuple(sorted((agent.agent_id, target_id)))
                        fallback_conversation = self.simulation.record_conversation(agent.agent_id, target_id)
                        if fallback_conversation is not None:
                            self._log_pair(pair, f"[Fallback conversation] {speaker_name} and {listener_name}: {fallback_conversation.topic} — {fallback_conversation.opening} / {fallback_conversation.follow_up}")
                            debug = self.last_conversation_debug if self.conversation_provider is not None else {}
                            self.last_conversation_debug = {
                                **debug,
                                "status": "fallback" if self.conversation_provider is not None else "deterministic",
                                "speaker": speaker_name,
                                "listener": listener_name,
                                "topic": fallback_conversation.topic,
                            }
                        else:
                            self._log_pair(pair, "[Interaction] No new conversation was recorded (duplicate).")
                    if conversation is not None or fallback_conversation is not None:
                        pair = tuple(sorted((agent.agent_id, target_id)))
                        self._log_pair(pair, "[Memory stored] Conversation recorded in both agents' memories.")
                        self.total_conversations += 1
                        self.recent_conversations[pair] = self.simulation.current_tick + 4
                elif target is not None:
                    pair = tuple(sorted((agent.agent_id, target_id)))
                    if pair in new_pairs:
                        self._log_pair(pair, "[Interaction] No new conversation was recorded (encounter already claimed).")
            state.last_update_tick = self.simulation.current_tick
            state.last_activity = agent.current_activity
            routine = context.current_routine
            state.last_routine_key = (
                (routine.activity.value, routine.start_tick, routine.end_tick)
                if routine is not None else None
            )
            state.last_goal_id = agent.goal.goal_id
            state.last_event_ids = frozenset(event.event_id for event in context.active_events)
            state.last_nearby_agent_ids = frozenset(item.agent_id for item in context.nearby_agents)
            state.last_position = (agent.position.x, agent.position.y)
            self.total_cognitive_updates += 1
            updates += 1
            decisions[agent.agent_id] = {
                "decision": "updated", "score": round(score.score, 3),
                "reasons": reasons, "provider": provider_used,
                "primary_error": primary_error,
                "interval": interval, "last_update_tick": state.last_update_tick,
                "next_due_tick": state.last_update_tick + interval,
            }

            action = agent.current_action
            if action is not None and not everyday:
                if action.action_type == ActionType.MOVE:
                    summary = f"{agent.profile.name if agent.profile else agent.agent_id} continues toward {agent.goal.description.lower()}."
                elif action.action_type == ActionType.INTERACT:
                    summary = f"{agent.profile.name if agent.profile else agent.agent_id} chooses to interact."
                else:
                    summary = f"{agent.profile.name if agent.profile else agent.agent_id} spends time on {agent.current_activity.value}."
                agent.add_thought(self.simulation.current_tick, f'[{provider_used.upper()} decision] {summary}')
                self._timeline_states.pop(agent.agent_id, None)

        self.last_decisions = decisions
        self.simulation.tick()
        if self.simulation.current_tick > 0 and self.simulation.current_tick % 720 == 0:
            self.simulation.end_of_day_reflection()
        return updates

    def run(self, ticks: int) -> int:
        if ticks < 0:
            raise ValueError("ticks must be non-negative")
        return sum(self.step() for _ in range(ticks))

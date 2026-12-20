"""Event-triggered adaptive cognitive scheduling for daily agent routines."""

from __future__ import annotations

from dataclasses import dataclass, field

from argus.llm.gateway import LLMGateway
from argus.llm.conversation_llm import ConversationCognitionProvider
from argus.scheduling.relevance import RuleBasedRelevanceScorer
from argus.simulation.agent import ActionType, ActivityType
from argus.simulation.simulation import Simulation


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

    def step(self) -> int:
        """Evaluate all active agents, update selected agents, then advance time."""
        self.simulation.refresh_interaction_encounters()
        updates = 0
        decisions: dict[str, dict[str, object]] = {}

        for agent in self.simulation.agents.values():
            if not agent.active:
                continue
            context = self.simulation.build_agent_context(agent.agent_id)
            state = self._states.setdefault(agent.agent_id, AgentScheduleState())
            should_update, score, reasons = self._should_update(agent, context, state)
            if not should_update:
                self.total_deferred += 1
                decisions[agent.agent_id] = {
                    "decision": "deferred", "score": round(score.score, 3),
                    "reasons": [], "next_due_tick": state.last_update_tick + self.max_update_interval,
                }
                continue
            if updates >= self.max_updates_per_tick:
                decisions[agent.agent_id] = {
                    "decision": "queued", "score": round(score.score, 3),
                    "reasons": reasons,
                }
                continue

            provider_used = "primary"
            primary_error = None
            try:
                delta = self.gateway.request_cognitive_update(context)
            except Exception as exc:
                primary_error = f"{type(exc).__name__}: {exc}"
                print(
                    f"[ARGUS PROVIDER ERROR] agent={agent.agent_id} "
                    f"provider=primary error={primary_error}",
                    flush=True,
                )
                if self.fallback_gateway is None:
                    decisions[agent.agent_id] = {
                        "decision": "error", "score": round(score.score, 3),
                        "reasons": reasons, "error": primary_error,
                    }
                    continue
                provider_used = "fallback"
                self.total_fallbacks += 1
                delta = self.fallback_gateway.request_cognitive_update(context)

            previous_action = agent.current_action
            self.simulation.apply_state_delta(agent.agent_id, delta)
            current_action = agent.current_action
            started_interaction = (
                current_action is not None
                and current_action.action_type == ActionType.INTERACT
                and current_action.target_agent_id is not None
                and (
                    previous_action is None
                    or previous_action.action_type != ActionType.INTERACT
                    or previous_action.target_agent_id != current_action.target_agent_id
                )
            )
            if started_interaction:
                target_id = current_action.target_agent_id
                target = self.simulation.agents.get(target_id)
                if target is not None and self.simulation.claim_interaction(agent.agent_id, target_id):
                    conversation = None
                    if self.conversation_provider is not None:
                        try:
                            recent = tuple(
                                memory.summary for memory in agent.memories
                                if memory.kind == "conversation"
                            )[-4:]
                            conversation = self.conversation_provider.generate(
                                agent, target, recent_topics=recent
                            )
                        except Exception as exc:
                            self.last_conversation_debug = {
                                "status": "fallback",
                                "error": f"{type(exc).__name__}: {exc}",
                                "provider_debug": getattr(self.conversation_provider, "last_debug", {}),
                            }
                    if conversation is not None:
                        self.last_conversation_debug = {
                            "status": "llm",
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
                        agent.add_thought(self.simulation.current_tick, conversation.summary)
                        target.add_thought(self.simulation.current_tick, conversation.summary)
                    else:
                        self.simulation.record_conversation(agent.agent_id, target_id)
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
            }

            action = agent.current_action
            if action is not None:
                if action.action_type == ActionType.MOVE:
                    summary = f"{agent.profile.name if agent.profile else agent.agent_id} continues toward {agent.goal.description.lower()}."
                elif action.action_type == ActionType.INTERACT:
                    summary = f"{agent.profile.name if agent.profile else agent.agent_id} chooses to interact."
                else:
                    summary = f"{agent.profile.name if agent.profile else agent.agent_id} spends time on {agent.current_activity.value}."
                agent.add_thought(self.simulation.current_tick, summary)

        self.last_decisions = decisions
        self.simulation.tick()
        if self.simulation.current_tick > 0 and self.simulation.current_tick % 720 == 0:
            self.simulation.end_of_day_reflection()
        return updates

    def run(self, ticks: int) -> int:
        if ticks < 0:
            raise ValueError("ticks must be non-negative")
        return sum(self.step() for _ in range(ticks))

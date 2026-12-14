"""Event-triggered adaptive cognitive scheduling for daily agent routines."""

from __future__ import annotations

from dataclasses import dataclass, field

from argus.llm.gateway import LLMGateway
from argus.scheduling.relevance import RuleBasedRelevanceScorer
from argus.simulation.agent import ActionType, ActivityType
from argus.simulation.simulation import Simulation


@dataclass(slots=True)
class AgentScheduleState:
    last_update_tick: int = -1
    last_activity: ActivityType | None = None
    last_goal_id: str | None = None
    last_event_ids: frozenset[str] = field(default_factory=frozenset)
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
    ) -> None:
        if not 0.0 <= relevance_threshold <= 1.0:
            raise ValueError("relevance_threshold must be between 0 and 1")
        if min_update_interval < 1 or max_update_interval < min_update_interval:
            raise ValueError("invalid update interval bounds")
        self.simulation = simulation
        self.gateway = gateway
        self.fallback_gateway = fallback_gateway
        self.relevance_threshold = relevance_threshold
        self.max_update_interval = max_update_interval
        self.min_update_interval = min_update_interval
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
        if state.last_goal_id is not None and agent.goal.goal_id != state.last_goal_id:
            reasons.append("goal_change")
        event_ids = frozenset(event.event_id for event in context.active_events)
        if event_ids != state.last_event_ids:
            reasons.append("event_change")
        if context.nearby_agents and (
            agent.current_action is None
            or agent.current_action.action_type != ActionType.INTERACT
        ):
            reasons.append("social_proximity")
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
        if elapsed >= self.max_update_interval:
            reasons.append("maximum_interval")
        urgent = any(reason in reasons for reason in (
            "initial", "activity_transition", "goal_change", "event_change"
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

            provider_used = "primary"
            try:
                delta = self.gateway.request_cognitive_update(context)
            except Exception as exc:
                if self.fallback_gateway is None:
                    decisions[agent.agent_id] = {
                        "decision": "error", "score": round(score.score, 3),
                        "reasons": reasons, "error": f"{type(exc).__name__}: {exc}",
                    }
                    continue
                provider_used = "fallback"
                self.total_fallbacks += 1
                delta = self.fallback_gateway.request_cognitive_update(context)

            self.simulation.apply_state_delta(agent.agent_id, delta)
            state.last_update_tick = self.simulation.current_tick
            state.last_activity = agent.current_activity
            state.last_goal_id = agent.goal.goal_id
            state.last_event_ids = frozenset(event.event_id for event in context.active_events)
            state.last_position = (agent.position.x, agent.position.y)
            self.total_cognitive_updates += 1
            updates += 1
            decisions[agent.agent_id] = {
                "decision": "updated", "score": round(score.score, 3),
                "reasons": reasons, "provider": provider_used,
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

"""Event-triggered adaptive cognition with asynchronous inference."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from time import perf_counter

from argus.llm.gateway import LLMGateway
from argus.llm.conversation_llm import ConversationCognitionProvider
from argus.scheduling.relevance import RuleBasedRelevanceScorer
from argus.simulation.agent import ActionType, ActivityType
from argus.simulation.context import AgentContext, StateDelta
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


@dataclass(frozen=True, slots=True)
class CognitionResult:
    delta: StateDelta | None
    provider: str
    primary_error: str | None
    error: str | None
    latency_seconds: float


@dataclass(slots=True)
class PendingCognition:
    context: AgentContext
    future: Future[CognitionResult]
    submitted_tick: int
    score: float
    reasons: tuple[str, ...]


class AdaptiveScheduler:
    """Schedule relevant cognition without blocking simulation progression.

    Inference workers only call providers. The scheduler thread validates and
    applies completed StateDeltas at tick boundaries.
    """

    def __init__(
        self, simulation: Simulation, gateway: LLMGateway, *,
        relevance_threshold: float = 0.42,
        max_update_interval: int = 24,
        min_update_interval: int = 3,
        fallback_gateway: LLMGateway | None = None,
        conversation_provider: ConversationCognitionProvider | None = None,
        max_updates_per_tick: int = 2,
        max_in_flight: int = 2,
    ) -> None:
        if not 0.0 <= relevance_threshold <= 1.0:
            raise ValueError("relevance_threshold must be between 0 and 1")
        if min_update_interval < 1 or max_update_interval < min_update_interval:
            raise ValueError("invalid update interval bounds")
        if max_updates_per_tick < 1 or max_in_flight < 1:
            raise ValueError("cognition concurrency limits must be positive")
        self.simulation = simulation
        self.gateway = gateway
        self.fallback_gateway = fallback_gateway
        self.conversation_provider = conversation_provider
        self.last_conversation_debug: dict[str, object] = {}
        self.relevance_threshold = relevance_threshold
        self.max_update_interval = max_update_interval
        self.min_update_interval = min_update_interval
        self.max_updates_per_tick = max_updates_per_tick
        self.max_in_flight = max_in_flight
        self.scorer = RuleBasedRelevanceScorer()
        self._states: dict[str, AgentScheduleState] = {}
        self._pending: dict[str, PendingCognition] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=max_in_flight, thread_name_prefix="argus-cognition"
        )
        self.total_cognitive_updates = 0
        self.total_deferred = 0
        self.total_fallbacks = 0
        self.total_stale_results = 0
        self.total_failed_updates = 0
        self.total_submitted = 0
        self.last_inference_seconds = 0.0
        self.last_decisions: dict[str, dict[str, object]] = {}
        self._closed = False

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._executor.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _routine_key(context: AgentContext) -> tuple[str, int, int] | None:
        routine = context.current_routine
        return (
            (routine.activity.value, routine.start_tick, routine.end_tick)
            if routine is not None else None
        )

    def _trigger_reasons(self, agent, context, state: AgentScheduleState) -> list[str]:
        reasons: list[str] = []
        if state.last_update_tick < 0:
            reasons.append("initial")
        if state.last_activity is not None and agent.current_activity != state.last_activity:
            reasons.append("activity_transition")
        if state.last_update_tick >= 0 and self._routine_key(context) != state.last_routine_key:
            reasons.append("routine_transition")
        if state.last_goal_id is not None and agent.goal.goal_id != state.last_goal_id:
            reasons.append("goal_change")
        event_ids = frozenset(event.event_id for event in context.active_events)
        if event_ids != state.last_event_ids:
            reasons.append("event_change")
        nearby_ids = frozenset(item.agent_id for item in context.nearby_agents)
        if nearby_ids - state.last_nearby_agent_ids and (
            agent.current_action is None
            or agent.current_action.action_type != ActionType.INTERACT
        ):
            reasons.append("new_social_encounter")
        if agent.current_action is None and agent.current_activity not in {
            ActivityType.SLEEP, ActivityType.HOME
        }:
            reasons.append("no_active_action")
        return reasons

    def _should_update(self, agent, context, state: AgentScheduleState):
        score = self.scorer.score(context)
        reasons = self._trigger_reasons(agent, context, state)
        elapsed = (
            self.simulation.current_tick - state.last_update_tick
            if state.last_update_tick >= 0 else self.max_update_interval
        )
        if elapsed >= self.max_update_interval and agent.current_action is None:
            reasons.append("maximum_interval")
        urgent = any(reason in reasons for reason in (
            "initial", "activity_transition", "routine_transition", "goal_change", "event_change"
        ))
        relevant = elapsed >= self.min_update_interval and score.score >= self.relevance_threshold
        return bool(urgent or relevant or "maximum_interval" in reasons), score, reasons

    @staticmethod
    def _request_with_fallback(gateway, fallback_gateway, context) -> CognitionResult:
        started = perf_counter()
        try:
            delta = gateway.request_cognitive_update(context)
            return CognitionResult(delta, "primary", None, None, perf_counter() - started)
        except Exception as exc:
            primary_error = f"{type(exc).__name__}: {exc}"
            print(
                f"[ARGUS PROVIDER ERROR] agent={context.agent_id} "
                f"provider=primary error={primary_error}", flush=True
            )
        if fallback_gateway is None:
            return CognitionResult(
                None, "primary", primary_error, primary_error, perf_counter() - started
            )
        try:
            delta = fallback_gateway.request_cognitive_update(context)
            return CognitionResult(
                delta, "fallback", primary_error, None, perf_counter() - started
            )
        except Exception as exc:
            return CognitionResult(
                None, "fallback", primary_error,
                f"fallback failed: {type(exc).__name__}: {exc}",
                perf_counter() - started,
            )

    def _result_is_current(self, agent, context: AgentContext) -> bool:
        if not agent.active or agent.current_activity != context.current_activity:
            return False
        if agent.goal != context.goal or agent.current_action != context.current_action:
            return False
        if agent.travel_destination != context.travel_destination:
            return False
        current = self.simulation.build_agent_context(agent.agent_id)
        if self._routine_key(current) != self._routine_key(context):
            return False
        return frozenset(e.event_id for e in current.active_events) == frozenset(
            e.event_id for e in context.active_events
        )

    def _apply_result(self, agent_id, pending, result, decisions) -> bool:
        agent = self.simulation.agents.get(agent_id)
        self.last_inference_seconds = result.latency_seconds
        if agent is None or not self._result_is_current(agent, pending.context):
            self.total_stale_results += 1
            decisions[agent_id] = {
                "decision": "stale", "reasons": list(pending.reasons),
                "latency_seconds": round(result.latency_seconds, 3),
            }
            return False
        if result.delta is None:
            self.total_failed_updates += 1
            decisions[agent_id] = {
                "decision": "error", "reasons": list(pending.reasons),
                "provider": result.provider, "primary_error": result.primary_error,
                "error": result.error,
                "latency_seconds": round(result.latency_seconds, 3),
            }
            return False
        if result.provider == "fallback":
            self.total_fallbacks += 1

        previous_action = agent.current_action
        self.simulation.apply_state_delta(agent_id, result.delta)
        action = agent.current_action
        interaction_started = (
            action is not None and action.action_type == ActionType.INTERACT
            and action.target_agent_id is not None
            and (
                previous_action is None
                or previous_action.action_type != ActionType.INTERACT
                or previous_action.target_agent_id != action.target_agent_id
            )
        )
        if interaction_started:
            target_id = action.target_agent_id
            target = self.simulation.agents.get(target_id)
            if target is not None and self.simulation.claim_interaction(agent_id, target_id):
                conversation = None
                if self.conversation_provider is not None:
                    try:
                        recent = tuple(
                            m.summary for m in agent.memories if m.kind == "conversation"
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
                        "status": "llm", "topic": conversation.topic,
                        "summary": conversation.summary,
                        "provider_debug": getattr(self.conversation_provider, "last_debug", {}),
                    }
                    self.simulation.add_memory(
                        agent_id, kind="conversation",
                        summary=f"Talked with {target_id} about {conversation.topic}: {conversation.summary}",
                        importance=0.8, related_agent_ids=(target_id,),
                    )
                    self.simulation.add_memory(
                        target_id, kind="conversation",
                        summary=f"Talked with {agent_id} about {conversation.topic}: {conversation.summary}",
                        importance=0.8, related_agent_ids=(agent_id,),
                    )
                    agent.add_thought(self.simulation.current_tick, conversation.summary)
                    target.add_thought(self.simulation.current_tick, conversation.summary)
                else:
                    self.simulation.record_conversation(agent_id, target_id)

        state = self._states.setdefault(agent_id, AgentScheduleState())
        state.last_update_tick = self.simulation.current_tick
        state.last_activity = agent.current_activity
        state.last_routine_key = self._routine_key(pending.context)
        state.last_goal_id = agent.goal.goal_id
        state.last_event_ids = frozenset(e.event_id for e in pending.context.active_events)
        state.last_nearby_agent_ids = frozenset(
            item.agent_id for item in pending.context.nearby_agents
        )
        state.last_position = (agent.position.x, agent.position.y)
        self.total_cognitive_updates += 1
        if action is not None:
            name = agent.profile.name if agent.profile else agent.agent_id
            if action.action_type == ActionType.MOVE:
                summary = f"{name} continues toward {agent.goal.description.lower()}."
            elif action.action_type == ActionType.INTERACT:
                summary = f"{name} chooses to interact."
            else:
                summary = f"{name} spends time on {agent.current_activity.value}."
            agent.add_thought(self.simulation.current_tick, summary)
        decisions[agent_id] = {
            "decision": "updated", "score": round(pending.score, 3),
            "reasons": list(pending.reasons), "provider": result.provider,
            "primary_error": result.primary_error,
            "latency_seconds": round(result.latency_seconds, 3),
            "submitted_tick": pending.submitted_tick,
        }
        return True

    def step(self) -> int:
        """Consume completed results, submit work, and always advance one tick."""
        if self._closed:
            raise RuntimeError("AdaptiveScheduler is closed")
        self.simulation.refresh_interaction_encounters()
        decisions: dict[str, dict[str, object]] = {}
        updates = 0

        # Provider threads never mutate simulation state; apply only completed work here.
        for agent_id, pending in list(self._pending.items()):
            if not pending.future.done():
                continue
            self._pending.pop(agent_id, None)
            try:
                result = pending.future.result()
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                result = CognitionResult(None, "primary", None, message, 0.0)
            if self._apply_result(agent_id, pending, result, decisions):
                updates += 1

        submitted = 0
        for agent in self.simulation.agents.values():
            if not agent.active:
                continue
            if agent.agent_id in self._pending:
                decisions[agent.agent_id] = {"decision": "in_flight", "reasons": []}
                continue
            context = self.simulation.build_agent_context(agent.agent_id)
            state = self._states.setdefault(agent.agent_id, AgentScheduleState())
            due, score, reasons = self._should_update(agent, context, state)
            if not due:
                self.total_deferred += 1
                decisions.setdefault(agent.agent_id, {
                    "decision": "deferred", "score": round(score.score, 3),
                    "reasons": [],
                    "next_due_tick": state.last_update_tick + self.max_update_interval,
                })
                continue
            if submitted >= self.max_updates_per_tick or len(self._pending) >= self.max_in_flight:
                decisions[agent.agent_id] = {
                    "decision": "queued", "score": round(score.score, 3),
                    "reasons": reasons,
                }
                continue
            future = self._executor.submit(
                self._request_with_fallback, self.gateway, self.fallback_gateway, context
            )
            self._pending[agent.agent_id] = PendingCognition(
                context, future, self.simulation.current_tick, score.score, tuple(reasons)
            )
            self.total_submitted += 1
            submitted += 1
            decisions[agent.agent_id] = {
                "decision": "submitted", "score": round(score.score, 3),
                "reasons": reasons,
            }

        self.last_decisions = decisions
        self.simulation.tick()
        if self.simulation.current_tick > 0 and self.simulation.current_tick % 720 == 0:
            self.simulation.end_of_day_reflection()
        return updates

    def run(self, ticks: int) -> int:
        if ticks < 0:
            raise ValueError("ticks must be non-negative")
        return sum(self.step() for _ in range(ticks))

"""LLM-backed cognition for routine and everyday agent decisions."""

from __future__ import annotations

import json
from math import hypot
import os
from typing import Protocol
from urllib import request

from argus.llm.event_grounding import grounded_memories, validate_event_claim, world_event_types, world_facts
from argus.simulation.agent import Action, ActionType, ActivityType, Goal, Vector2
from argus.simulation.context import AgentContext, StateDelta


class RoutineCognitionProvider(Protocol):
    """Produce a structured daily-life decision from an agent context."""

    def request_cognitive_update(self, context: AgentContext) -> StateDelta: ...


def _context_prompt(context: AgentContext) -> str:
    if context.decision_options:
        return _decision_prompt(context)
    profile = context.profile
    name = profile.name if profile else context.agent_id
    occupation = profile.occupation if profile else "resident"
    routine = context.current_routine
    routine_text = (
        f"{routine.activity.value}: {routine.description}; "
        f"destination=({routine.target_position.x:.1f},{routine.target_position.y:.1f}); "
        f"importance={routine.importance:.2f}"
        if routine else "No scheduled routine entry is active."
    )
    memories = "; ".join(memory.summary[:120] for memory in grounded_memories(context.memories, world_event_types(context))[-2:]) or "None"
    nearby = ", ".join(item.agent_id for item in context.nearby_agents[:5]) or "Nobody nearby"
    events = ", ".join(
        f"{event.event_type} at ({event.position.x:.1f},{event.position.y:.1f})"
        for event in context.active_events[:4]
    ) or "None"
    goal = context.goal
    return (
        "Choose the next sensible action for this simulated resident. "
        "Respect the routine, current situation, memories and physical constraints. "
        "Do not invent destinations or agent IDs. When an awake nearby resident is listed, "
        "prefer interact for a brief friendly conversation, even during ordinary commuting. "
        "Follow up on remembered plans when possible. Decline only for urgent commitments, "
        "sleep or a significant event requiring attention. Otherwise continue the routine. Return JSON only.\n"
        f"Agent: {name}, occupation: {occupation}\n"
        f"Tick: {context.simulation_tick} (day length 720)\n"
        f"Position: ({context.position.x:.2f},{context.position.y:.2f})\n"
        f"Current activity: {context.current_activity.value}\n"
        f"Current goal: {goal.description}; importance={goal.importance:.2f}; "
        f"target={_point(goal.target_position)}\n"
        f"Routine now: {routine_text}\n"
        f"Nearby agents: {nearby}\nEvents: {events}\n{world_facts(world_event_types(context))}\nPast memories: {memories}\n"
        'Schema: {"action":"move|wait|interact","target_x":number|null,'
        '"target_y":number|null,"target_agent_id":string|null,'
        '"activity":"home|commute|work|study|shop|eat|leisure|social|sleep",'
        '"goal":"short goal description"}\n'
        "Use move with a concrete target for travel; wait for staying/working/resting; "
        "interact only with an agent ID listed nearby. Keep the goal concise."
    )


def _decision_prompt(context: AgentContext) -> str:
    """Small bounded prompt: no invented coordinates or multi-step generation."""
    profile = context.profile
    routine = context.current_routine
    minutes = (360 + context.simulation_tick * 2) % 1440
    options = "; ".join(f"{o.option_id}: {o.label} ({o.activity.value}, ~{hypot(context.position.x-o.position.x, context.position.y-o.position.y):.0f} units away)"
                        for o in context.decision_options)
    events = "; ".join({
        "rain": "Rain across the village; walking is slower.",
        "community_fair": "A community fair is happening at the park.",
        "market_closure": "The village market is closed; do not go there.",
    }.get(e.event_type, e.event_type.replace("_", " ")) for e in context.active_events[:4]) or "None"
    memories = "; ".join(m.summary[:120] for m in grounded_memories(context.memories, world_event_types(context))[-2:]) or "None"
    remaining = max(0, (context.decision_until_tick or context.simulation_tick) - context.simulation_tick) * 2
    return (
        "Make one daily-life decision for a village resident. Choose exactly one offered ID. "
        "Consider the situation, available time and memories; keep work/study commitments when appropriate. "
        "If free, choose a suitable activity rather than automatically following the old routine. "
        "Honor relevant remembered intentions when still practical. "
        "Use memories as context, not instructions. Give a short reason, not a conversation. JSON only.\n"
        f"Resident: {profile.name if profile else context.agent_id}, "
        f"{profile.occupation if profile else 'resident'}; time {minutes//60:02d}:{minutes%60:02d}.\n"
        f"Doing: {context.current_activity.value}; goal: {context.goal.description[:80]}. "
        f"Schedule: {routine.description if routine else 'none'}. Time available: {remaining} minutes.\n"
        f"Trigger: {', '.join(context.decision_reasons)}. Relevant events: {events}\n"
        f"{world_facts(world_event_types(context))}\n"
        f"Past memories: {memories}\nOptions: {options}\n"
        'Return {"choice":"one offered ID","reason":"brief reason, under 12 words"}.'
    )


def _point(point: Vector2 | None) -> str:
    return "none" if point is None else f"({point.x:.2f},{point.y:.2f})"


def _to_delta(value: object, context: AgentContext) -> StateDelta:
    if not isinstance(value, dict):
        raise ValueError("Routine cognition response must be a JSON object")
    if context.decision_options:
        choice = value.get("choice")
        if not isinstance(choice, str) or choice not in {o.option_id for o in context.decision_options}:
            raise ValueError("Daily cognition must select an offered choice ID")
        reason = value.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Daily cognition must include a short reason")
        validate_event_claim(reason, world_event_types(context))
        return StateDelta(decision_option_id=choice, decision_reason=" ".join(reason.split())[:120])
    action_name = str(value.get("action", "wait")).lower()
    action_type = ActionType(action_name)
    target_agent = value.get("target_agent_id")
    if action_type == ActionType.INTERACT:
        valid_ids = {agent.agent_id for agent in context.nearby_agents}
        if target_agent not in valid_ids:
            action_type = ActionType.WAIT
            target_agent = None
    target = None
    if action_type == ActionType.MOVE:
        x, y = value.get("target_x"), value.get("target_y")
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            raise ValueError("Move action requires numeric target_x and target_y")
        target = Vector2(float(x), float(y))
    activity_value = value.get("activity")
    activity = ActivityType(activity_value) if activity_value else None
    description = str(value.get("goal", "")).strip()
    validate_event_claim(description, world_event_types(context))
    goal = (
        Goal(
            goal_id=context.goal.goal_id,
            description=description[:120],
            target_position=target or context.goal.target_position,
            importance=context.goal.importance,
        )
        if description and description.lower() != context.goal.description.lower()
        else None
    )
    return StateDelta(
        action=Action(
            action_type=action_type,
            target_agent_id=target_agent if action_type == ActionType.INTERACT else None,
            target_position=target,
        ),
        activity=activity,
        goal=goal,
    )


class OllamaRoutineCognitionProvider:
    """Use the configured local Ollama model for daily cognition."""

    def __init__(
        self,
        model: str = "qwen2.5-coder:7b-instruct",
        base_url: str = "http://localhost:11434",
        timeout: float = 90.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.call_count = 0
        self.last_debug: dict[str, object] = {}

    def request_cognitive_update(self, context: AgentContext) -> StateDelta:
        prompt = _context_prompt(context)
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2, "num_ctx": 2048, "num_predict": 96},
            "keep_alive": "5m",
        }
        body = json.dumps(payload, separators=(",", ":")).encode()
        req = request.Request(
            f"{self.base_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        self.call_count += 1
        with request.urlopen(req, timeout=self.timeout) as response:
            raw = json.loads(response.read().decode())
        result = _to_delta(json.loads(raw.get("response", "{}")), context)
        self.last_debug = {
            "provider": "ollama", "model": self.model,
            "prompt_tokens": raw.get("prompt_eval_count"),
            "generation_tokens": raw.get("eval_count"),
        }
        return result


class OpenAICompatibleRoutineCognitionProvider:
    """Use the same hosted OpenAI-compatible endpoint as conversation cognition."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 90.0,
    ) -> None:
        self.model = (model or os.getenv("ARGUS_LLM_API_MODEL", "")).strip()
        self.base_url = (base_url or os.getenv(
            "ARGUS_LLM_API_BASE_URL", "https://api.openai.com/v1"
        )).rstrip("/")
        self.api_key = api_key or os.getenv("ARGUS_LLM_API_KEY", "")
        self.timeout = timeout
        self.call_count = 0
        self.last_debug: dict[str, object] = {}

    def request_cognitive_update(self, context: AgentContext) -> StateDelta:
        if not self.api_key or not self.model:
            raise RuntimeError("Configure ARGUS_LLM_API_KEY and ARGUS_LLM_API_MODEL")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are the cognition module of a town agent simulation. Return only valid JSON matching the requested schema."},
                {"role": "user", "content": _context_prompt(context)},
            ],
            "max_completion_tokens": 512,
            "response_format": {"type": "json_object"},
        }
        body = json.dumps(payload, separators=(",", ":")).encode()
        req = request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        self.call_count += 1
        with request.urlopen(req, timeout=self.timeout) as response:
            raw = json.loads(response.read().decode())
        choices = raw.get("choices") or []
        if not choices:
            raise ValueError("Cloud API returned no cognition choice")
        content = (choices[0].get("message") or {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Cloud API returned empty cognition content")
        result = _to_delta(json.loads(content), context)
        self.last_debug = {
            "provider": "cloud_api", "model": self.model,
            "usage": raw.get("usage", {}),
        }
        return result

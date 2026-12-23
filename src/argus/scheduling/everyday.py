"""Bounded everyday choices and village event presets for cooperative cognition."""

from dataclasses import dataclass
import re

from argus.simulation.agent import ActivityType, Goal
from argus.simulation.context import AgentContext, DecisionOption, StateDelta
from argus.simulation.events import WorldEvent

FLEXIBLE = frozenset({ActivityType.EAT, ActivityType.SHOP, ActivityType.LEISURE, ActivityType.SOCIAL})
# Duration in two-minute simulation ticks.
EVENT_PRESETS = {
    "rain": ("Rain", "park", 45),
    "community_fair": ("Park fair", "park", 60),
    "market_closure": ("Market closed", "market", 90),
}


@dataclass(frozen=True, slots=True)
class DailyPlan:
    goal: Goal
    activity: ActivityType
    expires: int


def routine_key(context: AgentContext):
    routine = context.current_routine
    if routine is None:
        return None
    return (context.simulation_tick // 720, routine.start_tick, routine.end_tick, routine.activity)


def relevant_event(event, context: AgentContext, routine_delta: StateDelta) -> bool:
    """Weather/fair announcements are village-wide; closures affect intended visits."""
    routine = context.current_routine
    flexible = routine is not None and (routine.activity in FLEXIBLE or routine_delta.activity in FLEXIBLE)
    if event.event_type == "rain":
        # Indoors at work/class, weather alone changes no meaningful choice.
        return flexible or bool(routine_delta.action and routine_delta.action.action_type.value == "move")
    if event.event_type == "community_fair":
        return flexible or (routine is not None and routine.activity == ActivityType.HOME)
    if event.event_type == "market_closure":
        target = routine_delta.travel_destination or (
            routine_delta.goal.target_position if routine_delta.goal else context.goal.target_position
        )
        return (target == event.position or context.travel_destination == event.position
                or (routine is not None and (routine.target_position == event.position
                                              or routine.activity in FLEXIBLE)))
    return event.is_participant or event.distance <= 25.0


def remembered_plan(memories, options):
    """Recognize explicit future intentions mentioning an available village place.

    This deliberately does not invent commitments from arbitrary small talk.
    The model still decides whether to follow the remembered intention.
    """
    places = {
        "cafe": ("cafe", "café"),
        "park": ("park", "fair"),
        "market": ("market",),
        "home": ("home",),
    }
    labels = " ".join(o.label.lower() for o in options)
    for memory in reversed(memories):
        if memory.kind != "conversation":
            continue
        summary = memory.summary.lower()
        if re.search(r"\b(plan(?:ned|ning)?|agreed|promise[ds]?|intend(?:ed)?|will|tomorrow|later)\b", summary):
            if any(any(word in summary and word in labels for word in words)
                   for words in places.values()):
                return memory
    return None


def daily_options(context: AgentContext, routine_delta: StateDelta, landmarks) -> tuple[DecisionOption, ...]:
    """Only offer real map locations; a closed market is never a valid choice."""
    profile = context.profile
    routine = context.current_routine
    if profile is None or routine is None:
        return ()
    flexible = routine.activity in FLEXIBLE or routine_delta.activity in FLEXIBLE
    closed = {e.position for e in context.active_events if e.event_type == "market_closure"}
    rain = any(e.event_type == "rain" for e in context.active_events)
    fair = any(e.event_type == "community_fair" for e in context.active_events)
    options = []
    target = routine_delta.travel_destination or (
        routine_delta.goal.target_position if routine_delta.goal else routine.target_position
    )
    scheduled_activity = routine_delta.activity or routine.activity
    if scheduled_activity == ActivityType.COMMUTE and target == routine.target_position:
        scheduled_activity = routine.activity
    if target not in closed:
        landmark = next((l for l in landmarks if l.position == target), None)
        label = landmark.name if landmark else routine.description
        if fair and flexible and landmark and landmark.landmark_id == "park":
            options.append(DecisionOption("park", "Attend the park fair", target, ActivityType.SOCIAL))
        else:
            options.append(DecisionOption("continue", f"Continue toward {label}", target, scheduled_activity))

    if flexible or (rain and scheduled_activity in {ActivityType.COMMUTE, ActivityType.HOME}) or (fair and routine.activity == ActivityType.HOME):
        for landmark in landmarks:
            if landmark.position in closed or landmark.position == target and options:
                continue
            if landmark.position == profile.home_position:
                activity = ActivityType.EAT if routine.activity == ActivityType.EAT else ActivityType.HOME
                options.append(DecisionOption("home", "Shelter at home" if rain else "Go home", landmark.position, activity))
            elif landmark.landmark_id == "cafe":
                activity = ActivityType.EAT if routine.activity == ActivityType.EAT else ActivityType.LEISURE
                options.append(DecisionOption("cafe", "Shelter at the café" if rain else "Visit the café", landmark.position, activity))
            elif flexible and landmark.landmark_id == "market":
                activity = ActivityType.EAT if routine.activity == ActivityType.EAT else ActivityType.SHOP
                options.append(DecisionOption("market", "Visit the market", landmark.position, activity))
            elif (flexible or fair) and landmark.landmark_id == "park" and routine.activity != ActivityType.EAT:
                label = "Attend the park fair" if fair else "Visit the park"
                options.append(DecisionOption("park", label, landmark.position,
                                              ActivityType.SOCIAL if fair else ActivityType.LEISURE))
    # A closed destination can also affect an inflexible commute. Offer a safe
    # executable alternative rather than permitting a visit to a closed venue.
    if not options:
        options.append(DecisionOption("home", "Return home", profile.home_position, ActivityType.HOME))
    return tuple(options)


def make_village_event(event_type: str, tick: int, landmarks) -> WorldEvent:
    """Create a manually injected event; no participant is forced to attend."""
    _, location, duration = EVENT_PRESETS[event_type]
    point = next(l.position for l in landmarks if l.landmark_id == location)
    return WorldEvent(f"manual-{event_type}-{tick}", event_type, point,
                      tick, tick + duration - 1, importance=0.85)

def activate_village_event(simulation, event_type: str, landmarks) -> WorldEvent | None:
    """Activate a preset only when explicitly called (the viewer event button)."""
    tick = simulation.current_tick
    if any(e.event_type == event_type and e.is_active(tick)
           for e in simulation.state.events.values()):
        return None
    event = make_village_event(event_type, tick, landmarks)
    simulation.state.events[event.event_id] = event
    return event

"""Authoritative event facts and cheap guards against invented world conditions.

Generated conversation, memory and reason text cannot start a world event.
The guards are deliberately conservative for event-specific explanations; no
extra inference request is made to verify or repair an unsupported claim.
"""

from __future__ import annotations

import re


class UnsupportedWorldEvent(ValueError):
    """A model claimed an event that was not active in the simulation."""


_EVENT_PATTERNS = {
    "rain": re.compile(
        r"\b(?:rain(?:s|ed|ing|fall|y|storm)?|downpours?|drizzl(?:e|es|ing)|"
        r"storms?|stormy|thunderstorms?|thunder|lightning|umbrellas?|"
        r"shelter(?:s|ed|ing)?|wet weather|bad weather|inclement weather|precipitation|heavy showers?|rain showers?|"
        r"pouring(?: down)?|stay(?:ing)? dry|get(?:ting)? soaked|avoid getting wet)\b", re.IGNORECASE
    ),
    "community_fair": re.compile(
        r"\b(?:(?:park|village|community|local|town) fair|fairgrounds?|"
        r"(?:attend|visit|join|enjoy|going to|at) (?:the |a )?fair|festival(?:s)?)\b",
        re.IGNORECASE,
    ),
    "market_closure": re.compile(
        r"\b(?:market(?: is| was| has been)? (?:closed|shut|unavailable)|"
        r"(?:closed|shuttered) market|market closure)\b", re.IGNORECASE
    ),
    "road_closure": re.compile(
        r"\b(?:road closure|(?:road|street|route)(?: is| was)? (?:closed|blocked)|"
        r"(?:closed|blocked) (?:roads?|streets?|routes?))\b", re.IGNORECASE
    ),
}


def world_event_types(context) -> frozenset[str]:
    """Use the full world snapshot, not just the scheduler's relevance subset."""
    return frozenset(context.world_event_types) | frozenset(
        event.event_type for event in context.active_events
    )


def world_facts(event_types) -> str:
    """Explicit negatives prevent 'no events' from being interpreted as unknown."""
    active = frozenset(event_types)
    return (
        f"World now (authoritative): rain={'active' if 'rain' in active else 'NO RAIN'}; "
        f"park fair={'active' if 'community_fair' in active else 'none'}; "
        f"market={'closed' if 'market_closure' in active else 'open'}; "
        f"road closure={'active' if 'road_closure' in active else 'none'}. "
        f"Active events: {', '.join(sorted(active)) or 'none'}. "
        "Never invent events, weather or forecasts. Memories describe past conversations, "
        "not current world conditions. Do not use an inactive event as a reason or conversation detail."
    )


def unsupported_event(text: str, event_types) -> str | None:
    """Identify unsupported event vocabulary in a short generated assertion.

    This is not a general factuality classifier. For the supported event
    vocabulary it intentionally avoids event-specific language when inactive,
    even if the model might have meant a forecast or hypothetical.
    """
    active = frozenset(event_types)
    # A clear negative such as "no rain" is a valid fact, not a claim
    # that rain was active. Still reject positive mentions elsewhere.
    dry_text = re.sub(
        r"\b(?:no (?:rain|downpour)|not raining|without rain|rain (?:has )?stopped)\b",
        "", text, flags=re.IGNORECASE,
    )
    return next((kind for kind, pattern in _EVENT_PATTERNS.items()
                 if kind not in active and pattern.search(dry_text if kind == "rain" else text)), None)


def validate_event_claim(text: str, event_types) -> None:
    event_type = unsupported_event(text, event_types)
    if event_type is not None:
        raise UnsupportedWorldEvent(f"Inactive world event referenced: {event_type}")


def grounded_memories(memories, event_types):
    """Do not feed inactive-event talk back into current reasoning."""
    return tuple(memory for memory in memories
                 if unsupported_event(memory.summary, event_types) is None)

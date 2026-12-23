"""LLM-backed conversation generation for ARGUS interactions."""

from __future__ import annotations

import json
from inspect import Parameter, signature
from dataclasses import dataclass
from difflib import SequenceMatcher
from time import perf_counter
from typing import Protocol
from urllib import request

from argus.llm.event_grounding import unsupported_event, validate_event_claim, world_facts
from argus.simulation.agent import AgentState


@dataclass(frozen=True, slots=True)
class ConversationCandidate:
    """One generated conversation topic and compact exchange."""

    topic: str
    summary: str


class ConversationCognitionProvider(Protocol):
    """Generate one short conversation when two agents interact."""

    def generate(
        self,
        speaker: AgentState,
        listener: AgentState,
        recent_topics: tuple[str, ...] = (),
        *, active_event_types: tuple[str, ...] = (),
    ) -> ConversationCandidate:
        """Generate a conversation summary."""


def generate_grounded_conversation(provider, speaker, listener, recent_topics=(), *, active_event_types=()):
    """Pass world facts to event-aware providers and guard every result.

    Older custom providers with the original three-argument signature remain
    supported. Their outputs are still checked before being logged or stored.
    """
    recent_topics = tuple(item for item in recent_topics
                          if unsupported_event(item, active_event_types) is None)
    parameters = signature(provider.generate).parameters
    accepts_events = "active_event_types" in parameters or any(
        p.kind == Parameter.VAR_KEYWORD for p in parameters.values()
    )
    kwargs = {"recent_topics": recent_topics}
    if accepts_events:
        kwargs["active_event_types"] = tuple(active_event_types)
    result = provider.generate(speaker, listener, **kwargs)
    validate_event_claim(f"{result.topic}: {result.summary}", active_event_types)
    return result


class OllamaConversationProvider:
    """Use local Ollama to generate a compact, interpretable interaction."""

    def __init__(
        self,
        model: str = "qwen2.5-coder:7b-instruct",
        base_url: str = "http://localhost:11434",
        timeout: float = 90.0,
        max_attempts: int = 1,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.model = model
        self.base_url = base_url.rstrip("/")
        # Keep the proven 90-second timeout unchanged.
        self.timeout = timeout
        # One generation is the fast path. A caller can opt into retries for
        # quality experiments without making every simulation interaction pay
        # for a possible second inference by default.
        self.max_attempts = max_attempts
        self.call_count = 0
        self.last_debug: dict[str, object] = {}

    @staticmethod
    def _compact_history(recent_topics: tuple[str, ...]) -> tuple[str, ...]:
        """Bound conversation history before it enters the model context."""
        compacted = []
        remaining_chars = 320
        for item in reversed(recent_topics):
            text = " ".join(str(item).split())
            if not text or remaining_chars <= 0:
                continue
            text = text[: min(160, remaining_chars)]
            compacted.append(text)
            remaining_chars -= len(text)
            if len(compacted) >= 2:
                break
        return tuple(reversed(compacted))

    @staticmethod
    def _seconds_from_ns(value: object) -> float | None:
        if not isinstance(value, (int, float)):
            return None
        return round(float(value) / 1_000_000_000, 4)

    def generate(
        self,
        speaker: AgentState,
        listener: AgentState,
        recent_topics: tuple[str, ...] = (),
        *, active_event_types: tuple[str, ...] = (),
    ) -> ConversationCandidate:
        total_started = perf_counter()
        speaker_name = speaker.profile.name if speaker.profile else speaker.agent_id
        listener_name = listener.profile.name if listener.profile else listener.agent_id
        speaker_job = speaker.profile.occupation if speaker.profile else "resident"
        listener_job = listener.profile.occupation if listener.profile else "resident"
        compact_history = self._compact_history(tuple(
            item for item in recent_topics if unsupported_event(item, active_event_types) is None
        ))
        conversation_history = (
            "\n".join(f"- {memory}" for memory in compact_history)
            if compact_history else "None"
        )

        for attempt in range(self.max_attempts):
            self.call_count += 1
            prompt_started = perf_counter()
            retry_instruction = (
                " Make the exchange a genuinely new development, not a paraphrase."
                if attempt else ""
            )
            prompt = (
                "Create one brief, believable interaction in a simulated town.\n"
                f"Speaker: {speaker_name} ({speaker_job})\n"
                f"Listener: {listener_name} ({listener_job})\n"
                f"{world_facts(active_event_types)}\n"
                "Recent shared memories (past conversations, not current facts):\n"
                f"{conversation_history}\n"
                f"Current activities: {speaker.current_activity.value}, {listener.current_activity.value}.\n"
                "If shared memories exist, naturally follow up on a previous detail, question or plan. "
                "Add new information; do not merely repeat the memory. "
                "Otherwise start a friendly everyday conversation."
                f"{retry_instruction}\n"
                'Return JSON only: {"topic":"short topic","summary":"one third-person '
                'sentence describing only new information"}\n'
                "Keep the summary under 20 words. No dialogue or quotation marks."
            )
            prompt_build_seconds = perf_counter() - prompt_started

            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                # Bound both KV-cache allocation and generated output. The
                # interaction schema is intentionally very small.
                "options": {
                    "temperature": 0.5,
                    "num_ctx": 2048,
                    "num_predict": 64,
                },
                # Retain the active model briefly between nearby interactions.
                "keep_alive": "5m",
            }
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            req = request.Request(
                f"{self.base_url}/api/generate",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            request_started = perf_counter()
            try:
                with request.urlopen(req, timeout=self.timeout) as response:
                    raw = json.loads(response.read().decode("utf-8"))
            except Exception as exc:
                elapsed = perf_counter() - total_started
                self.last_debug = {
                    "model": self.model,
                    "speaker": speaker_name,
                    "listener": listener_name,
                    "attempt": attempt + 1,
                    "prompt_chars": len(prompt),
                    "prompt_build_seconds": round(prompt_build_seconds, 4),
                    "request_seconds": round(perf_counter() - request_started, 4),
                    "total_seconds": round(elapsed, 4),
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(
                    f"[ARGUS CONVERSATION ERROR] model={self.model!r} "
                    f"after={elapsed:.2f}s {type(exc).__name__}: {exc}",
                    flush=True,
                )
                raise

            request_seconds = perf_counter() - request_started
            response_text = raw.get("response", "")
            parse_started = perf_counter()
            parsed = json.loads(response_text or "{}")
            topic = str(parsed.get("topic", "everyday plans")).strip()
            summary = str(parsed.get("summary", "")).strip()
            parse_seconds = perf_counter() - parse_started

            if not summary:
                self.last_debug = {
                    "model": self.model,
                    "speaker": speaker_name,
                    "listener": listener_name,
                    "attempt": attempt + 1,
                    "validation": "empty_summary",
                    "request_seconds": round(request_seconds, 4),
                    "total_seconds": round(perf_counter() - total_started, 4),
                }
                raise ValueError("Conversation provider returned no summary")

            normalized = " ".join(summary.lower().split())
            duplicate = any(
                normalized == " ".join(previous.lower().split())
                or SequenceMatcher(
                    None,
                    normalized,
                    " ".join(previous.lower().split()),
                ).ratio() >= 0.82
                or normalized in " ".join(previous.lower().split())
                or " ".join(previous.lower().split()) in normalized
                for previous in compact_history
            )

            # Ollama reports durations in nanoseconds and token counts. Keep
            # these separately from application-side wall-clock measurements.
            generation_tokens = raw.get("eval_count")
            generation_duration = self._seconds_from_ns(raw.get("eval_duration"))
            tokens_per_second = (
                round(generation_tokens / generation_duration, 2)
                if isinstance(generation_tokens, (int, float))
                and generation_duration and generation_duration > 0
                else None
            )
            total_seconds = perf_counter() - total_started
            self.last_debug = {
                "model": self.model,
                "speaker": speaker_name,
                "listener": listener_name,
                "attempt": attempt + 1,
                "max_attempts": self.max_attempts,
                "history_items": len(compact_history),
                "history_chars": len(conversation_history),
                "prompt_chars": len(prompt),
                "prompt_build_seconds": round(prompt_build_seconds, 4),
                "request_seconds": round(request_seconds, 4),
                "parse_seconds": round(parse_seconds, 4),
                "total_seconds": round(total_seconds, 4),
                "load_seconds": self._seconds_from_ns(raw.get("load_duration")),
                "prompt_tokens": raw.get("prompt_eval_count"),
                "generation_tokens": generation_tokens,
                "generation_seconds": generation_duration,
                "tokens_per_second": tokens_per_second,
                "response_chars": len(response_text),
                "duplicate": duplicate,
                "validation": "accepted",
                "topic": topic,
                "summary": summary,
            }

            invalid_event = unsupported_event(f"{topic}: {summary}", active_event_types)
            if invalid_event is not None:
                self.last_debug["validation"] = "inactive_event_rejected"
                validate_event_claim(f"{topic}: {summary}", active_event_types)

            if duplicate and attempt == self.max_attempts - 1:
                self.last_debug["validation"] = "duplicate_rejected"
                print(
                    f"[ARGUS CONVERSATION] model={self.model!r} "
                    f"total={total_seconds:.2f}s request={request_seconds:.2f}s "
                    f"load={self.last_debug['load_seconds']}s "
                    f"tokens={generation_tokens} tok/s={tokens_per_second} "
                    f"duplicate=True attempt={attempt + 1}; using scheduler fallback",
                    flush=True,
                )
                raise ValueError("Conversation provider returned a duplicate exchange")

            if not duplicate:
                print(
                    f"[ARGUS CONVERSATION] model={self.model!r} "
                    f"total={total_seconds:.2f}s request={request_seconds:.2f}s "
                    f"load={self.last_debug['load_seconds']}s "
                    f"tokens={generation_tokens} tok/s={tokens_per_second} "
                    f"duplicate=False attempt={attempt + 1}",
                    flush=True,
                )
                return ConversationCandidate(
                    topic=topic[:80],
                    summary=summary[:200],
                )

        raise ValueError("Conversation provider could not generate a new exchange")

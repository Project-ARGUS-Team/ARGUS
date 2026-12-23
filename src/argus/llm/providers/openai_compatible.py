"""OpenAI-compatible hosted API provider for ARGUS conversations.

Configuration is read from environment variables so API credentials are never
stored in simulation state, source control, or the viewer's visible controls.
"""

from __future__ import annotations

import json
import os
from difflib import SequenceMatcher
from time import perf_counter
from typing import Any
from urllib import request

from argus.llm.conversation_llm import ConversationCandidate
from argus.llm.event_grounding import unsupported_event, validate_event_claim, world_facts
from argus.simulation.agent import AgentState


class OpenAICompatibleConversationProvider:
    """Generate conversations through an OpenAI-compatible chat completions API."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 90.0,
    ) -> None:
        self.model = (model or os.getenv("ARGUS_LLM_API_MODEL", "")).strip()
        self.base_url = (
            base_url or os.getenv(
                "ARGUS_LLM_API_BASE_URL",
                "https://api.openai.com/v1",
            )
        ).rstrip("/")
        self.api_key = api_key or os.getenv("ARGUS_LLM_API_KEY", "")
        self.timeout = timeout
        self.call_count = 0
        self.last_debug: dict[str, object] = {}

    @staticmethod
    def _compact_history(recent_topics: tuple[str, ...]) -> tuple[str, ...]:
        compacted: list[str] = []
        remaining = 480
        for item in reversed(recent_topics):
            value = " ".join(str(item).split())[: min(140, remaining)]
            if value:
                compacted.append(value)
                remaining -= len(value)
            if len(compacted) >= 4 or remaining <= 0:
                break
        return tuple(reversed(compacted))

    def generate(
        self,
        speaker: AgentState,
        listener: AgentState,
        recent_topics: tuple[str, ...] = (),
        *, active_event_types: tuple[str, ...] = (),
    ) -> ConversationCandidate:
        if not self.api_key:
            raise RuntimeError("Cloud API key is not configured. Set ARGUS_LLM_API_KEY.")
        if not self.model:
            raise RuntimeError("Cloud API model is not configured. Set ARGUS_LLM_API_MODEL.")

        started = perf_counter()
        speaker_name = speaker.profile.name if speaker.profile else speaker.agent_id
        listener_name = listener.profile.name if listener.profile else listener.agent_id
        speaker_job = speaker.profile.occupation if speaker.profile else "resident"
        listener_job = listener.profile.occupation if listener.profile else "resident"
        history = self._compact_history(tuple(
            item for item in recent_topics if unsupported_event(item, active_event_types) is None
        ))
        history_text = "\n".join(f"- {item}" for item in history) or "None"
        prompt = (
            "Create one brief, believable interaction in a simulated town.\n"
            f"Speaker: {speaker_name} ({speaker_job})\n"
            f"Listener: {listener_name} ({listener_job})\n"
            f"{world_facts(active_event_types)}\n"
            "Recent shared memories (past conversations, not current facts):\n"
            f"{history_text}\n"
            "Generate a new everyday exchange consistent with both agents. "
            "Prefer advancing a remembered plan or preference when relevant. "
            "Keep the summary under 20 words, in third person, describing only "
            "new information. No dialogue or quotation marks. "
            'Return JSON only: {"topic":"short topic","summary":"one sentence"}.'
        )
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You generate concise, context-aware social interactions. Follow the requested JSON schema exactly.",
                },
                {"role": "user", "content": prompt},
            ],
            "max_completion_tokens": 512,
            "response_format": {"type": "json_object"},
        }
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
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
        http_status: int | None = None
        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                http_status = response.status
                raw: dict[str, Any] = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            self.last_debug = {
                "provider": "cloud_api",
                "model": self.model,
                "http_status": http_status,
                "total_seconds": round(perf_counter() - started, 4),
                "error": f"{type(exc).__name__}: {exc}",
            }
            raise RuntimeError(
                f"Cloud conversation request failed: {type(exc).__name__}: {exc}"
            ) from exc

        choices = raw.get("choices") or []
        if not choices:
            self.last_debug = {
                "provider": "cloud_api",
                "model": self.model,
                "http_status": http_status,
                "response_keys": sorted(raw.keys()),
                "total_seconds": round(perf_counter() - started, 4),
                "validation": "no_choices",
            }
            raise ValueError("Cloud API returned no completion choices")

        choice = choices[0] or {}
        message = choice.get("message") or {}
        content = message.get("content")
        finish_reason = choice.get("finish_reason")
        reasoning_present = bool(
            message.get("reasoning_content")
            or (message.get("provider_specific_fields") or {}).get("reasoning")
        )
        response_text = content if isinstance(content, str) else ""
        response_metadata = {
            "provider": "cloud_api",
            "model": self.model,
            "http_status": http_status,
            "finish_reason": finish_reason,
            "message_role": message.get("role"),
            "content_type": type(content).__name__,
            "content_chars": len(response_text),
            "reasoning_fields_present": reasoning_present,
        }

        if not response_text.strip():
            self.last_debug = {
                **response_metadata,
                "total_seconds": round(perf_counter() - started, 4),
                "validation": "empty_or_non_string_content",
            }
            print(
                "[ARGUS CONVERSATION ERROR] cloud response had no usable message.content "
                f"metadata={self.last_debug}",
                flush=True,
            )
            raise ValueError(
                "Cloud API returned empty or non-string message.content "
                f"(finish_reason={finish_reason!r}, content_type={type(content).__name__})"
            )

        try:
            parsed = json.loads(response_text)
        except json.JSONDecodeError as exc:
            self.last_debug = {
                **response_metadata,
                "total_seconds": round(perf_counter() - started, 4),
                "validation": "invalid_json_content",
                "json_error": f"{exc.msg} at line {exc.lineno}, column {exc.colno}",
            }
            print(
                "[ARGUS CONVERSATION ERROR] cloud response content was not valid JSON "
                f"metadata={self.last_debug}",
                flush=True,
            )
            raise ValueError(
                "Cloud API message.content was not valid JSON "
                f"(finish_reason={finish_reason!r}, chars={len(response_text)}, "
                f"error={exc.msg} at line {exc.lineno}, column {exc.colno})"
            ) from exc

        if not isinstance(parsed, dict):
            self.last_debug = {
                **response_metadata,
                "total_seconds": round(perf_counter() - started, 4),
                "validation": "json_not_object",
            }
            raise ValueError("Cloud API message.content JSON was not an object")

        topic = str(parsed.get("topic", "everyday plans")).strip()
        summary = str(parsed.get("summary", "")).strip()
        if not summary:
            self.last_debug = {
                **response_metadata,
                "total_seconds": round(perf_counter() - started, 4),
                "validation": "empty_summary",
            }
            raise ValueError("Cloud API returned no conversation summary")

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
            for previous in history
        )
        usage = raw.get("usage") or {}
        completion_tokens = usage.get("completion_tokens")
        prompt_tokens = usage.get("prompt_tokens")
        elapsed = perf_counter() - started
        self.last_debug = {
            **response_metadata,
            "speaker": speaker_name,
            "listener": listener_name,
            "total_seconds": round(elapsed, 4),
            "request_seconds": round(elapsed, 4),
            "prompt_tokens": prompt_tokens,
            "generation_tokens": completion_tokens,
            "tokens_per_second": (
                round(completion_tokens / elapsed, 2)
                if isinstance(completion_tokens, (int, float)) and elapsed > 0
                else None
            ),
            "duplicate": duplicate,
            "validation": "duplicate_rejected" if duplicate else "accepted",
            "topic": topic,
            "summary": summary,
        }
        print(
            f"[ARGUS CONVERSATION] provider=cloud_api model={self.model!r} "
            f"http={http_status} finish={finish_reason!r} "
            f"content_chars={len(response_text)} reasoning={reasoning_present} "
            f"total={elapsed:.2f}s tokens={completion_tokens} duplicate={duplicate}",
            flush=True,
        )
        if unsupported_event(f"{topic}: {summary}", active_event_types):
            self.last_debug["validation"] = "inactive_event_rejected"
            validate_event_claim(f"{topic}: {summary}", active_event_types)
        if duplicate:
            raise ValueError("Cloud API returned a duplicate exchange")
        return ConversationCandidate(topic=topic[:80], summary=summary[:200])

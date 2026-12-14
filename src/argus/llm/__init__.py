"""LLM gateway contracts and deterministic providers."""

from argus.llm.demo import ScenarioLLMProvider
from argus.llm.conversation_llm import ConversationCandidate, ConversationCognitionProvider, OllamaConversationProvider
from argus.llm.gateway import LLMGateway
from argus.llm.memory import (
    MemoryCandidate,
    MemoryCognitionProvider,
    MemoryManager,
    OllamaMemoryProvider,
)
from argus.llm.memory_fallback import DeterministicMemoryProvider
from argus.llm.mock import MockLLMProvider
from argus.llm.providers.openai_compatible import OpenAICompatibleConversationProvider
from argus.llm.routine_cognition import (
    OllamaRoutineCognitionProvider,
    OpenAICompatibleRoutineCognitionProvider,
    RoutineCognitionProvider,
)

__all__ = [
    "LLMGateway",
    "ConversationCandidate",
    "ConversationCognitionProvider",
    "OllamaConversationProvider",
    "OpenAICompatibleConversationProvider",
    "MemoryCandidate",
    "MemoryCognitionProvider",
    "MemoryManager",
    "DeterministicMemoryProvider",
    "MockLLMProvider",
    "OllamaMemoryProvider",
    "ScenarioLLMProvider",
    "RoutineCognitionProvider",
    "OllamaRoutineCognitionProvider",
    "OpenAICompatibleRoutineCognitionProvider",
]

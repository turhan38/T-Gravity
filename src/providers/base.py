# Abstract LLM provider interface for local backends (Ollama, OpenAI-compatible, etc.)
from abc import ABC, abstractmethod
from typing import Any, Callable, Optional


class LlmProviderError(Exception):
    """Base exception raised for local LLM provider communication or API errors."""


class BaseLlmProvider(ABC):
    """Minimal provider contract so T-Gravity can support Ollama and OpenAI-compatible local servers."""

    @abstractmethod
    def checkHealth(self) -> dict[str, Any]:
        """Checks whether the local LLM backend is reachable and returns available models."""

    @abstractmethod
    def listModels(self, timeoutSeconds: Optional[float] = None) -> list[dict[str, Any]]:
        """Returns installed/available models enriched with capability and VRAM metadata."""

    @abstractmethod
    def chatOnce(
        self,
        modelName: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        enableThinking: bool = True,
        options: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Executes a non-streaming chat completion turn."""

    @abstractmethod
    def chatStream(
        self,
        modelName: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        enableThinking: bool = True,
        onToken: Optional[Callable[[str, str], None]] = None,
        isCancelled: Optional[Callable[[], bool]] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Executes a streaming chat completion turn, emitting tokens via onToken(channel, delta)."""

    def pullModel(self, modelName: str) -> dict[str, Any]:
        """Optional model download hook (supported by Ollama; raises LlmProviderError if unsupported)."""
        raise LlmProviderError(f"❌ Model pulling is not supported by {self.__class__.__name__}.")

    def abortActiveRequests(self) -> None:
        """Best-effort immediate cancellation of any in-flight HTTP request."""
        return None

    def getRunningModels(self, timeoutSeconds: Optional[float] = None) -> list[dict[str, Any]]:
        """Optional live VRAM/RAM residency query (e.g. Ollama /api/ps)."""
        _ = timeoutSeconds
        return []

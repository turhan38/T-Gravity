# Local LLM providers package
from src.providers.base import BaseLlmProvider, LlmProviderError
from src.providers.ollamaProvider import (
    ALLOWED_BARE_TOOL_KEYS,
    DEFAULT_REPEAT_PENALTY,
    DEFAULT_TOP_P,
    HEALTH_CHECK_TIMEOUT_SECONDS,
    MODEL_PULL_TIMEOUT_SECONDS,
    MODEL_SHOW_TIMEOUT_SECONDS,
    THINKING_MODEL_HINTS,
    TOOL_MODEL_HINTS,
    OllamaClient,
    OllamaClientError,
)

OllamaProvider = OllamaClient

__all__ = [
    "BaseLlmProvider",
    "LlmProviderError",
    "OllamaProvider",
    "OllamaClient",
    "OllamaClientError",
    "HEALTH_CHECK_TIMEOUT_SECONDS",
    "MODEL_SHOW_TIMEOUT_SECONDS",
    "MODEL_PULL_TIMEOUT_SECONDS",
    "DEFAULT_TOP_P",
    "DEFAULT_REPEAT_PENALTY",
    "ALLOWED_BARE_TOOL_KEYS",
    "THINKING_MODEL_HINTS",
    "TOOL_MODEL_HINTS",
]

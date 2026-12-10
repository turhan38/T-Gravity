# Backward-compatible facade re-exporting OllamaProvider as OllamaClient
from src.providers.base import BaseLlmProvider, LlmProviderError
from src.providers.ollamaProvider import (
    ALLOWED_BARE_TOOL_KEYS,
    DEFAULT_REPEAT_PENALTY,
    DEFAULT_TOP_P,
    EMPTY_JSON_FENCE_PATTERN,
    HEALTH_CHECK_TIMEOUT_SECONDS,
    MODEL_PULL_TIMEOUT_SECONDS,
    MODEL_SHOW_TIMEOUT_SECONDS,
    THINKING_MODEL_HINTS,
    TOOL_CALL_TAG_PATTERN,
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
    "TOOL_CALL_TAG_PATTERN",
    "EMPTY_JSON_FENCE_PATTERN",
    "ALLOWED_BARE_TOOL_KEYS",
    "THINKING_MODEL_HINTS",
    "TOOL_MODEL_HINTS",
]

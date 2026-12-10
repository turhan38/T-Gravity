# Abstract base class for post-edit file validators
from abc import ABC, abstractmethod
from typing import Any, Optional


class BaseFileValidator(ABC):
    """Contract for language-specific syntax and static analysis validators."""

    @abstractmethod
    def supports(self, relPath: str) -> bool:
        """Returns True if this validator handles the given file path."""

    @abstractmethod
    def validate(self, relPath: str, codeText: str) -> dict[str, Any]:
        """Validates codeText and returns {'isValid', 'issues', 'warnings', 'summary'}."""

    def repairSyntaxError(self, codeText: str) -> Optional[str]:
        """Optional AST/parser-verified auto-repair for common LLM escaping bugs."""
        _ = codeText
        return None

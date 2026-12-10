# Post-edit validator registry supporting Python, JSON, HTML/CSS, and JS/TS
from typing import Any, Optional

from src.tools.validators.base import BaseFileValidator
from src.tools.validators.htmlCssValidator import HtmlCssValidator
from src.tools.validators.jsTsValidator import JsTsValidator
from src.tools.validators.jsonValidator import JsonValidator
from src.tools.validators.pythonValidator import (
    PythonValidator,
    appendGuiScopeRegressionWarning,
    buildSyntaxErrorPreview,
)


class ValidatorRegistry:
    """Dispatches file validation and syntax auto-repair to registered language validators."""

    def __init__(
        self,
        validators: Optional[list[BaseFileValidator]] = None,
        enabledMap: Optional[dict[str, bool]] = None,
    ) -> None:
        if validators is not None:
            self._validators = list(validators)
            return

        flags = enabledMap if isinstance(enabledMap, dict) else {}
        selected: list[BaseFileValidator] = []
        if flags.get("python", True):
            selected.append(PythonValidator())
        if flags.get("json", True):
            selected.append(JsonValidator())
        if flags.get("htmlCss", True):
            selected.append(HtmlCssValidator())
        if flags.get("javascript", True):
            selected.append(JsTsValidator())
        self._validators = selected

    def getValidator(self, relPath: str) -> Optional[BaseFileValidator]:
        pathStr = str(relPath or "")
        for validator in self._validators:
            if validator.supports(pathStr):
                return validator
        return None

    def validate(self, relPath: str, codeText: str) -> Optional[dict[str, Any]]:
        pathStr = str(relPath or "")
        validator = self.getValidator(pathStr)
        if validator is None:
            return None
        return validator.validate(pathStr, codeText)

    def validateAndRepair(self, relPath: str, codeText: str) -> tuple[str, Optional[dict[str, Any]]]:
        """Validates codeText and attempts parser-verified auto-repair if syntax is broken."""
        pathStr = str(relPath or "")
        validator = self.getValidator(pathStr)
        if validator is None:
            return (codeText, None)
        validation = validator.validate(pathStr, codeText)
        if not validation.get("isValid", True):
            repaired = validator.repairSyntaxError(codeText)
            if repaired is not None:
                return (repaired, validator.validate(pathStr, repaired))
        return (codeText, validation)


__all__ = [
    "BaseFileValidator",
    "PythonValidator",
    "JsonValidator",
    "HtmlCssValidator",
    "JsTsValidator",
    "ValidatorRegistry",
    "appendGuiScopeRegressionWarning",
    "buildSyntaxErrorPreview",
]

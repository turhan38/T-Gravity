# JSON syntax validator for workspace configuration and data files
import json
from typing import Any

from src.tools.validators.base import BaseFileValidator


class JsonValidator(BaseFileValidator):
    """Validates JSON files via stdlib json.loads with exact line/column error reporting."""

    def supports(self, relPath: str) -> bool:
        return (relPath or "").lower().endswith(".json")

    def validate(self, relPath: str, codeText: str) -> dict[str, Any]:
        _ = relPath
        try:
            json.loads(codeText)
        except json.JSONDecodeError as err:
            lineNo = err.lineno or 1
            colNo = err.colno or 1
            return {
                "isValid": False,
                "issues": [f"Line {lineNo}, Col {colNo}: {err.msg}"],
                "warnings": [],
                "summary": f"❌ JSON syntax error (Line {lineNo}, Col {colNo}: {err.msg}) — please fix it.",
            }
        except Exception as err:
            return {
                "isValid": False,
                "issues": [str(err)],
                "warnings": [],
                "summary": f"❌ JSON parse error: {err}",
            }

        return {
            "isValid": True,
            "issues": [],
            "warnings": [],
            "summary": "✅ JSON syntax verified.",
        }

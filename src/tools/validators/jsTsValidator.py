# JavaScript & TypeScript syntax validator (node --check for JS + fast bracket balance for TS)
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

from src.tools.validators.base import BaseFileValidator

JS_EXTENSIONS = (".js", ".mjs", ".cjs")
TS_EXTENSIONS = (".ts", ".tsx", ".jsx")
NODE_CHECK_TIMEOUT_SECONDS = 5


def _checkJsTsBrackets(codeText: str) -> list[str]:
    """Fast quote/comment-aware delimiter balance check for TS/TSX/JSX and fallback JS."""
    issues: list[str] = []
    stack: list[tuple[str, int]] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    inLineComment = False
    inBlockComment = False
    inQuote = ""
    escaped = False
    lineNo = 1
    i = 0
    n = len(codeText)

    while i < n:
        ch = codeText[i]
        nxt = codeText[i + 1] if i + 1 < n else ""

        if ch == "\n":
            lineNo += 1
            inLineComment = False
            if inQuote in ('"', "'"):
                inQuote = ""
            escaped = False
            i += 1
            continue

        if inLineComment:
            i += 1
            continue

        if inBlockComment:
            if ch == "*" and nxt == "/":
                inBlockComment = False
                i += 2
                continue
            i += 1
            continue

        if inQuote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == inQuote:
                inQuote = ""
            i += 1
            continue

        if ch == "/" and nxt == "/":
            inLineComment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            inBlockComment = True
            i += 2
            continue
        if ch in ('"', "'", "`"):
            inQuote = ch
            i += 1
            continue

        if ch in ("(", "[", "{"):
            stack.append((ch, lineNo))
        elif ch in pairs:
            if not stack or stack[-1][0] != pairs[ch]:
                issues.append(f"Line {lineNo}: Unexpected closing '{ch}'.")
                return issues
            stack.pop()
        i += 1

    if inBlockComment:
        issues.append(f"Line {lineNo}: Unclosed block comment '/*'.")
    elif inQuote == "`":
        issues.append(f"Line {lineNo}: Unclosed template literal '`'.")
    elif stack:
        openCh, openLine = stack[-1]
        issues.append(f"Line {openLine}: Unclosed '{openCh}'.")
    return issues


class JsTsValidator(BaseFileValidator):
    """Validates JS via `node --check` (when Node is installed) and TS/TSX/JSX via fast delimiter checks."""

    def __init__(self, nodeBinary: Optional[str] = None) -> None:
        self._nodeBinary = nodeBinary if nodeBinary is not None else shutil.which("node")

    def supports(self, relPath: str) -> bool:
        lower = (relPath or "").lower()
        return lower.endswith(JS_EXTENSIONS) or lower.endswith(TS_EXTENSIONS)

    def _runNodeCheck(self, relPath: str, codeText: str) -> Optional[dict[str, Any]]:
        if not self._nodeBinary:
            return None
        suffix = Path(relPath).suffix.lower() or ".js"
        # Node 22 `--check` silently exits 0 on ESM `.js` files outside a `"type": "module"` package;
        # checking as `.mjs` when top-level import/export is present ensures real ESM syntax validation.
        if suffix == ".js" and re.search(r"(?m)^\s*(?:import|export)\b", codeText):
            suffix = ".mjs"
        tempPath: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=suffix,
                delete=False,
            ) as tmpFile:
                tmpFile.write(codeText)
                tempPath = Path(tmpFile.name)

            completed = subprocess.run(
                [self._nodeBinary, "--check", str(tempPath)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=NODE_CHECK_TIMEOUT_SECONDS,
            )
            if completed.returncode == 0:
                return {
                    "isValid": True,
                    "issues": [],
                    "warnings": [],
                    "summary": "✅ JavaScript syntax verified (node --check).",
                }
            stderr = (completed.stderr or "").strip()
            lineMatch = re.search(r":(\d+)\b", stderr)
            errLines = [line.strip() for line in stderr.splitlines() if line.strip()]
            msgLine = next((l for l in errLines if "SyntaxError" in l), errLines[-1] if errLines else "Syntax error")
            issueText = f"Line {lineMatch.group(1)}: {msgLine}" if lineMatch else msgLine
            return {
                "isValid": False,
                "issues": [issueText],
                "warnings": [],
                "summary": f"❌ JavaScript syntax error ({issueText}) — please fix it.",
            }
        except Exception:
            return None
        finally:
            if tempPath is not None and tempPath.exists():
                try:
                    os.unlink(tempPath)
                except Exception:
                    pass

    def validate(self, relPath: str, codeText: str) -> dict[str, Any]:
        lower = (relPath or "").lower()
        if lower.endswith(JS_EXTENSIONS):
            nodeResult = self._runNodeCheck(relPath, codeText)
            if nodeResult is not None:
                return nodeResult

        bracketIssues = _checkJsTsBrackets(codeText)
        if bracketIssues:
            langLabel = "TypeScript" if lower.endswith(TS_EXTENSIONS) else "JavaScript"
            return {
                "isValid": False,
                "issues": bracketIssues[:6],
                "warnings": [],
                "summary": f"❌ {langLabel} syntax error ({'; '.join(bracketIssues[:2])}) — please fix it.",
            }

        langLabel = "TypeScript" if lower.endswith(TS_EXTENSIONS) else "JavaScript"
        return {
            "isValid": True,
            "issues": [],
            "warnings": [],
            "summary": f"✅ {langLabel} syntax verified.",
        }

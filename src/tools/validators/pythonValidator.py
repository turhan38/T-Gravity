# Python AST syntax validator, static bug checker, and over-escaped quote repair
import ast
import re
from typing import Any, Optional

from src.tools.sandbox import GUI_FRAMEWORK_TOKENS
from src.tools.validators.base import BaseFileValidator


class PythonValidator(BaseFileValidator):
    """Validates Python files via AST, flags logic anti-patterns, and heals over-escaped LLM quotes."""

    def supports(self, relPath: str) -> bool:
        return (relPath or "").lower().endswith(".py")

    def _collectIgnoredBindingNames(self, parsedTree: ast.AST) -> set[str]:
        """Collects loop targets, context bindings, except aliases, and parameters to avoid false positives."""
        ignoredNames: set[str] = set()

        def addTargetNames(targetNode: Optional[ast.AST]) -> None:
            if targetNode is None:
                return
            for subNode in ast.walk(targetNode):
                if isinstance(subNode, ast.Name):
                    ignoredNames.add(subNode.id)

        for node in ast.walk(parsedTree):
            if isinstance(node, (ast.For, ast.AsyncFor)):
                addTargetNames(node.target)
            elif isinstance(node, ast.comprehension):
                addTargetNames(node.target)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    addTargetNames(item.optional_vars)
            elif isinstance(node, ast.ExceptHandler) and isinstance(node.name, str):
                ignoredNames.add(node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                allArgs = (
                    list(node.args.posonlyargs)
                    + list(node.args.args)
                    + list(node.args.kwonlyargs)
                )
                if node.args.vararg:
                    allArgs.append(node.args.vararg)
                if node.args.kwarg:
                    allArgs.append(node.args.kwarg)
                for argNode in allArgs:
                    ignoredNames.add(argNode.arg)

        return ignoredNames

    def _checkCommandCallbacks(self, parsedTree: ast.AST) -> list[str]:
        """Detects GUI callback anti-pattern `command=self.method()` that fires immediately at startup."""
        warnings: list[str] = []
        for node in ast.walk(parsedTree):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if kw.arg != "command" or not isinstance(kw.value, ast.Call):
                    continue
                callNode = kw.value
                if not callNode.args and not callNode.keywords and isinstance(callNode.func, ast.Attribute):
                    if isinstance(callNode.func.value, ast.Name) and callNode.func.value.id == "self":
                        lineNo = getattr(callNode, "lineno", 1)
                        methodRef = f"self.{callNode.func.attr}"
                        warnings.append(
                            f"Line {lineNo}: 'command={methodRef}()' invokes the method immediately at startup; "
                            f"pass 'command={methodRef}' without parentheses."
                        )
        return warnings

    def validate(self, relPath: str, codeText: str) -> dict[str, Any]:
        """Validates Python syntax via AST and flags unused assignments and immediate callback calls."""
        try:
            parsedTree = ast.parse(codeText, filename=relPath)
        except SyntaxError as synErr:
            lineNo = synErr.lineno or 1
            return {
                "isValid": False,
                "issues": [f"Line {lineNo}: {synErr.msg}"],
                "warnings": [],
                "summary": f"❌ Python syntax error (Line {lineNo}: {synErr.msg}) — please fix it.",
            }
        except Exception as err:
            return {
                "isValid": False,
                "issues": [str(err)],
                "warnings": [],
                "summary": f"❌ Python parse error: {err}",
            }

        ignoredBindingNames = self._collectIgnoredBindingNames(parsedTree)
        storedNames: dict[str, int] = {}
        loadedNames: set[str] = set()

        for node in ast.walk(parsedTree):
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Store) and not node.id.startswith("_"):
                    if node.id not in ignoredBindingNames:
                        storedNames.setdefault(node.id, getattr(node, "lineno", 1))
                elif isinstance(node.ctx, (ast.Load, ast.Del)):
                    loadedNames.add(node.id)

        warnings: list[str] = []
        for varName, lineNo in sorted(storedNames.items(), key=lambda item: item[1]):
            if varName not in loadedNames and not varName.isupper():
                warnings.append(
                    f"Line {lineNo}: Variable '{varName}' was assigned but never read (possible logic bug)."
                )

        warnings.extend(self._checkCommandCallbacks(parsedTree))

        if (
            "literal_eval(" in codeText
            and ("'*'" in codeText or '"*"' in codeText)
            and ("'/'" in codeText or '"/"' in codeText)
        ):
            warnings.append(
                "ast.literal_eval() raises ValueError on '*' and '/' arithmetic expressions; "
                "use a safe AST BinOp evaluator or restricted character validation instead."
            )

        if warnings:
            summaryText = "⚠️ Syntax valid, but possible logic warnings found: " + "; ".join(warnings[:4])
        else:
            summaryText = "✅ Python syntax verified."

        return {
            "isValid": True,
            "issues": [],
            "warnings": warnings[:8],
            "summary": summaryText,
        }

    def repairSyntaxError(self, codeText: str) -> Optional[str]:
        """Repairs over-escaped quotes (e.g. sticky=\\\"nsew\\\") ONLY when doing so turns broken Python into valid AST."""
        if not codeText or ('\\"' not in codeText and "\\'" not in codeText and "\\n" not in codeText):
            return None

        candidates: list[str] = []
        if '\\"' in codeText:
            candidates.append(codeText.replace('\\"', '"'))
        if "\\'" in codeText:
            candidates.append(codeText.replace("\\'", "'"))
        if '\\"' in codeText and "\\'" in codeText:
            candidates.append(codeText.replace('\\"', '"').replace("\\'", "'"))
        if "\\n" in codeText:
            base = codeText.replace('\\"', '"').replace("\\'", "'")
            candidates.append(re.sub(r"\\r\\n|\\n(?=[ \t]*[\w#@'\"(\[])", "\n", base))

        for candidate in candidates:
            if candidate == codeText:
                continue
            try:
                ast.parse(candidate)
                return candidate
            except SyntaxError:
                continue
        return None


def appendGuiScopeRegressionWarning(
    validation: dict[str, Any],
    oldContent: str,
    newContent: str,
) -> None:
    """Flags unintended removal of an existing GUI framework during overwrite/edit."""
    lowerOld = oldContent.lower()
    lowerNew = newContent.lower()
    if any(tok in lowerOld for tok in GUI_FRAMEWORK_TOKENS) and not any(
        tok in lowerNew for tok in GUI_FRAMEWORK_TOKENS
    ):
        warnings = list(validation.get("warnings") or [])
        warnings.append(
            "Scope regression: existing file used a GUI framework (e.g. tkinter) which was completely "
            "removed. Preserve the existing GUI architecture unless explicitly asked to remove it."
        )
        validation["warnings"] = warnings[:8]
        if validation.get("isValid", True):
            validation["summary"] = "⚠️ Syntax valid, but possible logic warnings found: " + "; ".join(warnings[:4])


def buildSyntaxErrorPreview(codeText: str, issues: list[str]) -> str:
    """Extracts a compact numbered line window around a syntax error."""
    errLine = 1
    if issues:
        lineMatch = re.search(r"Line\s+(\d+)", issues[0])
        if lineMatch:
            errLine = max(1, int(lineMatch.group(1)))
    lines = codeText.splitlines()
    startIdx = max(1, errLine - 4)
    endIdx = min(len(lines), errLine + 5)
    return "\n".join(f"{idx}: {lines[idx - 1]}" for idx in range(startIdx, endIdx + 1))

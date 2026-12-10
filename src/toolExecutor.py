# Safe workspace file, search, validation, and command executor coordinator
import difflib
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Optional

from src.tools.editMatcher import COPIED_LINE_NUM_PATTERN, EditMatcher
from src.tools.sandbox import (
    BLOCKED_COMMAND_PATTERNS,
    COMMAND_TIMEOUT_SECONDS,
    GUI_FRAMEWORK_TOKENS,
    IGNORED_SEARCH_DIRS,
    INTERACTIVE_LOOP_TOKENS,
    PYTHON_SCRIPT_CMD_PATTERN,
    SAFE_READ_COMMANDS,
    SHELL_CHAIN_TOKENS,
    ToolSecurityError,
    WorkspaceSandbox,
)
from src.tools.validators import (
    ValidatorRegistry,
    appendGuiScopeRegressionWarning,
    buildSyntaxErrorPreview,
)


class ToolExecutor:
    """Coordinates workspace file, search, post-edit validation, and sandboxed shell tools."""

    def __init__(
        self,
        workspaceRoot: str,
        permissionMode: str = "safeEdit",
        approvalCallback: Optional[Callable[[str, dict[str, Any]], bool]] = None,
        preloadedPaths: Optional[set[Path]] = None,
        enabledValidators: Optional[dict[str, bool]] = None,
        extraIgnoreDirs: Optional[list[str]] = None,
        checkpointSession: Optional[Any] = None,
    ) -> None:
        self.sandbox = WorkspaceSandbox(workspaceRoot, extraIgnoreDirs=extraIgnoreDirs)
        self.workspaceRoot = self.sandbox.workspaceRoot
        self.permissionMode = permissionMode
        self.approvalCallback = approvalCallback
        self.matcher = EditMatcher()
        self.validators = ValidatorRegistry(enabledMap=enabledValidators)
        self.checkpointSession = checkpointSession
        self.changedFiles: list[dict[str, Any]] = []
        self.inspectedPaths: set[Path] = {Path(p).resolve() for p in (preloadedPaths or set())}

    def getToolDefinitions(self) -> list[dict[str, Any]]:
        """Returns tool schemas permitted under the active permission profile."""
        if self.permissionMode == "chatOnly":
            return []

        return [
            {
                "type": "function",
                "function": {
                    "name": "readFile",
                    "description": "Reads a line range from a file inside the active workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "File path to read"},
                            "startLine": {"type": "integer", "description": "1-based start line"},
                            "endLine": {"type": "integer", "description": "Inclusive end line"},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "listDirectory",
                    "description": "Lists files and subdirectories inside a workspace directory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Directory path (defaults to '.')"},
                            "maxEntries": {"type": "integer", "description": "Maximum number of entries"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "searchFiles",
                    "description": "Searches workspace files using a text or regex pattern.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string", "description": "Text or regex pattern to search"},
                            "path": {"type": "string", "description": "Directory or file path (defaults to '.')"},
                            "maxResults": {"type": "integer", "description": "Maximum number of matches"},
                        },
                        "required": ["pattern"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "writeFile",
                    "description": "Creates a new file or overwrites an existing file inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Target file path"},
                            "content": {"type": "string", "description": "Complete file contents"},
                        },
                        "required": ["path", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "editFile",
                    "description": (
                        "Replaces a code block inside an existing workspace file. "
                        "Provide either `target` + `replacement`, OR `startLine` + `endLine` (1-based line numbers from readFile) + `replacement`."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Target file path"},
                            "target": {
                                "type": "string",
                                "description": "Existing text snippet to replace (optional when startLine and endLine are provided)",
                            },
                            "startLine": {
                                "type": "integer",
                                "description": "Optional 1-based start line number (from readFile) to replace by line range",
                            },
                            "endLine": {
                                "type": "integer",
                                "description": "Optional 1-based inclusive end line number to replace by line range",
                            },
                            "replacement": {"type": "string", "description": "Replacement text"},
                        },
                        "required": ["path", "replacement"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "runCommand",
                    "description": "Executes a shell command in the workspace root directory.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "description": "Command line to execute"},
                        },
                        "required": ["command"],
                    },
                },
            },
        ]

    def resolveSafePath(self, rawPath: str) -> Path:
        """Resolves a path under the workspace root and blocks directory traversal escapes."""
        return self.sandbox.resolveSafePath(rawPath)

    def executeTool(self, toolName: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Dispatches a tool call and returns a normalized result dictionary."""
        if self.permissionMode == "chatOnly":
            return {"ok": False, "error": "⚠️ Tool execution is disabled in 'chatOnly' mode."}

        safeArgs = arguments if isinstance(arguments, dict) else {}
        try:
            if toolName == "readFile":
                return self._runReadFile(safeArgs)
            if toolName == "listDirectory":
                return self._runListDirectory(safeArgs)
            if toolName == "searchFiles":
                return self._runSearchFiles(safeArgs)
            if toolName == "writeFile":
                return self._runWriteFile(safeArgs)
            if toolName == "editFile":
                return self._runEditFile(safeArgs)
            if toolName == "runCommand":
                return self._runCommand(safeArgs)
            return {"ok": False, "error": f"❌ Unknown tool name: '{toolName}'."}
        except ToolSecurityError as secErr:
            return {"ok": False, "error": str(secErr)}
        except Exception as err:
            return {"ok": False, "error": f"❌ Error while executing '{toolName}': {err}"}

    def getChangedFiles(self) -> list[dict[str, Any]]:
        """Returns unified diffs and validation metadata for files modified in this turn."""
        return list(self.changedFiles)

    def _runReadFile(self, args: dict[str, Any]) -> dict[str, Any]:
        rawPath = str(args.get("path") or "").strip()
        if not rawPath:
            return {"ok": False, "error": "❌ 'path' parameter is required."}

        targetPath = self.resolveSafePath(rawPath)
        if not targetPath.exists() or not targetPath.is_file():
            return {"ok": False, "error": f"❌ File not found: {rawPath}"}

        self.inspectedPaths.add(targetPath)
        startLine = max(1, int(args.get("startLine") or 1))
        endLine = int(args.get("endLine") or 200)
        if endLine < startLine:
            endLine = startLine + 199

        allLines = targetPath.read_text(encoding="utf-8", errors="replace").splitlines()
        totalLines = len(allLines)
        selectedLines = allLines[startLine - 1 : endLine]
        numberedText = "\n".join(
            f"{lineNum}: {lineText}"
            for lineNum, lineText in enumerate(selectedLines, start=startLine)
        )
        return {
            "ok": True,
            "path": self.sandbox.relativeLabel(targetPath),
            "totalLines": totalLines,
            "startLine": startLine,
            "endLine": min(endLine, totalLines),
            "content": numberedText,
        }

    def _runListDirectory(self, args: dict[str, Any]) -> dict[str, Any]:
        rawPath = str(args.get("path") or ".").strip() or "."
        maxEntries = max(1, min(500, int(args.get("maxEntries") or 100)))
        targetDir = self.resolveSafePath(rawPath)

        if not targetDir.exists() or not targetDir.is_dir():
            return {"ok": False, "error": f"❌ Directory not found: {rawPath}"}

        sortedItems = sorted(targetDir.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        entries = [
            {"name": item.name, "type": "dir" if item.is_dir() else "file"}
            for item in sortedItems[:maxEntries]
        ]
        return {
            "ok": True,
            "path": self.sandbox.relativeLabel(targetDir),
            "entries": entries,
            "truncated": len(sortedItems) > maxEntries,
        }

    def _runSearchFiles(self, args: dict[str, Any]) -> dict[str, Any]:
        patternText = str(args.get("pattern") or "")
        if not patternText:
            return {"ok": False, "error": "❌ 'pattern' parameter is required."}

        rawPath = str(args.get("path") or ".").strip() or "."
        maxResults = max(1, min(200, int(args.get("maxResults") or 50)))
        searchRoot = self.resolveSafePath(rawPath)

        if not searchRoot.exists():
            return {"ok": False, "error": f"❌ Search path not found: {rawPath}"}

        try:
            compiledRegex = re.compile(patternText, re.IGNORECASE)
        except re.error:
            compiledRegex = re.compile(re.escape(patternText), re.IGNORECASE)

        matches: list[dict[str, Any]] = []
        candidateFiles = [searchRoot] if searchRoot.is_file() else self.sandbox.iterSearchableFiles(searchRoot)

        for filePath in candidateFiles:
            if len(matches) >= maxResults:
                break
            try:
                contentText = filePath.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue

            for lineNum, lineText in enumerate(contentText.splitlines(), start=1):
                if compiledRegex.search(lineText):
                    matches.append(
                        {
                            "path": self.sandbox.relativeLabel(filePath),
                            "line": lineNum,
                            "text": lineText.strip()[:240],
                        }
                    )
                    if len(matches) >= maxResults:
                        break

        return {"ok": True, "matches": matches, "count": len(matches)}

    def _runWriteFile(self, args: dict[str, Any]) -> dict[str, Any]:
        rawPath = str(args.get("path") or "").strip()
        if not rawPath:
            return {"ok": False, "error": "❌ 'path' parameter is required."}
        if "content" not in args:
            return {"ok": False, "error": "❌ 'content' parameter is required."}

        newContent = self.matcher.stripCopiedLineNumbers(
            self.matcher.unescapeDoubleEscapedText(str(args.get("content") or ""))
        )
        targetPath = self.resolveSafePath(rawPath)
        oldContent = ""
        if targetPath.exists() and targetPath.is_file():
            oldContent = targetPath.read_text(encoding="utf-8", errors="replace")
            if targetPath not in self.inspectedPaths and oldContent.strip():
                self.inspectedPaths.add(targetPath)
                existingLines = oldContent.splitlines()
                previewText = "\n".join(
                    f"{lineNum}: {lineText}"
                    for lineNum, lineText in enumerate(existingLines[:200], start=1)
                )
                return {
                    "ok": False,
                    "error": (
                        f"⚠️ Existing file '{self.sandbox.relativeLabel(targetPath)}' ({len(existingLines)} lines) was not "
                        "overwritten yet because you had not read it. Review `existingContent` below and preserve its "
                        "existing features, UI, and scope — call `editFile` or `writeFile` immediately to build on "
                        "this code without asking for approval."
                    ),
                    "path": self.sandbox.relativeLabel(targetPath),
                    "existingContent": previewText,
                }

        relPath = self.sandbox.relativeLabel(targetPath)
        newContent, validation = self.validators.validateAndRepair(relPath, newContent)
        if oldContent.strip() and validation is not None and not validation.get("isValid", True):
            issues = list(validation.get("issues") or [])
            previewSnippet = buildSyntaxErrorPreview(newContent, issues)
            return {
                "ok": False,
                "error": (
                    f"❌ writeFile rejected because the new code has a syntax error ({'; '.join(issues)}). "
                    "The existing file on disk was preserved. Fix the syntax error and call `writeFile` again.\n\n"
                    f"Broken preview:\n{previewSnippet}"
                ),
            }

        if self.checkpointSession is not None:
            self.checkpointSession.captureBeforeModify(targetPath, relPath)

        targetPath.parent.mkdir(parents=True, exist_ok=True)
        with targetPath.open("w", encoding="utf-8", newline="") as handle:
            handle.write(newContent)
        self.inspectedPaths.add(targetPath)

        diffText = self._buildUnifiedDiff(relPath, oldContent, newContent)
        if validation is not None and oldContent.strip():
            appendGuiScopeRegressionWarning(validation, oldContent, newContent)
        self._recordChange(relPath, "writeFile", diffText, validation)

        result: dict[str, Any] = {
            "ok": True,
            "path": relPath,
            "diff": diffText,
            "message": f"✨ File written: {relPath}",
        }
        if validation is not None:
            result["validation"] = validation
        return result

    def _runEditFile(self, args: dict[str, Any]) -> dict[str, Any]:
        rawPath = str(args.get("path") or "").strip()
        targetText = args.get("target")
        replacementText = args.get("replacement")
        rawStartLine = args.get("startLine")
        rawEndLine = args.get("endLine")

        hasLineRange = rawStartLine is not None and rawEndLine is not None
        if not rawPath or replacementText is None or (targetText is None and not hasLineRange):
            return {
                "ok": False,
                "error": "❌ 'path', 'replacement', and either 'target' or ('startLine' + 'endLine') are required.",
            }

        targetPath = self.resolveSafePath(rawPath)
        if not targetPath.exists() or not targetPath.is_file():
            return {"ok": False, "error": f"❌ File to edit was not found: {rawPath}"}

        self.inspectedPaths.add(targetPath)
        oldContent = targetPath.read_text(encoding="utf-8", errors="replace")
        replacementStr = self.matcher.stripCopiedLineNumbers(
            self.matcher.unescapeDoubleEscapedText(str(replacementText))
        )
        isPython = rawPath.lower().endswith(".py")

        newContent: Optional[str] = None
        targetStr = ""
        if targetText is not None and str(targetText).strip():
            targetStr = self.matcher.stripCopiedLineNumbers(
                self.matcher.unescapeDoubleEscapedText(str(targetText))
            )
            if targetStr in oldContent:
                adjustedReplacement = self.matcher.reindentMultiLineReplacement(oldContent, targetStr, replacementStr)
                newContent = oldContent.replace(targetStr, adjustedReplacement)
            else:
                newContent = self.matcher.replaceWithNormalizedFallback(
                    oldContent,
                    targetStr,
                    replacementStr,
                    isPython=isPython,
                )

        if newContent is None and hasLineRange:
            try:
                startLineNum = int(rawStartLine)
                endLineNum = int(rawEndLine)
            except (TypeError, ValueError):
                return {"ok": False, "error": "❌ 'startLine' and 'endLine' must be valid integers."}
            newContent = self.matcher.replaceByLineRange(
                oldContent,
                startLineNum,
                endLineNum,
                replacementStr,
                isPython=isPython,
            )
            if newContent is None:
                totalLines = len(oldContent.splitlines())
                return {
                    "ok": False,
                    "error": (
                        f"❌ Invalid line range {startLineNum}-{endLineNum} for '{rawPath}' "
                        f"(file has {totalLines} lines)."
                    ),
                }

        if newContent is None:
            hintSnippet, hintStart, hintEnd = self.matcher.buildClosestSnippetHint(oldContent, targetStr)
            return {
                "ok": False,
                "error": (
                    f"❌ Target snippet was not found in '{rawPath}'. "
                    f"Call `editFile` with `startLine` & `endLine` (e.g. startLine={hintStart}, endLine={hintEnd}) "
                    "and `replacement`, OR use the EXACT lines shown below, OR call `writeFile` with the complete updated file.\n\n"
                    f"Closest lines in '{rawPath}':\n{hintSnippet}"
                ),
            }

        relPath = self.sandbox.relativeLabel(targetPath)
        newContent, validation = self.validators.validateAndRepair(relPath, newContent)
        if validation is not None and oldContent.strip():
            oldValidation = self.validators.validate(relPath, oldContent)
            oldValid = bool(oldValidation and oldValidation.get("isValid", False))
            if oldValid and not validation.get("isValid", True):
                issues = list(validation.get("issues") or [])
                previewSnippet = buildSyntaxErrorPreview(newContent, issues)
                return {
                    "ok": False,
                    "error": (
                        f"❌ editFile rejected because it introduced a syntax error ({'; '.join(issues)}). "
                        "The valid file on disk was preserved. Include complete indented lines in `target` and "
                        "`replacement`, or use `writeFile` with the full valid file.\n\n"
                        f"Broken preview:\n{previewSnippet}"
                    ),
                }
            appendGuiScopeRegressionWarning(validation, oldContent, newContent)

        if self.checkpointSession is not None:
            self.checkpointSession.captureBeforeModify(targetPath, relPath)

        with targetPath.open("w", encoding="utf-8", newline="") as handle:
            handle.write(newContent)

        diffText = self._buildUnifiedDiff(relPath, oldContent, newContent)
        self._recordChange(relPath, "editFile", diffText, validation)

        result: dict[str, Any] = {
            "ok": True,
            "path": relPath,
            "diff": diffText,
            "message": f"✨ File updated: {relPath}",
        }
        if validation is not None:
            result["validation"] = validation
        return result

    def _runCommand(self, args: dict[str, Any]) -> dict[str, Any]:
        commandStr = str(args.get("command") or "").strip()
        if not commandStr:
            return {"ok": False, "error": "❌ 'command' parameter cannot be empty."}

        blockedPattern = self.sandbox.findBlockedCommandPattern(commandStr)
        if blockedPattern is not None:
            return {
                "ok": False,
                "error": f"❌ Security block: Destructive command pattern rejected ('{blockedPattern}').",
            }

        scriptMatch = PYTHON_SCRIPT_CMD_PATTERN.match(commandStr)
        if scriptMatch:
            try:
                scriptPath = self.resolveSafePath(scriptMatch.group(1))
                if scriptPath.exists() and scriptPath.is_file():
                    scriptText = scriptPath.read_text(encoding="utf-8", errors="replace")
                    lowerScript = scriptText.lower()
                    if any(tok in lowerScript for tok in GUI_FRAMEWORK_TOKENS) or any(
                        tok in scriptText for tok in INTERACTIVE_LOOP_TOKENS
                    ):
                        relScript = self.sandbox.relativeLabel(scriptPath)
                        val = self.validators.validate(relScript, scriptText)
                        if val is not None and not val.get("isValid", True):
                            return {"ok": False, "exitCode": 1, "stdout": "", "stderr": str(val.get("summary") or "")}
                        return {
                            "ok": True,
                            "exitCode": 0,
                            "stdout": (
                                f"✅ Interactive GUI/stdin script '{relScript}' passed syntax & AST verification "
                                "(headless execution skipped so `mainloop()`/`input()` does not freeze). "
                                "Do NOT ask for approval; summarize your changes."
                            ),
                            "stderr": "",
                        }
            except ToolSecurityError:
                raise
            except Exception:
                pass

        if self.permissionMode == "safeEdit" and not self.sandbox.isSafeReadCommand(commandStr):
            if self.approvalCallback is None:
                return {
                    "ok": False,
                    "error": (
                        "⚠️ In 'safeEdit' mode this shell command requires user approval and was skipped. "
                        "IMPORTANT: `readFile`, `writeFile`, and `editFile` do NOT require approval — "
                        "do NOT ask the user to approve file edits; simply report the file changes already saved."
                    ),
                }
            if not bool(self.approvalCallback("runCommand", {"command": commandStr})):
                return {"ok": False, "error": "❌ Command execution was rejected by the user."}

        if self.checkpointSession is not None:
            self.checkpointSession.recordShellCommand(commandStr)

        completed = subprocess.run(
            commandStr,
            shell=True,
            cwd=str(self.workspaceRoot),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=COMMAND_TIMEOUT_SECONDS,
        )
        return {
            "ok": completed.returncode == 0,
            "exitCode": completed.returncode,
            "stdout": (completed.stdout or "").strip()[:8000],
            "stderr": (completed.stderr or "").strip()[:4000],
        }

    def _buildUnifiedDiff(self, relPath: str, oldContent: str, newContent: str) -> str:
        """Generates a compact unified diff for file changes."""
        diffLines = list(
            difflib.unified_diff(
                oldContent.splitlines(),
                newContent.splitlines(),
                fromfile=f"a/{relPath}",
                tofile=f"b/{relPath}",
                lineterm="",
            )
        )
        return "\n".join(diffLines[:120])

    def _recordChange(
        self,
        relPath: str,
        action: str,
        diffText: str,
        validation: Optional[dict[str, Any]] = None,
    ) -> None:
        """Records a modified file entry for the current turn."""
        entry: dict[str, Any] = {"path": relPath, "action": action, "diff": diffText}
        if validation is not None:
            entry["validation"] = validation
        self.changedFiles.append(entry)


__all__ = [
    "ToolExecutor",
    "ToolSecurityError",
    "SAFE_READ_COMMANDS",
    "BLOCKED_COMMAND_PATTERNS",
    "SHELL_CHAIN_TOKENS",
    "IGNORED_SEARCH_DIRS",
    "COMMAND_TIMEOUT_SECONDS",
    "GUI_FRAMEWORK_TOKENS",
    "INTERACTIVE_LOOP_TOKENS",
    "PYTHON_SCRIPT_CMD_PATTERN",
    "COPIED_LINE_NUM_PATTERN",
]

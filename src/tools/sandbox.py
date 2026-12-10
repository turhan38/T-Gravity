# Workspace path boundary enforcement and shell command security policies
import os
import re
from pathlib import Path
from typing import Iterator, Optional

SAFE_READ_COMMANDS = (
    "git status",
    "git diff",
    "git log",
    "git branch",
    "dir",
    "ls",
    "pwd",
    "echo",
    "python --version",
    "node --version",
    "python -m unittest",
    "pytest",
)

BLOCKED_COMMAND_PATTERNS = (
    "rm -rf /",
    "rm -rf /*",
    "del /s /q",
    "rd /s /q",
    "format ",
    "shutdown",
    "restart-computer",
    "stop-computer",
    "remove-item -recurse -force c:\\",
    "remove-item -recurse -force /",
    "mkfs",
    "dd if=",
    ":(){",
)

SHELL_CHAIN_TOKENS = ("&&", "||", ";", "|", ">", "<", "`", "$(", "\n", "\r")
IGNORED_SEARCH_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", ".mypy_cache"}
COMMAND_TIMEOUT_SECONDS = 60
GUI_FRAMEWORK_TOKENS = ("tkinter", "customtkinter", "pyqt", "pyside", "pygame", "turtle")
INTERACTIVE_LOOP_TOKENS = (".mainloop(", "input(")
PYTHON_SCRIPT_CMD_PATTERN = re.compile(r"^\s*(?:python3?|py)\s+[\"']?([^\s\"']+\.py)[\"']?\s*$", re.IGNORECASE)


class ToolSecurityError(Exception):
    """Exception raised when an operation attempts to escape the workspace or run a blocked command."""


class WorkspaceSandbox:
    """Enforces workspace directory boundaries and shell command safety policies."""

    def __init__(self, workspaceRoot: str, extraIgnoreDirs: Optional[list[str]] = None) -> None:
        rawRoot = (workspaceRoot or "").strip()
        if not rawRoot:
            rawRoot = os.getcwd()
        self.workspaceRoot = Path(rawRoot).resolve()
        self.ignoredDirs = set(IGNORED_SEARCH_DIRS)
        if extraIgnoreDirs:
            self.ignoredDirs.update(d.strip() for d in extraIgnoreDirs if isinstance(d, str) and d.strip())

    def resolveSafePath(self, rawPath: str) -> Path:
        """Resolves a path under the workspace root and blocks directory traversal escapes."""
        cleanInput = (rawPath or ".").strip()
        candidate = Path(cleanInput)
        if not candidate.is_absolute():
            candidate = self.workspaceRoot / candidate

        resolvedTarget = candidate.resolve()
        try:
            resolvedTarget.relative_to(self.workspaceRoot)
        except ValueError as err:
            raise ToolSecurityError(
                f"❌ Security block: '{rawPath}' is outside the active workspace ({self.workspaceRoot})."
            ) from err

        return resolvedTarget

    def relativeLabel(self, targetPath: Path) -> str:
        """Returns a forward-slash relative path label inside the workspace."""
        try:
            rel = targetPath.relative_to(self.workspaceRoot)
            return "." if str(rel) == "." else rel.as_posix()
        except ValueError:
            return str(targetPath)

    def findBlockedCommandPattern(self, commandStr: str) -> Optional[str]:
        """Returns the matched destructive command pattern if blocked, otherwise None."""
        lowerCmd = (commandStr or "").lower()
        for blockedPattern in BLOCKED_COMMAND_PATTERNS:
            if blockedPattern in lowerCmd:
                return blockedPattern
        return None

    def isSafeReadCommand(self, commandStr: str) -> bool:
        """Matches read-only commands without shell chaining operators."""
        for chainToken in SHELL_CHAIN_TOKENS:
            if chainToken in commandStr:
                return False

        normalizedCmd = " ".join(commandStr.strip().lower().split())
        for safePrefix in SAFE_READ_COMMANDS:
            if normalizedCmd == safePrefix or normalizedCmd.startswith(safePrefix + " "):
                return True
        return False

    def iterSearchableFiles(self, rootDir: Path) -> Iterator[Path]:
        """Yields searchable files while skipping ignored build/cache directories."""
        for currentRoot, dirNames, fileNames in os.walk(rootDir):
            dirNames[:] = [d for d in sorted(dirNames) if d not in self.ignoredDirs]
            for fileName in sorted(fileNames):
                yield Path(currentRoot) / fileName

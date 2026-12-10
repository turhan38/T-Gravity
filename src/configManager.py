# Shared configuration and state management module for T-Gravity
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

# Default configuration constants
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL_NAME = "gemma4:e4b"
DEFAULT_PERMISSION_MODE = "safeEdit"
DEFAULT_ROUTING_MODE = "manual"
DEFAULT_TIMEOUT_SECONDS = 240
DEFAULT_MAX_ITERATIONS = 12
DEFAULT_CONTEXT_LENGTH = 16384
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_THINKING_CHARS = 1200
DEFAULT_MAX_THINKING_SECONDS = 40
DEFAULT_THINKING_STYLE = "concise"
DEFAULT_MICRO_STEP_MODE = "auto"

MIN_CONTEXT_LENGTH = 2048
MAX_CONTEXT_LENGTH = 131072
MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 2.0
MIN_THINKING_CHARS = 400
MAX_THINKING_CHARS = 20000
MIN_THINKING_SECONDS = 10
MAX_THINKING_SECONDS = 300

VALID_PERMISSION_MODES = ("chatOnly", "safeEdit", "fullAgent")
VALID_ROUTING_MODES = ("manual", "alwaysLocal", "smartAuto")
VALID_THINKING_STYLES = ("concise", "detailed")
VALID_MICRO_STEP_MODES = ("auto", "on", "off")

CONFIG_FILE_NAME = "localAiConfig.json"
HISTORY_FILE_NAME = "panelHistory.json"
HISTORIES_DIR_NAME = "histories"
ACTIVE_WORKSPACE_FILE_NAME = "activeWorkspace.json"
LIVE_HOOK_TASK_FILE_NAME = "liveHookTask.json"
HOOK_CANCEL_FLAG_FILE_NAME = "cancelHookTask.flag"
ACTIVE_HOOK_OWNER_FILE_NAME = "activeHookOwner.json"
DEFAULT_PLUGIN_DIR_NAME = "t-gravity"
MAX_RECENT_WORKSPACES = 10


def normalizeWorkspacePathKey(workspacePath: str) -> str:
    """Normalizes a workspace directory path for deterministic hashing and comparison."""
    clean = (workspacePath or "").strip()
    if not clean:
        return ""
    try:
        resolved = str(Path(clean).resolve())
    except Exception:
        resolved = clean
    normalized = resolved.replace("\\", "/").rstrip("/")
    if os.name == "nt":
        return normalized.lower()
    return normalized


def computeWorkspaceHash(workspacePath: str) -> str:
    """Computes a stable 16-char hash for isolating per-workspace history and checkpoints."""
    key = normalizeWorkspacePathKey(workspacePath)
    if not key:
        return ""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


class ConfigError(Exception):
    """Custom exception raised for configuration validation or storage errors."""


class ConfigManager:
    """Manages shared settings persisted between the PreInvocation hook and the MCP server."""

    def __init__(self, dataDir: Optional[str] = None) -> None:
        # Resolve and initialize the persistent plugin data directory
        try:
            resolvedDir = self._resolveDataDir(dataDir)
            self.dataDir = Path(resolvedDir)
            self.dataDir.mkdir(parents=True, exist_ok=True)
            self.configFilePath = self.dataDir / CONFIG_FILE_NAME
        except Exception as err:
            raise ConfigError(f"❌ Failed to prepare configuration directory: {err}") from err

    def _resolveDataDir(self, explicitDataDir: Optional[str]) -> str:
        """Resolves the data directory from explicit argument, environment variable, or default path."""
        if explicitDataDir and explicitDataDir.strip():
            return explicitDataDir.strip()

        pluginDataEnv = os.environ.get("PLUGIN_DATA", "").strip()
        if pluginDataEnv:
            return pluginDataEnv

        localAiDataEnv = os.environ.get("LOCAL_AI_DATA_DIR", "").strip()
        if localAiDataEnv:
            return localAiDataEnv

        defaultDir = Path.home() / ".gemini" / "config" / "plugins" / DEFAULT_PLUGIN_DIR_NAME / "data"
        return str(defaultDir)

    def getDefaultConfig(self) -> dict[str, Any]:
        """Returns a fresh copy of the default T-Gravity configuration dictionary."""
        return {
            "ollamaBaseUrl": DEFAULT_OLLAMA_URL,
            "activeModel": DEFAULT_MODEL_NAME,
            "isLocalModeEnabled": False,
            "permissionMode": DEFAULT_PERMISSION_MODE,
            "routingMode": DEFAULT_ROUTING_MODE,
            "enableThinking": True,
            "thinkingStyle": DEFAULT_THINKING_STYLE,
            "maxThinkingChars": DEFAULT_MAX_THINKING_CHARS,
            "maxThinkingSeconds": DEFAULT_MAX_THINKING_SECONDS,
            "microStepMode": DEFAULT_MICRO_STEP_MODE,
            "contextLength": DEFAULT_CONTEXT_LENGTH,
            "temperature": DEFAULT_TEMPERATURE,
            "maxIterations": DEFAULT_MAX_ITERATIONS,
            "requestTimeoutSeconds": DEFAULT_TIMEOUT_SECONDS,
            "defaultWorkspacePath": "",
        }

    def loadConfig(self) -> dict[str, Any]:
        """Reads the configuration file from disk and safely merges with defaults."""
        defaultConfig = self.getDefaultConfig()
        try:
            if not self.configFilePath.exists():
                return defaultConfig

            rawText = self.configFilePath.read_text(encoding="utf-8")
            if not rawText.strip():
                return defaultConfig

            parsedData = json.loads(rawText)
            if not isinstance(parsedData, dict):
                return defaultConfig

            mergedConfig = dict(defaultConfig)
            for keyName, defaultValue in defaultConfig.items():
                if keyName in parsedData:
                    candidateValue = parsedData[keyName]
                    if self._isValidField(keyName, candidateValue):
                        mergedConfig[keyName] = self._normalizeField(keyName, candidateValue, defaultValue)
            return mergedConfig
        except Exception:
            # Fall back to defaults on corrupted JSON so the editor workflow never crashes
            return defaultConfig

    def saveConfig(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Validates updates and atomically writes the configuration file to disk."""
        if not isinstance(updates, dict):
            raise ConfigError("❌ Configuration updates must be a dictionary.")

        currentConfig = self.loadConfig()
        nextConfig = dict(currentConfig)

        for keyName, rawValue in updates.items():
            if keyName not in nextConfig:
                continue
            self._validateUpdateField(keyName, rawValue)
            nextConfig[keyName] = self._normalizeField(keyName, rawValue, nextConfig[keyName])

        # Atomic write prevents partial reads during concurrent hook and MCP access
        try:
            serializedJson = json.dumps(nextConfig, ensure_ascii=False, indent=2)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.dataDir),
                prefix="cfg_",
                suffix=".tmp",
                delete=False,
            ) as tempFile:
                tempFile.write(serializedJson)
                tempFilePath = Path(tempFile.name)

            os.replace(str(tempFilePath), str(self.configFilePath))
            return nextConfig
        except ConfigError:
            raise
        except Exception as err:
            raise ConfigError(f"❌ Failed to save configuration to disk: {err}") from err

    def getHistoryFilePath(self, workspacePath: str = "") -> Path:
        """Returns the per-workspace chat history path (or legacy global path when workspacePath is empty)."""
        wsHash = computeWorkspaceHash(workspacePath)
        if wsHash:
            return self.dataDir / HISTORIES_DIR_NAME / f"{wsHash}.json"
        return self.dataDir / HISTORY_FILE_NAME

    def getActiveWorkspaceFilePath(self) -> Path:
        """Returns the file recording the most recently active workspace and recent workspace list."""
        return self.dataDir / ACTIVE_WORKSPACE_FILE_NAME

    def loadWorkspaceRegistry(self) -> dict[str, Any]:
        """Loads the last active workspace, timestamp, and deduplicated list of existing recent workspaces."""
        regPath = self.getActiveWorkspaceFilePath()
        empty = {"activeWorkspace": "", "recentWorkspaces": [], "updatedAt": 0.0}
        if not regPath.exists():
            return empty
        try:
            raw = json.loads(regPath.read_text(encoding="utf-8", errors="replace"))
            if not isinstance(raw, dict):
                return empty
            activeWs = str(raw.get("activeWorkspace") or "").strip()
            if activeWs and not Path(activeWs).exists():
                activeWs = ""
            recentRaw = raw.get("recentWorkspaces")
            recent: list[str] = []
            seenKeys: set[str] = set()
            if isinstance(recentRaw, list):
                for item in recentRaw:
                    candidate = str(item or "").strip()
                    if not candidate or not Path(candidate).exists():
                        continue
                    key = normalizeWorkspacePathKey(candidate)
                    if key and key not in seenKeys:
                        seenKeys.add(key)
                        recent.append(candidate)
            if activeWs:
                activeKey = normalizeWorkspacePathKey(activeWs)
                if activeKey not in seenKeys:
                    recent.insert(0, activeWs)
            return {
                "activeWorkspace": activeWs or (recent[0] if recent else ""),
                "recentWorkspaces": recent[:MAX_RECENT_WORKSPACES],
                "updatedAt": float(raw.get("updatedAt") or 0.0),
            }
        except Exception:
            return empty

    def recordActiveWorkspace(self, workspacePath: str) -> dict[str, Any]:
        """Atomically records the active workspace and prepends it to recentWorkspaces."""
        clean = (workspacePath or "").strip()
        if not clean:
            return self.loadWorkspaceRegistry()
        try:
            resolvedObj = Path(clean).resolve()
            if not resolvedObj.exists() or not resolvedObj.is_dir():
                return self.loadWorkspaceRegistry()
            resolvedStr = str(resolvedObj)
        except Exception:
            return self.loadWorkspaceRegistry()

        current = self.loadWorkspaceRegistry()
        targetKey = normalizeWorkspacePathKey(resolvedStr)
        nextRecent = [resolvedStr]
        for existing in current.get("recentWorkspaces") or []:
            if normalizeWorkspacePathKey(existing) != targetKey:
                nextRecent.append(existing)
        nextRecent = nextRecent[:MAX_RECENT_WORKSPACES]

        payload = {
            "activeWorkspace": resolvedStr,
            "recentWorkspaces": nextRecent,
            "updatedAt": time.time(),
        }
        regPath = self.getActiveWorkspaceFilePath()
        tempPath: Optional[Path] = None
        try:
            regPath.parent.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(payload, ensure_ascii=False, indent=2)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(regPath.parent),
                prefix="ws_",
                suffix=".tmp",
                delete=False,
            ) as tmpFile:
                tmpFile.write(serialized)
                tempPath = Path(tmpFile.name)
            for attempt in range(5):
                try:
                    os.replace(str(tempPath), str(regPath))
                    tempPath = None
                    break
                except (OSError, PermissionError):
                    if attempt < 4:
                        time.sleep(0.02)
        except Exception:
            pass
        finally:
            if tempPath is not None and tempPath.exists():
                try:
                    tempPath.unlink()
                except Exception:
                    pass
        return {"activeWorkspace": resolvedStr, "recentWorkspaces": nextRecent}

    def getLiveHookTaskFilePath(self) -> Path:
        """Returns the file path used to stream live PreInvocation hook progress to the side panel."""
        return self.dataDir / LIVE_HOOK_TASK_FILE_NAME

    def getHookCancelFlagPath(self) -> Path:
        """Returns the flag file path written by the side panel to cancel a running main-chat hook task."""
        return self.dataDir / HOOK_CANCEL_FLAG_FILE_NAME

    def getActiveHookOwnerPath(self) -> Path:
        """Returns the file recording which main-chat hook run is the newest (older runs must yield)."""
        return self.dataDir / ACTIVE_HOOK_OWNER_FILE_NAME

    def _validateUpdateField(self, keyName: str, rawValue: Any) -> None:
        """Strictly validates user or UI configuration updates."""
        if keyName == "permissionMode" and rawValue not in VALID_PERMISSION_MODES:
            allowedText = ", ".join(VALID_PERMISSION_MODES)
            raise ConfigError(f"❌ Invalid permission mode: '{rawValue}'. Allowed values: {allowedText}")

        if keyName == "routingMode" and rawValue not in VALID_ROUTING_MODES:
            allowedText = ", ".join(VALID_ROUTING_MODES)
            raise ConfigError(f"❌ Invalid routing mode: '{rawValue}'. Allowed values: {allowedText}")

        if keyName == "thinkingStyle" and rawValue not in VALID_THINKING_STYLES:
            allowedText = ", ".join(VALID_THINKING_STYLES)
            raise ConfigError(f"❌ Invalid thinking style: '{rawValue}'. Allowed values: {allowedText}")

        if keyName == "microStepMode" and rawValue not in VALID_MICRO_STEP_MODES:
            allowedText = ", ".join(VALID_MICRO_STEP_MODES)
            raise ConfigError(f"❌ Invalid micro-step mode: '{rawValue}'. Allowed values: {allowedText}")

        if keyName == "ollamaBaseUrl":
            if not isinstance(rawValue, str) or not rawValue.strip().startswith(("http://", "https://")):
                raise ConfigError("❌ Ollama server URL must start with 'http://' or 'https://'.")

        if keyName == "activeModel":
            if not isinstance(rawValue, str) or not rawValue.strip():
                raise ConfigError("❌ Active model name cannot be empty.")

        if keyName in ("maxIterations", "requestTimeoutSeconds"):
            if not isinstance(rawValue, int) or isinstance(rawValue, bool) or rawValue < 1:
                raise ConfigError(f"❌ '{keyName}' must be an integer greater than or equal to 1.")

        if keyName == "contextLength":
            if (
                not isinstance(rawValue, int)
                or isinstance(rawValue, bool)
                or rawValue < MIN_CONTEXT_LENGTH
                or rawValue > MAX_CONTEXT_LENGTH
            ):
                raise ConfigError(
                    f"❌ Context length must be an integer between {MIN_CONTEXT_LENGTH} and {MAX_CONTEXT_LENGTH}."
                )

        if keyName == "temperature":
            if (
                not isinstance(rawValue, (int, float))
                or isinstance(rawValue, bool)
                or float(rawValue) < MIN_TEMPERATURE
                or float(rawValue) > MAX_TEMPERATURE
            ):
                raise ConfigError(
                    f"❌ Temperature must be between {MIN_TEMPERATURE} and {MAX_TEMPERATURE}."
                )

        if keyName == "maxThinkingChars":
            if (
                not isinstance(rawValue, int)
                or isinstance(rawValue, bool)
                or rawValue < MIN_THINKING_CHARS
                or rawValue > MAX_THINKING_CHARS
            ):
                raise ConfigError(
                    f"❌ maxThinkingChars must be an integer between {MIN_THINKING_CHARS} and {MAX_THINKING_CHARS}."
                )

        if keyName == "maxThinkingSeconds":
            if (
                not isinstance(rawValue, int)
                or isinstance(rawValue, bool)
                or rawValue < MIN_THINKING_SECONDS
                or rawValue > MAX_THINKING_SECONDS
            ):
                raise ConfigError(
                    f"❌ maxThinkingSeconds must be an integer between {MIN_THINKING_SECONDS} and {MAX_THINKING_SECONDS}."
                )

    def _isValidField(self, keyName: str, rawValue: Any) -> bool:
        """Checks whether a field loaded from disk is valid."""
        try:
            if keyName in ("isLocalModeEnabled", "enableThinking"):
                return isinstance(rawValue, bool)
            if keyName == "defaultWorkspacePath":
                return isinstance(rawValue, str)
            self._validateUpdateField(keyName, rawValue)
            return True
        except ConfigError:
            return False

    def _normalizeField(self, keyName: str, rawValue: Any, fallbackValue: Any) -> Any:
        """Sanitizes and normalizes configuration field values."""
        if keyName == "ollamaBaseUrl" and isinstance(rawValue, str):
            return rawValue.strip().rstrip("/")
        if keyName in ("activeModel", "defaultWorkspacePath") and isinstance(rawValue, str):
            return rawValue.strip()
        if keyName in ("isLocalModeEnabled", "enableThinking"):
            return bool(rawValue)
        if keyName in ("maxIterations", "requestTimeoutSeconds", "contextLength", "maxThinkingChars", "maxThinkingSeconds"):
            return int(rawValue)
        if keyName == "temperature":
            return round(float(rawValue), 3)
        if rawValue is None:
            return fallbackValue
        return rawValue

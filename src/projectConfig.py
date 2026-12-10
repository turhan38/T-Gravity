# Per-workspace .tgravity.json configuration loader and merger
import json
from pathlib import Path
from typing import Any

from src.configManager import (
    MAX_CONTEXT_LENGTH,
    MAX_TEMPERATURE,
    MIN_CONTEXT_LENGTH,
    MIN_TEMPERATURE,
    VALID_MICRO_STEP_MODES,
    VALID_THINKING_STYLES,
)

PROJECT_CONFIG_FILE_NAME = ".tgravity.json"
DEFAULT_VERIFY_TIMEOUT_SECONDS = 30
DEFAULT_VERIFY_MAX_RETRIES = 2
MAX_VERIFY_COMMANDS = 5
VALID_VALIDATOR_KEYS = ("python", "json", "htmlCss", "javascript")


class ProjectConfigLoader:
    """Loads optional per-workspace .tgravity.json overrides and verify commands safely."""

    def loadForWorkspace(self, workspacePath: str) -> dict[str, Any]:
        """Reads <workspace>/.tgravity.json and returns normalized project settings (fail-safe on missing/invalid JSON)."""
        defaultSettings: dict[str, Any] = {
            "found": False,
            "configOverrides": {},
            "ignoreDirs": [],
            "validators": {key: True for key in VALID_VALIDATOR_KEYS},
            "verify": {
                "enabled": False,
                "commands": [],
                "timeoutSeconds": DEFAULT_VERIFY_TIMEOUT_SECONDS,
                "maxAutoFixRetries": DEFAULT_VERIFY_MAX_RETRIES,
            },
            "repoMap": {
                "enabled": True,
                "maxTokens": None,
            },
        }
        cleanWorkspace = (workspacePath or "").strip()
        if not cleanWorkspace:
            return defaultSettings

        cfgPath = Path(cleanWorkspace) / PROJECT_CONFIG_FILE_NAME
        if not cfgPath.exists() or not cfgPath.is_file():
            return defaultSettings

        try:
            rawData = json.loads(cfgPath.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            return defaultSettings

        if not isinstance(rawData, dict):
            return defaultSettings

        overrides: dict[str, Any] = {}
        rawModel = rawData.get("model") or rawData.get("activeModel")
        if isinstance(rawModel, str) and rawModel.strip():
            overrides["activeModel"] = rawModel.strip()

        rawMicro = rawData.get("microStepMode")
        if isinstance(rawMicro, str) and rawMicro.strip() in VALID_MICRO_STEP_MODES:
            overrides["microStepMode"] = rawMicro.strip()

        rawThinkStyle = rawData.get("thinkingStyle")
        if isinstance(rawThinkStyle, str) and rawThinkStyle.strip() in VALID_THINKING_STYLES:
            overrides["thinkingStyle"] = rawThinkStyle.strip()

        rawCtx = rawData.get("contextLength")
        if isinstance(rawCtx, int) and not isinstance(rawCtx, bool) and MIN_CONTEXT_LENGTH <= rawCtx <= MAX_CONTEXT_LENGTH:
            overrides["contextLength"] = rawCtx

        rawTemp = rawData.get("temperature")
        if isinstance(rawTemp, (int, float)) and not isinstance(rawTemp, bool) and MIN_TEMPERATURE <= float(rawTemp) <= MAX_TEMPERATURE:
            overrides["temperature"] = round(float(rawTemp), 3)

        ignoreDirs: list[str] = []
        rawIgnore = rawData.get("ignoreDirs")
        if isinstance(rawIgnore, list):
            ignoreDirs = [str(item).strip() for item in rawIgnore if isinstance(item, str) and item.strip()]

        validators = {key: True for key in VALID_VALIDATOR_KEYS}
        rawValidators = rawData.get("validators")
        if isinstance(rawValidators, dict):
            for key in VALID_VALIDATOR_KEYS:
                if key in rawValidators and isinstance(rawValidators[key], bool):
                    validators[key] = rawValidators[key]

        verifyCfg = dict(defaultSettings["verify"])
        rawVerify = rawData.get("verify")
        if isinstance(rawVerify, dict):
            rawCommands = rawVerify.get("commands")
            commands: list[str] = []
            if isinstance(rawCommands, list):
                commands = [
                    str(cmd).strip()
                    for cmd in rawCommands
                    if isinstance(cmd, str) and cmd.strip()
                ][:MAX_VERIFY_COMMANDS]
            verifyCfg["commands"] = commands
            if isinstance(rawVerify.get("enabled"), bool):
                verifyCfg["enabled"] = bool(rawVerify["enabled"]) and bool(commands)
            else:
                verifyCfg["enabled"] = bool(commands)

            rawTimeout = rawVerify.get("timeoutSeconds")
            if isinstance(rawTimeout, int) and not isinstance(rawTimeout, bool) and 5 <= rawTimeout <= 300:
                verifyCfg["timeoutSeconds"] = rawTimeout

            rawRetries = rawVerify.get("maxAutoFixRetries")
            if isinstance(rawRetries, int) and not isinstance(rawRetries, bool) and 0 <= rawRetries <= 4:
                verifyCfg["maxAutoFixRetries"] = rawRetries

        repoMapCfg = dict(defaultSettings["repoMap"])
        rawRepoMap = rawData.get("repoMap")
        if isinstance(rawRepoMap, dict):
            if isinstance(rawRepoMap.get("enabled"), bool):
                repoMapCfg["enabled"] = rawRepoMap["enabled"]
            rawMaxTok = rawRepoMap.get("maxTokens")
            if isinstance(rawMaxTok, int) and not isinstance(rawMaxTok, bool) and 300 <= rawMaxTok <= 8000:
                repoMapCfg["maxTokens"] = rawMaxTok

        return {
            "found": True,
            "configOverrides": overrides,
            "ignoreDirs": ignoreDirs,
            "validators": validators,
            "verify": verifyCfg,
            "repoMap": repoMapCfg,
        }

    def mergeIntoConfig(self, baseConfig: dict[str, Any], projectSettings: dict[str, Any]) -> dict[str, Any]:
        """Returns a new config dict with per-workspace overrides applied without mutating global config."""
        merged = dict(baseConfig or {})
        overrides = projectSettings.get("configOverrides")
        if isinstance(overrides, dict):
            merged.update(overrides)
        return merged

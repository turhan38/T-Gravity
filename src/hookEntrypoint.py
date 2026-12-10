# Antigravity PreInvocation hook entrypoint for T-Gravity (0 Cloud Quota Guard)
import json
import os
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

# Add plugin/project root to sys.path regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.configManager import (
    ConfigError,
    ConfigManager,
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_MAX_THINKING_CHARS,
    DEFAULT_MAX_THINKING_SECONDS,
    DEFAULT_MICRO_STEP_MODE,
    DEFAULT_THINKING_STYLE,
    VALID_MICRO_STEP_MODES,
    VALID_PERMISSION_MODES,
    VALID_ROUTING_MODES,
)
from src.localAgentEngine import LocalAgentEngine, resolveMicroStepActive
from src.messageRouter import MessageRouter
from src.ollamaClient import OllamaClient
from src.projectConfig import ProjectConfigLoader
from src.taskSessionManager import TaskSessionManager
from src.tools.checkpointManager import CheckpointManager
from src.tools.repoMapper import RepoMapper
from src.transcriptParser import LOCAL_REPLY_END, LOCAL_REPLY_MARKER, LOCAL_REPLY_START, TranscriptParser


def _configureUtf8Streams() -> None:
    """Prevents locale encoding crashes on Windows stdio streams."""
    try:
        if hasattr(sys.stdin, "reconfigure"):
            sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _buildInjectTerminateResponse(markdownText: str) -> dict[str, Any]:
    """
    Stops cloud model invocation and injects the local response into the conversation.
    NOTE: `metadata` is intentionally omitted because Antigravity's protojson hook parser
    rejects/panics on `metadata` in PreInvocationHookResult (failing open to cloud).
    """
    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": markdownText,
                }
            }
        ],
        "terminationBehavior": "terminate",
    }


def _resolveWorkspacePath(hookPayload: dict[str, Any], config: dict[str, Any]) -> str:
    """Resolves the active workspace root directory from the hook payload or config."""
    workspacePaths = hookPayload.get("workspacePaths")
    if isinstance(workspacePaths, list):
        for candidate in workspacePaths:
            textPath = str(candidate or "").strip()
            if textPath and Path(textPath).exists():
                return textPath

    cwdPath = str(hookPayload.get("cwd") or "").strip()
    if cwdPath and Path(cwdPath).exists():
        return cwdPath

    defaultPath = str(config.get("defaultWorkspacePath") or "").strip()
    if defaultPath and Path(defaultPath).exists():
        return defaultPath

    return os.getcwd()


def _handleControlCommand(
    decision: dict[str, Any],
    configManager: ConfigManager,
    router: MessageRouter,
    ollamaClientFactory: Any = None,
    workspacePath: str = "",
) -> str:
    """Processes !local control commands and returns a Markdown status report."""
    command = decision.get("command", "")
    arg = str(decision.get("arg") or "").strip()
    config = configManager.loadConfig()

    if command == "help":
        return router.getHelpMarkdown()

    if command == "on":
        updated = configManager.saveConfig({"isLocalModeEnabled": True})
        return (
            f"🟢 **T-Gravity Local Mode ENABLED (`{updated['activeModel']}` · 0 Cloud Quota).**\n\n"
            "All subsequent chat messages will run locally on Ollama without touching the cloud model.\n"
            "Use `!cloud <message>` for a one-shot cloud request or `!local off` to return to normal mode."
        )

    if command == "off":
        configManager.saveConfig({"isLocalModeEnabled": False})
        return "⚪ **T-Gravity Local Mode DISABLED.** Messages will route to Antigravity cloud models."

    if command == "think":
        currentStyle = str(config.get("thinkingStyle") or DEFAULT_THINKING_STYLE)
        if not arg:
            currentState = "On" if config.get("enableThinking", True) else "Off"
            return (
                f"🧠 Reasoning (`thinking`) mode: **{currentState}** (style: `{currentStyle}`)\n"
                "Change via: `!local think on`, `!local think off`, `!local think concise`, or `!local think detailed`"
            )
        if arg in ("concise", "detailed"):
            updated = configManager.saveConfig({"thinkingStyle": arg, "enableThinking": True})
            styleDesc = "short telegraphic Chain-of-Draft notes" if arg == "concise" else "full deep reasoning"
            return f"🧠 Reasoning style set to **`{updated['thinkingStyle']}`** ({styleDesc})."
        updated = configManager.saveConfig({"enableThinking": arg == "on"})
        stateLabel = "ENABLED" if updated["enableThinking"] else "DISABLED"
        return f"🧠 Reasoning (`thinking`) mode **{stateLabel}** (style: `{updated['thinkingStyle']}`)."

    if command == "microstep":
        currentMode = str(config.get("microStepMode") or DEFAULT_MICRO_STEP_MODE)
        if not arg:
            isActive, reasonText = resolveMicroStepActive(str(config.get("activeModel") or ""), currentMode)
            modesText = ", ".join(f"`{m}`" for m in VALID_MICRO_STEP_MODES)
            activeBadge = "🟢 Active" if isActive else "⚪ Inactive"
            return (
                f"🧩 Micro-Step Thinking Loop: `{currentMode}` ({activeBadge} for `{config['activeModel']}` — {reasonText})\n"
                f"Valid modes: {modesText} (`auto` enables micro-steps for ≤ 9B models; use `on` to enable for large models or `off` to disable)."
            )
        try:
            updated = configManager.saveConfig({"microStepMode": arg})
            isActive, reasonText = resolveMicroStepActive(
                str(updated.get("activeModel") or ""),
                str(updated.get("microStepMode") or DEFAULT_MICRO_STEP_MODE),
            )
            activeBadge = "🟢 Active" if isActive else "⚪ Inactive"
            return (
                f"🧩 Micro-Step Thinking Loop updated: `{updated['microStepMode']}` "
                f"({activeBadge} for `{updated['activeModel']}` — {reasonText})."
            )
        except ConfigError as err:
            return str(err)

    if command == "model":
        if not arg:
            return f"🤖 Active local model: `{config['activeModel']}`\nSwitch via: `!local model <modelName>`"
        updated = configManager.saveConfig({"activeModel": arg})
        return f"🤖 Active local model updated: `{updated['activeModel']}`"

    if command == "mode":
        if not arg:
            modes = ", ".join(f"`{m}`" for m in VALID_PERMISSION_MODES)
            return f"🛡️ Current permission profile: `{config['permissionMode']}`\nValid profiles: {modes}"
        try:
            updated = configManager.saveConfig({"permissionMode": arg})
            return f"🛡️ Permission profile updated: `{updated['permissionMode']}`"
        except ConfigError as err:
            return str(err)

    if command == "route":
        if not arg:
            routes = ", ".join(f"`{r}`" for r in VALID_ROUTING_MODES)
            return f"🔀 Current routing mode: `{config['routingMode']}`\nValid modes: {routes}"
        try:
            updated = configManager.saveConfig({"routingMode": arg})
            return f"🔀 Routing mode updated: `{updated['routingMode']}`"
        except ConfigError as err:
            return str(err)

    if command in ("undo", "checkpoints", "restore", "rewind"):
        effectiveWs = (workspacePath or "").strip() or str(config.get("defaultWorkspacePath") or "").strip() or os.getcwd()
        cpManager = CheckpointManager(workspaceRoot=effectiveWs, dataDir=str(configManager.dataDir))
        if command == "undo":
            res = cpManager.undoLatestTurn()
            return str(res.get("summary") or res.get("error") or "❌ Undo failed.")
        if command == "rewind":
            if not arg:
                return "ℹ️ Usage: `!local rewind <checkpointId>`\nRun `!local checkpoints` to view available turn IDs."
            res = cpManager.rewindToCheckpoint(arg.split()[0])
            return str(res.get("summary") or res.get("error") or "❌ Rewind failed.")
        if command == "restore":
            if not arg:
                return "ℹ️ Usage: `!local restore <checkpointId>` (or `!local restore <id> --chain`)\nRun `!local checkpoints` to view available IDs."
            argParts = arg.split()
            targetId = argParts[0]
            if "--chain" in argParts[1:]:
                res = cpManager.rewindToCheckpoint(targetId)
            else:
                res = cpManager.restoreCheckpoint(targetId)
            return str(res.get("summary") or res.get("error") or "❌ Restore failed.")
        # checkpoints list
        items = cpManager.listCheckpoints(limit=15, includeRedo=True)
        if not items:
            return "ℹ️ No checkpoints saved yet for this workspace. Checkpoints are created automatically when T-Gravity modifies files."
        lines = ["### 📌 Workspace Checkpoints\n"]
        for item in items:
            cpId = item.get("id", "")
            kindBadge = "↪️ redo" if item.get("kind") == "redo_safety" else "📌 turn"
            statusLabel = str(item.get("status") or "completed")
            revBadge = " · *(reverted)*" if item.get("reverted") else ""
            fCount = int(item.get("fileCount") or 0)
            preview = str(item.get("promptPreview") or "").strip()
            previewPart = f" — {preview}" if preview else ""
            lines.append(f"- `{cpId}` [{kindBadge} · {statusLabel} · {fCount} file(s)]{revBadge}{previewPart}")
        lines.append("\nUse `!local undo` for the latest turn, `!local restore <id>` for a single checkpoint, or `!local rewind <id>` to chain-rewind.")
        return "\n".join(lines)

    if command == "map":
        effectiveWs = (workspacePath or "").strip() or str(config.get("defaultWorkspacePath") or "").strip() or os.getcwd()
        projSettings = ProjectConfigLoader().loadForWorkspace(effectiveWs)
        repoCfg = projSettings.get("repoMap") if isinstance(projSettings.get("repoMap"), dict) else {}
        mapper = RepoMapper(
            workspaceRoot=effectiveWs,
            dataDir=str(configManager.dataDir),
            extraIgnoreDirs=projSettings.get("ignoreDirs"),
        )
        ctxLen = int(config.get("contextLength") or DEFAULT_CONTEXT_LENGTH)
        mapRes = mapper.buildRepoMap(maxTokens=repoCfg.get("maxTokens"), contextLength=ctxLen)
        if not mapRes["text"]:
            return f"ℹ️ No supported source files found to map in `{effectiveWs}`."
        return (
            f"### 🗺️ T-Gravity Repository Map (`{Path(effectiveWs).name}`)\n\n"
            f"- **Indexed Source Files:** `{mapRes['includedFiles']}/{mapRes['fileCount']}` (eligible: `{mapRes['totalEligible']}`)\n"
            f"- **Estimated Size:** `~{mapRes['estimatedTokens']}` tokens (`3.0 chars/tok`)\n\n"
            f"{mapRes['text']}"
        )

    if ollamaClientFactory is not None:
        ollamaClient = ollamaClientFactory(config)
    else:
        ollamaClient = OllamaClient(
            baseUrl=config["ollamaBaseUrl"],
            timeoutSeconds=int(config.get("requestTimeoutSeconds") or 240),
        )
    health = ollamaClient.checkHealth()

    if command == "models":
        if not health["isOnline"]:
            return f"{health['message']}\n\nServer URL: `{config['ollamaBaseUrl']}`"
        models = health["models"]
        if not models:
            return "📦 Ollama is running, but no models are installed (`ollama pull qwen3.5:4b`)."
        sortedModels = sorted(
            models,
            key=lambda m: (not bool(m.get("supportsThinking")), int(m.get("sizeBytes") or 0), str(m.get("name") or "")),
        )
        lines = ["### 📦 Installed Ollama Models (Thinking-First)\n"]
        for item in sortedModels:
            activeTag = " ✅ *(active)*" if item["name"] == config["activeModel"] else ""
            sizeGb = item["sizeBytes"] / (1024 ** 3) if item["sizeBytes"] else 0.0
            metaParts: list[str] = [f"{sizeGb:.1f} GB"]
            if item.get("parameterSize"):
                metaParts.append(str(item["parameterSize"]))
            if item.get("supportsThinking"):
                metaParts.append("🧠 Thinking")
            if item.get("supportsTools"):
                metaParts.append("🛠️ Tools")
            if item.get("vramTier"):
                metaParts.append(f"⚡ {item['vramTier']}")
            lines.append(f"- `{item['name']}` ({' · '.join(metaParts)}){activeTag}")
        lines.append(
            "\n> 💡 **Thinking-First Tip:** Compact `🧠 Thinking` models (`qwen3.5:4b`, `qwen3:4b`) plan before editing "
            "and stay 100% on 4–6 GB GPUs — often outperforming larger non-thinking coder models."
        )
        return "\n".join(lines)

    # status command
    localStatusBadge = "🟢 ON" if config["isLocalModeEnabled"] else "⚪ OFF"
    maxThinkChars = config.get("maxThinkingChars", DEFAULT_MAX_THINKING_CHARS)
    maxThinkSecs = config.get("maxThinkingSeconds", DEFAULT_MAX_THINKING_SECONDS)
    thinkStyle = str(config.get("thinkingStyle") or DEFAULT_THINKING_STYLE)
    microMode = str(config.get("microStepMode") or DEFAULT_MICRO_STEP_MODE)
    microActive, microReason = resolveMicroStepActive(str(config.get("activeModel") or ""), microMode)
    microBadge = "🟢 Active" if microActive else "⚪ Inactive"
    return (
        "### 🤖 T-Gravity Status (Ollama)\n\n"
        f"- **Ollama Connection:** {health['message']}\n"
        f"- **Server URL:** `{config['ollamaBaseUrl']}`\n"
        f"- **Local Mode:** {localStatusBadge}\n"
        f"- **Active Model:** `{config['activeModel']}`\n"
        f"- **Permission Profile:** `{config['permissionMode']}`\n"
        f"- **Context Window (`num_ctx`):** `{config.get('contextLength', DEFAULT_CONTEXT_LENGTH)}`\n"
        f"- **Temperature:** `{config.get('temperature', 0.2)}`\n"
        f"- **Thinking Mode:** `{'On' if config.get('enableThinking', True) else 'Off'}` "
        f"(style: `{thinkStyle}` · budget: `{maxThinkChars}` chars / `{maxThinkSecs}s`)\n"
        f"- **Micro-Step Loop:** `{microMode}` ({microBadge} — {microReason})"
    )


def _formatLocalAgentMarkdown(result: dict[str, Any], isLocalModeEnabled: bool = False) -> str:
    """Formats the local agent result into clean Markdown for the Antigravity chat stream."""
    modelName = result.get("model") or "ollama"
    lines: list[str] = [
        f"🤖 **T-Gravity Local Response (`{modelName}` · 0 Cloud Quota)**",
        LOCAL_REPLY_MARKER,
        LOCAL_REPLY_START,
    ]

    if result.get("ok"):
        lines.append(str(result.get("reply") or ""))
    else:
        errorMsg = str(result.get("error") or "❌ An unknown error occurred.")
        lines.append(errorMsg)
        if result.get("reply"):
            lines.append("\n" + str(result["reply"]))

    lines.append(LOCAL_REPLY_END)

    toolLogs = result.get("toolLogs") or []
    if toolLogs:
        lines.append("\n---\n**🛠️ Local Tools Used:**")
        for item in toolLogs:
            lines.append(f"- {item.get('summary')}")

    changedFiles = result.get("changedFiles") or []
    if changedFiles:
        lines.append("\n**📝 Modified Files:**")
        for fileChange in changedFiles:
            relPath = fileChange.get("path", "")
            diffText = (fileChange.get("diff") or "").strip()
            lines.append(f"- `{relPath}`")
            if diffText:
                lines.append(f"\n```diff\n{diffText}\n```")

    checkpointId = str(result.get("checkpointId") or "").strip()
    if checkpointId:
        lines.append(f"\n📌 **Checkpoint:** `{checkpointId}` — Revert anytime with `!local undo` or `!local restore {checkpointId}`.")

    if isLocalModeEnabled:
        lines.append(
            "\n---\n*💡 Persistent Local Mode is ON (0 cloud quota). Disable with `!local off`, "
            "or use `!cloud <prompt>` for one cloud turn.*"
        )
    lines.append(
        "\n*⚡ Tip: Open the **🤖 T-Gravity** side panel to watch `!local` responses stream live token-by-token or stop a running task.*"
    )

    return "\n".join(lines)


def _writeHookOwner(ownerPath: Path, hookTaskId: str) -> None:
    """Records the newest main-chat hook run so older concurrent runs can detect they are stale."""
    try:
        ownerPath.parent.mkdir(parents=True, exist_ok=True)
        ownerPath.write_text(json.dumps({"taskId": hookTaskId, "startedAt": time.time()}), encoding="utf-8")
    except Exception:
        pass


def _readHookOwner(ownerPath: Path) -> str:
    """Returns the taskId of the newest main-chat hook run, or '' if unknown/unreadable."""
    try:
        data = json.loads(ownerPath.read_text(encoding="utf-8"))
        return str(data.get("taskId") or "") if isinstance(data, dict) else ""
    except Exception:
        return ""


def _writeLiveHookState(livePath: Path, state: dict[str, Any]) -> None:
    """Atomically writes live hook progress JSON for the side panel watcher with Windows lock retries."""
    tempPath: Path | None = None
    try:
        livePath.parent.mkdir(parents=True, exist_ok=True)
        snapshot = dict(state)
        snapshot["updatedAt"] = time.time()
        serialized = json.dumps(snapshot, ensure_ascii=False)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(livePath.parent),
            prefix="hooklive_",
            suffix=".tmp",
            delete=False,
        ) as tempFile:
            tempFile.write(serialized)
            tempPath = Path(tempFile.name)

        for attempt in range(5):
            try:
                os.replace(str(tempPath), str(livePath))
                tempPath = None
                break
            except (OSError, PermissionError):
                if attempt < 4:
                    time.sleep(0.015)
    except Exception:
        pass
    finally:
        if tempPath is not None and tempPath.exists():
            try:
                tempPath.unlink()
            except Exception:
                pass


def _appendHookTurnToHistory(
    configManager: ConfigManager,
    userPrompt: str,
    result: dict[str, Any],
    workspacePath: str = "",
) -> None:
    """Appends completed main-chat !local turns to the active workspace's panel history."""
    try:
        sessionManager = TaskSessionManager(configManager=configManager)
        historyList = sessionManager.loadHistory(workspacePath=workspacePath)
        nowTs = time.time()
        historyList.append(
            {
                "id": str(uuid.uuid4()),
                "role": "user",
                "source": "mainChat",
                "content": userPrompt,
                "createdAt": nowTs,
            }
        )
        assistantContent = str(result.get("reply") or "")
        if not result.get("ok") and result.get("error"):
            errText = str(result["error"])
            assistantContent = f"{errText}\n\n{assistantContent}".strip() if assistantContent else errText
        historyList.append(
            {
                "id": str(uuid.uuid4()),
                "role": "assistant",
                "source": "mainChat",
                "content": assistantContent,
                "thinking": str(result.get("thinking") or ""),
                "toolLogs": list(result.get("toolLogs") or []),
                "changedFiles": list(result.get("changedFiles") or []),
                "model": str(result.get("model") or ""),
                "checkpointId": str(result.get("checkpointId") or ""),
                "createdAt": nowTs,
            }
        )
        sessionManager.saveHistory(historyList, workspacePath=workspacePath)
    except Exception:
        pass


def processHookPayload(
    hookPayload: dict[str, Any],
    dataDir: str = "",
    ollamaClientFactory: Any = None,
) -> dict[str, Any]:
    """Processes the PreInvocation hook JSON payload and returns the Antigravity hook output."""
    configManager = ConfigManager(dataDir=dataDir or None)
    config = configManager.loadConfig()
    router = MessageRouter(config)

    rawInvocationNum = hookPayload.get("invocationNum", 0)
    invocationNum = int(rawInvocationNum) if rawInvocationNum is not None else 0
    transcriptPath = str(hookPayload.get("transcriptPath") or "").strip()
    rawUserInput = str(hookPayload.get("lastUserInput") or "")

    # Track the active workspace reported by Antigravity on every user turn (even cloud turns)
    if invocationNum == 0:
        reportedWsPaths = hookPayload.get("workspacePaths")
        reportedWs = ""
        if isinstance(reportedWsPaths, list):
            for candidate in reportedWsPaths:
                textPath = str(candidate or "").strip()
                if textPath and Path(textPath).exists():
                    reportedWs = textPath
                    break
        if not reportedWs:
            cwdCandidate = str(hookPayload.get("cwd") or "").strip()
            if cwdCandidate and Path(cwdCandidate).exists():
                reportedWs = cwdCandidate
        if reportedWs:
            configManager.recordActiveWorkspace(reportedWs)

    decision = router.parseRouteDecision(rawUserInput=rawUserInput, invocationNum=invocationNum)

    if decision["action"] == "passToCloud":
        return {}

    if decision["action"] == "command":
        cmdWorkspace = _resolveWorkspacePath(hookPayload, config)
        markdown = _handleControlCommand(
            decision,
            configManager,
            router,
            ollamaClientFactory=ollamaClientFactory,
            workspacePath=cmdWorkspace,
        )
        return _buildInjectTerminateResponse(markdown)

    # Local AI execution path
    workspacePath = _resolveWorkspacePath(hookPayload, config)
    historyMessages = (
        TranscriptParser().parseTranscript(transcriptPath, maxMessages=4, maxCharsPerMessage=800)
        if transcriptPath
        else []
    )

    # Avoid duplicating the latest user prompt if it is already recorded in transcript.jsonl
    userPrompt = str(decision.get("prompt") or "").strip()
    if historyMessages and historyMessages[-1].get("role") == "user":
        if historyMessages[-1].get("content", "").strip() == userPrompt:
            historyMessages = historyMessages[:-1]

    if ollamaClientFactory is not None:
        ollamaClient = ollamaClientFactory(config)
    else:
        ollamaClient = OllamaClient(
            baseUrl=config["ollamaBaseUrl"],
            timeoutSeconds=int(config.get("requestTimeoutSeconds") or 240),
        )

    hookConfig = dict(config)
    hookConfig["maxIterations"] = min(max(1, int(config.get("maxIterations") or 12)), 8)

    livePath = configManager.getLiveHookTaskFilePath()
    cancelFlagPath = configManager.getHookCancelFlagPath()
    ownerPath = configManager.getActiveHookOwnerPath()
    try:
        if cancelFlagPath.exists():
            cancelFlagPath.unlink()
    except Exception:
        pass

    hookTaskId = f"hook-{uuid.uuid4()}"
    # Claim ownership: any older still-running hook (e.g. a reverted/abandoned message) sees this and stops itself
    _writeHookOwner(ownerPath, hookTaskId)

    liveState: dict[str, Any] = {
        "taskId": hookTaskId,
        "pid": os.getpid(),
        "source": "mainChat",
        "prompt": userPrompt,
        "workspacePath": workspacePath,
        "model": str(hookConfig.get("activeModel") or ""),
        "status": "running",
        "replyText": "",
        "thinkingText": "",
        "toolLogs": [],
        "changedFiles": [],
        "pendingApproval": None,
        "error": "",
        "metrics": {},
    }
    throttleState = {"flushTs": 0.0, "cancelTs": 0.0, "cancelled": False, "superseded": False}

    def isSuperseded() -> bool:
        if throttleState["superseded"]:
            return True
        ownerId = _readHookOwner(ownerPath)
        if ownerId and ownerId != hookTaskId:
            throttleState["superseded"] = True
            throttleState["cancelled"] = True
            return True
        return False

    def flushLiveState() -> None:
        if not isSuperseded():
            _writeLiveHookState(livePath, liveState)

    flushLiveState()

    def onHookEvent(eventData: dict[str, Any]) -> None:
        if throttleState["cancelled"]:
            return
        eventType = eventData.get("type")
        forceFlush = False
        if eventType == "token":
            channel = eventData.get("channel")
            delta = str(eventData.get("text") or "")
            if channel == "thinking":
                liveState["thinkingText"] += delta
            else:
                liveState["replyText"] += delta
        elif eventType == "iterationStart":
            if int(eventData.get("iteration") or 1) > 1:
                # Reset per-iteration text so retries/follow-up turns do not glue onto prior pre-tool chatter
                liveState["replyText"] = ""
            forceFlush = True
        elif eventType == "stepContentFinalized":
            liveState["replyText"] = str(eventData.get("content") or "")
            forceFlush = True
        elif eventType == "toolStart":
            liveState["toolLogs"].append(
                {
                    "toolName": eventData.get("toolName"),
                    "arguments": eventData.get("arguments"),
                    "ok": None,
                    "summary": f"⏳ Running {eventData.get('toolName')}...",
                }
            )
            forceFlush = True
        elif eventType == "toolEnd":
            logEntry = eventData.get("log")
            if isinstance(logEntry, dict):
                if liveState["toolLogs"] and liveState["toolLogs"][-1].get("ok") is None:
                    liveState["toolLogs"][-1] = logEntry
                else:
                    liveState["toolLogs"].append(logEntry)
            forceFlush = True
        elif eventType == "metrics":
            metricsObj = eventData.get("metrics")
            if isinstance(metricsObj, dict):
                liveState["metrics"] = dict(metricsObj)
                forceFlush = True

        nowMono = time.monotonic()
        if forceFlush or (nowMono - throttleState["flushTs"]) >= 0.3:
            throttleState["flushTs"] = nowMono
            flushLiveState()

    def isHookCancelled() -> bool:
        if throttleState["cancelled"]:
            return True
        nowMono = time.monotonic()
        if (nowMono - throttleState["cancelTs"]) < 0.2:
            return False
        throttleState["cancelTs"] = nowMono
        try:
            if cancelFlagPath.exists():
                throttleState["cancelled"] = True
                try:
                    cancelFlagPath.unlink()
                except Exception:
                    pass
                return True
        except Exception:
            pass
        return False

    stopWatcherEvent = threading.Event()

    def _watchHookCancelFlag() -> None:
        while not stopWatcherEvent.wait(timeout=0.35):
            try:
                if isSuperseded():
                    ollamaClient.abortActiveRequests()
                    return
                if cancelFlagPath.exists():
                    throttleState["cancelled"] = True
                    try:
                        cancelFlagPath.unlink()
                    except Exception:
                        pass
                    ollamaClient.abortActiveRequests()
                    return
                # Self-heal: if an older yielding hook briefly overwrote the live file, restore ours
                liveData = json.loads(livePath.read_text(encoding="utf-8")) if livePath.exists() else None
                if isinstance(liveData, dict) and liveData.get("taskId") != hookTaskId:
                    flushLiveState()
            except Exception:
                pass

    cancelWatcherThread = threading.Thread(target=_watchHookCancelFlag, daemon=True)
    cancelWatcherThread.start()

    engine = LocalAgentEngine(ollamaClient=ollamaClient, config=hookConfig)
    result: dict[str, Any] = {}
    raisedErr = ""
    try:
        result = engine.runAgentTurn(
            userPrompt=userPrompt,
            workspacePath=workspacePath,
            historyMessages=historyMessages,
            onEvent=onHookEvent,
            isCancelled=isHookCancelled,
            useStream=True,
            softDeadlineSeconds=300.0,
            checkpointDataDir=str(configManager.dataDir),
        )
    except Exception as exc:
        raisedErr = str(exc)
        raise
    finally:
        stopWatcherEvent.set()
        superseded = isSuperseded()
        if superseded:
            # A newer request owns the live state and history now; never touch them from this stale run
            pass
        elif result:
            errStr = str(result.get("error") or "")
            isCancelledFinal = bool(throttleState["cancelled"] or "Stopped by user" in errStr)
            if isCancelledFinal:
                liveState["status"] = "cancelled"
            elif result.get("ok"):
                liveState["status"] = "completed"
            else:
                liveState["status"] = "error"
            liveState["error"] = errStr
            if result.get("reply"):
                liveState["replyText"] = str(result["reply"])
            if result.get("thinking"):
                liveState["thinkingText"] = str(result["thinking"])
            if result.get("toolLogs"):
                liveState["toolLogs"] = list(result["toolLogs"])
            if isinstance(result.get("metrics"), dict) and result["metrics"]:
                liveState["metrics"] = dict(result["metrics"])
            liveState["changedFiles"] = list(result.get("changedFiles") or [])
            liveState["checkpointId"] = str(result.get("checkpointId") or "")
            if isCancelledFinal:
                liveState["status"] = "cancelled"
                try:
                    if livePath.exists():
                        livePath.unlink()
                except Exception:
                    _writeLiveHookState(livePath, liveState)
            else:
                _writeLiveHookState(livePath, liveState)
            if not isCancelledFinal and (result.get("ok") or result.get("reply")):
                _appendHookTurnToHistory(configManager, userPrompt, result, workspacePath=workspacePath)
        else:
            liveState["status"] = "error"
            liveState["error"] = raisedErr or "❌ Main-chat hook failed unexpectedly."
            _writeLiveHookState(livePath, liveState)

    if throttleState["superseded"]:
        return _buildInjectTerminateResponse(
            "⏹ *This earlier local request was superseded by a newer message and stopped.*"
        )

    formattedMarkdown = _formatLocalAgentMarkdown(
        result=result,
        isLocalModeEnabled=bool(config.get("isLocalModeEnabled", False)),
    )
    return _buildInjectTerminateResponse(formattedMarkdown)


def _writeHookTelemetry(invocationNum: int, outputPayload: dict[str, Any], elapsedMs: int, errorText: str = "") -> None:
    """Logs minimal hook execution telemetry without storing user prompt contents."""
    try:
        logDir = Path(os.environ.get("PLUGIN_DATA", "").strip() or (PROJECT_ROOT / "data"))
        logDir.mkdir(parents=True, exist_ok=True)
        logPath = logDir / "hookDebug.log"
        if logPath.exists() and logPath.stat().st_size > 256 * 1024:
            logPath.unlink()
        entry = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "invocationNum": invocationNum,
            "terminated": outputPayload.get("terminationBehavior") == "terminate",
            "elapsedMs": elapsedMs,
        }
        if errorText:
            entry["error"] = errorText[:300]
        with logPath.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def main() -> None:
    """Reads the Antigravity hook payload from stdin, processes it, and writes one JSON object to stdout."""
    _configureUtf8Streams()
    startTs = time.time()
    invocationNum = 0
    errorText = ""
    try:
        rawStdin = sys.stdin.read()
        hookPayload = json.loads(rawStdin) if rawStdin.strip() else {}
        if not isinstance(hookPayload, dict):
            hookPayload = {}
        rawInv = hookPayload.get("invocationNum", 0)
        invocationNum = int(rawInv) if rawInv is not None else 0
        outputPayload = processHookPayload(hookPayload)
    except Exception as err:
        errorText = str(err)
        print(f"❌ [T-Gravity Hook] Unexpected error: {err}", file=sys.stderr)
        outputPayload = _buildInjectTerminateResponse(
            f"❌ **T-Gravity Hook Error:** Request could not be processed (`{err}`)."
        )

    elapsedMs = int((time.time() - startTs) * 1000)
    _writeHookTelemetry(invocationNum, outputPayload, elapsedMs, errorText)

    sys.stdout.write(json.dumps(outputPayload, ensure_ascii=False))
    sys.stdout.flush()


if __name__ == "__main__":
    main()

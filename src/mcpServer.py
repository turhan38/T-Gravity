# Antigravity MCP v2 server for T-Gravity (Side Pane + Sidebar MCP App · Zero Cloud Leakage)
import asyncio
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote, urlparse

# Add plugin/project root to sys.path regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mcp import types
from mcp.server.mcpserver import Context, MCPServer

from src.configManager import ConfigError, ConfigManager, normalizeWorkspacePathKey
from src.localAgentEngine import LocalAgentEngine
from src.ollamaClient import OllamaClient, OllamaClientError
from src.taskSessionManager import TaskSessionManager
from src.tools.checkpointManager import CheckpointManager

APP_RESOURCE_URI = "ui://t-gravity/app.html"

PANE_ENTRYPOINTS_META = {
    "ui": {"resourceUri": APP_RESOURCE_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "🤖 T-Gravity"},
            {"type": "global", "title": "🤖 T-Gravity"},
        ]
    },
}

# Hidden from cloud models; only the embedded MCP App iframe may invoke these tools
APP_ONLY_META = {"ui": {"visibility": ["app"]}}


def _configureUtf8Streams() -> None:
    """Ensures stdio MCP streams use UTF-8 on Windows."""
    try:
        if hasattr(sys.stdin, "reconfigure"):
            sys.stdin.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _fileUriToLocalPath(uriStr: str) -> str:
    """Converts a file:// URI (including Windows file:///C:/... forms) into a resolved local directory path."""
    raw = (uriStr or "").strip()
    if not raw:
        return ""
    try:
        if raw.lower().startswith("file://"):
            parsed = urlparse(raw)
            decoded = unquote(parsed.path or "")
            if os.name == "nt" and len(decoded) >= 3 and decoded[0] == "/" and decoded[2] == ":":
                decoded = decoded[1:]
            if parsed.netloc and parsed.netloc.lower() != "localhost":
                decoded = f"//{parsed.netloc}{decoded}"
            candidate = Path(decoded)
        else:
            candidate = Path(raw)
        resolved = candidate.resolve()
        if resolved.exists() and resolved.is_dir():
            return str(resolved)
    except Exception:
        pass
    return ""


def _resolveAppHtmlPath() -> Path:
    """Resolves the path to the single-file bundled MCP App HTML document."""
    envPath = os.environ.get("LOCAL_AI_APP_HTML", "").strip()
    if envPath:
        return Path(envPath)
    return PROJECT_ROOT / "ui" / "dist" / "tGravityApp.html"


def _buildFallbackHtml(reason: str) -> str:
    """Returns a friendly HTML fallback if the UI bundle has not been built yet."""
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<title>T-Gravity</title></head><body style='font-family:sans-serif;padding:16px;'>"
        "<h3>⚠️ T-Gravity UI Not Built Yet</h3>"
        f"<p>{reason}</p></body></html>"
    )


def createMcpServer(
    dataDir: Optional[str] = None,
    ollamaClientFactory: Any = None,
) -> MCPServer:
    """Creates and configures the T-Gravity MCP v2 server with its UI resource and app-only tools."""
    configManager = ConfigManager(dataDir=dataDir)
    sessionManager = TaskSessionManager(
        configManager=configManager,
        ollamaClientFactory=ollamaClientFactory,
    )
    server = MCPServer("t-gravity")
    psCache: dict[str, Any] = {"ts": 0.0, "models": []}
    rootsCache: dict[str, Any] = {"ts": 0.0, "workspace": ""}

    async def detectHostWorkspaceFromContext(ctx: Optional[Context], force: bool = False) -> str:
        """Queries the MCP host via roots/list to discover the exact workspace currently open in Antigravity."""
        if ctx is None:
            return ""
        nowMono = time.monotonic()
        if not force and (nowMono - float(rootsCache["ts"])) < 2.0:
            return str(rootsCache["workspace"] or "")
        try:
            session = getattr(ctx, "session", None)
            if session is None or not hasattr(session, "list_roots"):
                return ""
            rootsResult = await asyncio.wait_for(session.list_roots(), timeout=1.5)
            rootsList = getattr(rootsResult, "roots", None) or []
            for rootItem in rootsList:
                localDir = _fileUriToLocalPath(str(getattr(rootItem, "uri", "") or ""))
                if localDir:
                    rootsCache["ts"] = nowMono
                    rootsCache["workspace"] = localDir
                    configManager.recordActiveWorkspace(localDir)
                    return localDir
        except Exception:
            pass
        rootsCache["ts"] = nowMono
        return ""

    def buildClient(config: dict[str, Any]) -> OllamaClient:
        if ollamaClientFactory is not None:
            return ollamaClientFactory(config)
        return OllamaClient(
            baseUrl=config["ollamaBaseUrl"],
            timeoutSeconds=int(config.get("requestTimeoutSeconds") or 240),
        )

    def getCachedRunningModels() -> list[dict[str, Any]]:
        nowMono = time.monotonic()
        if (nowMono - float(psCache["ts"])) >= 2.0:
            try:
                cfg = configManager.loadConfig()
                psCache["models"] = buildClient(cfg).getRunningModels(timeoutSeconds=1.5)
            except Exception:
                pass
            psCache["ts"] = nowMono
        return list(psCache["models"])

    def resolveEffectiveWorkspace(explicitWorkspace: str = "", config: Optional[dict[str, Any]] = None) -> str:
        cfg = config if isinstance(config, dict) else configManager.loadConfig()
        cleanExplicit = (explicitWorkspace or "").strip()
        if cleanExplicit and Path(cleanExplicit).exists():
            return str(Path(cleanExplicit).resolve())
        registry = configManager.loadWorkspaceRegistry()
        regActive = str(registry.get("activeWorkspace") or "").strip()
        if regActive and Path(regActive).exists():
            return regActive
        defaultWs = str(cfg.get("defaultWorkspacePath") or "").strip()
        if defaultWs and Path(defaultWs).exists():
            return str(Path(defaultWs).resolve())
        return os.getcwd()

    def buildCheckpointMap(workspacePath: str) -> dict[str, dict[str, Any]]:
        cleanWs = (workspacePath or "").strip()
        if not cleanWs:
            return {}
        try:
            return CheckpointManager(
                workspaceRoot=cleanWs,
                dataDir=str(configManager.dataDir),
            ).getUiCheckpointMap()
        except Exception:
            return {}

    def buildStateSnapshot(workspacePath: str = "") -> dict[str, Any]:
        config = configManager.loadConfig()
        client = buildClient(config)
        health = client.checkHealth()
        activeWs = resolveEffectiveWorkspace(workspacePath, config)
        registry = configManager.loadWorkspaceRegistry()
        recentList = list(registry.get("recentWorkspaces") or [])
        if activeWs:
            activeKey = normalizeWorkspacePathKey(activeWs)
            if not any(normalizeWorkspacePathKey(p) == activeKey for p in recentList):
                recentList.insert(0, activeWs)
        return {
            "config": config,
            "health": health,
            "history": sessionManager.loadHistory(workspacePath=activeWs),
            "activeWorkspace": activeWs,
            "recentWorkspaces": recentList,
            "workspaceUpdatedAt": float(registry.get("updatedAt") or 0.0),
            "activeExternalTask": sessionManager.getLiveExternalTask(workspacePath=activeWs),
            "checkpointMap": buildCheckpointMap(activeWs),
        }

    @server.resource(
        APP_RESOURCE_URI,
        name="t-gravity-app",
        title="🤖 T-Gravity (Local Ollama)",
        description="Embedded local AI control and streaming chat interface for Antigravity",
        mime_type="text/html;profile=mcp-app",
        meta={"ui": {"prefersBorder": False}},
    )
    def getAppHtmlResource() -> str:
        """Returns the single-file HTML bundle for the T-Gravity MCP App."""
        htmlPath = _resolveAppHtmlPath()
        try:
            if not htmlPath.exists():
                return _buildFallbackHtml(f"❌ UI HTML bundle not found: {htmlPath}")
            content = htmlPath.read_text(encoding="utf-8")
            return content if content.strip() else _buildFallbackHtml("❌ UI HTML bundle is empty.")
        except Exception as err:
            return _buildFallbackHtml(f"❌ Failed to read UI HTML bundle: {err}")

    @server.tool(
        name="openLocalAiPanel",
        title="🤖 T-Gravity",
        description=(
            "Only call this when the user explicitly asks to open the T-Gravity local AI panel. "
            "Do NOT call this to ask questions, write code, or delegate tasks."
        ),
        meta=PANE_ENTRYPOINTS_META,
    )
    async def openLocalAiPanel(workspacePath: str = "", ctx: Optional[Context] = None) -> types.CallToolResult:
        """Invoked from the side pane '+' menu or left sidebar (accepts empty `{}`)."""
        try:
            detectedWs = workspacePath.strip() or await detectHostWorkspaceFromContext(ctx, force=True)
            snapshot = buildStateSnapshot(workspacePath=detectedWs)
            healthMsg = snapshot["health"]["message"]
            summaryText = (
                f"🤖 T-Gravity panel is ready.\n"
                f"Status: {healthMsg}\n"
                f"Active Model: {snapshot['config']['activeModel']}\n"
                f"Local Mode: {'ON' if snapshot['config']['isLocalModeEnabled'] else 'OFF'}"
            )
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=summaryText)],
                structured_content=snapshot,
            )
        except Exception as err:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"❌ Failed to initialize panel state: {err}")],
                structured_content={"error": str(err)},
                is_error=True,
            )

    @server.tool(
        name="appGetState",
        description="Returns current configuration, Ollama health status, and chat history for the UI.",
        meta=APP_ONLY_META,
    )
    async def appGetState(workspacePath: str = "", ctx: Optional[Context] = None) -> types.CallToolResult:
        try:
            detectedWs = workspacePath.strip() or await detectHostWorkspaceFromContext(ctx, force=True)
            snapshot = buildStateSnapshot(workspacePath=detectedWs)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="✅ State refreshed.")],
                structured_content=snapshot,
            )
        except Exception as err:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"❌ Failed to read state: {err}")],
                structured_content={"ok": False, "error": str(err)},
                is_error=True,
            )

    @server.tool(
        name="appUpdateConfig",
        description="Validates and saves configuration updates submitted from the UI.",
        meta=APP_ONLY_META,
    )
    def appUpdateConfig(updates: dict[str, Any]) -> types.CallToolResult:
        try:
            updatedConfig = configManager.saveConfig(updates)
            client = buildClient(updatedConfig)
            health = client.checkHealth()
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="💾 Settings saved.")],
                structured_content={"ok": True, "config": updatedConfig, "health": health},
            )
        except ConfigError as err:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=str(err))],
                structured_content={"ok": False, "error": str(err)},
                is_error=True,
            )
        except Exception as err:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"❌ Failed to update settings: {err}")],
                structured_content={"ok": False, "error": str(err)},
                is_error=True,
            )

    @server.tool(
        name="appPullModel",
        description="Pulls the requested Ollama model and activates it.",
        meta=APP_ONLY_META,
    )
    def appPullModel(modelName: str) -> types.CallToolResult:
        try:
            cleanModel = (modelName or "").strip()
            config = configManager.loadConfig()
            client = buildClient(config)
            pullResult = client.pullModel(cleanModel)
            updatedConfig = configManager.saveConfig({"activeModel": cleanModel})
            health = client.checkHealth()
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=pullResult["message"])],
                structured_content={
                    "ok": True,
                    "message": pullResult["message"],
                    "config": updatedConfig,
                    "health": health,
                },
            )
        except (OllamaClientError, ConfigError) as err:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=str(err))],
                structured_content={"ok": False, "error": str(err)},
                is_error=True,
            )
        except Exception as err:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"❌ Failed to pull model: {err}")],
                structured_content={"ok": False, "error": str(err)},
                is_error=True,
            )

    @server.tool(
        name="appStartChatTask",
        description="Starts a streaming local Ollama agent task in the background.",
        meta=APP_ONLY_META,
    )
    def appStartChatTask(prompt: str, workspacePath: str = "") -> types.CallToolResult:
        result = sessionManager.startTask(prompt=prompt, workspacePath=workspacePath)
        isError = not bool(result.get("ok"))
        msg = "▶ Local agent started." if not isError else str(result.get("error"))
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=msg)],
            structured_content=result,
            is_error=isError,
        )

    @server.tool(
        name="appGetLiveHookTask",
        description="Checks for a live streaming main-chat !local hook task and detects workspace switches.",
        meta=APP_ONLY_META,
    )
    async def appGetLiveHookTask(workspacePath: str = "", ctx: Optional[Context] = None) -> types.CallToolResult:
        try:
            hostWs = await detectHostWorkspaceFromContext(ctx, force=False)
            registry = configManager.loadWorkspaceRegistry()
            registryWs = str(registry.get("activeWorkspace") or "").strip()
            wsUpdatedAt = float(registry.get("updatedAt") or 0.0)
            detectedWs = hostWs or registryWs
            effectiveWs = resolveEffectiveWorkspace(workspacePath or detectedWs) if (workspacePath or detectedWs) else ""
            liveTask = sessionManager.getLiveExternalTask(workspacePath=effectiveWs)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="ok")],
                structured_content={
                    "ok": True,
                    "task": liveTask,
                    "detectedWorkspace": detectedWs,
                    "workspaceUpdatedAt": wsUpdatedAt,
                },
            )
        except Exception as err:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"❌ Failed to read live hook task: {err}")],
                structured_content={"ok": False, "task": None, "detectedWorkspace": "", "workspaceUpdatedAt": 0.0},
                is_error=True,
            )

    @server.tool(
        name="appPollChatTask",
        description="Polls live streaming tokens, tool logs, and approval prompts for a running task.",
        meta=APP_ONLY_META,
    )
    def appPollChatTask(taskId: str) -> types.CallToolResult:
        taskState = sessionManager.getTaskState(taskId)
        runningModels = getCachedRunningModels()
        if taskState is None:
            if str(taskId).startswith("hook-"):
                # Old hook was either superseded by a newer main-chat hook or cleanly cancelled
                newerHook = sessionManager.getLiveExternalTask()
                if newerHook is not None:
                    return types.CallToolResult(
                        content=[types.TextContent(type="text", text=f"Status: {newerHook['status']}")],
                        structured_content={
                            "ok": True,
                            "task": newerHook,
                            "runningModels": runningModels,
                            "superseded": True,
                        },
                    )
                cancelledPlaceholder = {
                    "taskId": taskId,
                    "source": "mainChat",
                    "prompt": "",
                    "model": "",
                    "status": "cancelled",
                    "replyText": "",
                    "thinkingText": "",
                    "toolLogs": [],
                    "changedFiles": [],
                    "pendingApproval": None,
                    "error": "",
                }
                return types.CallToolResult(
                    content=[types.TextContent(type="text", text="Status: cancelled")],
                    structured_content={
                        "ok": True,
                        "task": cancelledPlaceholder,
                        "runningModels": runningModels,
                    },
                )
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="❌ Task not found.")],
                structured_content={"ok": False, "error": "❌ Task not found."},
                is_error=True,
            )
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"Status: {taskState['status']}")],
            structured_content={"ok": True, "task": taskState, "runningModels": runningModels},
        )

    @server.tool(
        name="appResolveApproval",
        description="Submits the user's approve/reject decision for a pending shell command.",
        meta=APP_ONLY_META,
    )
    def appResolveApproval(taskId: str, isApproved: bool) -> types.CallToolResult:
        result = sessionManager.resolveApproval(taskId=taskId, isApproved=isApproved)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="✅ Decision submitted." if result.get("ok") else str(result.get("error")))],
            structured_content=result,
            is_error=not bool(result.get("ok")),
        )

    @server.tool(
        name="appCancelChatTask",
        description="Cancels a running local agent task.",
        meta=APP_ONLY_META,
    )
    def appCancelChatTask(taskId: str) -> types.CallToolResult:
        result = sessionManager.cancelTask(taskId=taskId)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="⏹ Stop signal sent." if result.get("ok") else str(result.get("error")))],
            structured_content=result,
            is_error=not bool(result.get("ok")),
        )

    @server.tool(
        name="appClearHistory",
        description="Clears side-panel conversation history for the active workspace.",
        meta=APP_ONLY_META,
    )
    def appClearHistory(workspacePath: str = "") -> types.CallToolResult:
        effectiveWs = resolveEffectiveWorkspace(workspacePath)
        cleared = sessionManager.clearHistory(workspacePath=effectiveWs)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="🗑️ Conversation history cleared.")],
            structured_content={"ok": True, "history": cleared, "activeWorkspace": effectiveWs},
        )

    @server.tool(
        name="appSwitchWorkspace",
        description="Switches the active workspace for the side panel and loads its isolated history and checkpoints.",
        meta=APP_ONLY_META,
    )
    def appSwitchWorkspace(workspacePath: str) -> types.CallToolResult:
        try:
            cleanWs = (workspacePath or "").strip()
            if not cleanWs or not Path(cleanWs).exists() or not Path(cleanWs).is_dir():
                return types.CallToolResult(
                    content=[types.TextContent(type="text", text=f"❌ Workspace directory not found: '{workspacePath}'")],
                    structured_content={"ok": False, "error": f"❌ Workspace directory not found: '{workspacePath}'"},
                    is_error=True,
                )
            configManager.recordActiveWorkspace(cleanWs)
            snapshot = buildStateSnapshot(workspacePath=cleanWs)
            snapshot["ok"] = True
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"📁 Switched workspace to {Path(cleanWs).name}")],
                structured_content=snapshot,
            )
        except Exception as err:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"❌ Failed to switch workspace: {err}")],
                structured_content={"ok": False, "error": str(err)},
                is_error=True,
            )

    @server.tool(
        name="appRestoreCheckpoint",
        description="Restores files from a specific turn or redo_safety checkpoint ID.",
        meta=APP_ONLY_META,
    )
    def appRestoreCheckpoint(checkpointId: str, workspacePath: str = "") -> types.CallToolResult:
        try:
            config = configManager.loadConfig()
            effectiveWs = resolveEffectiveWorkspace(workspacePath, config)
            cpManager = CheckpointManager(workspaceRoot=effectiveWs, dataDir=str(configManager.dataDir))
            result = cpManager.restoreCheckpoint(checkpointId)
            payload = dict(result)
            payload["checkpointMap"] = cpManager.getUiCheckpointMap()
            textMsg = str(result.get("summary") or result.get("error") or "Done.")
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=textMsg)],
                structured_content=payload,
                is_error=not bool(result.get("ok")),
            )
        except Exception as err:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"❌ Failed to restore checkpoint: {err}")],
                structured_content={"ok": False, "error": str(err)},
                is_error=True,
            )

    @server.tool(
        name="appUndoLatestCheckpoint",
        description="Reverts the latest non-reverted turn checkpoint in the active workspace.",
        meta=APP_ONLY_META,
    )
    def appUndoLatestCheckpoint(workspacePath: str = "") -> types.CallToolResult:
        try:
            config = configManager.loadConfig()
            effectiveWs = resolveEffectiveWorkspace(workspacePath, config)
            cpManager = CheckpointManager(workspaceRoot=effectiveWs, dataDir=str(configManager.dataDir))
            result = cpManager.undoLatestTurn()
            payload = dict(result)
            payload["checkpointMap"] = cpManager.getUiCheckpointMap()
            textMsg = str(result.get("summary") or result.get("error") or "Done.")
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=textMsg)],
                structured_content=payload,
                is_error=not bool(result.get("ok")),
            )
        except Exception as err:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"❌ Failed to undo checkpoint: {err}")],
                structured_content={"ok": False, "error": str(err)},
                is_error=True,
            )

    @server.tool(
        name="appListCheckpoints",
        description="Lists workspace checkpoints and active UI checkpoint states for the Timeline Drawer.",
        meta=APP_ONLY_META,
    )
    def appListCheckpoints(workspacePath: str = "") -> types.CallToolResult:
        try:
            config = configManager.loadConfig()
            effectiveWs = resolveEffectiveWorkspace(workspacePath, config)
            cpManager = CheckpointManager(workspaceRoot=effectiveWs, dataDir=str(configManager.dataDir))
            items = cpManager.listCheckpoints(limit=25, includeRedo=True)
            cpMap = cpManager.getUiCheckpointMap()
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"📌 {len(items)} checkpoint(s) loaded.")],
                structured_content={"ok": True, "checkpoints": items, "checkpointMap": cpMap},
            )
        except Exception as err:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"❌ Failed to list checkpoints: {err}")],
                structured_content={"ok": False, "error": str(err)},
                is_error=True,
            )

    @server.tool(
        name="appRestoreCheckpointFile",
        description="Restores a single file from a specific checkpoint with SHA-256 backup protection.",
        meta=APP_ONLY_META,
    )
    def appRestoreCheckpointFile(checkpointId: str, relPath: str, workspacePath: str = "") -> types.CallToolResult:
        try:
            config = configManager.loadConfig()
            effectiveWs = resolveEffectiveWorkspace(workspacePath, config)
            cpManager = CheckpointManager(workspaceRoot=effectiveWs, dataDir=str(configManager.dataDir))
            result = cpManager.restoreSingleFile(checkpointId=checkpointId, relPath=relPath)
            payload = dict(result)
            payload["checkpointMap"] = cpManager.getUiCheckpointMap()
            textMsg = str(result.get("summary") or result.get("error") or "Done.")
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=textMsg)],
                structured_content=payload,
                is_error=not bool(result.get("ok")),
            )
        except Exception as err:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"❌ Failed to restore file: {err}")],
                structured_content={"ok": False, "error": str(err)},
                is_error=True,
            )

    @server.tool(
        name="appRewindToCheckpoint",
        description="Chain-rewinds the target turn checkpoint and all newer turns, optionally truncating chat history.",
        meta=APP_ONLY_META,
    )
    def appRewindToCheckpoint(
        checkpointId: str,
        workspacePath: str = "",
        truncateHistory: bool = False,
    ) -> types.CallToolResult:
        try:
            config = configManager.loadConfig()
            effectiveWs = resolveEffectiveWorkspace(workspacePath, config)
            cpManager = CheckpointManager(workspaceRoot=effectiveWs, dataDir=str(configManager.dataDir))
            result = cpManager.rewindToCheckpoint(checkpointId)
            payload = dict(result)
            payload["checkpointMap"] = cpManager.getUiCheckpointMap()
            payload["checkpoints"] = cpManager.listCheckpoints(limit=25, includeRedo=True)
            if result.get("ok") and truncateHistory:
                truncRes = sessionManager.truncateHistoryToCheckpoint(checkpointId, workspacePath=effectiveWs)
                payload["history"] = truncRes["history"]
                payload["historyTruncated"] = bool(truncRes["truncated"])
                payload["removedMessages"] = int(truncRes["removedCount"])
            textMsg = str(result.get("summary") or result.get("error") or "Done.")
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=textMsg)],
                structured_content=payload,
                is_error=not bool(result.get("ok")),
            )
        except Exception as err:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"❌ Failed to rewind checkpoint: {err}")],
                structured_content={"ok": False, "error": str(err)},
                is_error=True,
            )

    # Isolated to APP_ONLY so cloud models cannot spend quota invoking local Ollama tools
    @server.tool(
        name="askLocalOllama",
        description="Runs a single-turn local Ollama query for app-internal usage only.",
        meta=APP_ONLY_META,
    )
    def askLocalOllama(prompt: str, modelName: str = "", workspacePath: str = "") -> str:
        try:
            config = configManager.loadConfig()
            if modelName.strip():
                config["activeModel"] = modelName.strip()
            effectiveWorkspace = workspacePath.strip() or str(config.get("defaultWorkspacePath") or "") or os.getcwd()
            client = buildClient(config)
            engine = LocalAgentEngine(ollamaClient=client, config=config)
            result = engine.runAgentTurn(
                userPrompt=prompt,
                workspacePath=effectiveWorkspace,
                useStream=False,
            )
            if not result.get("ok"):
                return str(result.get("error") or "❌ Local Ollama execution failed.")
            return str(result.get("reply") or "")
        except Exception as err:
            return f"❌ Local Ollama call failed: {err}"

    @server.tool(
        name="listLocalOllamaModels",
        description="Lists installed Ollama models available locally.",
        meta=APP_ONLY_META,
    )
    def listLocalOllamaModels() -> str:
        try:
            config = configManager.loadConfig()
            client = buildClient(config)
            health = client.checkHealth()
            if not health["isOnline"]:
                return str(health["message"])
            models = health["models"]
            if not models:
                return "📦 Ollama is running, but no models are installed."
            formatted = [f"- {m['name']} ({m['parameterSize'] or 'unknown size'})" for m in models]
            return "📦 Installed Ollama Models:\n" + "\n".join(formatted)
        except Exception as err:
            return f"❌ Failed to list models: {err}"

    return server


def main() -> None:
    """Starts the T-Gravity MCP server over stdio transport."""
    _configureUtf8Streams()
    server = createMcpServer()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()

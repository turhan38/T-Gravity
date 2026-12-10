# Thread-safe background task and session history manager for the T-Gravity side panel
import ctypes
import json
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from src.configManager import ConfigManager, normalizeWorkspacePathKey
from src.localAgentEngine import LocalAgentEngine
from src.ollamaClient import OllamaClient

MAX_HISTORY_MESSAGES = 40
MAX_LLM_HISTORY_MESSAGES = 4
MAX_LLM_HISTORY_CHARS = 500
APPROVAL_WAIT_TIMEOUT_SECONDS = 600
LIVE_HOOK_STALE_SECONDS = 120


def _isPidAlive(pid: int) -> bool:
    """Checks whether a local OS process ID is still running (Windows + POSIX)."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                exitCode = ctypes.c_ulong()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exitCode)):
                    return int(exitCode.value) == STILL_ACTIVE
                return False
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


class TaskSessionManager:
    """Manages streaming background Ollama agent tasks and persistent chat history for the MCP App."""

    def __init__(
        self,
        configManager: ConfigManager,
        ollamaClientFactory: Optional[Callable[[dict[str, Any]], OllamaClient]] = None,
    ) -> None:
        self.configManager = configManager
        self.ollamaClientFactory = ollamaClientFactory
        self._lock = threading.Lock()
        self._tasks: dict[str, dict[str, Any]] = {}
        self._activeClients: dict[str, OllamaClient] = {}
        self._approvalEvents: dict[str, threading.Event] = {}
        self._approvalDecisions: dict[str, bool] = {}
        self._cachedHookTask: Optional[dict[str, Any]] = None
        self._dismissedHookTaskIds: set[str] = set()
        self._historyGeneration = 0

    def loadHistory(self, workspacePath: str = "") -> list[dict[str, Any]]:
        """Loads persisted side-panel chat history for the given workspace (or legacy global history if empty)."""
        historyPath = self.configManager.getHistoryFilePath(workspacePath)
        try:
            if not historyPath.exists():
                return []
            rawText = historyPath.read_text(encoding="utf-8")
            if not rawText.strip():
                return []
            parsed = json.loads(rawText)
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)]
            return []
        except Exception:
            return []

    def saveHistory(self, messages: list[dict[str, Any]], workspacePath: str = "") -> list[dict[str, Any]]:
        """Atomically persists side-panel chat history for the given workspace with Windows lock retries."""
        trimmed = list(messages[-MAX_HISTORY_MESSAGES:])
        historyPath = self.configManager.getHistoryFilePath(workspacePath)
        tempPath: Optional[Path] = None
        try:
            historyPath.parent.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(trimmed, ensure_ascii=False, indent=2)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(historyPath.parent),
                prefix="hist_",
                suffix=".tmp",
                delete=False,
            ) as tempFile:
                tempFile.write(serialized)
                tempPath = Path(tempFile.name)

            for attempt in range(5):
                try:
                    os.replace(str(tempPath), str(historyPath))
                    tempPath = None
                    break
                except (OSError, PermissionError):
                    if attempt < 4:
                        time.sleep(0.02)
            return trimmed
        except Exception:
            return trimmed
        finally:
            if tempPath is not None and tempPath.exists():
                try:
                    tempPath.unlink()
                except Exception:
                    pass

    def _supersedeMainChatHooks(self, reasonPrefix: str) -> None:
        """Signals any running main-chat hook that a newer action took ownership so it aborts immediately."""
        try:
            ownerPath = self.configManager.getActiveHookOwnerPath()
            ownerPath.parent.mkdir(parents=True, exist_ok=True)
            ownerPath.write_text(
                json.dumps({"taskId": f"{reasonPrefix}-{uuid.uuid4()}", "startedAt": time.time()}),
                encoding="utf-8",
            )
        except Exception:
            pass

    def clearHistory(self, workspacePath: str = "") -> list[dict[str, Any]]:
        """Cancels any running tasks, clears stale hook state, and atomically empties chat history for the workspace."""
        clientsToAbort: list[OllamaClient] = []
        with self._lock:
            self._historyGeneration += 1
            self._cachedHookTask = None
            for taskId, task in self._tasks.items():
                if task.get("status") in ("running", "awaitingApproval"):
                    task["isCancelled"] = True
                    task["status"] = "cancelled"
                    task["pendingApproval"] = None
                    task["error"] = "⏹ Cleared by user."
                    self._approvalDecisions[taskId] = False
                    eventObj = self._approvalEvents.get(taskId)
                    if eventObj is not None:
                        eventObj.set()
            clientsToAbort = list(self._activeClients.values())

        for client in clientsToAbort:
            client.abortActiveRequests()

        self._supersedeMainChatHooks("cleared")
        try:
            livePath = self.configManager.getLiveHookTaskFilePath()
            if livePath.exists():
                existingHook = self._readLiveHookJsonSafe()
                if isinstance(existingHook, dict) and existingHook.get("taskId"):
                    with self._lock:
                        self._dismissedHookTaskIds.add(str(existingHook["taskId"]))
                flagPath = self.configManager.getHookCancelFlagPath()
                flagPath.parent.mkdir(parents=True, exist_ok=True)
                flagPath.write_text("1", encoding="utf-8")
                try:
                    livePath.unlink()
                except Exception:
                    pass
        except Exception:
            pass

        with self._lock:
            return self.saveHistory([], workspacePath=workspacePath)

    def truncateHistoryToCheckpoint(self, checkpointId: str, workspacePath: str = "") -> dict[str, Any]:
        """Truncates panel history back to just before the turn that created checkpointId."""
        cleanId = (checkpointId or "").strip()
        with self._lock:
            historyList = self.loadHistory(workspacePath=workspacePath)
            if not cleanId:
                return {"truncated": False, "removedCount": 0, "history": historyList}

            targetIdx = -1
            for idx, item in enumerate(historyList):
                if isinstance(item, dict) and str(item.get("checkpointId") or "") == cleanId:
                    targetIdx = idx
                    break

            if targetIdx < 0:
                return {"truncated": False, "removedCount": 0, "history": historyList}

            cutIdx = targetIdx
            if targetIdx > 0 and historyList[targetIdx - 1].get("role") == "user":
                cutIdx = targetIdx - 1

            removedCount = len(historyList) - cutIdx
            self._historyGeneration += 1
            updated = self.saveHistory(historyList[:cutIdx], workspacePath=workspacePath)
            return {"truncated": True, "removedCount": removedCount, "history": updated}

    def startTask(self, prompt: str, workspacePath: str = "") -> dict[str, Any]:
        """Starts a streaming local agent task in a background daemon thread."""
        cleanPrompt = (prompt or "").strip()
        if not cleanPrompt:
            return {"ok": False, "error": "❌ Prompt cannot be empty."}

        config = self.configManager.loadConfig()
        effectiveWorkspace = (
            (workspacePath or "").strip()
            or str(config.get("defaultWorkspacePath") or "").strip()
            or os.getcwd()
        )

        # Starting a new side-panel prompt dismisses & supersedes any older lingering main-chat hook card
        self._supersedeMainChatHooks("panel")
        existingHook = self._readLiveHookJsonSafe()
        with self._lock:
            if isinstance(existingHook, dict) and existingHook.get("taskId"):
                self._dismissedHookTaskIds.add(str(existingHook["taskId"]))
            startGeneration = self._historyGeneration
            self.configManager.recordActiveWorkspace(effectiveWorkspace)
            priorHistory = self.loadHistory(workspacePath=effectiveWorkspace)
            llmHistory = []
            for item in priorHistory:
                role = item.get("role")
                if role not in ("user", "assistant"):
                    continue
                contentText = str(item.get("content") or "").strip()
                if not contentText:
                    continue
                if role == "assistant":
                    if contentText.startswith(
                        (
                            "Üzgünüm, `safeEdit` modunda",
                            "Sorry, in `safeEdit` mode",
                            "⏹ Stopped",
                            "⏱️ *Delivered response",
                            "⚠️ **Warning:** No files",
                        )
                    ):
                        continue
                    contentText = re.sub(
                        r"(?:Lütfen onaylayın\.?|Please approve\.?)",
                        "",
                        contentText,
                        flags=re.IGNORECASE,
                    ).strip()
                    changedPaths = [
                        str(ch.get("path") or "").strip()
                        for ch in (item.get("changedFiles") or [])
                        if isinstance(ch, dict) and ch.get("path")
                    ]
                    if len(contentText) > MAX_LLM_HISTORY_CHARS:
                        contentText = contentText[:MAX_LLM_HISTORY_CHARS].rstrip() + "..."
                    if changedPaths:
                        uniquePaths = ", ".join(dict.fromkeys(changedPaths))
                        contentText = f"{contentText}\n[Already completed & saved to disk: {uniquePaths}]"
                elif len(contentText) > MAX_LLM_HISTORY_CHARS:
                    contentText = contentText[:MAX_LLM_HISTORY_CHARS].rstrip() + "..."

                if contentText:
                    llmHistory.append({"role": str(role), "content": contentText})
            llmHistory = llmHistory[-MAX_LLM_HISTORY_MESSAGES:]

            userEntry = {
                "id": str(uuid.uuid4()),
                "role": "user",
                "content": cleanPrompt,
                "createdAt": time.time(),
            }
            priorHistory.append(userEntry)
            self.saveHistory(priorHistory, workspacePath=effectiveWorkspace)

            taskId = str(uuid.uuid4())
            self._tasks[taskId] = {
                "taskId": taskId,
                "prompt": cleanPrompt,
                "workspacePath": effectiveWorkspace,
                "model": config.get("activeModel", "qwen3.5:4b"),
                "status": "running",
                "replyText": "",
                "thinkingText": "",
                "toolLogs": [],
                "changedFiles": [],
                "pendingApproval": None,
                "isCancelled": False,
                "error": "",
                "metrics": {},
            }
            self._approvalEvents[taskId] = threading.Event()

        worker = threading.Thread(
            target=self._runTaskWorker,
            args=(taskId, cleanPrompt, effectiveWorkspace, llmHistory, config, startGeneration),
            daemon=True,
        )
        worker.start()

        return {
            "ok": True,
            "taskId": taskId,
            "task": self.getTaskState(taskId),
            "history": self.loadHistory(workspacePath=effectiveWorkspace),
        }

    def _readLiveHookJsonSafe(self) -> Optional[dict[str, Any]]:
        """Reads liveHookTask.json with Windows lock retries and caches the last valid snapshot."""
        livePath = self.configManager.getLiveHookTaskFilePath()
        if not livePath.exists():
            return None

        for attempt in range(4):
            try:
                rawText = livePath.read_text(encoding="utf-8")
                if rawText.strip():
                    data = json.loads(rawText)
                    if isinstance(data, dict):
                        self._cachedHookTask = dict(data)
                        return data
            except (OSError, PermissionError, json.JSONDecodeError):
                if attempt < 3:
                    time.sleep(0.02)
            except Exception:
                break

        return dict(self._cachedHookTask) if self._cachedHookTask is not None else None

    def getLiveExternalTask(self, workspacePath: str = "") -> Optional[dict[str, Any]]:
        """Reads an active main-chat PreInvocation hook task streamed via liveHookTask.json."""
        data = self._readLiveHookJsonSafe()
        if not isinstance(data, dict):
            return None
        try:
            if data.get("status") != "running":
                return None
            if workspacePath and data.get("workspacePath"):
                if normalizeWorkspacePathKey(workspacePath) != normalizeWorkspacePathKey(str(data.get("workspacePath") or "")):
                    return None
            hookTaskId = str(data.get("taskId") or "")
            with self._lock:
                if hookTaskId and hookTaskId in self._dismissedHookTaskIds:
                    return None
            hookPid = data.get("pid")
            if isinstance(hookPid, int) and hookPid > 0 and not _isPidAlive(hookPid):
                self._cachedHookTask = None
                livePath = self.configManager.getLiveHookTaskFilePath()
                try:
                    if livePath.exists():
                        livePath.unlink()
                except Exception:
                    pass
                return None
            updatedAt = float(data.get("updatedAt") or 0)
            if (time.time() - updatedAt) < LIVE_HOOK_STALE_SECONDS:
                return data
        except Exception:
            pass
        return None

    def _readHookTaskById(self, taskId: str) -> Optional[dict[str, Any]]:
        """Reads liveHookTask.json regardless of status when polling an attached main-chat hook task."""
        data = self._readLiveHookJsonSafe()
        if isinstance(data, dict) and data.get("taskId") == taskId:
            return data
        return None

    def getTaskState(self, taskId: str) -> Optional[dict[str, Any]]:
        """Returns a thread-safe snapshot of the requested background or hook task."""
        if str(taskId).startswith("hook-"):
            return self._readHookTaskById(taskId)
        with self._lock:
            task = self._tasks.get(taskId)
            if task is None:
                return None
            return {
                "taskId": task["taskId"],
                "prompt": task["prompt"],
                "workspacePath": task["workspacePath"],
                "model": task["model"],
                "status": task["status"],
                "replyText": task["replyText"],
                "thinkingText": task["thinkingText"],
                "toolLogs": list(task["toolLogs"]),
                "changedFiles": list(task["changedFiles"]),
                "pendingApproval": dict(task["pendingApproval"]) if task["pendingApproval"] else None,
                "error": task["error"],
                "metrics": dict(task.get("metrics") or {}),
                "checkpointId": str(task.get("checkpointId") or ""),
            }

    def resolveApproval(self, taskId: str, isApproved: bool) -> dict[str, Any]:
        """Unblocks a waiting command approval request with the user's decision."""
        with self._lock:
            task = self._tasks.get(taskId)
            eventObj = self._approvalEvents.get(taskId)
            if task is None or eventObj is None:
                return {"ok": False, "error": "❌ Task not found."}
            self._approvalDecisions[taskId] = bool(isApproved)
            eventObj.set()
        return {"ok": True, "taskId": taskId, "isApproved": bool(isApproved)}

    def cancelTask(self, taskId: str) -> dict[str, Any]:
        """Signals an active background or main-chat hook task to stop immediately."""
        if str(taskId).startswith("hook-"):
            self._supersedeMainChatHooks("cancelled")
            with self._lock:
                self._dismissedHookTaskIds.add(str(taskId))
                self._cachedHookTask = None
            try:
                flagPath = self.configManager.getHookCancelFlagPath()
                flagPath.parent.mkdir(parents=True, exist_ok=True)
                flagPath.write_text("1", encoding="utf-8")
                livePath = self.configManager.getLiveHookTaskFilePath()
                if livePath.exists():
                    try:
                        livePath.unlink()
                    except Exception:
                        pass
            except Exception as err:
                return {"ok": False, "error": f"❌ Failed to write hook cancel signal: {err}"}
            return {"ok": True, "taskId": taskId}

        clientToAbort: Optional[OllamaClient] = None
        with self._lock:
            task = self._tasks.get(taskId)
            if task is None:
                return {"ok": False, "error": "❌ Task to cancel was not found."}
            task["isCancelled"] = True
            task["status"] = "cancelled"
            task["pendingApproval"] = None
            task["error"] = "⏹ Stopped by user."
            self._approvalDecisions[taskId] = False
            eventObj = self._approvalEvents.get(taskId)
            if eventObj is not None:
                eventObj.set()
            clientToAbort = self._activeClients.get(taskId)

        if clientToAbort is not None:
            clientToAbort.abortActiveRequests()
        return {"ok": True, "taskId": taskId}

    def _runTaskWorker(
        self,
        taskId: str,
        userPrompt: str,
        workspacePath: str,
        llmHistory: list[dict[str, str]],
        config: dict[str, Any],
        startGeneration: int = 0,
    ) -> None:
        """Executes the LocalAgentEngine turn inside a background thread."""
        ollamaClient: Optional[OllamaClient] = None
        try:
            if self.ollamaClientFactory is not None:
                ollamaClient = self.ollamaClientFactory(config)
            else:
                ollamaClient = OllamaClient(
                    baseUrl=config["ollamaBaseUrl"],
                    timeoutSeconds=int(config.get("requestTimeoutSeconds") or 240),
                )
            with self._lock:
                self._activeClients[taskId] = ollamaClient

            engine = LocalAgentEngine(ollamaClient=ollamaClient, config=config)

            def onEvent(eventData: dict[str, Any]) -> None:
                eventType = eventData.get("type")
                with self._lock:
                    task = self._tasks.get(taskId)
                    if task is None:
                        return
                    if eventType == "token":
                        channel = eventData.get("channel")
                        delta = str(eventData.get("text") or "")
                        if channel == "thinking":
                            task["thinkingText"] += delta
                        else:
                            task["replyText"] += delta
                    elif eventType == "iterationStart":
                        if int(eventData.get("iteration") or 1) > 1:
                            task["replyText"] = ""
                    elif eventType == "stepContentFinalized":
                        task["replyText"] = str(eventData.get("content") or "")
                    elif eventType == "toolStart":
                        task["toolLogs"].append(
                            {
                                "toolName": eventData.get("toolName"),
                                "arguments": eventData.get("arguments"),
                                "ok": None,
                                "summary": f"⏳ Running {eventData.get('toolName')}...",
                            }
                        )
                    elif eventType == "toolEnd":
                        logEntry = eventData.get("log")
                        if isinstance(logEntry, dict):
                            if task["toolLogs"] and task["toolLogs"][-1].get("ok") is None:
                                task["toolLogs"][-1] = logEntry
                            else:
                                task["toolLogs"].append(logEntry)
                    elif eventType == "metrics":
                        metricsObj = eventData.get("metrics")
                        if isinstance(metricsObj, dict):
                            task["metrics"] = dict(metricsObj)

            def approvalCallback(toolName: str, arguments: dict[str, Any]) -> bool:
                with self._lock:
                    task = self._tasks.get(taskId)
                    eventObj = self._approvalEvents.get(taskId)
                    if task is None or eventObj is None:
                        return False
                    eventObj.clear()
                    self._approvalDecisions.pop(taskId, None)
                    task["status"] = "awaitingApproval"
                    task["pendingApproval"] = {
                        "toolName": toolName,
                        "arguments": arguments,
                    }

                deadline = time.time() + APPROVAL_WAIT_TIMEOUT_SECONDS
                approved = False
                while time.time() < deadline:
                    if isCancelled():
                        approved = False
                        break
                    if eventObj.wait(timeout=0.4):
                        with self._lock:
                            approved = bool(self._approvalDecisions.get(taskId, False))
                        break

                with self._lock:
                    task = self._tasks.get(taskId)
                    if task is not None:
                        task["pendingApproval"] = None
                        if not task["isCancelled"]:
                            task["status"] = "running"
                return approved

            def isCancelled() -> bool:
                with self._lock:
                    task = self._tasks.get(taskId)
                    return bool(task and task.get("isCancelled"))

            result = engine.runAgentTurn(
                userPrompt=userPrompt,
                workspacePath=workspacePath,
                historyMessages=llmHistory,
                onEvent=onEvent,
                approvalCallback=approvalCallback,
                isCancelled=isCancelled,
                useStream=True,
                checkpointDataDir=str(self.configManager.dataDir),
            )

            with self._lock:
                task = self._tasks.get(taskId)
                if task is None:
                    return
                task["changedFiles"] = list(result.get("changedFiles") or [])
                task["checkpointId"] = str(result.get("checkpointId") or "")
                if result.get("toolLogs"):
                    task["toolLogs"] = list(result["toolLogs"])
                if result.get("thinking") and not task["thinkingText"]:
                    task["thinkingText"] = str(result["thinking"])
                if result.get("reply"):
                    task["replyText"] = str(result["reply"])
                if isinstance(result.get("metrics"), dict) and result["metrics"]:
                    task["metrics"] = dict(result["metrics"])

                if task["isCancelled"]:
                    task["status"] = "cancelled"
                    task["error"] = result.get("error") or "⏹ Stopped."
                elif result.get("ok"):
                    task["status"] = "completed"
                    if self._historyGeneration == startGeneration:
                        historyList = self.loadHistory(workspacePath=workspacePath)
                        historyList.append(
                            {
                                "id": str(uuid.uuid4()),
                                "role": "assistant",
                                "content": task["replyText"],
                                "thinking": task["thinkingText"],
                                "toolLogs": task["toolLogs"],
                                "changedFiles": task["changedFiles"],
                                "model": result.get("model") or task["model"],
                                "checkpointId": str(result.get("checkpointId") or ""),
                                "createdAt": time.time(),
                            }
                        )
                        self.saveHistory(historyList, workspacePath=workspacePath)
                else:
                    task["status"] = "error"
                    task["error"] = str(result.get("error") or "❌ Task failed.")
        except Exception as err:
            with self._lock:
                task = self._tasks.get(taskId)
                if task is not None:
                    if task.get("isCancelled"):
                        task["status"] = "cancelled"
                        task["error"] = "⏹ Stopped by user."
                    else:
                        task["status"] = "error"
                        task["error"] = f"❌ Background task error: {err}"
        finally:
            with self._lock:
                self._activeClients.pop(taskId, None)

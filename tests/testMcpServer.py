# Unit tests for MCP v2 server and TaskSessionManager
import asyncio
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import httpx

from src.configManager import ConfigManager
from src.mcpServer import APP_RESOURCE_URI, createMcpServer
from src.ollamaClient import OllamaClient
from src.taskSessionManager import TaskSessionManager


class TestMcpServerAndSessions(unittest.TestCase):
    """Tests MCP v2 app-only visibility isolation, resource metadata, and streaming task sessions."""

    def testMcpServerHidesActionToolsFromCloudModel(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "qwen3.5:4b", "size": 1000}]})
            if request.url.path == "/api/pull":
                return httpx.Response(200, json={"status": "success"})
            return httpx.Response(200, json={"message": {"content": "Hello from local"}, "done": True})

        with tempfile.TemporaryDirectory() as tempDir:
            htmlFile = Path(tempDir) / "tGravityApp.html"
            htmlFile.write_text("<html><body>T-Gravity UI Test</body></html>", encoding="utf-8")

            previousEnv = os.environ.get("LOCAL_AI_APP_HTML")
            os.environ["LOCAL_AI_APP_HTML"] = str(htmlFile)
            try:
                server = createMcpServer(
                    dataDir=tempDir,
                    ollamaClientFactory=lambda cfg: OllamaClient(transport=httpx.MockTransport(handler)),
                )

                async def inspectServer() -> None:
                    tools = await server.list_tools()
                    toolMap = {t.name: t.model_dump(by_alias=True, exclude_none=True) for t in tools}

                    # Only openLocalAiPanel should be exposed to the host UI; all other tools must be app-only
                    for toolName, toolData in toolMap.items():
                        if toolName == "openLocalAiPanel":
                            panelMeta = toolData.get("_meta", {})
                            self.assertEqual(panelMeta["ui"]["resourceUri"], APP_RESOURCE_URI)
                        else:
                            self.assertEqual(
                                toolData["_meta"]["ui"]["visibility"],
                                ["app"],
                                msg=f"{toolName} must be hidden from cloud models!",
                            )

                    self.assertIn("appPullModel", toolMap)
                    pullOut = await server.call_tool("appPullModel", {"modelName": "qwen2.5-coder:7b"})
                    self.assertFalse(pullOut.is_error)

                    callOut = await server.call_tool("openLocalAiPanel", {})
                    self.assertFalse(callOut.is_error)

                asyncio.run(inspectServer())
            finally:
                if previousEnv is None:
                    os.environ.pop("LOCAL_AI_APP_HTML", None)
                else:
                    os.environ["LOCAL_AI_APP_HTML"] = previousEnv

    def testTaskSessionApprovalFlowAndHistoryPersistence(self) -> None:
        turn = {"idx": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            turn["idx"] += 1
            if turn["idx"] == 1:
                streamLine = json.dumps(
                    {
                        "message": {
                            "tool_calls": [
                                {"function": {"name": "runCommand", "arguments": {"command": "python -c \"print('approved')\""}}}
                            ]
                        },
                        "done": True,
                    }
                ).encode("utf-8")
                return httpx.Response(200, content=streamLine)

            finalLine = "\n".join(
                [
                    json.dumps({"message": {"content": "✨ Approved command completed."}, "done": False}),
                    json.dumps({"message": {"content": ""}, "done": True, "done_reason": "stop"}),
                ]
            ).encode("utf-8")
            return httpx.Response(200, content=finalLine)

        with tempfile.TemporaryDirectory() as tempDir:
            cfgManager = ConfigManager(dataDir=tempDir)
            sessionMgr = TaskSessionManager(
                configManager=cfgManager,
                ollamaClientFactory=lambda cfg: OllamaClient(transport=httpx.MockTransport(handler)),
            )

            started = sessionMgr.startTask(prompt="run the command", workspacePath=tempDir)
            self.assertTrue(started["ok"])
            taskId = started["taskId"]

            awaited = False
            for _ in range(50):
                state = sessionMgr.getTaskState(taskId)
                if state and state["status"] == "awaitingApproval":
                    awaited = True
                    break
                time.sleep(0.05)
            self.assertTrue(awaited)

            sessionMgr.resolveApproval(taskId=taskId, isApproved=True)

            completedState = None
            for _ in range(50):
                state = sessionMgr.getTaskState(taskId)
                if state and state["status"] in ("completed", "error"):
                    completedState = state
                    break
                time.sleep(0.05)

            self.assertIsNotNone(completedState)
            self.assertEqual(completedState["status"], "completed")
            self.assertEqual(len(sessionMgr.loadHistory(workspacePath=tempDir)), 2)

    def testClearHistoryCancelsRunningTaskAndIgnoresDeadHookPid(self) -> None:
        import threading

        releaseGate = threading.Event()

        def slowHandler(request: httpx.Request) -> httpx.Response:
            releaseGate.wait(timeout=3.0)
            body = json.dumps({"message": {"content": "Late stale reply"}, "done": True, "done_reason": "stop"}).encode(
                "utf-8"
            )
            return httpx.Response(200, content=body)

        with tempfile.TemporaryDirectory() as tempDir:
            cfgManager = ConfigManager(dataDir=tempDir)
            sessionMgr = TaskSessionManager(
                configManager=cfgManager,
                ollamaClientFactory=lambda cfg: OllamaClient(transport=httpx.MockTransport(slowHandler)),
            )

            started = sessionMgr.startTask(prompt="slow task", workspacePath=tempDir)
            self.assertTrue(started["ok"])
            taskId = started["taskId"]

            # Clear while task is still in-flight: must cancel immediately and never write back stale reply
            cleared = sessionMgr.clearHistory()
            self.assertEqual(cleared, [])
            midState = sessionMgr.getTaskState(taskId)
            self.assertIsNotNone(midState)
            self.assertEqual(midState["status"], "cancelled")

            releaseGate.set()
            time.sleep(0.15)
            self.assertEqual(sessionMgr.loadHistory(), [])

            # Dead-PID liveHookTask.json must NOT appear as an active running task
            livePath = cfgManager.getLiveHookTaskFilePath()
            livePath.write_text(
                json.dumps(
                    {
                        "taskId": "hook-dead-pid",
                        "pid": 99999999,
                        "status": "running",
                        "updatedAt": time.time(),
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNone(sessionMgr.getLiveExternalTask())
            self.assertFalse(livePath.exists())

            # Dismissed hook taskId must stay suppressed even if hook writes again before exiting
            livePath.write_text(
                json.dumps(
                    {
                        "taskId": "hook-dismissed-1",
                        "pid": os.getpid(),
                        "status": "running",
                        "updatedAt": time.time(),
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNotNone(sessionMgr.getLiveExternalTask())
            sessionMgr.cancelTask("hook-dismissed-1")
            # Simulate lingering hook re-writing liveHookTask.json 100ms later
            livePath.write_text(
                json.dumps(
                    {
                        "taskId": "hook-dismissed-1",
                        "pid": os.getpid(),
                        "status": "running",
                        "updatedAt": time.time(),
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNone(sessionMgr.getLiveExternalTask())


if __name__ == "__main__":
    unittest.main()

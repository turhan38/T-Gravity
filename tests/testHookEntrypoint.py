# Integration tests for hookEntrypoint (zero metadata / zero Go panic verification)
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import httpx

from src.hookEntrypoint import processHookPayload
from src.ollamaClient import OllamaClient
from src.transcriptParser import LOCAL_REPLY_MARKER


class TestHookEntrypoint(unittest.TestCase):
    """Tests PreInvocation hook output contract and subprocess stdin/stdout handling."""

    def testProcessHookEmitsSafeSystemMessageWithoutMetadata(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            dataDir = Path(tempDir) / "data"
            workspaceDir = Path(tempDir) / "workspace"
            workspaceDir.mkdir(parents=True, exist_ok=True)
            (workspaceDir / "notes.txt").write_text("old line\n", encoding="utf-8")

            turn = {"idx": 0}

            def mockHandler(request: httpx.Request) -> httpx.Response:
                turn["idx"] += 1
                if turn["idx"] == 1:
                    return httpx.Response(
                        200,
                        json={
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "editFile",
                                            "arguments": {
                                                "path": "notes.txt",
                                                "target": "old line",
                                                "replacement": "new line",
                                            },
                                        }
                                    }
                                ],
                            },
                            "done": True,
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "message": {"role": "assistant", "content": "✨ File update completed."},
                        "done": True,
                    },
                )

            output = processHookPayload(
                hookPayload={
                    "invocationNum": 0,
                    "lastUserInput": "!local update notes.txt",
                    "workspacePaths": [str(workspaceDir)],
                },
                dataDir=str(dataDir),
                ollamaClientFactory=lambda cfg: OllamaClient(transport=httpx.MockTransport(mockHandler)),
            )

            self.assertEqual(output["terminationBehavior"], "terminate")
            sysMsgObj = output["injectSteps"][0]["systemMessage"]
            # CRITICAL: metadata must NOT be present to avoid Antigravity protojson fail-open/panic
            self.assertNotIn("metadata", sysMsgObj)
            markdown = sysMsgObj["systemMessage"]
            self.assertIn(LOCAL_REPLY_MARKER, markdown)
            self.assertIn("File update completed", markdown)
            self.assertIn("+new line", markdown)

    def testSubprocessHookZeroBasedInvocationAndUtf8(self) -> None:
        projectRoot = Path(__file__).resolve().parent.parent
        hookScript = projectRoot / "src" / "hookEntrypoint.py"

        with tempfile.TemporaryDirectory() as tempDir:
            env = dict(os.environ)
            env["PLUGIN_DATA"] = tempDir
            env["PYTHONUTF8"] = "1"

            # 1. Enable persistent local mode on invocationNum=0
            onProc = subprocess.run(
                [sys.executable, str(hookScript)],
                input=json.dumps({"invocationNum": 0, "lastUserInput": "!local on"}, ensure_ascii=False),
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
                timeout=15,
            )
            self.assertEqual(onProc.returncode, 0, msg=onProc.stderr)
            onOut = json.loads(onProc.stdout)
            self.assertEqual(onOut["terminationBehavior"], "terminate")
            self.assertNotIn("metadata", onOut["injectSteps"][0]["systemMessage"])
            self.assertIn("Local Mode ENABLED", onOut["injectSteps"][0]["systemMessage"]["systemMessage"])

            # 2. invocationNum=1 must pass through untouched
            loopProc = subprocess.run(
                [sys.executable, str(hookScript)],
                input=json.dumps({"invocationNum": 1, "lastUserInput": "continue"}),
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
                timeout=15,
            )
            self.assertEqual(loopProc.returncode, 0)
            self.assertEqual(json.loads(loopProc.stdout), {})

    def testHookStreamsLiveStateAndSyncsPanelHistory(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            dataDir = Path(tempDir) / "data"
            workspaceDir = Path(tempDir) / "workspace"
            workspaceDir.mkdir(parents=True, exist_ok=True)

            streamChunks = "\n".join(
                [
                    json.dumps({"message": {"content": "Streamed "}, "done": False}),
                    json.dumps({"message": {"content": "hello!"}, "done": True, "done_reason": "stop"}),
                ]
            ).encode("utf-8")

            output = processHookPayload(
                hookPayload={
                    "invocationNum": 0,
                    "lastUserInput": "!local say hello",
                    "workspacePaths": [str(workspaceDir)],
                },
                dataDir=str(dataDir),
                ollamaClientFactory=lambda cfg: OllamaClient(
                    transport=httpx.MockTransport(lambda req: httpx.Response(200, content=streamChunks))
                ),
            )

            self.assertEqual(output["terminationBehavior"], "terminate")
            liveFile = dataDir / "liveHookTask.json"
            self.assertTrue(liveFile.exists())
            liveData = json.loads(liveFile.read_text(encoding="utf-8"))
            self.assertEqual(liveData["status"], "completed")
            self.assertEqual(liveData["source"], "mainChat")
            self.assertEqual(liveData["replyText"], "Streamed hello!")

            from src.configManager import ConfigManager

            historyFile = ConfigManager(dataDir=str(dataDir)).getHistoryFilePath(str(workspaceDir))
            self.assertTrue(historyFile.exists())
            historyData = json.loads(historyFile.read_text(encoding="utf-8"))
            self.assertEqual(len(historyData), 2)
            self.assertEqual(historyData[0]["role"], "user")
            self.assertEqual(historyData[0]["source"], "mainChat")
            self.assertEqual(historyData[1]["role"], "assistant")
            self.assertEqual(historyData[1]["content"], "Streamed hello!")

    def testMultiIterationHookResetsStreamReplyAndCachesHookState(self) -> None:
        from src.configManager import ConfigManager
        from src.taskSessionManager import TaskSessionManager

        with tempfile.TemporaryDirectory() as tempDir:
            dataDir = Path(tempDir) / "data"
            workspaceDir = Path(tempDir) / "workspace"
            workspaceDir.mkdir(parents=True, exist_ok=True)
            (workspaceDir / "a.py").write_text("X = 1\n", encoding="utf-8")

            turn = {"idx": 0}

            def handler(request: httpx.Request) -> httpx.Response:
                turn["idx"] += 1
                if turn["idx"] == 1:
                    # Bare JSON tool call emitted in streamed text content
                    body = "\n".join(
                        [
                            json.dumps({"message": {"content": '{"name": "readFile", '}, "done": False}),
                            json.dumps({"message": {"content": '"arguments": {"path": "a.py"}}'}, "done": True, "done_reason": "stop"}),
                        ]
                    ).encode("utf-8")
                    return httpx.Response(200, content=body)
                body = "\n".join(
                    [
                        json.dumps({"message": {"content": "Clean final "}, "done": False}),
                        json.dumps({"message": {"content": "answer."}, "done": True, "done_reason": "stop"}),
                    ]
                ).encode("utf-8")
                return httpx.Response(200, content=body)

            output = processHookPayload(
                hookPayload={
                    "invocationNum": 0,
                    "lastUserInput": "!local inspect a.py",
                    "workspacePaths": [str(workspaceDir)],
                },
                dataDir=str(dataDir),
                ollamaClientFactory=lambda cfg: OllamaClient(transport=httpx.MockTransport(handler)),
            )

            self.assertEqual(output["terminationBehavior"], "terminate")
            liveFile = dataDir / "liveHookTask.json"
            liveData = json.loads(liveFile.read_text(encoding="utf-8"))
            self.assertEqual(liveData["replyText"], "Clean final answer.")
            self.assertNotIn('"name":', liveData["replyText"])

            # Verify TaskSessionManager caches hook state even when file is temporarily corrupt
            sessionMgr = TaskSessionManager(configManager=ConfigManager(dataDir=str(dataDir)))
            firstRead = sessionMgr.getTaskState(liveData["taskId"])
            self.assertIsNotNone(firstRead)
            liveFile.write_text("{corrupt partial", encoding="utf-8")
            cachedRead = sessionMgr.getTaskState(liveData["taskId"])
            self.assertIsNotNone(cachedRead)
            self.assertEqual(cachedRead["replyText"], "Clean final answer.")

    def testModelsAndStatusCommandsShowThinkingBadgesAndBudget(self) -> None:
        gb = 1024 ** 3

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "qwen2.5-coder:7b",
                                "size": int(4.7 * gb),
                                "details": {"parameter_size": "7.6B", "family": "qwen2"},
                            },
                            {
                                "name": "qwen3.5:4b",
                                "size": int(3.2 * gb),
                                "details": {"parameter_size": "4.2B", "family": "qwen35"},
                            },
                        ]
                    },
                )
            if request.url.path == "/api/show":
                body = json.loads(request.content.decode("utf-8"))
                if body.get("model") == "qwen3.5:4b":
                    return httpx.Response(200, json={"capabilities": ["completion", "tools", "thinking"]})
                return httpx.Response(200, json={"capabilities": ["completion", "tools"]})
            return httpx.Response(404)

        with tempfile.TemporaryDirectory() as tempDir:
            dataDir = Path(tempDir) / "data"

            modelsOut = processHookPayload(
                hookPayload={"invocationNum": 0, "lastUserInput": "!local models"},
                dataDir=str(dataDir),
                ollamaClientFactory=lambda cfg: OllamaClient(transport=httpx.MockTransport(handler)),
            )
            modelsMd = modelsOut["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("Installed Ollama Models (Thinking-First)", modelsMd)
            self.assertIn("🧠 Thinking", modelsMd)
            self.assertIn("🛠️ Tools", modelsMd)
            self.assertIn("⚡ 4-6 GB GPU", modelsMd)
            self.assertIn("⚡ 6-8 GB GPU", modelsMd)
            self.assertIn("Thinking-First Tip", modelsMd)
            # Thinking model must be sorted before non-thinking coder model
            self.assertLess(modelsMd.index("qwen3.5:4b"), modelsMd.index("qwen2.5-coder:7b"))

            statusOut = processHookPayload(
                hookPayload={"invocationNum": 0, "lastUserInput": "!local status"},
                dataDir=str(dataDir),
                ollamaClientFactory=lambda cfg: OllamaClient(transport=httpx.MockTransport(handler)),
            )
            statusMd = statusOut["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("style: `concise`", statusMd)
            self.assertIn("budget: `1200` chars / `40s`", statusMd)
            self.assertIn("Micro-Step Loop:", statusMd)

            thinkDetailedOut = processHookPayload(
                hookPayload={"invocationNum": 0, "lastUserInput": "!local think detailed"},
                dataDir=str(dataDir),
                ollamaClientFactory=lambda cfg: OllamaClient(transport=httpx.MockTransport(handler)),
            )
            self.assertIn("`detailed`", thinkDetailedOut["injectSteps"][0]["systemMessage"]["systemMessage"])

            microOffOut = processHookPayload(
                hookPayload={"invocationNum": 0, "lastUserInput": "!local microstep off"},
                dataDir=str(dataDir),
                ollamaClientFactory=lambda cfg: OllamaClient(transport=httpx.MockTransport(handler)),
            )
            microOffMd = microOffOut["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("`off`", microOffMd)
            self.assertIn("Inactive", microOffMd)

            microOnOut = processHookPayload(
                hookPayload={"invocationNum": 0, "lastUserInput": "!local microstep on"},
                dataDir=str(dataDir),
                ollamaClientFactory=lambda cfg: OllamaClient(transport=httpx.MockTransport(handler)),
            )
            microOnMd = microOnOut["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("`on`", microOnMd)
            self.assertIn("Active", microOnMd)

    def testNewerHookSupersedesOlderRunningHook(self) -> None:
        import threading

        with tempfile.TemporaryDirectory() as tempDir:
            dataDir = Path(tempDir) / "data"
            workspaceDir = Path(tempDir) / "workspace"
            workspaceDir.mkdir(parents=True, exist_ok=True)

            enteredFirst = threading.Event()
            releaseFirst = threading.Event()

            def firstHandler(request: httpx.Request) -> httpx.Response:
                enteredFirst.set()
                releaseFirst.wait(timeout=3.0)
                body = json.dumps(
                    {"message": {"content": "STALE_OLD_ANSWER"}, "done": True, "done_reason": "stop"}
                ).encode("utf-8")
                return httpx.Response(200, content=body)

            def secondHandler(request: httpx.Request) -> httpx.Response:
                body = json.dumps(
                    {"message": {"content": "FRESH_NEW_ANSWER"}, "done": True, "done_reason": "stop"}
                ).encode("utf-8")
                return httpx.Response(200, content=body)

            firstOutHolder: dict = {}

            def runFirst() -> None:
                firstOutHolder["res"] = processHookPayload(
                    hookPayload={
                        "invocationNum": 0,
                        "lastUserInput": "!local old reverted prompt",
                        "workspacePaths": [str(workspaceDir)],
                    },
                    dataDir=str(dataDir),
                    ollamaClientFactory=lambda cfg: OllamaClient(transport=httpx.MockTransport(firstHandler)),
                )

            t1 = threading.Thread(target=runFirst)
            t1.start()
            self.assertTrue(enteredFirst.wait(timeout=3.0))

            # Start a newer hook while the older one is still in-flight
            secondOut = processHookPayload(
                hookPayload={
                    "invocationNum": 0,
                    "lastUserInput": "!local new active prompt",
                    "workspacePaths": [str(workspaceDir)],
                },
                dataDir=str(dataDir),
                ollamaClientFactory=lambda cfg: OllamaClient(transport=httpx.MockTransport(secondHandler)),
            )
            releaseFirst.set()
            t1.join(timeout=3.0)

            self.assertEqual(secondOut["terminationBehavior"], "terminate")
            self.assertIn("FRESH_NEW_ANSWER", secondOut["injectSteps"][0]["systemMessage"]["systemMessage"])
            self.assertIn("superseded", firstOutHolder["res"]["injectSteps"][0]["systemMessage"]["systemMessage"])

            # History and liveHookTask.json must belong ONLY to the newer hook, never overwritten by stale run
            from src.configManager import ConfigManager

            historyPath = ConfigManager(dataDir=str(dataDir)).getHistoryFilePath(str(workspaceDir))
            historyData = json.loads(historyPath.read_text(encoding="utf-8"))
            self.assertEqual(len(historyData), 2)
            self.assertEqual(historyData[1]["content"], "FRESH_NEW_ANSWER")


if __name__ == "__main__":
    unittest.main()

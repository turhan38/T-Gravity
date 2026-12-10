# Unit tests for LocalAgentEngine (including AST self-correction loop)
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from src.localAgentEngine import LocalAgentEngine
from src.ollamaClient import OllamaClient


class TestLocalAgentEngine(unittest.TestCase):
    """Tests multi-turn tool calling, AST self-correction, streaming, and error handling."""

    def testSelfCorrectionOnBrokenPythonFile(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            stepCounter = {"turn": 0}

            def handler(request: httpx.Request) -> httpx.Response:
                stepCounter["turn"] += 1
                if stepCounter["turn"] == 1:
                    # Model initially writes a file with a syntax error
                    return httpx.Response(
                        200,
                        json={
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "writeFile",
                                            "arguments": {"path": "calc.py", "content": "def add(a, b)\n    return a+b\n"},
                                        }
                                    }
                                ],
                            },
                            "done": True,
                        },
                    )
                if stepCounter["turn"] == 2:
                    # Model tries to finish without fixing -> engine must inject self-correction warning
                    return httpx.Response(
                        200,
                        json={"message": {"role": "assistant", "content": "Done!"}, "done": True},
                    )
                if stepCounter["turn"] == 3:
                    # Model receives the AST warning and fixes the file
                    return httpx.Response(
                        200,
                        json={
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "writeFile",
                                            "arguments": {
                                                "path": "calc.py",
                                                "content": "def add(a, b):\n    return a + b\n\nprint(add(2, 3))\n",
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
                        "message": {"role": "assistant", "content": "✨ `calc.py` verified and ready."},
                        "done": True,
                    },
                )

            client = OllamaClient(transport=httpx.MockTransport(handler))
            engine = LocalAgentEngine(
                ollamaClient=client,
                config={"activeModel": "qwen3.5:4b", "permissionMode": "safeEdit", "maxIterations": 6},
            )
            result = engine.runAgentTurn(userPrompt="Create calc.py", workspacePath=tempDir)

            self.assertTrue(result["ok"])
            self.assertEqual(stepCounter["turn"], 4)
            self.assertIn("calc.py", result["reply"])
            self.assertIn("def add(a, b):", (Path(tempDir) / "calc.py").read_text(encoding="utf-8"))

    def testStreamEventsOrderAndCancellation(self) -> None:
        streamBody = "\n".join(
            [
                json.dumps({"message": {"content": "First "}, "done": False}),
                json.dumps({"message": {"content": "reply"}, "done": False}),
                json.dumps({"message": {"content": ""}, "done": True, "done_reason": "stop"}),
            ]
        ).encode("utf-8")

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=streamBody)

        events: list[dict] = []
        with tempfile.TemporaryDirectory() as tempDir:
            client = OllamaClient(transport=httpx.MockTransport(handler))
            engine = LocalAgentEngine(
                ollamaClient=client,
                config={"activeModel": "qwen3.5:4b", "permissionMode": "chatOnly"},
            )
            result = engine.runAgentTurn(
                userPrompt="Hello",
                workspacePath=tempDir,
                onEvent=lambda ev: events.append(ev),
                useStream=True,
            )

            self.assertTrue(result["ok"])
            self.assertEqual(result["reply"], "First reply")
            self.assertEqual(events[0]["type"], "iterationStart")

    def testOllamaOfflineReturnsClearError(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused", request=request)

        with tempfile.TemporaryDirectory() as tempDir:
            client = OllamaClient(transport=httpx.MockTransport(handler))
            engine = LocalAgentEngine(ollamaClient=client, config={"activeModel": "qwen3.5:4b"})
            result = engine.runAgentTurn(userPrompt="Test", workspacePath=tempDir)

            self.assertFalse(result["ok"])
            self.assertIn("Could not connect", result["error"])

    def testEmptyFinalReplyAfterToolCallsProducesSummary(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            turn = {"idx": 0}

            def handler(request: httpx.Request) -> httpx.Response:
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
                                            "name": "writeFile",
                                            "arguments": {"path": "ok.py", "content": "print('ok')\n"},
                                        }
                                    }
                                ],
                            },
                            "done": True,
                        },
                    )
                # Model returns empty final text after completing tool call
                return httpx.Response(
                    200,
                    json={"message": {"role": "assistant", "content": ""}, "done": True},
                )

            client = OllamaClient(transport=httpx.MockTransport(handler))
            engine = LocalAgentEngine(
                ollamaClient=client,
                config={"activeModel": "qwen3.5:4b", "permissionMode": "safeEdit"},
            )
            result = engine.runAgentTurn(userPrompt="Create ok.py", workspacePath=tempDir)

            self.assertTrue(result["ok"])
            self.assertIn("ok.py", result["reply"])
            self.assertNotIn("empty response", result["reply"])

    def testRejectsFabricatedDiffAndForcesRealToolCall(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            targetFile = Path(tempDir) / "app.py"
            targetFile.write_text("X = 1\n", encoding="utf-8")
            stepCounter = {"turn": 0}

            def handler(request: httpx.Request) -> httpx.Response:
                stepCounter["turn"] += 1
                if stepCounter["turn"] == 1:
                    # Model hallucinates a fake <SYSTEM_MESSAGE> and fake diff without calling any tool
                    return httpx.Response(
                        200,
                        json={
                            "message": {
                                "role": "assistant",
                                "content": (
                                    "<SYSTEM_MESSAGE>\n🛠️ Local Tools Used:\n"
                                    "```diff\n-X = 1\n+X = 2\n```\n</SYSTEM_MESSAGE>"
                                ),
                            },
                            "done": True,
                        },
                    )
                if stepCounter["turn"] == 2:
                    # After corrective prompt, model makes a real editFile tool call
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
                                            "arguments": {"path": "app.py", "target": "X = 1", "replacement": "X = 2"},
                                        }
                                    }
                                ],
                            },
                            "done": True,
                        },
                    )
                return httpx.Response(
                    200,
                    json={"message": {"role": "assistant", "content": "✨ Updated `app.py` to X = 2."}, "done": True},
                )

            client = OllamaClient(transport=httpx.MockTransport(handler))
            engine = LocalAgentEngine(
                ollamaClient=client,
                config={"activeModel": "qwen2.5-coder:7b", "permissionMode": "safeEdit", "maxIterations": 6},
            )
            result = engine.runAgentTurn(userPrompt="Set X to 2 in app.py", workspacePath=tempDir)

            self.assertTrue(result["ok"])
            self.assertEqual(stepCounter["turn"], 3)
            self.assertEqual(len(result["changedFiles"]), 1)
            self.assertEqual(targetFile.read_text(encoding="utf-8"), "X = 2\n")

    def testRejectsPlainProseFakeFixClaimAndForcesRealToolCall(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            targetFile = Path(tempDir) / "hesap_makinesi.py"
            targetFile.write_text("VAL = 1\n", encoding="utf-8")
            stepCounter = {"turn": 0}

            def handler(request: httpx.Request) -> httpx.Response:
                stepCounter["turn"] += 1
                if stepCounter["turn"] == 1:
                    return httpx.Response(
                        200,
                        json={
                            "message": {
                                "role": "assistant",
                                "content": "Özür dilerim, hataları düzelttim ve dosyayı güncelledim.",
                            },
                            "done": True,
                        },
                    )
                if stepCounter["turn"] == 2:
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
                                                "path": "hesap_makinesi.py",
                                                "target": "VAL = 1",
                                                "replacement": "VAL = 42",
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
                    json={"message": {"role": "assistant", "content": "✨ Updated `hesap_makinesi.py`."}, "done": True},
                )

            client = OllamaClient(transport=httpx.MockTransport(handler))
            engine = LocalAgentEngine(
                ollamaClient=client,
                config={"activeModel": "qwen2.5-coder:7b", "permissionMode": "safeEdit", "maxIterations": 6},
            )
            result = engine.runAgentTurn(
                userPrompt="hesap_makinesi.py dosyasındaki hataları düzelt",
                workspacePath=tempDir,
            )

            self.assertTrue(result["ok"])
            self.assertEqual(stepCounter["turn"], 3)
            self.assertEqual(len(result["changedFiles"]), 1)
            self.assertEqual(targetFile.read_text(encoding="utf-8"), "VAL = 42\n")

    def testPrependsHonestWarningWhenModelStillRefusesToEdit(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            targetFile = Path(tempDir) / "app.py"
            targetFile.write_text("X = 1\n", encoding="utf-8")

            def handler(request: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    json={"message": {"role": "assistant", "content": "I fixed app.py."}, "done": True},
                )

            client = OllamaClient(transport=httpx.MockTransport(handler))
            engine = LocalAgentEngine(
                ollamaClient=client,
                config={"activeModel": "qwen2.5-coder:7b", "permissionMode": "safeEdit", "maxIterations": 6},
            )
            result = engine.runAgentTurn(userPrompt="Fix app.py", workspacePath=tempDir)

            self.assertTrue(result["ok"])
            self.assertEqual(result["changedFiles"], [])
            self.assertIn("No files were actually modified on disk", result["reply"])
            self.assertEqual(targetFile.read_text(encoding="utf-8"), "X = 1\n")

    def testRetryDropsPoisonedHistoryMessages(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            targetFile = Path(tempDir) / "app.py"
            targetFile.write_text("X = 1\n", encoding="utf-8")
            stepCounter = {"turn": 0}

            def handler(request: httpx.Request) -> httpx.Response:
                stepCounter["turn"] += 1
                body = json.loads(request.content.decode("utf-8"))
                if stepCounter["turn"] == 1:
                    # Turn 1 still includes history: system + 2 history + user = 4 messages
                    self.assertEqual(len(body["messages"]), 4)
                    return httpx.Response(
                        200,
                        json={"message": {"role": "assistant", "content": "Özür dilerim, hataları düzelttim."}, "done": True},
                    )
                if stepCounter["turn"] == 2:
                    # Poisoned prior history must be dropped on retry: only system + corrective user remain
                    self.assertEqual(len(body["messages"]), 2)
                    self.assertEqual(body["messages"][0]["role"], "system")
                    self.assertEqual(body["messages"][1]["role"], "user")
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
                                            "arguments": {"path": "app.py", "target": "X = 1", "replacement": "X = 99"},
                                        }
                                    }
                                ],
                            },
                            "done": True,
                        },
                    )
                return httpx.Response(
                    200,
                    json={"message": {"role": "assistant", "content": "✨ Fixed `app.py`."}, "done": True},
                )

            client = OllamaClient(transport=httpx.MockTransport(handler))
            engine = LocalAgentEngine(
                ollamaClient=client,
                config={"activeModel": "qwen2.5-coder:7b", "permissionMode": "safeEdit", "maxIterations": 6},
            )
            result = engine.runAgentTurn(
                userPrompt="Fix app.py",
                workspacePath=tempDir,
                historyMessages=[
                    {"role": "user", "content": "Fix app.py"},
                    {"role": "assistant", "content": "Özür dilerim, hataları düzelttim."},
                ],
            )

            self.assertTrue(result["ok"])
            self.assertEqual(stepCounter["turn"], 3)
            self.assertEqual(len(result["changedFiles"]), 1)
            self.assertEqual(targetFile.read_text(encoding="utf-8"), "X = 99\n")

    def testPastedCodeSnippetPromptDoesNotTriggerFalseFileRetry(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            stepCounter = {"turn": 0}
            seenToolsArg = {"hasTools": False}

            def handler(request: httpx.Request) -> httpx.Response:
                stepCounter["turn"] += 1
                body = json.loads(request.content.decode("utf-8"))
                seenToolsArg["hasTools"] = bool(body.get("tools"))
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": (
                                "Here is the improved Tkinter calculator:\n\n"
                                "```python\n"
                                "import tkinter as tk\n"
                                "root = tk.Tk()\n"
                                "root.title('Modern Calc')\n"
                                "btn = tk.Button(root, text='=')\n"
                                "btn.pack()\n"
                                "root.mainloop()\n"
                                "```\n\nUpdated with clean layout."
                            ),
                        },
                        "done": True,
                    },
                )

            pastedPrompt = (
                "import tkinter as tk\n"
                "def calculate():\n"
                "    pass\n"
                "root = tk.Tk()\n"
                "btn = tk.Button(root, text='=', command=calculate)\n"
                "btn.grid(row=0, column=0)\n"
                "root.mainloop() böyle bir hesap makinesi kodum var bana bunu daha arayüz olarak geliştir ve ver"
            )

            client = OllamaClient(transport=httpx.MockTransport(handler))
            engine = LocalAgentEngine(
                ollamaClient=client,
                config={"activeModel": "qwen2.5-coder:7b", "permissionMode": "safeEdit", "maxIterations": 6},
            )
            result = engine.runAgentTurn(userPrompt=pastedPrompt, workspacePath=tempDir)

            self.assertTrue(result["ok"])
            self.assertEqual(stepCounter["turn"], 1)
            self.assertFalse(seenToolsArg["hasTools"])
            self.assertIn("Modern Calc", result["reply"])

    def testSoftDeadlineDeliversPartialStreamedResponse(self) -> None:
        streamLines = "\n".join(
            [
                json.dumps({"message": {"content": "Partial streamed "}, "done": False}),
                json.dumps({"message": {"content": "answer"}, "done": False}),
            ]
        ).encode("utf-8")

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=streamLines)

        with tempfile.TemporaryDirectory() as tempDir:
            client = OllamaClient(transport=httpx.MockTransport(handler))
            engine = LocalAgentEngine(
                ollamaClient=client,
                config={"activeModel": "qwen3.5:4b", "permissionMode": "chatOnly"},
            )
            result = engine.runAgentTurn(
                userPrompt="Explain something",
                workspacePath=tempDir,
                useStream=True,
                softDeadlineSeconds=0.0,
            )

            self.assertTrue(result["ok"])
            self.assertIn("time budget", result["reply"])

    def testRejectsUnnecessaryApprovalPromptAndForcesImmediateEdit(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            targetFile = Path(tempDir) / "hesap_makinesi.py"
            targetFile.write_text(
                "import tkinter as tk\nroot = tk.Tk()\nroot.title('Calc')\nroot.mainloop()\n",
                encoding="utf-8",
            )
            stepCounter = {"turn": 0}

            def handler(request: httpx.Request) -> httpx.Response:
                stepCounter["turn"] += 1
                if stepCounter["turn"] == 1:
                    return httpx.Response(
                        200,
                        json={
                            "message": {
                                "role": "assistant",
                                "content": "Dosyanın içeriğini inceledim. `editFile` fonksiyonunu kullanacağım. Lütfen onaylayın.",
                            },
                            "done": True,
                        },
                    )
                if stepCounter["turn"] == 2:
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
                                                "path": "hesap_makinesi.py",
                                                "target": "root.title('Calc')",
                                                "replacement": "root.title('Modern Calc')",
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
                    json={"message": {"role": "assistant", "content": "✨ Updated `hesap_makinesi.py`."}, "done": True},
                )

            client = OllamaClient(transport=httpx.MockTransport(handler))
            engine = LocalAgentEngine(
                ollamaClient=client,
                config={"activeModel": "qwen2.5-coder:7b", "permissionMode": "fullAgent", "maxIterations": 6},
            )
            result = engine.runAgentTurn(userPrompt="modern arayüz ekle", workspacePath=tempDir)

            self.assertTrue(result["ok"])
            self.assertEqual(stepCounter["turn"], 3)
            self.assertEqual(len(result["changedFiles"]), 1)
            self.assertIn("Modern Calc", targetFile.read_text(encoding="utf-8"))

    def testContinuationPromptLikeOnayliyorumForcesRealToolCall(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            targetFile = Path(tempDir) / "hesap_makinesi.py"
            targetFile.write_text("import tkinter as tk\nTITLE = 'V1'\n", encoding="utf-8")
            stepCounter = {"turn": 0}

            def handler(request: httpx.Request) -> httpx.Response:
                stepCounter["turn"] += 1
                if stepCounter["turn"] == 1:
                    return httpx.Response(
                        200,
                        json={
                            "message": {
                                "role": "assistant",
                                "content": (
                                    "İşte güncellenmiş dosya:\n```python\nimport tkinter as tk\n"
                                    "TITLE = 'V2'\nroot = tk.Tk()\nroot.mainloop()\n```"
                                ),
                            },
                            "done": True,
                        },
                    )
                if stepCounter["turn"] == 2:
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
                                                "path": "hesap_makinesi.py",
                                                "target": "TITLE = 'V1'",
                                                "replacement": "TITLE = 'V2'",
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
                    json={"message": {"role": "assistant", "content": "✨ Saved V2."}, "done": True},
                )

            client = OllamaClient(transport=httpx.MockTransport(handler))
            engine = LocalAgentEngine(
                ollamaClient=client,
                config={"activeModel": "qwen2.5-coder:7b", "permissionMode": "fullAgent", "maxIterations": 6},
            )
            result = engine.runAgentTurn(userPrompt="onaylıyorum", workspacePath=tempDir)

            self.assertTrue(result["ok"])
            self.assertEqual(stepCounter["turn"], 3)
            self.assertEqual(len(result["changedFiles"]), 1)
            self.assertIn("TITLE = 'V2'", targetFile.read_text(encoding="utf-8"))

    def testRetriesWithWriteFileAfterFailedEditInsteadOfGivingUp(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            targetFile = Path(tempDir) / "hesap_makinesi.py"
            targetFile.write_text("VAL = 1\nprint(VAL)\n", encoding="utf-8")
            stepCounter = {"turn": 0}

            def handler(request: httpx.Request) -> httpx.Response:
                stepCounter["turn"] += 1
                if stepCounter["turn"] == 1:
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
                                                "path": "hesap_makinesi.py",
                                                "target": "NON_EXISTENT_LINE",
                                                "replacement": "VAL = 2",
                                            },
                                        }
                                    }
                                ],
                            },
                            "done": True,
                        },
                    )
                if stepCounter["turn"] == 2:
                    # Model tries to give up after failed editFile
                    return httpx.Response(
                        200,
                        json={
                            "message": {
                                "role": "assistant",
                                "content": "Anladım, hedef kod parçasını doğrudan bulamadım. Öncelikle dosyayı kontrol edelim.",
                            },
                            "done": True,
                        },
                    )
                if stepCounter["turn"] == 3:
                    # Corrective recovery prompt forces writeFile
                    return httpx.Response(
                        200,
                        json={
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "writeFile",
                                            "arguments": {"path": "hesap_makinesi.py", "content": "VAL = 2\nprint(VAL)\n"},
                                        }
                                    }
                                ],
                            },
                            "done": True,
                        },
                    )
                return httpx.Response(
                    200,
                    json={"message": {"role": "assistant", "content": "✨ Saved fix."}, "done": True},
                )

            client = OllamaClient(transport=httpx.MockTransport(handler))
            engine = LocalAgentEngine(
                ollamaClient=client,
                config={"activeModel": "qwen2.5-coder:14b", "permissionMode": "fullAgent", "maxIterations": 6},
            )
            result = engine.runAgentTurn(userPrompt="hesap_makinesi.py dosyasını düzelt", workspacePath=tempDir)

            self.assertTrue(result["ok"])
            self.assertEqual(stepCounter["turn"], 4)
            self.assertEqual(len(result["changedFiles"]), 1)
            self.assertEqual(targetFile.read_text(encoding="utf-8"), "VAL = 2\nprint(VAL)\n")

    def testThinkingBudgetCapTransitionsToDirectActionPhase(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            targetFile = Path(tempDir) / "calc.py"
            targetFile.write_text("X = 1\nprint(X)\n", encoding="utf-8")
            requestsSeen: list[dict] = []

            def handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                requestsSeen.append(body)
                callNum = len(requestsSeen)

                if callNum == 1:
                    # Phase 1: thinking enabled with lifted temperature; streams past maxThinkingChars=120
                    chunks = "\n".join(
                        [
                            json.dumps({"message": {"thinking": "Analyzing calc.py bug carefully. " * 3}, "done": False}),
                            json.dumps({"message": {"thinking": "Still reasoning in depth about X = 1. " * 3}, "done": False}),
                            json.dumps({"message": {"thinking": "Should be aborted before this chunk."}, "done": True}),
                        ]
                    ).encode("utf-8")
                    return httpx.Response(200, content=chunks)

                if callNum == 2:
                    # Phase 2: direct action with think=False and original crisp temperature=0.1
                    actionChunk = json.dumps(
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "editFile",
                                            "arguments": {"path": "calc.py", "target": "X = 1", "replacement": "X = 42"},
                                        }
                                    }
                                ],
                            },
                            "done": True,
                            "done_reason": "tool_calls",
                        }
                    ).encode("utf-8")
                    return httpx.Response(200, content=actionChunk)

                # Call 3: final summary after verified edit runs with think=False
                summaryChunk = json.dumps(
                    {"message": {"role": "assistant", "content": "✨ Updated `calc.py` to X = 42."}, "done": True}
                ).encode("utf-8")
                return httpx.Response(200, content=summaryChunk)

            client = OllamaClient(transport=httpx.MockTransport(handler))
            engine = LocalAgentEngine(
                ollamaClient=client,
                config={
                    "activeModel": "qwen3:8b",
                    "permissionMode": "fullAgent",
                    "enableThinking": True,
                    "temperature": 0.1,
                    "maxThinkingChars": 120,
                    "maxThinkingSeconds": 60,
                    "maxIterations": 6,
                },
            )
            result = engine.runAgentTurn(userPrompt="Fix calc.py set X to 42", workspacePath=tempDir, useStream=True)

            self.assertTrue(result["ok"])
            self.assertEqual(len(requestsSeen), 3)
            # Phase 1 used think=True and lifted temp >= 0.55
            self.assertTrue(requestsSeen[0]["think"])
            self.assertGreaterEqual(requestsSeen[0]["options"]["temperature"], 0.55)
            # Phase 2 switched to think=False and restored coding temp=0.1
            self.assertFalse(requestsSeen[1]["think"])
            self.assertEqual(requestsSeen[1]["options"]["temperature"], 0.1)
            # Final summary after verified edit also skipped thinking
            self.assertFalse(requestsSeen[2]["think"])
            self.assertEqual(len(result["changedFiles"]), 1)
            self.assertEqual(targetFile.read_text(encoding="utf-8"), "X = 42\nprint(X)\n")
            self.assertIn("Analyzing calc.py", result["thinking"])

    def testThinkingLoopDetectorCatchesRepeatedReasoning(self) -> None:
        engine = LocalAgentEngine(ollamaClient=OllamaClient(), config={})
        normalReasoning = (
            "First I check the button grid layout and verify each row and column index carefully. "
            "Second I inspect the eval handler to ensure sqrt is mapped to math.sqrt properly. "
            "Third I check digit insertion so typing 1 then 2 appends 2 after 1 instead of deleting. "
            "Fourth I check exponent mapping so caret translates to Python double-asterisk power operator. "
            "Fifth I verify percentage handling converts trailing percent into division by one hundred. "
            "Finally I plan the exact editFile replacement to fix all four methods cleanly without regressions."
        )
        self.assertFalse(engine._detectThinkingLoop(normalReasoning))

        loopingReasoning = (
            "Let me check the digit handler carefully because pressing 2 after 1 deletes the previous character. " * 4
            + "Wait, let me check the digit handler again to be sure about what happens on screen. " * 4
        )
        self.assertTrue(engine._detectThinkingLoop(loopingReasoning))

    def testEstimateModelParamBillionsAndResolveMicroStep(self) -> None:
        from src.localAgentEngine import estimateModelParamBillions, resolveMicroStepActive

        self.assertEqual(estimateModelParamBillions("qwen3.5:4b"), 4.0)
        self.assertEqual(estimateModelParamBillions("qwen3:8b"), 8.0)
        self.assertEqual(estimateModelParamBillions("qwen2.5-coder:7b"), 7.0)
        self.assertEqual(estimateModelParamBillions("qwen2.5-coder:14b"), 14.0)
        self.assertEqual(estimateModelParamBillions("gemma3:12b-it-qat"), 12.0)

        # Auto mode: ON for small/medium models (<= 9B), OFF for large models (> 9B)
        self.assertTrue(resolveMicroStepActive("qwen3.5:4b", "auto")[0])
        self.assertTrue(resolveMicroStepActive("qwen3:8b", "auto")[0])
        self.assertTrue(resolveMicroStepActive("qwen2.5-coder:7b", "auto")[0])
        self.assertFalse(resolveMicroStepActive("qwen2.5-coder:14b", "auto")[0])
        self.assertFalse(resolveMicroStepActive("qwen3:32b", "auto")[0])

        # User can disable on small models ('off') and optionally enable on large models ('on')
        self.assertFalse(resolveMicroStepActive("qwen3.5:4b", "off")[0])
        self.assertTrue(resolveMicroStepActive("qwen2.5-coder:14b", "on")[0])

    def testMicroStepLoopDecomposesAndExecutesStepByStepOnSmallModel(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            calcFile = Path(tempDir) / "calc.py"
            calcFile.write_text("THEME = 'light'\nKEYS = False\n", encoding="utf-8")

            requestsSeen: list[dict] = []

            def handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                requestsSeen.append(body)
                idx = len(requestsSeen)

                if idx == 1:
                    # Phase 1: Micro-Plan (no tools sent)
                    return httpx.Response(
                        200,
                        json={
                            "message": {
                                "role": "assistant",
                                "content": "1. Switch THEME to dark mode.\n2. Enable KEYS keyboard support.",
                            },
                            "done": True,
                        },
                    )
                if idx == 2:
                    # Micro-Step 1/2 edit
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
                                                "path": "calc.py",
                                                "target": "THEME = 'light'",
                                                "replacement": "THEME = 'dark'",
                                            },
                                        }
                                    }
                                ],
                            },
                            "done": True,
                        },
                    )
                if idx == 3:
                    # Micro-Step 2/2 edit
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
                                                "path": "calc.py",
                                                "target": "KEYS = False",
                                                "replacement": "KEYS = True",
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
                        "message": {
                            "role": "assistant",
                            "content": "✨ Updated calc.py with dark theme and keyboard support.",
                        },
                        "done": True,
                    },
                )

            eventsSeen: list[dict] = []
            engine = LocalAgentEngine(
                ollamaClient=OllamaClient(transport=httpx.MockTransport(handler)),
                config={
                    "activeModel": "qwen3.5:4b",
                    "permissionMode": "safeEdit",
                    "microStepMode": "auto",
                    "enableThinking": True,
                },
            )
            result = engine.runAgentTurn(
                userPrompt="calc.py dosyasını geliştir, modern koyu tema ve klavye desteği ekle",
                workspacePath=tempDir,
                onEvent=lambda ev: eventsSeen.append(ev),
                useStream=False,
            )

            self.assertTrue(result["ok"])
            self.assertEqual(len(requestsSeen), 4)
            # Call 1 was Phase-1 plan without tools
            self.assertNotIn("tools", requestsSeen[0])
            # Call 2 and Call 3 executed Micro-Steps 1 and 2 with tools
            self.assertIn("tools", requestsSeen[1])
            self.assertIn("tools", requestsSeen[2])
            self.assertIn("Micro-Step 2/2", requestsSeen[2]["messages"][-1]["content"])
            # Both edits landed cleanly on disk
            self.assertEqual(calcFile.read_text(encoding="utf-8"), "THEME = 'dark'\nKEYS = True\n")
            self.assertTrue(any(ev.get("type") == "microPlan" for ev in eventsSeen))
            self.assertTrue(any(ev.get("type") == "microStepAdvance" for ev in eventsSeen))

    def testMicroStepAutoSkipsLargeModelAndRespectsOnOffOverrides(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            calcFile = Path(tempDir) / "calc.py"
            calcFile.write_text("X = 1\n", encoding="utf-8")

            def runScenario(modelName: str, microMode: str) -> list[dict]:
                seen: list[dict] = []

                def handler(request: httpx.Request) -> httpx.Response:
                    body = json.loads(request.content.decode("utf-8"))
                    seen.append(body)
                    if "tools" not in body:
                        return httpx.Response(
                            200,
                            json={
                                "message": {
                                    "role": "assistant",
                                    "content": "1. Update X value.\n2. Verify file syntax.",
                                },
                                "done": True,
                            },
                        )
                    if len([r for r in seen if "tools" in r]) == 1:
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
                                                    "path": "calc.py",
                                                    "target": "X = 1",
                                                    "replacement": "X = 2",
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
                        json={"message": {"role": "assistant", "content": "Done."}, "done": True},
                    )

                calcFile.write_text("X = 1\n", encoding="utf-8")
                engine = LocalAgentEngine(
                    ollamaClient=OllamaClient(transport=httpx.MockTransport(handler)),
                    config={
                        "activeModel": modelName,
                        "permissionMode": "safeEdit",
                        "microStepMode": microMode,
                    },
                )
                engine.runAgentTurn(
                    userPrompt="calc.py dosyasını geliştir, modern koyu tema ve klavye desteği ekle",
                    workspacePath=tempDir,
                    useStream=False,
                )
                return seen

            # 1. 14B model with auto -> skips plan (first call has tools)
            largeAutoCalls = runScenario("qwen2.5-coder:14b", "auto")
            self.assertIn("tools", largeAutoCalls[0])

            # 2. 14B model with explicit 'on' -> runs plan first (first call has no tools)
            largeForcedOnCalls = runScenario("qwen2.5-coder:14b", "on")
            self.assertNotIn("tools", largeForcedOnCalls[0])

            # 3. 4B model with explicit 'off' -> skips plan (first call has tools)
            smallForcedOffCalls = runScenario("qwen3.5:4b", "off")
            self.assertIn("tools", smallForcedOffCalls[0])

    def testMicroStepPlannerExcludesStalePriorHistoryTurns(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            calcFile = Path(tempDir) / "calc.py"
            calcFile.write_text("THEME = 'light'\n", encoding="utf-8")

            requestsSeen: list[dict] = []

            def handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                requestsSeen.append(body)
                if "tools" not in body:
                    return httpx.Response(
                        200,
                        json={
                            "message": {
                                "role": "assistant",
                                "content": "1. Switch THEME to dark mode.\n2. Confirm file saved.",
                            },
                            "done": True,
                        },
                    )
                if len(requestsSeen) == 2:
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
                                                "path": "calc.py",
                                                "target": "THEME = 'light'",
                                                "replacement": "THEME = 'dark'",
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
                    json={"message": {"role": "assistant", "content": "✨ Dark theme applied."}, "done": True},
                )

            engine = LocalAgentEngine(
                ollamaClient=OllamaClient(transport=httpx.MockTransport(handler)),
                config={"activeModel": "qwen3.5:4b", "permissionMode": "safeEdit", "microStepMode": "auto"},
            )
            result = engine.runAgentTurn(
                userPrompt="calc.py dosyasını geliştir, modern koyu tema ve klavye desteği ekle",
                workspacePath=tempDir,
                historyMessages=[
                    {"role": "user", "content": "OLD_FIXED_BUG: eval hatasını düzelt"},
                    {"role": "assistant", "content": "OLD_FIXED_BUG düzeltildi."},
                ],
                useStream=False,
            )

            self.assertTrue(result["ok"])
            # First call is Micro-Step planner: must contain ONLY [system, new_request], never stale history!
            planMessages = requestsSeen[0]["messages"]
            self.assertEqual(len(planMessages), 2)
            self.assertNotIn("OLD_FIXED_BUG", json.dumps(planMessages, ensure_ascii=False))
            self.assertIn("Concise Reasoning (Chain-of-Draft)", planMessages[0]["content"])

            # Verify detailed style omits Chain-of-Draft rule
            detailedSysPrompt = engine.buildSystemPrompt(
                workspacePath=tempDir,
                permissionMode="safeEdit",
                thinkingStyle="detailed",
            )
            self.assertNotIn("Concise Reasoning (Chain-of-Draft)", detailedSysPrompt)

    def testDuplicateReadFileLoopReturnsActionNudge(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            calcFile = Path(tempDir) / "calc.py"
            calcFile.write_text("X = 1\n", encoding="utf-8")

            requestsSeen: list[dict] = []

            def handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                requestsSeen.append(body)
                idx = len(requestsSeen)
                if idx in (1, 2):
                    # Model tries to read the exact same lines twice in a row
                    return httpx.Response(
                        200,
                        json={
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "readFile",
                                            "arguments": {"path": "calc.py", "startLine": 1, "endLine": 50},
                                        }
                                    }
                                ],
                            },
                            "done": True,
                        },
                    )
                return httpx.Response(
                    200,
                    json={"message": {"role": "assistant", "content": "Done inspecting."}, "done": True},
                )

            engine = LocalAgentEngine(
                ollamaClient=OllamaClient(transport=httpx.MockTransport(handler)),
                config={"activeModel": "qwen3.5:4b", "permissionMode": "safeEdit", "microStepMode": "off"},
            )
            result = engine.runAgentTurn(
                userPrompt="inspect calc.py",
                workspacePath=tempDir,
                useStream=False,
            )
            self.assertTrue(result["ok"])
            # On call 3, the second readFile tool response must contain the duplicate-read nudge
            lastToolMsg = requestsSeen[2]["messages"][-1]["content"]
            self.assertIn("ALREADY read these exact lines", lastToolMsg)


if __name__ == "__main__":
    unittest.main()

# Unit tests for multi-language validators, .tgravity.json loader, and project verification loop
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Optional

from src.engine.loop import LocalAgentEngine
from src.projectConfig import ProjectConfigLoader
from src.toolExecutor import ToolExecutor
from src.tools.validators import ValidatorRegistry


class FakeVerifyOllamaClient:
    """Scripted provider stub for testing the .tgravity.json self-testing verification loop."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chatOnce(
        self,
        modelName: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        enableThinking: bool = False,
        options: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        self.calls.append({"model": modelName, "messages": list(messages), "tools": tools})
        if self.responses:
            return self.responses.pop(0)
        return {"content": "Done.", "thinking": "", "toolCalls": [], "doneReason": "stop"}


class TestProjectConfigAndValidators(unittest.TestCase):
    def testHtmlCssValidatorCatchesHtmlInStyleAndUnclosedCss(self) -> None:
        with tempfile.TemporaryDirectory() as tmpDir:
            executor = ToolExecutor(workspaceRoot=tmpDir, permissionMode="fullWorkspace")

            # Valid HTML + CSS succeeds
            goodHtml = "<!doctype html><html><head><style>body { color: #333; }</style></head><body><h1>Hi</h1></body></html>"
            okRes = executor.executeTool("writeFile", {"path": "index.html", "content": goodHtml})
            self.assertTrue(okRes["ok"])
            self.assertTrue(okRes["validation"]["isValid"])

            # Invalid HTML tag inside <style> triggers atomic rollback
            badHtml = "<html><head><style>body { color: red; } <h1>Oops</h1></style></head><body></body></html>"
            badRes = executor.executeTool("writeFile", {"path": "index.html", "content": badHtml})
            self.assertFalse(badRes["ok"])
            self.assertIn("HTML markup", badRes["error"])
            # Original good content must be preserved after rollback
            self.assertEqual(Path(tmpDir, "index.html").read_text(encoding="utf-8"), goodHtml)

            # Valid CSS succeeds, unclosed CSS brace rolls back
            goodCss = ".card { padding: 12px; /* ok */ }\n"
            cssOk = executor.executeTool("writeFile", {"path": "styles.css", "content": goodCss})
            self.assertTrue(cssOk["ok"])
            self.assertTrue(cssOk["validation"]["isValid"])

            badCss = ".card { padding: 12px;\n"
            cssBad = executor.executeTool("writeFile", {"path": "styles.css", "content": badCss})
            self.assertFalse(cssBad["ok"])
            self.assertEqual(Path(tmpDir, "styles.css").read_text(encoding="utf-8"), goodCss)

    def testJsTsValidatorValidatesJsAndTs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpDir:
            executor = ToolExecutor(workspaceRoot=tmpDir, permissionMode="fullWorkspace")

            # Valid JS
            goodJs = "export function add(a, b) { return a + b; }\n"
            resOk = executor.executeTool("writeFile", {"path": "math.js", "content": goodJs})
            self.assertTrue(resOk["ok"])
            self.assertTrue(resOk["validation"]["isValid"])

            # Broken JS syntax rolls back
            badJs = "export function add(a, b) { return a + ; }\n"
            resBad = executor.executeTool("writeFile", {"path": "math.js", "content": badJs})
            self.assertFalse(resBad["ok"])
            self.assertEqual(Path(tmpDir, "math.js").read_text(encoding="utf-8"), goodJs)

            # Valid TS with braces inside strings/comments
            goodTs = 'const msg: string = "{not a brace}"; // }\nexport const ok = (x: number): number => { return x * 2; };\n'
            tsOk = executor.executeTool("writeFile", {"path": "util.ts", "content": goodTs})
            self.assertTrue(tsOk["ok"])
            self.assertTrue(tsOk["validation"]["isValid"])

            # Broken TS (unclosed brace) rolls back
            badTs = "export const broken = (x: number): number => { return x * 2;\n"
            tsBad = executor.executeTool("writeFile", {"path": "util.ts", "content": badTs})
            self.assertFalse(tsBad["ok"])
            self.assertEqual(Path(tmpDir, "util.ts").read_text(encoding="utf-8"), goodTs)

    def testValidatorRegistryRespectsEnabledMap(self) -> None:
        registry = ValidatorRegistry(enabledMap={"htmlCss": False, "javascript": True})
        htmlResult = registry.validate("index.html", "<style>body {</style>")
        self.assertIsNone(htmlResult)
        tsResult = registry.validate("app.ts", "function x() {")
        self.assertIsNotNone(tsResult)
        self.assertFalse(tsResult["isValid"])

    def testProjectConfigLoaderMergesOverridesAndHandlesCorruptJson(self) -> None:
        loader = ProjectConfigLoader()
        with tempfile.TemporaryDirectory() as tmpDir:
            # Missing .tgravity.json returns defaults
            missingCfg = loader.loadForWorkspace(tmpDir)
            self.assertFalse(missingCfg["found"])
            self.assertFalse(missingCfg["verify"]["enabled"])

            # Corrupt .tgravity.json falls back cleanly
            cfgPath = Path(tmpDir) / ".tgravity.json"
            cfgPath.write_text("{ broken json", encoding="utf-8")
            corruptCfg = loader.loadForWorkspace(tmpDir)
            self.assertFalse(corruptCfg["found"])

            # Valid .tgravity.json merges without mutating global config
            cfgPath.write_text(
                json.dumps(
                    {
                        "model": "qwen3:8b",
                        "thinkingStyle": "concise",
                        "microStepMode": "off",
                        "contextLength": 8192,
                        "temperature": 0.15,
                        "ignoreDirs": ["generated_out"],
                        "validators": {"htmlCss": False},
                        "verify": {
                            "enabled": True,
                            "commands": ["pytest -q"],
                            "timeoutSeconds": 20,
                            "maxAutoFixRetries": 1,
                        },
                    }
                ),
                encoding="utf-8",
            )
            loaded = loader.loadForWorkspace(tmpDir)
            self.assertTrue(loaded["found"])
            self.assertEqual(loaded["ignoreDirs"], ["generated_out"])
            self.assertFalse(loaded["validators"]["htmlCss"])
            self.assertTrue(loaded["validators"]["python"])
            self.assertTrue(loaded["verify"]["enabled"])
            self.assertEqual(loaded["verify"]["commands"], ["pytest -q"])
            self.assertEqual(loaded["verify"]["maxAutoFixRetries"], 1)

            globalCfg = {"activeModel": "gemma4:e4b", "thinkingStyle": "detailed", "contextLength": 16384}
            merged = loader.mergeIntoConfig(globalCfg, loaded)
            self.assertEqual(merged["activeModel"], "qwen3:8b")
            self.assertEqual(merged["thinkingStyle"], "concise")
            self.assertEqual(merged["contextLength"], 8192)
            # Global config must remain untouched
            self.assertEqual(globalCfg["activeModel"], "gemma4:e4b")

    def testProjectVerifySelfTestingLoopAutoFixesFailingCheck(self) -> None:
        with tempfile.TemporaryDirectory() as tmpDir:
            pyExe = f'"{sys.executable}"'
            verifyCmd = f"{pyExe} -B check_app.py"
            Path(tmpDir, "check_app.py").write_text(
                "import app\nassert app.VAL == 2, f'expected 2 got {app.VAL}'\n",
                encoding="utf-8",
            )
            Path(tmpDir, ".tgravity.json").write_text(
                json.dumps(
                    {
                        "microStepMode": "off",
                        "verify": {
                            "enabled": True,
                            "commands": [verifyCmd],
                            "timeoutSeconds": 15,
                            "maxAutoFixRetries": 2,
                        },
                    }
                ),
                encoding="utf-8",
            )

            fakeClient = FakeVerifyOllamaClient(
                responses=[
                    # Step 1: write VAL = 1 (passes syntax, will fail verify)
                    {
                        "content": "",
                        "thinking": "",
                        "toolCalls": [
                            {"function": {"name": "writeFile", "arguments": {"path": "app.py", "content": "VAL = 1\n"}}}
                        ],
                        "doneReason": "stop",
                    },
                    # Step 2: model thinks it's done -> triggers projectVerify -> fails!
                    {"content": "Set VAL to 1.", "thinking": "", "toolCalls": [], "doneReason": "stop"},
                    # Step 3: model receives verify failure and writes VAL = 2
                    {
                        "content": "",
                        "thinking": "",
                        "toolCalls": [
                            {"function": {"name": "writeFile", "arguments": {"path": "app.py", "content": "VAL = 2\n"}}}
                        ],
                        "doneReason": "stop",
                    },
                    # Step 4: model summarizes -> projectVerify runs again -> passes!
                    {"content": "Fixed VAL to 2 and all checks pass.", "thinking": "", "toolCalls": [], "doneReason": "stop"},
                ]
            )

            engine = LocalAgentEngine(
                ollamaClient=fakeClient,  # type: ignore[arg-type]
                config={
                    "activeModel": "gemma4:e4b",
                    "permissionMode": "fullWorkspace",
                    "enableThinking": False,
                    "maxIterations": 8,
                },
            )
            result = engine.runAgentTurn(
                userPrompt="Update app.py so VAL is 2",
                workspacePath=tmpDir,
                useStream=False,
            )

            self.assertTrue(result["ok"])
            self.assertEqual(Path(tmpDir, "app.py").read_text(encoding="utf-8"), "VAL = 2\n")
            verifyLogs = [log for log in result["toolLogs"] if log.get("toolName") == "projectVerify"]
            self.assertEqual(len(verifyLogs), 2)
            self.assertFalse(verifyLogs[0]["ok"])
            self.assertTrue(verifyLogs[1]["ok"])

    def testProjectVerifyBlocksUnsafeCommand(self) -> None:
        with tempfile.TemporaryDirectory() as tmpDir:
            Path(tmpDir, ".tgravity.json").write_text(
                json.dumps(
                    {
                        "microStepMode": "off",
                        "verify": {
                            "enabled": True,
                            "commands": ["rm -rf /"],
                            "timeoutSeconds": 10,
                            "maxAutoFixRetries": 1,
                        },
                    }
                ),
                encoding="utf-8",
            )
            fakeClient = FakeVerifyOllamaClient(
                responses=[
                    {
                        "content": "",
                        "thinking": "",
                        "toolCalls": [
                            {"function": {"name": "writeFile", "arguments": {"path": "a.py", "content": "X = 1\n"}}}
                        ],
                        "doneReason": "stop",
                    },
                    {"content": "Updated a.py.", "thinking": "", "toolCalls": [], "doneReason": "stop"},
                ]
            )
            engine = LocalAgentEngine(
                ollamaClient=fakeClient,  # type: ignore[arg-type]
                config={
                    "activeModel": "gemma4:e4b",
                    "permissionMode": "fullWorkspace",
                    "enableThinking": False,
                    "maxIterations": 6,
                },
            )
            result = engine.runAgentTurn(userPrompt="Create a.py", workspacePath=tmpDir, useStream=False)
            self.assertTrue(result["ok"])
            verifyLogs = [log for log in result["toolLogs"] if log.get("toolName") == "projectVerify"]
            self.assertEqual(len(verifyLogs), 1)
            self.assertFalse(verifyLogs[0]["ok"])
            self.assertIn("Skipped unsafe verify command", verifyLogs[0]["summary"])


if __name__ == "__main__":
    unittest.main()

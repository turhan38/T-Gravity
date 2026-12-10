# Unit and integration tests for RepoMapper (AST/structural outlines, import centrality, cache, and !local map)
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, Optional

from src.engine.loop import LocalAgentEngine
from src.hookEntrypoint import processHookPayload
from src.messageRouter import MessageRouter
from src.tools.repoMapper import SCHEMA_VERSION, RepoMapper


class FakeRepoMapOllamaClient:
    """Captures system prompt sent by LocalAgentEngine to verify Repo Map injection."""

    def __init__(self) -> None:
        self.capturedMessages: list[list[dict[str, Any]]] = []

    def chatOnce(
        self,
        modelName: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        enableThinking: bool = False,
        options: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        self.capturedMessages.append(list(messages))
        return {"content": "Explained.", "thinking": "", "toolCalls": [], "doneReason": "stop"}


class TestRepoMapper(unittest.TestCase):
    def testExtractsPythonJsHtmlCssAndRanksByImportCentrality(self) -> None:
        with tempfile.TemporaryDirectory() as wsDir, tempfile.TemporaryDirectory() as dataDir:
            ws = Path(wsDir)
            (ws / "src").mkdir()
            (ws / "src" / "coreAuth.py").write_text(
                "class AuthService:\n    def login(self, user):\n        return True\n\ndef hash_pw(raw):\n    return raw\n",
                encoding="utf-8",
            )
            (ws / "src" / "routes.py").write_text(
                "from src.coreAuth import AuthService\n\ndef handle_login():\n    return AuthService().login('a')\n",
                encoding="utf-8",
            )
            (ws / "src" / "cli.py").write_text(
                "import src.coreAuth\n\ndef run_cli():\n    pass\n",
                encoding="utf-8",
            )
            (ws / "src" / "widget.ts").write_text(
                "export interface UserProfile { id: string; }\nexport function renderUser(u: UserProfile) { return u.id; }\n",
                encoding="utf-8",
            )
            (ws / "index.html").write_text(
                "<html><head><title>Demo App</title></head><body><main id='appRoot'></main></body></html>",
                encoding="utf-8",
            )
            (ws / "styles.css").write_text(".heroCard { color: red; }\n#appRoot { padding: 8px; }\n", encoding="utf-8")

            mapper = RepoMapper(workspaceRoot=wsDir, dataDir=dataDir)
            res = mapper.buildRepoMap(maxTokens=2000)

            self.assertEqual(res["fileCount"], 6)
            self.assertIn("src/coreAuth.py", res["text"])
            self.assertIn("class AuthService [L1-L3]: login", res["text"])
            self.assertIn("def hash_pw(raw) [L5-L6]", res["text"])
            self.assertIn("imported by 2", res["text"])
            self.assertIn("type/iface UserProfile [L1]", res["text"])
            self.assertIn("fn renderUser(u: UserProfile) [L2]", res["text"])
            self.assertIn("<main#appRoot>", res["text"])
            self.assertIn(".heroCard", res["text"])

            # Most-imported module (coreAuth.py) must appear BEFORE routes.py
            self.assertLess(res["text"].index("src/coreAuth.py"), res["text"].index("src/routes.py"))

    def testSkipsMinifiedFilesAndRebuildsOnSchemaMismatch(self) -> None:
        with tempfile.TemporaryDirectory() as wsDir, tempfile.TemporaryDirectory() as dataDir:
            ws = Path(wsDir)
            (ws / "clean.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
            (ws / "bundle.js").write_text("var a=1;" * 800 + "\n", encoding="utf-8")  # > 4000 chars on one line

            mapper = RepoMapper(workspaceRoot=wsDir, dataDir=dataDir)
            res = mapper.buildRepoMap(maxTokens=1000)
            self.assertIn("clean.py", res["text"])
            self.assertNotIn("bundle.js", res["text"])
            self.assertTrue(mapper.cachePath.exists())

            # Tamper schemaVersion -> cache must rebuild cleanly
            cacheData = json.loads(mapper.cachePath.read_text(encoding="utf-8"))
            cacheData["schemaVersion"] = 999
            cacheData["files"]["clean.py"]["symbols"] = ["STALE_SYMBOL"]
            mapper.cachePath.write_text(json.dumps(cacheData), encoding="utf-8")

            res2 = mapper.buildRepoMap(maxTokens=1000)
            self.assertNotIn("STALE_SYMBOL", res2["text"])
            self.assertIn("def ok()", res2["text"])
            rebuiltCache = json.loads(mapper.cachePath.read_text(encoding="utf-8"))
            self.assertEqual(rebuiltCache["schemaVersion"], SCHEMA_VERSION)

    def testPrioritizesSourceDirsOverTestsAndRespectsTokenBudget(self) -> None:
        with tempfile.TemporaryDirectory() as wsDir, tempfile.TemporaryDirectory() as dataDir:
            ws = Path(wsDir)
            (ws / "src").mkdir()
            (ws / "tests").mkdir()
            (ws / "src" / "billing.py").write_text("def calc_invoice():\n    return 42\n", encoding="utf-8")
            for idx in range(15):
                (ws / "tests" / f"test_case_{idx:02d}.py").write_text(
                    f"def test_something_{idx}():\n    assert True\n",
                    encoding="utf-8",
                )

            mapper = RepoMapper(workspaceRoot=wsDir, dataDir=dataDir)
            res = mapper.buildRepoMap(maxTokens=300)
            self.assertIn("src/billing.py", res["text"])
            self.assertLessEqual(res["estimatedTokens"], 360)

    def testEngineInjectsFrozenRepoMapForMultiFileWorkspaceAndLocalMapCommand(self) -> None:
        router = MessageRouter({})
        self.assertEqual(router.parseRouteDecision("!local map", 0), {"action": "command", "command": "map", "arg": ""})

        with tempfile.TemporaryDirectory() as wsDir, tempfile.TemporaryDirectory() as dataDir:
            ws = Path(wsDir)
            (ws / "src").mkdir()
            # 5 files (> 3 file threshold) so small-workspace codeSnapshot is skipped and Repo Map activates
            for name in ("a.py", "b.py", "c.py", "d.py", "e.py"):
                (ws / "src" / name).write_text(f"def fn_{name[0]}():\n    return '{name}'\n", encoding="utf-8")

            fakeClient = FakeRepoMapOllamaClient()
            engine = LocalAgentEngine(
                ollamaClient=fakeClient,  # type: ignore[arg-type]
                config={
                    "activeModel": "gemma4:e4b",
                    "permissionMode": "safeEdit",
                    "enableThinking": False,
                    "microStepMode": "off",
                    "maxIterations": 3,
                },
            )
            res = engine.runAgentTurn(
                userPrompt="Explain the project structure",
                workspacePath=wsDir,
                useStream=False,
                checkpointDataDir=dataDir,
            )
            self.assertTrue(res["ok"])
            sysPrompt = fakeClient.capturedMessages[0][0]["content"]
            self.assertIn("Repository Map (Frozen for This Turn", sysPrompt)
            self.assertIn("src/a.py", sysPrompt)
            self.assertIn("def fn_a()", sysPrompt)

            # !local map via hook
            hookOut = processHookPayload(
                {"lastUserInput": "!local map", "invocationNum": 0, "workspacePaths": [wsDir]},
                dataDir=dataDir,
            )
            mapMsg = hookOut["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("T-Gravity Repository Map", mapMsg)
            self.assertIn("src/a.py", mapMsg)


if __name__ == "__main__":
    unittest.main()

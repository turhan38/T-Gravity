# Unit and integration tests for Copy-on-Write CheckpointManager, Undo/Redo, and !local checkpoint commands
import tempfile
import unittest
from pathlib import Path
from typing import Any, Optional

from src.configManager import ConfigManager
from src.engine.loop import LocalAgentEngine
from src.hookEntrypoint import processHookPayload
from src.messageRouter import MessageRouter
from src.taskSessionManager import TaskSessionManager
from src.toolExecutor import ToolExecutor
from src.tools.checkpointManager import (
    MAX_REDO_CHECKPOINTS,
    MAX_TURN_CHECKPOINTS,
    CheckpointManager,
)


class FakeCheckpointOllamaClient:
    """Scripted LLM stub for testing checkpoint creation during LocalAgentEngine turns."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)

    def chatOnce(
        self,
        modelName: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        enableThinking: bool = False,
        options: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        if self.responses:
            return self.responses.pop(0)
        return {"content": "Done.", "thinking": "", "toolCalls": [], "doneReason": "stop"}


class TestCheckpointManager(unittest.TestCase):
    def testTurnCheckpointUndoAndRedoResetsRevertedFlag(self) -> None:
        with tempfile.TemporaryDirectory() as wsDir, tempfile.TemporaryDirectory() as dataDir:
            appFile = Path(wsDir, "app.py")
            appFile.write_text("X = 1\n", encoding="utf-8")

            manager = CheckpointManager(workspaceRoot=wsDir, dataDir=dataDir)
            session = manager.beginTurn(promptPreview="Set X to 2", modelName="gemma4:e4b")
            executor = ToolExecutor(
                workspaceRoot=wsDir,
                permissionMode="fullAgent",
                preloadedPaths={appFile},
                checkpointSession=session,
            )
            res = executor.executeTool("writeFile", {"path": "app.py", "content": "X = 2\n"})
            self.assertTrue(res["ok"])
            cpId = session.finalize(aborted=False)
            self.assertIsNotNone(cpId)
            self.assertEqual(appFile.read_text(encoding="utf-8"), "X = 2\n")

            # Undo latest turn -> restores X = 1 and creates redo_safety backup
            undoRes = manager.undoLatestTurn()
            self.assertTrue(undoRes["ok"])
            self.assertEqual(undoRes["checkpointId"], cpId)
            self.assertEqual(appFile.read_text(encoding="utf-8"), "X = 1\n")
            redoId = undoRes["redoCheckpointId"]
            self.assertTrue(redoId.startswith("redo_"))

            # UI map shows reverted=True with active redoCheckpointId
            uiMap = manager.getUiCheckpointMap()
            self.assertTrue(uiMap[cpId]["reverted"])
            self.assertEqual(uiMap[cpId]["redoCheckpointId"], redoId)

            # Second undo must NOT ping-pong into redo_safety
            secondUndo = manager.undoLatestTurn()
            self.assertFalse(secondUndo["ok"])

            # Redo via restoreCheckpoint(redoId) -> reapplies X = 2 and resets source turn reverted=False
            redoRes = manager.restoreCheckpoint(redoId)
            self.assertTrue(redoRes["ok"])
            self.assertEqual(appFile.read_text(encoding="utf-8"), "X = 2\n")
            uiMapAfterRedo = manager.getUiCheckpointMap()
            self.assertFalse(uiMapAfterRedo[cpId]["reverted"])
            self.assertEqual(uiMapAfterRedo[cpId]["redoCheckpointId"], "")

            # Now undoLatestTurn targets cpId again cleanly!
            undoAgain = manager.undoLatestTurn()
            self.assertTrue(undoAgain["ok"])
            self.assertEqual(undoAgain["checkpointId"], cpId)
            self.assertEqual(appFile.read_text(encoding="utf-8"), "X = 1\n")

    def testEmptyCheckpointPrunedFromDiskAndIndexAfterNoOp(self) -> None:
        with tempfile.TemporaryDirectory() as wsDir, tempfile.TemporaryDirectory() as dataDir:
            appFile = Path(wsDir, "app.py")
            appFile.write_text("X = 1\n", encoding="utf-8")

            manager = CheckpointManager(workspaceRoot=wsDir, dataDir=dataDir)
            session = manager.beginTurn(promptPreview="No-op turn", modelName="gemma4:e4b")
            session.captureBeforeModify(appFile, "app.py")
            # Disk content unchanged (simulating syntax rollback or reverted write)
            self.assertTrue((manager.workspaceStoreDir / session.checkpointId).exists())
            self.assertEqual(len(manager.listCheckpoints()), 1)

            finalId = session.finalize(aborted=False)
            self.assertIsNone(finalId)
            self.assertFalse((manager.workspaceStoreDir / session.checkpointId).exists())
            self.assertEqual(len(manager.listCheckpoints()), 0)

    def testHardKilledInProgressCheckpointRestoresSafelyWithBackup(self) -> None:
        with tempfile.TemporaryDirectory() as wsDir, tempfile.TemporaryDirectory() as dataDir:
            appFile = Path(wsDir, "app.py")
            appFile.write_text("V = 1\n", encoding="utf-8")

            manager = CheckpointManager(workspaceRoot=wsDir, dataDir=dataDir)
            session = manager.beginTurn(promptPreview="Interrupted turn", modelName="gemma4:e4b")
            session.captureBeforeModify(appFile, "app.py")
            appFile.write_text("V = 99\n", encoding="utf-8")
            # Simulate hard kill: finalize() is NEVER called!

            items = manager.listCheckpoints()
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["status"], "in_progress")

            undoRes = manager.undoLatestTurn()
            self.assertTrue(undoRes["ok"])
            self.assertEqual(appFile.read_text(encoding="utf-8"), "V = 1\n")
            self.assertTrue(undoRes["conflictWarnings"])
            self.assertTrue(undoRes["redoCheckpointId"])

            # Redo still brings back V = 99 from safety backup
            redoRes = manager.restoreCheckpoint(undoRes["redoCheckpointId"])
            self.assertTrue(redoRes["ok"])
            self.assertEqual(appFile.read_text(encoding="utf-8"), "V = 99\n")

    def testNewFileManuallyEditedByUserIsBackedUpBeforeDeletion(self) -> None:
        with tempfile.TemporaryDirectory() as wsDir, tempfile.TemporaryDirectory() as dataDir:
            newFile = Path(wsDir, "sub", "created.py")
            manager = CheckpointManager(workspaceRoot=wsDir, dataDir=dataDir)
            session = manager.beginTurn(promptPreview="Create sub/created.py", modelName="gemma4:e4b")
            session.captureBeforeModify(newFile, "sub/created.py")
            newFile.parent.mkdir(parents=True, exist_ok=True)
            newFile.write_text("A = 1\n", encoding="utf-8")
            cpId = session.finalize(aborted=False)
            self.assertIsNotNone(cpId)

            # User manually expands the newly created file
            newFile.write_text("A = 1\nUSER_WORK = True\n", encoding="utf-8")

            undoRes = manager.undoLatestTurn()
            self.assertTrue(undoRes["ok"])
            self.assertFalse(newFile.exists())
            self.assertIn("sub/created.py", undoRes["deletedFiles"])
            self.assertTrue(undoRes["conflictWarnings"])

            # Safety redo backup preserved user's manual edit!
            redoRes = manager.restoreCheckpoint(undoRes["redoCheckpointId"])
            self.assertTrue(redoRes["ok"])
            self.assertEqual(newFile.read_text(encoding="utf-8"), "A = 1\nUSER_WORK = True\n")

    def testSeparateFifoQuotasAndUiCheckpointMapHidesPrunedRedo(self) -> None:
        with tempfile.TemporaryDirectory() as wsDir, tempfile.TemporaryDirectory() as dataDir:
            fPath = Path(wsDir, "counter.txt")
            fPath.write_text("0\n", encoding="utf-8")
            manager = CheckpointManager(workspaceRoot=wsDir, dataDir=dataDir)

            createdTurnIds: list[str] = []
            for idx in range(1, MAX_TURN_CHECKPOINTS + 4):
                session = manager.beginTurn(promptPreview=f"Step {idx}", modelName="gemma4:e4b")
                session.captureBeforeModify(fPath, "counter.txt")
                fPath.write_text(f"{idx}\n", encoding="utf-8")
                cpId = session.finalize(aborted=False)
                assert cpId is not None
                createdTurnIds.append(cpId)

            # Only last MAX_TURN_CHECKPOINTS turns kept
            turns = manager.listCheckpoints(limit=50, includeRedo=False)
            self.assertEqual(len(turns), MAX_TURN_CHECKPOINTS)
            uiMap = manager.getUiCheckpointMap()
            self.assertNotIn(createdTurnIds[0], uiMap)
            self.assertIn(createdTurnIds[-1], uiMap)

            # Generate more than MAX_REDO_CHECKPOINTS redo backups and verify turn history is untouched
            firstRevertedTurnId = createdTurnIds[-1]
            for j in range(MAX_REDO_CHECKPOINTS + 2):
                targetId = createdTurnIds[-(j + 1)]
                res = manager.restoreCheckpoint(targetId)
                self.assertTrue(res["ok"])

            turnsAfterRedos = manager.listCheckpoints(limit=50, includeRedo=False)
            self.assertEqual(len(turnsAfterRedos), MAX_TURN_CHECKPOINTS)
            allEntries = manager.listCheckpoints(limit=50, includeRedo=True)
            redoEntries = [e for e in allEntries if e.get("kind") == "redo_safety"]
            self.assertEqual(len(redoEntries), MAX_REDO_CHECKPOINTS)

            # Oldest reverted turn's redo_safety was pruned -> UI map must expose empty redoCheckpointId
            uiMapAfter = manager.getUiCheckpointMap()
            self.assertTrue(uiMapAfter[firstRevertedTurnId]["reverted"])
            self.assertEqual(uiMapAfter[firstRevertedTurnId]["redoCheckpointId"], "")

    def testHookCommandsAndEngineIntegrationWithShellWarning(self) -> None:
        router = MessageRouter({})
        self.assertEqual(router.parseRouteDecision("!local undo", 0)["command"], "undo")
        self.assertEqual(router.parseRouteDecision("!local checkpoints", 0)["command"], "checkpoints")
        self.assertEqual(router.parseRouteDecision("!local restore cp_123", 0), {"action": "command", "command": "restore", "arg": "cp_123"})

        with tempfile.TemporaryDirectory() as wsDir, tempfile.TemporaryDirectory() as dataDir:
            appFile = Path(wsDir, "demo.py")
            appFile.write_text("VAL = 1\n", encoding="utf-8")

            fakeClient = FakeCheckpointOllamaClient(
                responses=[
                    {
                        "content": "",
                        "thinking": "",
                        "toolCalls": [
                            {"function": {"name": "writeFile", "arguments": {"path": "demo.py", "content": "VAL = 2\n"}}},
                            {"function": {"name": "runCommand", "arguments": {"command": "echo hi"}}},
                        ],
                        "doneReason": "stop",
                    },
                    {"content": "Updated demo.py to VAL = 2.", "thinking": "", "toolCalls": [], "doneReason": "stop"},
                ]
            )
            engine = LocalAgentEngine(
                ollamaClient=fakeClient,  # type: ignore[arg-type]
                config={
                    "activeModel": "gemma4:e4b",
                    "permissionMode": "fullAgent",
                    "enableThinking": False,
                    "microStepMode": "off",
                    "maxIterations": 6,
                },
            )
            turnRes = engine.runAgentTurn(
                userPrompt="Update demo.py",
                workspacePath=wsDir,
                useStream=False,
                checkpointDataDir=dataDir,
            )
            self.assertTrue(turnRes["ok"])
            cpId = turnRes["checkpointId"]
            self.assertTrue(cpId.startswith("cp_"))
            self.assertEqual(appFile.read_text(encoding="utf-8"), "VAL = 2\n")

            # !local checkpoints via hook
            listOut = processHookPayload(
                {"lastUserInput": "!local checkpoints", "invocationNum": 0, "workspacePaths": [wsDir]},
                dataDir=dataDir,
            )
            listMsg = listOut["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn(cpId, listMsg)

            # !local undo via hook -> reverts demo.py and includes shell side-effect note
            undoOut = processHookPayload(
                {"lastUserInput": "!local undo", "invocationNum": 0, "workspacePaths": [wsDir]},
                dataDir=dataDir,
            )
            msg = undoOut["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("Reverted checkpoint", msg)
            self.assertIn("shell commands", msg)
            self.assertEqual(appFile.read_text(encoding="utf-8"), "VAL = 1\n")

    def testSingleFileSelectiveRestorePreservesOtherFilesAndCreatesBackup(self) -> None:
        with tempfile.TemporaryDirectory() as wsDir, tempfile.TemporaryDirectory() as dataDir:
            fileA = Path(wsDir, "a.py")
            fileB = Path(wsDir, "b.py")
            fileA.write_text("A = 1\n", encoding="utf-8")
            fileB.write_text("B = 1\n", encoding="utf-8")

            manager = CheckpointManager(workspaceRoot=wsDir, dataDir=dataDir)
            session = manager.beginTurn(promptPreview="Update A and B", modelName="gemma4:e4b")
            session.captureBeforeModify(fileA, "a.py")
            session.captureBeforeModify(fileB, "b.py")
            fileA.write_text("A = 2\n", encoding="utf-8")
            fileB.write_text("B = 2\n", encoding="utf-8")
            cpId = session.finalize(aborted=False)
            assert cpId is not None

            # Restore ONLY a.py
            res = manager.restoreSingleFile(cpId, "a.py")
            self.assertTrue(res["ok"])
            self.assertEqual(fileA.read_text(encoding="utf-8"), "A = 1\n")
            self.assertEqual(fileB.read_text(encoding="utf-8"), "B = 2\n")
            self.assertTrue(res["redoCheckpointId"].startswith("redo_"))
            # Whole turn must remain non-reverted since only one file was restored
            self.assertFalse(manager.getUiCheckpointMap()[cpId]["reverted"])

            # Safety backup can reapply a.py = 2
            redoRes = manager.restoreCheckpoint(res["redoCheckpointId"])
            self.assertTrue(redoRes["ok"])
            self.assertEqual(fileA.read_text(encoding="utf-8"), "A = 2\n")

    def testChainRewindRevertsMultipleTurnsInReverseOrderAndTruncatesHistory(self) -> None:
        router = MessageRouter({})
        self.assertEqual(router.parseRouteDecision("!local rewind cp_2", 0), {"action": "command", "command": "rewind", "arg": "cp_2"})

        with tempfile.TemporaryDirectory() as wsDir, tempfile.TemporaryDirectory() as dataDir:
            fPath = Path(wsDir, "state.txt")
            fPath.write_text("v0\n", encoding="utf-8")
            manager = CheckpointManager(workspaceRoot=wsDir, dataDir=dataDir)

            # Turn 1: v0 -> v1
            s1 = manager.beginTurn(promptPreview="Turn 1", modelName="gemma4:e4b")
            s1.captureBeforeModify(fPath, "state.txt")
            fPath.write_text("v1\n", encoding="utf-8")
            cp1 = s1.finalize(aborted=False)
            assert cp1 is not None

            # Turn 2: v1 -> v2
            s2 = manager.beginTurn(promptPreview="Turn 2", modelName="gemma4:e4b")
            s2.captureBeforeModify(fPath, "state.txt")
            fPath.write_text("v2\n", encoding="utf-8")
            cp2 = s2.finalize(aborted=False)
            assert cp2 is not None

            # Turn 3: v2 -> v3 + new file extra.txt
            extraFile = Path(wsDir, "extra.txt")
            s3 = manager.beginTurn(promptPreview="Turn 3", modelName="gemma4:e4b")
            s3.captureBeforeModify(fPath, "state.txt")
            s3.captureBeforeModify(extraFile, "extra.txt")
            fPath.write_text("v3\n", encoding="utf-8")
            extraFile.write_text("extra\n", encoding="utf-8")
            cp3 = s3.finalize(aborted=False)
            assert cp3 is not None

            # Save matching panel history for all 3 turns
            cfgMgr = ConfigManager(dataDir=dataDir)
            sessMgr = TaskSessionManager(configManager=cfgMgr)
            sessMgr.saveHistory(
                [
                    {"role": "user", "content": "Turn 1"},
                    {"role": "assistant", "content": "Done 1", "checkpointId": cp1},
                    {"role": "user", "content": "Turn 2"},
                    {"role": "assistant", "content": "Done 2", "checkpointId": cp2},
                    {"role": "user", "content": "Turn 3"},
                    {"role": "assistant", "content": "Done 3", "checkpointId": cp3},
                ]
            )

            # Chain rewind to cp2 via hook `!local rewind <cp2>` -> reverts Turn 3 then Turn 2, leaves Turn 1 (v1)
            hookOut = processHookPayload(
                {"lastUserInput": f"!local rewind {cp2}", "invocationNum": 0, "workspacePaths": [wsDir]},
                dataDir=dataDir,
            )
            rewindMsg = hookOut["injectSteps"][0]["systemMessage"]["systemMessage"]
            self.assertIn("Rewound 2 turn(s)", rewindMsg)
            self.assertEqual(fPath.read_text(encoding="utf-8"), "v1\n")
            self.assertFalse(extraFile.exists())

            uiMap = manager.getUiCheckpointMap()
            self.assertFalse(uiMap[cp1]["reverted"])
            self.assertTrue(uiMap[cp2]["reverted"])
            self.assertTrue(uiMap[cp3]["reverted"])

            # Truncate history to cp2 -> keeps only Turn 1 (2 messages)
            trunc = sessMgr.truncateHistoryToCheckpoint(cp2)
            self.assertTrue(trunc["truncated"])
            self.assertEqual(trunc["removedCount"], 4)
            self.assertEqual(len(trunc["history"]), 2)
            self.assertEqual(trunc["history"][-1]["checkpointId"], cp1)


if __name__ == "__main__":
    unittest.main()

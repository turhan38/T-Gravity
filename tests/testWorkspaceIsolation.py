# Unit and integration tests for per-workspace chat history, checkpoint isolation, and active workspace sync
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from src.configManager import ConfigManager, normalizeWorkspacePathKey
from src.hookEntrypoint import processHookPayload
from src.taskSessionManager import TaskSessionManager


class TestWorkspaceIsolation(unittest.TestCase):
    def testPerWorkspaceHistoryIsIsolatedAndClearDoesNotAffectOtherProject(self) -> None:
        with tempfile.TemporaryDirectory() as wsX, tempfile.TemporaryDirectory() as wsY, tempfile.TemporaryDirectory() as dataDir:
            cfgMgr = ConfigManager(dataDir=dataDir)
            sessMgr = TaskSessionManager(configManager=cfgMgr)

            sessMgr.saveHistory([{"role": "user", "content": "Hello from Project X"}], workspacePath=wsX)
            sessMgr.saveHistory([{"role": "user", "content": "Hello from Project Y"}], workspacePath=wsY)

            histX = sessMgr.loadHistory(workspacePath=wsX)
            histY = sessMgr.loadHistory(workspacePath=wsY)
            self.assertEqual(len(histX), 1)
            self.assertEqual(histX[0]["content"], "Hello from Project X")
            self.assertEqual(len(histY), 1)
            self.assertEqual(histY[0]["content"], "Hello from Project Y")

            # Clearing Project X must NOT affect Project Y
            sessMgr.clearHistory(workspacePath=wsX)
            self.assertEqual(sessMgr.loadHistory(workspacePath=wsX), [])
            histYAfter = sessMgr.loadHistory(workspacePath=wsY)
            self.assertEqual(len(histYAfter), 1)
            self.assertEqual(histYAfter[0]["content"], "Hello from Project Y")

    def testHookUpdatesActiveWorkspaceEvenOnCloudTurnAndFiltersLiveTask(self) -> None:
        with tempfile.TemporaryDirectory() as wsX, tempfile.TemporaryDirectory() as wsY, tempfile.TemporaryDirectory() as dataDir:
            cfgMgr = ConfigManager(dataDir=dataDir)
            sessMgr = TaskSessionManager(configManager=cfgMgr)

            # Hook invoked on Project X (normal cloud message -> passToCloud) still records activeWorkspace
            outX = processHookPayload(
                {"lastUserInput": "Explain Python decorators", "invocationNum": 0, "workspacePaths": [wsX]},
                dataDir=dataDir,
            )
            self.assertEqual(outX, {})
            regX = cfgMgr.loadWorkspaceRegistry()
            self.assertEqual(normalizeWorkspacePathKey(regX["activeWorkspace"]), normalizeWorkspacePathKey(wsX))

            # Hook invoked on Project Y updates activeWorkspace to Y and keeps X in recentWorkspaces
            outY = processHookPayload(
                {"lastUserInput": "Explain CSS grid", "invocationNum": 0, "workspacePaths": [wsY]},
                dataDir=dataDir,
            )
            self.assertEqual(outY, {})
            regY = cfgMgr.loadWorkspaceRegistry()
            self.assertEqual(normalizeWorkspacePathKey(regY["activeWorkspace"]), normalizeWorkspacePathKey(wsY))
            self.assertEqual(len(regY["recentWorkspaces"]), 2)

            # Live hook task belonging to Project X must NOT leak into Project Y panel
            livePath = cfgMgr.getLiveHookTaskFilePath()
            livePath.write_text(
                json.dumps(
                    {
                        "taskId": "hook-project-x",
                        "status": "running",
                        "workspacePath": wsX,
                        "pid": os.getpid(),
                        "updatedAt": time.time(),
                    }
                ),
                encoding="utf-8",
            )
            self.assertIsNotNone(sessMgr.getLiveExternalTask(workspacePath=wsX))
            self.assertIsNone(sessMgr.getLiveExternalTask(workspacePath=wsY))

    def testWorkspaceRegistryDropsDeletedDirectories(self) -> None:
        with tempfile.TemporaryDirectory() as dataDir:
            cfgMgr = ConfigManager(dataDir=dataDir)
            with tempfile.TemporaryDirectory() as tempWs:
                cfgMgr.recordActiveWorkspace(tempWs)
                self.assertEqual(len(cfgMgr.loadWorkspaceRegistry()["recentWorkspaces"]), 1)
            # After tempWs is deleted, loadWorkspaceRegistry filters it out cleanly
            reg = cfgMgr.loadWorkspaceRegistry()
            self.assertEqual(reg["activeWorkspace"], "")
            self.assertEqual(reg["recentWorkspaces"], [])


if __name__ == "__main__":
    unittest.main()

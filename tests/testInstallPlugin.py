# Unit tests for PluginInstaller template rendering and installation
import json
import tempfile
import unittest
from pathlib import Path

from installPlugin import PYTHON_PLACEHOLDER, PluginInstaller


class TestInstallPlugin(unittest.TestCase):
    """Verifies dynamic Python path substitution and clean T-Gravity plugin installation."""

    def testTemplatesContainPlaceholderNotHardcodedPath(self) -> None:
        projectRoot = Path(__file__).resolve().parent.parent
        hooksText = (projectRoot / "pluginTemplate" / "hooks.json").read_text(encoding="utf-8")
        mcpText = (projectRoot / "pluginTemplate" / "mcp_config.json").read_text(encoding="utf-8")

        self.assertIn(PYTHON_PLACEHOLDER, hooksText)
        self.assertIn(PYTHON_PLACEHOLDER, mcpText)
        self.assertNotIn("C:/Users/", hooksText)
        self.assertNotIn("C:/Users/", mcpText)

    def testInstallerRendersPythonExecutableIntoTargetDirectory(self) -> None:
        projectRoot = Path(__file__).resolve().parent.parent
        customPython = str((projectRoot / "customPythonBin" / "python").resolve())

        with tempfile.TemporaryDirectory() as tempDir:
            targetDir = Path(tempDir) / "installedPlugin"
            installer = PluginInstaller(
                projectRoot=projectRoot,
                targetRoot=targetDir,
                pythonExecutable=customPython,
            )
            installedPath = installer.install()

            self.assertEqual(installedPath, targetDir.resolve())
            hooksData = json.loads((targetDir / "hooks.json").read_text(encoding="utf-8"))
            mcpData = json.loads((targetDir / "mcp_config.json").read_text(encoding="utf-8"))

            expectedPosix = Path(customPython).resolve().as_posix()
            hookCmd = hooksData["t-gravity-router"]["PreInvocation"][0]["command"]
            mcpCmd = mcpData["mcpServers"]["t-gravity"]["command"]

            self.assertEqual(hookCmd, f"{expectedPosix} ./src/hookEntrypoint.py")
            self.assertEqual(mcpCmd, expectedPosix)
            self.assertNotIn(PYTHON_PLACEHOLDER, hookCmd)
            self.assertNotIn(PYTHON_PLACEHOLDER, mcpCmd)
            self.assertTrue((targetDir / "ui" / "dist" / "tGravityApp.html").exists())
            self.assertTrue((targetDir / "src" / "mcpServer.py").exists())
            self.assertTrue((targetDir / "data").is_dir())


if __name__ == "__main__":
    unittest.main()

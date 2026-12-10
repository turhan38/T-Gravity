# Installer script for the T-Gravity Antigravity plugin
import shutil
import sys
from pathlib import Path
from typing import Optional

PLUGIN_DIR_NAME = "t-gravity"
TEMPLATE_FILES = ("plugin.json", "hooks.json", "mcp_config.json")
PYTHON_PLACEHOLDER = "{{PYTHON_EXECUTABLE}}"


class PluginInstaller:
    """Installs T-Gravity source files, rendered configs, and bundled UI into Antigravity's plugin folder."""

    def __init__(
        self,
        projectRoot: Path,
        targetRoot: Optional[Path] = None,
        pythonExecutable: Optional[str] = None,
    ) -> None:
        self.projectRoot = projectRoot.resolve()
        if targetRoot is not None:
            self.targetRoot = targetRoot.resolve()
        else:
            self.targetRoot = Path.home() / ".gemini" / "config" / "plugins" / PLUGIN_DIR_NAME

        resolvedPython = Path(pythonExecutable or sys.executable).resolve()
        self.pythonExecutable = resolvedPython.as_posix()

    def _renderTemplateFile(self, srcFile: Path, destFile: Path) -> None:
        """Substitutes the dynamic Python executable path into a plugin template file."""
        rawText = srcFile.read_text(encoding="utf-8")
        renderedText = rawText.replace(PYTHON_PLACEHOLDER, self.pythonExecutable)
        destFile.write_text(renderedText, encoding="utf-8")

    def install(self) -> Path:
        """Copies plugin files cleanly while preserving existing user configuration data."""
        try:
            print(f"📦 Installing T-Gravity plugin -> {self.targetRoot}")
            print(f"🐍 Python executable: {self.pythonExecutable}")
            self.targetRoot.mkdir(parents=True, exist_ok=True)

            # 1. Render manifest, hook, and MCP config templates with local Python path
            templateDir = self.projectRoot / "pluginTemplate"
            for fileName in TEMPLATE_FILES:
                srcFile = templateDir / fileName
                if not srcFile.exists():
                    raise FileNotFoundError(f"Template file not found: {srcFile}")
                self._renderTemplateFile(srcFile, self.targetRoot / fileName)

            # 2. Copy Python source files in place (avoids WinError 32 if MCP server holds __pycache__ lock)
            srcCodeDir = self.projectRoot / "src"
            destSrcDir = self.targetRoot / "src"
            shutil.copytree(
                srcCodeDir,
                destSrcDir,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )

            # 3. Copy compiled single-file MCP App HTML bundle
            builtHtmlPath = self.projectRoot / "ui" / "dist" / "tGravityApp.html"
            if not builtHtmlPath.exists():
                raise FileNotFoundError(
                    f"Compiled UI bundle not found: {builtHtmlPath}. Run 'npm run build' inside 'ui/' first."
                )
            destUiDistDir = self.targetRoot / "ui" / "dist"
            destUiDistDir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(builtHtmlPath, destUiDistDir / "tGravityApp.html")

            # 4. Ensure persistent data directory exists without overwriting user settings
            dataDir = self.targetRoot / "data"
            dataDir.mkdir(parents=True, exist_ok=True)

            print(f"✨ Installation completed successfully: {self.targetRoot}")
            return self.targetRoot
        except Exception as err:
            print(f"❌ Installation failed: {err}", file=sys.stderr)
            raise


def main() -> None:
    """Runs the plugin installation flow."""
    projectRoot = Path(__file__).resolve().parent
    installer = PluginInstaller(projectRoot=projectRoot)
    installer.install()


if __name__ == "__main__":
    main()

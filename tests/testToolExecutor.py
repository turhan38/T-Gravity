# Unit tests for ToolExecutor
import tempfile
import unittest

from src.toolExecutor import ToolExecutor


class TestToolExecutor(unittest.TestCase):
    """Tests workspace file tools, AST validation, boundary enforcement, and command execution."""

    def testChatOnlyDisablesTools(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            executor = ToolExecutor(workspaceRoot=tempDir, permissionMode="chatOnly")
            self.assertEqual(executor.getToolDefinitions(), [])
            res = executor.executeTool("readFile", {"path": "a.txt"})
            self.assertFalse(res["ok"])
            self.assertIn("chatOnly", res["error"])

    def testBlocksWorkspaceEscape(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            executor = ToolExecutor(workspaceRoot=tempDir, permissionMode="safeEdit")
            res = executor.executeTool("readFile", {"path": "../outside.txt"})
            self.assertFalse(res["ok"])
            self.assertIn("Security block", res["error"])

    def testPythonAstValidationDetectsSyntaxAndUnusedVariables(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            executor = ToolExecutor(workspaceRoot=tempDir, permissionMode="safeEdit")

            # Syntax error test
            badSyntax = executor.executeTool(
                "writeFile",
                {"path": "broken.py", "content": "def f(\n    pass\n"},
            )
            self.assertTrue(badSyntax["ok"])
            self.assertFalse(badSyntax["validation"]["isValid"])

            # Assigned-but-unused variable test
            unusedVar = executor.executeTool(
                "writeFile",
                {
                    "path": "calc.py",
                    "content": "total = 1 + 2\ndiffVal = 5 - 2\nprint(total)\n",
                },
            )
            self.assertTrue(unusedVar["ok"])
            self.assertTrue(unusedVar["validation"]["isValid"])
            self.assertTrue(any("diffVal" in w for w in unusedVar["validation"]["warnings"]))

            # Loop unpacking with unused variable must NOT trigger a false-positive warning
            loopUnpack = executor.executeTool(
                "writeFile",
                {
                    "path": "loop.py",
                    "content": "items = [(1, 2, 3)]\nfor a, b, unusedSym in items:\n    print(a, b)\n",
                },
            )
            self.assertTrue(loopUnpack["ok"])
            self.assertTrue(loopUnpack["validation"]["isValid"])
            self.assertEqual(loopUnpack["validation"]["warnings"], [])

            # GUI callback anti-pattern command=self._run() must be flagged
            guiCallback = executor.executeTool(
                "writeFile",
                {
                    "path": "gui.py",
                    "content": (
                        "class App:\n"
                        "    def build(self, tk):\n"
                        "        tk.Button(self, command=self._run())\n"
                        "    def _run(self):\n"
                        "        pass\n"
                    ),
                },
            )
            self.assertTrue(guiCallback["ok"])
            self.assertTrue(guiCallback["validation"]["isValid"])
            self.assertTrue(any("command=self._run()" in w for w in guiCallback["validation"]["warnings"]))

    def testEditFileTrailingWhitespaceFallback(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            executor = ToolExecutor(workspaceRoot=tempDir, permissionMode="safeEdit")
            executor.executeTool(
                "writeFile",
                {"path": "sample.py", "content": "def greet():   \r\n    return 'old'  \r\n"},
            )
            # Target omits trailing spaces and uses LF instead of CRLF
            editRes = executor.executeTool(
                "editFile",
                {
                    "path": "sample.py",
                    "target": "def greet():\n    return 'old'",
                    "replacement": "def greet():\n    return 'new'",
                },
            )
            self.assertTrue(editRes["ok"])
            readRes = executor.executeTool("readFile", {"path": "sample.py"})
            self.assertIn("return 'new'", readRes["content"])

    def testWriteEditReadSearchAndList(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            executor = ToolExecutor(workspaceRoot=tempDir, permissionMode="safeEdit")

            writeRes = executor.executeTool(
                "writeFile",
                {"path": "sub/demo.py", "content": "def greet():\n    return 'hello'\n\nprint(greet())\n"},
            )
            self.assertTrue(writeRes["ok"])
            self.assertTrue(writeRes["validation"]["isValid"])
            self.assertEqual(writeRes["validation"]["warnings"], [])

            editRes = executor.executeTool(
                "editFile",
                {"path": "sub/demo.py", "target": "'hello'", "replacement": "'hi'"},
            )
            self.assertTrue(editRes["ok"])
            self.assertIn("hi", editRes["diff"])

            readRes = executor.executeTool("readFile", {"path": "sub/demo.py", "startLine": 1, "endLine": 5})
            self.assertTrue(readRes["ok"])
            self.assertIn("2:     return 'hi'", readRes["content"])

            listRes = executor.executeTool("listDirectory", {"path": "sub"})
            self.assertTrue(listRes["ok"])
            self.assertEqual(listRes["entries"][0]["name"], "demo.py")

            searchRes = executor.executeTool("searchFiles", {"pattern": "hi"})
            self.assertTrue(searchRes["ok"])
            self.assertEqual(searchRes["count"], 1)

    def testCommandPermissionsAndBlacklist(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            hookExecutor = ToolExecutor(workspaceRoot=tempDir, permissionMode="safeEdit", approvalCallback=None)
            blockedSafeRes = hookExecutor.executeTool("runCommand", {"command": "python -c \"print(123)\""})
            self.assertFalse(blockedSafeRes["ok"])
            self.assertIn("requires user approval", blockedSafeRes["error"])

            safeEchoRes = hookExecutor.executeTool("runCommand", {"command": "echo hello"})
            self.assertTrue(safeEchoRes["ok"])
            self.assertIn("hello", safeEchoRes["stdout"])

            chainedRes = hookExecutor.executeTool("runCommand", {"command": "echo hi && echo bye"})
            self.assertFalse(chainedRes["ok"])

            approvedExecutor = ToolExecutor(
                workspaceRoot=tempDir,
                permissionMode="safeEdit",
                approvalCallback=lambda name, args: True,
            )
            okRes = approvedExecutor.executeTool("runCommand", {"command": "python -c \"print('ok')\""})
            self.assertTrue(okRes["ok"])
            self.assertEqual(okRes["stdout"], "ok")

            fullExecutor = ToolExecutor(workspaceRoot=tempDir, permissionMode="fullAgent")
            blacklistRes = fullExecutor.executeTool("runCommand", {"command": "rm -rf /"})
            self.assertFalse(blacklistRes["ok"])

    def testWriteFileBlocksBlindOverwriteAndSkipsInteractiveGuiCommand(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            executor = ToolExecutor(workspaceRoot=tempDir, permissionMode="safeEdit")

            # Seed an existing GUI file directly on disk (uninspected by executor)
            from pathlib import Path
            calcPath = Path(tempDir) / "calc.py"
            calcPath.write_text(
                "import tkinter as tk\nroot = tk.Tk()\nroot.mainloop()\n",
                encoding="utf-8",
            )

            # 1. Blind overwrite must be blocked with existingContent preview
            blockedOverwrite = executor.executeTool(
                "writeFile",
                {"path": "calc.py", "content": "print('cli')\n"},
            )
            self.assertFalse(blockedOverwrite["ok"])
            self.assertIn("existingContent", blockedOverwrite)
            self.assertIn("tkinter", blockedOverwrite["existingContent"])
            self.assertIn("tkinter", calcPath.read_text(encoding="utf-8"))

            # 2. Second writeFile succeeds, and flags GUI scope regression if tkinter was removed
            secondWrite = executor.executeTool(
                "writeFile",
                {"path": "calc.py", "content": "print('cli')\n"},
            )
            self.assertTrue(secondWrite["ok"])
            self.assertTrue(
                any("Scope regression" in w for w in secondWrite["validation"]["warnings"])
            )

            # 3. Restore tkinter file and verify runCommand skips blocking mainloop() even in safeEdit mode
            executor.executeTool(
                "writeFile",
                {"path": "calc.py", "content": "import tkinter as tk\nroot = tk.Tk()\nroot.mainloop()\n"},
            )
            guiRunRes = executor.executeTool("runCommand", {"command": "python calc.py"})
            self.assertTrue(guiRunRes["ok"])
            self.assertIn("Interactive GUI/stdin script", guiRunRes["stdout"])

    def testStripsCopiedLineNumbersAndFlagsLiteralEvalArithmetic(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            executor = ToolExecutor(workspaceRoot=tempDir, permissionMode="safeEdit")

            # 1. Copied sequential 'N: ' prefixes from readFile must be stripped automatically
            writeRes = executor.executeTool(
                "writeFile",
                {"path": "clean.py", "content": "1: x = 10\n2: print(x)\n"},
            )
            self.assertTrue(writeRes["ok"])
            self.assertTrue(writeRes["validation"]["isValid"])
            readRes = executor.executeTool("readFile", {"path": "clean.py"})
            self.assertIn("1: x = 10", readRes["content"])
            from pathlib import Path
            self.assertEqual((Path(tempDir) / "clean.py").read_text(encoding="utf-8"), "x = 10\nprint(x)\n")

            # 2. editFile strips copied line numbers in target and replacement
            editRes = executor.executeTool(
                "editFile",
                {
                    "path": "clean.py",
                    "target": "1: x = 10\n2: print(x)",
                    "replacement": "1: x = 20\n2: print(x)",
                },
            )
            self.assertTrue(editRes["ok"])
            self.assertEqual((Path(tempDir) / "clean.py").read_text(encoding="utf-8"), "x = 20\nprint(x)\n")

            # 3. ast.literal_eval used with arithmetic operators '*' and '/' triggers logic warning
            litRes = executor.executeTool(
                "writeFile",
                {
                    "path": "bad_calc.py",
                    "content": (
                        "import ast\n"
                        "ops = ['+', '-', '*', '/']\n"
                        "print(ops, ast.literal_eval('1+2'))\n"
                    ),
                },
            )
            self.assertTrue(litRes["ok"])
            self.assertTrue(any("ast.literal_eval()" in w for w in litRes["validation"]["warnings"]))

    def testEditFileAutoReindentsMidLineReplacementAndRollsBackBrokenSyntax(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            executor = ToolExecutor(workspaceRoot=tempDir, permissionMode="safeEdit")
            executor.executeTool(
                "writeFile",
                {
                    "path": "calc.py",
                    "content": (
                        "def compute():\n"
                        "    try:\n"
                        "        val = old()\n"
                        "        return val\n"
                        "    except Exception:\n"
                        "        return 0\n"
                    ),
                },
            )

            # 1. Mid-line multi-line replacement automatically matches 8-space try indentation
            reindentRes = executor.executeTool(
                "editFile",
                {
                    "path": "calc.py",
                    "target": "val = old()",
                    "replacement": "tmp = old()\nval = tmp + 1",
                },
            )
            self.assertTrue(reindentRes["ok"])
            self.assertTrue(reindentRes["validation"]["isValid"])
            from pathlib import Path
            updatedText = (Path(tempDir) / "calc.py").read_text(encoding="utf-8")
            self.assertIn("        tmp = old()\n        val = tmp + 1\n", updatedText)

            # 2. Broken syntax edit is rejected atomically and valid disk file is preserved
            brokenRes = executor.executeTool(
                "editFile",
                {
                    "path": "calc.py",
                    "target": "val = tmp + 1",
                    "replacement": "val = (",
                },
            )
            self.assertFalse(brokenRes["ok"])
            self.assertIn("rejected", brokenRes["error"])
            self.assertEqual((Path(tempDir) / "calc.py").read_text(encoding="utf-8"), updatedText)

    def testWriteFileUnescapesDoubleEscapedNewlinesAndBlocksBrokenOverwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            executor = ToolExecutor(workspaceRoot=tempDir, permissionMode="safeEdit")

            # 1. Double-escaped single-line writeFile payload is automatically restored to real lines
            writeRes = executor.executeTool(
                "writeFile",
                {"path": "calc.py", "content": "import os\\nx = 1\\nprint(x)\\n"},
            )
            self.assertTrue(writeRes["ok"])
            self.assertTrue(writeRes["validation"]["isValid"])

            from pathlib import Path
            writtenText = (Path(tempDir) / "calc.py").read_text(encoding="utf-8")
            self.assertEqual(writtenText.count("\n"), 3)
            self.assertNotIn("\\n", writtenText)

            # 2. Overwriting existing valid .py file with broken syntax is rejected atomically
            brokenOverwrite = executor.executeTool(
                "writeFile",
                {"path": "calc.py", "content": "def broken(\n    pass\n"},
            )
            self.assertFalse(brokenOverwrite["ok"])
            self.assertIn("rejected", brokenOverwrite["error"])
            self.assertEqual((Path(tempDir) / "calc.py").read_text(encoding="utf-8"), writtenText)

    def testEditFileLeadingIndentFallbackAndClosestSnippetHint(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            executor = ToolExecutor(workspaceRoot=tempDir, permissionMode="safeEdit")
            executor.executeTool(
                "writeFile",
                {
                    "path": "app.py",
                    "content": (
                        "class App:\n"
                        "    def run(self, x):\n"
                        "        if x > 0:\n"
                        "            return x + 1\n"
                        "        return 0\n"
                    ),
                },
            )

            # 1. Target shifted by 4 spaces (missing outer indent) matches uniquely and keeps 8/12-space real indent
            editRes = executor.executeTool(
                "editFile",
                {
                    "path": "app.py",
                    "target": "    if x > 0:\n        return x + 1",
                    "replacement": "    if x > 0:\n        res = x * 2\n        return res",
                },
            )
            self.assertTrue(editRes["ok"])
            self.assertTrue(editRes["validation"]["isValid"])
            from pathlib import Path
            updatedText = (Path(tempDir) / "app.py").read_text(encoding="utf-8")
            self.assertIn("        if x > 0:\n            res = x * 2\n            return res\n", updatedText)

            # 2. Unmatched target returns closest lines hint and writeFile guidance
            missRes = executor.executeTool(
                "editFile",
                {
                    "path": "app.py",
                    "target": "if x > 0:\n    missing_line()",
                    "replacement": "pass",
                },
            )
            self.assertFalse(missRes["ok"])
            self.assertIn("Closest lines in 'app.py':", missRes["error"])
            self.assertIn("startLine=", missRes["error"])
            self.assertIn("writeFile", missRes["error"])
            self.assertIn("if x > 0:", missRes["error"])

    def testEditFileLineRangeAndFuzzyBlockMatching(self) -> None:
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tempDir:
            executor = ToolExecutor(workspaceRoot=tempDir, permissionMode="safeEdit")
            calcSource = (
                "class Calc:\n"
                "    def on_click(self, value):\n"
                "        if value == 'C':\n"
                "            self.display.delete(0, 'end')\n"
                "        elif value == 'DEL':\n"
                "            # Silme butonu - sadece bir tane karakteri sil\n"
                "            if len(self.display.get()) > 0:\n"
                "                self.display.delete(len(self.display.get()) - 1, 'end')\n"
                "        elif value == '^':\n"
                "            self.display.insert('end', '**')\n"
            )
            executor.executeTool("writeFile", {"path": "calc.py", "content": calcSource})

            # 1. Stage 4 high-confidence fuzzy match: model slightly paraphrased Turkish comment & missed blank/indent
            fuzzyRes = executor.executeTool(
                "editFile",
                {
                    "path": "calc.py",
                    "target": (
                        "elif value == 'DEL':\n"
                        "    # Silme butonu\n"
                        "    if len(self.display.get()) > 0:\n"
                        "        self.display.delete(len(self.display.get()) - 1, 'end')"
                    ),
                    "replacement": (
                        "elif value == 'DEL':\n"
                        "    current = self.display.get()\n"
                        "    if current:\n"
                        "        self.display.delete(len(current) - 1, 'end')"
                    ),
                },
            )
            self.assertTrue(fuzzyRes["ok"], msg=fuzzyRes.get("error"))
            self.assertTrue(fuzzyRes["validation"]["isValid"])
            afterFuzzy = (Path(tempDir) / "calc.py").read_text(encoding="utf-8")
            self.assertIn("        elif value == 'DEL':\n            current = self.display.get()\n", afterFuzzy)

            # 2. Line-range editFile (startLine + endLine) with unindented replacement auto-indents cleanly
            lineEditRes = executor.executeTool(
                "editFile",
                {
                    "path": "calc.py",
                    "startLine": 9,
                    "endLine": 10,
                    "replacement": "elif value == '^':\n    self.display.insert('end', '^')",
                },
            )
            self.assertTrue(lineEditRes["ok"], msg=lineEditRes.get("error"))
            self.assertTrue(lineEditRes["validation"]["isValid"])
            afterLineEdit = (Path(tempDir) / "calc.py").read_text(encoding="utf-8")
            self.assertIn("        elif value == '^':\n            self.display.insert('end', '^')\n", afterLineEdit)

            # 3. Ambiguous duplicate blocks must NEVER be fuzzy-replaced accidentally
            executor.executeTool(
                "writeFile",
                {
                    "path": "dup.py",
                    "content": (
                        "def a():\n    x = 1\n    return x\n\n"
                        "def b():\n    x = 1\n    return x\n"
                    ),
                },
            )
            ambiguousRes = executor.executeTool(
                "editFile",
                {
                    "path": "dup.py",
                    "target": "x = 1\nreturn x",
                    "replacement": "x = 2\nreturn x",
                },
            )
            self.assertFalse(ambiguousRes["ok"])

            # 4. Duplicate prefix boundary lines in line-range replacement (exact real-world backspace bug)
            backspaceSrc = (
                "class Calc:\n"
                "    def on_click(self, value):\n"
                "        if value == 'C':\n"
                "            self.display.delete(0, 'end')\n"
                "        elif value == '⌫':\n"
                "            # Silme butonu - sadece bir tane karakteri sil\n"
                "            if len(self.display.get()) > 0:\n"
                "                self.display.delete(len(self.display.get()) - 1, 'end')\n"
                "                self.display.insert('end', value)\n"
                "        elif value == '^':\n"
                "            self.display.insert('end', '**')\n"
            )
            executor.executeTool("writeFile", {"path": "bk.py", "content": backspaceSrc})
            # Model passed startLine=8..9 (body only) but repeated lines 5..7 (elif/comment/if) at top of replacement
            overlapRes = executor.executeTool(
                "editFile",
                {
                    "path": "bk.py",
                    "startLine": 8,
                    "endLine": 9,
                    "replacement": (
                        "        elif value == '⌫':\n"
                        "            # Silme butonu - sadece bir tane karakteri sil\n"
                        "            if len(self.display.get()) > 0:\n"
                        "                self.display.delete(len(self.display.get()) - 1, 'end')"
                    ),
                },
            )
            self.assertTrue(overlapRes["ok"], msg=overlapRes.get("error"))
            self.assertTrue(overlapRes["validation"]["isValid"])
            afterOverlap = (Path(tempDir) / "bk.py").read_text(encoding="utf-8")
            self.assertEqual(afterOverlap.count("elif value == '⌫':"), 1)
            self.assertNotIn("self.display.insert('end', value)", afterOverlap)

            # 5. Over-escaped quotes (e.g. sticky=\"nsew\" from Gemma 4 / Qwen JSON tool calls) auto-heal via AST
            executor.executeTool(
                "writeFile",
                {
                    "path": "grid.py",
                    "content": "def place(btn):\n    btn.grid(row=0, column=0)\n",
                },
            )
            escapedRes = executor.executeTool(
                "editFile",
                {
                    "path": "grid.py",
                    "target": "btn.grid(row=0, column=0)",
                    "replacement": 'btn.grid(row=0, column=0, sticky=\\"nsew\\")',
                },
            )
            self.assertTrue(escapedRes["ok"], msg=escapedRes.get("error"))
            self.assertTrue(escapedRes["validation"]["isValid"])
            afterEscaped = (Path(tempDir) / "grid.py").read_text(encoding="utf-8")
            self.assertIn('sticky="nsew"', afterEscaped)
            self.assertNotIn('sticky=\\"nsew\\"', afterEscaped)

    def testJsonValidatorVerifiesAndRollsBackBrokenJson(self) -> None:
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tempDir:
            executor = ToolExecutor(workspaceRoot=tempDir, permissionMode="safeEdit")
            validRes = executor.executeTool("writeFile", {"path": "cfg.json", "content": '{"ok": true}\n'})
            self.assertTrue(validRes["ok"])
            self.assertTrue(validRes["validation"]["isValid"])

            brokenEdit = executor.executeTool(
                "editFile",
                {"path": "cfg.json", "target": '"ok": true', "replacement": '"ok": '},
            )
            self.assertFalse(brokenEdit["ok"])
            self.assertIn("rejected", brokenEdit["error"])
            self.assertEqual((Path(tempDir) / "cfg.json").read_text(encoding="utf-8"), '{"ok": true}\n')


if __name__ == "__main__":
    unittest.main()

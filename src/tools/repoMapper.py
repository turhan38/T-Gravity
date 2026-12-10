# Zero-dependency incremental Repo Map generator (Python AST + JS/TS/HTML/CSS structural outlines + atomic disk cache)
import ast
import fnmatch
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from src.configManager import DEFAULT_PLUGIN_DIR_NAME, computeWorkspaceHash
from src.tools.sandbox import IGNORED_SEARCH_DIRS

SCHEMA_VERSION = 1
REPOMAPS_DIR_NAME = "repomaps"
MAX_SOURCE_FILES = 500
MAX_PARSE_FILE_BYTES = 200 * 1024  # 200 KB per file cap (skips large compiled bundles)
MINIFIED_LINE_THRESHOLD = 4000
CHARS_PER_TOKEN = 3.0
GIT_LS_TIMEOUT_SECONDS = 3

SUPPORTED_SOURCE_EXTENSIONS = (
    ".py",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".html",
    ".htm",
    ".css",
)

SOURCE_DIR_PRIORITY_NAMES = {
    "src",
    "app",
    "lib",
    "ui",
    "components",
    "pages",
    "api",
    "core",
    "server",
    "client",
    "pkg",
}
LOW_PRIORITY_DIR_NAMES = {
    "tests",
    "test",
    "__tests__",
    "docs",
    "doc",
    "examples",
    "samples",
    "scripts",
    "fixtures",
}

JS_CLASS_RE = re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)")
JS_INTERFACE_RE = re.compile(r"^\s*(?:export\s+)?(?:interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)")
JS_FUNC_RE = re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(([^)]*)\)")
JS_ARROW_RE = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?\(([^)]*)\)\s*(?::[^=]+)?=>"
)
JS_IMPORT_RE = re.compile(r"""(?:import\s+.*?\s+from\s+|require\s*\(\s*)['"]([^'"]+)['"]""")

HTML_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
HTML_ID_RE = re.compile(r"<(header|nav|main|section|article|aside|footer|form|div)\b[^>]*\bid=['\"]([^'\"]+)['\"]", re.IGNORECASE)
HTML_ASSET_RE = re.compile(r"""<(?:script|link)\b[^>]*\b(?:src|href)=['"]([^'"]+)['"]""", re.IGNORECASE)
CSS_SELECTOR_RE = re.compile(r"^\s*([.#@][A-Za-z0-9_-][^{,\n]{0,48})\s*\{")


def defaultRepoMapTokenBudget(contextLength: int) -> int:
    """Chooses a conservative Repo Map token budget based on the active num_ctx."""
    if contextLength <= 8192:
        return 1000
    if contextLength <= 16384:
        return 2000
    return 3200


def _atomicWriteJson(targetPath: Path, payload: Any) -> None:
    targetPath.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    for attempt in range(6):
        tempPath: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(targetPath.parent),
                prefix=f".{targetPath.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmpFile:
                tmpFile.write(serialized)
                tempPath = Path(tmpFile.name)
            os.replace(str(tempPath), str(targetPath))
            return
        except Exception:
            if tempPath is not None and tempPath.exists():
                try:
                    os.unlink(tempPath)
                except Exception:
                    pass
            time.sleep(0.03 * (attempt + 1))


def _readJsonSafe(targetPath: Path) -> Optional[dict[str, Any]]:
    if not targetPath.exists():
        return None
    for attempt in range(3):
        try:
            data = json.loads(targetPath.read_text(encoding="utf-8", errors="replace"))
            return data if isinstance(data, dict) else None
        except Exception:
            if attempt < 2:
                time.sleep(0.02 * (attempt + 1))
    return None


def _isMinifiedText(codeText: str) -> bool:
    for line in codeText.splitlines()[:30]:
        if len(line) > MINIFIED_LINE_THRESHOLD:
            return True
    return False


def _dirPriorityRank(relPath: str) -> int:
    parts = [p.lower() for p in relPath.replace("\\", "/").split("/") if p]
    if len(parts) <= 1:
        return 1  # Root-level source files
    topDir = parts[0]
    if topDir in SOURCE_DIR_PRIORITY_NAMES:
        return 0
    if topDir in LOW_PRIORITY_DIR_NAMES:
        return 3
    if any(p in LOW_PRIORITY_DIR_NAMES for p in parts[:-1]):
        return 3
    return 2


def _extractPythonOutline(codeText: str) -> tuple[list[str], list[str]]:
    symbols: list[str] = []
    imports: list[str] = []
    try:
        tree = ast.parse(codeText)
    except SyntaxError:
        return ([], [])

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name:
                    imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module)
        elif isinstance(node, ast.ClassDef):
            endLine = getattr(node, "end_lineno", node.lineno) or node.lineno
            methods: list[str] = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name.startswith("__") and item.name != "__init__":
                        continue
                    methods.append(item.name)
            methodStr = f": {', '.join(methods[:10])}" + ("..." if len(methods) > 10 else "") if methods else ""
            symbols.append(f"class {node.name} [L{node.lineno}-L{endLine}]{methodStr}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            endLine = getattr(node, "end_lineno", node.lineno) or node.lineno
            argNames = [a.arg for a in node.args.args if a.arg != "self"][:4]
            argText = ", ".join(argNames) + ("..." if len(node.args.args) > 4 else "")
            prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            symbols.append(f"{prefix} {node.name}({argText}) [L{node.lineno}-L{endLine}]")
    return (symbols[:24], list(dict.fromkeys(imports))[:20])


def _extractJsTsOutline(codeText: str) -> tuple[list[str], list[str]]:
    symbols: list[str] = []
    imports: list[str] = []
    for impMatch in JS_IMPORT_RE.finditer(codeText):
        rawImp = impMatch.group(1).strip()
        if rawImp:
            imports.append(rawImp)

    for lineNum, rawLine in enumerate(codeText.splitlines(), start=1):
        clsMatch = JS_CLASS_RE.match(rawLine)
        if clsMatch:
            symbols.append(f"class {clsMatch.group(1)} [L{lineNum}]")
            continue
        ifaceMatch = JS_INTERFACE_RE.match(rawLine)
        if ifaceMatch:
            symbols.append(f"type/iface {ifaceMatch.group(1)} [L{lineNum}]")
            continue
        fnMatch = JS_FUNC_RE.match(rawLine)
        if fnMatch:
            argsClean = " ".join(fnMatch.group(2).split())[:40]
            symbols.append(f"fn {fnMatch.group(1)}({argsClean}) [L{lineNum}]")
            continue
        arrowMatch = JS_ARROW_RE.match(rawLine)
        if arrowMatch:
            argsClean = " ".join(arrowMatch.group(2).split())[:40]
            symbols.append(f"fn {arrowMatch.group(1)}({argsClean}) [L{lineNum}]")
    return (symbols[:24], list(dict.fromkeys(imports))[:20])


def _extractHtmlOutline(codeText: str) -> tuple[list[str], list[str]]:
    symbols: list[str] = []
    imports: list[str] = []
    titleMatch = HTML_TITLE_RE.search(codeText)
    if titleMatch:
        titleText = " ".join(titleMatch.group(1).split())[:60]
        if titleText:
            symbols.append(f"title: {titleText}")

    seenIds: set[str] = set()
    for match in HTML_ID_RE.finditer(codeText):
        tagName, idVal = match.group(1).lower(), match.group(2).strip()
        if idVal and idVal not in seenIds:
            seenIds.add(idVal)
            symbols.append(f"<{tagName}#{idVal}>")
            if len(symbols) >= 16:
                break

    for assetMatch in HTML_ASSET_RE.finditer(codeText):
        ref = assetMatch.group(1).strip()
        if ref and not ref.startswith(("http://", "https://", "data:")):
            imports.append(ref)
    return (symbols[:18], list(dict.fromkeys(imports))[:12])


def _extractCssOutline(codeText: str) -> tuple[list[str], list[str]]:
    selectors: list[str] = []
    seen: set[str] = set()
    for rawLine in codeText.splitlines():
        match = CSS_SELECTOR_RE.match(rawLine)
        if match:
            sel = " ".join(match.group(1).split())
            if sel and sel not in seen:
                seen.add(sel)
                selectors.append(sel)
                if len(selectors) >= 16:
                    break
    return (selectors, [])


def extractFileOutline(relPath: str, codeText: str) -> tuple[list[str], list[str]]:
    """Extracts language-appropriate structural symbols and import references."""
    lower = (relPath or "").lower()
    if lower.endswith(".py"):
        return _extractPythonOutline(codeText)
    if lower.endswith((".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")):
        return _extractJsTsOutline(codeText)
    if lower.endswith((".html", ".htm")):
        return _extractHtmlOutline(codeText)
    if lower.endswith(".css"):
        return _extractCssOutline(codeText)
    return ([], [])


class RepoMapper:
    """Builds a compact, deterministic, disk-cached Repo Map for medium and large workspaces."""

    def __init__(
        self,
        workspaceRoot: str,
        dataDir: Optional[str] = None,
        extraIgnoreDirs: Optional[list[str]] = None,
    ) -> None:
        self.workspaceRoot = Path(workspaceRoot or ".").resolve()
        self.dataDir = Path(self._resolveDataDir(dataDir))
        self.workspaceHash = computeWorkspaceHash(str(self.workspaceRoot))
        self.cachePath = self.dataDir / REPOMAPS_DIR_NAME / f"{self.workspaceHash}.json"
        self.ignoreDirs: set[str] = set(IGNORED_SEARCH_DIRS)
        if isinstance(extraIgnoreDirs, list):
            for item in extraIgnoreDirs:
                clean = str(item or "").strip()
                if clean:
                    self.ignoreDirs.add(clean)

    def _resolveDataDir(self, explicitDataDir: Optional[str]) -> str:
        if explicitDataDir and explicitDataDir.strip():
            return explicitDataDir.strip()
        pluginDataEnv = os.environ.get("PLUGIN_DATA", "").strip()
        if pluginDataEnv:
            return pluginDataEnv
        localAiDataEnv = os.environ.get("LOCAL_AI_DATA_DIR", "").strip()
        if localAiDataEnv:
            return localAiDataEnv
        return str(Path.home() / ".gemini" / "config" / "plugins" / DEFAULT_PLUGIN_DIR_NAME / "data")

    def _loadRootGitignorePatterns(self) -> list[str]:
        giPath = self.workspaceRoot / ".gitignore"
        if not giPath.exists() or not giPath.is_file():
            return []
        patterns: list[str] = []
        try:
            for rawLine in giPath.read_text(encoding="utf-8", errors="replace").splitlines():
                line = rawLine.strip()
                if not line or line.startswith("#") or line.startswith("!"):
                    continue
                patterns.append(line.rstrip("/"))
        except Exception:
            pass
        return patterns[:120]

    def _isIgnoredRelPath(self, relPath: str, gitignorePatterns: list[str]) -> bool:
        parts = [p for p in relPath.replace("\\", "/").split("/") if p]
        for part in parts[:-1]:
            if part in self.ignoreDirs:
                return True
        if parts and parts[-1] in self.ignoreDirs:
            return True
        normRel = "/".join(parts)
        for pat in gitignorePatterns:
            if not pat:
                continue
            if "/" not in pat:
                if any(fnmatch.fnmatch(seg, pat) for seg in parts):
                    return True
            elif fnmatch.fnmatch(normRel, pat) or normRel.startswith(pat + "/"):
                return True
        return False

    def _listViaGit(self) -> Optional[list[str]]:
        if not (self.workspaceRoot / ".git").exists():
            return None
        gitBin = shutil.which("git")
        if not gitBin:
            return None
        try:
            proc = subprocess.run(
                [gitBin, "-c", "core.quotepath=false", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                cwd=str(self.workspaceRoot),
                capture_output=True,
                timeout=GIT_LS_TIMEOUT_SECONDS,
            )
            if proc.returncode != 0:
                return None
            rawItems = proc.stdout.split(b"\x00")
            return [item.decode("utf-8", errors="replace").replace("\\", "/") for item in rawItems if item]
        except Exception:
            return None

    def _listViaWalk(self, gitignorePatterns: list[str]) -> list[str]:
        found: list[str] = []
        for root, dirs, files in os.walk(self.workspaceRoot):
            dirs[:] = sorted(
                d for d in dirs if d not in self.ignoreDirs and not self._isIgnoredRelPath(d, gitignorePatterns)
            )
            rootPath = Path(root)
            for fileName in sorted(files):
                try:
                    rel = (rootPath / fileName).relative_to(self.workspaceRoot).as_posix()
                except Exception:
                    continue
                if not self._isIgnoredRelPath(rel, gitignorePatterns):
                    found.append(rel)
        return found

    def discoverSourceFiles(self) -> tuple[list[tuple[str, Path, int, int]], int]:
        """Discovers prioritized source files up to MAX_SOURCE_FILES. Returns (selected, totalEligible)."""
        gitignorePatterns = self._loadRootGitignorePatterns()
        gitFiles = self._listViaGit()
        rawRelPaths = gitFiles if gitFiles is not None else self._listViaWalk(gitignorePatterns)

        eligible: list[tuple[int, int, str, Path, int, int]] = []
        for rel in rawRelPaths:
            normRel = rel.replace("\\", "/").lstrip("./")
            if not normRel or not normRel.lower().endswith(SUPPORTED_SOURCE_EXTENSIONS):
                continue
            if self._isIgnoredRelPath(normRel, gitignorePatterns):
                continue
            absPath = self.workspaceRoot / normRel
            try:
                if not absPath.exists() or not absPath.is_file():
                    continue
                statObj = absPath.stat()
                if statObj.st_size <= 0 or statObj.st_size > MAX_PARSE_FILE_BYTES:
                    continue
                depth = normRel.count("/")
                prio = _dirPriorityRank(normRel)
                eligible.append((prio, depth, normRel, absPath, statObj.st_mtime_ns, statObj.st_size))
            except Exception:
                continue

        # Prioritize shallow source directories over docs/tests before applying the 500-file cap
        eligible.sort(key=lambda item: (item[0], item[1], item[2].lower()))
        totalEligible = len(eligible)
        selected = [(item[2], item[3], item[4], item[5]) for item in eligible[:MAX_SOURCE_FILES]]
        return (selected, totalEligible)

    def _loadCache(self) -> dict[str, dict[str, Any]]:
        raw = _readJsonSafe(self.cachePath)
        if not raw or raw.get("schemaVersion") != SCHEMA_VERSION:
            return {}
        filesObj = raw.get("files")
        if not isinstance(filesObj, dict):
            return {}
        return {k: v for k, v in filesObj.items() if isinstance(k, str) and isinstance(v, dict)}

    def _saveCache(self, filesMap: dict[str, dict[str, Any]]) -> None:
        payload = {
            "schemaVersion": SCHEMA_VERSION,
            "workspaceRoot": str(self.workspaceRoot),
            "updatedAt": time.time(),
            "files": filesMap,
        }
        _atomicWriteJson(self.cachePath, payload)

    def _computeLocalImportInDegree(self, entries: dict[str, dict[str, Any]]) -> dict[str, int]:
        """Counts how many other workspace files import/reference each source file (simple centrality)."""
        stemToPaths: dict[str, list[str]] = {}
        for relPath in entries:
            stem = Path(relPath).stem.lower()
            if stem and stem not in ("index", "__init__", "main", "app"):
                stemToPaths.setdefault(stem, []).append(relPath)

        inDegree: dict[str, int] = {relPath: 0 for relPath in entries}
        for srcPath, meta in entries.items():
            rawImports = meta.get("imports") or []
            referencedTargets: set[str] = set()
            for imp in rawImports:
                cleanImp = str(imp or "").strip().replace("\\", "/")
                if not cleanImp:
                    continue
                # Extract trailing module/file stem (e.g. 'src.tools.sandbox' -> 'sandbox', './state' -> 'state')
                lastPart = cleanImp.split("/")[-1].split(".")[-1].lower()
                if not lastPart:
                    continue
                for targetPath in stemToPaths.get(lastPart, []):
                    if targetPath != srcPath:
                        referencedTargets.add(targetPath)
            for targetPath in referencedTargets:
                inDegree[targetPath] = inDegree.get(targetPath, 0) + 1
        return inDegree

    def buildRepoMap(self, maxTokens: Optional[int] = None, contextLength: int = 16384) -> dict[str, Any]:
        """Generates a deterministic, token-budgeted Repo Map string and metadata."""
        tokenBudget = max(300, int(maxTokens)) if maxTokens is not None else defaultRepoMapTokenBudget(contextLength)
        charBudget = int(tokenBudget * CHARS_PER_TOKEN)

        selectedFiles, totalEligible = self.discoverSourceFiles()
        if not selectedFiles:
            return {
                "text": "",
                "fileCount": 0,
                "includedFiles": 0,
                "totalEligible": 0,
                "estimatedTokens": 0,
            }

        oldCache = self._loadCache()
        newCache: dict[str, dict[str, Any]] = {}
        cacheDirty = False

        for relPath, absPath, mtimeNs, sizeBytes in selectedFiles:
            cached = oldCache.get(relPath)
            if (
                isinstance(cached, dict)
                and cached.get("mtimeNs") == mtimeNs
                and cached.get("size") == sizeBytes
            ):
                newCache[relPath] = cached
                continue

            cacheDirty = True
            try:
                codeText = absPath.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue

            if _isMinifiedText(codeText):
                newCache[relPath] = {
                    "mtimeNs": mtimeNs,
                    "size": sizeBytes,
                    "lineCount": len(codeText.splitlines()),
                    "symbols": [],
                    "imports": [],
                    "minified": True,
                }
                continue

            symbols, imports = extractFileOutline(relPath, codeText)
            newCache[relPath] = {
                "mtimeNs": mtimeNs,
                "size": sizeBytes,
                "lineCount": len(codeText.splitlines()),
                "symbols": symbols,
                "imports": imports,
                "minified": False,
            }

        if cacheDirty or len(newCache) != len(oldCache):
            self._saveCache(newCache)

        activeEntries = {k: v for k, v in newCache.items() if not v.get("minified")}
        inDegree = self._computeLocalImportInDegree(activeEntries)

        # Deterministic ranking: local import centrality -> source dir priority -> shallow depth -> symbol count -> path
        orderedPaths = sorted(
            activeEntries.keys(),
            key=lambda p: (
                -inDegree.get(p, 0),
                _dirPriorityRank(p),
                p.count("/"),
                -len(activeEntries[p].get("symbols") or []),
                p.lower(),
            ),
        )

        lines: list[str] = []
        usedChars = 0
        includedCount = 0

        for relPath in orderedPaths:
            meta = activeEntries[relPath]
            lineCount = int(meta.get("lineCount") or 0)
            symbols = meta.get("symbols") or []
            refs = inDegree.get(relPath, 0)
            refSuffix = f" · imported by {refs}" if refs > 0 else ""

            blockLines = [f"- `{relPath}` ({lineCount} lines{refSuffix})"]
            for sym in symbols[:10]:
                blockLines.append(f"  {sym}")
            if len(symbols) > 10:
                blockLines.append(f"  ... (+{len(symbols) - 10} more symbols)")

            blockText = "\n".join(blockLines)
            if usedChars + len(blockText) + 1 > charBudget:
                if includedCount == 0:
                    # Always include at least the top file header
                    lines.append(blockLines[0])
                    usedChars += len(blockLines[0]) + 1
                    includedCount += 1
                break

            lines.append(blockText)
            usedChars += len(blockText) + 1
            includedCount += 1

        remaining = len(orderedPaths) - includedCount
        if remaining > 0:
            footer = f"... ({remaining} more source file(s) omitted due to token budget — use `searchFiles` or `listDirectory`.)"
            lines.append(footer)
            usedChars += len(footer) + 1

        finalText = "\n".join(lines)
        return {
            "text": finalText,
            "fileCount": len(orderedPaths),
            "includedFiles": includedCount,
            "totalEligible": totalEligible,
            "estimatedTokens": int(len(finalText) / CHARS_PER_TOKEN),
        }

# Copy-on-Write turn checkpoint manager with atomic IPC, SHA-256 guards, and separate turn/redo FIFO quotas
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from src.configManager import DEFAULT_PLUGIN_DIR_NAME

CHECKPOINTS_DIR_NAME = "checkpoints"
INDEX_FILE_NAME = "index.json"
MANIFEST_FILE_NAME = "manifest.json"
BLOBS_DIR_NAME = "blobs"

MAX_TURN_CHECKPOINTS = 20
MAX_REDO_CHECKPOINTS = 5
MAX_BLOB_BYTES = 10 * 1024 * 1024  # 10 MB per file blob cap
MAX_PROMPT_PREVIEW_CHARS = 120
MAX_SHELL_COMMANDS_RECORDED = 10


def normalizePathKey(pathObj: Path) -> str:
    """Normalizes a filesystem path consistently (lowercase on Windows, forward slashes)."""
    try:
        resolved = str(pathObj.resolve())
    except Exception:
        resolved = str(pathObj)
    normalized = resolved.replace("\\", "/").rstrip("/")
    if os.name == "nt":
        return normalized.lower()
    return normalized


def normalizeRelKey(relPath: str) -> str:
    """Normalizes a workspace-relative path for deduplication across OS path styles."""
    cleaned = (relPath or "").strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if os.name == "nt":
        return cleaned.lower()
    return cleaned


def computeBytesSha256(rawBytes: bytes) -> str:
    return hashlib.sha256(rawBytes).hexdigest()


def computeFileSha256(filePath: Path) -> Optional[str]:
    """Computes SHA-256 of a file if it exists and is within MAX_BLOB_BYTES."""
    try:
        if not filePath.exists() or not filePath.is_file():
            return None
        if filePath.stat().st_size > MAX_BLOB_BYTES:
            return None
        return computeBytesSha256(filePath.read_bytes())
    except Exception:
        return None


def _atomicWriteJson(targetPath: Path, payload: Any) -> None:
    """Writes JSON atomically using a sibling temp file and os.replace with Windows lock retries."""
    targetPath.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    lastErr: Optional[Exception] = None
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
        except Exception as err:
            lastErr = err
            if tempPath is not None and tempPath.exists():
                try:
                    os.unlink(tempPath)
                except Exception:
                    pass
            time.sleep(0.03 * (attempt + 1))
    if lastErr is not None:
        raise lastErr


def _readJsonSafe(targetPath: Path, defaultValue: Any) -> Any:
    """Reads JSON tolerating transient Windows locks or missing/corrupt files."""
    if not targetPath.exists():
        return defaultValue
    for attempt in range(4):
        try:
            return json.loads(targetPath.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            if attempt < 3:
                time.sleep(0.02 * (attempt + 1))
    return defaultValue


def _safeBlobFileName(indexNum: int, relPath: str) -> str:
    baseName = Path(relPath).name or "file"
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", baseName)[:48]
    return f"{indexNum}_{sanitized}.orig"


class TurnCheckpointSession:
    """Tracks lazy Copy-on-Write file snapshots for a single agent turn."""

    def __init__(
        self,
        manager: "CheckpointManager",
        promptPreview: str = "",
        modelName: str = "",
    ) -> None:
        self.manager = manager
        self.promptPreview = " ".join((promptPreview or "").split())[:MAX_PROMPT_PREVIEW_CHARS]
        self.modelName = (modelName or "").strip()
        self.checkpointId = self._generateId("cp")
        self.createdAt = datetime.now(timezone.utc).isoformat()
        self.checkpointDir = manager.workspaceStoreDir / self.checkpointId
        self.blobsDir = self.checkpointDir / BLOBS_DIR_NAME

        self._createdOnDisk = False
        self._finalized = False
        self._capturedByKey: dict[str, dict[str, Any]] = {}
        self._orderedKeys: list[str] = []
        self._shellCommands: list[str] = []

    @staticmethod
    def _generateId(prefix: str) -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        suffix = uuid.uuid4().hex[:6]
        return f"{prefix}_{stamp}_{suffix}"

    def captureBeforeModify(self, targetPath: Path, relPath: str) -> None:
        """Captures a file's pre-turn state on its first modification in this turn."""
        if self._finalized:
            return
        normKey = normalizeRelKey(relPath)
        if not normKey or normKey in self._capturedByKey:
            return

        try:
            self._ensureCreatedOnDisk()
            entryIndex = len(self._orderedKeys)
            existedBefore = targetPath.exists() and targetPath.is_file()
            beforeHash: Optional[str] = None
            blobFile = ""
            skippedLargeFile = False

            if existedBefore:
                fileSize = targetPath.stat().st_size
                if fileSize > MAX_BLOB_BYTES:
                    skippedLargeFile = True
                else:
                    rawBytes = targetPath.read_bytes()
                    beforeHash = computeBytesSha256(rawBytes)
                    blobFile = _safeBlobFileName(entryIndex, relPath)
                    (self.blobsDir / blobFile).write_bytes(rawBytes)

            record = {
                "relPath": relPath.replace("\\", "/"),
                "normKey": normKey,
                "existedBefore": existedBefore,
                "beforeHash": beforeHash,
                "afterHash": None,
                "blobFile": blobFile,
                "skippedLargeFile": skippedLargeFile,
            }
            self._capturedByKey[normKey] = record
            self._orderedKeys.append(normKey)
            self._persistManifestAndIndex(status="in_progress")
        except Exception:
            # Checkpointing must never break core file editing
            pass

    def recordShellCommand(self, commandText: str) -> None:
        """Records that a shell command executed during this turn (side effects outside file snapshots)."""
        cleanCmd = " ".join((commandText or "").split())[:160]
        if cleanCmd and len(self._shellCommands) < MAX_SHELL_COMMANDS_RECORDED:
            self._shellCommands.append(cleanCmd)
        if self._createdOnDisk and not self._finalized:
            try:
                self._persistManifestAndIndex(status="in_progress")
            except Exception:
                pass

    def finalize(self, aborted: bool = False) -> Optional[str]:
        """Seals the checkpoint (completed/aborted) or prunes it completely if no real changes remained."""
        if self._finalized:
            return self.checkpointId if self._createdOnDisk and self._orderedKeys else None
        self._finalized = True

        if not self._createdOnDisk:
            return None

        try:
            keptRecords: list[dict[str, Any]] = []
            for key in self._orderedKeys:
                rec = self._capturedByKey[key]
                absPath = self.manager._resolveInsideWorkspace(rec["relPath"])
                if absPath is None:
                    continue

                existsNow = absPath.exists() and absPath.is_file()
                if rec.get("skippedLargeFile"):
                    keptRecords.append(rec)
                    continue

                afterHash = computeFileSha256(absPath) if existsNow else None
                rec["afterHash"] = afterHash

                # Drop no-op records (e.g., syntax validator rolled back the edit)
                if rec["existedBefore"] and existsNow and afterHash == rec.get("beforeHash"):
                    self._deleteBlob(rec.get("blobFile", ""))
                    continue
                if not rec["existedBefore"] and not existsNow:
                    continue

                keptRecords.append(rec)

            if not keptRecords:
                # Remove empty checkpoint directory AND its in_progress row from index.json
                self._orderedKeys.clear()
                self._capturedByKey.clear()
                shutil.rmtree(self.checkpointDir, ignore_errors=True)
                self.manager._removeFromIndex(self.checkpointId)
                return None

            self._orderedKeys = [rec["normKey"] for rec in keptRecords]
            self._capturedByKey = {rec["normKey"]: rec for rec in keptRecords}
            finalStatus = "aborted" if aborted else "completed"
            self._persistManifestAndIndex(status=finalStatus)
            self.manager._enforceFifoQuotas()
            return self.checkpointId
        except Exception:
            return None

    def _ensureCreatedOnDisk(self) -> None:
        if not self._createdOnDisk:
            self.blobsDir.mkdir(parents=True, exist_ok=True)
            self._createdOnDisk = True

    def _deleteBlob(self, blobFile: str) -> None:
        if not blobFile:
            return
        blobPath = self.blobsDir / blobFile
        if blobPath.exists():
            try:
                os.unlink(blobPath)
            except Exception:
                pass

    def _buildManifest(self, status: str) -> dict[str, Any]:
        filesList = [self._capturedByKey[k] for k in self._orderedKeys]
        return {
            "id": self.checkpointId,
            "kind": "turn",
            "sourceCheckpointId": "",
            "status": status,
            "reverted": False,
            "createdAt": self.createdAt,
            "workspaceRoot": str(self.manager.workspaceRoot),
            "model": self.modelName,
            "promptPreview": self.promptPreview,
            "hadShellCommands": bool(self._shellCommands),
            "shellCommands": list(self._shellCommands),
            "files": filesList,
        }

    def _persistManifestAndIndex(self, status: str) -> None:
        manifest = self._buildManifest(status)
        _atomicWriteJson(self.checkpointDir / MANIFEST_FILE_NAME, manifest)
        self.manager._upsertIndexEntry(self.manager._buildIndexEntry(manifest))


class CheckpointManager:
    """Manages per-workspace Copy-on-Write checkpoints, safe restores, and Redo safety snapshots."""

    def __init__(self, workspaceRoot: str, dataDir: Optional[str] = None) -> None:
        self.workspaceRoot = Path(workspaceRoot or ".").resolve()
        self.dataDir = Path(self._resolveDataDir(dataDir))
        workspaceKey = normalizePathKey(self.workspaceRoot)
        self.workspaceHash = hashlib.sha256(workspaceKey.encode("utf-8")).hexdigest()[:16]
        self.workspaceStoreDir = self.dataDir / CHECKPOINTS_DIR_NAME / self.workspaceHash
        self.indexPath = self.workspaceStoreDir / INDEX_FILE_NAME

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

    def beginTurn(self, promptPreview: str = "", modelName: str = "") -> TurnCheckpointSession:
        """Starts a lazy Copy-on-Write checkpoint session for one agent turn."""
        return TurnCheckpointSession(self, promptPreview=promptPreview, modelName=modelName)

    def _resolveInsideWorkspace(self, relPath: str) -> Optional[Path]:
        try:
            candidate = (self.workspaceRoot / relPath).resolve()
            wsRoot = self.workspaceRoot.resolve()
            if os.name == "nt":
                candKey = str(candidate).lower()
                rootKey = str(wsRoot).lower()
                if candKey == rootKey or candKey.startswith(rootKey.rstrip("\\/") + os.sep):
                    return candidate
                return None
            candidate.relative_to(wsRoot)
            return candidate
        except Exception:
            return None

    def _loadIndex(self) -> list[dict[str, Any]]:
        raw = _readJsonSafe(self.indexPath, [])
        if not isinstance(raw, list):
            return []
        return [item for item in raw if isinstance(item, dict) and item.get("id")]

    def _saveIndex(self, entries: list[dict[str, Any]]) -> None:
        self.workspaceStoreDir.mkdir(parents=True, exist_ok=True)
        _atomicWriteJson(self.indexPath, entries)

    @staticmethod
    def _buildIndexEntry(manifest: dict[str, Any]) -> dict[str, Any]:
        files = manifest.get("files") or []
        return {
            "id": str(manifest.get("id") or ""),
            "kind": str(manifest.get("kind") or "turn"),
            "sourceCheckpointId": str(manifest.get("sourceCheckpointId") or ""),
            "status": str(manifest.get("status") or "completed"),
            "reverted": bool(manifest.get("reverted", False)),
            "createdAt": str(manifest.get("createdAt") or ""),
            "model": str(manifest.get("model") or ""),
            "promptPreview": str(manifest.get("promptPreview") or ""),
            "hadShellCommands": bool(manifest.get("hadShellCommands", False)),
            "filePaths": [str(f.get("relPath") or "") for f in files if isinstance(f, dict) and f.get("relPath")],
            "fileCount": len(files),
        }

    def _upsertIndexEntry(self, entry: dict[str, Any]) -> None:
        entries = self._loadIndex()
        entryId = entry.get("id")
        filtered = [item for item in entries if item.get("id") != entryId]
        filtered.append(entry)
        self._saveIndex(filtered)

    def _removeFromIndex(self, checkpointId: str) -> None:
        entries = self._loadIndex()
        filtered = [item for item in entries if item.get("id") != checkpointId]
        if len(filtered) != len(entries):
            self._saveIndex(filtered)

    def _enforceFifoQuotas(self) -> None:
        """Applies separate FIFO quotas: MAX_TURN_CHECKPOINTS for turns and MAX_REDO_CHECKPOINTS for redo_safety."""
        entries = self._loadIndex()
        turnItems = [item for item in entries if item.get("kind", "turn") == "turn"]
        redoItems = [item for item in entries if item.get("kind") == "redo_safety"]

        prunedIds: set[str] = set()
        if len(turnItems) > MAX_TURN_CHECKPOINTS:
            for oldItem in turnItems[: len(turnItems) - MAX_TURN_CHECKPOINTS]:
                prunedIds.add(str(oldItem.get("id") or ""))
        if len(redoItems) > MAX_REDO_CHECKPOINTS:
            for oldItem in redoItems[: len(redoItems) - MAX_REDO_CHECKPOINTS]:
                prunedIds.add(str(oldItem.get("id") or ""))

        if not prunedIds:
            return

        remaining = [item for item in entries if str(item.get("id") or "") not in prunedIds]
        self._saveIndex(remaining)
        for cpId in prunedIds:
            if cpId:
                shutil.rmtree(self.workspaceStoreDir / cpId, ignore_errors=True)

    def listCheckpoints(self, limit: int = 20, includeRedo: bool = True) -> list[dict[str, Any]]:
        """Lists valid checkpoints newest-first."""
        entries = self._loadIndex()
        validEntries: list[dict[str, Any]] = []
        for item in reversed(entries):
            cpId = str(item.get("id") or "")
            if not cpId:
                continue
            if not includeRedo and item.get("kind") == "redo_safety":
                continue
            if not (self.workspaceStoreDir / cpId / MANIFEST_FILE_NAME).exists():
                continue
            validEntries.append(item)
            if len(validEntries) >= max(1, limit):
                break
        return validEntries

    def getUiCheckpointMap(self) -> dict[str, dict[str, Any]]:
        """Returns a map of valid turn checkpoint IDs -> state including their active redoCheckpointId (if any)."""
        entries = self._loadIndex()
        validById: dict[str, dict[str, Any]] = {}
        redoBySource: dict[str, str] = {}

        for item in entries:
            cpId = str(item.get("id") or "")
            if not cpId or not (self.workspaceStoreDir / cpId / MANIFEST_FILE_NAME).exists():
                continue
            validById[cpId] = item
            if item.get("kind") == "redo_safety":
                srcId = str(item.get("sourceCheckpointId") or "")
                if srcId:
                    # Keep the newest still-valid redo_safety for this source turn
                    redoBySource[srcId] = cpId

        result: dict[str, dict[str, Any]] = {}
        for cpId, item in validById.items():
            if item.get("kind", "turn") != "turn":
                continue
            reverted = bool(item.get("reverted", False))
            redoId = redoBySource.get(cpId, "") if reverted else ""
            result[cpId] = {
                "id": cpId,
                "reverted": reverted,
                "status": str(item.get("status") or "completed"),
                "redoCheckpointId": redoId,
                "fileCount": int(item.get("fileCount") or 0),
                "hadShellCommands": bool(item.get("hadShellCommands", False)),
            }
        return result

    def undoLatestTurn(self) -> dict[str, Any]:
        """Reverts the most recent non-reverted 'turn' checkpoint."""
        entries = self._loadIndex()
        for item in reversed(entries):
            if item.get("kind", "turn") != "turn":
                continue
            if bool(item.get("reverted", False)):
                continue
            cpId = str(item.get("id") or "")
            if cpId and (self.workspaceStoreDir / cpId / MANIFEST_FILE_NAME).exists():
                return self.restoreCheckpoint(cpId)
        return {"ok": False, "error": "ℹ️ No active checkpoint found to undo in this workspace."}

    def _createRedoSafetyCheckpoint(self, sourceManifest: dict[str, Any]) -> str:
        """Snapshots current disk state before applying a restore so the user can always Redo."""
        redoId = TurnCheckpointSession._generateId("redo")
        redoDir = self.workspaceStoreDir / redoId
        redoBlobsDir = redoDir / BLOBS_DIR_NAME
        redoBlobsDir.mkdir(parents=True, exist_ok=True)

        sourceFiles = sourceManifest.get("files") or []
        savedFiles: list[dict[str, Any]] = []
        for idx, srcRec in enumerate(sourceFiles):
            if not isinstance(srcRec, dict):
                continue
            relPath = str(srcRec.get("relPath") or "")
            if not relPath or srcRec.get("skippedLargeFile"):
                continue
            absPath = self._resolveInsideWorkspace(relPath)
            if absPath is None:
                continue

            existsNow = absPath.exists() and absPath.is_file()
            beforeHash: Optional[str] = None
            blobFile = ""
            skippedLarge = False
            if existsNow:
                if absPath.stat().st_size > MAX_BLOB_BYTES:
                    skippedLarge = True
                else:
                    rawBytes = absPath.read_bytes()
                    beforeHash = computeBytesSha256(rawBytes)
                    blobFile = _safeBlobFileName(idx, relPath)
                    (redoBlobsDir / blobFile).write_bytes(rawBytes)

            savedFiles.append(
                {
                    "relPath": relPath,
                    "normKey": normalizeRelKey(relPath),
                    "existedBefore": existsNow,
                    "beforeHash": beforeHash,
                    "afterHash": None,
                    "blobFile": blobFile,
                    "skippedLargeFile": skippedLarge,
                }
            )

        redoManifest = {
            "id": redoId,
            "kind": "redo_safety",
            "sourceCheckpointId": str(sourceManifest.get("id") or ""),
            "status": "completed",
            "reverted": False,
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "workspaceRoot": str(self.workspaceRoot),
            "model": str(sourceManifest.get("model") or ""),
            "promptPreview": f"Redo safety for {sourceManifest.get('id')}",
            "hadShellCommands": False,
            "shellCommands": [],
            "files": savedFiles,
        }
        _atomicWriteJson(redoDir / MANIFEST_FILE_NAME, redoManifest)
        self._upsertIndexEntry(self._buildIndexEntry(redoManifest))
        self._enforceFifoQuotas()
        return redoId

    def _updateCheckpointRevertedFlag(self, checkpointId: str, reverted: bool) -> None:
        cpDir = self.workspaceStoreDir / checkpointId
        manifestPath = cpDir / MANIFEST_FILE_NAME
        if manifestPath.exists():
            manifest = _readJsonSafe(manifestPath, None)
            if isinstance(manifest, dict):
                manifest["reverted"] = reverted
                _atomicWriteJson(manifestPath, manifest)
        entries = self._loadIndex()
        changed = False
        for item in entries:
            if item.get("id") == checkpointId:
                item["reverted"] = reverted
                changed = True
                break
        if changed:
            self._saveIndex(entries)

    def _cleanupEmptyParents(self, deletedPath: Path) -> None:
        wsKey = normalizePathKey(self.workspaceRoot)
        parent = deletedPath.parent
        while normalizePathKey(parent) != wsKey:
            try:
                if parent.exists() and parent.is_dir() and not any(parent.iterdir()):
                    parent.rmdir()
                    parent = parent.parent
                else:
                    break
            except Exception:
                break

    def restoreCheckpoint(self, checkpointId: str) -> dict[str, Any]:
        """Restores files from a specific checkpoint ('turn' or 'redo_safety') with SHA-256 conflict protection."""
        cleanId = (checkpointId or "").strip()
        if not cleanId or "/" in cleanId or "\\" in cleanId or ".." in cleanId:
            return {"ok": False, "error": f"❌ Invalid checkpoint ID: '{checkpointId}'."}

        cpDir = self.workspaceStoreDir / cleanId
        manifestPath = cpDir / MANIFEST_FILE_NAME
        if not manifestPath.exists():
            return {"ok": False, "error": f"❌ Checkpoint not found: `{cleanId}`."}

        manifest = _readJsonSafe(manifestPath, None)
        if not isinstance(manifest, dict):
            return {"ok": False, "error": f"❌ Checkpoint manifest is corrupted: `{cleanId}`."}

        kind = str(manifest.get("kind") or "turn")
        files = manifest.get("files") or []
        if not isinstance(files, list) or not files:
            return {"ok": False, "error": f"ℹ️ Checkpoint `{cleanId}` has no file changes to restore."}

        # Always create a redo_safety snapshot before reverting a turn checkpoint
        redoCheckpointId = ""
        if kind == "turn":
            try:
                redoCheckpointId = self._createRedoSafetyCheckpoint(manifest)
            except Exception:
                redoCheckpointId = ""

        restoredFiles: list[str] = []
        deletedFiles: list[str] = []
        skippedFiles: list[str] = []
        conflictWarnings: list[str] = []

        for rec in files:
            if not isinstance(rec, dict):
                continue
            relPath = str(rec.get("relPath") or "")
            if not relPath:
                continue
            if rec.get("skippedLargeFile"):
                skippedFiles.append(f"{relPath} (>10 MB safety cap)")
                continue

            absPath = self._resolveInsideWorkspace(relPath)
            if absPath is None:
                skippedFiles.append(f"{relPath} (outside workspace)")
                continue

            expectedAfterHash = rec.get("afterHash")
            currentHash = computeFileSha256(absPath)
            if kind == "turn":
                if expectedAfterHash is None:
                    conflictWarnings.append(
                        f"`{relPath}` was from an interrupted turn (no final hash); current state was backed up."
                    )
                elif currentHash != expectedAfterHash:
                    conflictWarnings.append(
                        f"`{relPath}` was modified after the AI turn; your edits were backed up before restoring."
                    )

            if rec.get("existedBefore"):
                blobFile = str(rec.get("blobFile") or "")
                blobPath = cpDir / BLOBS_DIR_NAME / blobFile
                if not blobFile or not blobPath.exists():
                    skippedFiles.append(f"{relPath} (missing snapshot blob)")
                    continue
                try:
                    absPath.parent.mkdir(parents=True, exist_ok=True)
                    absPath.write_bytes(blobPath.read_bytes())
                    restoredFiles.append(relPath)
                except Exception as err:
                    skippedFiles.append(f"{relPath} ({err})")
            else:
                try:
                    if absPath.exists() and absPath.is_file():
                        os.unlink(absPath)
                        self._cleanupEmptyParents(absPath)
                        deletedFiles.append(relPath)
                except Exception as err:
                    skippedFiles.append(f"{relPath} ({err})")

        # Update reverted flags cleanly
        if kind == "turn":
            self._updateCheckpointRevertedFlag(cleanId, True)
            # Store post-restore hashes in redo_safety manifest if needed
            if redoCheckpointId:
                redoManifestPath = self.workspaceStoreDir / redoCheckpointId / MANIFEST_FILE_NAME
                redoManifest = _readJsonSafe(redoManifestPath, None)
                if isinstance(redoManifest, dict):
                    for rFile in redoManifest.get("files") or []:
                        if isinstance(rFile, dict) and rFile.get("relPath"):
                            rAbs = self._resolveInsideWorkspace(rFile["relPath"])
                            if rAbs is not None:
                                rFile["afterHash"] = computeFileSha256(rAbs)
                    _atomicWriteJson(redoManifestPath, redoManifest)
        elif kind == "redo_safety":
            sourceId = str(manifest.get("sourceCheckpointId") or "")
            if sourceId:
                self._updateCheckpointRevertedFlag(sourceId, False)

        hadShellCommands = bool(manifest.get("hadShellCommands", False))
        shellCommands = [str(c) for c in (manifest.get("shellCommands") or []) if c]

        summaryParts: list[str] = []
        actionLabel = "↪️ Redo completed" if kind == "redo_safety" else "↩️ Reverted checkpoint"
        summaryParts.append(f"{actionLabel} `{cleanId}`")
        if restoredFiles:
            summaryParts.append(f"Restored ({len(restoredFiles)}): " + ", ".join(f"`{p}`" for p in restoredFiles))
        if deletedFiles:
            summaryParts.append(f"Removed newly created ({len(deletedFiles)}): " + ", ".join(f"`{p}`" for p in deletedFiles))
        if skippedFiles:
            summaryParts.append("Skipped: " + ", ".join(skippedFiles))
        if conflictWarnings:
            summaryParts.append("⚠️ " + " ".join(conflictWarnings))
        if redoCheckpointId:
            summaryParts.append(f"Safety/Redo backup: `{redoCheckpointId}` (use `!local restore {redoCheckpointId}` or `↪️ Redo` to reapply).")
        if hadShellCommands:
            summaryParts.append(
                "⚠️ Note: File edits were restored, but side effects from shell commands executed in that turn are outside checkpoint scope."
            )

        return {
            "ok": True,
            "checkpointId": cleanId,
            "kind": kind,
            "sourceCheckpointId": str(manifest.get("sourceCheckpointId") or ""),
            "redoCheckpointId": redoCheckpointId,
            "restoredFiles": restoredFiles,
            "deletedFiles": deletedFiles,
            "skippedFiles": skippedFiles,
            "conflictWarnings": conflictWarnings,
            "hadShellCommands": hadShellCommands,
            "shellCommands": shellCommands,
            "summary": "\n".join(summaryParts),
        }

    def restoreSingleFile(self, checkpointId: str, relPath: str) -> dict[str, Any]:
        """Restores a single file from a checkpoint with SHA-256 conflict detection and a safety backup."""
        cleanId = (checkpointId or "").strip()
        if not cleanId or "/" in cleanId or "\\" in cleanId or ".." in cleanId:
            return {"ok": False, "error": f"❌ Invalid checkpoint ID: '{checkpointId}'."}

        targetNormKey = normalizeRelKey(relPath)
        if not targetNormKey:
            return {"ok": False, "error": "❌ File path is required."}

        cpDir = self.workspaceStoreDir / cleanId
        manifestPath = cpDir / MANIFEST_FILE_NAME
        if not manifestPath.exists():
            return {"ok": False, "error": f"❌ Checkpoint not found: `{cleanId}`."}

        manifest = _readJsonSafe(manifestPath, None)
        if not isinstance(manifest, dict):
            return {"ok": False, "error": f"❌ Checkpoint manifest is corrupted: `{cleanId}`."}

        matchedRec: Optional[dict[str, Any]] = None
        for rec in manifest.get("files") or []:
            if isinstance(rec, dict) and normalizeRelKey(str(rec.get("relPath") or "")) == targetNormKey:
                matchedRec = rec
                break

        if matchedRec is None:
            return {"ok": False, "error": f"❌ File `{relPath}` was not part of checkpoint `{cleanId}`."}

        if matchedRec.get("skippedLargeFile"):
            return {"ok": False, "error": f"⚠️ `{relPath}` exceeded the 10 MB snapshot limit and cannot be restored."}

        cleanRelPath = str(matchedRec.get("relPath") or relPath)
        absPath = self._resolveInsideWorkspace(cleanRelPath)
        if absPath is None:
            return {"ok": False, "error": f"❌ Path `{cleanRelPath}` is outside the workspace."}

        # Create a single-file redo_safety backup before modifying disk (empty sourceCheckpointId so full turn flag stays intact)
        redoCheckpointId = ""
        try:
            singleFileStub = {
                "id": "",
                "model": str(manifest.get("model") or ""),
                "files": [matchedRec],
            }
            redoCheckpointId = self._createRedoSafetyCheckpoint(singleFileStub)
        except Exception:
            redoCheckpointId = ""

        conflictWarnings: list[str] = []
        expectedAfterHash = matchedRec.get("afterHash")
        currentHash = computeFileSha256(absPath)
        if expectedAfterHash is None:
            conflictWarnings.append(
                f"`{cleanRelPath}` was from an interrupted turn; current state was backed up."
            )
        elif currentHash != expectedAfterHash:
            conflictWarnings.append(
                f"`{cleanRelPath}` was modified after that turn; your edits were backed up before restoring."
            )

        actionDesc = ""
        if matchedRec.get("existedBefore"):
            blobFile = str(matchedRec.get("blobFile") or "")
            blobPath = cpDir / BLOBS_DIR_NAME / blobFile
            if not blobFile or not blobPath.exists():
                return {"ok": False, "error": f"❌ Missing snapshot blob for `{cleanRelPath}`."}
            try:
                absPath.parent.mkdir(parents=True, exist_ok=True)
                absPath.write_bytes(blobPath.read_bytes())
                actionDesc = f"↩️ Restored `{cleanRelPath}` from `{cleanId}`"
            except Exception as err:
                return {"ok": False, "error": f"❌ Failed to restore `{cleanRelPath}`: {err}"}
        else:
            try:
                if absPath.exists() and absPath.is_file():
                    os.unlink(absPath)
                    self._cleanupEmptyParents(absPath)
                actionDesc = f"🗑️ Removed newly created `{cleanRelPath}` (from `{cleanId}`)"
            except Exception as err:
                return {"ok": False, "error": f"❌ Failed to remove `{cleanRelPath}`: {err}"}

        summaryParts = [actionDesc]
        if conflictWarnings:
            summaryParts.append("⚠️ " + " ".join(conflictWarnings))
        if redoCheckpointId:
            summaryParts.append(f"Safety backup: `{redoCheckpointId}` (use `!local restore {redoCheckpointId}` to undo).")

        return {
            "ok": True,
            "checkpointId": cleanId,
            "relPath": cleanRelPath,
            "redoCheckpointId": redoCheckpointId,
            "conflictWarnings": conflictWarnings,
            "summary": "\n".join(summaryParts),
        }

    def rewindToCheckpoint(self, targetCheckpointId: str) -> dict[str, Any]:
        """Rewinds the target 'turn' checkpoint and all newer non-reverted turns in reverse chronological order."""
        cleanTarget = (targetCheckpointId or "").strip()
        if not cleanTarget or "/" in cleanTarget or "\\" in cleanTarget or ".." in cleanTarget:
            return {"ok": False, "error": f"❌ Invalid checkpoint ID: '{targetCheckpointId}'."}

        entries = self._loadIndex()
        turnEntries = [
            item
            for item in entries
            if item.get("kind", "turn") == "turn"
            and (self.workspaceStoreDir / str(item.get("id") or "") / MANIFEST_FILE_NAME).exists()
        ]
        targetIdx = next((i for i, item in enumerate(turnEntries) if item.get("id") == cleanTarget), -1)
        if targetIdx < 0:
            return {"ok": False, "error": f"❌ Turn checkpoint not found: `{cleanTarget}`."}

        # Collect target and all subsequent non-reverted turns, newest-first
        chainToRevert = [
            item
            for item in reversed(turnEntries[targetIdx:])
            if not bool(item.get("reverted", False))
        ]
        if not chainToRevert:
            return {"ok": False, "error": f"ℹ️ Checkpoint `{cleanTarget}` and all newer turns are already reverted."}

        revertedIds: list[str] = []
        redoIds: list[str] = []
        restoredFiles: list[str] = []
        deletedFiles: list[str] = []
        conflictWarnings: list[str] = []
        hadShellCommands = False

        for item in chainToRevert:
            cpId = str(item.get("id") or "")
            res = self.restoreCheckpoint(cpId)
            if not res.get("ok"):
                return {
                    "ok": False,
                    "error": f"❌ Chain rewind stopped at `{cpId}`: {res.get('error')}",
                    "revertedIds": revertedIds,
                    "redoIds": redoIds,
                }
            revertedIds.append(cpId)
            if res.get("redoCheckpointId"):
                redoIds.append(str(res["redoCheckpointId"]))
            for f in res.get("restoredFiles") or []:
                if f not in restoredFiles:
                    restoredFiles.append(f)
            for f in res.get("deletedFiles") or []:
                if f not in deletedFiles:
                    deletedFiles.append(f)
            conflictWarnings.extend(res.get("conflictWarnings") or [])
            if res.get("hadShellCommands"):
                hadShellCommands = True

        summaryParts = [f"⏪ Rewound {len(revertedIds)} turn(s) back to `{cleanTarget}`"]
        if restoredFiles:
            summaryParts.append(f"Restored ({len(restoredFiles)}): " + ", ".join(f"`{p}`" for p in restoredFiles))
        if deletedFiles:
            summaryParts.append(f"Removed ({len(deletedFiles)}): " + ", ".join(f"`{p}`" for p in deletedFiles))
        if conflictWarnings:
            summaryParts.append(f"⚠️ {len(conflictWarnings)} manual-edit conflict(s) were backed up before restoring.")
        if hadShellCommands:
            summaryParts.append("⚠️ Note: One or more rewound turns ran shell commands whose side effects are outside checkpoint scope.")

        return {
            "ok": True,
            "targetCheckpointId": cleanTarget,
            "revertedIds": revertedIds,
            "redoIds": redoIds,
            "restoredFiles": restoredFiles,
            "deletedFiles": deletedFiles,
            "conflictWarnings": conflictWarnings,
            "hadShellCommands": hadShellCommands,
            "summary": "\n".join(summaryParts),
        }

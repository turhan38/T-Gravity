# Core local AI agent orchestration loop (Provider <-> ToolExecutor)
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Optional

from src.configManager import (
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_MAX_THINKING_CHARS,
    DEFAULT_MAX_THINKING_SECONDS,
    DEFAULT_MICRO_STEP_MODE,
    DEFAULT_MODEL_NAME,
    DEFAULT_PERMISSION_MODE,
    DEFAULT_TEMPERATURE,
    DEFAULT_THINKING_STYLE,
)
from src.engine.microStepPlanner import (
    MICRO_STEP_PLAN_MAX_THINKING_CHARS,
    MICRO_STEP_PLAN_MAX_THINKING_SECONDS,
    MicroStepPlanner,
    resolveMicroStepActive,
)
from src.engine.promptBuilder import WORKSPACE_CODE_EXTENSIONS, PromptBuilder
from src.engine.thinkingController import ThinkingController
from src.projectConfig import ProjectConfigLoader
from src.providers.base import BaseLlmProvider, LlmProviderError
from src.toolExecutor import ToolExecutor
from src.tools.checkpointManager import CheckpointManager
from src.tools.repoMapper import RepoMapper


class LocalAgentEngine:
    """Shared local agent execution loop used by both the PreInvocation hook and the MCP side panel."""

    def __init__(self, ollamaClient: BaseLlmProvider, config: dict[str, Any]) -> None:
        self.ollamaClient = ollamaClient
        self.config = dict(config or {})
        self.promptBuilder = PromptBuilder()
        self.thinkingController = ThinkingController()
        self.microStepPlanner = MicroStepPlanner(self.promptBuilder, self.thinkingController)
        self.projectConfigLoader = ProjectConfigLoader()

    # Backward-compatible helper delegations
    def buildSystemPrompt(
        self,
        workspacePath: str,
        permissionMode: str,
        modelName: str = "",
        codeSnapshot: str = "",
        thinkingStyle: str = DEFAULT_THINKING_STYLE,
        repoMapText: str = "",
    ) -> str:
        effectiveModel = (modelName or str(self.config.get("activeModel") or DEFAULT_MODEL_NAME)).strip()
        return self.promptBuilder.buildSystemPrompt(
            workspacePath=workspacePath,
            permissionMode=permissionMode,
            modelName=effectiveModel,
            codeSnapshot=codeSnapshot,
            thinkingStyle=thinkingStyle,
            repoMapText=repoMapText,
        )

    def _detectThinkingLoop(self, thinkingText: str) -> bool:
        return self.thinkingController.detectThinkingLoop(thinkingText)

    def _buildStepOllamaOptions(
        self,
        baseTemperature: float,
        contextLength: int,
        stepThinkingEnabled: bool,
    ) -> dict[str, Any]:
        return self.thinkingController.buildStepOllamaOptions(baseTemperature, contextLength, stepThinkingEnabled)

    def _findBrokenValidations(self, changedFiles: list[dict[str, Any]]) -> list[str]:
        """Checks the latest state of modified files for remaining syntax or logic warnings."""
        latestByPath: dict[str, dict[str, Any]] = {}
        for item in changedFiles:
            pathKey = str(item.get("path") or "")
            if pathKey:
                latestByPath[pathKey] = item

        problems: list[str] = []
        for pathKey, item in latestByPath.items():
            validation = item.get("validation")
            if not isinstance(validation, dict):
                continue
            if not validation.get("isValid", True):
                issues = "; ".join(validation.get("issues") or [])
                problems.append(f"`{pathKey}` has a syntax error: {issues}")
            elif validation.get("warnings"):
                warns = "; ".join(validation.get("warnings") or [])
                problems.append(f"`{pathKey}` has a potential logic warning: {warns}")
        return problems

    def runAgentTurn(
        self,
        userPrompt: str,
        workspacePath: str,
        historyMessages: Optional[list[dict[str, str]]] = None,
        onEvent: Optional[Callable[[dict[str, Any]], None]] = None,
        approvalCallback: Optional[Callable[[str, dict[str, Any]], bool]] = None,
        isCancelled: Optional[Callable[[], bool]] = None,
        useStream: bool = False,
        softDeadlineSeconds: Optional[float] = None,
        checkpointDataDir: Optional[str] = None,
    ) -> dict[str, Any]:
        """Executes a multi-step local LLM tool-calling and self-validation loop for one user prompt."""
        projectSettings = self.projectConfigLoader.loadForWorkspace(workspacePath)
        effectiveConfig = self.projectConfigLoader.mergeIntoConfig(self.config, projectSettings)
        verifyCfg = projectSettings.get("verify") if isinstance(projectSettings.get("verify"), dict) else {}

        modelName = str(effectiveConfig.get("activeModel") or DEFAULT_MODEL_NAME).strip()
        permissionMode = str(effectiveConfig.get("permissionMode") or DEFAULT_PERMISSION_MODE).strip()
        enableThinking = bool(effectiveConfig.get("enableThinking", True))
        maxIterations = max(1, int(effectiveConfig.get("maxIterations") or DEFAULT_MAX_ITERATIONS))
        contextLength = int(effectiveConfig.get("contextLength") or DEFAULT_CONTEXT_LENGTH)
        rawTemp = effectiveConfig.get("temperature")
        temperature = float(rawTemp) if rawTemp is not None else DEFAULT_TEMPERATURE
        maxThinkingChars = int(effectiveConfig.get("maxThinkingChars") or DEFAULT_MAX_THINKING_CHARS)
        maxThinkingSeconds = int(effectiveConfig.get("maxThinkingSeconds") or DEFAULT_MAX_THINKING_SECONDS)
        thinkingStyle = str(effectiveConfig.get("thinkingStyle") or DEFAULT_THINKING_STYLE).strip().lower()
        microStepMode = str(effectiveConfig.get("microStepMode") or DEFAULT_MICRO_STEP_MODE).strip().lower()
        isMicroStepEnabled, microStepReason = resolveMicroStepActive(modelName, microStepMode)

        checkpointSession = None
        if permissionMode != "chatOnly" and (workspacePath or "").strip():
            try:
                cpManager = CheckpointManager(workspaceRoot=workspacePath, dataDir=checkpointDataDir)
                checkpointSession = cpManager.beginTurn(promptPreview=userPrompt, modelName=modelName)
            except Exception:
                checkpointSession = None

        def finalizeTurnCheckpoint(aborted: bool) -> str:
            if checkpointSession is None:
                return ""
            return checkpointSession.finalize(aborted=aborted) or ""

        toolExecutor = ToolExecutor(
            workspaceRoot=workspacePath,
            permissionMode=permissionMode,
            approvalCallback=approvalCallback,
            enabledValidators=projectSettings.get("validators"),
            extraIgnoreDirs=projectSettings.get("ignoreDirs"),
            checkpointSession=checkpointSession,
        )
        toolDefs = toolExecutor.getToolDefinitions()
        skipToolsForSnippet = self.promptBuilder.shouldSkipToolsForSnippetPrompt(userPrompt)
        if skipToolsForSnippet:
            toolDefs = []

        codeSnapshot = ""
        preloadedPaths: set[Path] = set()
        repoMapText = ""
        repoMapCfg = projectSettings.get("repoMap") if isinstance(projectSettings.get("repoMap"), dict) else {}
        if toolDefs and not skipToolsForSnippet:
            codeSnapshot, preloadedPaths = self.promptBuilder.collectWorkspaceCodeSnapshot(toolExecutor.workspaceRoot)
            if preloadedPaths:
                toolExecutor.inspectedPaths.update(preloadedPaths)
            elif repoMapCfg.get("enabled", True):
                try:
                    mapper = RepoMapper(
                        workspaceRoot=str(toolExecutor.workspaceRoot),
                        dataDir=checkpointDataDir,
                        extraIgnoreDirs=projectSettings.get("ignoreDirs"),
                    )
                    mapResult = mapper.buildRepoMap(
                        maxTokens=repoMapCfg.get("maxTokens"),
                        contextLength=contextLength,
                    )
                    repoMapText = str(mapResult.get("text") or "")
                except Exception:
                    repoMapText = ""

        workspaceHasCodeFiles = bool(preloadedPaths or repoMapText)
        if not workspaceHasCodeFiles:
            try:
                workspaceHasCodeFiles = any(
                    p.is_file() and p.suffix.lower() in WORKSPACE_CODE_EXTENSIONS
                    for p in toolExecutor.workspaceRoot.iterdir()
                )
            except Exception:
                workspaceHasCodeFiles = False

        turnClockStart = time.monotonic()
        deadlineState = {"triggered": False}

        def isUserCancelled() -> bool:
            return bool(isCancelled is not None and isCancelled())

        def combinedCancelCheck() -> bool:
            if isUserCancelled():
                return True
            if softDeadlineSeconds is not None and (time.monotonic() - turnClockStart) >= softDeadlineSeconds:
                deadlineState["triggered"] = True
                return True
            return False

        def emitEvent(eventData: dict[str, Any]) -> None:
            self._emitEvent(onEvent, eventData)

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": self.buildSystemPrompt(
                    workspacePath=str(toolExecutor.workspaceRoot),
                    permissionMode=permissionMode,
                    modelName=modelName,
                    codeSnapshot=codeSnapshot,
                    thinkingStyle=thinkingStyle,
                    repoMapText=repoMapText,
                ),
            }
        ]
        if historyMessages:
            for msg in historyMessages:
                role = str(msg.get("role") or "").strip()
                content = str(msg.get("content") or "")
                if role in ("user", "assistant") and content.strip():
                    messages.append({"role": role, "content": content})

        effectiveUserContent = userPrompt
        if toolDefs and self.promptBuilder.promptRequestsFileModification(
            userPrompt, workspaceHasCodeFiles=workspaceHasCodeFiles
        ):
            priorTurnNote = (
                "Earlier conversation turns are already completed on disk — focus STRICTLY on this NEW request. "
                if historyMessages
                else ""
            )
            effectiveUserContent = (
                f"{userPrompt}\n\n"
                f"[Note: {priorTurnNote}Invoke `writeFile` or `editFile` directly first without printing full code blocks in chat; "
                "the UI shows diffs automatically.]"
            )

        messages.append({"role": "user", "content": effectiveUserContent})
        turnStartIdx = len(messages) - 1

        toolLogs: list[dict[str, Any]] = []
        thinkingParts: list[str] = []
        finalReply = ""
        iterationsUsed = 0
        selfCheckCount = 0
        verifyRetryCount = 0
        toolParseRetryCount = 0
        verifyPassedSinceLastEdit = False
        hallucinationRetrySent = False
        microSteps: list[str] = []
        currentMicroStepIdx = 0
        recentReadKeys: set[tuple[str, int, int]] = set()
        failedEditCounts: dict[str, int] = {}
        latestMetrics: dict[str, Any] = {}

        try:
            shouldPlanMicroSteps = (
                isMicroStepEnabled
                and bool(toolDefs)
                and maxIterations >= 3
                and self.promptBuilder.promptRequestsFileModification(
                    userPrompt, workspaceHasCodeFiles=workspaceHasCodeFiles
                )
                and (microStepMode == "on" or self.microStepPlanner.isComplexMultiStepPrompt(userPrompt))
            )
            if shouldPlanMicroSteps and not combinedCancelCheck():
                plannedSteps, planThinking = self.microStepPlanner.generateMicroStepPlan(
                    provider=self.ollamaClient,
                    modelName=modelName,
                    systemMessage=messages[0],
                    userPrompt=userPrompt,
                    enableThinking=enableThinking,
                    temperature=temperature,
                    contextLength=contextLength,
                    maxThinkingChars=maxThinkingChars,
                    maxThinkingSeconds=maxThinkingSeconds,
                    useStream=useStream,
                    emitEvent=emitEvent,
                    combinedCancelCheck=combinedCancelCheck,
                )
                if planThinking:
                    thinkingParts.append(planThinking)
                if len(plannedSteps) >= 2 and not combinedCancelCheck():
                    microSteps = plannedSteps
                    planLines = "\n".join(f"{idx + 1}. {step}" for idx, step in enumerate(microSteps))
                    planBanner = f"🧩 Micro-Step Plan ({len(microSteps)} steps · {microStepReason}):\n{planLines}"
                    thinkingParts.append(planBanner)
                    emitEvent({"type": "microPlan", "steps": list(microSteps), "reason": microStepReason})
                    emitEvent({"type": "token", "channel": "thinking", "text": f"\n{planBanner}\n"})
                    messages.append({"role": "assistant", "content": f"📋 Micro-Step Plan:\n{planLines}"})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"🧩 Execute Micro-Step 1/{len(microSteps)} ONLY: {microSteps[0]}\n"
                                "Call `writeFile` or `editFile` directly on disk right now. "
                                "Focus cleanly on this micro-step without pasting code blocks in chat."
                            ),
                        }
                    )
                    turnStartIdx = len(messages) - 1

            for stepIndex in range(1, maxIterations + 1):
                if combinedCancelCheck():
                    if deadlineState["triggered"]:
                        partialText = finalReply.strip()
                        budgetNote = (
                            "⏱️ *Delivered response within the main-chat time budget (0 cloud quota). "
                            "For longer multi-step tasks with live token streaming, use the **🤖 T-Gravity** side panel.*"
                        )
                        finalReply = f"{partialText}\n\n---\n{budgetNote}" if partialText else budgetNote
                        break
                    return self._buildResult(
                        ok=False,
                        reply=finalReply,
                        thinking="\n".join(thinkingParts),
                        toolLogs=toolLogs,
                        changedFiles=toolExecutor.getChangedFiles(),
                        modelName=modelName,
                        iterations=iterationsUsed,
                        error="⏹ Stopped by user.",
                        checkpointId=finalizeTurnCheckpoint(aborted=True),
                    )

                iterationsUsed = stepIndex
                emitEvent({"type": "iterationStart", "iteration": stepIndex, "model": modelName})

                existingChangedFiles = toolExecutor.getChangedFiles()
                hasRemainingMicroSteps = bool(microSteps) and currentMicroStepIdx < (len(microSteps) - 1)
                hasPendingVerifyFix = verifyRetryCount > 0 and not verifyPassedSinceLastEdit
                hasVerifiedEditsOnly = (
                    bool(existingChangedFiles)
                    and not hasRemainingMicroSteps
                    and not hasPendingVerifyFix
                    and not self._findBrokenValidations(existingChangedFiles)
                )
                stepThinkingEnabled = bool(enableThinking and not hasVerifiedEditsOnly)
                stepMaxThinkingChars = (
                    min(maxThinkingChars, 500 if currentMicroStepIdx > 0 else MICRO_STEP_PLAN_MAX_THINKING_CHARS)
                    if microSteps
                    else maxThinkingChars
                )
                stepMaxThinkingSeconds = (
                    min(maxThinkingSeconds, 15 if currentMicroStepIdx > 0 else MICRO_STEP_PLAN_MAX_THINKING_SECONDS)
                    if microSteps
                    else maxThinkingSeconds
                )

                try:
                    if useStream:
                        modelResponse = self.thinkingController.executeStreamingStep(
                            provider=self.ollamaClient,
                            modelName=modelName,
                            messages=messages,
                            tools=toolDefs or None,
                            stepThinkingEnabled=stepThinkingEnabled,
                            temperature=temperature,
                            contextLength=contextLength,
                            stepMaxThinkingChars=stepMaxThinkingChars,
                            stepMaxThinkingSeconds=stepMaxThinkingSeconds,
                            emitEvent=emitEvent,
                            combinedCancelCheck=combinedCancelCheck,
                            isUserCancelled=isUserCancelled,
                            isDeadlineTriggered=lambda: bool(deadlineState["triggered"]),
                            thinkingParts=thinkingParts,
                        )
                    else:
                        stepOptions = self.thinkingController.buildStepOllamaOptions(
                            temperature,
                            contextLength,
                            stepThinkingEnabled,
                        )
                        modelResponse = self.ollamaClient.chatOnce(
                            modelName=modelName,
                            messages=messages,
                            tools=toolDefs or None,
                            enableThinking=stepThinkingEnabled,
                            options=stepOptions,
                        )
                except LlmProviderError as stepErr:
                    errLower = str(stepErr).lower()
                    isToolParseError = any(
                        tok in errLower
                        for tok in ("parsing tool call", "invalid syntax", "invalid character", "unmarshal", "json")
                    )
                    if isToolParseError and toolParseRetryCount < 1 and stepIndex < maxIterations and not combinedCancelCheck():
                        toolParseRetryCount += 1
                        retryLog = {
                            "toolName": "ollamaRetry",
                            "arguments": {},
                            "ok": False,
                            "summary": "⚠️ Malformed tool-call JSON from local model — retrying with smaller edit...",
                        }
                        toolLogs.append(retryLog)
                        emitEvent({"type": "toolEnd", "log": retryLog, "result": {"ok": False, "error": str(stepErr)}})
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "⚠️ Your previous tool call failed Ollama JSON parsing (invalid syntax/escaping). "
                                    "Re-emit a clean, valid tool call with properly escaped quotes — for large HTML/CSS/code edits, "
                                    "apply a smaller targeted `editFile` (using `startLine`/`endLine`) or clean `writeFile`."
                                ),
                            }
                        )
                        continue
                    raise

                if deadlineState["triggered"]:
                    partialText = str(modelResponse.get("content") or "").strip() or finalReply.strip()
                    budgetNote = (
                        "⏱️ *Delivered response within the main-chat time budget (0 cloud quota). "
                        "For longer multi-step tasks with live token streaming, use the **🤖 T-Gravity** side panel.*"
                    )
                    finalReply = f"{partialText}\n\n---\n{budgetNote}" if partialText else budgetNote
                    break

                if modelResponse.get("doneReason") == "cancelled" or isUserCancelled():
                    partialReply = str(modelResponse.get("content") or "").strip() or finalReply
                    return self._buildResult(
                        ok=False,
                        reply=partialReply,
                        thinking="\n".join(thinkingParts),
                        toolLogs=toolLogs,
                        changedFiles=toolExecutor.getChangedFiles(),
                        modelName=modelName,
                        iterations=iterationsUsed,
                        error="⏹ Stopped by user.",
                        checkpointId=finalizeTurnCheckpoint(aborted=True),
                    )

                stepThinking = str(modelResponse.get("thinking") or "").strip()
                if stepThinking:
                    thinkingParts.append(stepThinking)

                rawMetrics = modelResponse.get("metrics")
                if isinstance(rawMetrics, dict) and rawMetrics:
                    promptTokens = int(rawMetrics.get("promptTokens") or 0)
                    evalTokens = int(rawMetrics.get("evalTokens") or 0)
                    usedTokens = promptTokens + evalTokens
                    fillPct = round(min(100.0, (usedTokens / contextLength) * 100.0), 1) if contextLength > 0 else 0.0
                    latestMetrics = {
                        "promptTokens": promptTokens,
                        "evalTokens": evalTokens,
                        "usedTokens": usedTokens,
                        "contextLength": contextLength,
                        "contextFillPct": fillPct,
                        "tokensPerSec": float(rawMetrics.get("tokensPerSec") or 0.0),
                        "promptEvalMs": int(rawMetrics.get("promptEvalMs") or 0),
                        "totalMs": int(rawMetrics.get("totalMs") or 0),
                    }
                    emitEvent({"type": "metrics", "metrics": dict(latestMetrics)})

                stepContent = str(modelResponse.get("content") or "")
                toolCalls = modelResponse.get("toolCalls") or []
                emitEvent(
                    {
                        "type": "stepContentFinalized",
                        "content": stepContent,
                        "hasToolCalls": bool(toolCalls),
                    }
                )

                if toolCalls:
                    messages.append({"role": "assistant", "content": stepContent, "tool_calls": toolCalls})
                    stepHadValidFileEdit = False
                    stepHadFullWriteFile = False
                    for callItem in toolCalls:
                        if isUserCancelled():
                            return self._buildResult(
                                ok=False,
                                reply=finalReply,
                                thinking="\n".join(thinkingParts),
                                toolLogs=toolLogs,
                                changedFiles=toolExecutor.getChangedFiles(),
                                modelName=modelName,
                                iterations=iterationsUsed,
                                error="⏹ Stopped by user.",
                                checkpointId=finalizeTurnCheckpoint(aborted=True),
                            )

                        fnObj = callItem.get("function") or {}
                        toolName = str(fnObj.get("name") or "")
                        toolArgs = fnObj.get("arguments") or {}

                        emitEvent({"type": "toolStart", "toolName": toolName, "arguments": toolArgs})
                        duplicateReadKey: Optional[tuple[str, int, int]] = None
                        if toolName == "readFile":
                            readPathKey = str(toolArgs.get("path") or "").strip().lower()
                            readStart = max(1, int(toolArgs.get("startLine") or 1))
                            readEnd = int(toolArgs.get("endLine") or 200)
                            candidateKey = (readPathKey, readStart, readEnd)
                            if readPathKey and candidateKey in recentReadKeys:
                                duplicateReadKey = candidateKey

                        if duplicateReadKey is not None:
                            toolResult = {
                                "ok": True,
                                "path": str(toolArgs.get("path") or ""),
                                "startLine": duplicateReadKey[1],
                                "endLine": duplicateReadKey[2],
                                "note": (
                                    "⚡ You ALREADY read these exact lines and the file has NOT changed. "
                                    "Do NOT re-read it — apply your concrete fix directly with `writeFile` "
                                    "or `editFile` right now."
                                ),
                            }
                        else:
                            toolResult = toolExecutor.executeTool(toolName, toolArgs)
                            if toolName == "readFile" and bool(toolResult.get("ok")):
                                readPathKey = str(toolArgs.get("path") or "").strip().lower()
                                readStart = max(1, int(toolArgs.get("startLine") or 1))
                                readEnd = int(toolArgs.get("endLine") or 200)
                                if readPathKey:
                                    recentReadKeys.add((readPathKey, readStart, readEnd))
                            elif toolName in ("writeFile", "editFile") and bool(toolResult.get("ok")):
                                recentReadKeys.clear()
                                verifyPassedSinceLastEdit = False
                                editPathKey = str(toolArgs.get("path") or "").strip().lower()
                                if editPathKey:
                                    failedEditCounts.pop(editPathKey, None)
                                valObj = toolResult.get("validation")
                                if not isinstance(valObj, dict) or valObj.get("isValid", True):
                                    stepHadValidFileEdit = True
                                    if toolName == "writeFile":
                                        stepHadFullWriteFile = True
                            elif toolName == "editFile" and not bool(toolResult.get("ok")):
                                editPathKey = str(toolArgs.get("path") or "").strip().lower()
                                if editPathKey:
                                    failedEditCounts[editPathKey] = failedEditCounts.get(editPathKey, 0) + 1
                                    if failedEditCounts[editPathKey] >= 2:
                                        toolResult = dict(toolResult)
                                        toolResult["error"] = (
                                            f"{toolResult.get('error', '')}\n\n"
                                            f"🛑 STOP calling `editFile` on '{toolArgs.get('path')}' "
                                            f"({failedEditCounts[editPathKey]} consecutive failures). "
                                            "Call `writeFile` with the COMPLETE valid file right now!"
                                        )

                        logEntry = {
                            "toolName": toolName,
                            "arguments": toolArgs,
                            "ok": bool(toolResult.get("ok")),
                            "summary": self._summarizeToolResult(toolName, toolResult),
                        }
                        toolLogs.append(logEntry)
                        emitEvent({"type": "toolEnd", "log": logEntry, "result": toolResult})
                        messages.append(
                            {
                                "role": "tool",
                                "tool_name": toolName,
                                "content": json.dumps(toolResult, ensure_ascii=False),
                            }
                        )

                    if (
                        microSteps
                        and stepHadValidFileEdit
                        and currentMicroStepIdx < (len(microSteps) - 1)
                        and stepIndex < maxIterations
                    ):
                        prevStepNum = currentMicroStepIdx + 1
                        if stepHadFullWriteFile:
                            remainingSteps = microSteps[currentMicroStepIdx + 1 :]
                            currentMicroStepIdx = len(microSteps) - 1
                            remainingSummary = "; ".join(remainingSteps)
                            stepBanner = f"🧩 Micro-Step Final Check: {remainingSummary}"
                            thinkingParts.append(stepBanner)
                            emitEvent(
                                {
                                    "type": "microStepAdvance",
                                    "stepIndex": len(microSteps),
                                    "totalSteps": len(microSteps),
                                    "stepText": remainingSummary,
                                }
                            )
                            emitEvent({"type": "token", "channel": "thinking", "text": f"\n{stepBanner}\n"})
                            messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        f"✅ Full file saved in Micro-Step {prevStepNum}/{len(microSteps)}. "
                                        f"Do NOT re-read the file. Remaining planned items: {remainingSummary}. "
                                        "If anything is still missing (or there is a validation warning), apply a small targeted `editFile` now; "
                                        "otherwise reply immediately with a concise final summary."
                                    ),
                                }
                            )
                        else:
                            currentMicroStepIdx += 1
                            nextStepNum = currentMicroStepIdx + 1
                            nextStepText = microSteps[currentMicroStepIdx]
                            stepBanner = f"🧩 Micro-Step {nextStepNum}/{len(microSteps)}: {nextStepText}"
                            thinkingParts.append(stepBanner)
                            emitEvent(
                                {
                                    "type": "microStepAdvance",
                                    "stepIndex": nextStepNum,
                                    "totalSteps": len(microSteps),
                                    "stepText": nextStepText,
                                }
                            )
                            emitEvent({"type": "token", "channel": "thinking", "text": f"\n{stepBanner}\n"})
                            messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        f"✅ Micro-Step {prevStepNum}/{len(microSteps)} applied cleanly. "
                                        f"Now execute Micro-Step {nextStepNum}/{len(microSteps)} ONLY: {nextStepText}\n"
                                        "Apply this incremental change with `editFile` (or `writeFile` if cleaner; do NOT re-read the whole file unless needed). "
                                        "If this step is already fully implemented in the file you just saved, "
                                        "do NOT rewrite the file — simply reply with a concise final summary."
                                    ),
                                }
                            )
                    continue

                currentChangedFiles = toolExecutor.getChangedFiles()
                readAnyFileThisTurn = any(log.get("toolName") == "readFile" for log in toolLogs)
                hadFailedEditThisTurn = any(
                    not log.get("ok") and log.get("toolName") in ("editFile", "writeFile") for log in toolLogs
                )
                if (
                    toolDefs
                    and not hallucinationRetrySent
                    and stepIndex < maxIterations
                    and self.promptBuilder.needsToolExecutionRetry(
                        userPrompt,
                        stepContent,
                        currentChangedFiles,
                        workspaceHasCodeFiles=workspaceHasCodeFiles,
                        readAnyFileThisTurn=readAnyFileThisTurn,
                        hadFailedEditThisTurn=hadFailedEditThisTurn,
                    )
                ):
                    hallucinationRetrySent = True
                    if hadFailedEditThisTurn and codeSnapshot:
                        messages = [
                            messages[0],
                            {
                                "role": "user",
                                "content": (
                                    f"{userPrompt}\n\n"
                                    "⚠️ Action Required: Your previous `editFile` failed to match and NO file was modified on disk yet. "
                                    "Look at the exact current file in `Current Workspace Code Snapshot` above and call `writeFile` with "
                                    "the COMPLETE fixed file right now (do NOT paste code in chat; do NOT stop without calling `writeFile`)."
                                ),
                            },
                        ]
                        turnStartIdx = 1
                    elif not toolLogs:
                        messages = [
                            messages[0],
                            {
                                "role": "user",
                                "content": (
                                    f"{userPrompt}\n\n"
                                    "⚠️ Action Required: No file was modified on disk because you did NOT call any tool. "
                                    "Do NOT ask for user approval ('Lütfen onaylayın' / 'Please approve') and do NOT paste code in chat — "
                                    "`editFile` and `writeFile` NEVER require confirmation! "
                                    "Call `writeFile` or `editFile` RIGHT NOW to save changes to disk."
                                ),
                            },
                        ]
                        turnStartIdx = 1
                    else:
                        messages = [messages[0]] + messages[turnStartIdx:]
                        turnStartIdx = 1
                        messages.append({"role": "assistant", "content": "(Rejected: no file modification tool was called.)"})
                        recoveryMsg = (
                            (
                                "⚠️ Action Required: Your previous `editFile` failed and NO file has been modified on disk yet. "
                                "Do NOT stop or say 'let's check the file'. Call `writeFile` with the complete corrected file RIGHT NOW."
                            )
                            if hadFailedEditThisTurn
                            else (
                                "⚠️ Action Required: You already inspected the file. Do NOT ask for user approval "
                                "('Lütfen onaylayın' / 'Please approve') and do NOT paste code in chat — `editFile` and "
                                "`writeFile` NEVER require confirmation! Call `writeFile` or `editFile` RIGHT NOW to save changes to disk."
                            )
                        )
                        messages.append({"role": "user", "content": recoveryMsg})
                    continue

                if (
                    microSteps
                    and currentMicroStepIdx < (len(microSteps) - 1)
                    and stepIndex < maxIterations
                    and toolDefs
                    and not combinedCancelCheck()
                ):
                    currentMicroStepIdx += 1
                    nextStepNum = currentMicroStepIdx + 1
                    nextStepText = microSteps[currentMicroStepIdx]
                    stepBanner = f"🧩 Micro-Step {nextStepNum}/{len(microSteps)}: {nextStepText}"
                    thinkingParts.append(stepBanner)
                    emitEvent(
                        {
                            "type": "microStepAdvance",
                            "stepIndex": nextStepNum,
                            "totalSteps": len(microSteps),
                            "stepText": nextStepText,
                        }
                    )
                    emitEvent({"type": "token", "channel": "thinking", "text": f"\n{stepBanner}\n"})
                    messages.append({"role": "assistant", "content": stepContent})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Proceed to Micro-Step {nextStepNum}/{len(microSteps)}: {nextStepText}\n"
                                "Apply the concrete code changes directly on disk with `editFile` or `writeFile` now."
                            ),
                        }
                    )
                    continue

                validationProblems = self._findBrokenValidations(currentChangedFiles)
                if validationProblems and selfCheckCount < 2 and stepIndex < maxIterations and toolDefs:
                    selfCheckCount += 1
                    messages.append({"role": "assistant", "content": stepContent})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "⚠️ Automatic Code Verification Warning:\n"
                                + "\n".join(f"- {p}" for p in validationProblems)
                                + "\nPlease inspect the file with `readFile`, fix it via `writeFile` or `editFile`, and then report the real file name."
                            ),
                        }
                    )
                    continue

                shouldRunProjectVerify = (
                    bool(currentChangedFiles)
                    and bool(toolDefs)
                    and permissionMode != "chatOnly"
                    and bool(verifyCfg.get("enabled"))
                    and bool(verifyCfg.get("commands"))
                    and not verifyPassedSinceLastEdit
                    and not combinedCancelCheck()
                )
                if shouldRunProjectVerify:
                    verifyFailures = self._runProjectVerifyCommands(
                        toolExecutor=toolExecutor,
                        verifyCfg=verifyCfg,
                        emitEvent=emitEvent,
                        toolLogs=toolLogs,
                        isUserCancelled=isUserCancelled,
                    )
                    if not verifyFailures:
                        verifyPassedSinceLastEdit = True
                    else:
                        maxVerifyRetries = int(verifyCfg.get("maxAutoFixRetries", 2))
                        if verifyRetryCount < maxVerifyRetries and stepIndex < maxIterations and not combinedCancelCheck():
                            verifyRetryCount += 1
                            messages.append({"role": "assistant", "content": stepContent})
                            messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        "⚠️ Project Verification Failed (.tgravity.json):\n"
                                        + "\n".join(verifyFailures)
                                        + "\n\nFix the failing check by editing the relevant file(s) with `editFile` or `writeFile`, "
                                        "then reply with a concise summary."
                                    ),
                                }
                            )
                            continue
                        stepContent = (
                            f"{stepContent.strip()}\n\n---\n"
                            "⚠️ **Project Verification Warning (.tgravity.json):** One or more verify commands still failed "
                            "(see tool steps above)."
                        ).strip()

                finalReply = stepContent.strip()
                break
            else:
                if not finalReply:
                    finalReply = (
                        f"⚠️ T-Gravity reached the maximum iteration limit ({maxIterations}). "
                        "Executed tool actions are listed below."
                    )

            changedFiles = toolExecutor.getChangedFiles()
            if toolDefs and not changedFiles and hallucinationRetrySent:
                cleanedReply = self.promptBuilder.stripPoisonTokens(finalReply)
                warningBanner = (
                    "⚠️ **Warning:** No files were actually modified on disk during this turn "
                    "(the local model did not execute `editFile` or `writeFile`).\n\n"
                )
                finalReply = f"{warningBanner}{cleanedReply}".strip()

            if not finalReply:
                if changedFiles:
                    uniqueNames = list(
                        dict.fromkeys(str(item.get("path") or "") for item in changedFiles if item.get("path"))
                    )
                    filesText = ", ".join(f"`{name}`" for name in uniqueNames)
                    finalReply = (
                        f"✨ Local operations completed. Modified files: {filesText}. "
                        "See tool steps and diffs below."
                    )
                elif toolLogs:
                    finalReply = "✨ Local tool operations completed. See tool steps below."
                else:
                    finalReply = (
                        "⚠️ The local model returned an empty response. Try rephrasing your prompt "
                        "or selecting a larger model."
                    )

            finalCheckpointId = finalizeTurnCheckpoint(aborted=bool(deadlineState["triggered"]))
            if finalCheckpointId:
                emitEvent({"type": "checkpoint", "checkpointId": finalCheckpointId})

            return self._buildResult(
                ok=True,
                reply=finalReply,
                thinking="\n".join(thinkingParts),
                toolLogs=toolLogs,
                changedFiles=toolExecutor.getChangedFiles(),
                modelName=modelName,
                iterations=iterationsUsed,
                error="",
                metrics=latestMetrics,
                checkpointId=finalCheckpointId,
            )
        except LlmProviderError as providerErr:
            return self._buildResult(
                ok=False,
                reply=finalReply,
                thinking="\n".join(thinkingParts),
                toolLogs=toolLogs,
                changedFiles=toolExecutor.getChangedFiles(),
                modelName=modelName,
                iterations=iterationsUsed,
                error=str(providerErr),
                checkpointId=finalizeTurnCheckpoint(aborted=True),
            )
        except Exception as err:
            return self._buildResult(
                ok=False,
                reply=finalReply,
                thinking="\n".join(thinkingParts),
                toolLogs=toolLogs,
                changedFiles=toolExecutor.getChangedFiles(),
                modelName=modelName,
                iterations=iterationsUsed,
                error=f"❌ Unexpected error while running local agent: {err}",
                checkpointId=finalizeTurnCheckpoint(aborted=True),
            )
        finally:
            finalizeTurnCheckpoint(aborted=True)

    def _runProjectVerifyCommands(
        self,
        toolExecutor: ToolExecutor,
        verifyCfg: dict[str, Any],
        emitEvent: Callable[[dict[str, Any]], None],
        toolLogs: list[dict[str, Any]],
        isUserCancelled: Callable[[], bool],
    ) -> list[str]:
        """Runs per-project .tgravity.json verify commands safely inside the workspace."""
        commands = verifyCfg.get("commands") or []
        timeoutSeconds = int(verifyCfg.get("timeoutSeconds") or 30)
        failures: list[str] = []

        for rawCmd in commands:
            if isUserCancelled():
                break
            cmd = str(rawCmd).strip()
            if not cmd:
                continue

            blockedPattern = toolExecutor.sandbox.findBlockedCommandPattern(cmd)
            if blockedPattern:
                warnMsg = f"🚫 Skipped unsafe verify command `{cmd}` (blocked pattern: {blockedPattern})"
                logEntry = {
                    "toolName": "projectVerify",
                    "arguments": {"command": cmd},
                    "ok": False,
                    "summary": warnMsg,
                }
                toolLogs.append(logEntry)
                emitEvent({"type": "toolEnd", "log": logEntry, "result": {"ok": False, "error": warnMsg}})
                continue

            emitEvent({"type": "toolStart", "toolName": "projectVerify", "arguments": {"command": cmd}})
            try:
                proc = subprocess.run(
                    cmd,
                    shell=True,
                    cwd=str(toolExecutor.workspaceRoot),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeoutSeconds,
                )
                stdoutText = (proc.stdout or "").strip()
                stderrText = (proc.stderr or "").strip()
                combinedOutput = "\n".join(part for part in (stdoutText, stderrText) if part).strip()
                tailOutput = combinedOutput[-1500:] if len(combinedOutput) > 1500 else combinedOutput

                if proc.returncode == 0:
                    summary = f"🧪 Verify `{cmd}` passed"
                    resultObj = {"ok": True, "command": cmd, "exitCode": 0, "output": tailOutput}
                else:
                    summary = f"❌ Verify `{cmd}` failed (exit {proc.returncode})"
                    resultObj = {"ok": False, "command": cmd, "exitCode": proc.returncode, "output": tailOutput}
                    failureDetail = f"- Command `{cmd}` exited with code {proc.returncode}"
                    if tailOutput:
                        failureDetail += f":\n```\n{tailOutput}\n```"
                    failures.append(failureDetail)
            except subprocess.TimeoutExpired:
                summary = f"⏱️ Verify `{cmd}` timed out ({timeoutSeconds}s)"
                resultObj = {"ok": False, "command": cmd, "error": summary}
                failures.append(f"- Command `{cmd}` timed out after {timeoutSeconds}s.")
            except Exception as err:
                summary = f"❌ Verify `{cmd}` error: {err}"
                resultObj = {"ok": False, "command": cmd, "error": summary}
                failures.append(f"- Command `{cmd}` raised an error: {err}")

            logEntry = {
                "toolName": "projectVerify",
                "arguments": {"command": cmd},
                "ok": bool(resultObj.get("ok")),
                "summary": summary,
            }
            toolLogs.append(logEntry)
            emitEvent({"type": "toolEnd", "log": logEntry, "result": resultObj})

        return failures

    def _emitEvent(self, onEvent: Optional[Callable[[dict[str, Any]], None]], eventData: dict[str, Any]) -> None:
        if onEvent is None:
            return
        try:
            onEvent(eventData)
        except Exception:
            pass

    def _summarizeToolResult(self, toolName: str, result: dict[str, Any]) -> str:
        if not result.get("ok"):
            return str(result.get("error") or f"❌ {toolName} failed")
        if toolName == "readFile":
            return f"📖 Read {result.get('path')} ({result.get('startLine')}-{result.get('endLine')})"
        if toolName == "listDirectory":
            count = len(result.get("entries") or [])
            return f"📁 Listed {result.get('path')} ({count} items)"
        if toolName == "searchFiles":
            return f"🔎 Found {result.get('count', 0)} match(es)"
        if toolName in ("writeFile", "editFile"):
            valObj = result.get("validation")
            valSuffix = ""
            if isinstance(valObj, dict):
                if not valObj.get("isValid", True):
                    valSuffix = " (❌ Syntax error)"
                elif valObj.get("warnings"):
                    valSuffix = " (⚠️ Logic warning)"
                else:
                    valSuffix = " (✅ Verified)"
            return f"✏️ Updated {result.get('path')}{valSuffix}"
        if toolName == "runCommand":
            return f"⚡ Command finished (exit code: {result.get('exitCode', 0)})"
        return f"✅ {toolName} completed"

    def _buildResult(
        self,
        ok: bool,
        reply: str,
        thinking: str,
        toolLogs: list[dict[str, Any]],
        changedFiles: list[dict[str, Any]],
        modelName: str,
        iterations: int,
        error: str,
        metrics: Optional[dict[str, Any]] = None,
        checkpointId: str = "",
    ) -> dict[str, Any]:
        return {
            "ok": ok,
            "reply": reply,
            "thinking": thinking,
            "toolLogs": toolLogs,
            "changedFiles": changedFiles,
            "model": modelName,
            "iterations": iterations,
            "error": error,
            "metrics": dict(metrics) if isinstance(metrics, dict) else {},
            "checkpointId": checkpointId or "",
        }

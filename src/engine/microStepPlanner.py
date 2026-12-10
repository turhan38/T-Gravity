# Micro-Step Thinking Loop planner (model-size gating + Phase-1 step decomposition)
import re
import time
from typing import Any, Callable, Optional

from src.configManager import DEFAULT_MICRO_STEP_MODE
from src.engine.promptBuilder import PromptBuilder
from src.engine.thinkingController import ThinkingController
from src.providers.base import BaseLlmProvider

MICRO_STEP_AUTO_MAX_PARAMS_B = 9.0
MAX_MICRO_STEPS = 3
MICRO_STEP_PLAN_MAX_THINKING_CHARS = 800
MICRO_STEP_PLAN_MAX_THINKING_SECONDS = 25
MODEL_PARAM_BILLIONS_PATTERN = re.compile(r"(?:^|[:\-_])(\d+(?:\.\d+)?)\s*b(?:\b|[-_])", re.IGNORECASE)
COMPACT_MODEL_SIZE_HINTS = ("mini", "nano", "tiny", "small", "lite")
MICRO_STEP_LIST_ITEM_PATTERN = re.compile(r"^\s*(?:step\s*)?(\d+)\s*[.):\-]\s*(.+)$", re.IGNORECASE)
MICRO_STEP_BULLET_PATTERN = re.compile(r"^\s*[-*•]\s+(.+)$")

MULTI_STEP_STRONG_DESIGN_KEYWORDS = (
    "geliştir",
    "gelistir",
    "modern",
    "tasarla",
    "arayüz",
    "arayuz",
    "refactor",
    "redesign",
    "rebuild",
    "implement",
    "feature",
    "özellik",
    "ozellik",
)

MULTI_STEP_PROMPT_SIGNALS = (
    "geliştir",
    "gelistir",
    "modern",
    "tasarla",
    "arayüz",
    "arayuz",
    "refactor",
    "redesign",
    "implement",
    "feature",
    "özellik",
    "ozellik",
    "ekle",
    "add ",
    "koyu",
    "theme",
    "tema",
    "klavye",
    "keyboard",
    "geçmiş",
    "gecmis",
    "history",
    "hata",
    "error",
    "güvenli",
    "guvenli",
    "safe",
    " and ",
    " ve ",
)


def estimateModelParamBillions(modelName: str) -> Optional[float]:
    """Extracts the approximate parameter count in billions (e.g. 4.0, 7.0, 14.0) from an Ollama model tag."""
    cleanName = (modelName or "").strip()
    if not cleanName:
        return None
    matches = MODEL_PARAM_BILLIONS_PATTERN.findall(cleanName)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def resolveMicroStepActive(modelName: str, microStepMode: str = DEFAULT_MICRO_STEP_MODE) -> tuple[bool, str]:
    """Resolves whether Micro-Step Thinking Loop is active for the given model and mode ('auto'|'on'|'off')."""
    normalizedMode = (microStepMode or DEFAULT_MICRO_STEP_MODE).strip().lower()
    if normalizedMode == "on":
        return (True, "forced ON")
    if normalizedMode == "off":
        return (False, "disabled")

    paramB = estimateModelParamBillions(modelName)
    if paramB is not None:
        if paramB <= MICRO_STEP_AUTO_MAX_PARAMS_B:
            return (True, f"auto ON ({paramB:g}B ≤ {MICRO_STEP_AUTO_MAX_PARAMS_B:g}B)")
        return (False, f"auto OFF ({paramB:g}B > {MICRO_STEP_AUTO_MAX_PARAMS_B:g}B)")

    lowerName = (modelName or "").lower()
    if any(hint in lowerName for hint in COMPACT_MODEL_SIZE_HINTS):
        return (True, "auto ON (compact model)")
    return (False, "auto OFF (large/unspecified model)")


class MicroStepPlanner:
    """Decomposes complex coding requests into 2-3 focused micro-steps for compact local models."""

    def __init__(self, promptBuilder: PromptBuilder, thinkingController: ThinkingController) -> None:
        self.promptBuilder = promptBuilder
        self.thinkingController = thinkingController

    def isComplexMultiStepPrompt(self, userPrompt: str) -> bool:
        """Checks whether a coding prompt requests multiple features, UI work, or refactoring suited for micro-steps."""
        instructionText = self.promptBuilder.extractUserInstructionText(userPrompt)
        if not instructionText:
            return False

        matchedSignals = sum(1 for signal in MULTI_STEP_PROMPT_SIGNALS if signal in instructionText)
        if matchedSignals >= 2:
            return True

        if len(instructionText) >= 35 and any(kw in instructionText for kw in MULTI_STEP_STRONG_DESIGN_KEYWORDS):
            return True

        if len(instructionText) >= 90 and ("," in instructionText or "\n" in (userPrompt or "").strip()):
            return True

        return False

    def parseMicroStepPlan(self, rawPlanText: str, maxSteps: int = MAX_MICRO_STEPS) -> list[str]:
        """Extracts 2..maxSteps concise numbered micro-steps from a Phase-1 planning response."""
        if not rawPlanText:
            return []

        steps: list[str] = []
        for rawLine in rawPlanText.splitlines():
            cleanLine = rawLine.strip()
            if not cleanLine or cleanLine.startswith("```"):
                continue
            match = MICRO_STEP_LIST_ITEM_PATTERN.match(cleanLine)
            if not match:
                continue
            stepBody = re.sub(r"\*\*(.*?)\*\*", r"\1", match.group(2)).strip()
            if len(stepBody) >= 8:
                steps.append(stepBody)
                if len(steps) >= maxSteps:
                    break

        if len(steps) < 2:
            bulletSteps: list[str] = []
            for rawLine in rawPlanText.splitlines():
                match = MICRO_STEP_BULLET_PATTERN.match(rawLine.strip())
                if not match:
                    continue
                stepBody = re.sub(r"\*\*(.*?)\*\*", r"\1", match.group(1)).strip()
                if len(stepBody) >= 8:
                    bulletSteps.append(stepBody)
                    if len(bulletSteps) >= maxSteps:
                        break
            if len(bulletSteps) >= 2:
                steps = bulletSteps

        return steps[:maxSteps]

    def generateMicroStepPlan(
        self,
        provider: BaseLlmProvider,
        modelName: str,
        systemMessage: dict[str, Any],
        userPrompt: str,
        enableThinking: bool,
        temperature: float,
        contextLength: int,
        maxThinkingChars: int,
        maxThinkingSeconds: int,
        useStream: bool,
        emitEvent: Callable[[dict[str, Any]], None],
        combinedCancelCheck: Callable[[], bool],
    ) -> tuple[list[str], str]:
        """Runs a lightweight Phase-1 planning pass using ONLY the current disk snapshot + the NEW user request."""
        planMessages = [
            systemMessage,
            {
                "role": "user",
                "content": (
                    f"NEW User Request:\n{userPrompt}\n\n"
                    f"Create a short, concrete 2 to {MAX_MICRO_STEPS} step implementation plan for ONLY this new request.\n"
                    "Rules:\n"
                    "- The files currently on disk ALREADY contain all earlier edits; do NOT re-check or redo previous tasks.\n"
                    "- Output ONLY a numbered list (`1.`, `2.`, `3.`) of small, focused coding micro-steps.\n"
                    "- Keep internal thinking ultra-brief (3-4 short bullet notes max) and emit the list immediately.\n"
                    "- Every step MUST be a concrete code modification (e.g., HTML structure, CSS styling, or JS/Python logic) — NEVER waste a step on 'Inspect/Read file' or 'Add placeholder only'.\n"
                    "- Preserve existing code architecture and features on disk.\n"
                    "- For small files (<= 180 lines), prefer `writeFile` with the complete updated file; for large files use targeted `editFile` (and for math/expression parsers use `ast.parse` AST visitor, never `ast.literal_eval`).\n"
                    "- Do NOT output code blocks and do NOT call any tools yet."
                ),
            },
        ]

        planThinkingCapChars = min(maxThinkingChars, MICRO_STEP_PLAN_MAX_THINKING_CHARS)
        planThinkingCapSeconds = min(maxThinkingSeconds, MICRO_STEP_PLAN_MAX_THINKING_SECONDS)
        planOptions = self.thinkingController.buildStepOllamaOptions(
            temperature,
            contextLength,
            stepThinkingEnabled=enableThinking,
        )
        capturedPlanThinkingParts: list[str] = []

        if useStream:
            planState: dict[str, Any] = {
                "thinkingBuffer": [],
                "thinkingChars": 0,
                "hasContent": False,
                "thinkingStartMono": None,
                "cappedReason": "",
                "lastLoopCheckChars": 0,
            }

            def planOnToken(channel: str, delta: str) -> None:
                if channel == "thinking":
                    emitEvent({"type": "token", "channel": "thinking", "text": delta})
                    if not enableThinking:
                        return
                    if planState["thinkingStartMono"] is None:
                        planState["thinkingStartMono"] = time.monotonic()
                    planState["thinkingBuffer"].append(delta)
                    planState["thinkingChars"] += len(delta)
                    if not planState["hasContent"] and not planState["cappedReason"]:
                        if planThinkingCapChars > 0 and planState["thinkingChars"] >= planThinkingCapChars:
                            planState["cappedReason"] = "charBudget"
                        elif (
                            planThinkingCapSeconds > 0
                            and (time.monotonic() - float(planState["thinkingStartMono"])) >= planThinkingCapSeconds
                        ):
                            planState["cappedReason"] = "timeBudget"
                        elif (
                            planState["thinkingChars"] >= 500
                            and (planState["thinkingChars"] - planState["lastLoopCheckChars"]) >= 150
                        ):
                            planState["lastLoopCheckChars"] = planState["thinkingChars"]
                            if self.thinkingController.detectThinkingLoop("".join(planState["thinkingBuffer"])):
                                planState["cappedReason"] = "loopDetected"
                elif channel == "content" and delta.strip():
                    planState["hasContent"] = True

            def planCancelCheck() -> bool:
                if combinedCancelCheck():
                    return True
                return bool(planState["cappedReason"]) and not planState["hasContent"]

            planResponse = provider.chatStream(
                modelName=modelName,
                messages=planMessages,
                tools=None,
                enableThinking=enableThinking,
                onToken=planOnToken,
                isCancelled=planCancelCheck,
                options=planOptions,
            )

            rawPlanThinking = str(planResponse.get("thinking") or "").strip()
            if rawPlanThinking:
                capturedPlanThinkingParts.append(rawPlanThinking)

            if planState["cappedReason"] and not planState["hasContent"] and not combinedCancelCheck():
                extractMessages = list(planMessages) + [
                    {"role": "assistant", "content": f"(Plan notes:\n{rawPlanThinking[-800:]})"},
                    {
                        "role": "user",
                        "content": (
                            f"Output ONLY the final numbered 2 to {MAX_MICRO_STEPS} step plan now "
                            "(`1.`, `2.`, `3.`) with no extra commentary."
                        ),
                    },
                ]
                planResponse = provider.chatStream(
                    modelName=modelName,
                    messages=extractMessages,
                    tools=None,
                    enableThinking=False,
                    options=self.thinkingController.buildStepOllamaOptions(
                        temperature,
                        contextLength,
                        stepThinkingEnabled=False,
                    ),
                    isCancelled=combinedCancelCheck,
                )
        else:
            planResponse = provider.chatOnce(
                modelName=modelName,
                messages=planMessages,
                tools=None,
                enableThinking=enableThinking,
                options=planOptions,
            )
            rawPlanThinking = str(planResponse.get("thinking") or "").strip()
            if rawPlanThinking:
                capturedPlanThinkingParts.append(rawPlanThinking)

        planText = str(planResponse.get("content") or "").strip()
        steps = self.parseMicroStepPlan(planText, maxSteps=MAX_MICRO_STEPS)
        return (steps, "\n".join(capturedPlanThinkingParts))

# Adaptive sampling, thinking-loop detection, and two-phase Think -> Act controller
import re
import time
from typing import Any, Callable, Optional

from src.providers.base import BaseLlmProvider

MIN_THINKING_TEMPERATURE = 0.55
THINKING_TOP_P = 0.95
THINKING_REPEAT_PENALTY = 1.08
CODING_TOP_P = 0.9


class ThinkingController:
    """Controls adaptive sampling, detects circular reasoning loops, and enforces Think -> Act caps."""

    def buildStepOllamaOptions(
        self,
        baseTemperature: float,
        contextLength: int,
        stepThinkingEnabled: bool,
    ) -> dict[str, Any]:
        """Selects adaptive sampling parameters: higher temp for thinking (prevents loops), low temp for coding."""
        if stepThinkingEnabled:
            return {
                "num_ctx": contextLength,
                "temperature": max(baseTemperature, MIN_THINKING_TEMPERATURE),
                "top_p": THINKING_TOP_P,
                "repeat_penalty": THINKING_REPEAT_PENALTY,
            }
        return {
            "num_ctx": contextLength,
            "temperature": baseTemperature,
            "top_p": CODING_TOP_P,
        }

    def detectThinkingLoop(self, thinkingText: str) -> bool:
        """Detects repetitive circular reasoning sentences or paragraphs inside model thinking streams."""
        if not thinkingText or len(thinkingText) < 600:
            return False

        seenSentences: set[str] = set()
        for rawSeg in re.split(r"[.!?\n]+", thinkingText):
            normalized = " ".join(rawSeg.lower().split())
            if len(normalized) < 45:
                continue
            if normalized in seenSentences:
                return True
            seenSentences.add(normalized)

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", thinkingText) if len(p.strip()) >= 80]
        if len(paragraphs) >= 2:
            latestWords = set(re.findall(r"[a-zA-Z0-9_ğüşıöçĞÜŞİÖÇ]{4,}", paragraphs[-1].lower()))
            if len(latestWords) >= 8:
                for prevPara in paragraphs[:-1]:
                    prevWords = set(re.findall(r"[a-zA-Z0-9_ğüşıöçĞÜŞİÖÇ]{4,}", prevPara.lower()))
                    if len(prevWords) < 8:
                        continue
                    unionSize = len(latestWords | prevWords)
                    if unionSize > 0 and (len(latestWords & prevWords) / unionSize) >= 0.72:
                        return True

        return False

    def buildActionPhaseMessages(
        self,
        baseMessages: list[dict[str, Any]],
        capturedThinking: str,
    ) -> list[dict[str, Any]]:
        """Builds a compact handoff prompt converting capped Phase-1 reasoning into immediate Phase-2 tool action."""
        trimmedThinking = (capturedThinking or "").strip()[-1200:]
        return list(baseMessages) + [
            {
                "role": "assistant",
                "content": f"(Completed analysis:\n{trimmedThinking})",
            },
            {
                "role": "user",
                "content": (
                    "⚡ Analysis complete. Execute the plan immediately WITHOUT extra reasoning: "
                    "for small files (<= 180 lines) call `writeFile` with the COMPLETE valid updated file; "
                    "for large files or tiny 1-2 line fixes use `editFile`. Apply the change to disk right now."
                ),
            },
        ]

    def executeStreamingStep(
        self,
        provider: BaseLlmProvider,
        modelName: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
        stepThinkingEnabled: bool,
        temperature: float,
        contextLength: int,
        stepMaxThinkingChars: int,
        stepMaxThinkingSeconds: int,
        emitEvent: Callable[[dict[str, Any]], None],
        combinedCancelCheck: Callable[[], bool],
        isUserCancelled: Callable[[], bool],
        isDeadlineTriggered: Callable[[], bool],
        thinkingParts: list[str],
    ) -> dict[str, Any]:
        """Streams one LLM step with thinking budget/loop caps and automatic Phase-2 action handoff."""
        stepOptions = self.buildStepOllamaOptions(temperature, contextLength, stepThinkingEnabled)
        stepState: dict[str, Any] = {
            "thinkingBuffer": [],
            "thinkingChars": 0,
            "hasContent": False,
            "thinkingStartMono": None,
            "cappedReason": "",
            "lastLoopCheckChars": 0,
        }

        def stepOnToken(channel: str, delta: str) -> None:
            emitEvent({"type": "token", "channel": channel, "text": delta})
            if not stepThinkingEnabled:
                return
            if channel == "thinking":
                if stepState["thinkingStartMono"] is None:
                    stepState["thinkingStartMono"] = time.monotonic()
                stepState["thinkingBuffer"].append(delta)
                stepState["thinkingChars"] += len(delta)
                if not stepState["hasContent"] and not stepState["cappedReason"]:
                    if stepMaxThinkingChars > 0 and stepState["thinkingChars"] >= stepMaxThinkingChars:
                        stepState["cappedReason"] = "charBudget"
                    elif (
                        stepMaxThinkingSeconds > 0
                        and (time.monotonic() - float(stepState["thinkingStartMono"])) >= stepMaxThinkingSeconds
                    ):
                        stepState["cappedReason"] = "timeBudget"
                    elif (
                        stepState["thinkingChars"] >= 600
                        and (stepState["thinkingChars"] - stepState["lastLoopCheckChars"]) >= 150
                    ):
                        stepState["lastLoopCheckChars"] = stepState["thinkingChars"]
                        if self.detectThinkingLoop("".join(stepState["thinkingBuffer"])):
                            stepState["cappedReason"] = "loopDetected"
            elif channel == "content" and delta.strip():
                stepState["hasContent"] = True

        def stepCancelCheck() -> bool:
            if combinedCancelCheck():
                return True
            return bool(stepState["cappedReason"]) and not stepState["hasContent"]

        modelResponse = provider.chatStream(
            modelName=modelName,
            messages=messages,
            tools=tools or None,
            enableThinking=stepThinkingEnabled,
            onToken=stepOnToken,
            isCancelled=stepCancelCheck,
            options=stepOptions,
        )

        # Two-phase handoff: if thinking hit budget or looped before any content/tool, run Phase 2 directly
        if (
            stepState["cappedReason"]
            and not stepState["hasContent"]
            and not isDeadlineTriggered()
            and not isUserCancelled()
        ):
            capturedThinking = str(modelResponse.get("thinking") or "").strip()
            capBanner = (
                f"⚡ [Thinking cap ({stepState['cappedReason']}) reached "
                "— executing action phase directly...]"
            )
            if capturedThinking:
                thinkingParts.append(capturedThinking)
            thinkingParts.append(capBanner)
            emitEvent({"type": "token", "channel": "thinking", "text": f"\n\n{capBanner}\n"})
            actionMessages = self.buildActionPhaseMessages(messages, capturedThinking)
            actionOptions = self.buildStepOllamaOptions(
                temperature,
                contextLength,
                stepThinkingEnabled=False,
            )
            modelResponse = provider.chatStream(
                modelName=modelName,
                messages=actionMessages,
                tools=tools or None,
                enableThinking=False,
                onToken=lambda channel, delta: emitEvent({"type": "token", "channel": channel, "text": delta}),
                isCancelled=combinedCancelCheck,
                options=actionOptions,
            )

        return modelResponse

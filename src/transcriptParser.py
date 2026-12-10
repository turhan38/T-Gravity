# Antigravity transcript.jsonl conversation history parser
import json
import re
from pathlib import Path
from typing import Any

# Hidden markers used to isolate clean local AI prose from Antigravity hook wrappers
LOCAL_REPLY_MARKER = "<!-- t-gravity-reply -->"
LOCAL_REPLY_START = "<!-- t-gravity-reply-start -->"
LOCAL_REPLY_END = "<!-- t-gravity-reply-end -->"
LEGACY_REPLY_MARKER = "<!-- local-ai-ollama-reply -->"

CONTROL_COMMAND_PREFIXES = (
    "!local on",
    "!local off",
    "!local status",
    "!local models",
    "!local model",
    "!local mode",
    "!local route",
    "!local think",
    "!local help",
)

USER_REQUEST_PATTERN = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
METADATA_BLOCK_PATTERN = re.compile(r"<ADDITIONAL_METADATA>.*?</ADDITIONAL_METADATA>", re.DOTALL)
SETTINGS_BLOCK_PATTERN = re.compile(r"<USER_SETTINGS_CHANGE>.*?</USER_SETTINGS_CHANGE>", re.DOTALL)

POISON_PREFIX_PATTERNS = (
    re.compile(r"The following is a <SYSTEM_MESSAGE>.*?<SYSTEM_MESSAGE>", re.DOTALL),
    re.compile(r"The following system message was injected by a PreInvocation hook:[^\n]*", re.IGNORECASE),
    re.compile(r"🤖\s*\*\*(?:T-Gravity Local Response|Yerel AI Yanıtı)[^\n]*"),
    re.compile(r"</?SYSTEM_MESSAGE>", re.IGNORECASE),
    re.compile(r"(?:Lütfen onaylayın\.?|Please approve\.?)", re.IGNORECASE),
)

LEGACY_FOOTER_MARKERS = (
    "\n---",
    "\n**🛠️",
    "\n**📝",
    "\n🛠️ Local Tools Used:",
    "\n🛠️ Kullanılan Yerel Araçlar:",
    "\n📝 Modified Files:",
    "\n📝 Değiştirilen Dosyalar:",
    "</SYSTEM_MESSAGE>",
)

LOW_VALUE_ASSISTANT_PREFIXES = (
    "⚠️ The local model returned an empty response",
    "⚠️ Model boş bir yanıt döndürdü",
    "❌ **T-Gravity Hook Error:**",
    "⚠️ **Warning:** No files were actually modified on disk",
    "Üzgünüm, `safeEdit` modunda",
    "Sorry, in `safeEdit` mode",
)


class TranscriptParser:
    """Reads Antigravity transcript.jsonl files and converts history into Ollama chat messages."""

    def extractCleanUserText(self, rawContent: str) -> str:
        """Strips Antigravity XML wrappers and routing prefixes to extract the user prompt."""
        if not rawContent:
            return ""

        match = USER_REQUEST_PATTERN.search(rawContent)
        if match:
            cleanedText = match.group(1)
        else:
            cleanedText = METADATA_BLOCK_PATTERN.sub("", rawContent)
            cleanedText = SETTINGS_BLOCK_PATTERN.sub("", cleanedText)

        cleanedText = cleanedText.strip()
        if not cleanedText:
            return ""

        lowerText = cleanedText.lower()
        for controlPrefix in CONTROL_COMMAND_PREFIXES:
            if lowerText == controlPrefix or lowerText.startswith(controlPrefix + " "):
                return ""

        if lowerText.startswith("!local "):
            cleanedText = cleanedText[7:].strip()
        elif lowerText == "!local":
            return ""
        elif lowerText.startswith("!cloud "):
            cleanedText = cleanedText[7:].strip()
        elif lowerText == "!cloud":
            return ""

        return cleanedText

    def _sanitizePoisonedWrappers(self, text: str) -> str:
        """Removes echoed hook headers and <SYSTEM_MESSAGE> wrappers so models cannot imitate them."""
        cleaned = text
        for pattern in POISON_PREFIX_PATTERNS:
            cleaned = pattern.sub("", cleaned)
        cleaned = cleaned.replace(LOCAL_REPLY_MARKER, "").replace(LEGACY_REPLY_MARKER, "")
        cleaned = cleaned.replace(LOCAL_REPLY_START, "").replace(LOCAL_REPLY_END, "")
        return cleaned.strip()

    def _extractCleanProseFromText(self, rawText: str) -> str:
        """Extracts only the assistant prose from a recorded hook SYSTEM_MESSAGE payload."""
        if LOCAL_REPLY_START in rawText and LOCAL_REPLY_END in rawText:
            startIdx = rawText.find(LOCAL_REPLY_START) + len(LOCAL_REPLY_START)
            endIdx = rawText.find(LOCAL_REPLY_END, startIdx)
            if endIdx > startIdx:
                return self._sanitizePoisonedWrappers(rawText[startIdx:endIdx])

        markerUsed = ""
        if LOCAL_REPLY_MARKER in rawText:
            markerUsed = LOCAL_REPLY_MARKER
        elif LEGACY_REPLY_MARKER in rawText:
            markerUsed = LEGACY_REPLY_MARKER
        else:
            return ""

        # Take text strictly after the last marker and strip trailing tool/diff sections
        afterMarker = rawText[rawText.rfind(markerUsed) + len(markerUsed) :]
        cleaned = self._sanitizePoisonedWrappers(afterMarker)

        cutIndices = [cleaned.find(sep) for sep in LEGACY_FOOTER_MARKERS if sep in cleaned]
        if cutIndices:
            cleaned = cleaned[: min(cutIndices)]

        return cleaned.strip()

    def _extractLocalSystemReply(self, record: dict[str, Any]) -> str:
        """Extracts a prior local AI response recorded inside a SYSTEM_MESSAGE step."""
        candidateTexts: list[str] = []

        rawContent = record.get("content")
        if isinstance(rawContent, str) and rawContent:
            candidateTexts.append(rawContent)

        metadataObj = record.get("metadata")
        if isinstance(metadataObj, dict):
            userMarkdown = metadataObj.get("user_markdown")
            if isinstance(userMarkdown, str) and userMarkdown:
                candidateTexts.append(userMarkdown)

        systemMsgObj = record.get("systemMessage")
        if isinstance(systemMsgObj, dict):
            nestedMeta = systemMsgObj.get("metadata")
            if isinstance(nestedMeta, dict) and isinstance(nestedMeta.get("user_markdown"), str):
                candidateTexts.append(nestedMeta["user_markdown"])
            if isinstance(systemMsgObj.get("systemMessage"), str):
                candidateTexts.append(systemMsgObj["systemMessage"])

        for textItem in candidateTexts:
            extracted = self._extractCleanProseFromText(textItem)
            if extracted:
                return extracted
        return ""

    def _isLowValueAssistantReply(self, text: str) -> bool:
        """Filters out empty-response warnings or error banners from conversation history."""
        cleanText = (text or "").strip()
        if not cleanText:
            return True
        return any(cleanText.startswith(prefix) for prefix in LOW_VALUE_ASSISTANT_PREFIXES)

    def _normalizeHistoryMessages(
        self,
        rawMessages: list[dict[str, str]],
        maxMessages: int,
    ) -> list[dict[str, str]]:
        """Collapses consecutive assistant turns, trims to maxMessages, and drops leading assistant messages."""
        normalized: list[dict[str, str]] = []
        for msg in rawMessages:
            role = msg.get("role", "")
            if role == "assistant" and normalized and normalized[-1].get("role") == "assistant":
                # Keep only the latest assistant reply for consecutive assistant records
                normalized[-1] = msg
            else:
                normalized.append(msg)

        if maxMessages > 0 and len(normalized) > maxMessages:
            normalized = normalized[-maxMessages:]

        if any(m.get("role") == "user" for m in normalized):
            while normalized and normalized[0].get("role") == "assistant":
                normalized.pop(0)

        return normalized

    def _truncateText(self, text: str, maxChars: int) -> str:
        """Prevents an individual history message from exceeding maxChars."""
        if maxChars <= 0 or len(text) <= maxChars:
            return text
        suffix = "\n...[truncated]"
        keepLength = max(1, maxChars - len(suffix))
        return text[:keepLength] + suffix

    def parseTranscript(
        self,
        transcriptPath: str,
        maxMessages: int = 20,
        maxCharsPerMessage: int = 6000,
    ) -> list[dict[str, str]]:
        """Parses transcript.jsonl and returns recent messages in chronological order."""
        if not transcriptPath:
            return []

        pathObj = Path(transcriptPath)
        if not pathObj.exists() or not pathObj.is_file():
            return []

        parsedMessages: list[dict[str, str]] = []
        try:
            with pathObj.open("r", encoding="utf-8", errors="replace") as handle:
                for rawLine in handle:
                    lineText = rawLine.strip()
                    if not lineText:
                        continue
                    try:
                        record = json.loads(lineText)
                    except json.JSONDecodeError:
                        # Safely skip malformed or partial JSON lines
                        continue

                    if not isinstance(record, dict):
                        continue

                    stepType = str(record.get("type") or "").strip()
                    if stepType == "USER_INPUT":
                        cleanUserText = self.extractCleanUserText(str(record.get("content") or ""))
                        if cleanUserText:
                            parsedMessages.append(
                                {
                                    "role": "user",
                                    "content": self._truncateText(cleanUserText, maxCharsPerMessage),
                                }
                            )
                    elif stepType == "PLANNER_RESPONSE":
                        assistantText = str(record.get("content") or "").strip()
                        if assistantText:
                            parsedMessages.append(
                                {
                                    "role": "assistant",
                                    "content": self._truncateText(assistantText, maxCharsPerMessage),
                                }
                            )
                    elif stepType == "SYSTEM_MESSAGE":
                        localReply = self._extractLocalSystemReply(record)
                        if localReply and not self._isLowValueAssistantReply(localReply):
                            parsedMessages.append(
                                {
                                    "role": "assistant",
                                    "content": self._truncateText(localReply, maxCharsPerMessage),
                                }
                            )
        except Exception:
            return []

        return self._normalizeHistoryMessages(parsedMessages, maxMessages)

    def getLatestUnansweredUserInput(self, transcriptPath: str) -> str:
        """Returns the raw prompt text (preserving !local/!cloud) if the latest conversation step is an unanswered USER_INPUT."""
        if not transcriptPath:
            return ""
        pathObj = Path(transcriptPath)
        if not pathObj.exists() or not pathObj.is_file():
            return ""

        lastTurnType = ""
        lastUserRaw = ""
        try:
            with pathObj.open("r", encoding="utf-8", errors="replace") as handle:
                for rawLine in handle:
                    lineText = rawLine.strip()
                    if not lineText:
                        continue
                    try:
                        record = json.loads(lineText)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(record, dict):
                        continue
                    stepType = str(record.get("type") or "").strip()
                    if stepType == "USER_INPUT":
                        rawContent = str(record.get("content") or "")
                        match = USER_REQUEST_PATTERN.search(rawContent)
                        extracted = match.group(1) if match else SETTINGS_BLOCK_PATTERN.sub(
                            "", METADATA_BLOCK_PATTERN.sub("", rawContent)
                        )
                        extracted = extracted.strip()
                        if extracted:
                            lastTurnType = "USER_INPUT"
                            lastUserRaw = extracted
                    elif stepType in ("PLANNER_RESPONSE", "SYSTEM_MESSAGE"):
                        lastTurnType = stepType
        except Exception:
            return ""

        return lastUserRaw if lastTurnType == "USER_INPUT" else ""

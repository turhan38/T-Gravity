# Ollama HTTP API client module
import json
import re
import threading
from typing import Any, Callable, Optional

import httpx

from src.configManager import (
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_OLLAMA_URL,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT_SECONDS,
)
from src.providers.base import BaseLlmProvider, LlmProviderError

HEALTH_CHECK_TIMEOUT_SECONDS = 5
MODEL_SHOW_TIMEOUT_SECONDS = 2
MODEL_PULL_TIMEOUT_SECONDS = 900
DEFAULT_TOP_P = 0.9
DEFAULT_REPEAT_PENALTY = 1.05
TOOL_CALL_TAG_PATTERN = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
EMPTY_JSON_FENCE_PATTERN = re.compile(r"```(?:json)?\s*```", re.IGNORECASE)
ALLOWED_BARE_TOOL_KEYS = {"name", "arguments", "parameters", "id", "type"}
THINKING_MODEL_HINTS = ("qwen3", "gemma4", "deepseek-r1", "qwq", "cogito", "gpt-oss")
TOOL_MODEL_HINTS = ("qwen", "gemma4", "gemma3", "llama3", "mistral", "deepseek", "granite", "phi4")
_MODEL_CAPABILITY_CACHE: dict[tuple[str, str], list[str]] = {}


class OllamaClientError(LlmProviderError):
    """Custom exception raised for Ollama API communication or server errors."""


class OllamaClient(BaseLlmProvider):
    """Handles chat, streaming, model listing, and model pulling with a local Ollama server."""

    def __init__(
        self,
        baseUrl: str = DEFAULT_OLLAMA_URL,
        timeoutSeconds: int = DEFAULT_TIMEOUT_SECONDS,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.baseUrl = (baseUrl or DEFAULT_OLLAMA_URL).strip().rstrip("/")
        self.timeoutSeconds = max(1, int(timeoutSeconds))
        self.transport = transport
        self._clientLock = threading.Lock()
        self._activeClients: set[httpx.Client] = set()

    def abortActiveRequests(self) -> None:
        """Immediately closes any in-flight HTTP client so blocked Ollama prefill/streams abort without waiting."""
        with self._clientLock:
            clientsToClose = list(self._activeClients)
            self._activeClients.clear()
        for activeClient in clientsToClose:
            try:
                activeClient.close()
            except Exception:
                pass

    def _registerClient(self, client: httpx.Client) -> None:
        with self._clientLock:
            self._activeClients.add(client)

    def _unregisterClient(self, client: httpx.Client) -> None:
        with self._clientLock:
            self._activeClients.discard(client)

    def _createClient(self, timeoutSeconds: Optional[float] = None) -> httpx.Client:
        """Creates a configured httpx client for Ollama requests."""
        effectiveTimeout = timeoutSeconds if timeoutSeconds is not None else float(self.timeoutSeconds)
        clientKwargs: dict[str, Any] = {
            "base_url": self.baseUrl,
            "timeout": httpx.Timeout(effectiveTimeout, connect=10.0),
        }
        if self.transport is not None:
            clientKwargs["transport"] = self.transport
        return httpx.Client(**clientKwargs)

    def checkHealth(self) -> dict[str, Any]:
        """Checks whether the Ollama server is reachable and returns available & running models."""
        try:
            models = self.listModels(timeoutSeconds=HEALTH_CHECK_TIMEOUT_SECONDS)
            runningModels = self.getRunningModels(timeoutSeconds=MODEL_SHOW_TIMEOUT_SECONDS)
            modelCount = len(models)
            return {
                "isOnline": True,
                "models": models,
                "runningModels": runningModels,
                "message": f"🟢 Ollama connected ({modelCount} model(s) ready).",
            }
        except OllamaClientError as err:
            return {
                "isOnline": False,
                "models": [],
                "runningModels": [],
                "message": str(err),
            }
        except Exception as err:
            return {
                "isOnline": False,
                "models": [],
                "runningModels": [],
                "message": f"❌ Ollama health check failed: {err}",
            }

    def getRunningModels(self, timeoutSeconds: Optional[float] = None) -> list[dict[str, Any]]:
        """Queries Ollama /api/ps for currently loaded models and GPU VRAM vs CPU RAM offload ratios."""
        running: list[dict[str, Any]] = []
        try:
            with self._createClient(timeoutSeconds=timeoutSeconds or MODEL_SHOW_TIMEOUT_SECONDS) as client:
                response = client.get("/api/ps")
                if response.status_code != 200:
                    return []
                payload = response.json()
                rawModels = payload.get("models", []) if isinstance(payload, dict) else []
                for item in rawModels:
                    if not isinstance(item, dict):
                        continue
                    modelName = str(item.get("name") or item.get("model") or "").strip()
                    if not modelName:
                        continue
                    sizeBytes = max(0, int(item.get("size") or 0))
                    sizeVramBytes = max(0, int(item.get("size_vram") or 0))
                    if sizeBytes > 0:
                        gpuPct = min(100, max(0, int(round((sizeVramBytes / sizeBytes) * 100))))
                    else:
                        gpuPct = 100 if sizeVramBytes > 0 else 0
                    if gpuPct >= 99:
                        offloadLabel = "100% GPU"
                    elif gpuPct <= 0:
                        offloadLabel = "100% CPU"
                    else:
                        offloadLabel = f"{gpuPct}% GPU / {100 - gpuPct}% CPU"
                    running.append(
                        {
                            "name": modelName,
                            "sizeBytes": sizeBytes,
                            "sizeVramBytes": sizeVramBytes,
                            "gpuPercent": gpuPct,
                            "offloadLabel": offloadLabel,
                            "contextLength": int(item.get("context_length") or 0),
                        }
                    )
        except Exception:
            return []
        return running

    def _extractChatMetrics(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Extracts token counts and generation speed (tok/s) from Ollama /api/chat response stats."""
        if not isinstance(payload, dict):
            return {}
        promptTokens = int(payload.get("prompt_eval_count") or 0)
        evalTokens = int(payload.get("eval_count") or 0)
        evalDurationNs = int(payload.get("eval_duration") or 0)
        promptDurationNs = int(payload.get("prompt_eval_duration") or 0)
        totalDurationNs = int(payload.get("total_duration") or 0)

        if promptTokens <= 0 and evalTokens <= 0 and evalDurationNs <= 0:
            return {}

        tokensPerSec = round(evalTokens / (evalDurationNs / 1e9), 1) if evalTokens > 0 and evalDurationNs > 0 else 0.0
        return {
            "promptTokens": promptTokens,
            "evalTokens": evalTokens,
            "tokensPerSec": tokensPerSec,
            "promptEvalMs": int(round(promptDurationNs / 1e6)) if promptDurationNs > 0 else 0,
            "totalMs": int(round(totalDurationNs / 1e6)) if totalDurationNs > 0 else 0,
        }

    def _inferCapabilitiesFallback(self, modelName: str) -> list[str]:
        """Infers baseline capabilities from model family names when /api/show is unavailable."""
        lowerName = (modelName or "").lower()
        inferred = ["completion"]
        if any(hint in lowerName for hint in THINKING_MODEL_HINTS):
            inferred.append("thinking")
        if any(hint in lowerName for hint in TOOL_MODEL_HINTS):
            inferred.append("tools")
        return inferred

    def _classifyVramTier(self, sizeBytes: int) -> str:
        """Returns a practical GPU VRAM recommendation badge based on model weight size."""
        if sizeBytes <= 0:
            return ""
        sizeGb = sizeBytes / (1024 ** 3)
        if sizeGb <= 4.0:
            return "4-6 GB GPU"
        if sizeGb <= 6.2:
            return "6-8 GB GPU"
        return "12+ GB GPU"

    def getModelCapabilities(
        self,
        modelName: str,
        client: Optional[httpx.Client] = None,
    ) -> list[str]:
        """Queries Ollama /api/show (cached per model) to detect thinking, tools, and vision support."""
        cleanName = (modelName or "").strip()
        if not cleanName:
            return []

        cacheKey = (self.baseUrl, cleanName)
        if self.transport is None and cacheKey in _MODEL_CAPABILITY_CACHE:
            return list(_MODEL_CAPABILITY_CACHE[cacheKey])

        capabilities: list[str] = []
        try:
            if client is not None:
                showResponse = client.post("/api/show", json={"model": cleanName}, timeout=MODEL_SHOW_TIMEOUT_SECONDS)
            else:
                with self._createClient(timeoutSeconds=MODEL_SHOW_TIMEOUT_SECONDS) as tempClient:
                    showResponse = tempClient.post("/api/show", json={"model": cleanName})

            if showResponse.status_code == 200:
                showData = showResponse.json()
                rawCaps = showData.get("capabilities") if isinstance(showData, dict) else None
                if isinstance(rawCaps, list):
                    capabilities = [str(cap).strip().lower() for cap in rawCaps if str(cap).strip()]
        except Exception:
            capabilities = []

        if not capabilities:
            capabilities = self._inferCapabilitiesFallback(cleanName)

        if self.transport is None:
            _MODEL_CAPABILITY_CACHE[cacheKey] = list(capabilities)
        return capabilities

    def listModels(self, timeoutSeconds: Optional[float] = None) -> list[dict[str, Any]]:
        """Lists installed Ollama models enriched with capability and GPU VRAM metadata."""
        normalizedModels: list[dict[str, Any]] = []
        try:
            with self._createClient(timeoutSeconds=timeoutSeconds or HEALTH_CHECK_TIMEOUT_SECONDS) as client:
                response = client.get("/api/tags")
                if response.status_code >= 400:
                    raise OllamaClientError(self._formatHttpError(response))
                payload = response.json()

                rawModels = payload.get("models", []) if isinstance(payload, dict) else []
                for item in rawModels:
                    if not isinstance(item, dict):
                        continue
                    details = item.get("details") if isinstance(item.get("details"), dict) else {}
                    modelName = str(item.get("name") or item.get("model") or "").strip()
                    if not modelName:
                        continue
                    sizeBytes = int(item.get("size") or 0)
                    capabilities = self.getModelCapabilities(modelName, client=client)
                    normalizedModels.append(
                        {
                            "name": modelName,
                            "sizeBytes": sizeBytes,
                            "parameterSize": str(details.get("parameter_size") or ""),
                            "family": str(details.get("family") or ""),
                            "capabilities": capabilities,
                            "supportsThinking": "thinking" in capabilities,
                            "supportsTools": "tools" in capabilities,
                            "vramTier": self._classifyVramTier(sizeBytes),
                        }
                    )
        except OllamaClientError:
            raise
        except httpx.ConnectError as err:
            raise OllamaClientError(
                f"❌ Could not connect to Ollama server ({self.baseUrl}). Make sure Ollama is running."
            ) from err
        except httpx.TimeoutException as err:
            raise OllamaClientError("❌ Timed out while fetching the Ollama model list.") from err
        except Exception as err:
            raise OllamaClientError(f"❌ Failed to read Ollama model list: {err}") from err

        return normalizedModels

    def pullModel(self, modelName: str) -> dict[str, Any]:
        """Pulls the specified model onto the Ollama server via /api/pull."""
        cleanName = (modelName or "").strip()
        if not cleanName:
            raise OllamaClientError("❌ Model name to pull cannot be empty.")

        try:
            with self._createClient(timeoutSeconds=MODEL_PULL_TIMEOUT_SECONDS) as client:
                response = client.post(
                    "/api/pull",
                    json={"model": cleanName, "stream": False},
                )
                if response.status_code >= 400:
                    raise OllamaClientError(self._formatHttpError(response, modelName=cleanName))
                payload = response.json()
        except OllamaClientError:
            raise
        except httpx.ConnectError as err:
            raise OllamaClientError(
                f"❌ Could not connect to Ollama server ({self.baseUrl}). Please start Ollama first."
            ) from err
        except httpx.TimeoutException as err:
            raise OllamaClientError(
                f"❌ Timed out while pulling '{cleanName}' ({MODEL_PULL_TIMEOUT_SECONDS}s)."
            ) from err
        except Exception as err:
            raise OllamaClientError(f"❌ Failed to pull '{cleanName}': {err}") from err

        statusText = str(payload.get("status") or "success") if isinstance(payload, dict) else "success"
        return {
            "ok": True,
            "model": cleanName,
            "status": statusText,
            "message": f"✨ Model '{cleanName}' downloaded successfully ({statusText}).",
        }

    def chatOnce(
        self,
        modelName: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        enableThinking: bool = True,
        options: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Sends a non-streaming /api/chat request and returns the parsed assistant response."""
        payload = self._buildChatPayload(
            modelName=modelName,
            messages=messages,
            tools=tools,
            enableThinking=enableThinking,
            isStream=False,
            includeThinkParam=True,
            options=options,
        )

        try:
            with self._createClient() as client:
                response = client.post("/api/chat", json=payload)
                # Some models reject the 'think' parameter with HTTP 400; retry once without it
                if response.status_code == 400 and self._isThinkParamError(response.text):
                    fallbackPayload = self._buildChatPayload(
                        modelName=modelName,
                        messages=messages,
                        tools=tools,
                        enableThinking=enableThinking,
                        isStream=False,
                        includeThinkParam=False,
                        options=options,
                    )
                    response = client.post("/api/chat", json=fallbackPayload)

                if response.status_code >= 400:
                    raise OllamaClientError(self._formatHttpError(response, modelName=modelName))

                responseData = response.json()
        except OllamaClientError:
            raise
        except httpx.ConnectError as err:
            raise OllamaClientError(
                f"❌ Could not connect to Ollama server ({self.baseUrl}). Please start Ollama."
            ) from err
        except httpx.TimeoutException as err:
            raise OllamaClientError(
                f"❌ Ollama timed out while generating a response ({self.timeoutSeconds}s)."
            ) from err
        except Exception as err:
            raise OllamaClientError(f"❌ Ollama chat request failed: {err}") from err

        messageObj = responseData.get("message") if isinstance(responseData, dict) else {}
        if not isinstance(messageObj, dict):
            messageObj = {}

        rawContent = str(messageObj.get("content") or "")
        allowedToolNames = self._extractAllowedToolNames(tools)
        extractedCalls = self._extractNativeToolCalls(messageObj)
        cleanedContent = rawContent

        if not extractedCalls and rawContent.strip():
            extractedCalls, cleanedContent = self._extractToolCallsFromText(
                rawContent,
                allowedToolNames=allowedToolNames,
            )
        elif extractedCalls and TOOL_CALL_TAG_PATTERN.search(rawContent):
            cleanedContent = self._stripToolCallMarkup(rawContent)

        return {
            "content": cleanedContent,
            "thinking": str(messageObj.get("thinking") or ""),
            "toolCalls": extractedCalls,
            "doneReason": str(responseData.get("done_reason") or "stop"),
            "metrics": self._extractChatMetrics(responseData),
        }

    def chatStream(
        self,
        modelName: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        enableThinking: bool = True,
        onToken: Optional[Callable[[str, str], None]] = None,
        isCancelled: Optional[Callable[[], bool]] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Sends a streaming /api/chat request and forwards chunks through onToken."""
        contentChunks: list[str] = []
        thinkingChunks: list[str] = []
        collectedToolCalls: list[dict[str, Any]] = []
        streamMetrics: dict[str, Any] = {}
        doneReason = "stop"

        try:
            with self._createClient() as client:
                self._registerClient(client)
                try:
                    streamPayload = self._buildChatPayload(
                        modelName=modelName,
                        messages=messages,
                        tools=tools,
                        enableThinking=enableThinking,
                        isStream=True,
                        includeThinkParam=True,
                        options=options,
                    )

                    shouldRetryWithoutThink = False
                    with client.stream("POST", "/api/chat", json=streamPayload) as response:
                        if response.status_code == 400:
                            errorBody = response.read().decode("utf-8", errors="replace")
                            if self._isThinkParamError(errorBody):
                                shouldRetryWithoutThink = True
                            else:
                                raise OllamaClientError(
                                    self._formatHttpStatusText(response.status_code, errorBody, modelName)
                                )
                        elif response.status_code >= 400:
                            errorBody = response.read().decode("utf-8", errors="replace")
                            raise OllamaClientError(
                                self._formatHttpStatusText(response.status_code, errorBody, modelName)
                            )
                        else:
                            doneReason = self._consumeStreamLines(
                                response=response,
                                contentChunks=contentChunks,
                                thinkingChunks=thinkingChunks,
                                collectedToolCalls=collectedToolCalls,
                                onToken=onToken,
                                isCancelled=isCancelled,
                                metricsOut=streamMetrics,
                            )

                    if shouldRetryWithoutThink and not (isCancelled is not None and isCancelled()):
                        fallbackPayload = self._buildChatPayload(
                            modelName=modelName,
                            messages=messages,
                            tools=tools,
                            enableThinking=enableThinking,
                            isStream=True,
                            includeThinkParam=False,
                            options=options,
                        )
                        with client.stream("POST", "/api/chat", json=fallbackPayload) as retryResponse:
                            if retryResponse.status_code >= 400:
                                retryBody = retryResponse.read().decode("utf-8", errors="replace")
                                raise OllamaClientError(
                                    self._formatHttpStatusText(retryResponse.status_code, retryBody, modelName)
                                )
                            doneReason = self._consumeStreamLines(
                                response=retryResponse,
                                contentChunks=contentChunks,
                                thinkingChunks=thinkingChunks,
                                collectedToolCalls=collectedToolCalls,
                                onToken=onToken,
                                isCancelled=isCancelled,
                                metricsOut=streamMetrics,
                            )
                finally:
                    self._unregisterClient(client)
        except OllamaClientError:
            raise
        except httpx.ConnectError as err:
            if isCancelled is not None and isCancelled():
                doneReason = "cancelled"
            else:
                raise OllamaClientError(
                    f"❌ Could not connect to Ollama server ({self.baseUrl}). Please start Ollama."
                ) from err
        except httpx.TimeoutException as err:
            if isCancelled is not None and isCancelled():
                doneReason = "cancelled"
            else:
                raise OllamaClientError(
                    f"❌ Ollama stream timed out ({self.timeoutSeconds}s)."
                ) from err
        except Exception as err:
            if isCancelled is not None and isCancelled():
                doneReason = "cancelled"
            else:
                raise OllamaClientError(f"❌ Ollama streaming error: {err}") from err

        joinedContent = "".join(contentChunks)
        allowedToolNames = self._extractAllowedToolNames(tools)
        if not collectedToolCalls and joinedContent.strip():
            extractedCalls, cleanedContent = self._extractToolCallsFromText(
                joinedContent,
                allowedToolNames=allowedToolNames,
            )
            if extractedCalls:
                collectedToolCalls = extractedCalls
                joinedContent = cleanedContent

        return {
            "content": joinedContent,
            "thinking": "".join(thinkingChunks),
            "toolCalls": collectedToolCalls,
            "doneReason": doneReason,
            "metrics": streamMetrics,
        }

    def _consumeStreamLines(
        self,
        response: httpx.Response,
        contentChunks: list[str],
        thinkingChunks: list[str],
        collectedToolCalls: list[dict[str, Any]],
        onToken: Optional[Callable[[str, str], None]],
        isCancelled: Optional[Callable[[], bool]],
        metricsOut: Optional[dict[str, Any]] = None,
    ) -> str:
        """Parses NDJSON stream lines and checks for cancellation."""
        doneReason = "stop"
        for rawLine in response.iter_lines():
            if isCancelled is not None and isCancelled():
                return "cancelled"

            lineText = rawLine.strip() if isinstance(rawLine, str) else ""
            if not lineText:
                continue

            try:
                chunkData = json.loads(lineText)
            except json.JSONDecodeError:
                continue

            if not isinstance(chunkData, dict):
                continue

            if chunkData.get("error"):
                raise OllamaClientError(f"❌ Ollama stream error: {chunkData['error']}")

            messageObj = chunkData.get("message")
            if isinstance(messageObj, dict):
                thinkingDelta = str(messageObj.get("thinking") or "")
                if thinkingDelta:
                    thinkingChunks.append(thinkingDelta)
                    if onToken is not None:
                        onToken("thinking", thinkingDelta)
                    if isCancelled is not None and isCancelled():
                        return "cancelled"

                contentDelta = str(messageObj.get("content") or "")
                if contentDelta:
                    contentChunks.append(contentDelta)
                    if onToken is not None:
                        onToken("content", contentDelta)

                toolCalls = self._extractNativeToolCalls(messageObj)
                if toolCalls:
                    collectedToolCalls.extend(toolCalls)

            if chunkData.get("done") is True:
                doneReason = str(chunkData.get("done_reason") or "stop")
                if metricsOut is not None:
                    extracted = self._extractChatMetrics(chunkData)
                    if extracted:
                        metricsOut.clear()
                        metricsOut.update(extracted)
                break

        return doneReason

    def _buildChatPayload(
        self,
        modelName: str,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
        enableThinking: bool,
        isStream: bool,
        includeThinkParam: bool,
        options: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Builds the /api/chat payload with large context and low-temperature coding defaults."""
        mergedOptions: dict[str, Any] = {
            "num_ctx": DEFAULT_CONTEXT_LENGTH,
            "temperature": DEFAULT_TEMPERATURE,
            "top_p": DEFAULT_TOP_P,
            "repeat_penalty": DEFAULT_REPEAT_PENALTY,
        }
        if isinstance(options, dict):
            for optKey, optVal in options.items():
                if optVal is not None:
                    mergedOptions[optKey] = optVal

        payload: dict[str, Any] = {
            "model": modelName,
            "messages": messages,
            "stream": isStream,
            "options": mergedOptions,
        }
        if tools:
            payload["tools"] = tools
        if includeThinkParam:
            payload["think"] = bool(enableThinking)
        return payload

    def _stripToolCallMarkup(self, content: str) -> str:
        """Removes raw <tool_call>...</tool_call> XML blocks from assistant text."""
        if not content:
            return ""
        return TOOL_CALL_TAG_PATTERN.sub("", content).strip()

    def _extractAllowedToolNames(self, tools: Optional[list[dict[str, Any]]]) -> Optional[set[str]]:
        """Extracts declared function names from Ollama tool schemas."""
        if not tools:
            return None
        names = {
            str(t["function"]["name"]).strip()
            for t in tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict) and t["function"].get("name")
        }
        return names if names else None

    def _normalizeToolCallDict(
        self,
        parsedObj: Any,
        allowedToolNames: Optional[set[str]] = None,
    ) -> Optional[dict[str, Any]]:
        """Validates and normalizes a parsed JSON tool call dictionary."""
        if not isinstance(parsedObj, dict):
            return None

        fnName = str(parsedObj.get("name") or "").strip()
        if not fnName:
            return None

        if "arguments" not in parsedObj and "parameters" not in parsedObj:
            return None

        if allowedToolNames is not None:
            if fnName not in allowedToolNames:
                return None
        elif not (set(parsedObj.keys()) <= ALLOWED_BARE_TOOL_KEYS):
            return None

        rawArgs = parsedObj["arguments"] if "arguments" in parsedObj else parsedObj["parameters"]
        if isinstance(rawArgs, str):
            try:
                rawArgs = json.loads(rawArgs)
            except json.JSONDecodeError:
                return None

        if not isinstance(rawArgs, dict):
            return None

        return {"function": {"name": fnName, "arguments": rawArgs}}

    def _extractToolCallsFromText(
        self,
        contentText: str,
        allowedToolNames: Optional[set[str]] = None,
    ) -> tuple[list[dict[str, Any]], str]:
        """Parses <tool_call> tags or bare/fenced JSON tool-call blocks emitted in content."""
        if not contentText:
            return ([], "")

        tagCalls: list[dict[str, Any]] = []
        for match in TOOL_CALL_TAG_PATTERN.finditer(contentText):
            rawJson = match.group(1).strip()
            try:
                parsedObj = json.loads(rawJson)
            except json.JSONDecodeError:
                continue
            normalized = self._normalizeToolCallDict(parsedObj, allowedToolNames=allowedToolNames)
            if normalized is not None:
                tagCalls.append(normalized)

        if tagCalls:
            return (tagCalls, self._stripToolCallMarkup(contentText))

        if '"name"' not in contentText or ('"arguments"' not in contentText and '"parameters"' not in contentText):
            return ([], contentText)

        decoder = json.JSONDecoder()
        fallbackCalls: list[dict[str, Any]] = []
        matchedSpans: list[tuple[int, int]] = []
        scanIdx = 0
        textLen = len(contentText)

        while scanIdx < textLen:
            nextBrace = contentText.find("{", scanIdx)
            nextBracket = contentText.find("[", scanIdx)
            candidates = [pos for pos in (nextBrace, nextBracket) if pos != -1]
            if not candidates:
                break
            startIdx = min(candidates)

            try:
                parsedObj, endIdx = decoder.raw_decode(contentText, startIdx)
            except json.JSONDecodeError:
                scanIdx = startIdx + 1
                continue

            if isinstance(parsedObj, dict):
                normalized = self._normalizeToolCallDict(parsedObj, allowedToolNames=allowedToolNames)
                if normalized is not None:
                    fallbackCalls.append(normalized)
                    matchedSpans.append((startIdx, endIdx))
            elif isinstance(parsedObj, list) and parsedObj:
                listCalls: list[dict[str, Any]] = []
                allValid = True
                for item in parsedObj:
                    normalized = self._normalizeToolCallDict(item, allowedToolNames=allowedToolNames)
                    if normalized is None:
                        allValid = False
                        break
                    listCalls.append(normalized)
                if allValid and listCalls:
                    fallbackCalls.extend(listCalls)
                    matchedSpans.append((startIdx, endIdx))

            scanIdx = endIdx

        if not fallbackCalls:
            return ([], contentText)

        remaining = contentText
        for startIdx, endIdx in reversed(matchedSpans):
            remaining = remaining[:startIdx] + remaining[endIdx:]
        cleaned = EMPTY_JSON_FENCE_PATTERN.sub("", remaining).strip()
        return (fallbackCalls, cleaned)

    def _extractNativeToolCalls(self, messageObj: dict[str, Any]) -> list[dict[str, Any]]:
        """Safely extracts structured tool_calls from an Ollama message dictionary."""
        rawCalls = messageObj.get("tool_calls")
        validCalls: list[dict[str, Any]] = []
        if isinstance(rawCalls, list):
            for callItem in rawCalls:
                if not isinstance(callItem, dict):
                    continue
                fnObj = callItem.get("function")
                if not isinstance(fnObj, dict):
                    continue
                fnName = str(fnObj.get("name") or "").strip()
                if not fnName:
                    continue
                rawArgs = fnObj.get("arguments")
                if isinstance(rawArgs, str):
                    try:
                        parsedArgs = json.loads(rawArgs)
                        rawArgs = parsedArgs if isinstance(parsedArgs, dict) else {}
                    except json.JSONDecodeError:
                        rawArgs = {}
                elif not isinstance(rawArgs, dict):
                    rawArgs = {}

                validCalls.append({"function": {"name": fnName, "arguments": rawArgs}})

        return validCalls

    def _extractToolCalls(
        self,
        messageObj: dict[str, Any],
        allowedToolNames: Optional[set[str]] = None,
    ) -> list[dict[str, Any]]:
        """Extracts native tool_calls or falls back to parsing <tool_call>/bare JSON calls in content."""
        validCalls = self._extractNativeToolCalls(messageObj)
        if validCalls:
            return validCalls

        rawContent = str(messageObj.get("content") or "")
        extractedCalls, _ = self._extractToolCallsFromText(rawContent, allowedToolNames=allowedToolNames)
        return extractedCalls

    def _isThinkParamError(self, errorText: str) -> bool:
        """Checks whether an HTTP 400 error was caused by an unsupported 'think' field."""
        lowerText = (errorText or "").lower()
        return "think" in lowerText and ("support" in lowerText or "invalid" in lowerText or "unknown" in lowerText)

    def _formatHttpError(self, response: httpx.Response, modelName: str = "") -> str:
        """Converts an HTTP error response into a clear human-readable message."""
        try:
            bodyText = response.text
        except Exception:
            bodyText = ""
        return self._formatHttpStatusText(response.status_code, bodyText, modelName)

    def _formatHttpStatusText(self, statusCode: int, bodyText: str, modelName: str = "") -> str:
        """Formats HTTP status codes and Ollama JSON error bodies into clear messages."""
        extractedMsg = bodyText.strip()
        try:
            parsedBody = json.loads(bodyText)
            if isinstance(parsedBody, dict) and parsedBody.get("error"):
                extractedMsg = str(parsedBody["error"])
        except Exception:
            pass

        lowerMsg = extractedMsg.lower()
        if statusCode == 404 or "not found" in lowerMsg:
            targetModel = f" '{modelName}'" if modelName else ""
            return f"❌ Requested Ollama model{targetModel} was not found. Check your installed models."
        return f"❌ Ollama server error (HTTP {statusCode}): {extractedMsg or 'Unknown error'}"

# Unit tests for OllamaClient
import json
import unittest

import httpx

from src.configManager import DEFAULT_CONTEXT_LENGTH
from src.ollamaClient import OllamaClient, OllamaClientError


class TestOllamaClient(unittest.TestCase):
    """Tests OllamaClient health checks, chat, streaming, model pull, and error handling."""

    def testCheckHealthAndPullModel(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "qwen3.5:4b",
                                "size": 3324173934,
                                "details": {"parameter_size": "4.2B", "family": "qwen35"},
                            }
                        ]
                    },
                )
            if request.url.path == "/api/pull":
                body = json.loads(request.content.decode("utf-8"))
                self.assertEqual(body["model"], "qwen2.5-coder:7b")
                return httpx.Response(200, json={"status": "success"})
            return httpx.Response(404)

        client = OllamaClient(transport=httpx.MockTransport(handler))
        health = client.checkHealth()

        self.assertTrue(health["isOnline"])
        self.assertEqual(len(health["models"]), 1)
        self.assertEqual(health["models"][0]["name"], "qwen3.5:4b")

        pullRes = client.pullModel("qwen2.5-coder:7b")
        self.assertTrue(pullRes["ok"])
        self.assertIn("downloaded successfully", pullRes["message"])

    def testCheckHealthOffline(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused", request=request)

        client = OllamaClient(transport=httpx.MockTransport(handler))
        health = client.checkHealth()

        self.assertFalse(health["isOnline"])
        self.assertEqual(health["models"], [])
        self.assertIn("Could not connect", health["message"])

    def testChatOnceIncludesOptionsAndThinkFallback(self) -> None:
        callCount = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            callCount["count"] += 1
            body = json.loads(request.content.decode("utf-8"))
            self.assertEqual(body["options"]["num_ctx"], DEFAULT_CONTEXT_LENGTH)
            self.assertEqual(body["options"]["temperature"], 0.2)
            if callCount["count"] == 1:
                self.assertIn("think", body)
                return httpx.Response(400, json={"error": "model does not support think"})
            self.assertNotIn("think", body)
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "readFile", "arguments": {"path": "README.md"}}}
                        ],
                    },
                    "done": True,
                    "done_reason": "tool_calls",
                },
            )

        client = OllamaClient(transport=httpx.MockTransport(handler))
        result = client.chatOnce(
            modelName="qwen3.5:4b",
            messages=[{"role": "user", "content": "Read README"}],
            enableThinking=True,
        )

        self.assertEqual(callCount["count"], 2)
        self.assertEqual(len(result["toolCalls"]), 1)
        self.assertEqual(result["toolCalls"][0]["function"]["name"], "readFile")

    def testChatStreamTokensAndCancellation(self) -> None:
        streamLines = "\n".join(
            [
                json.dumps({"message": {"thinking": "Thinking... "}, "done": False}),
                json.dumps({"message": {"content": "Hello "}, "done": False}),
                json.dumps({"message": {"content": "World!"}, "done": False}),
                json.dumps({"message": {"content": ""}, "done": True, "done_reason": "stop"}),
            ]
        ).encode("utf-8")

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=streamLines)

        receivedTokens: list[tuple[str, str]] = []
        client = OllamaClient(transport=httpx.MockTransport(handler))
        result = client.chatStream(
            modelName="qwen3.5:4b",
            messages=[{"role": "user", "content": "Hi"}],
            enableThinking=True,
            onToken=lambda channel, text: receivedTokens.append((channel, text)),
        )

        self.assertEqual(result["thinking"], "Thinking... ")
        self.assertEqual(result["content"], "Hello World!")
        self.assertEqual(result["doneReason"], "stop")

        cancelledResult = client.chatStream(
            modelName="qwen3.5:4b",
            messages=[{"role": "user", "content": "Hi"}],
            isCancelled=lambda: True,
        )
        self.assertEqual(cancelledResult["doneReason"], "cancelled")

    def testModelNotFoundRaisesClearError(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(404, json={"error": "model 'missing:1b' not found"})

        client = OllamaClient(transport=httpx.MockTransport(handler))
        with self.assertRaises(OllamaClientError) as ctx:
            client.chatOnce(modelName="missing:1b", messages=[{"role": "user", "content": "test"}])
        self.assertIn("not found", str(ctx.exception))

    def testExtractsToolCallTagFallbackFromContent(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": 'Let me read that.\n<tool_call>\n{"name": "readFile", "arguments": {"path": "a.py"}}\n</tool_call>',
                    },
                    "done": True,
                },
            )

        client = OllamaClient(transport=httpx.MockTransport(handler))
        result = client.chatOnce(
            modelName="qwen2.5-coder:7b",
            messages=[{"role": "user", "content": "Read a.py"}],
        )

        self.assertEqual(len(result["toolCalls"]), 1)
        self.assertEqual(result["toolCalls"][0]["function"]["name"], "readFile")
        self.assertEqual(result["toolCalls"][0]["function"]["arguments"], {"path": "a.py"})
        self.assertNotIn("<tool_call>", result["content"])

    def testExtractsBareAndFencedJsonToolCallsFromContent(self) -> None:
        declaredTools = [
            {"type": "function", "function": {"name": "readFile"}},
            {"type": "function", "function": {"name": "writeFile"}},
        ]

        # 1. Bare JSON tool call in chatOnce
        def bareHandler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": '{"name": "readFile", "arguments": {"path": "hesap_makinesi.py"}}',
                    },
                    "done": True,
                },
            )

        client = OllamaClient(transport=httpx.MockTransport(bareHandler))
        bareResult = client.chatOnce(
            modelName="qwen2.5-coder:7b",
            messages=[{"role": "user", "content": "Read file"}],
            tools=declaredTools,
        )
        self.assertEqual(len(bareResult["toolCalls"]), 1)
        self.assertEqual(bareResult["toolCalls"][0]["function"]["name"], "readFile")
        self.assertEqual(bareResult["toolCalls"][0]["function"]["arguments"], {"path": "hesap_makinesi.py"})
        self.assertEqual(bareResult["content"], "")

        # 2. Fenced ```json writeFile call with nested braces in Python code (chatOnce and chatStream)
        fencedPayload = (
            "Updating the file now:\n"
            "```json\n"
            '{"name": "writeFile", "arguments": {"path": "cfg.py", "content": "DATA = {\\"a\\": {1, 2}}\\n"}}\n'
            "```"
        )

        def fencedOnceHandler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": fencedPayload}, "done": True},
            )

        fencedOnceRes = OllamaClient(transport=httpx.MockTransport(fencedOnceHandler)).chatOnce(
            modelName="qwen2.5-coder:7b",
            messages=[{"role": "user", "content": "Write cfg.py"}],
            tools=declaredTools,
        )
        self.assertEqual(len(fencedOnceRes["toolCalls"]), 1)
        self.assertEqual(fencedOnceRes["toolCalls"][0]["function"]["name"], "writeFile")
        self.assertEqual(
            fencedOnceRes["toolCalls"][0]["function"]["arguments"],
            {"path": "cfg.py", "content": 'DATA = {"a": {1, 2}}\n'},
        )
        self.assertNotIn("```json", fencedOnceRes["content"])

        streamLines = "\n".join(
            [
                json.dumps({"message": {"content": fencedPayload[:30]}, "done": False}),
                json.dumps({"message": {"content": fencedPayload[30:]}, "done": False}),
                json.dumps({"message": {"content": ""}, "done": True, "done_reason": "stop"}),
            ]
        ).encode("utf-8")

        fencedStreamRes = OllamaClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, content=streamLines))
        ).chatStream(
            modelName="qwen2.5-coder:7b",
            messages=[{"role": "user", "content": "Write cfg.py"}],
            tools=declaredTools,
        )
        self.assertEqual(len(fencedStreamRes["toolCalls"]), 1)
        self.assertEqual(fencedStreamRes["toolCalls"][0]["function"]["name"], "writeFile")
        self.assertNotIn("```json", fencedStreamRes["content"])

        # 3. Disallowed/unrelated JSON object must be ignored
        def unknownToolHandler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": '{"name": "notATool", "arguments": {"x": 1}}',
                    },
                    "done": True,
                },
            )

        unknownRes = OllamaClient(transport=httpx.MockTransport(unknownToolHandler)).chatOnce(
            modelName="qwen2.5-coder:7b",
            messages=[{"role": "user", "content": "Test"}],
            tools=[{"type": "function", "function": {"name": "readFile"}}],
        )
        self.assertEqual(unknownRes["toolCalls"], [])

    def testListModelsEnrichesCapabilitiesFromShowAndFallback(self) -> None:
        gb = 1024 ** 3

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "qwen3.5:4b",
                                "size": int(3.2 * gb),
                                "details": {"parameter_size": "4.2B", "family": "qwen35"},
                            },
                            {
                                "name": "qwen2.5-coder:7b",
                                "size": int(4.7 * gb),
                                "details": {"parameter_size": "7.6B", "family": "qwen2"},
                            },
                            {
                                "name": "deepseek-r1:14b",
                                "size": int(9.0 * gb),
                                "details": {"parameter_size": "14.8B", "family": "qwen2"},
                            },
                        ]
                    },
                )
            if request.url.path == "/api/show":
                body = json.loads(request.content.decode("utf-8"))
                modelName = body.get("model")
                if modelName == "qwen3.5:4b":
                    return httpx.Response(200, json={"capabilities": ["completion", "tools", "thinking", "vision"]})
                if modelName == "qwen2.5-coder:7b":
                    return httpx.Response(200, json={"capabilities": ["completion", "tools"]})
                # Simulate /api/show failure to exercise heuristic fallback
                return httpx.Response(404, json={"error": "not found"})
            return httpx.Response(404)

        client = OllamaClient(transport=httpx.MockTransport(handler))
        models = client.listModels()
        byName = {m["name"]: m for m in models}

        self.assertTrue(byName["qwen3.5:4b"]["supportsThinking"])
        self.assertTrue(byName["qwen3.5:4b"]["supportsTools"])
        self.assertIn("vision", byName["qwen3.5:4b"]["capabilities"])
        self.assertEqual(byName["qwen3.5:4b"]["vramTier"], "4-6 GB GPU")

        self.assertFalse(byName["qwen2.5-coder:7b"]["supportsThinking"])
        self.assertTrue(byName["qwen2.5-coder:7b"]["supportsTools"])
        self.assertEqual(byName["qwen2.5-coder:7b"]["vramTier"], "6-8 GB GPU")

        self.assertTrue(byName["deepseek-r1:14b"]["supportsThinking"])
        self.assertTrue(byName["deepseek-r1:14b"]["supportsTools"])
        self.assertEqual(byName["deepseek-r1:14b"]["vramTier"], "12+ GB GPU")

    def testExtractsChatMetricsAndRunningPsGpuOffload(self) -> None:
        gb = 1024 ** 3

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/ps":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "qwen3.5:4b",
                                "size": int(3.2 * gb),
                                "size_vram": int(3.2 * gb),
                                "context_length": 16384,
                            },
                            {
                                "name": "qwen3:8b",
                                "size": int(5.0 * gb),
                                "size_vram": int(3.4 * gb),
                                "context_length": 8192,
                            },
                            {
                                "name": "cpu-only:7b",
                                "size": int(4.5 * gb),
                                "size_vram": 0,
                                "context_length": 4096,
                            },
                        ]
                    },
                )
            if request.url.path == "/api/chat":
                streamLines = "\n".join(
                    [
                        json.dumps({"message": {"content": "Hi"}, "done": False}),
                        json.dumps(
                            {
                                "message": {"content": ""},
                                "done": True,
                                "done_reason": "stop",
                                "prompt_eval_count": 1200,
                                "eval_count": 100,
                                "eval_duration": 2_000_000_000,
                                "prompt_eval_duration": 250_000_000,
                                "total_duration": 2_250_000_000,
                            }
                        ),
                    ]
                ).encode("utf-8")
                return httpx.Response(200, content=streamLines)
            return httpx.Response(404)

        client = OllamaClient(transport=httpx.MockTransport(handler))
        running = client.getRunningModels()
        byName = {m["name"]: m for m in running}
        self.assertEqual(byName["qwen3.5:4b"]["gpuPercent"], 100)
        self.assertEqual(byName["qwen3.5:4b"]["offloadLabel"], "100% GPU")
        self.assertEqual(byName["qwen3:8b"]["gpuPercent"], 68)
        self.assertEqual(byName["qwen3:8b"]["offloadLabel"], "68% GPU / 32% CPU")
        self.assertEqual(byName["cpu-only:7b"]["gpuPercent"], 0)
        self.assertEqual(byName["cpu-only:7b"]["offloadLabel"], "100% CPU")

        streamRes = client.chatStream(
            modelName="qwen3.5:4b",
            messages=[{"role": "user", "content": "Hi"}],
        )
        self.assertEqual(streamRes["metrics"]["promptTokens"], 1200)
        self.assertEqual(streamRes["metrics"]["evalTokens"], 100)
        self.assertEqual(streamRes["metrics"]["tokensPerSec"], 50.0)
        self.assertEqual(streamRes["metrics"]["promptEvalMs"], 250)


if __name__ == "__main__":
    unittest.main()

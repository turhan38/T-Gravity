# Unit tests for MessageRouter
import unittest

from src.messageRouter import MessageRouter


class TestMessageRouter(unittest.TestCase):
    """Tests 0-based invocationNum guard and routing/command parsing."""

    def testZeroBasedInvocationGuard(self) -> None:
        router = MessageRouter({"isLocalModeEnabled": True, "routingMode": "alwaysLocal"})
        # invocationNum=0 is the initial user prompt -> route locally
        firstDecision = router.parseRouteDecision("read this file", invocationNum=0)
        self.assertEqual(firstDecision["action"], "runLocal")

        # invocationNum >= 1 belongs to an active cloud loop -> never intercept
        loopDecision = router.parseRouteDecision("!local read this file", invocationNum=1)
        self.assertEqual(loopDecision["action"], "passToCloud")

    def testControlCommandsAndOneShotPrefixes(self) -> None:
        router = MessageRouter({"isLocalModeEnabled": False, "routingMode": "manual"})

        self.assertEqual(router.parseRouteDecision("!local on")["command"], "on")
        self.assertEqual(router.parseRouteDecision("!local off")["command"], "off")
        self.assertEqual(router.parseRouteDecision("!local status")["command"], "status")
        self.assertEqual(router.parseRouteDecision("!local models")["command"], "models")
        self.assertEqual(router.parseRouteDecision("!local think on")["command"], "think")
        thinkConcise = router.parseRouteDecision("!local think concise")
        self.assertEqual(thinkConcise["command"], "think")
        self.assertEqual(thinkConcise["arg"], "concise")
        thinkDetailed = router.parseRouteDecision("!local think detailed")
        self.assertEqual(thinkDetailed["command"], "think")
        self.assertEqual(thinkDetailed["arg"], "detailed")
        microCmd = router.parseRouteDecision("!local microstep off")
        self.assertEqual(microCmd["command"], "microstep")
        self.assertEqual(microCmd["arg"], "off")
        self.assertEqual(router.parseRouteDecision("!local microstep")["command"], "microstep")
        self.assertEqual(router.parseRouteDecision("!local")["command"], "help")

        modelCmd = router.parseRouteDecision("!local model qwen2.5-coder:7b")
        self.assertEqual(modelCmd["command"], "model")
        self.assertEqual(modelCmd["arg"], "qwen2.5-coder:7b")

        oneShot = router.parseRouteDecision("!local inspect this file")
        self.assertEqual(oneShot["action"], "runLocal")
        self.assertEqual(oneShot["prompt"], "inspect this file")

        normalMsg = router.parseRouteDecision("normal cloud question")
        self.assertEqual(normalMsg["action"], "passToCloud")

    def testPersistentLocalModeAndCloudEscape(self) -> None:
        router = MessageRouter({"isLocalModeEnabled": True, "routingMode": "manual"})

        localDecision = router.parseRouteDecision("explain the architecture")
        self.assertEqual(localDecision["action"], "runLocal")

        cloudEscape = router.parseRouteDecision("!cloud analyze architecture in cloud")
        self.assertEqual(cloudEscape["action"], "passToCloud")
        self.assertEqual(cloudEscape["prompt"], "analyze architecture in cloud")


if __name__ == "__main__":
    unittest.main()

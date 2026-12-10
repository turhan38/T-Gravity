# Unit tests for ConfigManager
import tempfile
import unittest
from pathlib import Path

from src.configManager import (
    ConfigError,
    ConfigManager,
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_MAX_THINKING_CHARS,
    DEFAULT_MAX_THINKING_SECONDS,
    DEFAULT_MICRO_STEP_MODE,
    DEFAULT_MODEL_NAME,
    DEFAULT_OLLAMA_URL,
    DEFAULT_PERMISSION_MODE,
    DEFAULT_ROUTING_MODE,
    DEFAULT_TEMPERATURE,
    DEFAULT_THINKING_STYLE,
)


class TestConfigManager(unittest.TestCase):
    """Tests shared configuration loading, validation, and atomic persistence."""

    def testLoadDefaultWhenMissing(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            manager = ConfigManager(dataDir=tempDir)
            loadedConfig = manager.loadConfig()

            self.assertEqual(loadedConfig["ollamaBaseUrl"], DEFAULT_OLLAMA_URL)
            self.assertEqual(loadedConfig["activeModel"], DEFAULT_MODEL_NAME)
            self.assertEqual(loadedConfig["permissionMode"], DEFAULT_PERMISSION_MODE)
            self.assertEqual(loadedConfig["routingMode"], DEFAULT_ROUTING_MODE)
            self.assertFalse(loadedConfig["isLocalModeEnabled"])
            self.assertTrue(loadedConfig["enableThinking"])
            self.assertEqual(loadedConfig["contextLength"], DEFAULT_CONTEXT_LENGTH)
            self.assertEqual(loadedConfig["temperature"], DEFAULT_TEMPERATURE)
            self.assertEqual(loadedConfig["maxThinkingChars"], DEFAULT_MAX_THINKING_CHARS)
            self.assertEqual(loadedConfig["maxThinkingSeconds"], DEFAULT_MAX_THINKING_SECONDS)
            self.assertEqual(loadedConfig["thinkingStyle"], DEFAULT_THINKING_STYLE)
            self.assertEqual(loadedConfig["microStepMode"], DEFAULT_MICRO_STEP_MODE)
            self.assertEqual(manager.getHistoryFilePath(), Path(tempDir) / "panelHistory.json")

    def testSaveAndReloadConfig(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            manager = ConfigManager(dataDir=tempDir)
            updatedConfig = manager.saveConfig(
                {
                    "ollamaBaseUrl": "http://127.0.0.1:11434/",
                    "activeModel": "qwen2.5-coder:7b",
                    "isLocalModeEnabled": True,
                    "permissionMode": "fullAgent",
                    "enableThinking": False,
                    "maxThinkingChars": 2400,
                    "maxThinkingSeconds": 75,
                    "thinkingStyle": "detailed",
                    "microStepMode": "on",
                    "contextLength": 32768,
                    "temperature": 0.15,
                }
            )

            self.assertEqual(updatedConfig["ollamaBaseUrl"], "http://127.0.0.1:11434")
            self.assertEqual(updatedConfig["activeModel"], "qwen2.5-coder:7b")
            self.assertTrue(updatedConfig["isLocalModeEnabled"])
            self.assertEqual(updatedConfig["permissionMode"], "fullAgent")
            self.assertFalse(updatedConfig["enableThinking"])
            self.assertEqual(updatedConfig["maxThinkingChars"], 2400)
            self.assertEqual(updatedConfig["maxThinkingSeconds"], 75)
            self.assertEqual(updatedConfig["thinkingStyle"], "detailed")
            self.assertEqual(updatedConfig["microStepMode"], "on")
            self.assertEqual(updatedConfig["contextLength"], 32768)
            self.assertEqual(updatedConfig["temperature"], 0.15)

            reloadedManager = ConfigManager(dataDir=tempDir)
            reloadedConfig = reloadedManager.loadConfig()
            self.assertEqual(reloadedConfig, updatedConfig)

    def testRejectInvalidFields(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            manager = ConfigManager(dataDir=tempDir)
            with self.assertRaises(ConfigError):
                manager.saveConfig({"permissionMode": "invalidMode"})
            with self.assertRaises(ConfigError):
                manager.saveConfig({"contextLength": 512})
            with self.assertRaises(ConfigError):
                manager.saveConfig({"temperature": 3.5})
            with self.assertRaises(ConfigError):
                manager.saveConfig({"maxThinkingChars": 100})
            with self.assertRaises(ConfigError):
                manager.saveConfig({"maxThinkingSeconds": 2})
            with self.assertRaises(ConfigError):
                manager.saveConfig({"microStepMode": "always"})
            with self.assertRaises(ConfigError):
                manager.saveConfig({"thinkingStyle": "verbose"})

    def testRecoverFromCorruptedJson(self) -> None:
        with tempfile.TemporaryDirectory() as tempDir:
            manager = ConfigManager(dataDir=tempDir)
            manager.configFilePath.write_text("{corrupted json content", encoding="utf-8")

            loadedConfig = manager.loadConfig()
            self.assertEqual(loadedConfig["activeModel"], DEFAULT_MODEL_NAME)
            self.assertEqual(loadedConfig["permissionMode"], DEFAULT_PERMISSION_MODE)


if __name__ == "__main__":
    unittest.main()
